/**
 * Run chunkers and a retriever as plain functions, then score what came back.
 *
 * The evaluator scores ranges and ranked ids. Producing those by hand is the
 * tedious part, and it is also where a comparison goes quietly wrong: change
 * the chunk size and the index, the ranking, and every chunk id change with
 * it, so a run recorded for one chunking says nothing about another. This
 * module does that loop once per chunker. Each chunker splits the same text,
 * the retriever indexes that chunker's chunks and answers the same queries,
 * and the result is the exact input `compareChunkings` takes.
 *
 * Offsets here are always UTF-16 code units, because they are measured on
 * JavaScript strings. Nothing else is assumed about the chunker or retriever.
 */

import {
  ChunkingEvalError,
  type Chunk,
  type Chunking,
  type Corpus,
  type GoldItem,
  type GoldSet,
  type GoldSpan,
  type Run,
  type RunItem,
} from './types.js';
import {
  compareChunkings,
  type Candidate,
  type Comparison,
  type ComparisonInput,
  type CompareOptions,
} from './compare.js';

/** A document with its text. The harness needs the body, unlike the evaluator. */
export interface SourceDocument {
  readonly id: string;
  readonly text: string;
}

/**
 * Gold evidence given as the quoted text instead of offsets. It has to occur
 * exactly once in the document, because a quote that occurs twice does not say
 * which occurrence is the evidence.
 */
export interface GoldQuote {
  readonly docId: string;
  readonly text: string;
}

export interface LabeledQuery {
  readonly queryId: string;
  /** The query text handed to the retriever. */
  readonly query: string;
  readonly spans: readonly (GoldSpan | GoldQuote)[];
}

/** A range of the document, or the chunk text exactly as it appears in the document. */
export type ChunkOutput = string | { readonly start: number; readonly end: number };

export interface ChunkerSpec {
  /** Becomes the chunking id, and the name the ranking uses. */
  readonly id: string;
  /** Same declaration as on a Chunking. Sliding window splitters must say 'allowed'. */
  readonly overlap: 'none' | 'allowed';
  /**
   * Split one document. Return ranges when the splitter knows them. Strings
   * are accepted because most splitters only return text, and are located in
   * the document in order. Empty strings are dropped.
   */
  readonly split: (text: string, document: SourceDocument) => readonly ChunkOutput[];
}

/** A chunk as the retriever sees it: the scored range plus the text to index. */
export interface IndexableChunk extends Chunk {
  readonly text: string;
}

/** Answers one query with chunk ids, best first. */
export type Search = (
  query: string,
  queryId: string,
) => readonly string[] | Promise<readonly string[]>;

/**
 * Index one chunker's chunks and return the function that searches them.
 * Called once per chunker, so embedding or index building happens once per
 * chunking rather than once per query.
 */
export type Retriever = (
  chunks: readonly IndexableChunk[],
  chunkerId: string,
) => Search | Promise<Search>;

export interface HarnessInput {
  readonly documents: readonly SourceDocument[];
  readonly queries: readonly LabeledQuery[];
  readonly chunkers: readonly ChunkerSpec[];
  readonly retriever: Retriever;
  /** Passed through to the gold set. See GoldSet.derivedFrom. */
  readonly derivedFrom?: string;
}

export interface HarnessResult extends ComparisonInput {
  readonly comparison: Comparison;
}

function isQuote(span: GoldSpan | GoldQuote): span is GoldQuote {
  return typeof (span as GoldQuote).text === 'string';
}

function resolveGoldSpan(
  queryId: string,
  span: GoldSpan | GoldQuote,
  texts: ReadonlyMap<string, string>,
): GoldSpan {
  if (!isQuote(span)) return { docId: span.docId, start: span.start, end: span.end };

  const text = texts.get(span.docId);
  if (text === undefined) {
    throw new ChunkingEvalError(
      'harness_gold_unknown_document',
      `Query "${queryId}" quotes gold text from document "${span.docId}", which is not in the documents ` +
        'passed in. A quote can only be turned into a range by finding it in the document body, so ' +
        'there is nothing to score it against. Add the document, or correct the docId on the quote.',
    );
  }
  if (span.text.length === 0) {
    throw new ChunkingEvalError(
      'harness_gold_empty_quote',
      `Query "${queryId}" has an empty gold quote for document "${span.docId}". An empty quote matches ` +
        'at every position and covers no characters, so it cannot be delivered or missed. Quote the ' +
        'text that answers the query.',
    );
  }
  const first = text.indexOf(span.text);
  if (first === -1) {
    throw new ChunkingEvalError(
      'harness_gold_quote_not_found',
      `Query "${queryId}" quotes ${JSON.stringify(span.text.slice(0, 60))} from document "${span.docId}", ` +
        'but that text does not occur in the document. Quotes are matched character for character, so ' +
        'a quote with normalized whitespace, fixed typos, or different casing has no range and would ' +
        'otherwise be scored as an answer nobody could retrieve. Copy the quote from the document ' +
        'body, or pass { docId, start, end } instead.',
    );
  }
  if (text.indexOf(span.text, first + 1) !== -1) {
    throw new ChunkingEvalError(
      'harness_gold_quote_ambiguous',
      `Query "${queryId}" quotes ${JSON.stringify(span.text.slice(0, 60))} from document "${span.docId}", ` +
        'and that text occurs there more than once. Picking the first occurrence would credit a ' +
        'chunker for delivering a passage that may not be the evidence. Lengthen the quote until it ' +
        'is unique, or pass { docId, start, end } for the occurrence you mean.',
    );
  }
  return { docId: span.docId, start: first, end: first + span.text.length };
}

function chunkDocument(spec: ChunkerSpec, document: SourceDocument): IndexableChunk[] {
  const out: IndexableChunk[] = [];
  let previousStart = -1;
  let previousEnd = 0;

  for (const [index, piece] of spec.split(document.text, document).entries()) {
    let start: number;
    let end: number;
    if (typeof piece === 'string') {
      if (piece.length === 0) continue;
      // A splitter that declares no overlap cannot start a chunk before the
      // previous one ended, so the search starts there and repeated text is
      // located correctly. With overlap the next chunk may start anywhere
      // after the previous start.
      const from = spec.overlap === 'none' ? previousEnd : previousStart + 1;
      start = document.text.indexOf(piece, from);
      if (start === -1) {
        throw new ChunkingEvalError(
          'harness_chunk_not_found',
          `Chunker "${spec.id}" returned ${JSON.stringify(piece.slice(0, 60))} as piece ${index} of ` +
            `document "${document.id}", but that text does not occur in the document at or after ` +
            `offset ${from}. Either the splitter rewrote the text (collapsed whitespace, added a ` +
            'header, joined with a different separator), or it emits overlapping or out of order ' +
            'pieces while declaring overlap "none". Guessing a range would score text the document ' +
            'does not contain. Return { start, end } ranges from the splitter, or declare overlap ' +
            '"allowed" if it is a sliding window.',
        );
      }
      end = start + piece.length;
    } else {
      start = piece.start;
      end = piece.end;
    }
    out.push({
      id: `${spec.id}:${document.id}:${index}`,
      docId: document.id,
      start,
      end,
      text: document.text.slice(start, end),
    });
    previousStart = start;
    previousEnd = end;
  }
  return out;
}

/**
 * Chunk every document with every chunker, retrieve every query against each
 * chunker's own index, and return the input `compareChunkings` takes.
 *
 * The returned object is plain data. Write it to disk and the retrieval does
 * not have to be repeated to score the same runs under another cutoff.
 */
export async function buildCandidates(input: HarnessInput): Promise<ComparisonInput> {
  const texts = new Map<string, string>();
  for (const document of input.documents) texts.set(document.id, document.text);

  const corpus: Corpus = {
    offsetUnit: 'utf16',
    documents: input.documents.map((document) => ({ id: document.id, length: document.text.length })),
  };

  const items: GoldItem[] = input.queries.map((query) => ({
    queryId: query.queryId,
    spans: query.spans.map((span) => resolveGoldSpan(query.queryId, span, texts)),
  }));
  const gold: GoldSet =
    input.derivedFrom === undefined
      ? { offsetUnit: 'utf16', items }
      : { offsetUnit: 'utf16', items, derivedFrom: input.derivedFrom };

  const candidates: Candidate[] = [];
  for (const spec of input.chunkers) {
    const indexable = input.documents.flatMap((document) => chunkDocument(spec, document));
    const chunking: Chunking = {
      id: spec.id,
      offsetUnit: 'utf16',
      overlap: spec.overlap,
      chunks: indexable.map(({ id, docId, start, end }) => ({ id, docId, start, end })),
    };

    const search = await input.retriever(indexable, spec.id);
    const runItems: RunItem[] = [];
    for (const query of input.queries) {
      const ranked = await search(query.query, query.queryId);
      if (!Array.isArray(ranked)) {
        throw new ChunkingEvalError(
          'harness_bad_ranking',
          `The retriever returned ${typeof ranked} for query "${query.queryId}" on chunker "${spec.id}", ` +
            'but a search has to return an array of chunk ids, best first. Scores, chunk objects, or ' +
            'undefined cannot be scored without guessing the order. Map the hits to their chunk ids, ' +
            'and return an empty array when nothing was found.',
        );
      }
      runItems.push({ queryId: query.queryId, ranked: ranked.slice() });
    }
    const run: Run = { chunkingId: spec.id, items: runItems };
    candidates.push({ chunking, run });
  }

  return { corpus, gold, candidates };
}

/**
 * `buildCandidates` followed by `compareChunkings`. Every refusal of the
 * comparison applies unchanged, including leakage and incomparable cutoffs.
 */
export async function evaluateChunkers(
  input: HarnessInput,
  options: CompareOptions,
): Promise<HarnessResult> {
  const built = await buildCandidates(input);
  return { ...built, comparison: compareChunkings(built, options) };
}

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
}

/**
 * A BM25 retriever with no dependencies, so a chunking comparison can run
 * before an embedding model is wired in. It is a lexical baseline and nothing
 * more: use it to check the harness and the gold set, and pass your real
 * retriever for the numbers you intend to act on.
 *
 * Chunks that share no term with the query are not returned. Ties keep chunk
 * order, so the ranking is deterministic.
 */
export function lexicalRetriever(options: { readonly limit?: number } = {}): Retriever {
  const k1 = 1.2;
  const b = 0.75;
  return (chunks) => {
    const counts = chunks.map((chunk) => {
      const frequency = new Map<string, number>();
      let length = 0;
      for (const term of tokenize(chunk.text)) {
        frequency.set(term, (frequency.get(term) ?? 0) + 1);
        length += 1;
      }
      return { id: chunk.id, frequency, length };
    });
    const documentFrequency = new Map<string, number>();
    let totalLength = 0;
    for (const entry of counts) {
      totalLength += entry.length;
      for (const term of entry.frequency.keys()) {
        documentFrequency.set(term, (documentFrequency.get(term) ?? 0) + 1);
      }
    }
    const meanLength = counts.length === 0 ? 0 : totalLength / counts.length;

    return (query) => {
      const terms = [...new Set(tokenize(query))];
      const scored: { id: string; score: number; order: number }[] = [];
      for (const [order, entry] of counts.entries()) {
        let score = 0;
        for (const term of terms) {
          const tf = entry.frequency.get(term);
          if (tf === undefined) continue;
          const df = documentFrequency.get(term) ?? 0;
          const idf = Math.log(1 + (counts.length - df + 0.5) / (df + 0.5));
          const norm = meanLength === 0 ? 1 : 1 - b + (b * entry.length) / meanLength;
          score += (idf * tf * (k1 + 1)) / (tf + k1 * norm);
        }
        if (score > 0) scored.push({ id: entry.id, score, order });
      }
      scored.sort((x, y) => y.score - x.score || x.order - y.order);
      const ids = scored.map((entry) => entry.id);
      return options.limit === undefined ? ids : ids.slice(0, options.limit);
    };
  };
}
