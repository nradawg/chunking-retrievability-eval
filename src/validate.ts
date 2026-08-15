/**
 * Input resolution.
 *
 * Nothing here is defensive politeness. Each check exists because the number
 * that would come out otherwise looks reasonable and is wrong, which is the
 * failure mode this module was written to remove.
 */

import {
  ChunkingEvalError,
  type Chunk,
  type Chunking,
  type Corpus,
  type GoldItem,
  type GoldSet,
  type OffsetUnit,
  type Run,
} from './types.js';
import { measureIntervals, normalizeIntervals, type Interval } from './spans.js';

export interface ResolvedCorpus {
  readonly unit: OffsetUnit;
  readonly lengths: ReadonlyMap<string, number>;
}

export interface ResolvedChunking {
  readonly id: string;
  readonly byId: ReadonlyMap<string, Chunk>;
  readonly byDoc: ReadonlyMap<string, readonly Chunk[]>;
  /** Union of every chunk of a document. Anything outside it is unreachable at any rank. */
  readonly coverageByDoc: ReadonlyMap<string, readonly Interval[]>;
  /** Every chunk start and end, sorted and deduplicated, per document. */
  readonly boundariesByDoc: ReadonlyMap<string, readonly number[]>;
  readonly chunkCount: number;
  /** Sum of chunk lengths, counting overlapped text once per chunk that carries it. */
  readonly totalChunkChars: number;
}

export interface ResolvedGold {
  readonly items: readonly GoldItem[];
  readonly derivedFrom: string | undefined;
  readonly spanCount: number;
}

export interface ResolvedRun {
  readonly byQuery: ReadonlyMap<string, readonly string[]>;
}

function isCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function assertUnitsAgree(what: string, declared: OffsetUnit, corpusUnit: OffsetUnit): void {
  if (declared === corpusUnit) return;
  throw new ChunkingEvalError(
    'unit_mismatch',
    `The ${what} declares offsets in "${declared}" but the corpus declares "${corpusUnit}". ` +
      'A character offset only means something relative to a unit, and the same answer span is a ' +
      'different range under UTF-16 code units, Unicode code points, and bytes, so mixing them ' +
      'produces coverage numbers that look plausible and are wrong. Convert one side into the ' +
      "other's unit before evaluating, then declare the same unit on the corpus, the chunking, and the gold set.",
  );
}

export function resolveCorpus(corpus: Corpus): ResolvedCorpus {
  if (corpus.documents.length === 0) {
    throw new ChunkingEvalError(
      'corpus_empty',
      'The corpus contains no documents, so there is no coordinate space to score spans in. Every ' +
        'chunk and every gold span is a character range inside a named document, and with no ' +
        'documents registered those ranges cannot be bounds checked or measured. Register the ' +
        'documents you chunked, each with an id and its length in the declared offset unit.',
    );
  }

  const lengths = new Map<string, number>();
  for (const doc of corpus.documents) {
    if (lengths.has(doc.id)) {
      throw new ChunkingEvalError(
        'corpus_duplicate_document',
        `Document id "${doc.id}" appears twice in the corpus. The document id is the key that ties ` +
          'chunks and gold spans back to a coordinate space, so a repeated id makes it ambiguous ' +
          'which length a span should be validated against and lets out of bounds ranges through. ' +
          'Give every document a unique id, or merge the duplicate entries if they describe the same text.',
      );
    }
    if (!isCount(doc.length) || doc.length === 0) {
      throw new ChunkingEvalError(
        'corpus_bad_length',
        `Document "${doc.id}" declares a length of ${String(doc.length)}, but a document length has to ` +
          'be a positive integer count in the corpus offset unit. A zero or fractional length means no ' +
          'span inside the document can be checked, and a wrong length silently admits chunks that run ' +
          'past the end of the text. Measure the document in the unit you declared and pass that count.',
      );
    }
    lengths.set(doc.id, doc.length);
  }

  return { unit: corpus.offsetUnit, lengths };
}

export function resolveChunking(corpus: ResolvedCorpus, chunking: Chunking): ResolvedChunking {
  assertUnitsAgree(`chunking "${chunking.id}"`, chunking.offsetUnit, corpus.unit);

  if (chunking.chunks.length === 0) {
    throw new ChunkingEvalError(
      'chunking_empty',
      `Chunking "${chunking.id}" contains no chunks. An empty chunking scores zero coverage on every ` +
        'query, which reads as a terrible chunker rather than as an empty input, and it would drag a ' +
        'comparison down without anyone noticing the cause. Pass the chunks the chunker produced.',
    );
  }

  const byId = new Map<string, Chunk>();
  const byDoc = new Map<string, Chunk[]>();
  let totalChunkChars = 0;

  for (const chunk of chunking.chunks) {
    if (byId.has(chunk.id)) {
      throw new ChunkingEvalError(
        'chunking_duplicate_chunk_id',
        `Chunk id "${chunk.id}" appears twice in chunking "${chunking.id}". A ranked list points at ` +
          'chunks by id, so a duplicate id makes it undecidable which range a retrieval hit refers to ' +
          'and the coverage it earns depends on insertion order. Give every chunk a unique id.',
      );
    }
    const docLength = corpus.lengths.get(chunk.docId);
    if (docLength === undefined) {
      throw new ChunkingEvalError(
        'chunking_unknown_document',
        `Chunk "${chunk.id}" of chunking "${chunking.id}" names document "${chunk.docId}", which is not ` +
          'in the corpus. A chunk in an unregistered document cannot be bounds checked and its ' +
          'characters cannot be compared against any gold span, so it would count as delivered text ' +
          'that is provably irrelevant. Register the document, or drop chunks from documents you did not evaluate.',
      );
    }
    if (!isCount(chunk.start) || !isCount(chunk.end)) {
      throw new ChunkingEvalError(
        'chunking_bad_offsets',
        `Chunk "${chunk.id}" of chunking "${chunking.id}" has offsets ${String(chunk.start)} to ` +
          `${String(chunk.end)}, but offsets have to be non negative integers. Fractional or negative ` +
          'offsets break the interval arithmetic that every coverage number is computed from, and NaN ' +
          'in particular makes comparisons quietly false instead of throwing. Pass integer character offsets.',
      );
    }
    if (chunk.end <= chunk.start) {
      throw new ChunkingEvalError(
        'chunking_empty_chunk',
        `Chunk "${chunk.id}" of chunking "${chunking.id}" covers ${chunk.start} to ${chunk.end} in ` +
          `document "${chunk.docId}", which is an empty range. An empty chunk can never deliver a single ` +
          'character but still consumes a rank slot, so it makes top k look deeper than it is. Drop ' +
          'empty chunks before evaluating.',
      );
    }
    if (chunk.end > docLength) {
      throw new ChunkingEvalError(
        'chunking_out_of_bounds',
        `Chunk "${chunk.id}" of chunking "${chunking.id}" covers ${chunk.start} to ${chunk.end} in ` +
          `document "${chunk.docId}", but that document is ${docLength} units long. Chunk ranges are half ` +
          'open and expressed in the document\'s own coordinates, so an end past the length means the ' +
          'chunker ran over different text than the corpus describes and every offset in it is suspect. ' +
          'Re-extract the chunks from the text you registered, or correct the document length.',
      );
    }

    byId.set(chunk.id, chunk);
    const list = byDoc.get(chunk.docId);
    if (list === undefined) byDoc.set(chunk.docId, [chunk]);
    else list.push(chunk);
    totalChunkChars += chunk.end - chunk.start;
  }

  const coverageByDoc = new Map<string, readonly Interval[]>();
  const boundariesByDoc = new Map<string, readonly number[]>();

  for (const [docId, chunks] of byDoc) {
    chunks.sort((a, b) => a.start - b.start || a.end - b.end);

    if (chunking.overlap === 'none') {
      for (let i = 1; i < chunks.length; i += 1) {
        const prev = chunks[i - 1];
        const cur = chunks[i];
        if (prev === undefined || cur === undefined) continue;
        if (cur.start < prev.end) {
          throw new ChunkingEvalError(
            'chunking_declared_disjoint_but_overlaps',
            `Chunking "${chunking.id}" declares overlap "none", but chunk "${prev.id}" covers ` +
              `${prev.start} to ${prev.end} and chunk "${cur.id}" covers ${cur.start} to ${cur.end} in ` +
              `document "${docId}", so they share ${prev.end - cur.start} characters. Overlap is not a ` +
              'cosmetic detail here: shared text is charged once per chunk against a character budget ' +
              'and credited once toward coverage, so the declaration changes the score. Declare ' +
              'overlap "allowed" if the chunker really emits sliding windows, or fix the boundaries.',
          );
        }
      }
    }

    coverageByDoc.set(
      docId,
      normalizeIntervals(chunks.map((c) => ({ start: c.start, end: c.end }))),
    );

    const boundaries = new Set<number>();
    for (const chunk of chunks) {
      boundaries.add(chunk.start);
      boundaries.add(chunk.end);
    }
    boundariesByDoc.set(docId, [...boundaries].sort((a, b) => a - b));
  }

  return {
    id: chunking.id,
    byId,
    byDoc,
    coverageByDoc,
    boundariesByDoc,
    chunkCount: chunking.chunks.length,
    totalChunkChars,
  };
}

export function resolveGold(corpus: ResolvedCorpus, gold: GoldSet): ResolvedGold {
  assertUnitsAgree('gold set', gold.offsetUnit, corpus.unit);

  if (gold.items.length === 0) {
    throw new ChunkingEvalError(
      'gold_empty',
      'The gold set contains no queries. Every summary in this module is an average over queries, and ' +
        'an average over nothing is not zero, it is undefined. Add the queries and the answer spans ' +
        'you want the chunkings scored on.',
    );
  }

  const seenQueries = new Set<string>();
  let spanCount = 0;

  for (const item of gold.items) {
    if (seenQueries.has(item.queryId)) {
      throw new ChunkingEvalError(
        'gold_duplicate_query',
        `Query id "${item.queryId}" appears twice in the gold set. A duplicate query is weighted twice ` +
          'in every macro average, so the score shifts toward whichever query happens to be repeated ' +
          'rather than toward the chunker that retrieves better. Merge the two entries into one, ' +
          'combining their spans.',
      );
    }
    seenQueries.add(item.queryId);

    if (item.spans.length === 0) {
      throw new ChunkingEvalError(
        'gold_no_spans',
        `Query "${item.queryId}" has an empty list of gold spans. An empty list is ambiguous: it can ` +
          'mean the question is unanswerable from this corpus, or it can mean the annotation was never ' +
          'filled in, and those two cases should not produce the same score. Remove unanswerable ' +
          'queries from the gold set, or add the spans that answer them.',
      );
    }

    const perDoc = new Map<string, Interval[]>();
    for (const span of item.spans) {
      const docLength = corpus.lengths.get(span.docId);
      if (docLength === undefined) {
        throw new ChunkingEvalError(
          'gold_unknown_document',
          `Query "${item.queryId}" has a gold span in document "${span.docId}", which is not in the ` +
            'corpus. Gold text that lives outside the corpus is unreachable by construction, so the ' +
            'chunking would be blamed for a coverage miss that no chunker could ever fix. Register the ' +
            'document, or point the span at the document that was actually indexed.',
        );
      }
      if (!isCount(span.start) || !isCount(span.end)) {
        throw new ChunkingEvalError(
          'gold_bad_offsets',
          `Query "${item.queryId}" has a gold span with offsets ${String(span.start)} to ` +
            `${String(span.end)} in document "${span.docId}", but offsets have to be non negative ` +
            'integers. Coverage is a ratio of character counts, and a fractional or NaN endpoint makes ' +
            'every comparison against it silently false rather than an error. Pass integer offsets.',
        );
      }
      if (span.end <= span.start) {
        throw new ChunkingEvalError(
          'gold_empty_span',
          `Query "${item.queryId}" has a gold span covering ${span.start} to ${span.end} in document ` +
            `"${span.docId}", which contains no characters. Coverage is covered characters divided by ` +
            'gold characters, so a zero length span divides by zero and no chunking could ever be ' +
            'judged against it. Give the span the real character range of the answer evidence.',
        );
      }
      if (span.end > docLength) {
        throw new ChunkingEvalError(
          'gold_out_of_bounds',
          `Query "${item.queryId}" has a gold span covering ${span.start} to ${span.end} in document ` +
            `"${span.docId}", but that document is ${docLength} units long. A span past the end of the ` +
            'document usually means the annotation was made against a different revision or a different ' +
            'offset unit, and the coverage computed from it would be measuring the wrong text. ' +
            'Re-anchor the span against the text you registered.',
        );
      }

      const existing = perDoc.get(span.docId) ?? [];
      for (const other of existing) {
        if (span.start < other.end && other.start < span.end) {
          throw new ChunkingEvalError(
            'gold_overlapping_spans',
            `Query "${item.queryId}" has two gold spans that overlap in document "${span.docId}": ` +
              `${other.start} to ${other.end} and ${span.start} to ${span.end}. Overlapping spans double ` +
              'count the shared characters under micro aggregation, so the score would depend on how ' +
              'the annotator happened to split one piece of evidence rather than on the chunking. ' +
              'Merge overlapping spans into a single range.',
          );
        }
      }
      existing.push({ start: span.start, end: span.end });
      perDoc.set(span.docId, existing);
      spanCount += 1;
    }
  }

  return { items: gold.items, derivedFrom: gold.derivedFrom, spanCount };
}

/**
 * A document with gold spans and no chunks is a pipeline gap, not a chunker
 * property. Scoring it would attribute a guaranteed zero to the chunking.
 */
export function assertGoldIsChunkable(chunking: ResolvedChunking, gold: ResolvedGold): void {
  for (const item of gold.items) {
    for (const span of item.spans) {
      if (!chunking.byDoc.has(span.docId)) {
        throw new ChunkingEvalError(
          'gold_document_unchunked',
          `Document "${span.docId}" carries gold spans for query "${item.queryId}", but chunking ` +
            `"${chunking.id}" produced no chunks for it. Every gold character in that document is ` +
            'unreachable at any rank, so the chunking would be charged a zero for a gap in the ' +
            'indexing pipeline rather than for a bad boundary decision. Chunk every document that ' +
            'carries gold spans, or drop those queries from the gold set.',
        );
      }
    }
  }
}

export function resolveRun(chunking: ResolvedChunking, gold: ResolvedGold, run: Run): ResolvedRun {
  if (run.chunkingId !== chunking.id) {
    throw new ChunkingEvalError(
      'run_chunking_mismatch',
      `The run declares chunkingId "${run.chunkingId}" but it is being scored against chunking ` +
        `"${chunking.id}". Chunk ids only mean something inside the chunking that produced them, so ` +
        'scoring a run against a different chunking compares two unrelated label vocabularies and ' +
        'produces a number with no interpretation. Pass the run this chunker actually produced.',
    );
  }

  const byQuery = new Map<string, readonly string[]>();
  const goldQueries = new Set(gold.items.map((item) => item.queryId));

  for (const item of run.items) {
    if (byQuery.has(item.queryId)) {
      throw new ChunkingEvalError(
        'run_duplicate_query',
        `The run has two entries for query "${item.queryId}". Only one of them can be scored and which ` +
          'one wins would depend on iteration order, so the same run file could produce two different ' +
          'numbers. Merge the entries into a single ranked list.',
      );
    }
    if (!goldQueries.has(item.queryId)) {
      throw new ChunkingEvalError(
        'run_extra_query',
        `The run has an entry for query "${item.queryId}", which is not in the gold set. A query with ` +
          'no gold spans has no denominator, so including it would either divide by zero or silently ' +
          'change the macro average depending on the aggregation. Remove the extra entry, or add gold ' +
          'spans for that query.',
      );
    }

    const seen = new Set<string>();
    for (const chunkId of item.ranked) {
      if (!chunking.byId.has(chunkId)) {
        throw new ChunkingEvalError(
          'run_unknown_chunk',
          `Query "${item.queryId}" in the run for chunking "${chunking.id}" ranks chunk "${chunkId}", ` +
            'which that chunking never produced. A ranked list naming chunks that do not exist almost ' +
            'always means the index and the chunking came from different builds, and every score from ' +
            'it would describe a stale index. Re-run retrieval against this chunking, or pass the ' +
            'chunking that produced this run.',
        );
      }
      if (seen.has(chunkId)) {
        throw new ChunkingEvalError(
          'run_duplicate_chunk',
          `Query "${item.queryId}" in the run for chunking "${chunking.id}" ranks chunk "${chunkId}" ` +
            'more than once. A repeat consumes a rank slot and is charged again against a character ' +
            'budget while adding no new coverage, so a duplicate quietly lowers the score in a way that ' +
            'looks like a chunking problem. Deduplicate the ranked list, keeping the first occurrence.',
        );
      }
      seen.add(chunkId);
    }

    byQuery.set(item.queryId, item.ranked);
  }

  for (const queryId of goldQueries) {
    if (!byQuery.has(queryId)) {
      throw new ChunkingEvalError(
        'run_missing_query',
        `The run has no entry for query "${queryId}", which is in the gold set. A missing entry is ` +
          'ambiguous: it can mean the retriever returned nothing, or it can mean the query was never ' +
          'run, and only the first should be scored as a zero. Add an entry with an empty ranked list ' +
          'for queries that returned nothing.',
      );
    }
  }

  return { byQuery };
}

/** Gold characters of a span that no chunk of the chunking contains. */
export function unreachableChars(
  chunking: ResolvedChunking,
  span: Interval,
  docId: string,
): number {
  const covered = chunking.coverageByDoc.get(docId) ?? [];
  const inside = covered.filter((iv) => iv.end > span.start && iv.start < span.end);
  const reachable = measureIntervals(
    inside.map((iv) => ({
      start: Math.max(iv.start, span.start),
      end: Math.min(iv.end, span.end),
    })),
  );
  return span.end - span.start - reachable;
}
