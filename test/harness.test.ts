import { describe, expect, it } from 'vitest';
import {
  ChunkingEvalError,
  buildCandidates,
  compareChunkings,
  compareJson,
  evaluate,
  evaluateChunkers,
  lexicalRetriever,
  winnerOf,
  type ChunkerSpec,
  type CompareOptions,
  type HarnessInput,
  type IndexableChunk,
  type Retriever,
} from '../src/index.js';
import { chunkingOf, corpus, fixedChunking, goldOf, runOf } from './fixtures.js';

const handbook = [
  'Refunds are issued within 14 days of a return request.',
  'Shipping is free on orders above 50 dollars.',
  'Support is open from 9am to 5pm on weekdays.',
  'Passwords must be rotated every 90 days by all staff.',
  'Invoices are sent on the first business day of each month.',
  'Accounts are locked after five failed login attempts.',
].join(' ');

const sentences: ChunkerSpec = {
  id: 'sentences',
  overlap: 'none',
  split: (text) =>
    [...text.matchAll(/[^.]+\.\s*/g)].map((match) => ({
      start: match.index,
      end: match.index + match[0].trimEnd().length,
    })),
};

function fixed(size: number, step = size): ChunkerSpec {
  return {
    id: `fixed-${size}${step === size ? '' : `-step-${step}`}`,
    overlap: step === size ? 'none' : 'allowed',
    split: (text) => {
      const out: string[] = [];
      for (let start = 0; start < text.length; start += step) out.push(text.slice(start, start + size));
      return out;
    },
  };
}

const queries: HarnessInput['queries'] = [
  {
    queryId: 'refunds',
    query: 'how many days until refunds are issued',
    spans: [{ docId: 'handbook', text: 'within 14 days of a return request' }],
  },
  {
    queryId: 'passwords',
    query: 'how often must staff passwords be rotated',
    spans: [{ docId: 'handbook', text: 'rotated every 90 days' }],
  },
  {
    queryId: 'lockout',
    query: 'when are accounts locked',
    spans: [{ docId: 'handbook', text: 'after five failed login attempts' }],
  },
];

const input: HarnessInput = {
  documents: [{ id: 'handbook', text: handbook }],
  queries,
  chunkers: [sentences, fixed(70)],
  retriever: lexicalRetriever(),
};

const budgeted: CompareOptions = {
  cutoff: { type: 'charBudget', budget: 70, onOverflow: 'stop' },
  spanAggregation: 'micro',
  coverageThreshold: 1,
  metric: 'meanCoverage',
  minMargin: 0.05,
};

async function failure(fn: () => Promise<unknown>): Promise<ChunkingEvalError> {
  try {
    await fn();
  } catch (error) {
    if (error instanceof ChunkingEvalError) return error;
    throw error;
  }
  throw new Error('expected the call to be refused, but it returned');
}

/** Returns every chunk in index order, so tests can look at chunking alone. */
const inOrder: Retriever = (chunks) => () => chunks.map((chunk) => chunk.id);

describe('buildCandidates', () => {
  it('turns documents, queries, and chunkers into the input compareChunkings takes', async () => {
    const built = await buildCandidates(input);
    expect(built.corpus).toEqual({
      offsetUnit: 'utf16',
      documents: [{ id: 'handbook', length: handbook.length }],
    });
    expect(built.candidates.map((candidate) => candidate.chunking.id)).toEqual(['sentences', 'fixed-70']);
    expect(built.candidates.map((candidate) => candidate.run.chunkingId)).toEqual(['sentences', 'fixed-70']);
    expect(built.gold.items.map((item) => item.queryId)).toEqual(['refunds', 'passwords', 'lockout']);
    // The result is plain data, so it survives a round trip through JSON and
    // can be scored again later without repeating the retrieval.
    const reloaded = JSON.parse(JSON.stringify(built));
    expect(compareChunkings(reloaded, budgeted)).toEqual(compareChunkings(built, budgeted));
  });

  it('resolves a gold quote to the range it occupies in the document', async () => {
    const built = await buildCandidates(input);
    const span = built.gold.items[0]?.spans[0];
    expect(span).toBeDefined();
    if (span === undefined) return;
    expect(handbook.slice(span.start, span.end)).toBe('within 14 days of a return request');
  });

  it('passes offset gold spans through unchanged and forwards derivedFrom', async () => {
    const built = await buildCandidates({
      ...input,
      derivedFrom: 'sentences',
      queries: [{ queryId: 'q', query: 'refunds', spans: [{ docId: 'handbook', start: 3, end: 9 }] }],
    });
    expect(built.gold).toEqual({
      offsetUnit: 'utf16',
      derivedFrom: 'sentences',
      items: [{ queryId: 'q', spans: [{ docId: 'handbook', start: 3, end: 9 }] }],
    });
  });

  it('locates string chunks so that every chunk range holds exactly the text returned', async () => {
    const seen: IndexableChunk[] = [];
    const capture: Retriever = (chunks) => {
      seen.push(...chunks);
      return () => [];
    };
    const built = await buildCandidates({ ...input, chunkers: [fixed(70)], retriever: capture });
    const chunks = built.candidates[0]?.chunking.chunks ?? [];
    expect(chunks.length).toBe(Math.ceil(handbook.length / 70));
    expect(chunks.map((chunk) => handbook.slice(chunk.start, chunk.end)).join('')).toBe(handbook);
    for (const chunk of seen) expect(handbook.slice(chunk.start, chunk.end)).toBe(chunk.text);
  });

  it('locates repeated text in order instead of at its first occurrence', async () => {
    const built = await buildCandidates({
      documents: [{ id: 'd', text: 'abcabcabc' }],
      queries: [{ queryId: 'q', query: 'abc', spans: [{ docId: 'd', start: 3, end: 6 }] }],
      chunkers: [{ id: 'triples', overlap: 'none', split: () => ['abc', 'abc', 'abc'] }],
      retriever: inOrder,
    });
    expect(built.candidates[0]?.chunking.chunks.map((chunk) => [chunk.start, chunk.end])).toEqual([
      [0, 3],
      [3, 6],
      [6, 9],
    ]);
  });

  it('locates sliding window strings when overlap is declared', async () => {
    const built = await buildCandidates({ ...input, chunkers: [fixed(70, 35)], retriever: inOrder });
    const chunks = built.candidates[0]?.chunking.chunks ?? [];
    expect(chunks.map((chunk) => chunk.start)).toEqual(chunks.map((_, index) => index * 35));
  });

  it('drops empty strings, which splitters emit around separators', async () => {
    const built = await buildCandidates({
      documents: [{ id: 'd', text: 'one two' }],
      queries: [{ queryId: 'q', query: 'two', spans: [{ docId: 'd', text: 'two' }] }],
      chunkers: [{ id: 'words', overlap: 'none', split: () => ['', 'one', '', 'two', ''] }],
      retriever: inOrder,
    });
    expect(built.candidates[0]?.chunking.chunks.map((chunk) => [chunk.start, chunk.end])).toEqual([
      [0, 3],
      [4, 7],
    ]);
  });

  it('indexes once per chunker and accepts an asynchronous retriever', async () => {
    const indexed: string[] = [];
    const retriever: Retriever = async (chunks, chunkerId) => {
      indexed.push(chunkerId);
      return async () => chunks.slice(0, 1).map((chunk) => chunk.id);
    };
    const built = await buildCandidates({ ...input, retriever });
    expect(indexed).toEqual(['sentences', 'fixed-70']);
    expect(built.candidates[0]?.run.items).toEqual([
      { queryId: 'refunds', ranked: ['sentences:handbook:0'] },
      { queryId: 'passwords', ranked: ['sentences:handbook:0'] },
      { queryId: 'lockout', ranked: ['sentences:handbook:0'] },
    ]);
  });
});

describe('harness refusals', () => {
  it('refuses a chunker that rewrote the text it was given', async () => {
    const error = await failure(() =>
      buildCandidates({
        ...input,
        chunkers: [{ id: 'upper', overlap: 'none', split: (text) => [text.toUpperCase()] }],
      }),
    );
    expect(error.code).toBe('harness_chunk_not_found');
    expect(error.message).toContain('upper');
  });

  it('refuses overlapping strings from a chunker that declared no overlap', async () => {
    const error = await failure(() =>
      buildCandidates({ ...input, chunkers: [{ ...fixed(70, 35), overlap: 'none' }] }),
    );
    expect(error.code).toBe('harness_chunk_not_found');
  });

  it('refuses a gold quote that is not in the document', async () => {
    const error = await failure(() =>
      buildCandidates({
        ...input,
        queries: [{ queryId: 'q', query: 'x', spans: [{ docId: 'handbook', text: 'within 14  days' }] }],
      }),
    );
    expect(error.code).toBe('harness_gold_quote_not_found');
  });

  it('refuses a gold quote that occurs more than once', async () => {
    const error = await failure(() =>
      buildCandidates({
        ...input,
        queries: [{ queryId: 'q', query: 'x', spans: [{ docId: 'handbook', text: 'days' }] }],
      }),
    );
    expect(error.code).toBe('harness_gold_quote_ambiguous');
  });

  it('refuses an empty gold quote and a quote from an unknown document', async () => {
    const empty = await failure(() =>
      buildCandidates({
        ...input,
        queries: [{ queryId: 'q', query: 'x', spans: [{ docId: 'handbook', text: '' }] }],
      }),
    );
    expect(empty.code).toBe('harness_gold_empty_quote');
    const unknown = await failure(() =>
      buildCandidates({
        ...input,
        queries: [{ queryId: 'q', query: 'x', spans: [{ docId: 'missing', text: 'Refunds' }] }],
      }),
    );
    expect(unknown.code).toBe('harness_gold_unknown_document');
  });

  it('refuses a search that does not return an array of ids', async () => {
    const retriever = (() => () => undefined) as unknown as Retriever;
    const error = await failure(() => buildCandidates({ ...input, retriever }));
    expect(error.code).toBe('harness_bad_ranking');
  });

  it('leaves ids the retriever made up to the evaluator, which refuses them', async () => {
    const error = await failure(() =>
      evaluateChunkers({ ...input, retriever: () => () => ['not-a-chunk'] }, budgeted),
    );
    expect(error).toBeInstanceOf(ChunkingEvalError);
    expect(error.message).toContain('not-a-chunk');
  });
});

describe('evaluateChunkers', () => {
  it('ranks a sentence splitter above a fixed splitter that cuts answers, on the same budget', async () => {
    const { comparison } = await evaluateChunkers(input, budgeted);
    expect(comparison.verdict).toBe('ranked');
    expect(winnerOf(comparison)).toBe('sentences');
    const [first, second] = comparison.entries;
    expect(first?.summary.meanCoverage).toBe(1);
    expect(first?.summary.wholeSpanRate).toBe(1);
    expect(second?.summary.meanCoverage).toBeLessThan(0.75);
    expect(second?.summary.wholeSpanRate).toBeCloseTo(2 / 3, 10);
  });

  it('keeps the refusals of compareChunkings, here the one for gold cut from a chunker', async () => {
    // Whole sentences as gold: exactly what the sentence splitter emits.
    const whole = (handbook.match(/[^.]+\./g) ?? []).map((sentence) => sentence.trim());
    const { comparison } = await evaluateChunkers(
      {
        ...input,
        queries: queries.map((query, index) => ({
          ...query,
          spans: [{ docId: 'handbook', text: whole[[0, 3, 5][index] ?? 0] ?? '' }],
        })),
      },
      budgeted,
    );
    expect(comparison.verdict).toBe('refused');
    expect(comparison.refusal?.code).toBe('annotation_leakage');
  });
});

describe('lexicalRetriever', () => {
  const chunks: IndexableChunk[] = [
    { id: 'a', docId: 'd', start: 0, end: 10, text: 'Refunds take days.' },
    { id: 'b', docId: 'd', start: 10, end: 20, text: 'Shipping is free.' },
    { id: 'c', docId: 'd', start: 20, end: 30, text: 'Refunds, refunds, and more REFUNDS.' },
    { id: 'e', docId: 'd', start: 30, end: 40, text: 'Shipping is free.' },
  ];

  it('ranks by term match, ignores case, and leaves out chunks that share no term', async () => {
    const search = await lexicalRetriever()(chunks, 'any');
    expect(await search('refunds', 'q')).toEqual(['c', 'a']);
    expect(await search('unrelated words', 'q')).toEqual([]);
  });

  it('breaks ties by chunk order and honors the limit', async () => {
    expect(await (await lexicalRetriever()(chunks, 'any'))('shipping', 'q')).toEqual(['b', 'e']);
    expect(await (await lexicalRetriever({ limit: 1 })(chunks, 'any'))('shipping', 'q')).toEqual(['b']);
  });

  it('returns nothing from an empty index instead of dividing by zero', async () => {
    expect(await (await lexicalRetriever()([], 'any'))('shipping', 'q')).toEqual([]);
  });
});

describe('intersection over union', () => {
  const options = {
    cutoff: { type: 'rank', k: 1 },
    spanAggregation: 'micro',
    coverageThreshold: 1,
  } as const;
  const gold = goldOf({ q1: [[480, 520]] });

  it('charges a half delivered answer for the missed half and for the padding', () => {
    const chunking = fixedChunking('c', 500);
    const result = evaluate({ corpus, chunking, gold, run: runOf('c', { q1: ['c:0'] }) }, options);
    expect(result.results[0]?.iouChars).toBeCloseTo(20 / (500 + 40 - 20), 10);
    expect(result.summary.meanIouChars).toBeCloseTo(20 / 520, 10);
  });

  it('is one only when the delivery is exactly the gold text', () => {
    const chunking = chunkingOf('exact', [
      [0, 480],
      [480, 520],
      [520, 1000],
    ]);
    const run = runOf('exact', { q1: ['exact:480'] });
    expect(evaluate({ corpus, chunking, gold, run }, options).results[0]?.iouChars).toBe(1);
  });

  it('is zero for an empty delivery and for a delivery that misses the gold', () => {
    const chunking = fixedChunking('c', 250);
    const empty = evaluate({ corpus, chunking, gold, run: runOf('c', { q1: [] }) }, options);
    expect(empty.results[0]?.iouChars).toBe(0);
    const missed = evaluate({ corpus, chunking, gold, run: runOf('c', { q1: ['c:0'] }) }, options);
    expect(missed.results[0]?.iouChars).toBe(0);
  });

  it('pays for overlapped text twice, like the budget does', () => {
    const chunking = chunkingOf(
      'windows',
      [
        [0, 600],
        [400, 1000],
      ],
      'allowed',
    );
    const run = runOf('windows', { q1: ['windows:0', 'windows:400'] });
    const result = evaluate({ corpus, chunking, gold, run }, { ...options, cutoff: { type: 'rank', k: 2 } });
    expect(result.results[0]?.coverage).toBe(1);
    expect(result.results[0]?.iouChars).toBeCloseTo(40 / 1200, 10);
  });

  it('can decide a comparison, and separates chunkers that tie on coverage', () => {
    const tight = chunkingOf('tight', [
      [0, 450],
      [450, 550],
      [550, 1000],
    ]);
    const loose = chunkingOf('loose', [
      [0, 300],
      [300, 700],
      [700, 1000],
    ]);
    const comparison = compareChunkings(
      {
        corpus,
        gold,
        candidates: [
          { chunking: loose, run: runOf('loose', { q1: ['loose:300'] }) },
          { chunking: tight, run: runOf('tight', { q1: ['tight:450'] }) },
        ],
      },
      {
        cutoff: { type: 'charBudget', budget: 400, onOverflow: 'stop' },
        spanAggregation: 'micro',
        coverageThreshold: 1,
        metric: 'meanIouChars',
        minMargin: 0.02,
      },
    );
    expect(comparison.entries.map((entry) => entry.summary.meanCoverage)).toEqual([1, 1]);
    expect(comparison.ranking).toEqual(['tight', 'loose']);
    expect(comparison.entries[0]?.score).toBeCloseTo(0.4, 10);
    expect(comparison.entries[1]?.score).toBeCloseTo(0.1, 10);
  });
});

describe('compareJson', () => {
  async function recorded(extra: Record<string, unknown> = {}): Promise<string> {
    return JSON.stringify({ ...(await buildCandidates(input)), options: budgeted, ...extra });
  }

  it('scores a recorded comparison and exits 0 when it ranked', async () => {
    const outcome = compareJson(await recorded());
    expect(outcome.exitCode).toBe(0);
    const output = JSON.parse(outcome.output);
    expect(output.verdict).toBe('ranked');
    expect(output.ranking).toEqual(['sentences', 'fixed-70']);
    expect(output.entries[0].summary.meanCoverage).toBe(1);
    expect(output.entries[0].results).toBeUndefined();
  });

  it('includes per query results only when detail is asked for', async () => {
    const output = JSON.parse(compareJson(await recorded({ detail: true })).output);
    expect(output.entries[0].results.map((result: { queryId: string }) => result.queryId)).toEqual([
      'refunds',
      'passwords',
      'lockout',
    ]);
  });

  it('exits 2, not 1, when the comparison refused to rank', async () => {
    const outcome = compareJson(await recorded({ options: { ...budgeted, minMargin: 0.9 } }));
    expect(outcome.exitCode).toBe(2);
    const output = JSON.parse(outcome.output);
    expect(output.verdict).toBe('refused');
    expect(output.ranking).toBeNull();
    expect(output.refusal.code).toBe('margin_too_small');
    expect(output.entries).toHaveLength(2);
  });

  it('exits 1 with the refusal code when the input cannot be scored', async () => {
    const outcome = compareJson(await recorded({ options: { ...budgeted, coverageThreshold: 0 } }));
    expect(outcome.exitCode).toBe(1);
    expect(JSON.parse(outcome.output).error.code).toBe('options_bad_threshold');
  });

  it('exits 1 on text that is not JSON, not an object, or missing a field', async () => {
    expect(JSON.parse(compareJson('{nope').output).error.code).toBe('json_invalid');
    expect(JSON.parse(compareJson('[1]').output).error.code).toBe('json_not_an_object');
    const built = await buildCandidates(input);
    const missing = compareJson(JSON.stringify({ ...built }));
    expect(missing.exitCode).toBe(1);
    expect(JSON.parse(missing.output).error.code).toBe('json_missing_field');
    expect(JSON.parse(missing.output).error.message).toContain('"options"');
  });

  it('exits 1 instead of throwing on fields of the wrong shape', async () => {
    const outcome = compareJson(await recorded({ candidates: [{}, {}] }));
    expect(outcome.exitCode).toBe(1);
    expect(JSON.parse(outcome.output).error.code).toBe('json_bad_shape');
  });
});
