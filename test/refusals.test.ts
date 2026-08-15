import { describe, expect, it } from 'vitest';
import { ChunkingEvalError, evaluate, type EvaluateOptions } from '../src/index.js';
import { chunkingOf, corpus, corpusOf, goldOf, runOf, straddle } from './fixtures.js';

const options: EvaluateOptions = {
  cutoff: { type: 'rank', k: 5 },
  spanAggregation: 'micro',
  coverageThreshold: 1,
};

function failure(fn: () => unknown): ChunkingEvalError {
  try {
    fn();
  } catch (error) {
    if (error instanceof ChunkingEvalError) return error;
    throw error;
  }
  throw new Error('expected the call to be refused, but it returned');
}

describe('offset units', () => {
  it('refuses a gold set counted in code points against a UTF-16 corpus', () => {
    const gold = { ...straddle.gold, offsetUnit: 'codepoint' as const };
    const error = failure(() =>
      evaluate({ corpus, chunking: straddle.coarse, gold, run: straddle.coarseRun }, options),
    );
    expect(error.code).toBe('unit_mismatch');
    expect(error.message).toContain('codepoint');
    expect(error.message).toContain('utf16');
  });

  it('refuses a chunking counted in bytes against a UTF-16 corpus', () => {
    const chunking = { ...straddle.coarse, offsetUnit: 'byte' as const };
    const error = failure(() =>
      evaluate(
        { corpus, chunking, gold: straddle.gold, run: straddle.coarseRun },
        options,
      ),
    );
    expect(error.code).toBe('unit_mismatch');
  });
});

describe('corpus', () => {
  it('refuses an empty corpus', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus: { offsetUnit: 'utf16', documents: [] },
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('corpus_empty');
  });

  it('refuses a repeated document id', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus: corpusOf({ id: 'faq', length: 1000 }, { id: 'faq', length: 900 }),
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('corpus_duplicate_document');
  });

  it('refuses a zero length document', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus: corpusOf({ id: 'faq', length: 0 }),
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('corpus_bad_length');
  });

  it('refuses a fractional document length', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus: corpusOf({ id: 'faq', length: 999.5 }),
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('corpus_bad_length');
  });
});

describe('chunking', () => {
  it('refuses a chunk that runs past the end of its document', () => {
    const chunking = chunkingOf('over', [
      [0, 500],
      [500, 1200],
    ]);
    const error = failure(() =>
      evaluate(
        { corpus, chunking, gold: straddle.gold, run: runOf('over', { q1: ['over:0'] }) },
        options,
      ),
    );
    expect(error.code).toBe('chunking_out_of_bounds');
    expect(error.message).toContain('1000 units long');
  });

  it('refuses an empty chunk', () => {
    const chunking = chunkingOf('empty-chunk', [
      [0, 500],
      [500, 500],
    ]);
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking,
          gold: straddle.gold,
          run: runOf('empty-chunk', { q1: ['empty-chunk:0'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('chunking_empty_chunk');
  });

  it('refuses a chunking with no chunks', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: { id: 'none', offsetUnit: 'utf16', overlap: 'none', chunks: [] },
          gold: straddle.gold,
          run: runOf('none', { q1: [] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('chunking_empty');
  });

  it('refuses two chunks that share an id', () => {
    const chunking = {
      id: 'dupe',
      offsetUnit: 'utf16' as const,
      overlap: 'none' as const,
      chunks: [
        { id: 'c1', docId: 'faq', start: 0, end: 500 },
        { id: 'c1', docId: 'faq', start: 500, end: 1000 },
      ],
    };
    const error = failure(() =>
      evaluate(
        { corpus, chunking, gold: straddle.gold, run: runOf('dupe', { q1: ['c1'] }) },
        options,
      ),
    );
    expect(error.code).toBe('chunking_duplicate_chunk_id');
  });

  it('refuses a chunk in a document the corpus does not have', () => {
    const chunking = chunkingOf('elsewhere', [[0, 100]], 'none', 'other-doc');
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking,
          gold: straddle.gold,
          run: runOf('elsewhere', { q1: ['elsewhere:0'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('chunking_unknown_document');
  });

  it('refuses overlapping chunks from a chunking that declared none', () => {
    const chunking = chunkingOf('claims-disjoint', [
      [0, 600],
      [400, 1000],
    ]);
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking,
          gold: straddle.gold,
          run: runOf('claims-disjoint', { q1: ['claims-disjoint:0'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('chunking_declared_disjoint_but_overlaps');
    expect(error.message).toContain('200 characters');
  });

  it('accepts the same overlap once the chunking declares it', () => {
    const chunking = chunkingOf(
      'windows',
      [
        [0, 600],
        [400, 1000],
      ],
      'allowed',
    );
    const result = evaluate(
      {
        corpus,
        chunking,
        gold: straddle.gold,
        run: runOf('windows', { q1: ['windows:0', 'windows:400'] }),
      },
      options,
    );
    expect(result.summary.meanCoverage).toBe(1);
  });

  it('refuses a fractional chunk offset', () => {
    const chunking = {
      id: 'fractional',
      offsetUnit: 'utf16' as const,
      overlap: 'none' as const,
      chunks: [{ id: 'f0', docId: 'faq', start: 0, end: 12.5 }],
    };
    const error = failure(() =>
      evaluate(
        { corpus, chunking, gold: straddle.gold, run: runOf('fractional', { q1: [] }) },
        options,
      ),
    );
    expect(error.code).toBe('chunking_bad_offsets');
  });
});

describe('gold set', () => {
  it('refuses a zero length gold span', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[400, 400]] }),
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_empty_span');
  });

  it('refuses gold spans of one query that overlap', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({
            q1: [
              [100, 200],
              [150, 260],
            ],
          }),
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_overlapping_spans');
  });

  it('accepts gold spans of one query that merely touch', () => {
    const result = evaluate(
      {
        corpus,
        chunking: straddle.coarse,
        gold: goldOf({
          q1: [
            [100, 200],
            [200, 300],
          ],
        }),
        run: straddle.coarseRun,
      },
      options,
    );
    expect(result.summary.spans).toBe(2);
  });

  it('refuses a query with no spans, since silence is not the same as unanswerable', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: { offsetUnit: 'utf16', items: [{ queryId: 'q1', spans: [] }] },
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_no_spans');
  });

  it('refuses a duplicated query id', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: {
            offsetUnit: 'utf16',
            items: [
              { queryId: 'q1', spans: [{ docId: 'faq', start: 0, end: 10 }] },
              { queryId: 'q1', spans: [{ docId: 'faq', start: 20, end: 30 }] },
            ],
          },
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_duplicate_query');
  });

  it('refuses an empty gold set', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: { offsetUnit: 'utf16', items: [] },
          run: { chunkingId: 'fixed-500', items: [] },
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_empty');
  });

  it('refuses a gold span past the end of its document', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[900, 1100]] }),
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_out_of_bounds');
  });

  it('refuses a NaN gold offset instead of silently comparing false against it', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[Number.NaN, 500]] }),
          run: straddle.coarseRun,
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_bad_offsets');
  });

  it('refuses gold in a document the chunker never chunked', () => {
    const twoDocs = corpusOf({ id: 'faq', length: 1000 }, { id: 'appendix', length: 400 });
    const error = failure(() =>
      evaluate(
        {
          corpus: twoDocs,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [{ docId: 'appendix', start: 10, end: 20 }] }),
          run: runOf('fixed-500', { q1: [] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('gold_document_unchunked');
  });
});

describe('run', () => {
  it('refuses a run produced against a different chunking', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: { ...straddle.fineRun },
        },
        options,
      ),
    );
    expect(error.code).toBe('run_chunking_mismatch');
  });

  it('refuses a ranked chunk id the chunking never produced', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: runOf('fixed-500', { q1: ['fixed-500:0', 'stale:9'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('run_unknown_chunk');
  });

  it('refuses a repeated chunk in one ranked list', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: straddle.gold,
          run: runOf('fixed-500', { q1: ['fixed-500:0', 'fixed-500:0'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('run_duplicate_chunk');
  });

  it('refuses a missing query rather than scoring it as a zero', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[100, 200]], q2: [[300, 400]] }),
          run: runOf('fixed-500', { q1: ['fixed-500:0'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('run_missing_query');
  });

  it('accepts an explicitly empty ranked list for a query that returned nothing', () => {
    const result = evaluate(
      {
        corpus,
        chunking: straddle.coarse,
        gold: goldOf({ q1: [[100, 200]], q2: [[300, 400]] }),
        run: runOf('fixed-500', { q1: ['fixed-500:0'], q2: [] }),
      },
      options,
    );
    expect(result.summary.meanCoverage).toBe(0.5);
  });

  it('refuses a run entry for a query with no gold spans', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[100, 200]] }),
          run: runOf('fixed-500', { q1: ['fixed-500:0'], q9: ['fixed-500:500'] }),
        },
        options,
      ),
    );
    expect(error.code).toBe('run_extra_query');
  });

  it('refuses two run entries for the same query', () => {
    const error = failure(() =>
      evaluate(
        {
          corpus,
          chunking: straddle.coarse,
          gold: goldOf({ q1: [[100, 200]] }),
          run: {
            chunkingId: 'fixed-500',
            items: [
              { queryId: 'q1', ranked: ['fixed-500:0'] },
              { queryId: 'q1', ranked: ['fixed-500:500'] },
            ],
          },
        },
        options,
      ),
    );
    expect(error.code).toBe('run_duplicate_query');
  });
});

describe('options', () => {
  const base = {
    corpus,
    chunking: straddle.coarse,
    gold: straddle.gold,
    run: straddle.coarseRun,
  };

  it('refuses a coverage threshold of zero', () => {
    const error = failure(() => evaluate(base, { ...options, coverageThreshold: 0 }));
    expect(error.code).toBe('options_bad_threshold');
  });

  it('refuses a coverage threshold above one', () => {
    const error = failure(() => evaluate(base, { ...options, coverageThreshold: 1.5 }));
    expect(error.code).toBe('options_bad_threshold');
  });

  it('refuses a missing span aggregation', () => {
    const error = failure(() =>
      evaluate(base, { ...options, spanAggregation: undefined as never }),
    );
    expect(error.code).toBe('options_bad_aggregation');
    expect(error.message).toContain('no default');
  });

  it('refuses a rank cutoff of zero', () => {
    const error = failure(() => evaluate(base, { ...options, cutoff: { type: 'rank', k: 0 } }));
    expect(error.code).toBe('options_bad_k');
  });

  it('refuses a fractional k', () => {
    const error = failure(() => evaluate(base, { ...options, cutoff: { type: 'rank', k: 2.5 } }));
    expect(error.code).toBe('options_bad_k');
  });

  it('refuses a negative character budget', () => {
    const error = failure(() =>
      evaluate(base, {
        ...options,
        cutoff: { type: 'charBudget', budget: -1, onOverflow: 'stop' },
      }),
    );
    expect(error.code).toBe('options_bad_budget');
  });

  it('refuses a character budget with no overflow policy', () => {
    const error = failure(() =>
      evaluate(base, {
        ...options,
        cutoff: { type: 'charBudget', budget: 500, onOverflow: undefined as never },
      }),
    );
    expect(error.code).toBe('options_bad_overflow');
  });

  it('refuses an unknown cutoff type', () => {
    const error = failure(() =>
      evaluate(base, { ...options, cutoff: { type: 'topP' } as never }),
    );
    expect(error.code).toBe('options_bad_cutoff');
  });
});
