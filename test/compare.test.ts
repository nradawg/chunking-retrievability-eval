import { describe, expect, it } from 'vitest';
import {
  ChunkingEvalError,
  compareChunkings,
  detectLeakage,
  winnerOf,
  type CompareOptions,
} from '../src/index.js';
import { chunkingOf, corpus, fixedChunking, goldOf, runOf, straddle } from './fixtures.js';

const budgeted: CompareOptions = {
  cutoff: { type: 'charBudget', budget: 600, onOverflow: 'stop' },
  spanAggregation: 'micro',
  coverageThreshold: 1,
  metric: 'meanCoverage',
  minMargin: 0.02,
};

const candidates = [
  { chunking: straddle.coarse, run: straddle.coarseRun },
  { chunking: straddle.fine, run: straddle.fineRun },
];

function failure(fn: () => unknown): ChunkingEvalError {
  try {
    fn();
  } catch (error) {
    if (error instanceof ChunkingEvalError) return error;
    throw error;
  }
  throw new Error('expected the call to be refused, but it returned');
}

describe('cutoff comparability', () => {
  it('refuses to rank on top k when the chunkings deliver different amounts of text', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, cutoff: { type: 'rank', k: 2 } },
    );
    expect(comparison.verdict).toBe('refused');
    expect(comparison.refusal?.code).toBe('incomparable_cutoff');
    expect(comparison.refusal?.message).toContain('1000.0');
    expect(comparison.refusal?.message).toContain('500.0');
    expect(comparison.ranking).toBeNull();
  });

  it('still exposes every evaluation when it refuses', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, cutoff: { type: 'rank', k: 2 } },
    );
    expect(comparison.entries).toHaveLength(2);
    expect(comparison.entries.every((entry) => entry.summary.meanCoverage === 1)).toBe(true);
  });

  it('accepts top k when the delivered text happens to match', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, cutoff: { type: 'rank', k: 1 }, minMargin: 0 },
    );
    // One chunk each: 500 characters from the coarse chunking, 250 from the
    // fine one, still a ratio of 2.
    expect(comparison.refusal?.code).toBe('incomparable_cutoff');

    const evened = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, cutoff: { type: 'rank', k: 1 }, minMargin: 0, maxDeliveredCharRatio: 2 },
    );
    expect(evened.verdict).toBe('ranked');
  });

  it('ranks under a character budget, where the fine chunking earns the win', () => {
    const comparison = compareChunkings({ corpus, gold: straddle.gold, candidates }, budgeted);
    expect(comparison.verdict).toBe('ranked');
    expect(comparison.ranking).toEqual(['fixed-250', 'fixed-500']);
    expect(winnerOf(comparison)).toBe('fixed-250');
  });

  it('gives both chunkings the same delivered characters under a budget', () => {
    const comparison = compareChunkings({ corpus, gold: straddle.gold, candidates }, budgeted);
    const delivered = comparison.entries.map((entry) => entry.summary.meanDeliveredChars);
    expect(new Set(delivered).size).toBe(1);
  });
});

describe('annotation leakage', () => {
  const derivedGold = goldOf(
    {
      q1: [[0, 500]],
      q2: [[500, 1000]],
    },
    'fixed-500',
  );

  it('flags a gold set that names the chunker it came from', () => {
    const report = detectLeakage(corpus, straddle.coarse, derivedGold);
    expect(report.declaredDerivedFrom).toBe(true);
    expect(report.suspected).toBe(true);
    expect(report.reasons.join(' ')).toContain('derivedFrom');
  });

  it('flags gold spans that are literally the chunks, even with no declaration', () => {
    const undeclared = goldOf({ q1: [[0, 500]], q2: [[500, 1000]] });
    const report = detectLeakage(corpus, straddle.coarse, undeclared);
    expect(report.declaredDerivedFrom).toBe(false);
    expect(report.exactChunkMatches).toBe(2);
    expect(report.suspected).toBe(true);
  });

  it('does not flag the same gold spans against a chunker that splits them', () => {
    const undeclared = goldOf({ q1: [[0, 500]], q2: [[500, 1000]] });
    const report = detectLeakage(corpus, straddle.fine, undeclared);
    expect(report.exactChunkMatches).toBe(0);
    // The endpoints do land on 250 boundaries, but only four of them and the
    // baseline for a fine grained chunker is not negligible, so the count stays
    // under the noise floor.
    expect(report.suspected).toBe(false);
  });

  it('divides endpoint alignment by boundary density, so fine chunkers are not punished', () => {
    const fine = fixedChunking('fine-10', 10);
    const aligned = goldOf({
      q1: [[100, 120]],
      q2: [[200, 220]],
      q3: [[300, 320]],
      q4: [[400, 420]],
      q5: [[500, 520]],
    });
    const report = detectLeakage(corpus, fine, aligned);
    expect(report.exactChunkMatches).toBe(0);
    expect(report.alignedEndpoints).toBe(5);
    expect(report.expectedAlignedByChance).toBeCloseTo(0.05, 10);
    expect(report.alignmentRatio).toBeCloseTo(100, 6);
    expect(report.suspected).toBe(true);
  });

  it('clears the same fine chunker when the gold spans ignore its boundaries', () => {
    const fine = fixedChunking('fine-10', 10);
    const unaligned = goldOf({
      q1: [[103, 117]],
      q2: [[203, 217]],
      q3: [[303, 317]],
      q4: [[403, 417]],
      q5: [[503, 517]],
    });
    const report = detectLeakage(corpus, fine, unaligned);
    expect(report.alignedEndpoints).toBe(0);
    // Below the chance baseline rather than at it: this chunker has boundaries
    // everywhere and the annotation still managed to miss all of them.
    expect(report.alignmentRatio).toBe(0);
    expect(report.suspected).toBe(false);
  });

  it('treats a couple of accidental alignments as noise', () => {
    const fine = fixedChunking('fine-10', 10);
    const mostlyUnaligned = goldOf({
      q1: [[100, 120]],
      q2: [[200, 220]],
      q3: [[303, 317]],
      q4: [[403, 417]],
    });
    const report = detectLeakage(corpus, fine, mostlyUnaligned);
    expect(report.alignedEndpoints).toBe(2);
    expect(report.suspected).toBe(false);
  });

  it('refuses to rank when the leading chunking is the leakage suspect', () => {
    const comparison = compareChunkings(
      {
        corpus,
        gold: derivedGold,
        candidates: [
          {
            chunking: straddle.coarse,
            run: runOf('fixed-500', { q1: ['fixed-500:0'], q2: ['fixed-500:500'] }),
          },
          {
            chunking: straddle.fine,
            run: runOf('fixed-250', {
              q1: ['fixed-250:0', 'fixed-250:250'],
              q2: ['fixed-250:500', 'fixed-250:750'],
            }),
          },
        ],
      },
      { ...budgeted, cutoff: { type: 'charBudget', budget: 500, onOverflow: 'stop' } },
    );
    expect(comparison.verdict).toBe('refused');
    expect(comparison.refusal?.code).toBe('annotation_leakage');
    expect(comparison.refusal?.message).toContain('fixed-500');
  });

  it('the leaked chunker really does score at its ceiling, which is the point', () => {
    const comparison = compareChunkings(
      {
        corpus,
        gold: derivedGold,
        candidates: [
          {
            chunking: straddle.coarse,
            run: runOf('fixed-500', { q1: ['fixed-500:0'], q2: ['fixed-500:500'] }),
          },
          {
            chunking: straddle.fine,
            run: runOf('fixed-250', {
              q1: ['fixed-250:0', 'fixed-250:250'],
              q2: ['fixed-250:500', 'fixed-250:750'],
            }),
          },
        ],
      },
      { ...budgeted, cutoff: { type: 'charBudget', budget: 500, onOverflow: 'stop' } },
    );
    const coarse = comparison.entries.find((entry) => entry.chunkingId === 'fixed-500');
    const fine = comparison.entries.find((entry) => entry.chunkingId === 'fixed-250');
    expect(coarse?.summary.meanCoverage).toBe(1);
    expect(coarse?.summary.wholeSpanRate).toBe(1);
    // The alternative needs two chunks for every answer and the budget only
    // buys two, so it ties on coverage and loses every tie breaker that a
    // chunk id harness would have reported.
    expect(fine?.summary.meanCoverage).toBe(1);
    expect(coarse?.leakage.suspected).toBe(true);
    expect(fine?.leakage.suspected).toBe(false);
  });

  it('does not refuse when the suspect is not the one leading', () => {
    const comparison = compareChunkings(
      {
        corpus,
        gold: derivedGold,
        candidates: [
          { chunking: straddle.coarse, run: runOf('fixed-500', { q1: [], q2: [] }) },
          {
            chunking: straddle.fine,
            run: runOf('fixed-250', {
              q1: ['fixed-250:0', 'fixed-250:250'],
              q2: ['fixed-250:500', 'fixed-250:750'],
            }),
          },
        ],
      },
      { ...budgeted, cutoff: { type: 'charBudget', budget: 500, onOverflow: 'stop' } },
    );
    expect(comparison.verdict).toBe('ranked');
    expect(winnerOf(comparison)).toBe('fixed-250');
    const coarse = comparison.entries.find((entry) => entry.chunkingId === 'fixed-500');
    expect(coarse?.leakage.suspected).toBe(true);
  });
});

describe('margin', () => {
  const gold = goldOf({ q1: [[100, 200]] });
  const wide = chunkingOf('wide', [
    [0, 600],
    [600, 1000],
  ]);

  it('refuses a lead smaller than the margin the caller would defend', () => {
    const comparison = compareChunkings(
      {
        corpus,
        gold,
        candidates: [
          { chunking: straddle.coarse, run: runOf('fixed-500', { q1: ['fixed-500:0'] }) },
          { chunking: wide, run: runOf('wide', { q1: ['wide:0'] }) },
        ],
      },
      { ...budgeted, cutoff: { type: 'charBudget', budget: 600, onOverflow: 'stop' } },
    );
    expect(comparison.verdict).toBe('refused');
    expect(comparison.refusal?.code).toBe('margin_too_small');
    expect(comparison.entries[0].score).toBe(comparison.entries[1].score);
  });

  it('ranks the same tie once the caller says any lead counts', () => {
    const comparison = compareChunkings(
      {
        corpus,
        gold,
        candidates: [
          { chunking: straddle.coarse, run: runOf('fixed-500', { q1: ['fixed-500:0'] }) },
          { chunking: wide, run: runOf('wide', { q1: ['wide:0'] }) },
        ],
      },
      {
        ...budgeted,
        cutoff: { type: 'charBudget', budget: 600, onOverflow: 'stop' },
        minMargin: 0,
      },
    );
    expect(comparison.verdict).toBe('ranked');
  });

  it('breaks a score tie by id so the ordering is deterministic', () => {
    const first = compareChunkings(
      {
        corpus,
        gold,
        candidates: [
          { chunking: straddle.coarse, run: runOf('fixed-500', { q1: ['fixed-500:0'] }) },
          { chunking: wide, run: runOf('wide', { q1: ['wide:0'] }) },
        ],
      },
      { ...budgeted, minMargin: 0 },
    );
    const second = compareChunkings(
      {
        corpus,
        gold,
        candidates: [
          { chunking: wide, run: runOf('wide', { q1: ['wide:0'] }) },
          { chunking: straddle.coarse, run: runOf('fixed-500', { q1: ['fixed-500:0'] }) },
        ],
      },
      { ...budgeted, minMargin: 0 },
    );
    expect(first.ranking).toEqual(second.ranking);
  });
});

describe('winnerOf', () => {
  it('throws rather than reading a winner out of a refused comparison', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, cutoff: { type: 'rank', k: 2 } },
    );
    const error = failure(() => winnerOf(comparison));
    expect(error.code).toBe('comparison_refused');
    expect(error.message).toContain('Top k counts chunks, not text');
  });
});

describe('comparison input', () => {
  it('refuses a comparison with one candidate', () => {
    const error = failure(() =>
      compareChunkings({ corpus, gold: straddle.gold, candidates: [candidates[0]] }, budgeted),
    );
    expect(error.code).toBe('compare_too_few_candidates');
  });

  it('refuses two candidates that share a chunking id', () => {
    const error = failure(() =>
      compareChunkings(
        { corpus, gold: straddle.gold, candidates: [candidates[0], candidates[0]] },
        budgeted,
      ),
    );
    expect(error.code).toBe('compare_duplicate_chunking');
  });

  it('refuses a missing minMargin', () => {
    const error = failure(() =>
      compareChunkings(
        { corpus, gold: straddle.gold, candidates },
        { ...budgeted, minMargin: undefined as never },
      ),
    );
    expect(error.code).toBe('compare_bad_margin');
    expect(error.message).toContain('no default');
  });

  it('refuses an unknown ranking metric', () => {
    const error = failure(() =>
      compareChunkings(
        { corpus, gold: straddle.gold, candidates },
        { ...budgeted, metric: 'f1' as never },
      ),
    );
    expect(error.code).toBe('compare_bad_metric');
  });

  it('refuses a delivered character ratio below one', () => {
    const error = failure(() =>
      compareChunkings(
        { corpus, gold: straddle.gold, candidates },
        { ...budgeted, maxDeliveredCharRatio: 0.5 },
      ),
    );
    expect(error.code).toBe('compare_bad_delivered_ratio');
  });

  it('scores on the metric the caller chose', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, metric: 'thresholdRate' },
    );
    expect(comparison.metric).toBe('thresholdRate');
    for (const entry of comparison.entries) {
      expect(entry.score).toBe(entry.summary.thresholdRate);
    }
  });

  it('ranks differently on whole span rate than on mean coverage', () => {
    const comparison = compareChunkings(
      { corpus, gold: straddle.gold, candidates },
      { ...budgeted, metric: 'wholeSpanRate' },
    );
    expect(comparison.entries[0].chunkingId).toBe('fixed-250');
    expect(comparison.entries[0].summary.wholeSpanRate).toBe(1);
    expect(comparison.entries[1].summary.wholeSpanRate).toBe(0);
  });
});
