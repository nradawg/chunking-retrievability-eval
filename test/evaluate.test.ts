import { describe, expect, it } from 'vitest';
import { evaluate, type EvaluateOptions } from '../src/index.js';
import { chunkingOf, corpus, goldOf, naiveChunkIdRecallAt, runOf, straddle } from './fixtures.js';

const atRank = (k: number): EvaluateOptions => ({
  cutoff: { type: 'rank', k },
  spanAggregation: 'micro',
  coverageThreshold: 1,
});

const atBudget = (budget: number, onOverflow: 'stop' | 'skip'): EvaluateOptions => ({
  cutoff: { type: 'charBudget', budget, onOverflow },
  spanAggregation: 'micro',
  coverageThreshold: 1,
});

describe('the bug this package exists to remove', () => {
  it('chunk id recall calls both chunkings perfect at k=1 on the same straddled span', () => {
    // The gold answer sits across the 500 boundary, so neither chunking can
    // deliver it from one chunk. Chunk id recall does not notice, because the
    // gold span was labelled with whichever chunk overlapped it most and that
    // chunk is ranked first in both runs.
    expect(
      naiveChunkIdRecallAt(straddle.coarse, straddle.gold, straddle.coarseRun, 1),
    ).toBe(1);
    expect(naiveChunkIdRecallAt(straddle.fine, straddle.gold, straddle.fineRun, 1)).toBe(1);
  });

  it('span coverage reports half the answer arrived, for both', () => {
    const coarse = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      atRank(1),
    );
    const fine = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      atRank(1),
    );
    expect(coarse.summary.meanCoverage).toBe(0.5);
    expect(fine.summary.meanCoverage).toBe(0.5);
  });

  it('the two runs share no chunk ids at all, which is why recall is not comparable', () => {
    const coarseIds = new Set(straddle.coarse.chunks.map((chunk) => chunk.id));
    const fineIds = new Set(straddle.fine.chunks.map((chunk) => chunk.id));
    const shared = [...coarseIds].filter((id) => fineIds.has(id));
    expect(shared).toEqual([]);
  });

  it('equal k hides the difference that equal delivered text exposes', () => {
    // At k=2 both chunkings deliver the whole span, so top k says they tie.
    const coarseAtK = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      atRank(2),
    );
    const fineAtK = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      atRank(2),
    );
    expect(coarseAtK.summary.meanCoverage).toBe(1);
    expect(fineAtK.summary.meanCoverage).toBe(1);
    // They tie only because the coarse chunking was handed twice the context.
    expect(coarseAtK.summary.meanDeliveredChars).toBe(1000);
    expect(fineAtK.summary.meanDeliveredChars).toBe(500);

    // Give both the same 600 characters and the tie disappears.
    const coarseAtBudget = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      atBudget(600, 'stop'),
    );
    const fineAtBudget = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      atBudget(600, 'stop'),
    );
    expect(coarseAtBudget.summary.meanCoverage).toBe(0.5);
    expect(fineAtBudget.summary.meanCoverage).toBe(1);
    expect(coarseAtBudget.summary.meanDeliveredChars).toBe(500);
    expect(fineAtBudget.summary.meanDeliveredChars).toBe(500);
  });

  it('a chunker that emits the whole document wins on coverage and loses on density', () => {
    const wholeDoc = chunkingOf('whole-doc', [[0, 1000]]);
    const result = evaluate(
      {
        corpus,
        chunking: wholeDoc,
        gold: straddle.gold,
        run: runOf('whole-doc', { q1: ['whole-doc:0'] }),
      },
      atRank(1),
    );
    expect(result.summary.meanCoverage).toBe(1);
    expect(result.summary.meanPrecisionChars).toBeCloseTo(0.04, 10);
    expect(result.summary.meanDeliveredChars).toBe(1000);
  });
});

describe('span level results', () => {
  const options = atRank(1);

  it('counts the chunk boundary sitting inside the gold span', () => {
    const result = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      options,
    );
    expect(result.results[0].spans[0].interiorBoundaries).toBe(1);
  });

  it('reports the floor on k that the boundary imposes', () => {
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      options,
    );
    expect(result.results[0].spans[0].minChunks).toBe(2);
  });

  it('reports one chunk and no interior boundary for a span inside a single chunk', () => {
    const gold = goldOf({ q1: [[100, 200]] });
    const result = evaluate(
      {
        corpus,
        chunking: straddle.coarse,
        gold,
        run: runOf('fixed-500', { q1: ['fixed-500:0'] }),
      },
      options,
    );
    expect(result.results[0].spans[0].minChunks).toBe(1);
    expect(result.results[0].spans[0].interiorBoundaries).toBe(0);
  });

  it('merges two adjacent chunks into one fragment', () => {
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      atRank(2),
    );
    const span = result.results[0].spans[0];
    expect(span.coverage).toBe(1);
    expect(span.fragments).toBe(1);
    expect(span.whole).toBe(true);
  });

  it('counts two fragments when the delivered pieces are not adjacent', () => {
    const gold = goldOf({ q1: [[200, 800]] });
    const run = runOf('fixed-250', { q1: ['fixed-250:0', 'fixed-250:750'] });
    const result = evaluate({ corpus, chunking: straddle.fine, gold, run }, atRank(2));
    const span = result.results[0].spans[0];
    expect(span.fragments).toBe(2);
    expect(span.coveredChars).toBe(100);
    expect(span.coverage).toBeCloseTo(100 / 600, 10);
    expect(span.whole).toBe(false);
  });

  it('never reports full coverage with more than one fragment', () => {
    const gold = goldOf({ q1: [[200, 800]] });
    const run = runOf('fixed-250', {
      q1: ['fixed-250:0', 'fixed-250:250', 'fixed-250:500', 'fixed-250:750'],
    });
    const result = evaluate({ corpus, chunking: straddle.fine, gold, run }, atRank(4));
    const span = result.results[0].spans[0];
    expect(span.coverage).toBe(1);
    expect(span.fragments).toBe(1);
  });

  it('reports the rank at which the first and last gold characters arrive', () => {
    const run = runOf('fixed-250', {
      q1: ['fixed-250:0', 'fixed-250:250', 'fixed-250:500', 'fixed-250:750'],
    });
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run },
      atRank(1),
    );
    const span = result.results[0].spans[0];
    expect(span.coverage).toBe(0);
    expect(span.firstCoveredRank).toBe(2);
    expect(span.fullyCoveredRank).toBe(3);
  });

  it('separates a cutoff problem from a retrieval problem through the ceiling', () => {
    const run = runOf('fixed-250', {
      q1: ['fixed-250:0', 'fixed-250:250', 'fixed-250:500', 'fixed-250:750'],
    });
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run },
      atRank(1),
    );
    expect(result.summary.meanCoverage).toBe(0);
    expect(result.summary.ceilingMeanCoverage).toBe(1);
  });

  it('leaves the ranks null when the gold span is never retrieved', () => {
    const run = runOf('fixed-250', { q1: ['fixed-250:0', 'fixed-250:750'] });
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run },
      atRank(2),
    );
    const span = result.results[0].spans[0];
    expect(span.firstCoveredRank).toBeNull();
    expect(span.fullyCoveredRank).toBeNull();
    expect(span.ceilingCoverage).toBe(0);
  });
});

describe('unreachable gold text', () => {
  const stripped = chunkingOf('stripped', [
    [0, 400],
    [600, 1000],
  ]);

  it('charges the whole span as unreachable when no chunk contains it', () => {
    const gold = goldOf({ q1: [[450, 550]] });
    const run = runOf('stripped', { q1: ['stripped:0', 'stripped:600'] });
    const result = evaluate({ corpus, chunking: stripped, gold, run }, atRank(2));
    const span = result.results[0].spans[0];
    expect(span.unreachableChars).toBe(100);
    expect(span.coverage).toBe(0);
    expect(span.ceilingCoverage).toBe(0);
    expect(result.summary.unreachableSpanRate).toBe(1);
  });

  it('charges only the part that fell in the gap', () => {
    const gold = goldOf({ q1: [[350, 450]] });
    const run = runOf('stripped', { q1: ['stripped:0'] });
    const result = evaluate({ corpus, chunking: stripped, gold, run }, atRank(1));
    expect(result.results[0].spans[0].unreachableChars).toBe(50);
    expect(result.results[0].spans[0].coverage).toBe(0.5);
  });

  it('reports zero unreachable characters for a chunking that covers the document', () => {
    const result = evaluate(
      { corpus, chunking: straddle.fine, gold: straddle.gold, run: straddle.fineRun },
      atRank(4),
    );
    expect(result.summary.unreachableSpanRate).toBe(0);
  });
});

describe('character budget admission', () => {
  const gapped = chunkingOf('gapped', [
    [0, 700],
    [700, 900],
    [900, 1000],
  ]);
  const gold = goldOf({ q1: [[750, 800]] });
  const run = runOf('gapped', { q1: ['gapped:0', 'gapped:700', 'gapped:900'] });

  it('stops at the first chunk that does not fit', () => {
    const result = evaluate({ corpus, chunking: gapped, gold, run }, atBudget(500, 'stop'));
    expect(result.results[0].admittedChunks).toEqual([]);
    expect(result.results[0].coverage).toBe(0);
  });

  it('skips the oversized chunk and keeps filling', () => {
    const result = evaluate({ corpus, chunking: gapped, gold, run }, atBudget(500, 'skip'));
    expect(result.results[0].admittedChunks).toEqual(['gapped:700', 'gapped:900']);
    expect(result.results[0].coverage).toBe(1);
    expect(result.results[0].deliveredChars).toBe(300);
  });

  it('admits a chunk that fills the budget exactly', () => {
    const result = evaluate({ corpus, chunking: gapped, gold, run }, atBudget(700, 'stop'));
    expect(result.results[0].admittedChunks).toEqual(['gapped:0']);
  });

  it('charges overlapped text once per chunk and credits it once', () => {
    const windows = chunkingOf(
      'windows',
      [
        [0, 600],
        [400, 1000],
      ],
      'allowed',
    );
    const overlapGold = goldOf({ q1: [[500, 550]] });
    const overlapRun = runOf('windows', { q1: ['windows:0', 'windows:400'] });
    const result = evaluate(
      { corpus, chunking: windows, gold: overlapGold, run: overlapRun },
      atBudget(1200, 'stop'),
    );
    expect(result.results[0].deliveredChars).toBe(1200);
    expect(result.results[0].uniqueChars).toBe(1000);
    expect(result.results[0].duplicateChars).toBe(200);
    expect(result.results[0].coverage).toBe(1);
  });

  it('lets duplicated text push a useful chunk out of the budget', () => {
    const windows = chunkingOf(
      'windows',
      [
        [0, 600],
        [400, 1000],
      ],
      'allowed',
    );
    const overlapGold = goldOf({ q1: [[900, 950]] });
    const overlapRun = runOf('windows', { q1: ['windows:0', 'windows:400'] });
    const result = evaluate(
      { corpus, chunking: windows, gold: overlapGold, run: overlapRun },
      atBudget(1000, 'stop'),
    );
    // 600 characters of the first window fit, the second needs 600 more and
    // only 400 of them are new, but the prompt pays for all 600.
    expect(result.results[0].admittedChunks).toEqual(['windows:0']);
    expect(result.results[0].coverage).toBe(0);
  });

  it('admits the whole ranked list when k exceeds its length', () => {
    const result = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      atRank(99),
    );
    expect(result.results[0].admittedChunks).toHaveLength(2);
  });

  it('scores an empty ranked list as zero rather than throwing', () => {
    const result = evaluate(
      {
        corpus,
        chunking: straddle.coarse,
        gold: straddle.gold,
        run: runOf('fixed-500', { q1: [] }),
      },
      atRank(5),
    );
    expect(result.results[0].coverage).toBe(0);
    expect(result.results[0].deliveredChars).toBe(0);
    expect(result.results[0].precisionChars).toBe(0);
  });
});

describe('span aggregation', () => {
  const gold = goldOf({
    q1: [
      [0, 100],
      [900, 910],
    ],
  });
  const run = runOf('fixed-500', { q1: ['fixed-500:0'] });
  const base = { corpus, chunking: straddle.coarse, gold, run };

  it('all takes the worst span, because every piece of evidence is needed', () => {
    const result = evaluate(base, { ...atRank(1), spanAggregation: 'all' });
    expect(result.results[0].coverage).toBe(0);
  });

  it('any takes the best span, because one piece is enough', () => {
    const result = evaluate(base, { ...atRank(1), spanAggregation: 'any' });
    expect(result.results[0].coverage).toBe(1);
  });

  it('micro weights by characters, so it lands nowhere near the mean of ratios', () => {
    const result = evaluate(base, { ...atRank(1), spanAggregation: 'micro' });
    expect(result.results[0].coverage).toBeCloseTo(100 / 110, 10);
    expect(result.results[0].coverage).not.toBeCloseTo(0.5, 3);
  });

  it('agrees across all three policies when every span is fully covered', () => {
    const covered = goldOf({ q1: [[0, 100]] });
    const inputs = { corpus, chunking: straddle.coarse, gold: covered, run };
    for (const policy of ['all', 'any', 'micro'] as const) {
      expect(evaluate(inputs, { ...atRank(1), spanAggregation: policy }).results[0].coverage).toBe(1);
    }
  });
});

describe('thresholds and density', () => {
  it('counts a query at exactly the threshold as retrieved', () => {
    const result = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      { ...atRank(1), coverageThreshold: 0.5 },
    );
    expect(result.results[0].coverage).toBe(0.5);
    expect(result.results[0].meetsThreshold).toBe(true);
    expect(result.summary.thresholdRate).toBe(1);
  });

  it('counts a query just under the threshold as missed', () => {
    const result = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      { ...atRank(1), coverageThreshold: 0.51 },
    );
    expect(result.results[0].meetsThreshold).toBe(false);
    expect(result.summary.thresholdRate).toBe(0);
  });

  it('reports signal density as covered gold over delivered characters', () => {
    const result = evaluate(
      { corpus, chunking: straddle.coarse, gold: straddle.gold, run: straddle.coarseRun },
      atRank(1),
    );
    expect(result.results[0].precisionChars).toBeCloseTo(20 / 500, 10);
  });

  it('averages over queries rather than over spans in the macro summary', () => {
    const gold = goldOf({
      q1: [[0, 100]],
      q2: [
        [900, 910],
        [910, 920],
      ],
    });
    const run = runOf('fixed-500', { q1: ['fixed-500:0'], q2: [] });
    const result = evaluate({ corpus, chunking: straddle.coarse, gold, run }, atRank(1));
    expect(result.summary.queries).toBe(2);
    expect(result.summary.spans).toBe(3);
    expect(result.summary.meanCoverage).toBe(0.5);
  });
});

describe('multiple documents', () => {
  it('keeps each document in its own coordinate space', () => {
    const twoDocs = {
      offsetUnit: 'utf16' as const,
      documents: [
        { id: 'a', length: 500 },
        { id: 'b', length: 500 },
      ],
    };
    const chunking = {
      id: 'per-doc',
      offsetUnit: 'utf16' as const,
      overlap: 'none' as const,
      chunks: [
        { id: 'a0', docId: 'a', start: 0, end: 500 },
        { id: 'b0', docId: 'b', start: 0, end: 500 },
      ],
    };
    const gold = goldOf({ q1: [{ docId: 'b', start: 100, end: 200 }] });
    const run = runOf('per-doc', { q1: ['a0'] });
    const result = evaluate({ corpus: twoDocs, chunking, gold, run }, atRank(1));
    // Chunk a0 covers characters 100 to 200 of document a, which must not count
    // toward a gold span at the same offsets in document b.
    expect(result.results[0].coverage).toBe(0);
    expect(result.results[0].spans[0].unreachableChars).toBe(0);
  });

  it('scores a gold span in a document the run never touched as zero', () => {
    const twoDocs = {
      offsetUnit: 'utf16' as const,
      documents: [
        { id: 'a', length: 500 },
        { id: 'b', length: 500 },
      ],
    };
    const chunking = {
      id: 'per-doc',
      offsetUnit: 'utf16' as const,
      overlap: 'none' as const,
      chunks: [
        { id: 'a0', docId: 'a', start: 0, end: 500 },
        { id: 'b0', docId: 'b', start: 0, end: 500 },
      ],
    };
    const gold = goldOf({
      q1: [
        { docId: 'a', start: 10, end: 20 },
        { docId: 'b', start: 10, end: 20 },
      ],
    });
    const run = runOf('per-doc', { q1: ['a0'] });
    const result = evaluate({ corpus: twoDocs, chunking, gold, run }, {
      ...atRank(1),
      spanAggregation: 'all',
    });
    expect(result.results[0].coverage).toBe(0);
    expect(result.results[0].spans[0].coverage).toBe(1);
    expect(result.results[0].spans[1].coverage).toBe(0);
  });
});
