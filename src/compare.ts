/**
 * Comparison, leakage detection, and the refusal to declare a winner.
 *
 * Two failure modes make a chunking comparison say the wrong thing while every
 * individual number looks fine.
 *
 * The first is annotation leakage. If the gold spans were produced by taking
 * whatever the current chunker emitted and calling that the answer, then that
 * chunker splits zero gold spans, delivers every one of them whole at rank one,
 * and scores at its ceiling by construction. Every alternative scores below it,
 * and the ranking measures the annotation process rather than the chunkers.
 *
 * The second is an incomparable cutoff. Top k counts chunks, and a chunk is not
 * a fixed amount of text, so a chunker with larger chunks buys coverage at k
 * with context budget instead of with better boundaries. Comparing recall at
 * the same k across chunk sizes compares two different amounts of delivered
 * text and calls the difference a chunking result.
 *
 * Both are detected here, and both make the comparison refuse to rank.
 */

import {
  ChunkingEvalError,
  type Chunking,
  type Corpus,
  type Evaluation,
  type EvaluationSummary,
  type GoldSet,
  type Run,
  type SpanAggregation,
  type Cutoff,
} from './types.js';
import { evaluate, validateEvaluateOptions } from './evaluate.js';
import { resolveChunking, resolveCorpus, resolveGold, type ResolvedChunking } from './validate.js';

export interface LeakagePolicy {
  /** Fraction of gold spans that may be exactly equal to a chunk before the chunking is a suspect. */
  readonly maxExactChunkMatchRate: number;
  /** How far above the chance baseline the endpoint alignment rate may go. */
  readonly maxAlignmentRatio: number;
  /** Aligned spans below this count are treated as noise, since small gold sets align by accident. */
  readonly minAlignedSpans: number;
}

export const DEFAULT_LEAKAGE_POLICY: LeakagePolicy = {
  maxExactChunkMatchRate: 0.25,
  maxAlignmentRatio: 5,
  minAlignedSpans: 3,
};

export interface LeakageReport {
  readonly chunkingId: string;
  readonly goldSpans: number;
  /** Gold spans whose range is exactly some chunk's range. */
  readonly exactChunkMatches: number;
  /** Gold spans whose start and end both land on a chunk boundary. */
  readonly alignedEndpoints: number;
  readonly alignedRate: number;
  /** Aligned spans you would expect from this chunking's boundary density alone. */
  readonly expectedAlignedByChance: number;
  readonly alignmentRatio: number;
  /** The gold set names this chunking in derivedFrom. */
  readonly declaredDerivedFrom: boolean;
  readonly suspected: boolean;
  readonly reasons: readonly string[];
}

export type ComparisonMetric = 'meanCoverage' | 'thresholdRate' | 'wholeSpanRate' | 'meanIouChars';

export interface CompareOptions {
  readonly cutoff: Cutoff;
  readonly spanAggregation: SpanAggregation;
  readonly coverageThreshold: number;
  /** Which summary field decides the ranking. */
  readonly metric: ComparisonMetric;
  /** Smallest lead in that metric you would defend as real. No default. */
  readonly minMargin: number;
  /**
   * Only applies to rank cutoffs. When the chunkings deliver mean character
   * counts further apart than this ratio at the same k, the comparison refuses.
   */
  readonly maxDeliveredCharRatio?: number;
  readonly leakagePolicy?: LeakagePolicy;
}

export interface Candidate {
  readonly chunking: Chunking;
  readonly run: Run;
}

export interface ComparisonInput {
  readonly corpus: Corpus;
  readonly gold: GoldSet;
  readonly candidates: readonly Candidate[];
}

export interface ComparisonEntry {
  readonly chunkingId: string;
  readonly score: number;
  readonly summary: EvaluationSummary;
  readonly evaluation: Evaluation;
  readonly leakage: LeakageReport;
}

export interface ComparisonRefusal {
  readonly code: 'annotation_leakage' | 'incomparable_cutoff' | 'margin_too_small';
  readonly message: string;
}

export interface Comparison {
  readonly verdict: 'ranked' | 'refused';
  readonly metric: ComparisonMetric;
  /** Every candidate, sorted best first on the chosen metric, present even when refused. */
  readonly entries: readonly ComparisonEntry[];
  /** Chunking ids best first, or null when the comparison refused to rank. */
  readonly ranking: readonly string[] | null;
  readonly refusal: ComparisonRefusal | null;
}

const DEFAULT_MAX_DELIVERED_CHAR_RATIO = 1.25;

function scoreOf(summary: EvaluationSummary, metric: ComparisonMetric): number {
  if (metric === 'thresholdRate') return summary.thresholdRate;
  if (metric === 'wholeSpanRate') return summary.wholeSpanRate;
  if (metric === 'meanIouChars') return summary.meanIouChars;
  return summary.meanCoverage;
}

/**
 * Endpoint alignment expected from boundary density alone.
 *
 * A chunking with many small chunks has many boundaries, so some gold spans
 * land on them by accident and a raw alignment count would make every fine
 * grained chunker look like the annotation source. Dividing by the chance
 * baseline is what makes the signal about provenance instead of about chunk
 * size. A start offset can be any of the document's `length` positions and an
 * end offset any of the same count, so the chance both endpoints land on
 * boundaries is the product of the two densities.
 */
function chanceAlignment(chunking: ResolvedChunking, docId: string, docLength: number): number {
  const boundaries = chunking.boundariesByDoc.get(docId);
  if (boundaries === undefined || docLength === 0) return 0;
  let startPositions = 0;
  let endPositions = 0;
  for (const position of boundaries) {
    if (position <= docLength - 1) startPositions += 1;
    if (position >= 1) endPositions += 1;
  }
  return (startPositions / docLength) * (endPositions / docLength);
}

export function detectLeakage(
  corpus: Corpus,
  chunking: Chunking,
  gold: GoldSet,
  policy: LeakagePolicy = DEFAULT_LEAKAGE_POLICY,
): LeakageReport {
  const resolvedCorpus = resolveCorpus(corpus);
  const resolvedChunking = resolveChunking(resolvedCorpus, chunking);
  const resolvedGold = resolveGold(resolvedCorpus, gold);

  const exactRanges = new Map<string, Set<string>>();
  for (const [docId, chunks] of resolvedChunking.byDoc) {
    exactRanges.set(docId, new Set(chunks.map((chunk) => `${chunk.start}:${chunk.end}`)));
  }

  let goldSpans = 0;
  let exactChunkMatches = 0;
  let alignedEndpoints = 0;
  let expectedAlignedByChance = 0;

  for (const item of resolvedGold.items) {
    for (const span of item.spans) {
      goldSpans += 1;
      const ranges = exactRanges.get(span.docId);
      if (ranges !== undefined && ranges.has(`${span.start}:${span.end}`)) exactChunkMatches += 1;

      const boundaries = resolvedChunking.boundariesByDoc.get(span.docId);
      if (boundaries !== undefined) {
        const set = new Set(boundaries);
        if (set.has(span.start) && set.has(span.end)) alignedEndpoints += 1;
      }

      const docLength = resolvedCorpus.lengths.get(span.docId) ?? 0;
      expectedAlignedByChance += chanceAlignment(resolvedChunking, span.docId, docLength);
    }
  }

  const alignedRate = goldSpans === 0 ? 0 : alignedEndpoints / goldSpans;
  const exactRate = goldSpans === 0 ? 0 : exactChunkMatches / goldSpans;
  const alignmentRatio =
    expectedAlignedByChance > 0
      ? alignedEndpoints / expectedAlignedByChance
      : alignedEndpoints > 0
        ? Number.POSITIVE_INFINITY
        : 1;

  const declaredDerivedFrom = gold.derivedFrom === chunking.id;
  const reasons: string[] = [];
  if (declaredDerivedFrom) {
    reasons.push(`the gold set declares derivedFrom "${chunking.id}"`);
  }
  if (exactRate > policy.maxExactChunkMatchRate) {
    reasons.push(
      `${exactChunkMatches} of ${goldSpans} gold spans are exactly equal to one of its chunks ` +
        `(${(exactRate * 100).toFixed(1)} percent, above the ${(policy.maxExactChunkMatchRate * 100).toFixed(1)} percent allowed)`,
    );
  }
  if (alignedEndpoints >= policy.minAlignedSpans && alignmentRatio > policy.maxAlignmentRatio) {
    reasons.push(
      `${alignedEndpoints} of ${goldSpans} gold spans start and end exactly on its chunk boundaries, ` +
        `which is ${alignmentRatio === Number.POSITIVE_INFINITY ? 'unbounded' : `${alignmentRatio.toFixed(1)} times`} ` +
        'what this chunking\'s boundary density predicts by chance',
    );
  }

  return {
    chunkingId: chunking.id,
    goldSpans,
    exactChunkMatches,
    alignedEndpoints,
    alignedRate,
    expectedAlignedByChance,
    alignmentRatio,
    declaredDerivedFrom,
    suspected: reasons.length > 0,
    reasons,
  };
}

function validateCompareOptions(options: CompareOptions): void {
  validateEvaluateOptions(options);

  if (
    typeof options.minMargin !== 'number' ||
    Number.isNaN(options.minMargin) ||
    options.minMargin < 0
  ) {
    throw new ChunkingEvalError(
      'compare_bad_margin',
      `minMargin is ${String(options.minMargin)}, but it has to be a number of at least zero and it has ` +
        'no default. Two chunkings separated by a fraction of a percent on a few hundred queries are ' +
        'not distinguishable, and calling the higher one the winner is how a relabeling becomes a ' +
        'claim. Pass the smallest lead in the chosen metric you would defend as real, for example 0.02.',
    );
  }

  const metrics: readonly ComparisonMetric[] = [
    'meanCoverage',
    'thresholdRate',
    'wholeSpanRate',
    'meanIouChars',
  ];
  if (!metrics.includes(options.metric)) {
    throw new ChunkingEvalError(
      'compare_bad_metric',
      `metric is "${String(options.metric)}", which is not "meanCoverage", "thresholdRate", ` +
        '"wholeSpanRate", or "meanIouChars". These rank chunkings differently on the same run: mean ' +
        'coverage rewards partial delivery, threshold rate counts queries that cleared your bar, whole ' +
        'span rate counts spans that arrived complete and unbroken, and mean IoU also charges for ' +
        'delivered text that was not gold. Pick the one that matches what your reader needs.',
    );
  }

  const ratio = options.maxDeliveredCharRatio ?? DEFAULT_MAX_DELIVERED_CHAR_RATIO;
  if (typeof ratio !== 'number' || Number.isNaN(ratio) || ratio < 1) {
    throw new ChunkingEvalError(
      'compare_bad_delivered_ratio',
      `maxDeliveredCharRatio is ${String(options.maxDeliveredCharRatio)}, but it has to be a number of at ` +
        'least one, since it is the largest imbalance in delivered text you will accept between the ' +
        'chunkings being compared. A value below one can never be satisfied and would refuse every ' +
        'comparison. Leave it unset to use the default of 1.25, or raise it deliberately.',
    );
  }
}

export function compareChunkings(input: ComparisonInput, options: CompareOptions): Comparison {
  validateCompareOptions(options);

  if (input.candidates.length < 2) {
    throw new ChunkingEvalError(
      'compare_too_few_candidates',
      `compareChunkings received ${input.candidates.length} candidate, but a comparison needs at least ` +
        'two. A single chunking has nothing to be measured against, and its absolute coverage says as ' +
        'much about the corpus and the annotation as it does about the chunker. Pass every chunking ' +
        'you want ranked, each with the run it produced.',
    );
  }

  const seen = new Set<string>();
  for (const candidate of input.candidates) {
    if (seen.has(candidate.chunking.id)) {
      throw new ChunkingEvalError(
        'compare_duplicate_chunking',
        `Two candidates share the chunking id "${candidate.chunking.id}". The id is how evaluations, ` +
          'runs, and leakage reports are matched up and how the ranking names its winner, so a ' +
          'duplicate makes the result ambiguous. Give each candidate chunking a distinct id.',
      );
    }
    seen.add(candidate.chunking.id);
  }

  const policy = options.leakagePolicy ?? DEFAULT_LEAKAGE_POLICY;
  const evaluateOptions = {
    cutoff: options.cutoff,
    spanAggregation: options.spanAggregation,
    coverageThreshold: options.coverageThreshold,
  };

  const entries: ComparisonEntry[] = input.candidates.map((candidate) => {
    const evaluation = evaluate(
      {
        corpus: input.corpus,
        chunking: candidate.chunking,
        gold: input.gold,
        run: candidate.run,
      },
      evaluateOptions,
    );
    return {
      chunkingId: candidate.chunking.id,
      score: scoreOf(evaluation.summary, options.metric),
      summary: evaluation.summary,
      evaluation,
      leakage: detectLeakage(input.corpus, candidate.chunking, input.gold, policy),
    };
  });

  // Sorting happens even when the comparison refuses, so callers can still read
  // the numbers. Only the claim that the top entry is the better chunker is
  // withheld, because that is the part the refusal is about.
  entries.sort((a, b) => b.score - a.score || a.chunkingId.localeCompare(b.chunkingId));

  const refusal =
    refuseForLeakage(entries, options) ??
    refuseForCutoff(entries, options) ??
    refuseForMargin(entries, options);

  return {
    verdict: refusal === null ? 'ranked' : 'refused',
    metric: options.metric,
    entries,
    ranking: refusal === null ? entries.map((entry) => entry.chunkingId) : null,
    refusal,
  };
}

/**
 * A leakage suspect only has to be in contention to poison the ranking.
 *
 * Checking the leader alone is not enough: a suspect that ties for first is
 * still winning by construction, and the tie break is then decided by something
 * as arbitrary as the id. A suspect that is beaten by more than the margin has
 * not distorted the outcome, because leakage can only inflate the chunker it
 * came from, so the comparison is allowed to stand in that case.
 */
function refuseForLeakage(
  entries: readonly ComparisonEntry[],
  options: CompareOptions,
): ComparisonRefusal | null {
  const leader = entries[0];
  if (leader === undefined) return null;

  const suspect = entries.find(
    (entry) => entry.leakage.suspected && entry.score >= leader.score - options.minMargin,
  );
  if (suspect === undefined) return null;

  const position =
    suspect.chunkingId === leader.chunkingId
      ? 'leads the comparison'
      : `is within the ${options.minMargin} margin of the leader "${leader.chunkingId}"`;

  return {
    code: 'annotation_leakage',
    message:
      `Chunking "${suspect.chunkingId}" ${position} and is also a leakage suspect: ` +
      `${suspect.leakage.reasons.join(', and ')}. Gold spans that were defined as the output of one ` +
      'chunker score that chunker at its ceiling by construction, since it splits none of them, and ' +
      'they push every alternative below it, so the result measures the annotation rather than the ' +
      'chunking. Re-annotate the answer spans from the source text without reference to any chunker, ' +
      'then compare again.',
  };
}

function refuseForCutoff(
  entries: readonly ComparisonEntry[],
  options: CompareOptions,
): ComparisonRefusal | null {
  if (options.cutoff.type !== 'rank') return null;

  const limit = options.maxDeliveredCharRatio ?? DEFAULT_MAX_DELIVERED_CHAR_RATIO;
  let lowest: ComparisonEntry | null = null;
  let highest: ComparisonEntry | null = null;
  for (const entry of entries) {
    if (lowest === null || entry.summary.meanDeliveredChars < lowest.summary.meanDeliveredChars) {
      lowest = entry;
    }
    if (highest === null || entry.summary.meanDeliveredChars > highest.summary.meanDeliveredChars) {
      highest = entry;
    }
  }
  if (lowest === null || highest === null) return null;

  const low = lowest.summary.meanDeliveredChars;
  const high = highest.summary.meanDeliveredChars;
  if (high === 0) return null;
  const ratio = low === 0 ? Number.POSITIVE_INFINITY : high / low;
  if (ratio <= limit) return null;

  return {
    code: 'incomparable_cutoff',
    message:
      `The comparison used a rank cutoff of k=${options.cutoff.k}, but at that k chunking ` +
      `"${highest.chunkingId}" delivers ${high.toFixed(1)} characters per query on average while ` +
      `"${lowest.chunkingId}" delivers ${low.toFixed(1)}, a ratio of ` +
      `${ratio === Number.POSITIVE_INFINITY ? 'unbounded' : ratio.toFixed(2)} against a limit of ` +
      `${limit.toFixed(2)}. Top k counts chunks, not text, so the chunker with larger chunks is buying ` +
      'coverage with context budget rather than with better boundaries and the two scores are not ' +
      'measuring the same thing. Compare under a charBudget cutoff so every chunking gets the same ' +
      'amount of delivered text, or raise maxDeliveredCharRatio if you accept the imbalance.',
  };
}

function refuseForMargin(
  entries: readonly ComparisonEntry[],
  options: CompareOptions,
): ComparisonRefusal | null {
  const leader = entries[0];
  const runnerUp = entries[1];
  if (leader === undefined || runnerUp === undefined) return null;

  const lead = leader.score - runnerUp.score;
  if (lead >= options.minMargin) return null;

  return {
    code: 'margin_too_small',
    message:
      `Chunking "${leader.chunkingId}" leads "${runnerUp.chunkingId}" on ${options.metric} by ` +
      `${lead.toFixed(4)}, which is below the minMargin of ${options.minMargin} you set. A lead smaller ` +
      'than the difference you were willing to defend is not a result, and reporting it as a winner is ' +
      'how noise becomes a recommendation. Evaluate on more queries, or accept that these chunkings ' +
      'are not distinguishable on this gold set.',
  };
}

/**
 * The winner, or a refusal. Reading a winner out of a refused comparison would
 * report exactly the number the comparison already found untrustworthy, so this
 * throws rather than returning the top entry.
 */
export function winnerOf(comparison: Comparison): string {
  const ranking = comparison.ranking;
  const first = ranking === null ? undefined : ranking[0];
  if (first === undefined) {
    throw new ChunkingEvalError(
      'comparison_refused',
      `The comparison refused to rank the chunkings. ${comparison.refusal?.message ?? ''} Reading a ` +
        'winner out of a refused comparison reports the number the comparison already determined is ' +
        'not comparable. Inspect comparison.entries for the underlying evaluations, fix the cause ' +
        'named above, and compare again.',
    );
  }
  return first;
}
