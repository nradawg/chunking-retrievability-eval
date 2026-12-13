/**
 * Span space evaluation.
 *
 * The metric that this module exists to replace is chunk id recall at k: count
 * how many of the gold chunk ids show up in the top k. It is cheap, it is what
 * most harnesses report, and it cannot be compared across two chunkings,
 * because changing the chunk size replaces every id in the vocabulary. Two runs
 * that share no ids are not two measurements of the same quantity.
 *
 * Everything below is computed on character ranges in document coordinates
 * instead. Document coordinates do not change when the chunker changes, so the
 * numbers stay comparable, and partial coverage stops being a case somebody has
 * to decide about and becomes a number.
 */

import {
  ChunkingEvalError,
  type Cutoff,
  type EvaluateOptions,
  type Evaluation,
  type EvaluationInput,
  type EvaluationSummary,
  type GoldItem,
  type QueryResult,
  type SpanAggregation,
  type SpanResult,
} from './types.js';
import {
  addInterval,
  intersectIntervals,
  measureIntervals,
  normalizeIntervals,
  overlapOf,
  type Interval,
} from './spans.js';
import {
  assertGoldIsChunkable,
  resolveChunking,
  resolveCorpus,
  resolveGold,
  resolveRun,
  unreachableChars,
  type ResolvedChunking,
} from './validate.js';

export function validateEvaluateOptions(options: EvaluateOptions): void {
  const aggregations: readonly SpanAggregation[] = ['all', 'any', 'micro'];
  if (!aggregations.includes(options.spanAggregation)) {
    throw new ChunkingEvalError(
      'options_bad_aggregation',
      `spanAggregation is "${String(options.spanAggregation)}", which is not one of "all", "any", or ` +
        '"micro". There is no default because a query with several gold spans can be scored as needing ' +
        'all of them, needing any one of them, or as a character weighted total, and the three answers ' +
        'differ by a lot on the same run. Pass the one that matches the question you are asking.',
    );
  }

  if (
    typeof options.coverageThreshold !== 'number' ||
    Number.isNaN(options.coverageThreshold) ||
    options.coverageThreshold <= 0 ||
    options.coverageThreshold > 1
  ) {
    throw new ChunkingEvalError(
      'options_bad_threshold',
      `coverageThreshold is ${String(options.coverageThreshold)}, but it has to be greater than zero and ` +
        'at most one. A threshold of zero counts a span as retrieved when not one character of it ' +
        'arrived, which is exactly the false pass this module exists to prevent, and a threshold above ' +
        'one can never be met. Pick the fraction of the gold span you are willing to call retrieved, ' +
        'for example 1 for whole span delivery or 0.9 for near complete.',
    );
  }

  validateCutoff(options.cutoff);
}

function validateCutoff(cutoff: Cutoff): void {
  if (cutoff.type === 'rank') {
    if (!Number.isInteger(cutoff.k) || cutoff.k < 1) {
      throw new ChunkingEvalError(
        'options_bad_k',
        `The rank cutoff k is ${String(cutoff.k)}, but k has to be a positive integer. A cutoff below one ` +
          'admits no chunks and scores every chunking at zero, which hides the difference between them ' +
          'rather than measuring it. Pass the number of chunks your pipeline actually sends to the model.',
      );
    }
    return;
  }

  if (cutoff.type === 'charBudget') {
    if (!Number.isInteger(cutoff.budget) || cutoff.budget < 1) {
      throw new ChunkingEvalError(
        'options_bad_budget',
        `The character budget is ${String(cutoff.budget)}, but a budget has to be a positive integer ` +
          'count of characters in the declared offset unit. Set it to the amount of retrieved text your ' +
          'prompt can actually carry, so that chunkings with different chunk sizes are compared on the ' +
          'same amount of delivered context instead of on the same number of chunks.',
      );
    }
    if (cutoff.onOverflow !== 'stop' && cutoff.onOverflow !== 'skip') {
      throw new ChunkingEvalError(
        'options_bad_overflow',
        `The budget cutoff declares onOverflow "${String(cutoff.onOverflow)}", which is not "stop" or ` +
          '"skip". When the next ranked chunk does not fit, a packer either stops there or passes over ' +
          'it and keeps filling with smaller chunks, and the two policies give different coverage on ' +
          'the same run. Say which one your pipeline does.',
      );
    }
    return;
  }

  throw new ChunkingEvalError(
    'options_bad_cutoff',
    `The cutoff has type "${String((cutoff as { type?: unknown }).type)}", which is not "rank" or ` +
      '"charBudget". The cutoff decides what counts as retrieved, so there is nothing sensible to fall ' +
      'back to. Pass { type: "rank", k } to score the top k chunks, or { type: "charBudget", budget, ' +
      'onOverflow } to score the same amount of delivered text across chunkings.',
  );
}

/**
 * Walk the ranked list and decide what the prompt would actually carry.
 *
 * Cost is charged on the raw chunk length, not on how much new text the chunk
 * adds. A sliding window chunker delivers the overlapped sentence twice and the
 * model pays for both copies, so a budget that charged the union would let
 * overlap look free. Coverage credit, computed later, does use the union: a
 * sentence read twice is not retrieved twice.
 */
function admit(chunking: ResolvedChunking, ranked: readonly string[], cutoff: Cutoff): string[] {
  if (cutoff.type === 'rank') return ranked.slice(0, cutoff.k);

  const admitted: string[] = [];
  let spent = 0;
  for (const chunkId of ranked) {
    const chunk = chunking.byId.get(chunkId);
    if (chunk === undefined) continue;
    const cost = chunk.end - chunk.start;
    if (spent + cost > cutoff.budget) {
      if (cutoff.onOverflow === 'stop') break;
      continue;
    }
    admitted.push(chunkId);
    spent += cost;
  }
  return admitted;
}

function aggregate(
  parts: readonly { readonly covered: number; readonly total: number }[],
  policy: SpanAggregation,
): number {
  if (parts.length === 0) return 0;
  if (policy === 'micro') {
    let covered = 0;
    let total = 0;
    for (const part of parts) {
      covered += part.covered;
      total += part.total;
    }
    return total === 0 ? 0 : covered / total;
  }
  const ratios = parts.map((part) => (part.total === 0 ? 0 : part.covered / part.total));
  // 'all' asks whether every piece of evidence arrived, so the query is only as
  // good as its worst span. 'any' asks whether one piece was enough.
  return policy === 'all' ? Math.min(...ratios) : Math.max(...ratios);
}

function evaluateSpan(
  chunking: ResolvedChunking,
  span: { readonly docId: string; readonly start: number; readonly end: number },
  retrieved: readonly Interval[],
  ranked: readonly string[],
): SpanResult {
  const window: Interval = { start: span.start, end: span.end };
  const goldChars = span.end - span.start;

  const delivered = intersectIntervals(retrieved, [window]);
  const coveredChars = measureIntervals(delivered);

  // Walk the full ranked list once to answer three separate questions: when the
  // first gold character arrives, when the last one arrives, and what the list
  // could deliver if the cutoff were removed. Doing it in one pass keeps the
  // ceiling honest, since it is computed from the same admission logic rather
  // than from a second, subtly different code path.
  let accumulated: Interval[] = [];
  let firstCoveredRank: number | null = null;
  let fullyCoveredRank: number | null = null;
  for (const [index, chunkId] of ranked.entries()) {
    const chunk = chunking.byId.get(chunkId);
    if (chunk === undefined || chunk.docId !== span.docId) continue;
    const piece = overlapOf({ start: chunk.start, end: chunk.end }, window);
    if (piece === null) continue;
    accumulated = addInterval(accumulated, piece);
    const measured = measureIntervals(accumulated);
    if (firstCoveredRank === null && measured > 0) firstCoveredRank = index + 1;
    if (fullyCoveredRank === null && measured === goldChars) fullyCoveredRank = index + 1;
  }
  const ceilingCoveredChars = measureIntervals(accumulated);

  const docChunks = chunking.byDoc.get(span.docId) ?? [];
  let minChunks = 0;
  for (const chunk of docChunks) {
    if (chunk.end > span.start && chunk.start < span.end) minChunks += 1;
  }

  const boundaries = chunking.boundariesByDoc.get(span.docId) ?? [];
  let interiorBoundaries = 0;
  for (const position of boundaries) {
    if (position > span.start && position < span.end) interiorBoundaries += 1;
  }

  return {
    docId: span.docId,
    start: span.start,
    end: span.end,
    goldChars,
    coveredChars,
    coverage: coveredChars / goldChars,
    fragments: delivered.length,
    whole: coveredChars === goldChars && delivered.length === 1,
    minChunks,
    interiorBoundaries,
    unreachableChars: unreachableChars(chunking, window, span.docId),
    ceilingCoverage: ceilingCoveredChars / goldChars,
    ceilingCoveredChars,
    firstCoveredRank,
    fullyCoveredRank,
  };
}

function evaluateQuery(
  chunking: ResolvedChunking,
  item: GoldItem,
  ranked: readonly string[],
  options: EvaluateOptions,
): QueryResult {
  const admittedChunks = admit(chunking, ranked, options.cutoff);

  const perDoc = new Map<string, Interval[]>();
  let deliveredChars = 0;
  for (const chunkId of admittedChunks) {
    const chunk = chunking.byId.get(chunkId);
    if (chunk === undefined) continue;
    deliveredChars += chunk.end - chunk.start;
    const list = perDoc.get(chunk.docId) ?? [];
    list.push({ start: chunk.start, end: chunk.end });
    perDoc.set(chunk.docId, list);
  }

  const retrievedByDoc = new Map<string, readonly Interval[]>();
  let uniqueChars = 0;
  for (const [docId, intervals] of perDoc) {
    const merged = normalizeIntervals(intervals);
    retrievedByDoc.set(docId, merged);
    uniqueChars += measureIntervals(merged);
  }

  const spans = item.spans.map((span) =>
    evaluateSpan(chunking, span, retrievedByDoc.get(span.docId) ?? [], ranked),
  );

  const coverage = aggregate(
    spans.map((span) => ({ covered: span.coveredChars, total: span.goldChars })),
    options.spanAggregation,
  );
  const ceilingCoverage = aggregate(
    spans.map((span) => ({ covered: span.ceilingCoveredChars, total: span.goldChars })),
    options.spanAggregation,
  );

  // Gold spans within a query are validated to be non overlapping, so summing
  // their covered characters cannot double count.
  let coveredGoldChars = 0;
  let goldChars = 0;
  for (const span of spans) {
    coveredGoldChars += span.coveredChars;
    goldChars += span.goldChars;
  }
  // Union of gold and delivery, with the delivery charged at what the prompt
  // paid for it. Gold spans are never empty, so this is only zero when there
  // are no spans at all.
  const unionChars = deliveredChars + goldChars - coveredGoldChars;

  return {
    queryId: item.queryId,
    spans,
    coverage,
    ceilingCoverage,
    meetsThreshold: coverage >= options.coverageThreshold,
    admittedChunks,
    deliveredChars,
    uniqueChars,
    duplicateChars: deliveredChars - uniqueChars,
    // An empty delivery carries no signal, so its density is zero. Reporting
    // NaN here would poison every mean that reads it.
    precisionChars: deliveredChars === 0 ? 0 : coveredGoldChars / deliveredChars,
    iouChars: unionChars === 0 ? 0 : coveredGoldChars / unionChars,
  };
}

function mean(values: readonly number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const value of values) total += value;
  return total / values.length;
}

function summarize(chunkingId: string, results: readonly QueryResult[]): EvaluationSummary {
  const allSpans = results.flatMap((result) => result.spans);
  return {
    chunkingId,
    queries: results.length,
    spans: allSpans.length,
    meanCoverage: mean(results.map((result) => result.coverage)),
    thresholdRate:
      results.length === 0
        ? 0
        : results.filter((result) => result.meetsThreshold).length / results.length,
    wholeSpanRate:
      allSpans.length === 0 ? 0 : allSpans.filter((span) => span.whole).length / allSpans.length,
    meanDeliveredChars: mean(results.map((result) => result.deliveredChars)),
    meanDuplicateChars: mean(results.map((result) => result.duplicateChars)),
    meanPrecisionChars: mean(results.map((result) => result.precisionChars)),
    meanIouChars: mean(results.map((result) => result.iouChars)),
    unreachableSpanRate:
      allSpans.length === 0
        ? 0
        : allSpans.filter((span) => span.unreachableChars > 0).length / allSpans.length,
    ceilingMeanCoverage: mean(results.map((result) => result.ceilingCoverage)),
  };
}

export function evaluate(input: EvaluationInput, options: EvaluateOptions): Evaluation {
  validateEvaluateOptions(options);

  const corpus = resolveCorpus(input.corpus);
  const chunking = resolveChunking(corpus, input.chunking);
  const gold = resolveGold(corpus, input.gold);
  assertGoldIsChunkable(chunking, gold);
  const run = resolveRun(chunking, gold, input.run);

  const results = gold.items.map((item) =>
    evaluateQuery(chunking, item, run.byQuery.get(item.queryId) ?? [], options),
  );

  return {
    chunkingId: chunking.id,
    options,
    summary: summarize(chunking.id, results),
    results,
  };
}
