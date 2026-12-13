/**
 * chunking-retrievability-eval
 *
 * Score chunking configs by whether gold answer spans stay retrievable,
 * measured in character span space rather than in chunk ids.
 */

export {
  ChunkingEvalError,
  type Chunk,
  type Chunking,
  type Corpus,
  type Cutoff,
  type DocumentRef,
  type EvaluateOptions,
  type Evaluation,
  type EvaluationInput,
  type EvaluationSummary,
  type GoldItem,
  type GoldSet,
  type GoldSpan,
  type OffsetUnit,
  type QueryResult,
  type Run,
  type RunItem,
  type SpanAggregation,
  type SpanResult,
} from './types.js';

export { evaluate, validateEvaluateOptions } from './evaluate.js';

export {
  compareChunkings,
  detectLeakage,
  winnerOf,
  DEFAULT_LEAKAGE_POLICY,
  type Candidate,
  type Comparison,
  type ComparisonEntry,
  type ComparisonInput,
  type ComparisonMetric,
  type ComparisonRefusal,
  type CompareOptions,
  type LeakagePolicy,
  type LeakageReport,
} from './compare.js';

export {
  buildCandidates,
  evaluateChunkers,
  lexicalRetriever,
  type ChunkOutput,
  type ChunkerSpec,
  type GoldQuote,
  type HarnessInput,
  type HarnessResult,
  type IndexableChunk,
  type LabeledQuery,
  type Retriever,
  type Search,
  type SourceDocument,
} from './harness.js';

export { compareJson, type JsonOutcome } from './json.js';

/**
 * The interval algebra is exported because every metric here is a measure on a
 * set of characters, and callers who need a metric this module does not ship
 * should be able to compute it on the same primitives rather than reimplement
 * merging and intersection slightly differently.
 */
export {
  addInterval,
  intersectIntervals,
  measureIntervals,
  normalizeIntervals,
  overlapOf,
  type Interval,
} from './spans.js';

export {
  resolveChunking,
  resolveCorpus,
  resolveGold,
  resolveRun,
  type ResolvedChunking,
  type ResolvedCorpus,
  type ResolvedGold,
  type ResolvedRun,
} from './validate.js';
