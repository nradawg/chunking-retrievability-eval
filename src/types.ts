/**
 * Public shapes for the evaluator.
 *
 * Everything here is expressed in character offsets inside a named document.
 * Chunk ids appear only as the labels a run uses to point at ranges: no metric
 * in this module is ever computed from an id, because ids are the one part of a
 * chunking that changes completely when you change the chunk size.
 */

/**
 * Character offsets are only meaningful relative to a unit, and the three
 * common ones disagree on any text outside ASCII. A Python pipeline counts
 * code points, a JavaScript pipeline counts UTF-16 code units, and a byte
 * oriented extractor counts bytes. The same answer span is a different range
 * in each, so the unit is declared and checked rather than assumed.
 */
export type OffsetUnit = 'utf16' | 'codepoint' | 'byte';

/**
 * A document the chunker ran over. Only the length is needed: this module
 * scores ranges, never text, so callers do not have to ship the corpus body
 * into the evaluator to get a score.
 */
export interface DocumentRef {
  readonly id: string;
  /** Length of the document in the corpus offset unit. */
  readonly length: number;
}

export interface Corpus {
  readonly offsetUnit: OffsetUnit;
  readonly documents: readonly DocumentRef[];
}

/** A half open range [start, end) of one document. */
export interface Chunk {
  readonly id: string;
  readonly docId: string;
  readonly start: number;
  readonly end: number;
}

export interface Chunking {
  readonly id: string;
  readonly offsetUnit: OffsetUnit;
  /**
   * Whether this chunker is allowed to emit chunks that share characters.
   * Sliding window chunkers must declare 'allowed'. The declaration is
   * checked, because overlap changes the cost side of the score: shared text
   * is charged twice against a character budget and credited once.
   */
  readonly overlap: 'none' | 'allowed';
  readonly chunks: readonly Chunk[];
}

/** A range of a document that answers a query. */
export interface GoldSpan {
  readonly docId: string;
  readonly start: number;
  readonly end: number;
}

export interface GoldItem {
  readonly queryId: string;
  readonly spans: readonly GoldSpan[];
}

export interface GoldSet {
  readonly offsetUnit: OffsetUnit;
  readonly items: readonly GoldItem[];
  /**
   * Set this to the id of the chunking whose output was used to define the
   * spans, when that is how the annotation was produced. Declaring it makes
   * the resulting comparison refuse to rank instead of quietly handing the
   * win to the chunker that wrote its own answer key.
   */
  readonly derivedFrom?: string;
}

export interface RunItem {
  readonly queryId: string;
  /** Chunk ids in rank order, best first. */
  readonly ranked: readonly string[];
}

export interface Run {
  /** The chunking these ids belong to. Checked against the chunking passed in. */
  readonly chunkingId: string;
  readonly items: readonly RunItem[];
}

/**
 * How much of the ranked list counts as retrieved.
 *
 * 'rank' is the familiar top k. It is not comparable across chunkings with
 * different chunk sizes, because k counts chunks and a chunk is not a fixed
 * amount of text. 'charBudget' admits chunks until the delivered text reaches
 * a budget, which is the same amount of context for every chunking.
 *
 * The overflow policy is part of the budget cutoff rather than a separate
 * option so that it is structurally impossible to ask for a budget without
 * deciding what happens when the next chunk does not fit.
 */
export type Cutoff =
  | { readonly type: 'rank'; readonly k: number }
  | {
      readonly type: 'charBudget';
      readonly budget: number;
      /** 'stop' ends admission at the first chunk that does not fit. 'skip' passes over it and keeps going. */
      readonly onOverflow: 'stop' | 'skip';
    };

/**
 * How the coverage of several gold spans collapses into one number for a query.
 * There is no default, because the three answers differ by a lot on the same
 * run and only the caller knows which question is being asked.
 */
export type SpanAggregation = 'all' | 'any' | 'micro';

export interface EvaluateOptions {
  readonly cutoff: Cutoff;
  readonly spanAggregation: SpanAggregation;
  /** Fraction of a query's gold text that has to arrive for it to count as retrieved. In (0, 1]. */
  readonly coverageThreshold: number;
}

export interface SpanResult {
  readonly docId: string;
  readonly start: number;
  readonly end: number;
  /** Length of the gold span, the denominator of coverage. */
  readonly goldChars: number;
  /** Gold characters that the admitted chunks actually deliver. */
  readonly coveredChars: number;
  readonly coverage: number;
  /**
   * Maximal contiguous pieces of the gold span that arrived. Two adjacent
   * chunks that touch in document coordinates count as one piece, because the
   * text they deliver is unbroken.
   */
  readonly fragments: number;
  /**
   * Every character of the span arrived. A contiguous gold span that is fully
   * covered is always a single fragment, so this is checked rather than
   * assumed: if it ever disagreed with fragments the interval algebra is wrong.
   */
  readonly whole: boolean;
  /** Chunks of this chunking that overlap the span. This is the floor on k for full coverage. */
  readonly minChunks: number;
  /** Chunk boundaries strictly inside the span. A property of the chunking alone. */
  readonly interiorBoundaries: number;
  /** Gold characters that no chunk in the chunking contains, so no rank can reach them. */
  readonly unreachableChars: number;
  /** Coverage the whole ranked list would give, ignoring the cutoff. */
  readonly ceilingCoverage: number;
  readonly ceilingCoveredChars: number;
  /** 1 based rank at which the first gold character arrives, or null. */
  readonly firstCoveredRank: number | null;
  /** 1 based rank at which the last missing gold character arrives, or null. */
  readonly fullyCoveredRank: number | null;
}

export interface QueryResult {
  readonly queryId: string;
  readonly spans: readonly SpanResult[];
  /** Span coverage collapsed by the chosen aggregation. */
  readonly coverage: number;
  /** Same aggregation applied to the whole ranked list, ignoring the cutoff. */
  readonly ceilingCoverage: number;
  readonly meetsThreshold: boolean;
  readonly admittedChunks: readonly string[];
  /** Sum of admitted chunk lengths. This is what the prompt pays for. */
  readonly deliveredChars: number;
  /** Measure of the union of admitted chunks. This is what the prompt gets. */
  readonly uniqueChars: number;
  /** deliveredChars minus uniqueChars: text paid for twice because chunks overlapped. */
  readonly duplicateChars: number;
  /** Covered gold characters over delivered characters. Signal density of the delivery. */
  readonly precisionChars: number;
  /**
   * Covered gold characters over the characters in either the gold or the
   * delivery: covered / (deliveredChars + goldChars - covered). One number that
   * falls when gold text is missed and also when the delivery is padded, so a
   * chunker cannot raise it by retrieving more. The delivery side is charged on
   * raw chunk lengths, like the budget, so overlap is paid for here as well.
   */
  readonly iouChars: number;
}

export interface EvaluationSummary {
  readonly chunkingId: string;
  readonly queries: number;
  readonly spans: number;
  readonly meanCoverage: number;
  readonly thresholdRate: number;
  /** Fraction of gold spans delivered complete and in one piece. */
  readonly wholeSpanRate: number;
  readonly meanDeliveredChars: number;
  readonly meanDuplicateChars: number;
  readonly meanPrecisionChars: number;
  /** Mean of the per query intersection over union. Penalizes missed gold and padded deliveries together. */
  readonly meanIouChars: number;
  /** Fraction of gold spans with at least one character no chunk contains. */
  readonly unreachableSpanRate: number;
  /** Mean coverage with the cutoff removed. The gap to meanCoverage is what a deeper cutoff could buy. */
  readonly ceilingMeanCoverage: number;
}

export interface Evaluation {
  readonly chunkingId: string;
  readonly options: EvaluateOptions;
  readonly summary: EvaluationSummary;
  readonly results: readonly QueryResult[];
}

export interface EvaluationInput {
  readonly corpus: Corpus;
  readonly chunking: Chunking;
  readonly gold: GoldSet;
  readonly run: Run;
}

/**
 * Thrown for input the module refuses to score. Every message states what was
 * wrong, why the resulting number would be misleading, and what to change.
 */
export class ChunkingEvalError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = 'ChunkingEvalError';
    this.code = code;
  }
}
