/**
 * JSON in, JSON out, for running a comparison as a CI step.
 *
 * Retrieval is the slow part and usually needs credentials. Scoring needs
 * neither. So the split that works in CI is to record the runs once with
 * `buildCandidates`, commit or cache the JSON, and gate on this function,
 * which is pure: text in, text and an exit code out, no file system.
 */

import { ChunkingEvalError } from './types.js';
import { compareChunkings, type ComparisonInput, type CompareOptions } from './compare.js';

export interface JsonOutcome {
  /**
   * 0 when the comparison ranked, 2 when it refused to rank, 1 when the input
   * could not be scored at all. A refusal is not a crash, and a gate that
   * cannot tell the two apart will retry the wrong one.
   */
  readonly exitCode: 0 | 1 | 2;
  /** One JSON document, pretty printed. */
  readonly output: string;
}

function fail(code: string, message: string): JsonOutcome {
  return { exitCode: 1, output: JSON.stringify({ error: { code, message } }, null, 2) };
}

/**
 * Score `{ corpus, gold, candidates, options }` given as JSON text.
 *
 * The first three fields are what `buildCandidates` returns. `options` is the
 * second argument of `compareChunkings`. Set `"detail": true` to include the
 * per query results alongside each summary.
 */
export function compareJson(text: string): JsonOutcome {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    return fail(
      'json_invalid',
      `The input is not valid JSON (${error instanceof Error ? error.message : String(error)}). ` +
        'Pass one JSON object with the fields corpus, gold, candidates, and options.',
    );
  }

  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return fail(
      'json_not_an_object',
      'The input parsed, but it is not a JSON object. Pass one object with the fields corpus, gold, ' +
        'candidates, and options.',
    );
  }
  const document = parsed as Record<string, unknown>;
  for (const field of ['corpus', 'gold', 'candidates', 'options']) {
    const value = document[field];
    const ok =
      field === 'candidates'
        ? Array.isArray(value)
        : typeof value === 'object' && value !== null && !Array.isArray(value);
    if (!ok) {
      return fail(
        'json_missing_field',
        `The input has no usable "${field}" field: expected ${field === 'candidates' ? 'an array' : 'an object'}. ` +
          'corpus, gold, and candidates are what buildCandidates returns, and options is the second ' +
          'argument of compareChunkings. None of them has a default, because each one changes the score.',
      );
    }
  }

  try {
    const comparison = compareChunkings(
      document as unknown as ComparisonInput,
      document['options'] as CompareOptions,
    );
    const detail = document['detail'] === true;
    const output = {
      verdict: comparison.verdict,
      metric: comparison.metric,
      ranking: comparison.ranking,
      refusal: comparison.refusal,
      entries: comparison.entries.map((entry) => ({
        chunkingId: entry.chunkingId,
        score: entry.score,
        summary: entry.summary,
        leakage: entry.leakage,
        ...(detail ? { results: entry.evaluation.results } : {}),
      })),
    };
    return {
      exitCode: comparison.verdict === 'ranked' ? 0 : 2,
      output: JSON.stringify(output, null, 2),
    };
  } catch (error) {
    if (error instanceof ChunkingEvalError) return fail(error.code, error.message);
    return fail(
      'json_bad_shape',
      'The input has the four required fields, but something inside them is not shaped like a ' +
        `comparison input (${error instanceof Error ? error.message : String(error)}). Each candidate ` +
        'needs a chunking with a chunks array and a run with an items array, and gold needs an items array.',
    );
  }
}
