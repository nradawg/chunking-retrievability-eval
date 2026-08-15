import type { Chunk, Chunking, Corpus, GoldSet, GoldSpan, Run } from '../src/index.js';

export const DOC_LENGTH = 1000;

export const corpus: Corpus = {
  offsetUnit: 'utf16',
  documents: [{ id: 'faq', length: DOC_LENGTH }],
};

export function corpusOf(...docs: { id: string; length: number }[]): Corpus {
  return { offsetUnit: 'utf16', documents: docs };
}

/** Fixed size chunker, the baseline every RAG stack starts with. */
export function fixedChunking(id: string, size: number, docId = 'faq', length = DOC_LENGTH): Chunking {
  const chunks: Chunk[] = [];
  for (let start = 0; start < length; start += size) {
    chunks.push({ id: `${id}:${start}`, docId, start, end: Math.min(start + size, length) });
  }
  return { id, offsetUnit: 'utf16', overlap: 'none', chunks };
}

export function chunkingOf(
  id: string,
  ranges: [number, number][],
  overlap: 'none' | 'allowed' = 'none',
  docId = 'faq',
): Chunking {
  return {
    id,
    offsetUnit: 'utf16',
    overlap,
    chunks: ranges.map(([start, end]) => ({ id: `${id}:${start}`, docId, start, end })),
  };
}

export function goldOf(
  items: Record<string, [number, number][] | GoldSpan[]>,
  derivedFrom?: string,
): GoldSet {
  const built = Object.entries(items).map(([queryId, spans]) => ({
    queryId,
    spans: spans.map((span) =>
      Array.isArray(span) ? { docId: 'faq', start: span[0], end: span[1] } : span,
    ),
  }));
  return derivedFrom === undefined
    ? { offsetUnit: 'utf16', items: built }
    : { offsetUnit: 'utf16', items: built, derivedFrom };
}

export function runOf(chunkingId: string, items: Record<string, string[]>): Run {
  return {
    chunkingId,
    items: Object.entries(items).map(([queryId, ranked]) => ({ queryId, ranked })),
  };
}

/**
 * The metric this package exists to replace, reimplemented here so the tests
 * can watch it fail.
 *
 * A chunk id harness has to answer "which chunk is the gold chunk", and the
 * universal answer is the chunk with the largest overlap, ties going to the
 * earlier chunk. Once that label exists, recall at k is membership in the top k.
 * Both steps look reasonable and both are where the information about partial
 * coverage is thrown away.
 */
export function naiveChunkIdRecallAt(
  chunking: Chunking,
  gold: GoldSet,
  run: Run,
  k: number,
): number {
  const byQuery = new Map(run.items.map((item) => [item.queryId, item.ranked]));
  const perQuery: number[] = [];

  for (const item of gold.items) {
    const goldIds = new Set<string>();
    for (const span of item.spans) {
      let best: { id: string; overlap: number } | null = null;
      for (const chunk of chunking.chunks) {
        if (chunk.docId !== span.docId) continue;
        const overlap = Math.min(chunk.end, span.end) - Math.max(chunk.start, span.start);
        if (overlap <= 0) continue;
        if (best === null || overlap > best.overlap) best = { id: chunk.id, overlap };
      }
      if (best !== null) goldIds.add(best.id);
    }
    const top = new Set((byQuery.get(item.queryId) ?? []).slice(0, k));
    let hits = 0;
    for (const id of goldIds) if (top.has(id)) hits += 1;
    perQuery.push(goldIds.size === 0 ? 0 : hits / goldIds.size);
  }

  return perQuery.reduce((a, b) => a + b, 0) / perQuery.length;
}

export const straddle = {
  fine: fixedChunking('fixed-250', 250),
  coarse: fixedChunking('fixed-500', 500),
  /** 40 characters of answer, sitting across the 500 boundary. */
  gold: goldOf({ q1: [[480, 520]] }),
  coarseRun: runOf('fixed-500', { q1: ['fixed-500:0', 'fixed-500:500'] }),
  fineRun: runOf('fixed-250', {
    q1: ['fixed-250:250', 'fixed-250:500', 'fixed-250:0', 'fixed-250:750'],
  }),
};
