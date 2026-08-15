/**
 * Interval algebra over half open character ranges.
 *
 * This is the whole reason the module is honest. Every metric is a measure on
 * a set of characters, so partial coverage is a number that falls out of the
 * arithmetic rather than a case somebody has to remember to handle.
 */

export interface Interval {
  readonly start: number;
  readonly end: number;
}

/**
 * Sort, drop empties, and merge anything that overlaps or touches.
 *
 * Touching ranges are merged on purpose. [0, 500) and [500, 1000) deliver an
 * unbroken run of text, so counting them as two fragments would report a gold
 * span as split when nothing was actually cut. Fragment counts are only
 * meaningful if adjacency in document coordinates collapses here.
 */
export function normalizeIntervals(intervals: readonly Interval[]): Interval[] {
  const sorted = intervals
    .filter((iv) => iv.end > iv.start)
    .slice()
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const out: Interval[] = [];
  for (const iv of sorted) {
    const last = out[out.length - 1];
    if (last !== undefined && iv.start <= last.end) {
      if (iv.end > last.end) out[out.length - 1] = { start: last.start, end: iv.end };
    } else {
      out.push(iv);
    }
  }
  return out;
}

/**
 * Intersection of two normalized interval lists, by two pointers.
 *
 * Both inputs must already be normalized. Callers inside this package always
 * pass normalized lists, and exporting a version that normalizes defensively
 * would hide the cost of doing it in a loop.
 */
export function intersectIntervals(a: readonly Interval[], b: readonly Interval[]): Interval[] {
  const out: Interval[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    const left = a[i];
    const right = b[j];
    if (left === undefined || right === undefined) break;
    const start = Math.max(left.start, right.start);
    const end = Math.min(left.end, right.end);
    if (end > start) out.push({ start, end });
    if (left.end <= right.end) i += 1;
    else j += 1;
  }
  return out;
}

/** Total number of characters covered by a normalized interval list. */
export function measureIntervals(intervals: readonly Interval[]): number {
  let total = 0;
  for (const iv of intervals) total += iv.end - iv.start;
  return total;
}

/** Overlap of two single ranges, or null when they do not meet. */
export function overlapOf(a: Interval, b: Interval): Interval | null {
  const start = Math.max(a.start, b.start);
  const end = Math.min(a.end, b.end);
  return end > start ? { start, end } : null;
}

/**
 * Merge one interval into an already normalized list.
 *
 * Used when walking a ranked list to find the rank at which coverage first
 * appears and the rank at which it completes. Re-normalizing the whole list on
 * every rank would be quadratic in the number of pieces for no gain.
 */
export function addInterval(sorted: readonly Interval[], iv: Interval): Interval[] {
  if (iv.end <= iv.start) return sorted.slice();
  const out: Interval[] = [];
  let start = iv.start;
  let end = iv.end;
  let placed = false;
  for (const existing of sorted) {
    if (existing.end < start) {
      out.push(existing);
    } else if (existing.start > end) {
      if (!placed) {
        out.push({ start, end });
        placed = true;
      }
      out.push(existing);
    } else {
      start = Math.min(start, existing.start);
      end = Math.max(end, existing.end);
    }
  }
  if (!placed) out.push({ start, end });
  return out;
}
