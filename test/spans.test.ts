import { describe, expect, it } from 'vitest';
import {
  addInterval,
  intersectIntervals,
  measureIntervals,
  normalizeIntervals,
  overlapOf,
} from '../src/index.js';

describe('normalizeIntervals', () => {
  it('merges ranges that touch, because the text they deliver is unbroken', () => {
    expect(normalizeIntervals([{ start: 0, end: 500 }, { start: 500, end: 1000 }])).toEqual([
      { start: 0, end: 1000 },
    ]);
  });

  it('merges ranges that overlap', () => {
    expect(normalizeIntervals([{ start: 0, end: 600 }, { start: 400, end: 1000 }])).toEqual([
      { start: 0, end: 1000 },
    ]);
  });

  it('keeps ranges separated by a gap apart', () => {
    expect(normalizeIntervals([{ start: 0, end: 400 }, { start: 401, end: 1000 }])).toHaveLength(2);
  });

  it('drops empty and inverted ranges', () => {
    expect(normalizeIntervals([{ start: 5, end: 5 }, { start: 9, end: 3 }])).toEqual([]);
  });

  it('sorts unsorted input before merging', () => {
    expect(
      normalizeIntervals([
        { start: 700, end: 800 },
        { start: 0, end: 100 },
        { start: 100, end: 200 },
      ]),
    ).toEqual([{ start: 0, end: 200 }, { start: 700, end: 800 }]);
  });

  it('absorbs a range nested inside another', () => {
    expect(normalizeIntervals([{ start: 0, end: 1000 }, { start: 300, end: 400 }])).toEqual([
      { start: 0, end: 1000 },
    ]);
  });
});

describe('intersectIntervals', () => {
  it('returns the shared characters', () => {
    expect(
      intersectIntervals([{ start: 0, end: 500 }], [{ start: 480, end: 520 }]),
    ).toEqual([{ start: 480, end: 500 }]);
  });

  it('returns nothing for disjoint lists', () => {
    expect(intersectIntervals([{ start: 0, end: 100 }], [{ start: 200, end: 300 }])).toEqual([]);
  });

  it('does not treat touching ranges as intersecting', () => {
    expect(intersectIntervals([{ start: 0, end: 100 }], [{ start: 100, end: 200 }])).toEqual([]);
  });

  it('handles one range meeting several', () => {
    expect(
      intersectIntervals(
        [{ start: 0, end: 1000 }],
        [
          { start: 100, end: 200 },
          { start: 700, end: 800 },
        ],
      ),
    ).toEqual([
      { start: 100, end: 200 },
      { start: 700, end: 800 },
    ]);
  });
});

describe('measureIntervals', () => {
  it('sums the lengths', () => {
    expect(
      measureIntervals([
        { start: 0, end: 100 },
        { start: 700, end: 800 },
      ]),
    ).toBe(200);
  });

  it('is zero for an empty list', () => {
    expect(measureIntervals([])).toBe(0);
  });
});

describe('overlapOf', () => {
  it('returns null when two ranges only touch', () => {
    expect(overlapOf({ start: 0, end: 5 }, { start: 5, end: 10 })).toBeNull();
  });

  it('returns the shared range', () => {
    expect(overlapOf({ start: 0, end: 8 }, { start: 5, end: 10 })).toEqual({ start: 5, end: 8 });
  });
});

describe('addInterval', () => {
  it('inserts into an empty list', () => {
    expect(addInterval([], { start: 3, end: 9 })).toEqual([{ start: 3, end: 9 }]);
  });

  it('joins two ranges it bridges', () => {
    expect(
      addInterval([{ start: 0, end: 10 }, { start: 20, end: 30 }], { start: 5, end: 25 }),
    ).toEqual([{ start: 0, end: 30 }]);
  });

  it('keeps order when it lands in a gap', () => {
    expect(
      addInterval([{ start: 0, end: 10 }, { start: 20, end: 30 }], { start: 12, end: 15 }),
    ).toEqual([
      { start: 0, end: 10 },
      { start: 12, end: 15 },
      { start: 20, end: 30 },
    ]);
  });

  it('merges a range that only touches an existing one', () => {
    expect(addInterval([{ start: 0, end: 10 }], { start: 10, end: 20 })).toEqual([
      { start: 0, end: 20 },
    ]);
  });

  it('ignores an empty range', () => {
    expect(addInterval([{ start: 0, end: 10 }], { start: 4, end: 4 })).toEqual([
      { start: 0, end: 10 },
    ]);
  });
});
