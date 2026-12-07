import { describe, expect, it } from 'vitest';
import {
  getLinks,
  linksFor,
  strongestLinks,
  toggleOverlayHead,
  weightToward,
} from './headViewUtils';

const weights = [
  [0.7, 0.3, 0],
  [0.2, 0.5, 0.3],
  [0.001, 0.099, 0.9],
];

describe('getLinks', () => {
  it('skips weights below the minimum', () => {
    expect(getLinks(weights).map((l) => [l.query, l.key])).toEqual([
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
      [1, 2],
      [2, 1],
      [2, 2],
    ]);
    expect(getLinks(weights, 0)).toHaveLength(9);
  });
});

describe('linksFor', () => {
  const links = getLinks(weights);

  it('keeps lines from a focused query or to a focused key', () => {
    expect(linksFor(links, { index: 0, side: 'query' }).map((l) => l.key)).toEqual([0, 1]);
    expect(linksFor(links, { index: 2, side: 'key' }).map((l) => l.query)).toEqual([1, 2]);
    expect(linksFor(links, null)).toBe(links);
  });
});

describe('weightToward', () => {
  it('reads the row for a query focus and the column for a key focus', () => {
    expect(weightToward(weights, { index: 1, side: 'query' }, 'key', 2)).toBe(0.3);
    expect(weightToward(weights, { index: 1, side: 'key' }, 'query', 2)).toBe(0.099);
    expect(weightToward(weights, { index: 1, side: 'key' }, 'key', 2)).toBeUndefined();
    expect(weightToward(weights, null, 'key', 0)).toBeUndefined();
  });
});

describe('strongestLinks', () => {
  it('returns the heaviest lines first', () => {
    expect(strongestLinks(weights, { index: 1, side: 'query' }, 2)).toEqual([
      { query: 1, key: 1, weight: 0.5 },
      { query: 1, key: 2, weight: 0.3 },
    ]);
  });
});

describe('toggleOverlayHead', () => {
  const one = { primary: 3, heads: [3] };

  it('adds a head and makes it the primary head', () => {
    expect(toggleOverlayHead(one, 7)).toEqual({ primary: 7, heads: [3, 7] });
    expect(toggleOverlayHead({ primary: 7, heads: [3, 7] }, 1)).toEqual({
      primary: 1,
      heads: [1, 3, 7],
    });
  });

  it('removes a head, keeping at least one and handing over the primary role', () => {
    expect(toggleOverlayHead({ primary: 7, heads: [3, 7] }, 3)).toEqual({ primary: 7, heads: [7] });
    expect(toggleOverlayHead({ primary: 7, heads: [3, 7, 9] }, 7)).toEqual({
      primary: 3,
      heads: [3, 9],
    });
    expect(toggleOverlayHead(one, 3)).toBe(one);
  });
});
