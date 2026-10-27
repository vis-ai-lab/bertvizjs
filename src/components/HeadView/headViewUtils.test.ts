import { describe, expect, it } from 'vitest';
import {
  clampHead,
  getLinks,
  linksFor,
  strokeWidthFor,
  strongestLinks,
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

describe('strokeWidthFor', () => {
  it('scales from 0.5 to 4 px and clamps', () => {
    expect(strokeWidthFor(0)).toBe(0.5);
    expect(strokeWidthFor(1)).toBe(4);
    expect(strokeWidthFor(5)).toBe(4);
  });
});

describe('clampHead', () => {
  it('keeps a selection inside the model', () => {
    const shape = { numLayers: 2, numHeads: 4, sequenceLength: 3 };
    expect(clampHead({ layer: 11, head: 11 }, shape)).toEqual({ layer: 1, head: 3 });
    expect(clampHead({ layer: -1, head: 2 }, shape)).toEqual({ layer: 0, head: 2 });
  });
});
