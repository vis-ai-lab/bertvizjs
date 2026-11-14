import { describe, expect, it } from 'vitest';
import {
  getAttentionShape,
  headColor,
  isSameHead,
  tokenY,
  withAlpha,
  clampHead,
  strokeWidthFor,
  segmentMask,
} from './attention';

describe('getAttentionShape', () => {
  it('returns layer, head and sequence sizes', () => {
    const matrix = [
      [1, 0],
      [0, 1],
    ];
    expect(getAttentionShape([[matrix, matrix, matrix]], 2)).toEqual({
      numLayers: 1,
      numHeads: 3,
      sequenceLength: 2,
    });
  });

  it('reports ragged or mismatched tensors', () => {
    expect(getAttentionShape([], 2)).toHaveProperty('error');
    expect(getAttentionShape([[[[1]]], []], 1)).toEqual({
      error: 'Layer 1 has 0 heads, expected 1.',
    });
    expect(getAttentionShape([[[[1, 0]]]], 2)).toEqual({ error: 'Layer 0 head 0 is not 2×2.' });
  });
});

describe('helpers', () => {
  it('centres tokens in equal rows', () => {
    expect(tokenY(0, 4, 40)).toBe(5);
    expect(tokenY(3, 4, 40)).toBe(35);
  });

  it('cycles head colours', () => {
    expect(headColor(10)).toBe(headColor(0));
    expect(headColor(1)).not.toBe(headColor(0));
  });
});

describe('isSameHead', () => {
  it('compares layer and head, treating null as no match', () => {
    expect(isSameHead({ layer: 1, head: 2 }, { layer: 1, head: 2 })).toBe(true);
    expect(isSameHead({ layer: 1, head: 2 }, { layer: 2, head: 1 })).toBe(false);
    expect(isSameHead(null, null)).toBe(false);
  });
});

describe('withAlpha', () => {
  it('appends a clamped 2-digit alpha', () => {
    expect(withAlpha('#1f77b4', 0.5)).toBe('#1f77b480');
    expect(withAlpha('#1f77b4', 2)).toBe('#1f77b4ff');
    expect(withAlpha('#1f77b4', -1)).toBe('#1f77b400');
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

describe('segmentMask', () => {
  // [CLS] a1 [SEP] | b1 [SEP]  → sentence B starts at index 3
  it('shows everything for "all" or a single sentence', () => {
    expect(segmentMask('all', 3)).toBeNull();
    expect(segmentMask('ab', undefined)).toBeNull();
  });

  it('keeps only the chosen source → target segments', () => {
    const ab = segmentMask('ab', 3);
    expect([0, 1, 2, 3, 4].map((i) => ab?.source(i))).toEqual([true, true, true, false, false]);
    expect([0, 1, 2, 3, 4].map((i) => ab?.target(i))).toEqual([false, false, false, true, true]);
    expect(ab?.allows(1, 4)).toBe(true);
    expect(ab?.allows(4, 1)).toBe(false);
    expect(segmentMask('bb', 3)?.allows(3, 4)).toBe(true);
    expect(segmentMask('ba', 3)?.allows(3, 0)).toBe(true);
    expect(segmentMask('aa', 3)?.allows(0, 3)).toBe(false);
  });
});
