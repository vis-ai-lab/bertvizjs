import { describe, expect, it } from 'vitest';
import {
  buildLinePaths,
  getAttentionShape,
  headColor,
  moveInGrid,
  OPACITY_LEVELS,
  thumbnailHeight,
  tokenY,
} from './modelViewUtils';

const layout = { width: 10, height: 20, inset: 0 };
const noFilter = { threshold: 0, focus: null };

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

describe('buildLinePaths', () => {
  it('groups lines by rounded weight, lightest first', () => {
    const paths = buildLinePaths(
      [
        [0.5, 0.5],
        [1, 0],
      ],
      layout,
      noFilter,
    );
    expect(paths).toEqual([
      { opacity: 0.5, d: 'M0 5.00L10 5.00M0 5.00L10 15.00' },
      { opacity: 1, d: 'M0 15.00L10 5.00' },
    ]);
  });

  it('drops weights below the threshold', () => {
    const paths = buildLinePaths(
      [[0.9, 0.1]],
      { ...layout, height: 10 },
      {
        threshold: 0.2,
        focus: null,
      },
    );
    expect(paths).toHaveLength(1);
    expect(paths[0]?.opacity).toBeCloseTo(0.9);
  });

  it('keeps faint lines visible at the lowest opacity level', () => {
    const [path] = buildLinePaths([[0.01]], layout, noFilter);
    expect(path?.opacity).toBe(1 / OPACITY_LEVELS);
  });

  it('limits lines to the focused query row or key column', () => {
    const matrix = [
      [0.5, 0.5],
      [0.25, 0.75],
    ];
    const fromQuery1 = buildLinePaths(matrix, layout, {
      threshold: 0,
      focus: { index: 1, side: 'query' },
    });
    expect(fromQuery1.map((p) => p.d).join('')).toBe('M0 15.00L10 5.00M0 15.00L10 15.00');

    const toKey0 = buildLinePaths(matrix, layout, {
      threshold: 0,
      focus: { index: 0, side: 'key' },
    });
    expect(toKey0.map((p) => p.d).join('')).toBe('M0 15.00L10 5.00M0 5.00L10 5.00');
  });
});

describe('layout helpers', () => {
  it('centres tokens in equal rows', () => {
    expect(tokenY(0, 4, 40)).toBe(5);
    expect(tokenY(3, 4, 40)).toBe(35);
  });

  it('clamps thumbnail height', () => {
    expect(thumbnailHeight(2)).toBe(48);
    expect(thumbnailHeight(20)).toBe(100);
    expect(thumbnailHeight(200)).toBe(128);
  });

  it('cycles head colours', () => {
    expect(headColor(10)).toBe(headColor(0));
    expect(headColor(1)).not.toBe(headColor(0));
  });
});

describe('moveInGrid', () => {
  it('moves with arrows and clamps at the edges', () => {
    expect(moveInGrid('ArrowRight', 0, 0, 3, 3)).toEqual({ row: 0, col: 1 });
    expect(moveInGrid('ArrowLeft', 0, 0, 3, 3)).toEqual({ row: 0, col: 0 });
    expect(moveInGrid('ArrowDown', 2, 1, 3, 3)).toEqual({ row: 2, col: 1 });
    expect(moveInGrid('End', 1, 0, 3, 3)).toEqual({ row: 1, col: 2 });
    expect(moveInGrid('a', 1, 1, 3, 3)).toBeNull();
  });
});
