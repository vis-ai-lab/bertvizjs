import { schemeCategory10 } from 'd3';
import type { AttentionMatrix } from '../../types';
import type {
  AttentionPath,
  AttentionShape,
  HeadRef,
  LineLayout,
  LinePathOptions,
  ModelAttention,
} from './types';

/** Opacity levels lines are grouped into, so each head renders ~20 paths, not seq² lines. */
export const OPACITY_LEVELS = 20;

export const THUMBNAIL_WIDTH = 64;

/** Per-head colours, cycled like BertViz's `d3.schemeCategory10`. */
export function headColor(head: number): string {
  return schemeCategory10[head % schemeCategory10.length] ?? '#1f77b4';
}

/**
 * Returns the dimensions of `attention`, or an error message if it is not a
 * consistent `[layers][heads][seq][seq]` tensor matching `tokenCount`.
 */
export function getAttentionShape(
  attention: ModelAttention,
  tokenCount: number,
): AttentionShape | { error: string } {
  const numLayers = attention.length;
  const numHeads = attention[0]?.length ?? 0;
  if (numLayers === 0 || numHeads === 0) return { error: 'Attention has no layers or heads.' };
  for (const [l, layer] of attention.entries()) {
    if (layer.length !== numHeads) {
      return { error: `Layer ${l} has ${layer.length} heads, expected ${numHeads}.` };
    }
    for (const [h, matrix] of layer.entries()) {
      if (matrix.length !== tokenCount || matrix.some((row) => row.length !== tokenCount)) {
        return { error: `Layer ${l} head ${h} is not ${tokenCount}×${tokenCount}.` };
      }
    }
  }
  return { numLayers, numHeads, sequenceLength: tokenCount };
}

/** Vertical centre of token `index` when `count` tokens share `height`. */
export function tokenY(index: number, count: number, height: number): number {
  return ((index + 0.5) * height) / count;
}

/** Thumbnail height: a few px per token, kept between 48 and 128. */
export function thumbnailHeight(tokenCount: number): number {
  return Math.min(128, Math.max(48, tokenCount * 5));
}

/**
 * Builds the query→key lines of one head, bucketed by weight into at most
 * {@link OPACITY_LEVELS} paths whose opacity is the bucket's weight.
 */
export function buildLinePaths(
  matrix: AttentionMatrix,
  { width, height, inset }: LineLayout,
  { threshold, focus }: LinePathOptions,
): AttentionPath[] {
  const n = matrix.length;
  const buckets = new Map<number, string[]>();
  const x1 = inset;
  const x2 = width - inset;

  matrix.forEach((row, q) => {
    if (focus?.side === 'query' && focus.index !== q) return;
    row.forEach((weight, k) => {
      if (focus?.side === 'key' && focus.index !== k) return;
      if (weight < threshold || weight <= 0) return;
      const level = Math.max(1, Math.round(Math.min(weight, 1) * OPACITY_LEVELS));
      const segment = `M${x1} ${tokenY(q, n, height).toFixed(2)}L${x2} ${tokenY(k, n, height).toFixed(2)}`;
      const list = buckets.get(level);
      if (list) list.push(segment);
      else buckets.set(level, [segment]);
    });
  });

  return [...buckets.entries()]
    .sort(([a], [b]) => a - b)
    .map(([level, segments]) => ({ opacity: level / OPACITY_LEVELS, d: segments.join('') }));
}

export const isSameHead = (a: HeadRef | null | undefined, b: HeadRef | null | undefined) =>
  a != null && b != null && a.layer === b.layer && a.head === b.head;

/** Range `0..count-1`. */
export const range = (count: number) => Array.from({ length: count }, (_, i) => i);

/**
 * Next focus position in a grid for an arrow / Home / End key, or `null` for
 * other keys. Positions are indices into `rows` × `cols` (the visible layers / heads).
 */
export function moveInGrid(
  key: string,
  row: number,
  col: number,
  rowCount: number,
  colCount: number,
): { row: number; col: number } | null {
  switch (key) {
    case 'ArrowRight':
      return { row, col: Math.min(col + 1, colCount - 1) };
    case 'ArrowLeft':
      return { row, col: Math.max(col - 1, 0) };
    case 'ArrowDown':
      return { row: Math.min(row + 1, rowCount - 1), col };
    case 'ArrowUp':
      return { row: Math.max(row - 1, 0), col };
    case 'Home':
      return { row, col: 0 };
    case 'End':
      return { row, col: colCount - 1 };
    default:
      return null;
  }
}
