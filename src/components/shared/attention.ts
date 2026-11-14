import { schemeCategory10 } from 'd3';
import type { AttentionShape, HeadRef, LayerAttention } from '../../types';

/** Per-head colours, cycled like BertViz's `d3.schemeCategory10`. */
export function headColor(head: number): string {
  return schemeCategory10[head % schemeCategory10.length] ?? '#1f77b4';
}

/**
 * Returns the dimensions of `attention`, or an error message if it is not a
 * consistent `[layers][heads][seq][seq]` tensor matching `tokenCount`.
 */
export function getAttentionShape(
  attention: LayerAttention[],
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

export const isSameHead = (a: HeadRef | null | undefined, b: HeadRef | null | undefined) =>
  a != null && b != null && a.layer === b.layer && a.head === b.head;

/** Range `0..count-1`. */
export const range = (count: number) => Array.from({ length: count }, (_, i) => i);

/** `#rrggbb` + alpha in [0, 1] → `#rrggbbaa`. */
export function withAlpha(hex: string, alpha: number): string {
  const a = Math.round(Math.max(0, Math.min(1, alpha)) * 255)
    .toString(16)
    .padStart(2, '0');
  return `${hex}${a}`;
}
