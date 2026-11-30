import { schemeCategory10 } from 'd3';
import type { AttentionFilter, AttentionShape, HeadRef, LayerAttention } from '../../types';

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

/** Line width grows with weight: 0.5px at 0 up to 4px at 1. */
export const strokeWidthFor = (weight: number) => 0.5 + 3.5 * Math.min(Math.max(weight, 0), 1);

/** Clamps a requested head into `shape`, e.g. a BERT selection shown on a smaller model. */
export function clampHead(ref: HeadRef, shape: AttentionShape): HeadRef {
  const clamp = (v: number, n: number) => Math.min(Math.max(Math.trunc(v), 0), n - 1);
  return { layer: clamp(ref.layer, shape.numLayers), head: clamp(ref.head, shape.numHeads) };
}

/** Labels for the sentence-pair attention filter, as in BertViz. */
export const ATTENTION_FILTERS: { id: AttentionFilter; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'aa', label: 'Sentence A → Sentence A' },
  { id: 'bb', label: 'Sentence B → Sentence B' },
  { id: 'ab', label: 'Sentence A → Sentence B' },
  { id: 'ba', label: 'Sentence B → Sentence A' },
];

/** Which segments a filter keeps as queries (source) and keys (target). */
export interface SegmentMask {
  /** Whether token `index` can be a query under the filter. */
  source: (index: number) => boolean;
  /** Whether token `index` can be a key under the filter. */
  target: (index: number) => boolean;
  /** Whether the query → key line is shown. */
  allows: (query: number, key: number) => boolean;
}

/**
 * Mask for `filter`, or `null` when everything is shown (`all`, or a single
 * sentence with no `sentenceBStart`). Weights are not renormalised, as in BertViz.
 */
export function segmentMask(
  filter: AttentionFilter,
  sentenceBStart: number | undefined,
): SegmentMask | null {
  if (filter === 'all' || sentenceBStart === undefined) return null;
  const inB = (i: number) => i >= sentenceBStart;
  const [sourceB, targetB] = [filter[0] === 'b', filter[1] === 'b'];
  const source = (i: number) => inB(i) === sourceB;
  const target = (i: number) => inB(i) === targetB;
  return { source, target, allows: (q, k) => source(q) && target(k) };
}
