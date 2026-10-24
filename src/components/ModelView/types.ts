import type { LayerAttention } from '../../types';

/**
 * Attention for every layer and head of one input:
 * `[numLayers][numHeads][sequenceLength][sequenceLength]`, rows = query tokens.
 * This is `AttentionData.attention` as produced by `unstackAttention`.
 */
export type ModelAttention = LayerAttention[];

/** Dimensions of a {@link ModelAttention} tensor, checked by `getAttentionShape`. */
export interface AttentionShape {
  numLayers: number;
  numHeads: number;
  sequenceLength: number;
}

/** Identifies one attention head. Both indices are 0-based, as in BertViz. */
export interface HeadRef {
  layer: number;
  head: number;
}

/** `query`: the token attending (matrix row); `key`: the token attended to (column). */
export type TokenSide = 'query' | 'key';

/** A token whose attention lines are highlighted across all heads. */
export interface TokenFocus {
  index: number;
  side: TokenSide;
}

/** One opacity level of a head's attention lines, drawn as a single SVG path. */
export interface AttentionPath {
  opacity: number;
  d: string;
}

export interface LineLayout {
  width: number;
  height: number;
  /** Horizontal inset of the line ends from each side. */
  inset: number;
}

export interface LinePathOptions {
  /** Weights below this are not drawn. */
  threshold: number;
  /** When set, only lines from (query) or to (key) this token are drawn. */
  focus: TokenFocus | null;
}
