import type { LayerAttention, TokenFocus } from '../../types';
import type { SegmentMask } from '../shared/attention';

export type { AttentionShape, HeadRef, TokenFocus, TokenSide } from '../../types';

/**
 * Attention for every layer and head of one input:
 * `[numLayers][numHeads][sequenceLength][sequenceLength]`, rows = query tokens.
 * This is `AttentionData.attention` as produced by `unstackAttention`.
 */
export type ModelAttention = LayerAttention[];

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
  /** Sentence-pair filter: only query → key lines it allows are drawn. */
  mask?: SegmentMask | null;
}
