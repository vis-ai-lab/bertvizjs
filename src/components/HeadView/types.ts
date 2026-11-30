import type { AttentionMatrix, HeadRef, TokenFocus } from '../../types';

export type { HeadRef, TokenFocus, TokenSide } from '../../types';

/**
 * Attention weights of one head: `[sequenceLength][sequenceLength]`.
 * Row = query token (left), column = key token (right); each row sums to 1.
 */
export type HeadAttention = AttentionMatrix;

/** Tokens drawn on both sides of the graph: queries on the left, keys on the right. */
export interface TokenInput {
  tokens: readonly string[];
}

/** Everything needed to draw one head. */
export interface HeadAttentionInput extends TokenInput {
  selection: HeadRef;
  weights: HeadAttention;
}

/** One query → key line. */
export interface AttentionLink {
  query: number;
  key: number;
  weight: number;
}

/** One head drawn in the multi-head overlay: its index, weights and colour. */
export interface OverlayHead {
  head: number;
  weights: HeadAttention;
  color: string;
}

/** A line in the overlay, tagged with the head it belongs to. */
export interface HeadLink extends AttentionLink {
  head: number;
}

/** A line identified by head and endpoints; its weight is read from the current matrix. */
export type LinkRef = Pick<HeadLink, 'head' | 'query' | 'key'>;

/** What the weight readout describes: a hovered line, or a hovered/pinned token. */
export type HeadViewHover = { kind: 'link'; link: HeadLink } | { kind: 'token'; token: TokenFocus };

/**
 * Heads shown together in Head View. `primary` is the head other views follow
 * (the last one added); `heads` always contains it.
 */
export interface HeadOverlay {
  primary: number;
  heads: readonly number[];
}
