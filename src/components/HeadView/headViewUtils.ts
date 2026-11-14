import type { AttentionShape, HeadRef, TokenFocus } from '../../types';
import type { AttentionLink, HeadAttention } from './types';

/** Lines lighter than this are invisible anyway, so they are not drawn. */
export const MIN_DRAWN_WEIGHT = 0.005;

/** All query → key lines of a head with weight ≥ `minWeight`. */
export function getLinks(weights: HeadAttention, minWeight = MIN_DRAWN_WEIGHT): AttentionLink[] {
  const links: AttentionLink[] = [];
  weights.forEach((row, query) =>
    row.forEach((weight, key) => {
      if (weight >= minWeight) links.push({ query, key, weight });
    }),
  );
  return links;
}

/** Lines from (query focus) or to (key focus) the focused token; all lines without focus. */
export function linksFor(links: AttentionLink[], focus: TokenFocus | null): AttentionLink[] {
  if (!focus) return links;
  return links.filter((l) => (focus.side === 'query' ? l.query : l.key) === focus.index);
}

/** Line width grows with weight: 0.5px at 0 up to 4px at 1. */
export const strokeWidthFor = (weight: number) => 0.5 + 3.5 * Math.min(Math.max(weight, 0), 1);

export const formatWeight = (weight: number) => weight.toFixed(3);

/**
 * Weight of the line between the focused token and token `index` on the other
 * side, or `undefined` when nothing is focused or `index` is on the focused side.
 */
export function weightToward(
  weights: HeadAttention,
  focus: TokenFocus | null,
  side: TokenFocus['side'],
  index: number,
): number | undefined {
  if (!focus || focus.side === side) return undefined;
  return focus.side === 'query' ? weights[focus.index]?.[index] : weights[index]?.[focus.index];
}

/** The `count` heaviest lines touching the focused token, heaviest first. */
export function strongestLinks(
  weights: HeadAttention,
  focus: TokenFocus,
  count = 3,
): AttentionLink[] {
  return linksFor(getLinks(weights, 0), focus)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, count);
}

/** Clamps a requested head into `shape`, e.g. a BERT selection shown on a smaller model. */
export function clampHead(ref: HeadRef, shape: AttentionShape): HeadRef {
  const clamp = (v: number, n: number) => Math.min(Math.max(Math.trunc(v), 0), n - 1);
  return { layer: clamp(ref.layer, shape.numLayers), head: clamp(ref.head, shape.numHeads) };
}
