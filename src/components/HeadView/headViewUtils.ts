import type { TokenFocus } from '../../types';
import type { SegmentMask } from '../shared/attention';
import type { AttentionLink, HeadAttention, HeadOverlay } from './types';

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
export function linksFor<L extends AttentionLink>(links: L[], focus: TokenFocus | null): L[] {
  if (!focus) return links;
  return links.filter((l) => (focus.side === 'query' ? l.query : l.key) === focus.index);
}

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
  mask: SegmentMask | null = null,
): AttentionLink[] {
  return linksFor(getLinks(weights, 0), focus)
    .filter((l) => !mask || mask.allows(l.query, l.key))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, count);
}

/**
 * Clicking head `head` in the overlay (BertViz-style): adds it and makes it the
 * primary head, or removes it. The last visible head can't be removed; removing
 * the primary hands that role to the lowest remaining head.
 */
export function toggleOverlayHead(overlay: HeadOverlay, head: number): HeadOverlay {
  if (!overlay.heads.includes(head)) {
    return { primary: head, heads: [...overlay.heads, head].sort((a, b) => a - b) };
  }
  if (overlay.heads.length === 1) return overlay;
  const heads = overlay.heads.filter((h) => h !== head);
  const primary = head === overlay.primary ? (heads[0] ?? head) : overlay.primary;
  return { primary, heads };
}
