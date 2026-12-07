import type { SegmentMask } from '../shared/attention';
import { formatWeight, strongestLinks } from './headViewUtils';
import type { HeadViewHover, OverlayHead } from './types';

interface WeightReadoutProps {
  tokens: readonly string[];
  /** Heads shown; with more than one, weights are listed per head. */
  heads: readonly OverlayHead[];
  hover: HeadViewHover | null;
  /** Sentence-pair filter: only keys it allows are listed. */
  mask: SegmentMask | null;
}

const quote = (token: string | undefined) => `“${token ?? '?'}”`;

/** One-line description of the exact weights under the pointer or focused token. */
export function WeightReadout({ tokens, heads, hover, mask }: WeightReadoutProps) {
  let text = 'Hover a token or line for exact weights. Click a token to pin it.';
  const single = heads.length === 1 ? heads[0] : undefined;

  if (hover?.kind === 'link') {
    const { query, key } = hover.link;
    const pair = `${quote(tokens[query])} → ${quote(tokens[key])}`;
    // Several heads: the same token pair in every shown head, e.g. "H3 0.712 · H7 0.420".
    const weights = heads
      .map((h) => `${single ? '' : `H${h.head} `}${formatWeight(h.weights[query]?.[key] ?? 0)}`)
      .join(' · ');
    text = `${pair}: ${weights}`;
  } else if (hover?.kind === 'token') {
    const { token } = hover;
    const other = (l: { query: number; key: number }) =>
      quote(tokens[token.side === 'query' ? l.key : l.query]);
    const verb = token.side === 'query' ? 'attends most to' : 'is attended to most by';
    if (single) {
      const top = strongestLinks(single.weights, token, 3, mask)
        .map((l) => `${other(l)} ${formatWeight(l.weight)}`)
        .join(', ');
      text = `${quote(tokens[token.index])} ${verb} ${top}`;
    } else {
      // Strongest line per head.
      const top = heads
        .map((h) => {
          const [best] = strongestLinks(h.weights, token, 1, mask);
          return best ? `H${h.head} ${other(best)} ${formatWeight(best.weight)}` : null;
        })
        .filter(Boolean)
        .join(' · ');
      text = `${quote(tokens[token.index])} ${verb}: ${top}`;
    }
  }
  return (
    <p aria-live="polite" className="min-h-5 font-mono text-xs text-slate-600">
      {text}
    </p>
  );
}
