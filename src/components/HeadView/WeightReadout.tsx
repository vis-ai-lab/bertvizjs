import type { SegmentMask } from '../shared/attention';
import { formatWeight, strongestLinks } from './headViewUtils';
import type { HeadAttention, HeadViewHover } from './types';

interface WeightReadoutProps {
  tokens: readonly string[];
  weights: HeadAttention;
  hover: HeadViewHover | null;
  /** Sentence-pair filter: only keys it allows are listed. */
  mask: SegmentMask | null;
}

const quote = (token: string | undefined) => `“${token ?? '?'}”`;

/** One-line description of the exact weights under the pointer or focused token. */
export function WeightReadout({ tokens, weights, hover, mask }: WeightReadoutProps) {
  let text = 'Hover a token or line for exact weights. Click a token to pin it.';
  if (hover?.kind === 'link') {
    const { query, key, weight } = hover.link;
    text = `${quote(tokens[query])} → ${quote(tokens[key])}: ${formatWeight(weight)}`;
  } else if (hover?.kind === 'token') {
    const { token } = hover;
    const top = strongestLinks(weights, token, 3, mask)
      .map(
        (l) =>
          `${quote(tokens[token.side === 'query' ? l.key : l.query])} ${formatWeight(l.weight)}`,
      )
      .join(', ');
    text =
      token.side === 'query'
        ? `${quote(tokens[token.index])} attends most to ${top}`
        : `${quote(tokens[token.index])} is attended to most by ${top}`;
  }
  return (
    <p aria-live="polite" className="min-h-5 font-mono text-xs text-slate-600">
      {text}
    </p>
  );
}
