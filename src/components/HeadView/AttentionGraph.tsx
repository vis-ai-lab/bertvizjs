import { useMemo } from 'react';
import type { TokenFocus } from '../../types';
import { strokeWidthFor, tokenY, withAlpha, type SegmentMask } from '../shared/attention';
import { formatWeight, getLinks, linksFor, weightToward } from './headViewUtils';
import type { AttentionLink, HeadAttentionInput, TokenSide } from './types';

interface AttentionGraphProps extends HeadAttentionInput {
  color: string;
  /** Hovered or pinned token whose lines are the only ones shown. */
  focus: TokenFocus | null;
  pinned: TokenFocus | null;
  hoveredLink: AttentionLink | null;
  onHoverToken: (token: TokenFocus | null) => void;
  onTogglePin: (token: TokenFocus) => void;
  onHoverLink: (link: AttentionLink | null) => void;
  /** Sentence-pair filter: hides other lines and dims tokens outside its segments. */
  mask: SegmentMask | null;
  /** Draws a divider above the first sentence-B token. */
  sentenceBStart?: number;
}

const ROW_HEIGHT = 24;
const LINE_WIDTH = 220;
const TOKEN_WIDTH = 120;
const INSET = 6;

const sameLink = (a: AttentionLink | null, b: AttentionLink) =>
  a !== null && a.query === b.query && a.key === b.key;

/**
 * Query tokens (left) joined to key tokens (right) by lines whose width and
 * opacity are the attention weight. Hovering a token keeps only its lines.
 */
export function AttentionGraph({
  selection,
  tokens,
  weights,
  color,
  focus,
  pinned,
  hoveredLink,
  onHoverToken,
  onTogglePin,
  onHoverLink,
  mask,
  sentenceBStart,
}: AttentionGraphProps) {
  const n = tokens.length;
  const height = n * ROW_HEIGHT;
  const allLinks = useMemo(() => getLinks(weights), [weights]);
  const links = useMemo(
    () => linksFor(allLinks, focus).filter((l) => !mask || mask.allows(l.query, l.key)),
    [allLinks, focus, mask],
  );
  const x1 = INSET;
  const x2 = LINE_WIDTH - INSET;

  const tokenColumn = (side: TokenSide) => (
    <ul
      aria-label={side === 'query' ? 'Query tokens' : 'Key tokens'}
      className="shrink-0 font-mono text-sm"
      style={{ width: TOKEN_WIDTH }}
    >
      {tokens.map((token, i) => {
        const active = focus?.side === side && focus.index === i;
        const isPinned = pinned?.side === side && pinned.index === i;
        const weight = weightToward(weights, focus, side, i);
        const dimmed = mask && !(side === 'query' ? mask.source(i) : mask.target(i));
        const linked =
          (hoveredLink?.query === i && side === 'query') ||
          (hoveredLink?.key === i && side === 'key');
        return (
          <li
            key={i}
            style={{ height: ROW_HEIGHT }}
            className={i === sentenceBStart ? 'border-t border-dashed border-slate-400' : undefined}
          >
            <button
              type="button"
              aria-pressed={isPinned}
              aria-label={`${side === 'query' ? 'Query' : 'Key'} token ${token}`}
              onMouseEnter={() => onHoverToken({ index: i, side })}
              onMouseLeave={() => onHoverToken(null)}
              onFocus={() => onHoverToken({ index: i, side })}
              onBlur={() => onHoverToken(null)}
              onClick={() => onTogglePin({ index: i, side })}
              className={`flex h-full w-full items-center gap-2 rounded px-1.5 ${
                side === 'query' ? 'flex-row-reverse text-right' : 'text-left'
              } ${
                active || linked
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-800 hover:bg-slate-100 focus-visible:bg-slate-100'
              } ${isPinned ? 'ring-2 ring-indigo-500' : ''} ${dimmed ? 'opacity-40' : ''} focus-visible:outline-none`}
              style={
                weight === undefined || active || linked
                  ? undefined
                  : { backgroundColor: withAlpha(color, Math.min(weight, 1) * 0.6) }
              }
            >
              <span className="truncate">{token}</span>
              {weight !== undefined && (
                <span className="shrink-0 text-[10px] text-slate-600 tabular-nums">
                  {formatWeight(weight)}
                </span>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );

  return (
    // Scroll outside, centre inside: auto margins drop to 0 when the graph is wider
    // than the screen, so the query-token column stays reachable.
    <div className="overflow-x-auto py-1">
      <div className="mx-auto flex w-max">
        {tokenColumn('query')}
        <svg
          width={LINE_WIDTH}
          height={height}
          role="img"
          aria-label={`Attention lines for layer ${selection.layer} head ${selection.head}`}
          className="shrink-0"
          onMouseLeave={() => onHoverLink(null)}
        >
          <g stroke={color} strokeLinecap="round">
            {links.map((link) => {
              const y1 = tokenY(link.query, n, height);
              const y2 = tokenY(link.key, n, height);
              const hovered = sameLink(hoveredLink, link);
              return (
                <g key={`${link.query}-${link.key}`}>
                  <line
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    strokeOpacity={hovered ? 1 : link.weight}
                    strokeWidth={strokeWidthFor(link.weight) + (hovered ? 1.5 : 0)}
                    pointerEvents="none"
                  />
                  {/* Wider invisible stroke so thin lines are easy to hover. */}
                  <line
                    data-testid="attention-link"
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke="transparent"
                    strokeWidth={8}
                    onMouseEnter={() => onHoverLink(link)}
                  >
                    <title>
                      {`${tokens[link.query]} → ${tokens[link.key]}: ${formatWeight(link.weight)}`}
                    </title>
                  </line>
                </g>
              );
            })}
          </g>
          {focus && (
            <circle
              cx={focus.side === 'query' ? x1 : x2}
              cy={tokenY(focus.index, n, height)}
              r={4}
              fill={color}
            />
          )}
        </svg>
        {tokenColumn('key')}
      </div>
    </div>
  );
}
