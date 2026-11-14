import { useMemo } from 'react';
import type { AttentionMatrix } from '../../types';
import { AttentionLines } from './AttentionLines';
import { tokenY, withAlpha, type SegmentMask } from '../shared/attention';
import type { HeadRef, LineLayout, TokenFocus, TokenSide } from './types';

interface HeadDetailProps {
  selected: HeadRef;
  matrix: AttentionMatrix;
  tokens: string[];
  color: string;
  threshold: number;
  focus: TokenFocus | null;
  /** Sentence-pair filter; tokens outside its segments are dimmed. */
  mask: SegmentMask | null;
  /** Draws a divider above the first sentence-B token. */
  sentenceBStart?: number;
  onFocusToken: (focus: TokenFocus | null) => void;
  onClose: () => void;
}

const ROW_HEIGHT = 22;
const LINE_WIDTH = 160;
const TOKEN_WIDTH = 96;

/**
 * Enlarged view of the selected head: query tokens (left) → key tokens (right).
 * Hovering a token shows only its lines, here and in every thumbnail.
 */
export function HeadDetail({
  selected,
  matrix,
  tokens,
  color,
  threshold,
  focus,
  mask,
  sentenceBStart,
  onFocusToken,
  onClose,
}: HeadDetailProps) {
  const height = tokens.length * ROW_HEIGHT;
  const layout = useMemo<LineLayout>(() => ({ width: LINE_WIDTH, height, inset: 4 }), [height]);
  const focusedRow = focus?.side === 'query' ? matrix[focus.index] : undefined;

  const weightFor = (side: TokenSide, i: number): number | undefined => {
    if (!focus || focus.side === side) return undefined;
    return side === 'key' ? focusedRow?.[i] : matrix[i]?.[focus.index];
  };

  const tokenColumn = (side: TokenSide) => (
    <ul
      aria-label={side === 'query' ? 'Query tokens' : 'Key tokens'}
      className={`font-mono text-xs ${side === 'query' ? 'text-right' : 'text-left'}`}
      style={{ width: TOKEN_WIDTH }}
    >
      {tokens.map((token, i) => {
        const active = focus?.side === side && focus.index === i;
        const weight = weightFor(side, i);
        const dimmed = mask && !(side === 'query' ? mask.source(i) : mask.target(i));
        return (
          <li
            key={i}
            style={{ height: ROW_HEIGHT }}
            className={i === sentenceBStart ? 'border-t border-dashed border-slate-400' : undefined}
          >
            <button
              type="button"
              onMouseEnter={() => onFocusToken({ index: i, side })}
              onMouseLeave={() => onFocusToken(null)}
              onFocus={() => onFocusToken({ index: i, side })}
              onBlur={() => onFocusToken(null)}
              title={weight === undefined ? undefined : `${weight.toFixed(3)}`}
              className={`h-full w-full truncate rounded px-1 leading-[22px] ${
                side === 'query' ? 'text-right' : 'text-left'
              } ${active ? 'bg-slate-800 text-white' : 'hover:bg-slate-100'} ${dimmed ? 'opacity-40' : ''}`}
              style={
                weight === undefined || active
                  ? undefined
                  : { backgroundColor: withAlpha(color, Math.min(weight, 1) * 0.6) }
              }
            >
              {token}
            </button>
          </li>
        );
      })}
    </ul>
  );

  return (
    <section
      aria-label={`Layer ${selected.layer} head ${selected.head} detail`}
      className="rounded-md border border-slate-200 p-3"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">
          Layer {selected.layer} · Head {selected.head}
        </h3>
        <button
          type="button"
          onClick={onClose}
          className="rounded px-2 py-0.5 text-xs text-slate-500 hover:bg-slate-100 hover:text-slate-800"
        >
          Close
        </button>
      </div>
      <p className="mb-3 text-xs text-slate-500">
        Line opacity is the attention weight from a query token (left) to a key token (right). Hover
        a token to isolate its attention.
      </p>
      {/* Scroll outside, centre inside: auto margins drop to 0 when the graph is
          wider than the panel, so its left edge stays reachable. */}
      <div className="overflow-x-auto">
        <div className="mx-auto flex w-max">
          {tokenColumn('query')}
          <svg
            width={LINE_WIDTH}
            height={height}
            role="img"
            aria-label={`Attention lines for layer ${selected.layer} head ${selected.head}`}
          >
            <AttentionLines
              matrix={matrix}
              layout={layout}
              color={color}
              threshold={threshold}
              focus={focus}
              mask={mask}
              strokeWidth={2}
            />
            {focus && (
              <circle
                cx={focus.side === 'query' ? layout.inset : LINE_WIDTH - layout.inset}
                cy={tokenY(focus.index, tokens.length, height)}
                r={3}
                fill={color}
              />
            )}
          </svg>
          {tokenColumn('key')}
        </div>
      </div>
    </section>
  );
}
