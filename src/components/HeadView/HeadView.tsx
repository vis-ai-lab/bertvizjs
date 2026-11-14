/**
 * Head View: attention lines from query tokens (left) to key tokens (right) for
 * one layer and head, after BertViz's head_view.js (Jesse Vig, Apache-2.0,
 * https://github.com/jessevig/bertviz).
 */
import { useMemo, useState } from 'react';
import type { AttentionData, AttentionFilter, HeadRef, TokenFocus } from '../../types';
import { clampHead, getAttentionShape, headColor, segmentMask } from '../shared/attention';
import { HeadSelector } from '../shared/HeadSelector';
import { useSyncedHead } from '../shared/useSyncedHead';
import { AttentionGraph } from './AttentionGraph';
import type { AttentionLink, HeadViewHover, LinkRef } from './types';
import { WeightReadout } from './WeightReadout';

export interface HeadViewProps {
  data: AttentionData;
  /**
   * Head to show, e.g. synced from the Model View selection. When it is `null`
   * or omitted, Head View keeps showing the last head it was given or picked.
   */
  selectedHead?: HeadRef | null;
  /** Head shown first when no `selectedHead` is given. Defaults to layer 0, head 0. */
  initialHead?: HeadRef;
  /** Called when the user picks a layer or head in this view. */
  onSelectHead?: (layer: number, head: number) => void;
  /** Sentence-pair filter (BertViz's "Attention" menu); ignored for a single sentence. */
  filter?: AttentionFilter;
}

const sameToken = (a: TokenFocus | null, b: TokenFocus) =>
  a !== null && a.index === b.index && a.side === b.side;

export function HeadView({
  data,
  selectedHead,
  initialHead,
  onSelectHead,
  filter = 'all',
}: HeadViewProps) {
  const { tokens, attention, sentenceBStart } = data;
  const mask = useMemo(() => segmentMask(filter, sentenceBStart), [filter, sentenceBStart]);
  const shape = useMemo(() => getAttentionShape(attention, tokens.length), [attention, tokens]);

  const [requestedHead, setOwnHead] = useSyncedHead(selectedHead, initialHead);
  const [hoveredToken, setHoveredToken] = useState<TokenFocus | null>(null);
  const [pinnedToken, setPinnedToken] = useState<TokenFocus | null>(null);
  // Only the endpoints: the weight is re-read from `weights`, so live updates never show a stale value.
  const [hoveredLink, setHoveredLink] = useState<LinkRef | null>(null);

  if ('error' in shape) {
    return (
      <p role="alert" className="text-sm text-rose-700">
        Can’t show Head View: {shape.error}
      </p>
    );
  }

  const selection = clampHead(requestedHead, shape);
  const weights = attention[selection.layer]?.[selection.head] ?? [];
  const color = headColor(selection.head);

  // Token indices from a previous, longer input may be out of range.
  const inRange = (t: TokenFocus | null) => (t && t.index < tokens.length ? t : null);
  const pinned = inRange(pinnedToken);
  const focus = inRange(hoveredToken) ?? pinned;
  const hoveredWeight = hoveredLink ? weights[hoveredLink.query]?.[hoveredLink.key] : undefined;
  const link: AttentionLink | null =
    hoveredLink && hoveredWeight !== undefined ? { ...hoveredLink, weight: hoveredWeight } : null;
  const hover: HeadViewHover | null = link
    ? { kind: 'link', link }
    : focus
      ? { kind: 'token', token: focus }
      : null;

  const select = (next: HeadRef) => {
    setOwnHead(next);
    setHoveredLink(null);
    onSelectHead?.(next.layer, next.head);
  };

  return (
    <div
      className="space-y-4"
      onKeyDown={(e) => {
        if (e.key === 'Escape') setPinnedToken(null);
      }}
    >
      <div>
        <h2 className="text-base font-semibold">Head View</h2>
        <p className="mt-1 text-sm text-slate-500">
          Attention from each query token (left) to every key token (right) in one head. Line width
          and opacity show the attention weight.
        </p>
      </div>

      <HeadSelector
        numLayers={shape.numLayers}
        numHeads={shape.numHeads}
        selection={selection}
        onChange={select}
      />

      <div className="rounded-md border border-slate-200 p-3">
        <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
          <span
            aria-hidden
            className="inline-block size-2.5 rounded-full"
            style={{ backgroundColor: color }}
          />
          Layer {selection.layer} · Head {selection.head}
        </h3>
        <AttentionGraph
          selection={selection}
          tokens={tokens}
          weights={weights}
          color={color}
          focus={focus}
          pinned={pinned}
          hoveredLink={link}
          onHoverToken={setHoveredToken}
          onTogglePin={(t) => setPinnedToken((p) => (sameToken(p, t) ? null : t))}
          onHoverLink={(l) => setHoveredLink(l && { query: l.query, key: l.key })}
          mask={mask}
          sentenceBStart={sentenceBStart}
        />
        <WeightReadout tokens={tokens} weights={weights} hover={hover} mask={mask} />
      </div>
    </div>
  );
}
