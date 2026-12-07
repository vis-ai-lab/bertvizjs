/**
 * Head View: attention lines from query tokens (left) to key tokens (right) for
 * one layer, with any number of heads overlaid in their own colours, after
 * BertViz's head_view.js (Jesse Vig, Apache-2.0, https://github.com/jessevig/bertviz).
 */
import { useMemo, useState } from 'react';
import type { AttentionData, AttentionFilter, HeadRef, TokenFocus } from '../../types';
import {
  clampHead,
  getAttentionShape,
  headColor,
  isSameHead,
  range,
  segmentMask,
} from '../shared/attention';
import { HeadSelector } from '../shared/HeadSelector';
import { useSyncedHead } from '../shared/useSyncedHead';
import { AttentionGraph } from './AttentionGraph';
import { toggleOverlayHead } from './headViewUtils';
import type { HeadLink, HeadOverlay, HeadViewHover, LinkRef, OverlayHead } from './types';
import { WeightReadout } from './WeightReadout';

export interface HeadViewProps {
  data: AttentionData;
  /**
   * Head to show, e.g. synced from the Model View selection. When it is `null`
   * or omitted, Head View keeps showing the last head it was given or picked.
   * A new head from the parent replaces any overlay with just that head.
   */
  selectedHead?: HeadRef | null;
  /** Head shown first when no `selectedHead` is given. Defaults to layer 0, head 0. */
  initialHead?: HeadRef;
  /** Called when the user picks a layer, or adds a head (it becomes the primary head). */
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
  // Heads overlaid with the primary head. It only applies while that primary head is
  // still the selected one, so a head picked in another view shows on its own.
  const [overlay, setOverlay] = useState<HeadOverlay | null>(null);
  // A `selectedHead` from another view (any change we didn't send ourselves via
  // `onSelectHead`) clears the overlay, so an old one can't come back or follow a
  // layer change. Our own picks come back as `selectedHead` too and keep it.
  const [sentHead, setSentHead] = useState<HeadRef | null>(null);
  const [seenHead, setSeenHead] = useState(selectedHead);
  if (selectedHead !== seenHead) {
    setSeenHead(selectedHead);
    if (selectedHead && !isSameHead(selectedHead, sentHead)) setOverlay(null);
  }
  const [hoveredToken, setHoveredToken] = useState<TokenFocus | null>(null);
  const [pinnedToken, setPinnedToken] = useState<TokenFocus | null>(null);
  // Head and endpoints only: the weight is re-read from the data, so live updates never go stale.
  const [hoveredLink, setHoveredLink] = useState<LinkRef | null>(null);

  const valid = !('error' in shape);
  const numHeads = valid ? shape.numHeads : 0;
  const selection = valid ? clampHead(requestedHead, shape) : requestedHead;
  // The overlay's heads, while its primary head is still the selected one.
  const overlayHeads = overlay?.primary === selection.head ? overlay.heads : null;
  const heads = useMemo<OverlayHead[]>(
    () =>
      (overlayHeads?.filter((h) => h < numHeads) ?? [selection.head]).map((h) => ({
        head: h,
        weights: attention[selection.layer]?.[h] ?? [],
        color: headColor(h),
      })),
    [attention, selection.layer, selection.head, overlayHeads, numHeads],
  );
  const shown = heads.map((h) => h.head);

  if ('error' in shape) {
    return (
      <p role="alert" className="text-sm text-rose-700">
        Can’t show Head View: {shape.error}
      </p>
    );
  }

  // Token indices from a previous, longer input may be out of range.
  const inRange = (t: TokenFocus | null) => (t && t.index < tokens.length ? t : null);
  const pinned = inRange(pinnedToken);
  const focus = inRange(hoveredToken) ?? pinned;
  const hoveredHead = hoveredLink && heads.find((h) => h.head === hoveredLink.head);
  const hoveredWeight = hoveredLink && hoveredHead?.weights[hoveredLink.query]?.[hoveredLink.key];
  const link: HeadLink | null =
    hoveredLink && hoveredWeight != null ? { ...hoveredLink, weight: hoveredWeight } : null;
  const hover: HeadViewHover | null = link
    ? { kind: 'link', link }
    : focus
      ? { kind: 'token', token: focus }
      : null;

  const select = (next: HeadRef) => {
    setOwnHead(next);
    setSentHead(next);
    setHoveredLink(null);
    onSelectHead?.(next.layer, next.head);
  };
  const setShown = (next: HeadOverlay) => {
    setOverlay(next);
    setHoveredLink(null);
    if (next.primary !== selection.head) select({ layer: selection.layer, head: next.primary });
  };
  const current: HeadOverlay = { primary: selection.head, heads: shown };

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
          Attention from each query token (left) to every key token (right). Line width and opacity
          show the attention weight. Click heads to overlay them in their own colours; double-click
          a head to show only that one.
        </p>
      </div>

      <HeadSelector
        numLayers={shape.numLayers}
        numHeads={shape.numHeads}
        selection={selection}
        onChange={select}
        overlay={{
          heads: shown,
          onToggle: (h) => setShown(toggleOverlayHead(current, h)),
          onOnly: (h) => setShown({ primary: h, heads: [h] }),
          onAll: () => setShown({ primary: selection.head, heads: range(numHeads) }),
        }}
      />

      <div className="rounded-md border border-slate-200 p-3">
        <h3 className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span aria-hidden className="flex gap-0.5">
            {heads.map((h) => (
              <span
                key={h.head}
                className="inline-block size-2.5 rounded-full"
                style={{ backgroundColor: h.color }}
              />
            ))}
          </span>
          {heads.length === 1
            ? `Layer ${selection.layer} · Head ${selection.head}`
            : `Layer ${selection.layer} · Heads ${shown.join(', ')}`}
        </h3>
        <AttentionGraph
          selection={selection}
          tokens={tokens}
          heads={heads}
          focus={focus}
          pinned={pinned}
          hoveredLink={link}
          onHoverToken={setHoveredToken}
          onTogglePin={(t) => setPinnedToken((p) => (sameToken(p, t) ? null : t))}
          onHoverLink={(l) => setHoveredLink(l && { head: l.head, query: l.query, key: l.key })}
          mask={mask}
          sentenceBStart={sentenceBStart}
        />
        <WeightReadout tokens={tokens} heads={heads} hover={hover} mask={mask} />
      </div>
    </div>
  );
}
