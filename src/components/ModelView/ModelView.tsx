/**
 * Model View: a layers × heads grid of attention line drawings, after BertViz's
 * model_view.js (Jesse Vig, Apache-2.0, https://github.com/jessevig/bertviz).
 */
import { useCallback, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import type { AttentionData, AttentionFilter } from '../../types';
import { HeadDetail } from './HeadDetail';
import { HeadThumbnail } from './HeadThumbnail';
import { ModelViewControls } from './ModelViewControls';
import { getAttentionShape, headColor, isSameHead, range, segmentMask } from '../shared/attention';
import { moveInGrid, THUMBNAIL_WIDTH, thumbnailHeight } from './modelViewUtils';
import type { HeadRef, LineLayout, TokenFocus } from './types';

export interface ModelViewProps {
  data: AttentionData;
  /**
   * Selected head. Pass it (with `onSelectHead` / `onClearSelection`) to control
   * the selection, e.g. to sync with Head View; omit it to let the view manage it.
   */
  selectedHead?: HeadRef | null;
  /** Called when a head thumbnail is clicked or activated with the keyboard. */
  onSelectHead?: (layer: number, head: number) => void;
  /** Called when the selected head is clicked again, closed, or Escape is pressed. */
  onClearSelection?: () => void;
  /** Called when the pointer or keyboard focus enters (`HeadRef`) or leaves (`null`) a head. */
  onHoverHead?: (head: HeadRef | null) => void;
  /** Sentence-pair filter (BertViz's "Attention" menu); ignored for a single sentence. */
  filter?: AttentionFilter;
}

const DEFAULT_THRESHOLD = 0.02;

export function ModelView({
  data,
  selectedHead,
  onSelectHead,
  onClearSelection,
  onHoverHead,
  filter = 'all',
}: ModelViewProps) {
  const { tokens, attention, sentenceBStart } = data;
  const mask = useMemo(() => segmentMask(filter, sentenceBStart), [filter, sentenceBStart]);
  const shape = useMemo(() => getAttentionShape(attention, tokens.length), [attention, tokens]);

  const [ownSelection, setOwnSelection] = useState<HeadRef | null>(null);
  const [hiddenLayers, setHiddenLayers] = useState<ReadonlySet<number>>(() => new Set());
  const [hiddenHeads, setHiddenHeads] = useState<ReadonlySet<number>>(() => new Set());
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [hoveredHead, setHoveredHead] = useState<HeadRef | null>(null);
  const [hoveredToken, setHoveredToken] = useState<TokenFocus | null>(null);
  const [pinnedToken, setPinnedToken] = useState<TokenFocus | null>(null);
  const [activeCell, setActiveCell] = useState<HeadRef>({ layer: 0, head: 0 });
  const gridRef = useRef<HTMLDivElement>(null);

  const valid = !('error' in shape);
  const numLayers = valid ? shape.numLayers : 0;
  const numHeads = valid ? shape.numHeads : 0;
  const inRange = (ref: HeadRef | null | undefined): ref is HeadRef =>
    ref != null && ref.layer >= 0 && ref.layer < numLayers && ref.head >= 0 && ref.head < numHeads;

  const requestedSelection = selectedHead === undefined ? ownSelection : selectedHead;
  const selected = inRange(requestedSelection) ? requestedSelection : null;

  // Token indices from a previous, longer input may be out of range.
  const candidateFocus = hoveredToken ?? pinnedToken;
  const tokenFocus = candidateFocus && candidateFocus.index < tokens.length ? candidateFocus : null;

  const visibleLayers = useMemo(
    () => range(numLayers).filter((l) => !hiddenLayers.has(l)),
    [numLayers, hiddenLayers],
  );
  const visibleHeads = useMemo(
    () => range(numHeads).filter((h) => !hiddenHeads.has(h)),
    [numHeads, hiddenHeads],
  );

  const height = thumbnailHeight(tokens.length);
  const layout = useMemo<LineLayout>(
    () => ({ width: THUMBNAIL_WIDTH, height, inset: 2 }),
    [height],
  );

  const handleSelect = useCallback(
    (layer: number, head: number) => {
      setActiveCell({ layer, head });
      if (isSameHead(selected, { layer, head })) {
        setOwnSelection(null);
        onClearSelection?.();
      } else {
        setOwnSelection({ layer, head });
        onSelectHead?.(layer, head);
      }
    },
    [selected, onSelectHead, onClearSelection],
  );

  const clearSelection = useCallback(() => {
    setOwnSelection(null);
    onClearSelection?.();
  }, [onClearSelection]);

  const handleHover = useCallback(
    (ref: HeadRef | null) => {
      setHoveredHead(ref);
      onHoverHead?.(ref);
    },
    [onHoverHead],
  );

  const handleKeyDown = useCallback(
    (e: KeyboardEvent, layer: number, head: number) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        clearSelection();
        return;
      }
      const next = moveInGrid(
        e.key,
        visibleLayers.indexOf(layer),
        visibleHeads.indexOf(head),
        visibleLayers.length,
        visibleHeads.length,
      );
      if (!next) return;
      e.preventDefault();
      const target = {
        layer: visibleLayers[next.row] ?? layer,
        head: visibleHeads[next.col] ?? head,
      };
      setActiveCell(target);
      gridRef.current
        ?.querySelector<HTMLButtonElement>(
          `[data-layer="${target.layer}"][data-head="${target.head}"] button`,
        )
        ?.focus();
    },
    [visibleLayers, visibleHeads, clearSelection],
  );

  if (!valid) {
    return (
      <p role="alert" className="text-sm text-rose-700">
        Can’t show Model View: {shape.error}
      </p>
    );
  }

  // Keep exactly one tabbable thumbnail, even after filtering hides the active one.
  const tabbableCell: HeadRef = {
    layer: visibleLayers.includes(activeCell.layer) ? activeCell.layer : (visibleLayers[0] ?? 0),
    head: visibleHeads.includes(activeCell.head) ? activeCell.head : (visibleHeads[0] ?? 0),
  };
  const selectedMatrix = selected ? attention[selected.layer]?.[selected.head] : undefined;
  const togglePin = (index: number) =>
    setPinnedToken((p) => (p?.index === index ? null : { index, side: 'query' }));

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-base font-semibold">Model View</h2>
        <p className="mt-1 text-sm text-slate-500">
          Attention in all {numLayers} layers × {numHeads} heads. Each thumbnail draws lines from
          every token (left) to the tokens it attends to (right); darker means more attention. Click
          a head to inspect it.
        </p>
      </div>

      <ModelViewControls
        numLayers={numLayers}
        numHeads={numHeads}
        hiddenLayers={hiddenLayers}
        hiddenHeads={hiddenHeads}
        onHiddenLayersChange={setHiddenLayers}
        onHiddenHeadsChange={setHiddenHeads}
        threshold={threshold}
        onThresholdChange={setThreshold}
      />

      <div className="flex flex-wrap items-center gap-1 text-xs">
        <span className="mr-1 font-medium text-slate-600">Focus token</span>
        {tokens.map((token, i) => {
          const active = tokenFocus?.side === 'query' && tokenFocus.index === i;
          return (
            <button
              key={i}
              type="button"
              aria-pressed={pinnedToken?.index === i}
              onClick={() => togglePin(i)}
              onMouseEnter={() => setHoveredToken({ index: i, side: 'query' })}
              onMouseLeave={() => setHoveredToken(null)}
              className={`rounded border px-1.5 py-0.5 font-mono ${
                active
                  ? 'border-slate-800 bg-slate-800 text-white'
                  : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-400'
              }`}
            >
              {token}
            </button>
          );
        })}
      </div>

      <div className="flex flex-col gap-4 xl:flex-row xl:items-start">
        <div className="min-w-0 flex-1 overflow-x-auto">
          {visibleLayers.length === 0 || visibleHeads.length === 0 ? (
            <p className="text-sm text-slate-500">All layers or heads are hidden.</p>
          ) : (
            <div
              ref={gridRef}
              role="group"
              aria-label="Attention heads by layer"
              className="grid w-max gap-1"
              style={{
                gridTemplateColumns: `auto repeat(${visibleHeads.length}, ${THUMBNAIL_WIDTH + 2}px)`,
              }}
            >
              <span />
              {visibleHeads.map((h) => (
                <span
                  key={h}
                  className={`flex items-center justify-center gap-1 text-[11px] ${
                    hoveredHead?.head === h || selected?.head === h
                      ? 'font-semibold text-slate-900'
                      : 'text-slate-500'
                  }`}
                >
                  <span
                    aria-hidden
                    className="inline-block size-2 rounded-full"
                    style={{ backgroundColor: headColor(h) }}
                  />
                  H{h}
                </span>
              ))}
              {visibleLayers.map((l) => (
                <div key={l} className="contents">
                  <span
                    className={`self-center pr-1 text-right text-[11px] ${
                      hoveredHead?.layer === l || selected?.layer === l
                        ? 'font-semibold text-slate-900'
                        : 'text-slate-500'
                    }`}
                  >
                    L{l}
                  </span>
                  {visibleHeads.map((h) => {
                    const matrix = attention[l]?.[h];
                    if (!matrix) return <span key={h} />;
                    return (
                      <div key={h} data-layer={l} data-head={h}>
                        <HeadThumbnail
                          layer={l}
                          head={h}
                          matrix={matrix}
                          layout={layout}
                          color={headColor(h)}
                          threshold={threshold}
                          focus={tokenFocus}
                          mask={mask}
                          selected={isSameHead(selected, { layer: l, head: h })}
                          tabbable={isSameHead(tabbableCell, { layer: l, head: h })}
                          onSelect={handleSelect}
                          onHover={handleHover}
                          onKeyDown={handleKeyDown}
                        />
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          )}
          <p className="mt-2 h-4 text-xs text-slate-500">
            {hoveredHead
              ? `Layer ${hoveredHead.layer} · Head ${hoveredHead.head}`
              : 'Arrow keys move between heads; Enter selects, Escape clears.'}
          </p>
        </div>

        {selected && selectedMatrix && (
          <div className="xl:w-[22rem] xl:shrink-0">
            <HeadDetail
              selected={selected}
              matrix={selectedMatrix}
              tokens={tokens}
              color={headColor(selected.head)}
              threshold={threshold}
              focus={tokenFocus}
              mask={mask}
              sentenceBStart={sentenceBStart}
              onFocusToken={setHoveredToken}
              onClose={clearSelection}
            />
          </div>
        )}
      </div>
    </div>
  );
}
