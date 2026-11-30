/**
 * Neuron View: how one head's attention is computed from query and key vectors,
 * after BertViz's neuron_view.js (Jesse Vig, Apache-2.0,
 * https://github.com/jessevig/bertviz).
 */
import { useMemo, useState } from 'react';
import type { AttentionFilter, HeadRef, ModelOutput } from '../../types';
import { clampHead, headColor, segmentMask, withAlpha } from '../shared/attention';
import { HeadSelector } from '../shared/HeadSelector';
import { useSyncedHead } from '../shared/useSyncedHead';
import { NeuronLegend } from './NeuronLegend';
import { NeuronLines } from './NeuronLines';
import { NeuronReadout } from './NeuronReadout';
import {
  cellWidthFor,
  divergingColor,
  getHeadData,
  getNeuronScales,
  getNeuronShape,
  inspectQuery,
  SOFTMAX_TOLERANCE,
  softmaxMismatch,
} from './neuronViewUtils';
import type { NeuronHover, StripKind } from './types';
import { VectorStrip } from './VectorStrip';

export interface NeuronViewProps {
  output: ModelOutput;
  /** Head to show, e.g. synced from Model View / Head View. Keeps the last one when `null`. */
  selectedHead?: HeadRef | null;
  /** Head shown first when no `selectedHead` is given. Defaults to layer 0, head 0. */
  initialHead?: HeadRef;
  /** Called when the user picks a layer or head in this view. */
  onSelectHead?: (layer: number, head: number) => void;
  /** Sentence-pair filter (BertViz's "Attention" menu); ignored for a single sentence. */
  filter?: AttentionFilter;
}

const ROW_HEIGHT = 24;
const STRIP_HEIGHT = 16;
const LABEL_WIDTH = 80;
const LINES_WIDTH = 48;

export function NeuronView({
  output,
  selectedHead,
  initialHead,
  onSelectHead,
  filter = 'all',
}: NeuronViewProps) {
  const shape = useMemo(() => getNeuronShape(output), [output]);
  const { sentenceBStart } = output.attention;
  const mask = useMemo(() => segmentMask(filter, sentenceBStart), [filter, sentenceBStart]);
  const [requestedHead, setOwnHead] = useSyncedHead(selectedHead, initialHead);
  const [hoveredQuery, setHoveredQuery] = useState<number | null>(null);
  const [pinnedQuery, setPinnedQuery] = useState<number | null>(null);
  const [hover, setHover] = useState<NeuronHover | null>(null);
  // A new sentence filter hides other rows; drop a hover that may point at one of them.
  const [hoverFilter, setHoverFilter] = useState(filter);
  if (filter !== hoverFilter) {
    setHoverFilter(filter);
    setHover(null);
  }

  const selection = 'error' in shape ? null : clampHead(requestedHead, shape);
  const layer = selection?.layer ?? 0;
  const head = selection?.head ?? 0;
  const data = useMemo(() => getHeadData(output, { layer, head }), [output, layer, head]);
  const scales = useMemo(() => getNeuronScales(data), [data]);
  const vectorColor = useMemo(() => divergingColor(scales.vectorMax), [scales.vectorMax]);
  const productColor = useMemo(() => divergingColor(scales.productMax), [scales.productMax]);
  const mismatch = useMemo(() => softmaxMismatch(data), [data]);

  const n = data.tokens.length;
  // Indices may be out of range for a shorter input, or outside the filter's source sentence.
  const pick = (i: number | null) => (i !== null && i < n && (!mask || mask.source(i)) ? i : null);
  const query = pick(hoveredQuery) ?? pick(pinnedQuery);
  const inspection = useMemo(
    () => (query === null ? null : inspectQuery(data, query)),
    [data, query],
  );

  if ('error' in shape || !selection) {
    return (
      <div className="space-y-2">
        <h2 className="text-base font-semibold">Neuron View</h2>
        <p role="alert" className="text-sm text-amber-700">
          Can’t show Neuron View: {'error' in shape ? shape.error : 'no head selected.'} Export the
          model with <code className="font-mono">--with-qk</code> to include query/key vectors.
        </p>
      </div>
    );
  }

  const { headDim } = shape;
  const color = headColor(head);
  const cellWidth = cellWidthFor(headDim);
  const stripWidth = headDim * cellWidth;
  // A q × k strip disappears without a mouseleave when the query or filter changes, so only
  // keep a product hover while its strip is drawn.
  const productShown = (token: number) => query !== null && (!mask || mask.target(token));
  const validHover =
    hover &&
    hover.token < n &&
    hover.dim < headDim &&
    (hover.kind !== 'product' || productShown(hover.token))
      ? hover
      : null;
  const highlightDim = validHover?.dim ?? null;

  const select = (next: HeadRef) => {
    setOwnHead(next);
    setHover(null);
    onSelectHead?.(next.layer, next.head);
  };
  const hoverDim = (kind: StripKind, token: number) => (dim: number | null) =>
    setHover((prev) =>
      dim === null
        ? null
        : prev?.kind === kind && prev.token === token && prev.dim === dim
          ? prev
          : { kind, token, dim },
    );
  const strip = (kind: StripKind, token: number, values: readonly number[], label: string) => (
    <VectorStrip
      values={values}
      color={kind === 'product' ? productColor : vectorColor}
      cellWidth={cellWidth}
      height={STRIP_HEIGHT}
      label={label}
      highlightDim={highlightDim}
      onHoverDim={hoverDim(kind, token)}
    />
  );

  const columns = [
    `${LABEL_WIDTH}px`,
    `${stripWidth}px`,
    `${LINES_WIDTH}px`,
    `${LABEL_WIDTH}px`,
    `${stripWidth}px`,
    `${stripWidth}px`,
    '52px',
    '52px',
    '64px',
  ].join(' ');
  const headerClass = 'self-end pb-1 text-[11px] font-medium text-slate-500';
  const cellClass = 'flex items-center';

  return (
    <div
      className="space-y-4"
      onKeyDown={(e) => {
        if (e.key === 'Escape') setPinnedQuery(null);
      }}
    >
      <div>
        <h2 className="text-base font-semibold">Neuron View</h2>
        <p className="mt-1 text-sm text-slate-500">
          How one head turns query and key vectors into attention. Pick a query token (left) to see
          each neuron’s contribution q × k to every key, the dot product q · k, the scaled score and
          the softmax weight.
        </p>
      </div>

      <HeadSelector
        numLayers={shape.numLayers}
        numHeads={shape.numHeads}
        selection={selection}
        onChange={select}
      />

      <div className="space-y-3 rounded-md border border-slate-200 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-sm font-semibold">
            <span
              aria-hidden
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: color }}
            />
            Layer {layer} · Head {head}
          </h3>
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            <NeuronLegend label="q, k" max={scales.vectorMax} color={vectorColor} />
            <NeuronLegend label="q × k" max={scales.productMax} color={productColor} />
          </div>
        </div>

        {/* Scroll outside, centre inside, so the query column stays reachable on narrow screens. */}
        <div className="overflow-x-auto">
          <div
            role="group"
            aria-label={`Neurons for layer ${layer} head ${head}`}
            className="mx-auto grid w-max gap-x-1.5"
            style={{ gridTemplateColumns: columns, gridAutoRows: `${ROW_HEIGHT}px` }}
          >
            <span className={`${headerClass} text-right`}>Query</span>
            <span className={headerClass} title="Query vector of each token">
              q ({headDim} neurons)
            </span>
            <span />
            <span className={headerClass}>Key</span>
            <span className={headerClass} title="Key vector of each token">
              k
            </span>
            <span className={headerClass} title="Element-wise product of the selected q and each k">
              q × k
            </span>
            <span className={`${headerClass} text-right`} title="Sum of q × k">
              q · k
            </span>
            <span className={`${headerClass} text-right`} title="Softmax input">
              ÷ √{headDim}
            </span>
            <span className={`${headerClass} text-right`}>softmax</span>

            <div style={{ gridColumn: 3, gridRow: `2 / span ${n}` }}>
              <NeuronLines
                query={query}
                contributions={(inspection?.contributions ?? []).filter(
                  (c) => !mask || mask.target(c.key),
                )}
                tokenCount={n}
                rowHeight={ROW_HEIGHT}
                width={LINES_WIDTH}
                color={color}
              />
            </div>

            {data.tokens.map((token, i) => {
              const isSource = !mask || mask.source(i);
              const isTarget = !mask || mask.target(i);
              const c = isTarget ? inspection?.contributions[i] : undefined;
              const row = i + 2;
              const active = query === i;
              // Dashed divider above the first sentence-B token.
              const cell = `${cellClass}${i === sentenceBStart ? ' border-t border-dashed border-slate-400' : ''}`;
              const dim = (on: boolean) => (on ? '' : ' opacity-40');
              return (
                <div key={i} className="contents">
                  <div className={`${cell} justify-end`} style={{ gridColumn: 1, gridRow: row }}>
                    <button
                      type="button"
                      aria-pressed={pinnedQuery === i}
                      aria-label={`Query token ${token}`}
                      disabled={!isSource}
                      onMouseEnter={() => setHoveredQuery(i)}
                      onMouseLeave={() => setHoveredQuery(null)}
                      onFocus={() => setHoveredQuery(i)}
                      onBlur={() => setHoveredQuery(null)}
                      onClick={() => setPinnedQuery((p) => (p === i ? null : i))}
                      className={`max-w-full truncate rounded px-1.5 font-mono text-sm focus-visible:outline-none ${
                        active
                          ? 'bg-slate-800 text-white'
                          : 'text-slate-800 hover:bg-slate-100 focus-visible:bg-slate-100'
                      } ${pinnedQuery === i ? 'ring-2 ring-indigo-500' : ''}${dim(isSource)}`}
                    >
                      {token}
                    </button>
                  </div>
                  <div
                    className={`${cell}${dim(isSource)}`}
                    style={{ gridColumn: 2, gridRow: row }}
                  >
                    {strip('query', i, data.queries[i] ?? [], `Query vector of ${token}`)}
                  </div>
                  <div
                    className={`${cell} truncate font-mono text-sm${dim(isTarget)}`}
                    style={{ gridColumn: 4, gridRow: row }}
                  >
                    {token}
                  </div>
                  <div
                    className={`${cell}${dim(isTarget)}`}
                    style={{ gridColumn: 5, gridRow: row }}
                  >
                    {strip('key', i, data.keys[i] ?? [], `Key vector of ${token}`)}
                  </div>
                  <div className={cell} style={{ gridColumn: 6, gridRow: row }}>
                    {c && strip('product', i, c.product, `q × k for ${token}`)}
                  </div>
                  <div
                    className={`${cell} justify-end font-mono text-xs tabular-nums`}
                    style={{ gridColumn: 7, gridRow: row }}
                  >
                    {c?.dot.toFixed(2)}
                  </div>
                  <div
                    className={`${cell} justify-end font-mono text-xs tabular-nums`}
                    style={{ gridColumn: 8, gridRow: row }}
                  >
                    {c?.score.toFixed(2)}
                  </div>
                  <div
                    className={`${cell} relative justify-end font-mono text-xs tabular-nums`}
                    style={{ gridColumn: 9, gridRow: row }}
                  >
                    {c && (
                      <>
                        <span
                          aria-hidden
                          className="absolute inset-y-1 left-0 rounded-sm"
                          style={{
                            width: `${Math.min(c.softmax, 1) * 100}%`,
                            backgroundColor: withAlpha(color, 0.35),
                          }}
                        />
                        <span className="relative">{c.softmax.toFixed(3)}</span>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <NeuronReadout data={data} inspection={inspection} hover={validHover} mask={mask} />
        <p
          className={`text-xs ${mismatch <= SOFTMAX_TOLERANCE ? 'text-slate-500' : 'text-amber-700'}`}
        >
          {mismatch <= SOFTMAX_TOLERANCE
            ? `✓ softmax(q · k / √${headDim}) reproduces this head’s attention weights (max difference ${mismatch.toExponential(1)}).`
            : `softmax(q · k / √${headDim}) differs from this head’s attention by up to ${mismatch.toFixed(3)}, so these q/k vectors may not match the model.`}
        </p>
      </div>
    </div>
  );
}
