import { useId } from 'react';
import type { HeadRef } from '../../types';
import { headColor, range } from './attention';

/** Multi-head mode (Head View overlay): head buttons toggle, as in BertViz. */
export interface HeadOverlayControls {
  /** Heads currently shown. */
  heads: readonly number[];
  /** Click: add or remove a head. */
  onToggle: (head: number) => void;
  /** Double-click or "Only": show just this head. */
  onOnly: (head: number) => void;
  onAll: () => void;
}

interface HeadSelectorProps {
  numLayers: number;
  numHeads: number;
  selection: HeadRef;
  onChange: (selection: HeadRef) => void;
  /** When set, head buttons toggle heads in an overlay instead of picking one head. */
  overlay?: HeadOverlayControls;
}

/** Layer dropdown and one colour-coded button per head, shared by Head View and Neuron View. */
export function HeadSelector({
  numLayers,
  numHeads,
  selection,
  onChange,
  overlay,
}: HeadSelectorProps) {
  const layerId = useId();
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
      <div className="flex items-center gap-2">
        <label htmlFor={layerId} className="text-xs font-medium text-slate-600">
          Layer
        </label>
        <select
          id={layerId}
          value={selection.layer}
          onChange={(e) => onChange({ ...selection, layer: Number(e.target.value) })}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 text-sm"
        >
          {range(numLayers).map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>
      </div>

      <div role="group" aria-label="Head" className="flex flex-wrap items-center gap-1">
        <span aria-hidden className="mr-1 text-xs font-medium text-slate-600">
          Head
        </span>
        {range(numHeads).map((h) => {
          const selected = overlay ? overlay.heads.includes(h) : h === selection.head;
          return (
            <button
              key={h}
              type="button"
              aria-pressed={selected}
              aria-label={`Head ${h}`}
              onClick={() => (overlay ? overlay.onToggle(h) : onChange({ ...selection, head: h }))}
              onDoubleClick={overlay && (() => overlay.onOnly(h))}
              className={`flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] ${
                selected
                  ? 'border-slate-800 bg-slate-800 text-white'
                  : 'border-slate-300 bg-white text-slate-700 hover:border-slate-500'
              }`}
            >
              <span
                aria-hidden
                className="inline-block size-2 rounded-full"
                style={{ backgroundColor: headColor(h) }}
              />
              {h}
            </button>
          );
        })}
        {overlay && (
          <>
            <button
              type="button"
              onClick={overlay.onAll}
              disabled={overlay.heads.length === numHeads}
              className="ml-1 rounded px-1.5 py-0.5 text-[11px] text-indigo-700 hover:bg-indigo-50 disabled:text-slate-300 disabled:hover:bg-transparent"
            >
              All
            </button>
            <button
              type="button"
              onClick={() => overlay.onOnly(selection.head)}
              disabled={overlay.heads.length === 1}
              className="rounded px-1.5 py-0.5 text-[11px] text-indigo-700 hover:bg-indigo-50 disabled:text-slate-300 disabled:hover:bg-transparent"
            >
              Only H{selection.head}
            </button>
          </>
        )}
      </div>
    </div>
  );
}
