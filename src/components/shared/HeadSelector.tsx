import { useId } from 'react';
import type { HeadRef } from '../../types';
import { headColor, range } from './attention';

interface HeadSelectorProps {
  numLayers: number;
  numHeads: number;
  selection: HeadRef;
  onChange: (selection: HeadRef) => void;
}

/** Layer dropdown and one colour-coded button per head, shared by Head View and Neuron View. */
export function HeadSelector({ numLayers, numHeads, selection, onChange }: HeadSelectorProps) {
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
          const selected = h === selection.head;
          return (
            <button
              key={h}
              type="button"
              aria-pressed={selected}
              aria-label={`Head ${h}`}
              onClick={() => onChange({ ...selection, head: h })}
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
      </div>
    </div>
  );
}
