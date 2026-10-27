import { useId } from 'react';
import { headColor, range } from '../shared/attention';

interface ToggleGroupProps {
  label: string;
  prefix: 'L' | 'H';
  count: number;
  hidden: ReadonlySet<number>;
  onChange: (hidden: ReadonlySet<number>) => void;
  /** Colour swatches for heads. */
  colored?: boolean;
}

/** Row of toggle chips that show or hide individual layers or heads. */
function ToggleGroup({ label, prefix, count, hidden, onChange, colored }: ToggleGroupProps) {
  const toggle = (i: number) => {
    const next = new Set(hidden);
    if (next.has(i)) next.delete(i);
    else next.add(i);
    onChange(next);
  };
  const noun = prefix === 'L' ? 'layer' : 'head';

  return (
    <fieldset className="flex flex-wrap items-center gap-1">
      <legend className="sr-only">{label}</legend>
      <span aria-hidden className="w-12 text-xs font-medium text-slate-600">
        {label}
      </span>
      {range(count).map((i) => {
        const shown = !hidden.has(i);
        return (
          <button
            key={i}
            type="button"
            aria-pressed={shown}
            aria-label={`Show ${noun} ${i}`}
            onClick={() => toggle(i)}
            className={`flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] ${
              shown
                ? 'border-slate-300 bg-white text-slate-800'
                : 'border-dashed border-slate-300 bg-slate-50 text-slate-400 line-through'
            }`}
          >
            {colored && (
              <span
                aria-hidden
                className="inline-block size-2 rounded-full"
                style={{ backgroundColor: headColor(i), opacity: shown ? 1 : 0.3 }}
              />
            )}
            {prefix}
            {i}
          </button>
        );
      })}
      <button
        type="button"
        onClick={() => onChange(new Set())}
        disabled={hidden.size === 0}
        className="ml-1 rounded px-1.5 py-0.5 text-[11px] text-indigo-700 hover:bg-indigo-50 disabled:text-slate-300 disabled:hover:bg-transparent"
      >
        All {noun}s
      </button>
    </fieldset>
  );
}

interface ModelViewControlsProps {
  numLayers: number;
  numHeads: number;
  hiddenLayers: ReadonlySet<number>;
  hiddenHeads: ReadonlySet<number>;
  onHiddenLayersChange: (hidden: ReadonlySet<number>) => void;
  onHiddenHeadsChange: (hidden: ReadonlySet<number>) => void;
  threshold: number;
  onThresholdChange: (threshold: number) => void;
}

/** Layer / head filters and the minimum-weight slider for the Model View. */
export function ModelViewControls({
  numLayers,
  numHeads,
  hiddenLayers,
  hiddenHeads,
  onHiddenLayersChange,
  onHiddenHeadsChange,
  threshold,
  onThresholdChange,
}: ModelViewControlsProps) {
  const sliderId = useId();
  return (
    <div className="space-y-2">
      <ToggleGroup
        label="Layers"
        prefix="L"
        count={numLayers}
        hidden={hiddenLayers}
        onChange={onHiddenLayersChange}
      />
      <ToggleGroup
        label="Heads"
        prefix="H"
        count={numHeads}
        hidden={hiddenHeads}
        onChange={onHiddenHeadsChange}
        colored
      />
      <div className="flex items-center gap-2 text-xs text-slate-600">
        <label htmlFor={sliderId} className="w-12 font-medium">
          Min
        </label>
        <input
          id={sliderId}
          type="range"
          min={0}
          max={0.5}
          step={0.01}
          value={threshold}
          onChange={(e) => onThresholdChange(Number(e.target.value))}
          aria-label="Minimum attention weight"
          className="w-40 accent-indigo-600"
        />
        <span className="font-mono tabular-nums">{threshold.toFixed(2)}</span>
        <span className="text-slate-400">hide weights below this</span>
      </div>
    </div>
  );
}
