import { memo, type MouseEvent } from 'react';
import type { NeuronVector } from './types';

interface VectorStripProps {
  values: NeuronVector;
  /** Maps a value to a fill colour. */
  color: (value: number) => string;
  cellWidth: number;
  height: number;
  label: string;
  /** Dimension to outline, e.g. the neuron hovered in another strip. */
  highlightDim: number | null;
  onHoverDim: (dim: number | null) => void;
}

/** The cells only change with `values` or the scale, not on hover, so they're memoized apart. */
const Cells = memo(function Cells({
  values,
  color,
  cellWidth,
  height,
}: Pick<VectorStripProps, 'values' | 'color' | 'cellWidth' | 'height'>) {
  return (
    <g>
      {values.map((v, i) => (
        <rect key={i} x={i * cellWidth} y={0} width={cellWidth} height={height} fill={color(v)} />
      ))}
    </g>
  );
});

/** One vector as a row of colour-coded neuron cells (blue positive, red negative). */
export function VectorStrip({
  values,
  color,
  cellWidth,
  height,
  label,
  highlightDim,
  onHoverDim,
}: VectorStripProps) {
  const width = values.length * cellWidth;

  // One handler for the whole strip: the dimension comes from the pointer position.
  const handleMove = (e: MouseEvent<SVGSVGElement>) => {
    const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
    const dim = Math.floor(x / cellWidth);
    onHoverDim(dim >= 0 && dim < values.length ? dim : null);
  };

  return (
    <svg
      width={width}
      height={height}
      role="img"
      aria-label={label}
      className="block cursor-crosshair outline outline-1 outline-slate-200"
      onMouseMove={handleMove}
      onMouseLeave={() => onHoverDim(null)}
    >
      <Cells values={values} color={color} cellWidth={cellWidth} height={height} />
      {highlightDim !== null && highlightDim < values.length && (
        <rect
          data-testid="neuron-highlight"
          x={highlightDim * cellWidth}
          y={0}
          width={cellWidth}
          height={height}
          fill="none"
          stroke="#0f172a"
          strokeWidth={1.5}
          pointerEvents="none"
        />
      )}
    </svg>
  );
}
