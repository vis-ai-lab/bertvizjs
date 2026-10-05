import { interpolateBlues, scaleSequential } from 'd3';
import { useMemo } from 'react';
import type { AttentionMatrix } from '../types';

interface AttentionHeatmapProps {
  matrix: AttentionMatrix;
  size: number;
  label: string;
}

/** Minimal SVG heatmap of one head's attention matrix (rows = queries). */
export function AttentionHeatmap({ matrix, size, label }: AttentionHeatmapProps) {
  const color = useMemo(() => scaleSequential(interpolateBlues).domain([0, 1]), []);
  const n = matrix.length;
  const cell = n > 0 ? size / n : 0;

  return (
    <svg width={size} height={size} role="img" aria-label={label} className="rounded-sm">
      {matrix.map((row, i) =>
        row.map((value, j) => (
          <rect
            key={`${i}-${j}`}
            x={j * cell}
            y={i * cell}
            width={cell}
            height={cell}
            fill={color(value)}
          />
        )),
      )}
    </svg>
  );
}
