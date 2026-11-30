import { strokeWidthFor, tokenY } from '../shared/attention';
import type { KeyContribution } from './types';

interface NeuronLinesProps {
  query: number | null;
  contributions: readonly KeyContribution[];
  tokenCount: number;
  rowHeight: number;
  width: number;
  color: string;
}

/** Lines from the selected query token to every key token; width and opacity = attention weight. */
export function NeuronLines({
  query,
  contributions,
  tokenCount,
  rowHeight,
  width,
  color,
}: NeuronLinesProps) {
  const height = tokenCount * rowHeight;
  return (
    <svg width={width} height={height} aria-hidden="true" className="block">
      {query !== null && (
        <g stroke={color} strokeLinecap="round">
          {contributions.map((c) => (
            <line
              key={c.key}
              data-testid="neuron-link"
              x1={2}
              y1={tokenY(query, tokenCount, height)}
              x2={width - 2}
              y2={tokenY(c.key, tokenCount, height)}
              strokeOpacity={Math.max(c.attention, 0.04)}
              strokeWidth={strokeWidthFor(c.attention)}
            />
          ))}
        </g>
      )}
    </svg>
  );
}
