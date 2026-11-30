import { useId } from 'react';

interface NeuronLegendProps {
  label: string;
  max: number;
  color: (value: number) => string;
}

const WIDTH = 120;
const STOPS = 9;

/** Diverging colour legend from −max (red) through 0 (white) to +max (blue). */
export function NeuronLegend({ label, max, color }: NeuronLegendProps) {
  const id = useId();
  return (
    <div className="flex items-center gap-2 text-[11px] text-slate-600">
      <span className="font-medium">{label}</span>
      <span className="font-mono tabular-nums">−{max.toFixed(1)}</span>
      <svg width={WIDTH} height={10} aria-hidden="true">
        <defs>
          <linearGradient id={id}>
            {Array.from({ length: STOPS }, (_, i) => {
              const t = i / (STOPS - 1);
              return <stop key={i} offset={t} stopColor={color((t * 2 - 1) * max)} />;
            })}
          </linearGradient>
        </defs>
        <rect width={WIDTH} height={10} fill={`url(#${id})`} stroke="#e2e8f0" />
      </svg>
      <span className="font-mono tabular-nums">+{max.toFixed(1)}</span>
    </div>
  );
}
