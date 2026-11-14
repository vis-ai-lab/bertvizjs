import type { SegmentMask } from '../shared/attention';
import type { NeuronHeadData, NeuronHover, QueryInspection } from './types';

interface NeuronReadoutProps {
  data: NeuronHeadData;
  inspection: QueryInspection | null;
  hover: NeuronHover | null;
  /** Sentence-pair filter: only keys it allows are listed. */
  mask: SegmentMask | null;
}

const quote = (token: string | undefined) => `“${token ?? '?'}”`;
const fmt = (v: number | undefined) => (v === undefined ? '?' : v.toFixed(3));

/** One line with the exact numbers under the pointer, or a summary of the selected query. */
export function NeuronReadout({ data, inspection, hover, mask }: NeuronReadoutProps) {
  const { tokens, queries, keys } = data;
  const query = inspection?.query;
  let text = 'Hover or click a query token (left) to see how its attention is computed.';

  if (hover) {
    const { kind, token, dim } = hover;
    const k = keys[token]?.[dim];
    if (kind === 'query') {
      text = `q(${quote(tokens[token])})[${dim}] = ${fmt(queries[token]?.[dim])}`;
    } else if (query === undefined) {
      text = `k(${quote(tokens[token])})[${dim}] = ${fmt(k)}`;
    } else {
      const q = queries[query]?.[dim];
      const c = inspection?.contributions[token];
      text =
        `neuron ${dim}: q(${quote(tokens[query])}) ${fmt(q)} × k(${quote(tokens[token])}) ${fmt(k)}` +
        ` = ${fmt(c?.product[dim])} of q · k = ${fmt(c?.dot)}`;
    }
  } else if (inspection && query !== undefined) {
    const top = inspection.contributions
      .filter((c) => !mask || mask.target(c.key))
      .sort((a, b) => b.softmax - a.softmax)
      .slice(0, 3)
      .map((c) => `${quote(tokens[c.key])} ${fmt(c.softmax)}`)
      .join(', ');
    text = `${quote(tokens[query])} attends most to ${top}. Hover a neuron for exact values.`;
  }

  return (
    <p aria-live="polite" className="min-h-5 font-mono text-xs text-slate-600">
      {text}
    </p>
  );
}
