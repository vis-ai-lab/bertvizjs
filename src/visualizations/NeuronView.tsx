import type { ModelOutput } from '../types';
import { VisualizationPlaceholder } from './VisualizationPlaceholder';

interface NeuronViewProps {
  output: ModelOutput;
}

/**
 * Neuron View: query/key vectors and how their dot product produces attention.
 * TODO: port BertViz neuron_view.js.
 */
export function NeuronView({ output }: NeuronViewProps) {
  const headDim = output.neuron?.queries[0]?.[0]?.[0]?.length;

  return (
    <VisualizationPlaceholder
      title="Neuron View"
      description="Shows the query and key vectors behind each attention score. Needs a model exported with queries/keys outputs."
    >
      {output.neuron ? (
        <p className="text-sm text-slate-600">
          Query/key vectors available (head dimension {headDim}).
        </p>
      ) : (
        <p className="text-sm text-amber-700">
          This model output has no query/key vectors. Re-export with{' '}
          <code className="font-mono">--with-qk</code>.
        </p>
      )}
    </VisualizationPlaceholder>
  );
}
