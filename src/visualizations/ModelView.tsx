import type { AttentionData } from '../types';
import { AttentionHeatmap } from './AttentionHeatmap';
import { VisualizationPlaceholder } from './VisualizationPlaceholder';

interface ModelViewProps {
  data: AttentionData;
}

/**
 * Model View: a layers × heads grid of attention thumbnails.
 * TODO: port BertViz model_view.js (line-based thumbnails, click-to-expand).
 */
export function ModelView({ data }: ModelViewProps) {
  return (
    <VisualizationPlaceholder
      title="Model View"
      description="Bird's-eye view of attention across every layer and head. Heatmap thumbnails stand in for the BertViz line drawings."
    >
      <div className="overflow-x-auto">
        <table className="border-separate border-spacing-1">
          <thead>
            <tr>
              <th />
              {data.attention[0]?.map((_, h) => (
                <th key={h} scope="col" className="text-xs font-normal text-slate-500">
                  H{h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.attention.map((layer, l) => (
              <tr key={l}>
                <th scope="row" className="pr-1 text-xs font-normal text-slate-500">
                  L{l}
                </th>
                {layer.map((matrix, h) => (
                  <td key={h}>
                    <AttentionHeatmap matrix={matrix} size={64} label={`Layer ${l} head ${h}`} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </VisualizationPlaceholder>
  );
}
