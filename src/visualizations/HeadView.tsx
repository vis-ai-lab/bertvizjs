import type { AttentionData } from '../types';
import { VisualizationPlaceholder } from './VisualizationPlaceholder';

interface HeadViewProps {
  data: AttentionData;
}

/**
 * Head View: attention lines between query tokens (left) and key tokens (right)
 * for a selected layer, with per-head colour toggles.
 * TODO: port BertViz head_view.js.
 */
export function HeadView({ data }: HeadViewProps) {
  return (
    <VisualizationPlaceholder
      title="Head View"
      description="Attention from each token (left) to every other token (right) for one layer. The line rendering is not built yet."
    >
      <div className="flex justify-center gap-24 font-mono text-sm" data-testid="head-view-tokens">
        {(['left', 'right'] as const).map((side) => (
          <ul key={side} className={side === 'left' ? 'text-right' : 'text-left'}>
            {data.tokens.map((token, i) => (
              <li key={i} className="leading-6">
                {token}
              </li>
            ))}
          </ul>
        ))}
      </div>
    </VisualizationPlaceholder>
  );
}
