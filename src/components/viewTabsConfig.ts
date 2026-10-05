import type { VisualizationView } from '../types';

export const VIEW_TABS: { id: VisualizationView; label: string }[] = [
  { id: 'model', label: 'Model View' },
  { id: 'head', label: 'Head View' },
  { id: 'neuron', label: 'Neuron View' },
];

export const tabId = (view: VisualizationView) => `tab-${view}`;
export const panelId = (view: VisualizationView) => `panel-${view}`;
