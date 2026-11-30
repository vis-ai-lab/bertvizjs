import type { VisualizationView } from '../types';

/** Tab order; the first tab is the front page the app opens on. */
export const VIEW_TABS: { id: VisualizationView; label: string }[] = [
  { id: 'head', label: 'Head View' },
  { id: 'model', label: 'Model View' },
  { id: 'neuron', label: 'Neuron View' },
];

export const tabId = (view: VisualizationView) => `tab-${view}`;
export const panelId = (view: VisualizationView) => `panel-${view}`;
