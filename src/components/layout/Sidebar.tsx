import type { ModelConfig, ModelOutput } from '../../types';

interface SidebarProps {
  models: ModelConfig[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
  output: ModelOutput | null;
}

export function Sidebar({ models, selectedModelId, onSelectModel, output }: SidebarProps) {
  const layers = output?.attention.attention.length ?? 0;
  const heads = output?.attention.attention[0]?.length ?? 0;

  return (
    <aside className="space-y-6 rounded-lg border border-slate-200 bg-white p-4">
      <div>
        <label htmlFor="model-select" className="block text-sm font-medium text-slate-700">
          Model
        </label>
        <select
          id="model-select"
          value={selectedModelId}
          onChange={(e) => onSelectModel(e.target.value)}
          className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm"
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
      </div>

      <dl className="grid grid-cols-2 gap-x-2 gap-y-1 text-sm">
        <dt className="text-slate-500">Source</dt>
        <dd className="truncate font-mono text-xs leading-5">{output?.modelId ?? '—'}</dd>
        <dt className="text-slate-500">Tokens</dt>
        <dd>{output?.attention.tokens.length ?? '—'}</dd>
        <dt className="text-slate-500">Layers</dt>
        <dd>{layers || '—'}</dd>
        <dt className="text-slate-500">Heads</dt>
        <dd>{heads || '—'}</dd>
      </dl>
    </aside>
  );
}
