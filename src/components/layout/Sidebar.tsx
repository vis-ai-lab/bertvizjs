import { DOMAINS } from '../../onnx/models';
import type { ModelConfig, ModelDomain, ModelOutput } from '../../types';

interface SidebarProps {
  /** Text or DNA mode; picking one switches to that mode's default model. */
  domain: ModelDomain;
  onSelectDomain: (domain: ModelDomain) => void;
  /** Models of the current mode. */
  models: ModelConfig[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
  output: ModelOutput | null;
}

export function Sidebar({
  domain,
  onSelectDomain,
  models,
  selectedModelId,
  onSelectModel,
  output,
}: SidebarProps) {
  const layers = output?.attention.attention.length ?? 0;
  const heads = output?.attention.attention[0]?.length ?? 0;

  return (
    <aside className="space-y-6 rounded-lg border border-slate-200 bg-white p-4">
      <fieldset>
        <legend className="text-sm font-medium text-slate-700">Mode</legend>
        <div className="mt-1 grid gap-1 rounded-md bg-slate-100 p-1">
          {(Object.keys(DOMAINS) as ModelDomain[]).map((d) => (
            <label
              key={d}
              className={`cursor-pointer rounded px-2.5 py-1.5 text-left text-sm font-medium has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-indigo-500 ${
                d === domain
                  ? 'bg-white text-indigo-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <input
                type="radio"
                name="mode"
                value={d}
                checked={d === domain}
                onChange={() => onSelectDomain(d)}
                className="sr-only"
              />
              {DOMAINS[d].label}
            </label>
          ))}
        </div>
      </fieldset>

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
