import type { ExecutionBackend, ModelLoadInfo, ModelOutput } from '../types';

export type RuntimeStatus =
  | { kind: 'idle'; message: string }
  | { kind: 'loading'; message: string }
  | { kind: 'ready'; message: string }
  | { kind: 'demo'; message: string }
  | { kind: 'error'; message: string };

interface RuntimeOutputPanelProps {
  status: RuntimeStatus;
  output: ModelOutput | null;
  /** Self-test result from the last model load, if a real model is loaded. */
  loadInfo?: ModelLoadInfo | null;
}

const STATUS_STYLES: Record<RuntimeStatus['kind'], string> = {
  idle: 'bg-slate-100 text-slate-700',
  loading: 'bg-sky-50 text-sky-800',
  ready: 'bg-emerald-50 text-emerald-800',
  demo: 'bg-amber-50 text-amber-800',
  error: 'bg-rose-50 text-rose-800',
};

const formatDims = (dims: number[]) => `[${dims.join(', ')}]`;

const BACKEND_LABELS: Record<ExecutionBackend, string> = {
  webgpu: 'WebGPU',
  wasm: 'WASM (CPU)',
};

/** Shows ONNX runtime status, the model self-test and the tokenized input. */
export function RuntimeOutputPanel({ status, output, loadInfo }: RuntimeOutputPanelProps) {
  return (
    <section aria-label="Runtime output" className="space-y-3">
      <p role="status" className={`rounded-md px-3 py-2 text-sm ${STATUS_STYLES[status.kind]}`}>
        {status.message}
      </p>
      {loadInfo && (
        <details className="rounded-md border border-slate-200 px-3 py-2 text-sm">
          <summary className="cursor-pointer text-slate-700">
            Model check: {loadInfo.selfTest.tokens.length}-token self-test passed
          </summary>
          <dl
            aria-label="Model check"
            className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs"
          >
            <dt className="text-slate-500">Source</dt>
            <dd className="font-mono break-all">{loadInfo.source.description}</dd>
            <dt className="text-slate-500">Backend</dt>
            <dd>
              {BACKEND_LABELS[loadInfo.backend]}
              {loadInfo.fallbackReason && (
                <span className="block text-amber-700">
                  Fell back after: {loadInfo.fallbackReason}
                </span>
              )}
            </dd>
            <dt className="text-slate-500">Inputs</dt>
            <dd className="font-mono">{loadInfo.inputNames.join(', ')}</dd>
            {Object.entries(loadInfo.selfTest.shapes).map(([name, dims]) => (
              <div key={name} className="contents">
                <dt className="text-slate-500">{name}</dt>
                <dd className="font-mono">{formatDims(dims)}</dd>
              </div>
            ))}
            <dt className="text-slate-500">Timing</dt>
            <dd>
              load {Math.round(loadInfo.loadMs)} ms, self-test run {Math.round(loadInfo.runMs)} ms
            </dd>
          </dl>
        </details>
      )}
      {output && (
        <ol aria-label="Tokens" className="flex flex-wrap gap-1.5">
          {output.attention.tokens.map((token, i) => (
            <li
              key={i}
              className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-700"
            >
              {token}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
