import type { ModelOutput } from '../types';

export type RuntimeStatus =
  | { kind: 'idle' }
  | { kind: 'loading'; message: string }
  | { kind: 'ready' }
  | { kind: 'demo'; message: string }
  | { kind: 'error'; message: string };

interface RuntimeOutputPanelProps {
  status: RuntimeStatus;
  output: ModelOutput | null;
}

const STATUS_STYLES: Record<RuntimeStatus['kind'], string> = {
  idle: 'bg-slate-100 text-slate-700',
  loading: 'bg-sky-50 text-sky-800',
  ready: 'bg-emerald-50 text-emerald-800',
  demo: 'bg-amber-50 text-amber-800',
  error: 'bg-rose-50 text-rose-800',
};

/** Shows ONNX runtime status and the tokenized input. */
export function RuntimeOutputPanel({ status, output }: RuntimeOutputPanelProps) {
  return (
    <section aria-label="Runtime output" className="space-y-3">
      {'message' in status && (
        <p role="status" className={`rounded-md px-3 py-2 text-sm ${STATUS_STYLES[status.kind]}`}>
          {status.message}
        </p>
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
