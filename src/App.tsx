import { useEffect, useRef, useState } from 'react';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { PromptInput } from './components/PromptInput';
import { RuntimeOutputPanel, type RuntimeStatus } from './components/RuntimeOutputPanel';
import { ViewTabs } from './components/ViewTabs';
import { panelId, tabId } from './components/viewTabsConfig';
import { sampleOutput } from './fixtures';
import {
  DEFAULT_MODEL_ID,
  getModelConfig,
  InferenceClient,
  MODELS,
  resolveModelSource,
} from './onnx';
import type { ModelLoadInfo, ModelOutput, ModelSource, VisualizationView } from './types';
import { HeadView, ModelView, NeuronView } from './visualizations';

const DEMO_MESSAGE =
  'No exported ONNX model is configured yet. Showing synthetic sample data for “the cat sat on the mat”.';

export default function App() {
  const [prompt, setPrompt] = useState('The cat sat on the mat.');
  const [modelId, setModelId] = useState(DEFAULT_MODEL_ID);
  const [view, setView] = useState<VisualizationView>('model');
  const [output, setOutput] = useState<ModelOutput | null>(sampleOutput);
  const [status, setStatus] = useState<RuntimeStatus>({ kind: 'demo', message: DEMO_MESSAGE });
  const [source, setSource] = useState<ModelSource | null>(null);
  const [loadInfo, setLoadInfo] = useState<ModelLoadInfo | null>(null);

  // The worker is created lazily on first real run and reused across runs.
  const clientRef = useRef<InferenceClient | null>(null);
  // The last load queued in the worker: which model it will hold once that load
  // finishes. The worker handles messages in order, so a run sent after `ready`
  // resolves runs on `id` unless another load was queued since.
  const workerModelRef = useRef<{
    id: string;
    ready: Promise<ModelLoadInfo>;
    done: boolean;
  } | null>(null);
  // Bumped by every run and model change; a run whose number is no longer
  // current is outdated and must not touch the UI.
  const requestRef = useRef(0);
  useEffect(() => () => clientRef.current?.dispose(), []);

  const selectModel = (id: string) => {
    if (id === modelId) return;
    requestRef.current++;
    setModelId(id);
    setSource(null);
    setOutput(sampleOutput);
    setStatus({ kind: 'loading', message: `Looking for ${getModelConfig(id).label}…` });
  };

  // Look for a local export (public/models/<id>/) or a configured onnxUrl.
  useEffect(() => {
    let cancelled = false;
    void resolveModelSource(getModelConfig(modelId)).then((found) => {
      if (cancelled) return;
      setSource(found);
      setStatus(
        found
          ? { kind: 'idle', message: `Found ONNX model at ${found.description}. Press Visualize.` }
          : { kind: 'demo', message: DEMO_MESSAGE },
      );
    });
    return () => {
      cancelled = true;
    };
  }, [modelId]);

  /** Queues a load of `id` unless it is already the last load queued; resolves when it finishes. */
  const loadModel = (client: InferenceClient, id: string): Promise<ModelLoadInfo> => {
    let entry = workerModelRef.current;
    if (entry?.id !== id) {
      const queued = { id, ready: client.load(id), done: false };
      workerModelRef.current = entry = queued;
      queued.ready.then(
        () => (queued.done = true),
        () => {
          // Let the next run retry a failed load.
          if (workerModelRef.current === queued) workerModelRef.current = null;
        },
      );
    }
    return entry.ready;
  };

  const handleRun = async () => {
    const config = getModelConfig(modelId);
    const request = ++requestRef.current;
    const outdated = () => request !== requestRef.current;
    if (!source) {
      setOutput(sampleOutput);
      setStatus({ kind: 'demo', message: DEMO_MESSAGE });
      return;
    }
    try {
      const client = (clientRef.current ??= new InferenceClient());
      const current = workerModelRef.current;
      if (current?.id !== modelId || !current.done) {
        setStatus({ kind: 'loading', message: `Loading ${config.label}…` });
      }
      // Wait for this model, queuing its load if another model was loaded last,
      // e.g. a DistilBERT load still pending after switching back to BERT.
      const info = await loadModel(client, modelId);
      setLoadInfo(info);
      if (outdated()) return;
      setStatus({ kind: 'loading', message: 'Running model…' });
      const result = await client.run(prompt);
      if (outdated()) return;
      if (result.modelId !== modelId) {
        // Defensive: the ordered worker makes this unreachable. Reload on the next run,
        // without dropping a newer load queued for another model meanwhile.
        if (workerModelRef.current?.id === modelId) workerModelRef.current = null;
        throw new Error(`Expected output from ${modelId} but got ${result.modelId}. Run again.`);
      }
      setOutput(result);
      const { attention } = result.attention;
      setStatus({
        kind: 'ready',
        message: `${config.label}: ${attention.length} layers × ${attention[0]?.length ?? 0} heads over ${result.attention.tokens.length} tokens.`,
      });
    } catch (err) {
      if (outdated()) return;
      setStatus({ kind: 'error', message: err instanceof Error ? err.message : String(err) });
    }
  };

  return (
    <div className="min-h-screen">
      <Header />
      <main className="mx-auto grid max-w-7xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[16rem_1fr]">
        <Sidebar
          models={MODELS}
          selectedModelId={modelId}
          onSelectModel={selectModel}
          output={output}
        />

        <div className="min-w-0 space-y-6">
          <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-4">
            <PromptInput
              value={prompt}
              onChange={setPrompt}
              onSubmit={() => void handleRun()}
              busy={status.kind === 'loading'}
            />
            <RuntimeOutputPanel
              status={status}
              output={output}
              loadInfo={loadInfo?.modelId === modelId ? loadInfo : null}
            />
          </section>

          <section className="rounded-lg border border-slate-200 bg-white">
            <ViewTabs active={view} onChange={setView} />
            <div
              id={panelId(view)}
              role="tabpanel"
              aria-labelledby={tabId(view)}
              tabIndex={0}
              className="p-4"
            >
              {!output ? (
                <p className="text-sm text-slate-500">Run a prompt to see attention.</p>
              ) : view === 'model' ? (
                <ModelView data={output.attention} />
              ) : view === 'head' ? (
                <HeadView data={output.attention} />
              ) : (
                <NeuronView output={output} />
              )}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
