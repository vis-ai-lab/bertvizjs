import { useCallback, useEffect, useRef, useState } from 'react';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { HeadView } from './components/HeadView';
import { ModelView } from './components/ModelView';
import { NeuronView } from './components/NeuronView';
import { PromptInput } from './components/PromptInput';
import { RuntimeOutputPanel, type RuntimeStatus } from './components/RuntimeOutputPanel';
import { ViewTabs } from './components/ViewTabs';
import { panelId, tabId } from './components/viewTabsConfig';
import { ATTENTION_FILTERS } from './components/shared/attention';
import { sampleOutput } from './fixtures';
import {
  DEFAULT_MODEL_ID,
  getModelConfig,
  InferenceClient,
  MODELS,
  resolveModelSource,
} from './onnx';
import type {
  AttentionFilter,
  HeadRef,
  ModelLoadInfo,
  ModelOutput,
  ModelSource,
  VisualizationView,
} from './types';

const DEMO_MESSAGE =
  'No exported ONNX model is configured yet. Showing synthetic sample data for “the cat sat on the mat”.';

/** Pause after the last keystroke before re-running a loaded model. */
const LIVE_DELAY_MS = 350;

/** One run request (sentence A plus optional sentence B) as a comparable string key. */
const inputKey = (text: string, textB: string) => JSON.stringify([text, textB.trim()]);
const parseInputKey = (key: string) => JSON.parse(key) as [string, string];

export default function App() {
  const [prompt, setPrompt] = useState('The cat sat on the mat.');
  const [promptB, setPromptB] = useState('');
  const [filter, setFilter] = useState<AttentionFilter>('all');
  const [modelId, setModelId] = useState(DEFAULT_MODEL_ID);
  const [view, setView] = useState<VisualizationView>('model');
  const [output, setOutput] = useState<ModelOutput | null>(sampleOutput);
  const [status, setStatus] = useState<RuntimeStatus>({ kind: 'demo', message: DEMO_MESSAGE });
  const [source, setSource] = useState<ModelSource | null>(null);
  const [loadInfo, setLoadInfo] = useState<ModelLoadInfo | null>(null);
  const [loadedModelId, setLoadedModelId] = useState<string | null>(null);
  // Shared by all views so Head / Neuron View can follow the Model View selection.
  const [selectedHead, setSelectedHead] = useState<HeadRef | null>(null);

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
  // Latest input wins: one run loop per model keeps running the newest requested
  // text until a result matches it; older results and errors are discarded.
  const runningForRef = useRef<number | null>(null); // requestRef value of the active loop
  // Both hold `inputKey`s, so a pair counts as one request.
  const wantedTextRef = useRef<string | null>(null);
  const shownTextRef = useRef<string | null>(null); // input whose result is on screen
  // Bumped on every model change; runs started before it must not touch the UI.
  const requestRef = useRef(0);
  useEffect(() => () => clientRef.current?.dispose(), []);

  const selectModel = (id: string) => {
    if (id === modelId) return;
    requestRef.current++;
    // Live updates resume only after the new model's first Visualize.
    setLoadedModelId(null);
    wantedTextRef.current = null;
    shownTextRef.current = null;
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

  /** Runs an `inputKey`; `live` runs come from typing and skip the busy status and repeats. */
  const handleRun = useCallback(
    async (text: string, live = false) => {
      const config = getModelConfig(modelId);
      const request = requestRef.current;
      const outdated = () => request !== requestRef.current;
      if (!source) {
        setOutput(sampleOutput);
        setStatus({ kind: 'demo', message: DEMO_MESSAGE });
        return;
      }
      // Record the newest text before any skip, so it replaces whatever is queued.
      wantedTextRef.current = text;
      if (runningForRef.current === request) return; // the active loop will run it
      if (live && text === shownTextRef.current) return; // already on screen
      runningForRef.current = request;
      const fail = (err: unknown) =>
        setStatus({ kind: 'error', message: err instanceof Error ? err.message : String(err) });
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
        setLoadedModelId(modelId);
        for (;;) {
          const next: string = wantedTextRef.current ?? text;
          if (!live) setStatus({ kind: 'loading', message: 'Running model…' });
          let result: ModelOutput;
          try {
            const [a, b] = parseInputKey(next);
            result = await (b ? client.run(a, b) : client.run(a));
          } catch (err) {
            if (outdated()) return;
            if (wantedTextRef.current !== next) continue; // a correction is waiting; run it
            shownTextRef.current = null;
            fail(err);
            return;
          }
          if (outdated()) return;
          if (result.modelId !== modelId) {
            // Defensive: the ordered worker makes this unreachable. Reload on the next run,
            // without dropping a newer load queued for another model meanwhile.
            if (workerModelRef.current?.id === modelId) workerModelRef.current = null;
            throw new Error(
              `Expected output from ${modelId} but got ${result.modelId}. Run again.`,
            );
          }
          if (wantedTextRef.current !== next) continue; // newer text arrived; skip this result
          shownTextRef.current = next;
          setOutput(result);
          const { attention } = result.attention;
          setStatus({
            kind: 'ready',
            message: `${config.label}: ${attention.length} layers × ${attention[0]?.length ?? 0} heads over ${result.attention.tokens.length} tokens.`,
          });
          return;
        }
      } catch (err) {
        if (!outdated()) fail(err);
      } finally {
        if (runningForRef.current === request) runningForRef.current = null;
      }
    },
    [modelId, source],
  );

  // Once a model is loaded, re-run it as the user types.
  useEffect(() => {
    if (!source || loadedModelId !== modelId || !prompt.trim()) return;
    const timer = setTimeout(() => void handleRun(inputKey(prompt, promptB), true), LIVE_DELAY_MS);
    return () => clearTimeout(timer);
  }, [prompt, promptB, source, loadedModelId, modelId, handleRun]);

  // The filter only applies to sentence pairs; a single sentence always shows all attention.
  const isPair = output?.attention.sentenceBStart !== undefined;
  const activeFilter: AttentionFilter = isPair ? filter : 'all';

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
              valueB={promptB}
              onChangeB={setPromptB}
              onSubmit={() => void handleRun(inputKey(prompt, promptB))}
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
            {isPair && (
              <div className="flex items-center gap-2 border-b border-slate-200 px-4 py-2 text-sm">
                <label htmlFor="attention-filter" className="font-medium text-slate-700">
                  Attention
                </label>
                <select
                  id="attention-filter"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value as AttentionFilter)}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-sm"
                >
                  {ATTENTION_FILTERS.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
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
                <ModelView
                  data={output.attention}
                  selectedHead={selectedHead}
                  onSelectHead={(layer, head) => setSelectedHead({ layer, head })}
                  onClearSelection={() => setSelectedHead(null)}
                  filter={activeFilter}
                />
              ) : view === 'head' ? (
                <HeadView
                  data={output.attention}
                  selectedHead={selectedHead}
                  onSelectHead={(layer, head) => setSelectedHead({ layer, head })}
                  filter={activeFilter}
                />
              ) : (
                <NeuronView
                  output={output}
                  selectedHead={selectedHead}
                  onSelectHead={(layer, head) => setSelectedHead({ layer, head })}
                  filter={activeFilter}
                />
              )}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
