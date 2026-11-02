import { useCallback, useEffect, useRef, useState } from 'react';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { ModelView, type HeadRef } from './components/ModelView';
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
import { HeadView, NeuronView } from './visualizations';

const DEMO_MESSAGE =
  'No exported ONNX model is configured yet. Showing synthetic sample data for “the cat sat on the mat”.';

/** Pause after the last keystroke before re-running a loaded model. */
const LIVE_DELAY_MS = 350;

export default function App() {
  const [prompt, setPrompt] = useState('The cat sat on the mat.');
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
  const loadedModelRef = useRef<string | null>(null);
  // One run at a time: text typed during a run is queued and only the latest is kept.
  const runningRef = useRef(false);
  const queuedTextRef = useRef<string | null>(null);
  const lastRunTextRef = useRef<string | null>(null);
  // Bumped on every model change; runs started before it must not touch the UI.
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

  /** Runs `text`; `live` runs come from typing and skip the busy status and repeats. */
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
      if (live && text === lastRunTextRef.current) return;
      if (runningRef.current) {
        queuedTextRef.current = text;
        return;
      }
      runningRef.current = true;
      try {
        clientRef.current ??= new InferenceClient();
        if (loadedModelRef.current !== modelId) {
          setStatus({ kind: 'loading', message: `Loading ${config.label}…` });
          const info = await clientRef.current.load(modelId);
          // The worker now holds this model even if the request is outdated.
          loadedModelRef.current = modelId;
          setLoadInfo(info);
          setLoadedModelId(modelId);
          if (outdated()) return;
        }
        let next: string | null = text;
        while (next !== null) {
          queuedTextRef.current = null;
          lastRunTextRef.current = next;
          if (!live) setStatus({ kind: 'loading', message: 'Running model…' });
          const result = await clientRef.current.run(next);
          if (outdated()) return;
          next = queuedTextRef.current;
          if (next !== null) continue; // newer text arrived; skip this stale result
          setOutput(result);
          const { attention } = result.attention;
          setStatus({
            kind: 'ready',
            message: `${config.label}: ${attention.length} layers × ${attention[0]?.length ?? 0} heads over ${result.attention.tokens.length} tokens.`,
          });
        }
      } catch (err) {
        if (outdated()) return;
        setStatus({ kind: 'error', message: err instanceof Error ? err.message : String(err) });
      } finally {
        runningRef.current = false;
      }
    },
    [modelId, source],
  );

  // Once a model is loaded, re-run it as the user types.
  useEffect(() => {
    if (!source || loadedModelId !== modelId || !prompt.trim()) return;
    const timer = setTimeout(() => void handleRun(prompt, true), LIVE_DELAY_MS);
    return () => clearTimeout(timer);
  }, [prompt, source, loadedModelId, modelId, handleRun]);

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
              onSubmit={() => void handleRun(prompt)}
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
                <ModelView
                  data={output.attention}
                  selectedHead={selectedHead}
                  onSelectHead={(layer, head) => setSelectedHead({ layer, head })}
                  onClearSelection={() => setSelectedHead(null)}
                />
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
