import { useEffect, useRef, useState } from 'react';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { PromptInput } from './components/PromptInput';
import { RuntimeOutputPanel, type RuntimeStatus } from './components/RuntimeOutputPanel';
import { ViewTabs } from './components/ViewTabs';
import { panelId, tabId } from './components/viewTabsConfig';
import { sampleOutput } from './fixtures';
import { DEFAULT_MODEL_ID, getModelConfig, InferenceClient, MODELS } from './onnx';
import type { ModelOutput, VisualizationView } from './types';
import { HeadView, ModelView, NeuronView } from './visualizations';

const DEMO_MESSAGE =
  'No exported ONNX model is configured yet. Showing synthetic sample data for “the cat sat on the mat”.';

export default function App() {
  const [prompt, setPrompt] = useState('The cat sat on the mat.');
  const [modelId, setModelId] = useState(DEFAULT_MODEL_ID);
  const [view, setView] = useState<VisualizationView>('model');
  const [output, setOutput] = useState<ModelOutput | null>(sampleOutput);
  const [status, setStatus] = useState<RuntimeStatus>({ kind: 'demo', message: DEMO_MESSAGE });

  // The worker is created lazily on first real run and reused across runs.
  const clientRef = useRef<InferenceClient | null>(null);
  const loadedModelRef = useRef<string | null>(null);
  useEffect(() => () => clientRef.current?.dispose(), []);

  const handleRun = async () => {
    const config = getModelConfig(modelId);
    if (!config.onnxUrl) {
      setOutput(sampleOutput);
      setStatus({ kind: 'demo', message: DEMO_MESSAGE });
      return;
    }
    try {
      clientRef.current ??= new InferenceClient();
      if (loadedModelRef.current !== modelId) {
        setStatus({ kind: 'loading', message: `Loading ${config.label}…` });
        await clientRef.current.load(modelId);
        loadedModelRef.current = modelId;
      }
      setStatus({ kind: 'loading', message: 'Running model…' });
      setOutput(await clientRef.current.run(prompt));
      setStatus({ kind: 'ready' });
    } catch (err) {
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
          onSelectModel={setModelId}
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
            <RuntimeOutputPanel status={status} output={output} />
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
