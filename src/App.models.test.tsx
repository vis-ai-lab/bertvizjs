import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import type { ModelLoadInfo, ModelOutput } from './types';

/**
 * The fake client behaves like the real worker: requests run one at a time in
 * order, and `run` uses whichever model the last finished `load` left behind.
 */
const fake = vi.hoisted(() => ({
  /** When set, `run` waits for `release()` before resolving. */
  hold: false,
  /** A model id whose `load` waits for `release()` before resolving. */
  holdLoadOf: null as string | null,
  release: () => {},
  /** Model each `run` executed on, in order. */
  ranOn: [] as (string | null)[],
  /** A model id whose next `load` fails. */
  failLoadOf: null as string | null,
  /** When set, the next `run` reports a different model than the one loaded. */
  wrongModelOnce: false,
  /** Every `load` call, in order. */
  loads: [] as string[],
  /** Models with a local export. */
  exported: ['bert-base-uncased'],
}));

vi.mock('./onnx/client', () => ({
  InferenceClient: class {
    private queue: Promise<unknown> = Promise.resolve();
    private current: string | null = null;

    private enqueue<T>(task: () => Promise<T>): Promise<T> {
      const result = this.queue.then(task);
      this.queue = result.catch(() => {});
      return result;
    }

    load = vi.fn((modelId: string) =>
      this.enqueue(async (): Promise<ModelLoadInfo> => {
        fake.loads.push(modelId);
        if (fake.failLoadOf === modelId) {
          fake.failLoadOf = null;
          this.current = null;
          throw new Error(`load failed for ${modelId}`);
        }
        if (fake.holdLoadOf === modelId) {
          fake.holdLoadOf = null;
          await new Promise<void>((resolve) => (fake.release = resolve));
        }
        this.current = modelId;
        return {
          modelId,
          source: {
            kind: 'local',
            onnxUrl: 'm.onnx',
            tokenizerBaseUrl: '/',
            description: 'm.onnx',
          },
          inputNames: ['input_ids'],
          outputNames: ['attentions'],
          backend: 'wasm',
          selfTest: { text: 'x', tokens: ['x'], shapes: { attentions: [1, 1, 1, 1, 1] } },
          loadMs: 1,
          runMs: 1,
        };
      }),
    );

    run = vi.fn(() =>
      this.enqueue(async (): Promise<ModelOutput> => {
        if (fake.hold) await new Promise<void>((resolve) => (fake.release = resolve));
        fake.ranOn.push(this.current);
        const wrong = fake.wrongModelOnce;
        fake.wrongModelOnce = false;
        return {
          modelId: wrong ? 'gpt2' : (this.current ?? ''),
          attention: { tokens: ['[CLS]', 'zebra', '[SEP]'], attention: [[identity(3)]] },
        };
      }),
    );

    dispose = vi.fn();
  },
}));

function identity(n: number) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
}

beforeEach(() => {
  Object.assign(fake, {
    hold: false,
    holdLoadOf: null,
    failLoadOf: null,
    wrongModelOnce: false,
    loads: [],
    ranOn: [],
    exported: ['bert-base-uncased'],
  });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) =>
      fake.exported.some((id) => url.includes(`/models/${id}/`))
        ? Response.json({ onnx: 'model.onnx', outputs: ['attentions'] })
        : new Response(null, { status: 404 }),
    ),
  );
});

const tokens = () => screen.getByRole('list', { name: 'Tokens' });
const modelSelect = () => screen.getByLabelText('Model');

async function runBert(user: ReturnType<typeof userEvent.setup>) {
  render(<App />);
  await screen.findByText(/Found ONNX model/);
  await user.click(screen.getByRole('button', { name: 'Visualize' }));
}

describe('App model switching', () => {
  it('drops the previous model’s output when switching to a model without an export', async () => {
    const user = userEvent.setup();
    await runBert(user);
    await waitFor(() => expect(tokens()).toHaveTextContent('zebra'));

    await user.selectOptions(modelSelect(), 'distilbert-base-uncased');
    await screen.findByText(/synthetic sample data/);
    expect(tokens()).not.toHaveTextContent('zebra');
    expect(tokens()).toHaveTextContent('cat');
    expect(screen.getByText('synthetic-sample')).toBeInTheDocument();
  });

  it('ignores a run that finishes after the model was switched', async () => {
    const user = userEvent.setup();
    fake.hold = true;
    await runBert(user);
    await screen.findByText('Running model…');

    await user.selectOptions(modelSelect(), 'distilbert-base-uncased');
    await screen.findByText(/synthetic sample data/);
    fake.release();

    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(tokens()).not.toHaveTextContent('zebra');
    expect(screen.getByRole('status')).toHaveTextContent(/synthetic sample data/);
  });

  it('runs BERT, not a still-loading DistilBERT, after switching BERT → DistilBERT → BERT', async () => {
    const user = userEvent.setup();
    fake.exported = ['bert-base-uncased', 'distilbert-base-uncased'];
    await runBert(user);
    await screen.findByText(/BERT base \(uncased\): /);

    // Start a DistilBERT load that stays pending…
    fake.holdLoadOf = 'distilbert-base-uncased';
    await user.selectOptions(modelSelect(), 'distilbert-base-uncased');
    await screen.findByText(/Found ONNX model/);
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await screen.findByText(/Loading DistilBERT/);

    // …then go back to BERT and run it while that load is still queued.
    await user.selectOptions(modelSelect(), 'bert-base-uncased');
    await screen.findByText(/Found ONNX model/);
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    fake.release();

    await screen.findByText(/BERT base \(uncased\): /);
    expect(fake.ranOn.at(-1)).toBe('bert-base-uncased');
    expect(screen.getByText('bert-base-uncased', { selector: 'dd' })).toBeInTheDocument();
  });

  it('retries a failed load on the next Visualize', async () => {
    const user = userEvent.setup();
    fake.failLoadOf = 'bert-base-uncased';
    await runBert(user);
    await screen.findByText('load failed for bert-base-uncased');

    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await screen.findByText(/BERT base \(uncased\): /);
    expect(fake.loads).toEqual(['bert-base-uncased', 'bert-base-uncased']);
    expect(tokens()).toHaveTextContent('zebra');
  });

  it('rejects output from the wrong model and reloads on the next run', async () => {
    const user = userEvent.setup();
    fake.wrongModelOnce = true;
    await runBert(user);
    await screen.findByText(/Expected output from bert-base-uncased but got gpt2/);
    expect(tokens()).not.toHaveTextContent('zebra');

    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await screen.findByText(/BERT base \(uncased\): /);
    expect(fake.loads).toEqual(['bert-base-uncased', 'bert-base-uncased']);
  });
});
