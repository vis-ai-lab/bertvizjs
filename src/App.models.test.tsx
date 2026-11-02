import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import type { ModelLoadInfo, ModelOutput } from './types';

const fake = vi.hoisted(() => ({
  /** When set, `run` waits for `release()` before resolving. */
  hold: false,
  release: () => {},
}));

vi.mock('./onnx/client', () => ({
  InferenceClient: class {
    load = vi.fn(async (modelId: string): Promise<ModelLoadInfo> => ({
      modelId,
      source: { kind: 'local', onnxUrl: 'm.onnx', tokenizerBaseUrl: '/', description: 'm.onnx' },
      inputNames: ['input_ids'],
      outputNames: ['attentions'],
      backend: 'wasm',
      selfTest: { text: 'x', tokens: ['x'], shapes: { attentions: [1, 1, 1, 1, 1] } },
      loadMs: 1,
      runMs: 1,
    }));
    run = vi.fn(async (): Promise<ModelOutput> => {
      if (fake.hold) await new Promise<void>((resolve) => (fake.release = resolve));
      return {
        modelId: 'bert-base-uncased',
        attention: { tokens: ['[CLS]', 'zebra', '[SEP]'], attention: [[identity(3)]] },
      };
    });
    dispose = vi.fn();
  },
}));

function identity(n: number) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
}

beforeEach(() => {
  fake.hold = false;
  // Only BERT has a local export.
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) =>
      url.includes('/models/bert-base-uncased/')
        ? Response.json({ onnx: 'model.onnx', outputs: ['attentions'] })
        : new Response(null, { status: 404 }),
    ),
  );
});

const tokens = () => screen.getByRole('list', { name: 'Tokens' });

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

    await user.selectOptions(screen.getByLabelText('Model'), 'distilbert-base-uncased');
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

    await user.selectOptions(screen.getByLabelText('Model'), 'distilbert-base-uncased');
    await screen.findByText(/synthetic sample data/);
    fake.release();

    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(tokens()).not.toHaveTextContent('zebra');
    expect(screen.getByRole('status')).toHaveTextContent(/synthetic sample data/);
  });
});
