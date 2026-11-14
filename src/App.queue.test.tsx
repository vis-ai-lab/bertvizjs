import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import type { ModelLoadInfo, ModelOutput } from './types';

/** Controls for the fake model: hold the next run open, or make it fail. */
const fake = vi.hoisted(() => ({
  holdNext: false,
  failNext: false,
  release: () => {},
  runs: [] as string[],
  /** Model the fake worker holds, set by `load` like the real worker. */
  loaded: null as string | null,
}));

vi.mock('./onnx/client', () => ({
  InferenceClient: class {
    load = vi.fn(async (modelId: string): Promise<ModelLoadInfo> => {
      fake.loaded = modelId;
      return {
        modelId,
        source: { kind: 'local', onnxUrl: 'm.onnx', tokenizerBaseUrl: '/', description: 'm.onnx' },
        inputNames: ['input_ids'],
        outputNames: ['attentions'],
        backend: 'wasm',
        selfTest: { text: 'x', tokens: ['x'], shapes: { attentions: [1, 1, 1, 1, 1] } },
        loadMs: 1,
        runMs: 1,
      };
    });
    run = vi.fn(async (text: string): Promise<ModelOutput> => {
      fake.runs.push(text);
      const fail = fake.failNext;
      fake.failNext = false;
      if (fake.holdNext) {
        fake.holdNext = false;
        await new Promise<void>((resolve) => (fake.release = resolve));
      }
      if (fail) throw new Error(`inference failed for ${text}`);
      const tokens = ['[CLS]', ...text.split(' '), '[SEP]'];
      const n = tokens.length;
      const row = Array<number>(n).fill(1 / n);
      return {
        modelId: fake.loaded ?? '',
        attention: { tokens, attention: [[Array.from({ length: n }, () => row)]] },
      };
    });
    dispose = vi.fn();
  },
}));

beforeEach(() => {
  Object.assign(fake, { holdNext: false, failNext: false, runs: [], loaded: null });
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({ onnx: 'model.onnx', outputs: ['attentions'] })),
  );
});

/** Longer than the 350 ms live-update debounce. */
const pastDebounce = () => new Promise((resolve) => setTimeout(resolve, 450));
const tokens = () => screen.getByRole('list', { name: 'Tokens' });

async function setup() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByText(/Found ONNX model/);
  const input = screen.getByLabelText('Input text');
  const setText = async (text: string) => {
    await user.clear(input);
    await user.type(input, text);
  };
  return { user, input, setText };
}

describe('App live run queue', () => {
  it('shows the latest input after typing A → B → A while A runs', async () => {
    const { user, setText } = await setup();
    await setText('alpha');
    fake.holdNext = true;
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(fake.runs).toEqual(['alpha']));

    await setText('bravo');
    await pastDebounce(); // B is queued behind the running A
    await setText('alpha');
    await pastDebounce(); // back to A: B must no longer be pending
    fake.release();

    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent(/heads over/));
    await pastDebounce(); // let any leftover queued run finish

    expect(tokens()).toHaveTextContent('alpha');
    expect(tokens()).not.toHaveTextContent('bravo');
  });

  it('runs a queued correction after the running request fails', async () => {
    const { user, setText } = await setup();
    await setText('first');
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(tokens()).toHaveTextContent('first'));

    fake.holdNext = true;
    fake.failNext = true;
    await setText('broken');
    await waitFor(() => expect(fake.runs).toContain('broken'));
    await setText('fixed');
    await pastDebounce(); // "fixed" is queued behind the failing run
    fake.release();

    await waitFor(() => expect(tokens()).toHaveTextContent('fixed'));
    expect(screen.getByRole('status')).not.toHaveTextContent(/inference failed/);
    expect(fake.runs.at(-1)).toBe('fixed');
  });

  it('runs a new model even while the previous model’s run is still pending', async () => {
    const { user, setText } = await setup();
    await setText('slow');
    fake.holdNext = true;
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(fake.runs).toEqual(['slow']));

    await user.selectOptions(screen.getByLabelText('Model'), 'distilbert-base-uncased');
    await screen.findByText(/Found ONNX model/);
    await setText('quick');
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('DistilBERT'));
    expect(tokens()).toHaveTextContent('quick');

    fake.release(); // the old BERT run finishes last and must be ignored
    await pastDebounce();
    expect(tokens()).toHaveTextContent('quick');
    expect(screen.getByRole('status')).toHaveTextContent('DistilBERT');
  });

  it('pauses live updates after a model switch until the next Visualize', async () => {
    const { user, setText } = await setup();
    await setText('first');
    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(tokens()).toHaveTextContent('first'));

    // Switch away and back without pressing Visualize, then type.
    await user.selectOptions(screen.getByLabelText('Model'), 'distilbert-base-uncased');
    await screen.findByText(/Found ONNX model/);
    await user.selectOptions(screen.getByLabelText('Model'), 'bert-base-uncased');
    await screen.findByText(/Found ONNX model/);
    await setText('second');
    await pastDebounce();
    expect(fake.runs).toEqual(['first']); // typing alone must not load or run a model

    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    await waitFor(() => expect(tokens()).toHaveTextContent('second'));
  });
});
