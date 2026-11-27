import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import App from './App';
import type { ModelLoadInfo, ModelOutput } from './types';

const { run } = vi.hoisted(() => ({
  /** Fake BERT run: one token per word, 12 layers × 12 uniform heads. */
  run: vi.fn(async (text: string): Promise<ModelOutput> => {
    const tokens = ['[CLS]', ...text.trim().split(/\s+/), '[SEP]'];
    const n = tokens.length;
    const matrix = Array.from({ length: n }, () => Array<number>(n).fill(1 / n));
    return {
      modelId: 'bert-base-uncased',
      attention: { tokens, attention: Array.from({ length: 12 }, () => Array(12).fill(matrix)) },
    };
  }),
}));

vi.mock('./onnx/client', () => ({
  InferenceClient: class {
    load = vi.fn(async (modelId: string): Promise<ModelLoadInfo> => ({
      modelId,
      source: { kind: 'local', onnxUrl: 'm.onnx', tokenizerBaseUrl: '/', description: 'm.onnx' },
      inputNames: ['input_ids'],
      outputNames: ['attentions'],
      backend: 'wasm',
      selfTest: { text: 'x', tokens: ['x'], shapes: { attentions: [12, 1, 12, 1, 1] } },
      loadMs: 1,
      runMs: 1,
    }));
    run = run;
    dispose = vi.fn();
  },
}));

describe('App with a local ONNX export', () => {
  it('re-runs the model as the user types once it is loaded', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json({ onnx: 'model.onnx', outputs: ['attentions'] })),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByText(/Found ONNX model/);

    const input = screen.getByLabelText('Input text');
    await user.clear(input);
    await user.type(input, 'the cat');
    expect(run).not.toHaveBeenCalled(); // no surprise model download before Visualize

    await user.click(screen.getByRole('button', { name: 'Visualize' }));
    expect(await screen.findByRole('status')).toHaveTextContent(
      '12 layers × 12 heads over 4 tokens',
    );
    await user.click(screen.getByRole('tab', { name: 'Model View' }));
    const grid = screen.getByRole('group', { name: 'Attention heads by layer' });
    expect(within(grid).getAllByRole('button')).toHaveLength(144);

    await user.type(input, ' sat');
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('over 5 tokens'));
    expect(run).toHaveBeenLastCalledWith('the cat sat');
    // Debounced: typing " sat" triggers one run, not one per keystroke.
    expect(run).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('button', { name: 'sat' })).toBeInTheDocument();

    // Head View re-renders from the same live output.
    await user.click(screen.getByRole('tab', { name: 'Head View' }));
    await user.type(input, ' down');
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Query token down' })).toBeInTheDocument(),
    );
    expect(run).toHaveBeenLastCalledWith('the cat sat down');
    expect(screen.getAllByTestId('attention-link')).toHaveLength(6 * 6);
  });
});
