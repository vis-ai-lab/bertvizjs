import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { ModelOutput } from '../../types';
import { NeuronView } from './NeuronView';
import { dot, softmax } from './neuronViewUtils';

const tokens = ['[CLS]', 'the', 'cat', '[SEP]'];
const HEAD_DIM = 8; // cells are 16px wide (see cellWidthFor)

/** Deterministic q/k vectors whose attention really is softmax(q·k/√d), like a real model. */
function makeOutput(layers = 3, heads = 4): ModelOutput {
  const vec = (seed: number) =>
    Array.from({ length: HEAD_DIM }, (_, d) => Math.round(Math.sin(seed * 7 + d * 3) * 300) / 100);
  const queries = Array.from({ length: layers }, (_, l) =>
    Array.from({ length: heads }, (_, h) => tokens.map((_, t) => vec(l * 100 + h * 10 + t))),
  );
  const keys = Array.from({ length: layers }, (_, l) =>
    Array.from({ length: heads }, (_, h) => tokens.map((_, t) => vec(l * 100 + h * 10 + t + 50))),
  );
  const attention = queries.map((layer, l) =>
    layer.map((qs, h) =>
      qs.map((q) => softmax((keys[l]?.[h] ?? []).map((k) => dot(q, k) / Math.sqrt(HEAD_DIM)))),
    ),
  );
  return { modelId: 'test', attention: { tokens, attention }, neuron: { queries, keys } };
}

const strips = (name: RegExp) => screen.queryAllByRole('img', { name });
const queryToken = (t: string) => screen.getByRole('button', { name: `Query token ${t}` });
const readout = () =>
  screen.getByText(/Hover or click|attends most|q\(|k\(|neuron \d/, { selector: 'p' });

describe('NeuronView', () => {
  it('shows q and k strips for every token, and q × k only once a query is picked', () => {
    render(<NeuronView output={makeOutput()} />);

    expect(strips(/^Query vector of/)).toHaveLength(4);
    expect(strips(/^Key vector of/)).toHaveLength(4);
    expect(strips(/^q × k for/)).toHaveLength(0);
    expect(screen.queryAllByTestId('neuron-link')).toHaveLength(0);
    // Each strip has one cell per neuron.
    expect(strips(/^Query vector of cat/)[0]?.querySelectorAll('rect')).toHaveLength(HEAD_DIM);
    expect(screen.getByText(/reproduces this head’s attention weights/)).toBeInTheDocument();
  });

  it('breaks down a hovered query’s attention to every key', async () => {
    const user = userEvent.setup();
    const output = makeOutput();
    render(<NeuronView output={output} />);

    await user.hover(queryToken('cat'));
    expect(strips(/^q × k for/)).toHaveLength(4);
    expect(screen.getAllByTestId('neuron-link')).toHaveLength(4);

    // The softmax column reproduces the model's attention for layer 0, head 0.
    const expected = output.attention.attention[0]?.[0]?.[2] ?? [];
    const grid = screen.getByRole('group', { name: 'Neurons for layer 0 head 0' });
    for (const w of expected)
      expect(within(grid).getAllByText(w.toFixed(3)).length).toBeGreaterThan(0);
    expect(readout()).toHaveTextContent(/^“cat” attends most to/);

    await user.unhover(queryToken('cat'));
    expect(strips(/^q × k for/)).toHaveLength(0);
  });

  it('pins a query on click and unpins with Escape', async () => {
    const user = userEvent.setup();
    render(<NeuronView output={makeOutput()} />);

    await user.click(queryToken('the'));
    await user.unhover(queryToken('the'));
    expect(queryToken('the')).toHaveAttribute('aria-pressed', 'true');
    expect(strips(/^q × k for/)).toHaveLength(4);

    await user.keyboard('{Escape}');
    expect(queryToken('the')).toHaveAttribute('aria-pressed', 'false');
  });

  it('shows exact values for a hovered neuron and highlights it in every strip', async () => {
    const user = userEvent.setup();
    const output = makeOutput();
    render(<NeuronView output={output} />);
    await user.click(queryToken('cat'));

    // jsdom puts every strip at x = 0, so clientX 40 is neuron 2 (16px cells).
    const product = strips(/^q × k for the$/)[0];
    if (!product) throw new Error('no product strip');
    fireEvent.mouseMove(product, { clientX: 40 });

    const q = output.neuron?.queries[0]?.[0]?.[2]?.[2] ?? NaN;
    const k = output.neuron?.keys[0]?.[0]?.[1]?.[2] ?? NaN;
    expect(readout()).toHaveTextContent(
      `neuron 2: q(“cat”) ${q.toFixed(3)} × k(“the”) ${k.toFixed(3)} = ${(q * k).toFixed(3)}`,
    );
    // 4 q + 4 k + 4 q × k strips, each outlining neuron 2.
    expect(screen.getAllByTestId('neuron-highlight')).toHaveLength(12);

    fireEvent.mouseLeave(product);
    expect(screen.queryAllByTestId('neuron-highlight')).toHaveLength(0);
  });

  it('switches layer and head, reports the pick and follows a synced selection', async () => {
    const user = userEvent.setup();
    const onSelectHead = vi.fn();
    const output = makeOutput();
    const { rerender } = render(<NeuronView output={output} onSelectHead={onSelectHead} />);

    await user.selectOptions(screen.getByLabelText('Layer'), '2');
    await user.click(screen.getByRole('button', { name: 'Head 3' }));
    expect(onSelectHead).toHaveBeenLastCalledWith(2, 3);
    expect(screen.getByRole('heading', { name: 'Layer 2 · Head 3' })).toBeInTheDocument();

    rerender(<NeuronView output={output} selectedHead={{ layer: 1, head: 0 }} />);
    expect(screen.getByRole('heading', { name: 'Layer 1 · Head 0' })).toBeInTheDocument();
    // Out-of-range selections (e.g. from a larger model) are clamped.
    rerender(<NeuronView output={output} selectedHead={{ layer: 11, head: 11 }} />);
    expect(screen.getByRole('heading', { name: 'Layer 2 · Head 3' })).toBeInTheDocument();
  });

  it('applies the sentence-pair filter to queries, keys and lines', async () => {
    const user = userEvent.setup();
    // tokens: [CLS] the | cat [SEP] — treat "cat" (index 2) as the start of sentence B.
    const output = makeOutput();
    output.attention.sentenceBStart = 2;
    render(<NeuronView output={output} filter="ba" />);

    // B → A: only sentence-B tokens can be queries, only sentence-A tokens are keys.
    expect(queryToken('the')).toBeDisabled();
    await user.click(queryToken('cat'));
    expect(strips(/^q × k for/).map((el) => el.getAttribute('aria-label'))).toEqual([
      'q × k for [CLS]',
      'q × k for the',
    ]);
    expect(screen.getAllByTestId('neuron-link')).toHaveLength(2);
    expect(readout()).toHaveTextContent(/^“cat” attends most to “(\[CLS\]|the)”/);
  });

  it('clears a hovered neuron when the sentence filter hides its strip', async () => {
    const user = userEvent.setup();
    const output = makeOutput();
    output.attention.sentenceBStart = 2; // [CLS] the | cat [SEP]
    const { rerender } = render(<NeuronView output={output} />);
    await user.click(queryToken('the'));

    const product = strips(/^q × k for cat$/)[0];
    if (!product) throw new Error('no product strip');
    fireEvent.mouseMove(product, { clientX: 40 });
    expect(readout()).toHaveTextContent(/^neuron 2: .*k\(“cat”\)/);

    // A → A hides sentence-B keys, so the "cat" strip and its readout must go.
    rerender(<NeuronView output={output} filter="aa" />);
    expect(strips(/^q × k for cat$/)).toHaveLength(0);
    expect(readout()).toHaveTextContent(/^“the” attends most to/);
    expect(screen.queryAllByTestId('neuron-highlight')).toHaveLength(0);
  });

  it('explains when the output has no query/key vectors', () => {
    render(<NeuronView output={{ ...makeOutput(), neuron: undefined }} />);
    expect(screen.getByRole('alert')).toHaveTextContent('has no query/key vectors');
  });

  it('warns when the q/k vectors do not reproduce the attention', () => {
    const output = makeOutput();
    const uniform = tokens.map(() => tokens.map(() => 1 / tokens.length));
    output.attention.attention[0]![0] = uniform;
    render(<NeuronView output={output} />);
    expect(screen.getByText(/differs from this head’s attention/)).toBeInTheDocument();
  });
});
