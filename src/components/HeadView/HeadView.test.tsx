import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { AttentionData } from '../../types';
import { HeadView } from './HeadView';

const tokens = ['[CLS]', 'the', 'cat', '[SEP]'];

/** 12 × 12 heads; head (l, h) puts 0.7 on key `(q + l + h) % n`, the rest spread evenly. */
function makeData(layers = 12, heads = 12): AttentionData {
  const n = tokens.length;
  return {
    tokens,
    attention: Array.from({ length: layers }, (_, l) =>
      Array.from({ length: heads }, (_, h) =>
        Array.from({ length: n }, (_, q) =>
          Array.from({ length: n }, (_, k) => (k === (q + l + h) % n ? 0.7 : 0.1)),
        ),
      ),
    ),
  };
}

const links = () => screen.getAllByTestId('attention-link');
const queryToken = (name: string) => screen.getByRole('button', { name: `Query token ${name}` });
const keyToken = (name: string) => screen.getByRole('button', { name: `Key token ${name}` });
const readout = () => screen.getByText(/attends|attended|Hover a token|→/, { selector: 'p' });

describe('HeadView', () => {
  it('draws every query → key line of the selected head', () => {
    render(<HeadView data={makeData()} />);

    expect(screen.getByRole('heading', { name: 'Layer 0 · Head 0' })).toBeInTheDocument();
    expect(
      within(screen.getByRole('list', { name: 'Query tokens' })).getAllByRole('listitem'),
    ).toHaveLength(4);
    expect(links()).toHaveLength(16);
  });

  it('switches layer and head and reports the selection', async () => {
    const user = userEvent.setup();
    const onSelectHead = vi.fn();
    render(<HeadView data={makeData()} onSelectHead={onSelectHead} />);

    await user.selectOptions(screen.getByLabelText('Layer'), '11');
    expect(onSelectHead).toHaveBeenLastCalledWith(11, 0);
    await user.click(screen.getByRole('button', { name: 'Head 5' }));
    expect(onSelectHead).toHaveBeenLastCalledWith(11, 5);
    expect(screen.getByRole('heading', { name: 'Layer 11 · Head 5' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Head 5' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('follows a synced selection and keeps it after the parent clears it', () => {
    const data = makeData();
    const { rerender } = render(<HeadView data={data} selectedHead={{ layer: 3, head: 7 }} />);
    expect(screen.getByRole('heading', { name: 'Layer 3 · Head 7' })).toBeInTheDocument();

    rerender(<HeadView data={data} selectedHead={null} />);
    expect(screen.getByRole('heading', { name: 'Layer 3 · Head 7' })).toBeInTheDocument();
  });

  it('starts from initialHead and clamps selections to the model', () => {
    const { rerender } = render(<HeadView data={makeData()} initialHead={{ layer: 2, head: 4 }} />);
    expect(screen.getByRole('heading', { name: 'Layer 2 · Head 4' })).toBeInTheDocument();

    rerender(<HeadView data={makeData(2, 4)} selectedHead={{ layer: 11, head: 11 }} />);
    expect(screen.getByRole('heading', { name: 'Layer 1 · Head 3' })).toBeInTheDocument();
  });

  it('shows only a hovered token’s lines with their weights', async () => {
    const user = userEvent.setup();
    render(<HeadView data={makeData()} />);

    // Layer 0 head 0: query "the" (1) puts 0.7 on key "the" (1).
    await user.hover(queryToken('the'));
    expect(links()).toHaveLength(4);
    expect(keyToken('the')).toHaveTextContent('0.700');
    expect(keyToken('cat')).toHaveTextContent('0.100');
    expect(readout()).toHaveTextContent('“the” attends most to “the” 0.700');

    await user.unhover(queryToken('the'));
    expect(links()).toHaveLength(16);

    await user.hover(keyToken('cat'));
    expect(links()).toHaveLength(4);
    expect(readout()).toHaveTextContent('“cat” is attended to most by “cat” 0.700');
  });

  it('shows a line’s exact weight on hover', async () => {
    const user = userEvent.setup();
    render(<HeadView data={makeData()} />);

    const first = links()[0];
    if (!first) throw new Error('no links');
    expect(first).toHaveTextContent('[CLS] → [CLS]: 0.700'); // native <title> tooltip
    await user.hover(first);
    expect(readout()).toHaveTextContent('“[CLS]” → “[CLS]”: 0.700');
  });

  it('updates a hovered line’s weight when live data changes', async () => {
    const user = userEvent.setup();
    const before = makeData();
    const { rerender } = render(<HeadView data={before} />);

    const first = links()[0];
    if (!first) throw new Error('no links');
    await user.hover(first);
    expect(readout()).toHaveTextContent('“[CLS]” → “[CLS]”: 0.700');

    // A new sentence arrives while the pointer stays on the same line.
    const after = structuredClone(before);
    const row = after.attention[0]?.[0]?.[0];
    if (!row) throw new Error('no row');
    row[0] = 0.55;
    rerender(<HeadView data={after} />);

    expect(links()[0]).toHaveTextContent('[CLS] → [CLS]: 0.550');
    expect(readout()).toHaveTextContent('“[CLS]” → “[CLS]”: 0.550');
  });

  it('keeps the graph scrollable from its left edge on narrow screens', () => {
    render(<HeadView data={makeData()} />);

    // jsdom has no layout, so check the structure that prevents clipping: centring
    // inside the scroll container (justify-center) pushes overflow past its left edge.
    const svg = screen.getByRole('img', { name: 'Attention lines for layer 0 head 0' });
    const inner = svg.parentElement;
    const scroller = inner?.parentElement;
    expect(scroller).toHaveClass('overflow-x-auto');
    expect(scroller).not.toHaveClass('justify-center');
    expect(inner).toHaveClass('mx-auto', 'w-max');
  });

  it('pins a token on click and unpins with Escape', async () => {
    const user = userEvent.setup();
    render(<HeadView data={makeData()} />);

    await user.click(queryToken('cat'));
    await user.unhover(queryToken('cat'));
    expect(queryToken('cat')).toHaveAttribute('aria-pressed', 'true');
    expect(links()).toHaveLength(4);

    await user.keyboard('{Escape}');
    expect(queryToken('cat')).toHaveAttribute('aria-pressed', 'false');
  });

  it('filters a sentence pair like BertViz’s attention menu', () => {
    // [CLS] a [SEP] | b [SEP] with uniform attention: 5 × 5 lines in total.
    const pair = ['[CLS]', 'a', '[SEP]', 'b', '[SEP]'];
    const uniform = pair.map(() => pair.map(() => 0.2));
    const data: AttentionData = { tokens: pair, attention: [[uniform]], sentenceBStart: 3 };
    const { rerender } = render(<HeadView data={data} />);
    expect(links()).toHaveLength(25);

    // A → B: 3 sentence-A queries × 2 sentence-B keys.
    rerender(<HeadView data={data} filter="ab" />);
    expect(links()).toHaveLength(6);
    expect(screen.getByRole('button', { name: 'Query token b' })).toHaveClass('opacity-40');
    expect(screen.getByRole('button', { name: 'Key token b' })).not.toHaveClass('opacity-40');
    // Dashed divider above the first sentence-B token, on both sides.
    expect(screen.getByRole('button', { name: 'Key token b' }).closest('li')).toHaveClass(
      'border-dashed',
    );

    rerender(<HeadView data={data} filter="bb" />);
    expect(links()).toHaveLength(4);
    // A single sentence ignores the filter.
    rerender(<HeadView data={{ ...data, sentenceBStart: undefined }} filter="ab" />);
    expect(links()).toHaveLength(25);
  });

  it('shows an error for inconsistent attention', () => {
    render(<HeadView data={{ tokens: ['a', 'b'], attention: [[[[1]]]] }} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Layer 0 head 0 is not 2×2.');
  });
});
