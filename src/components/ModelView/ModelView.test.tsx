import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { AttentionData } from '../../types';
import { ModelView } from './ModelView';

/** bert-base-uncased sized input: 12 layers × 12 heads, rows peaked on token `(q + l + h) % n`. */
function makeData(layers = 12, heads = 12, tokens = ['[CLS]', 'the', 'cat', 'sat', '[SEP]']) {
  const n = tokens.length;
  const data: AttentionData = {
    tokens,
    attention: Array.from({ length: layers }, (_, l) =>
      Array.from({ length: heads }, (_, h) =>
        Array.from({ length: n }, (_, q) =>
          Array.from({ length: n }, (_, k) => (k === (q + l + h) % n ? 0.6 : 0.4 / (n - 1))),
        ),
      ),
    ),
  };
  return data;
}

const head = (layer: number, h: number) =>
  screen.getByRole('button', { name: `Layer ${layer} head ${h}` });
const grid = () => screen.getByRole('group', { name: 'Attention heads by layer' });

describe('ModelView', () => {
  it('renders one thumbnail per layer and head', () => {
    render(<ModelView data={makeData()} />);

    expect(within(grid()).getAllByRole('button')).toHaveLength(144);
    expect(head(11, 11)).toBeInTheDocument();
  });

  it('selects a head, opens its detail and reports it', async () => {
    const user = userEvent.setup();
    const onSelectHead = vi.fn();
    const onClearSelection = vi.fn();
    render(
      <ModelView
        data={makeData()}
        onSelectHead={onSelectHead}
        onClearSelection={onClearSelection}
      />,
    );

    await user.click(head(3, 5));
    expect(onSelectHead).toHaveBeenCalledWith(3, 5);
    expect(head(3, 5)).toHaveAttribute('aria-pressed', 'true');
    const detail = screen.getByRole('region', { name: 'Layer 3 head 5 detail' });
    expect(within(detail).getByRole('list', { name: 'Query tokens' })).toHaveTextContent('cat');

    await user.click(head(3, 5));
    expect(onClearSelection).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('region', { name: /detail/ })).not.toBeInTheDocument();
  });

  it('follows a controlled selection', () => {
    const { rerender } = render(
      <ModelView data={makeData()} selectedHead={{ layer: 1, head: 2 }} />,
    );
    expect(head(1, 2)).toHaveAttribute('aria-pressed', 'true');

    // Out-of-range selections (e.g. from a larger model) are ignored.
    rerender(<ModelView data={makeData(2, 2)} selectedHead={{ layer: 5, head: 5 }} />);
    expect(screen.queryByRole('region', { name: /detail/ })).not.toBeInTheDocument();
  });

  it('hides and restores layers and heads', async () => {
    const user = userEvent.setup();
    render(<ModelView data={makeData()} />);

    await user.click(screen.getByRole('button', { name: 'Show layer 0' }));
    await user.click(screen.getByRole('button', { name: 'Show head 3' }));
    expect(screen.queryByRole('button', { name: 'Layer 0 head 0' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Layer 1 head 3' })).not.toBeInTheDocument();
    expect(within(grid()).getAllByRole('button')).toHaveLength(11 * 11);

    await user.click(screen.getByRole('button', { name: 'All layers' }));
    await user.click(screen.getByRole('button', { name: 'All heads' }));
    expect(within(grid()).getAllByRole('button')).toHaveLength(144);
  });

  it('moves focus with arrow keys and clears with Escape', async () => {
    const user = userEvent.setup();
    const onClearSelection = vi.fn();
    render(<ModelView data={makeData(3, 3)} onClearSelection={onClearSelection} />);

    expect(head(0, 0)).toHaveAttribute('tabindex', '0');
    head(0, 0).focus();
    await user.keyboard('{ArrowRight}{ArrowDown}');
    expect(head(1, 1)).toHaveFocus();
    expect(head(1, 1)).toHaveAttribute('tabindex', '0');
    expect(head(0, 0)).toHaveAttribute('tabindex', '-1');

    await user.keyboard('{Enter}');
    expect(head(1, 1)).toHaveAttribute('aria-pressed', 'true');
    await user.keyboard('{Escape}');
    expect(onClearSelection).toHaveBeenCalled();
    expect(head(1, 1)).toHaveAttribute('aria-pressed', 'false');
  });

  it('reports hovered heads', async () => {
    const user = userEvent.setup();
    const onHoverHead = vi.fn();
    render(<ModelView data={makeData(2, 2)} onHoverHead={onHoverHead} />);

    await user.hover(head(1, 0));
    expect(onHoverHead).toHaveBeenLastCalledWith({ layer: 1, head: 0 });
    expect(screen.getByText('Layer 1 · Head 0')).toBeInTheDocument();
    await user.unhover(head(1, 0));
    expect(onHoverHead).toHaveBeenLastCalledWith(null);
  });

  it('pins a focus token', async () => {
    const user = userEvent.setup();
    render(<ModelView data={makeData(1, 1)} />);

    const cat = screen.getByRole('button', { name: 'cat' });
    await user.click(cat);
    expect(cat).toHaveAttribute('aria-pressed', 'true');
    await user.click(cat);
    expect(cat).toHaveAttribute('aria-pressed', 'false');
  });

  it('keeps the detail graph scrollable from its left edge on narrow screens', async () => {
    const user = userEvent.setup();
    render(<ModelView data={makeData()} />);
    await user.click(head(0, 0));

    // jsdom has no layout, so check the structure that prevents clipping: centring
    // inside the scroll container (justify-center) pushes overflow past its left edge.
    const svg = screen.getByRole('img', { name: 'Attention lines for layer 0 head 0' });
    const inner = svg.parentElement;
    const scroller = inner?.parentElement;
    expect(scroller).toHaveClass('overflow-x-auto');
    expect(scroller).not.toHaveClass('justify-center');
    expect(inner).toHaveClass('mx-auto', 'w-max');
  });

  it('shows an error for inconsistent attention', () => {
    render(<ModelView data={{ tokens: ['a', 'b'], attention: [[[[1]]]] }} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Layer 0 head 0 is not 2×2.');
  });
});
