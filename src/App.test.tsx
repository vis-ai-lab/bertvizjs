import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import App from './App';

describe('App', () => {
  it('renders the header, prompt input and view tabs', () => {
    render(<App />);

    expect(
      screen.getByRole('heading', { name: /BertVizJS - Interactive Attention Visualization/ }),
    ).toBeInTheDocument();
    expect(screen.getByLabelText('Input text')).toBeInTheDocument();
    expect(screen.getAllByRole('tab').map((t) => t.textContent)).toEqual([
      'Model View',
      'Head View',
      'Neuron View',
    ]);
  });

  it('shows sample data while no ONNX model is configured', () => {
    render(<App />);

    expect(screen.getByRole('status')).toHaveTextContent(/synthetic sample data/);
    expect(screen.getByRole('button', { name: 'Layer 0 head 0' })).toBeInTheDocument();
  });

  it('reports a local ONNX export when one is served', async () => {
    const manifest = { onnx: 'model_quantized.onnx', outputs: ['attentions'] };
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json(manifest)),
    );
    render(<App />);

    expect(await screen.findByRole('status')).toHaveTextContent(
      'Found ONNX model at /models/bert-base-uncased/model_quantized.onnx',
    );
  });

  it('switches between visualization views', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('tab', { name: 'Head View' }));
    expect(screen.getByRole('tabpanel')).toHaveAccessibleName('Head View');
    expect(screen.getByRole('list', { name: 'Query tokens' })).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Neuron View' }));
    expect(screen.getByRole('heading', { name: 'Neuron View' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Query token cat' })).toBeInTheDocument();
  });

  it('syncs the selected head between Model View and Head View', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('button', { name: 'Layer 1 head 2' }));
    await user.click(screen.getByRole('tab', { name: 'Head View' }));
    expect(screen.getByRole('heading', { name: 'Layer 1 · Head 2' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Head 3' }));
    await user.click(screen.getByRole('tab', { name: 'Model View' }));
    expect(screen.getByRole('button', { name: 'Layer 1 head 3' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });

  it('disables the run button for empty input', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.clear(screen.getByLabelText('Input text'));
    expect(screen.getByRole('button', { name: 'Visualize' })).toBeDisabled();
  });
});
