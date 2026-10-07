import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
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
    expect(screen.getByRole('img', { name: 'Layer 0 head 0' })).toBeInTheDocument();
  });

  it('switches between visualization views', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('tab', { name: 'Head View' }));
    expect(screen.getByRole('tabpanel')).toHaveAccessibleName('Head View');
    expect(screen.getByTestId('head-view-tokens')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Neuron View' }));
    expect(screen.getByText(/Query\/key vectors available/)).toBeInTheDocument();
  });

  it('disables the run button for empty input', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.clear(screen.getByLabelText('Input text'));
    expect(screen.getByRole('button', { name: 'Visualize' })).toBeDisabled();
  });
});
