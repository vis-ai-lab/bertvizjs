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
      'Head View',
      'Model View',
      'Neuron View',
    ]);
  });

  it('keeps Visualize disabled until it has found the model, then finds BERT on the Hub', async () => {
    render(<App />);

    // Sample views right away, but no Visualize yet: a click now would only show sample data.
    expect(screen.getByRole('status')).toHaveTextContent('Looking for BERT base (uncased)…');
    expect(screen.getByRole('button', { name: 'Finding model…' })).toBeDisabled();
    // Head View is the front page.
    expect(screen.getByRole('tabpanel')).toHaveAccessibleName('Head View');
    expect(screen.getByRole('heading', { name: 'Layer 0 · Head 0' })).toBeInTheDocument();

    // No local export in tests, so BERT resolves to its onnxUrl (nothing downloads before Visualize).
    // Wait for the text itself: the status box exists from the start, saying "Looking for…".
    expect(
      await screen.findByText(
        /Found ONNX model at https:\/\/huggingface\.co\/elyyyyysa\/bertvizjs-bert-base-uncased\/resolve\/main\/model\.onnx/,
      ),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Visualize' })).toBeEnabled();
  });

  it('shows sample data for a model with no export or onnxUrl', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.selectOptions(screen.getByLabelText('Model'), 'distilbert-base-uncased');
    expect(await screen.findByText(/synthetic sample data/)).toBeInTheDocument();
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

    expect(screen.getByRole('tab', { name: 'Head View' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('list', { name: 'Query tokens' })).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Model View' }));
    expect(screen.getByRole('tabpanel')).toHaveAccessibleName('Model View');
    expect(screen.getByRole('button', { name: 'Layer 0 head 0' })).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Neuron View' }));
    expect(screen.getByRole('heading', { name: 'Neuron View' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Query token cat' })).toBeInTheDocument();
  });

  it('syncs the selected head between Model View and Head View', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('tab', { name: 'Model View' }));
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

  it('switches between text and DNA mode', async () => {
    const user = userEvent.setup();
    render(<App />);
    const modelOptions = () =>
      Array.from(screen.getByLabelText('Model').querySelectorAll('option'), (o) => o.textContent);
    expect(modelOptions()).toContain('BERT base (uncased)');

    await user.click(screen.getByRole('radio', { name: 'DNABERT (Genomic DNA)' }));
    expect(modelOptions()).toEqual(['DNABERT-6 (6-mers)']);
    expect(screen.getByLabelText('DNA sequence')).toHaveValue('ACGTTGCATCGATCGTAGCTAGGCTAACGT');
    expect(
      screen.getByText('30 bases → 25 overlapping 6-mers + [CLS]/[SEP] = 27 tokens'),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText(/Sentence B/)).not.toBeInTheDocument();
    // No local export in tests: DNABERT resolves to its Hugging Face Hub repo. Nothing runs before
    // Visualize, so no English sample data is shown in DNA mode.
    expect(
      await screen.findByText(
        /Found ONNX model at https:\/\/huggingface\.co\/elyyyyysa\/bertvizjs-dnabert-6\/resolve\/main\/model\.onnx/,
      ),
    ).toBeInTheDocument();
    expect(screen.getByText('Run a prompt to see attention.')).toBeInTheDocument();

    // Invalid DNA is explained before running.
    await user.clear(screen.getByLabelText('DNA sequence'));
    await user.type(screen.getByLabelText('DNA sequence'), 'ACGTU');
    expect(screen.getByText(/Not a DNA sequence.*found U/)).toBeInTheDocument();

    // Each mode keeps its own input.
    await user.click(screen.getByRole('radio', { name: 'Standard BERT (Text)' }));
    expect(screen.getByLabelText('Input text')).toHaveValue('The cat sat on the mat.');
    expect(screen.getByRole('heading', { name: 'Layer 0 · Head 0' })).toBeInTheDocument();
    await user.click(screen.getByRole('radio', { name: 'DNABERT (Genomic DNA)' }));
    expect(screen.getByLabelText('DNA sequence')).toHaveValue('ACGTU');
  });

  it('disables the run button for empty input', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.clear(screen.getByLabelText('Input text'));
    expect(screen.getByRole('button', { name: 'Visualize' })).toBeDisabled();
  });
});
