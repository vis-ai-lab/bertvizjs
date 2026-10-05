# Contributing

## Project layout

```
src/
  components/        React UI (layout/, prompt input, tabs, runtime status)
  visualizations/    Model / Head / Neuron views and shared SVG pieces (D3 for scales/layout)
  onnx/              Tokenizer, ONNX session, Web Worker + typed client, tensor reshaping
  types/             Shared interfaces (AttentionData, ModelOutput, ModelConfig)
  fixtures/          Sample ModelOutput JSON for offline development and tests
  test/              Vitest setup
scripts/
  export_onnx.py     Export HF models to ONNX with attention (and Q/K) outputs
  make_synthetic_fixture.mjs   Regenerate src/fixtures/sample-attention.json
```

## Data shapes

All visualization data uses `ModelOutput` (`src/types/attention.ts`), with the batch dimension
dropped:

- `attention.attention`: `[layer][head][queryToken][keyToken]`, rows sum to 1
- `neuron.queries` / `neuron.keys`: `[layer][head][token][headDim]`

## Adding a model

1. Export it with attention outputs:

   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
   .venv/bin/python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize
   ```

   This writes `models/<id>/model.onnx` (git-ignored), checks the ONNX output against PyTorch,
   and with `--fixture` also writes a real-model JSON fixture to `src/fixtures/`.
   `--with-qk` currently supports BERT, RoBERTa and DistilBERT.

2. Upload the `.onnx` file to a Hugging Face Hub model repo. GitHub Pages limits files to 100 MB,
   so models are not committed here. Prefer the quantized file to keep downloads small.

3. Set `onnxUrl` for the model in `src/onnx/models.ts`, e.g.
   `https://huggingface.co/<org>/<repo>/resolve/main/model_quantized.onnx`.

The output names `attentions`, `queries` and `keys` are a contract between
`scripts/export_onnx.py` and `src/onnx/session.ts`. Change both together.

## Runtime notes

- Inference runs in a Web Worker (`src/onnx/worker.ts`). The UI talks to it via
  `InferenceClient` (`src/onnx/client.ts`) using the messages in `src/onnx/protocol.ts`.
- WASM runs single-threaded because GitHub Pages can't send the COOP/COEP headers that
  SharedArrayBuffer requires. WebGPU is tried first when available.

## Porting from BertViz

BertViz's views are already JavaScript (`bertviz/head_view.js`, `model_view.js`,
`neuron_view.js`). Port them into typed React components under `src/visualizations/`: React
owns the DOM, and D3 is for scales, colours and layout math. Keep attribution in file headers.

## Conventions

- TypeScript strict mode with `noUncheckedIndexedAccess`. Handle `undefined` from indexing.
- `import type` for type-only imports (enforced by ESLint).
- Components only in `.tsx` files that export components. Put shared constants in a `.ts` file
  (needed for React Fast Refresh).
- Tests sit next to source as `*.test.ts(x)`. Query by role/label (Testing Library) over test ids.
- Run `npm run lint && npm run format:check && npm run typecheck && npm test` before pushing. CI
  runs the same checks plus a build.
