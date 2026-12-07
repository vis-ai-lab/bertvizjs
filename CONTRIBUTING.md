# Contributing

## Project layout

```
src/
  components/        React UI (layout/, prompt input, tabs, runtime status)
    ModelView/       Model View: layers × heads grid, filters, head detail, selection callbacks
    HeadView/        Head View: query → key lines, several heads overlaid in their own colours
    NeuronView/      Neuron View: q / k / q × k neuron strips, q · k, softmax for one head
    shared/          Shared by the views: head colours, shape checks, layer/head selector,
                     useSyncedHead (follows the app-wide selected head)
  visualizations/    Shared SVG pieces (D3 for scales/layout)
  onnx/              Tokenizer, ONNX session, Web Worker + typed client, tensor reshaping
  types/             Shared interfaces (AttentionData, ModelOutput, ModelConfig)
  fixtures/          Sample ModelOutput JSON for offline development and tests
  test/              Vitest setup
scripts/
  export_onnx.py     Export HF models to ONNX with attention (and Q/K) outputs
  make_synthetic_fixture.mjs   Regenerate src/fixtures/sample-attention.json
public/models/       Local exports from export_onnx.py (git-ignored), served at /models/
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

   This writes `public/models/<name>/` (git-ignored): `model.onnx`, `model_quantized.onnx`,
   the tokenizer files, `config.json` and a `manifest.json` naming the `.onnx` file to load:
   `model.onnx` by default, or `model_quantized.onnx` with `--use-quantized`. Dynamic int8
   quantization shifts BERT attention weights by up to ~0.3 to 0.7, so use fp32 when accuracy
   matters. `<name>` defaults to the last part of the model id and must match the `id` in
   `src/onnx/models.ts`. The script checks every ONNX output against PyTorch, records the
   graph's actual inputs in the manifest (DistilBERT has no `token_type_ids`), and with
   `--fixture` also writes a real-model JSON fixture to `src/fixtures/`. `--with-qk`
   currently supports BERT, RoBERTa and DistilBERT.

   **k-mer models (DNABERT):** pass `--kmer K` and a raw DNA `--text`, e.g.
   `zhihan1996/DNA_bert_6 --name dnabert-6 --kmer 6 --with-qk`. The script loads the weights
   into transformers' built-in `BertModel` with `trust_remote_code=False` (DNABERT's config
   points at custom Hub code, which is never run) and records `kmer` in the manifest. In
   `src/onnx/models.ts`, give the model `domain: 'dna'` and `kmer: K`: the worker then splits
   input into k-mers with `src/onnx/kmer.ts`, which mirrors the script's `to_kmers()`.

2. Run `npm run dev`. The app finds `/models/<id>/manifest.json` and loads that model in the
   worker instead of the synthetic sample. After the first Visualize, the "Model check" panel
   shows the source, the inputs and the output shapes from a self-test sentence, and the
   console logs the output shapes of each run.

3. For the deployed site, upload the `.onnx` file to a Hugging Face Hub model repo. GitHub
   Pages limits files to 100 MB, so models are not committed here. Then set `onnxUrl` for
   the model in `src/onnx/models.ts`, e.g.
   `https://huggingface.co/<org>/<repo>/resolve/main/model.onnx`. `model_quantized.onnx` is
   about 4× smaller but less exact (see above). A local export takes precedence over
   `onnxUrl` (see `src/onnx/source.ts`).

The output names `attentions`, `queries` and `keys` are a contract between
`scripts/export_onnx.py` and `src/onnx/session.ts`. Change both together.

## Runtime notes

- Inference runs in a Web Worker (`src/onnx/worker.ts`). The UI talks to it via
  `InferenceClient` (`src/onnx/client.ts`) using the messages in `src/onnx/protocol.ts`.
  `load()` resolves with a `ModelLoadInfo` self-test result (output names and shapes).
- Tests stub `fetch` to return 404 (`src/test/setup.ts`). Stub it per test to simulate a
  served export.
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
