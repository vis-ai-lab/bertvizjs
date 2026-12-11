# BertVizJS

UROP project to make [BertViz](https://github.com/jessevig/bertviz) usable on the web: run a
Transformer in the browser with ONNX Runtime Web and explore its attention with interactive
Model, Head and Neuron views, with no Python and no server.

## Quick start

Requires Node 24 (see `.nvmrc`).

```bash
npm install
npm run dev        # http://localhost:5173
```

| Script                            | Description                                    |
| --------------------------------- | ---------------------------------------------- |
| `npm run dev`                     | Start the Vite dev server                      |
| `npm run build`                   | Type-check and build to `dist/`                |
| `npm run preview`                 | Serve the production build locally             |
| `npm run test`                    | Run tests once                                 |
| `npm run test:watch`              | Run Vitest in watch mode                       |
| `npm run coverage`                | Run tests with a coverage report (`coverage/`) |
| `npm run lint` / `lint:fix`       | ESLint                                         |
| `npm run format` / `format:check` | Prettier                                       |
| `npm run typecheck`               | TypeScript only                                |

## How it works

```
text ─▶ @huggingface/tokenizers ─▶ onnxruntime-web (Web Worker) ─▶ attentions / queries / keys
                                                                       │
                                     React + D3 views ◀── unstack to nested arrays
```

Stock ONNX models on the Hugging Face Hub do **not** output attention weights. Models must be
exported with `scripts/export_onnx.py`, which adds stacked `attentions` (and optionally `queries`
/ `keys` for Neuron View) as graph outputs. Until a model is exported locally (below) or an
`onnxUrl` is configured in `src/onnx/models.ts`, the app shows synthetic sample data from
`src/fixtures/`.

To run real BERT locally:

```bash
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt   # Python ≥ 3.10
.venv/bin/python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize
npm run dev
```

The export lands in `public/models/bert-base-uncased/` (git-ignored) and the app picks it up
automatically.

For genomic DNA, switch the **Mode** to _DNABERT (Genomic DNA)_ after exporting
[DNABERT-6](https://huggingface.co/zhihan1996/DNA_bert_6):

```bash
.venv/bin/python scripts/export_onnx.py zhihan1996/DNA_bert_6 --name dnabert-6 --kmer 6 --with-qk
```

The app splits the sequence into overlapping 6-mers (`ACGTTGCA` → `ACGTTG CGTTGC GTTGCA`) before
tokenizing, as DNABERT expects. All three views work the same as for text.

See [CONTRIBUTING.md](CONTRIBUTING.md) for project layout, the export workflow and conventions.

## Deployment

Pushes to `main` build and deploy to GitHub Pages via `.github/workflows/deploy.yml`. One-time
setup: **Settings → Pages → Source: GitHub Actions**.

Model files are git-ignored and too large for Pages (100 MB per file), so the deployed site loads
them from the Hugging Face Hub via each model's `onnxUrl` in `src/onnx/models.ts`:
[BERT](https://huggingface.co/elyyyyysa/bertvizjs-bert-base-uncased) and
[DNABERT-6](https://huggingface.co/elyyyyysa/bertvizjs-dnabert-6) (Apache-2.0, with its tokenizer).
Models without an `onnxUrl` show sample data there.

## Acknowledgements

Visualizations are adapted from [BertViz](https://github.com/jessevig/bertviz) by Jesse Vig
(Apache-2.0).
