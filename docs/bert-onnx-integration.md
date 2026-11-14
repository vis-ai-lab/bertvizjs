# BERT → ONNX → browser: integration overview

This document records how `bert-base-uncased` was exported to ONNX with attention outputs and
wired into the React app so it runs locally in the browser. It covers what was done step by
step, how it was verified, and what to watch out for.

_Date: 2026-10-12_

## TL;DR

```bash
# one-time Python setup (needs Python ≥ 3.10; see "Python environment" below)
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt

# export BERT with attentions + Q/K, write to public/models/bert-base-uncased/
.venv/bin/python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize

npm run dev   # open http://localhost:5173 and press "Visualize"
```

The status bar says `Found ONNX model at /models/bert-base-uncased/model.onnx` on page load.
After pressing **Visualize**, it says `BERT base (uncased): 12 layers × 12 heads over N tokens`,
and the **Model check** panel lists the ONNX output shapes from a self-test sentence. The
browser console logs the shapes of every run:

```
[bertvizjs] loaded bert-base-uncased from /models/bert-base-uncased/model.onnx in 889 ms; self-test attentions [12, 1, 12, 9, 9], queries [12, 1, 12, 9, 64], keys [12, 1, 12, 9, 64]
[bertvizjs] 12 tokens -> attentions [12, 1, 12, 12, 12], queries [12, 1, 12, 12, 64], keys [12, 1, 12, 12, 64]
```

## Starting point

The repo already had most of the plumbing before this work:

| Piece                                              | State before                                                       |
| -------------------------------------------------- | ------------------------------------------------------------------ |
| `onnxruntime-web`, `@huggingface/tokenizers`, `d3` | Already in `package.json`; nothing new to install                  |
| `scripts/export_onnx.py`                           | Exported attentions/Q/K, but to `models/<org>__<name>/`, ONNX only |
| `src/onnx/worker.ts`, `client.ts`, `protocol.ts`   | Web Worker + typed promise client already existed                  |
| `src/onnx/tensors.ts`                              | Reshapes stacked tensors into `[layer][head][row][col]` arrays     |
| `src/onnx/models.ts`                               | `onnxUrl: null` for every model, so the app always showed fixtures |
| Tokenizer                                          | Always downloaded from the Hugging Face Hub                        |

`@xenova/transformers` / transformers.js was **not** added. The project already uses
`onnxruntime-web` directly, and transformers.js cannot return attention weights from a stock
export anyway. A separate `bertLoader.ts` was not needed either, because `worker.ts` already
owns model loading.

## What was done, step by step

### 1. Python environment

The system Python on this machine is 3.9.6 and there is no Homebrew, pyenv or conda. Current
`torch` and `transformers` need ≥ 3.10, so:

1. Created a throwaway venv (in a temp dir) and installed [`uv`](https://docs.astral.sh/uv/)
   into it.
2. `uv venv .venv --python 3.12` created the repo's git-ignored `.venv`, with uv downloading
   a standalone Python 3.12 to `~/.local/share/uv/python`.
3. `uv pip install -r scripts/requirements.txt` installed torch 2.14.1, transformers 5.19.0,
   onnx 1.23.2 and onnxruntime 1.31.0.

Any Python ≥ 3.10 with a normal `pip install -r scripts/requirements.txt` works the same way.

### 2. Export script changes (`scripts/export_onnx.py`)

- **Output location**: defaults to `public/models/<name>/`, where `<name>` is the last part of
  the model id (`google-bert/bert-base-uncased` → `bert-base-uncased`). That matches the ids in
  `src/onnx/models.ts`. `--out-dir` and `--name` override it.
- **Tokenizer and config**: `tokenizer.save_pretrained()` and `config.save_pretrained()` write
  `tokenizer.json`, `tokenizer_config.json` and `config.json` next to the model, so the browser
  needs nothing from the Hub.
- **`manifest.json`**: names the `.onnx` file the app should load and records the inputs,
  outputs and sample output shapes. The app uses it to detect a local export. The inputs come
  from the exported graph (`session.get_inputs()`), not the tokenizer.
- **`token_type_ids`** is only exported when the tokenizer emits it _and_ the model's `forward`
  accepts it. In transformers 5.x, DistilBERT loads a `BertTokenizer` that still emits
  `token_type_ids`, so its graph takes only `input_ids` and `attention_mask`.
- **Verification of both files**: the fp32 and quantized models are each run with onnxruntime
  and compared output-by-output with PyTorch.
- **`--use-quantized`**: points the manifest at `model_quantized.onnx`. The default is fp32
  (see step 3 for why).

The graph contract is unchanged: outputs `attentions [layers, batch, heads, seq, seq]`,
`queries` / `keys [layers, batch, heads, seq, 64]`, with dynamic `batch` and `seq` axes.

### 3. Running the export

```bash
.venv/bin/python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize
```

Output (warnings trimmed):

```
Exported   public/models/bert-base-uncased/model.onnx
Quantized  public/models/bert-base-uncased/model_quantized.onnx
Verified   model.onnx attentions [12, 1, 12, 9, 9] max|Δ|=4.71e-06
Verified   model.onnx queries [12, 1, 12, 9, 64] max|Δ|=1.05e-05
Verified   model.onnx keys [12, 1, 12, 9, 64] max|Δ|=1.19e-05
Verified   model_quantized.onnx attentions [12, 1, 12, 9, 9] max|Δ|=3.36e-01
Verified   model_quantized.onnx queries [12, 1, 12, 9, 64] max|Δ|=1.06e+00
Verified   model_quantized.onnx keys [12, 1, 12, 9, 64] max|Δ|=1.06e+00
Manifest   public/models/bert-base-uncased/manifest.json (loads model.onnx)
```

Files in `public/models/bert-base-uncased/` (all git-ignored by the existing `models/` rule):

| File                    | Size   | Purpose                                     |
| ----------------------- | ------ | ------------------------------------------- |
| `model.onnx`            | 412 MB | fp32 export, loaded by default              |
| `model_quantized.onnx`  | 104 MB | dynamic int8 export (`--use-quantized`)     |
| `tokenizer.json`        | 711 KB | WordPiece tokenizer for the browser         |
| `tokenizer_config.json` | <1 KB  | special tokens, lower-casing                |
| `config.json`           | <1 KB  | HF model config (12 layers, 12 heads, 768d) |
| `manifest.json`         | <1 KB  | which `.onnx` to load + sample shapes       |

**Why fp32 is the default.** The fp32 export matches PyTorch to ~1e-5. Dynamic int8
quantization changes individual attention weights by up to 0.34 on the sample sentence and 0.68
on a 16-token sentence, which is enough to change what a head appears to attend to. Variants
tried, measured on attention weights:

| Variant                                       | max \|Δ\| (9 tok) | max \|Δ\| (16 tok) |
| --------------------------------------------- | ----------------- | ------------------ |
| uint8, per-tensor (script default)            | 0.336             | 0.675              |
| uint8, per-tensor, attention MatMuls excluded | 0.336             | 0.675              |
| uint8, per-channel                            | 0.640             | 0.714              |
| int8, per-channel                             | 0.242             | 0.127              |

None of these is good enough for a tool whose whole output is the attention weights. Loading
412 MB from localhost takes under a second, so fp32 is the right local default. fp16 (≈206 MB)
would be the next thing to try if a smaller hosted file is needed.

### 4. Frontend changes

All inference stays in the Web Worker, so the React thread only sends text and receives nested
arrays.

| File                                    | Change                                                                                                                                                                                                                 |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/onnx/source.ts` (new)              | `resolveModelSource()` looks for `${BASE_URL}models/<id>/manifest.json`. A local export wins, then `onnxUrl` (Hub tokenizer), else `null`. Rejects the dev server's `index.html` fallback by validating the JSON body. |
| `src/types/model.ts`                    | New `ModelSource` and `ModelLoadInfo` (input/output names, self-test tokens and shapes, timings).                                                                                                                      |
| `src/onnx/tokenizer.ts`                 | `loadTokenizer(baseUrl)` takes a URL prefix (local dir or Hub `resolve/main/`) instead of a repo name.                                                                                                                 |
| `src/onnx/worker.ts`                    | Resolves the source, loads tokenizer and session in parallel, then runs a self-test sentence and returns its output shapes. Logs shapes for every run.                                                                 |
| `src/onnx/protocol.ts`, `client.ts`     | The `loaded` message carries `ModelLoadInfo`; `InferenceClient.load()` resolves with it.                                                                                                                               |
| `src/App.tsx`                           | Probes for an export when the selected model changes, shows it in the status bar, keeps `loadInfo`, and reports layers × heads × tokens after a run. Falls back to the synthetic fixture when nothing is found.        |
| `src/components/RuntimeOutputPanel.tsx` | Collapsible **Model check** panel: source, inputs, each output's shape and load/self-test timings.                                                                                                                     |
| `src/test/setup.ts`                     | `fetch` is stubbed to 404 in every test so tests can never download a model.                                                                                                                                           |

Runtime details that didn't change: ONNX Runtime tries WebGPU first and falls back to WASM,
and WASM is single-threaded because GitHub Pages can't send COOP/COEP headers. `BASE_URL` is
respected, so a local export also works under `/bertvizjs/`.

### 5. Tests

New and updated unit tests (20 total, all passing):

- `src/onnx/source.test.ts` covers local export preference, the `onnxUrl` fallback, `null` when
  nothing exists, and ignoring HTML fallbacks, invalid JSON and network errors.
- `src/onnx/client.test.ts` checks that `load()` now resolves with the worker's `ModelLoadInfo`.
- `src/App.test.tsx` checks that the status bar reports a served export when `fetch` returns a
  manifest.

`npm run lint && npm run format:check && npm run typecheck && npm test` all pass, and
`npm run build` succeeds.

## Verification in a real browser

Headless Chromium (Playwright, installed outside the project) drove the app:

| Check                                   | Dev server (`npm run dev`)                            | Production build (`vite preview`) |
| --------------------------------------- | ----------------------------------------------------- | --------------------------------- |
| Export detected on page load            | ✅                                                    | ✅                                |
| Model load + self-test                  | ✅ 889 ms load, 58 ms run                             | ✅ 6.7 s load, 87 ms run          |
| `attentions` shape for "The cat sat…"   | `[12, 1, 12, 9, 9]`                                   | same                              |
| `queries` / `keys` shape                | `[12, 1, 12, 9, 64]`                                  | same                              |
| Tokens                                  | `[CLS] the cat sat on the mat . [SEP]`                | same                              |
| Second sentence reuses loaded session   | ✅ 12 tokens → `[12, 1, 12, 12, 12]`                  | ✅                                |
| Model View renders real BERT attention  | ✅ (diagonal / previous-token heads, `[SEP]` columns) | ✅                                |
| DistilBERT (no export) → synthetic demo | –                                                     | ✅                                |

Headless Chromium had no GPU, so ONNX Runtime logged that WebGPU was unavailable and used WASM.
That is the intended fallback. On a machine with WebGPU, the WebGPU path itself has not been
exercised yet.

The ONNX graph was checked numerically against PyTorch in Python (step 3). In the browser, the
shapes, tokens and rendered patterns were checked, but values were not compared number by
number against PyTorch.

## Things to know

- **Model files are local only.** `public/models/` is git-ignored, so the GitHub Pages
  deployment still shows the synthetic sample. To run real BERT on the deployed site, upload
  `model.onnx` (or the quantized file, with its accuracy caveat) to a Hugging Face Hub repo and
  set `onnxUrl` in `src/onnx/models.ts`. GitHub Pages caps files at 100 MB, so the model can't
  live in the Pages artifact.
- **`npm run build` copies `public/models/` into `dist/`** (≈513 MB locally). CI is unaffected
  because it has no exports.
- **Memory**: fp32 BERT needs roughly 0.5–1 GB in the tab. Fine on desktop; phones may struggle.
- **Sequence length**: BERT's limit is 512 tokens. The app doesn't truncate, and the views are
  only readable for short sentences anyway.
- **Sentence pairs**: the optional "Sentence B" field encodes `[CLS] A [SEP] B [SEP]` with
  `token_type_ids` 1 for sentence B (DistilBERT has no such input). The "Attention" menu filters
  all three views to A→A, B→B, A→B or B→A like BertViz, hiding lines without renormalising.
  Checked against Hugging Face: every value Neuron View shows for "The cat sat on the mat" /
  "The cat lay on the rug" matches within display rounding.
- **transformers v5 warnings during export** (`UNEXPECTED cls.*` keys, TorchScript exporter
  deprecation) are expected. The `cls.*` weights belong to the pre-training heads, which
  `AutoModel` doesn't use.

## Possible next steps

1. Host an export on the Hub and set `onnxUrl` so the deployed site uses real BERT. Consider an
   fp16 export to halve the download without int8's attention error.
2. Compare browser attention numerically with a `--fixture` export in an opt-in end-to-end test.
