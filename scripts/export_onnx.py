#!/usr/bin/env python3
"""Export a Hugging Face model to ONNX with attention tensors as outputs.

Stock ONNX exports on the Hub only return logits / hidden states. BertVizJS
needs every layer's attention (and, for Neuron View, per-head query/key
vectors), so this script wraps the model and exposes them as stacked outputs:

    attentions  float32 [layers, batch, heads, seq, seq]
    queries     float32 [layers, batch, heads, seq, head_dim]   (--with-qk)
    keys        float32 [layers, batch, heads, seq, head_dim]   (--with-qk)

These names must match OUTPUT_NAMES in src/onnx/session.ts.

By default everything the browser needs is written to public/models/<name>/
(git-ignored), where <name> matches the model id in src/onnx/models.ts:

    model.onnx              fp32 export
    model_quantized.onnx    dynamic int8 export (--quantize)
    tokenizer.json, tokenizer_config.json
    config.json             Hugging Face model config
    manifest.json           which .onnx file to load (fp32 unless --use-quantized), its inputs
                            and the sample output shapes

`npm run dev` then serves the model at /models/<name>/ and the app loads it
instead of the synthetic sample data.

Examples:
    pip install -r scripts/requirements.txt
    python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize
    python scripts/export_onnx.py distilbert/distilbert-base-uncased --fixture \\
        --text "The cat sat on the mat."
    python scripts/export_onnx.py zhihan1996/DNA_bert_6 --name dnabert-6 --kmer 6 --with-qk

DNABERT reads DNA as overlapping k-mers ("ACGTTGCA" -> "ACGTTG CGTTGC GTTGCA").
With --kmer K, --text is a raw DNA sequence and is split the same way the
browser does (src/onnx/kmer.ts), and K is recorded in manifest.json.

For the deployed site, upload the .onnx to the Hugging Face Hub (GitHub Pages
caps files at 100 MB) and set `onnxUrl` for the model in src/onnx/models.ts.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

OUTPUT_NAMES = {"attentions": "attentions", "queries": "queries", "keys": "keys"}

# model_type -> (path to layer list, query module attr, key module attr)
QK_MODULES = {
    "bert": ("encoder.layer", "attention.self.query", "attention.self.key"),
    "roberta": ("encoder.layer", "attention.self.query", "attention.self.key"),
    "distilbert": ("transformer.layer", "attention.q_lin", "attention.k_lin"),
}


def get_attr(obj, dotted: str):
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


class AttentionExporter(torch.nn.Module):
    """Runs the base model and returns stacked attention (and Q/K) tensors."""

    def __init__(self, model, with_qk: bool):
        super().__init__()
        self.model = model
        self.with_qk = with_qk
        self.num_heads = model.config.num_attention_heads
        self._q: list[torch.Tensor] = []
        self._k: list[torch.Tensor] = []
        if with_qk:
            self._register_qk_hooks()

    def _register_qk_hooks(self):
        model_type = self.model.config.model_type
        if model_type not in QK_MODULES:
            raise SystemExit(
                f"--with-qk is not supported for model_type={model_type!r} yet. "
                f"Supported: {', '.join(QK_MODULES)}"
            )
        layers_path, q_path, k_path = QK_MODULES[model_type]
        for layer in get_attr(self.model, layers_path):
            get_attr(layer, q_path).register_forward_hook(lambda _m, _i, out: self._q.append(out))
            get_attr(layer, k_path).register_forward_hook(lambda _m, _i, out: self._k.append(out))

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [batch, seq, hidden] -> [batch, heads, seq, head_dim]
        batch, seq, hidden = x.shape
        return x.view(batch, seq, self.num_heads, hidden // self.num_heads).transpose(1, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        self._q.clear()
        self._k.clear()
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.model(**kwargs, output_attentions=True)
        attentions = torch.stack(out.attentions)
        if not self.with_qk:
            return attentions
        queries = torch.stack([self._split_heads(q) for q in self._q])
        keys = torch.stack([self._split_heads(k) for k in self._k])
        return attentions, queries, keys


DEFAULT_TEXT = "The cat sat on the mat."
DNA_BASES = set("ACGTN")
DEFAULT_DNA_TEXT = "ACGTTGCATCGATCGTAGCTA"


def to_kmers(sequence: str, k: int) -> str:
    """Overlapping k-mers (stride 1) joined by spaces, DNABERT's input format.

    Mirrors toKmerText() in src/onnx/kmer.ts.
    """
    seq = "".join(sequence.split()).upper()
    bad = sorted(set(seq) - DNA_BASES)
    if bad:
        raise SystemExit(f"--text is not a DNA sequence: unexpected {', '.join(bad)}")
    if len(seq) < k:
        raise SystemExit(f"--text needs at least {k} bases for {k}-mers, got {len(seq)}")
    return " ".join(seq[i : i + k] for i in range(len(seq) - k + 1))


def build_inputs(tokenizer, text: str, uses_token_types: bool):
    enc = tokenizer(text, return_tensors="pt")
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if uses_token_types else [])
    return enc, names, tuple(enc[n] for n in names)


def export(args) -> None:
    # Never run Hub code: DNABERT's config points AutoModel at a custom class
    # (auto_map), but its weights load into the built-in BertModel unchanged.
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    # Eager attention is required: SDPA/flash kernels don't return weights.
    model = AutoModel.from_pretrained(
        args.model, attn_implementation="eager", trust_remote_code=False
    ).eval()
    # Some tokenizers emit token_type_ids for models that never read them (DistilBERT
    # loads as a BertTokenizer in transformers 5.x), so the model must accept it too.
    uses_token_types = (
        "token_type_ids" in tokenizer.model_input_names
        and "token_type_ids" in inspect.signature(model.forward).parameters
    )
    wrapper = AttentionExporter(model, args.with_qk).eval()

    if args.kmer:
        if args.text == DEFAULT_TEXT:
            args.text = DEFAULT_DNA_TEXT
        args.model_text = to_kmers(args.text, args.kmer)
    else:
        args.model_text = args.text
    enc, input_names, inputs = build_inputs(tokenizer, args.model_text, uses_token_types)
    output_names = [OUTPUT_NAMES["attentions"]]
    if args.with_qk:
        output_names += [OUTPUT_NAMES["queries"], OUTPUT_NAMES["keys"]]

    dynamic_axes = {n: {0: "batch", 1: "seq"} for n in input_names}
    dynamic_axes[OUTPUT_NAMES["attentions"]] = {1: "batch", 3: "seq", 4: "seq"}
    if args.with_qk:
        dynamic_axes[OUTPUT_NAMES["queries"]] = {1: "batch", 3: "seq"}
        dynamic_axes[OUTPUT_NAMES["keys"]] = {1: "batch", 3: "seq"}

    out_dir = Path(args.out_dir) / (args.name or args.model.split("/")[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    # Tokenizer + config next to the weights so the browser needs nothing from the Hub.
    tokenizer.save_pretrained(out_dir)
    model.config.save_pretrained(out_dir)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            dynamo=False,  # TorchScript exporter handles dynamic_axes + hooks reliably.
        )
    print(f"Exported {onnx_path}")

    q_path = None
    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out_dir / "model_quantized.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
        print(f"Quantized  {q_path}")

    shapes, graph_inputs = verify(onnx_path, wrapper, enc, inputs)
    if q_path:
        verify(q_path, wrapper, enc, inputs)

    # fp32 by default: int8 weights shift BERT attention weights by up to ~0.3-0.7.
    default_onnx = q_path if q_path and args.use_quantized else onnx_path
    write_manifest(out_dir, args, default_onnx.name, graph_inputs, output_names, shapes)

    if args.fixture:
        write_fixture(args, tokenizer, wrapper, enc, inputs)


def verify(onnx_path: Path, wrapper, enc, inputs) -> tuple[dict[str, list[int]], list[str]]:
    """
    Runs the ONNX model with onnxruntime and compares every output to PyTorch.
    Returns the output shapes and the graph's actual input names.

    Feeds only the inputs the graph declares: the exporter drops inputs the model
    never reads, e.g. token_type_ids for DistilBERT, whose tokenizer still emits it.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    graph_inputs = [i.name for i in session.get_inputs()]
    missing = [n for n in graph_inputs if n not in enc]
    if missing:
        raise SystemExit(f"{onnx_path.name} expects inputs the tokenizer does not produce: {missing}")
    dropped = [n for n in enc.keys() if n not in graph_inputs]
    if dropped:
        print(f"Note       {onnx_path.name} does not use {', '.join(dropped)}")
    ort_out = session.run(None, {n: enc[n].numpy() for n in graph_inputs})
    with torch.no_grad():
        torch_out = wrapper(*inputs)
    torch_out = torch_out if isinstance(torch_out, tuple) else (torch_out,)
    shapes = {}
    for name, a, b in zip(session.get_outputs(), ort_out, torch_out):
        diff = float(np.abs(a - b.numpy()).max())
        shapes[name.name] = list(a.shape)
        print(f"Verified   {onnx_path.name} {name.name} {list(a.shape)} max|Δ|={diff:.2e}")
    return shapes, graph_inputs


def write_manifest(out_dir: Path, args, onnx_file: str, input_names, output_names, shapes) -> None:
    """Describes the export for the browser (see ModelManifest in src/onnx/source.ts)."""
    manifest = {
        "modelId": args.model,
        "onnx": onnx_file,
        "inputs": input_names,
        "outputs": output_names,
        "sampleText": args.text,
        # Present for k-mer models (DNABERT): the app splits DNA into k-mers before tokenizing.
        **({"kmer": args.kmer} if args.kmer else {}),
        "sampleShapes": shapes,
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Manifest   {path} (loads {onnx_file})")


def write_fixture(args, tokenizer, wrapper, enc, inputs) -> None:
    """Writes a ModelOutput JSON (see src/types/attention.ts) for the input text."""
    with torch.no_grad():
        out = wrapper(*inputs)
    attentions, *qk = out if isinstance(out, tuple) else (out,)
    round4 = lambda t: np.round(t[:, 0].numpy(), 4).tolist()  # drop batch dim

    fixture = {
        "modelId": args.model,
        "attention": {
            "tokens": tokenizer.convert_ids_to_tokens(enc["input_ids"][0]),
            "attention": round4(attentions),
        },
    }
    if qk:
        fixture["neuron"] = {"queries": round4(qk[0]), "keys": round4(qk[1])}

    path = Path(args.fixture_path)
    path.write_text(json.dumps(fixture) + "\n")
    print(f"Fixture    {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Hugging Face model id, e.g. google-bert/bert-base-uncased")
    parser.add_argument("--with-qk", action="store_true", help="also export queries/keys for Neuron View")
    parser.add_argument("--quantize", action="store_true", help="also write a dynamic int8 quantized model")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="sample input for tracing/fixtures")
    parser.add_argument(
        "--kmer",
        type=int,
        metavar="K",
        help="k-mer model (DNABERT): --text is raw DNA, split into overlapping K-mers",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "public/models"),
        help="output directory (git-ignored); the model is written to <out-dir>/<name>/",
    )
    parser.add_argument("--name", help="model folder name, default: last part of the model id")
    parser.add_argument(
        "--use-quantized",
        action="store_true",
        help="point manifest.json at model_quantized.onnx (smaller, but attention is less exact)",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--fixture", action="store_true", help="write a JSON fixture of the sample input")
    parser.add_argument(
        "--fixture-path",
        default=str(Path(__file__).resolve().parent.parent / "src/fixtures/model-attention.json"),
    )
    export(parser.parse_args())


if __name__ == "__main__":
    main()
