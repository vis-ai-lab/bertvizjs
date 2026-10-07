#!/usr/bin/env python3
"""Export a Hugging Face model to ONNX with attention tensors as outputs.

Stock ONNX exports on the Hub only return logits / hidden states. BertVizJS
needs every layer's attention (and, for Neuron View, per-head query/key
vectors), so this script wraps the model and exposes them as stacked outputs:

    attentions  float32 [layers, batch, heads, seq, seq]
    queries     float32 [layers, batch, heads, seq, head_dim]   (--with-qk)
    keys        float32 [layers, batch, heads, seq, head_dim]   (--with-qk)

These names must match OUTPUT_NAMES in src/onnx/session.ts.

Examples:
    pip install -r scripts/requirements.txt
    python scripts/export_onnx.py google-bert/bert-base-uncased --with-qk --quantize
    python scripts/export_onnx.py distilbert/distilbert-base-uncased --fixture \\
        --text "The cat sat on the mat."

Upload the resulting .onnx to the Hugging Face Hub (GitHub Pages caps files at
100 MB) and set `onnxUrl` for the model in src/onnx/models.ts.
"""

from __future__ import annotations

import argparse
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


def build_inputs(tokenizer, text: str, uses_token_types: bool):
    enc = tokenizer(text, return_tensors="pt")
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if uses_token_types else [])
    return enc, names, tuple(enc[n] for n in names)


def export(args) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Eager attention is required: SDPA/flash kernels don't return weights.
    model = AutoModel.from_pretrained(args.model, attn_implementation="eager").eval()
    uses_token_types = "token_type_ids" in tokenizer.model_input_names
    wrapper = AttentionExporter(model, args.with_qk).eval()

    enc, input_names, inputs = build_inputs(tokenizer, args.text, uses_token_types)
    output_names = [OUTPUT_NAMES["attentions"]]
    if args.with_qk:
        output_names += [OUTPUT_NAMES["queries"], OUTPUT_NAMES["keys"]]

    dynamic_axes = {n: {0: "batch", 1: "seq"} for n in input_names}
    dynamic_axes[OUTPUT_NAMES["attentions"]] = {1: "batch", 3: "seq", 4: "seq"}
    if args.with_qk:
        dynamic_axes[OUTPUT_NAMES["queries"]] = {1: "batch", 3: "seq"}
        dynamic_axes[OUTPUT_NAMES["keys"]] = {1: "batch", 3: "seq"}

    out_dir = Path(args.out_dir) / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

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

    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out_dir / "model_quantized.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
        print(f"Quantized  {q_path}")

    verify(onnx_path, wrapper, enc, input_names, inputs)

    if args.fixture:
        write_fixture(args, tokenizer, wrapper, enc, inputs)


def verify(onnx_path: Path, wrapper, enc, input_names, inputs) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {n: enc[n].numpy() for n in input_names})
    with torch.no_grad():
        torch_out = wrapper(*inputs)
    torch_out = torch_out if isinstance(torch_out, tuple) else (torch_out,)
    for name, a, b in zip(session.get_outputs(), ort_out, torch_out):
        diff = float(np.abs(a - b.numpy()).max())
        print(f"Verified   {name.name} {list(a.shape)} max|Δ|={diff:.2e}")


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
    parser.add_argument("--text", default="The cat sat on the mat.", help="sample input for tracing/fixtures")
    parser.add_argument("--out-dir", default="models", help="output directory (git-ignored)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--fixture", action="store_true", help="write a JSON fixture of the sample input")
    parser.add_argument(
        "--fixture-path",
        default=str(Path(__file__).resolve().parent.parent / "src/fixtures/model-attention.json"),
    )
    export(parser.parse_args())


if __name__ == "__main__":
    main()
