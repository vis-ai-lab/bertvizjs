export type ModelArchitecture = 'encoder' | 'decoder';

export interface ModelConfig {
  /** Stable id used in the UI and worker messages. */
  id: string;
  label: string;
  architecture: ModelArchitecture;
  /** Hugging Face Hub repo containing `tokenizer.json` and `tokenizer_config.json`. */
  tokenizerRepo: string;
  /**
   * URL of an ONNX file produced by `scripts/export_onnx.py`, which exposes
   * `attentions` (and optionally `queries`/`keys`). `null` until one is published.
   */
  onnxUrl: string | null;
}
