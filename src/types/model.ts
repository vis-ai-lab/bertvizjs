export type ModelArchitecture = 'encoder' | 'decoder';

/** What a model reads: `text` (natural language) or `dna` (genomic sequences, as k-mers). */
export type ModelDomain = 'text' | 'dna';

export interface ModelConfig {
  /** Stable id used in the UI and worker messages. */
  id: string;
  label: string;
  architecture: ModelArchitecture;
  domain: ModelDomain;
  /**
   * k for k-mer models (DNABERT): input DNA is split into overlapping k-mers
   * before tokenizing (see `src/onnx/kmer.ts`).
   */
  kmer?: number;
  /** Hugging Face Hub repo containing `tokenizer.json` and `tokenizer_config.json`. */
  tokenizerRepo: string;
  /**
   * URL of an ONNX file produced by `scripts/export_onnx.py`, which exposes
   * `attentions` (and optionally `queries`/`keys`). `null` until one is published.
   */
  onnxUrl: string | null;
}

/** ONNX Runtime backend a session runs on. */
export type ExecutionBackend = 'webgpu' | 'wasm';

/** Where the worker loads a model's ONNX file and tokenizer from. */
export interface ModelSource {
  /** `local`: an export under `public/models/<id>/`; `remote`: the configured `onnxUrl`. */
  kind: 'local' | 'remote';
  onnxUrl: string;
  /** URL prefix containing `tokenizer.json` and `tokenizer_config.json`. */
  tokenizerBaseUrl: string;
  /** Human-readable location for status messages. */
  description: string;
}

/** Returned by the worker after loading a model and running a self-test input. */
export interface ModelLoadInfo {
  modelId: string;
  source: ModelSource;
  inputNames: string[];
  outputNames: string[];
  /** Backend whose self-test output passed the attention check. */
  backend: ExecutionBackend;
  /** Why faster backends were skipped, e.g. WebGPU returning all-zero attention. */
  fallbackReason?: string;
  selfTest: {
    text: string;
    tokens: string[];
    /** Raw ONNX output dims, e.g. `attentions: [12, 1, 12, 8, 8]`. */
    shapes: Record<string, number[]>;
  };
  loadMs: number;
  runMs: number;
}
