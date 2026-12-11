import type { ModelConfig, ModelDomain } from '../types';

/**
 * Models selectable in the UI. Stock Hub ONNX exports don't expose attention
 * tensors, so each entry needs an `onnxUrl` from `scripts/export_onnx.py`.
 */
export const MODELS: ModelConfig[] = [
  {
    id: 'bert-base-uncased',
    label: 'BERT base (uncased)',
    architecture: 'encoder',
    domain: 'text',
    tokenizerRepo: 'google-bert/bert-base-uncased',
    // fp32 export from scripts/export_onnx.py, hosted on the Hugging Face Hub so the
    // deployed site can load it (GitHub Pages caps files at 100 MB). A local export in
    // public/models/ still takes precedence during development.
    onnxUrl: 'https://huggingface.co/elyyyyysa/bertvizjs-bert-base-uncased/resolve/main/model.onnx',
  },
  {
    id: 'distilbert-base-uncased',
    label: 'DistilBERT base (uncased)',
    architecture: 'encoder',
    domain: 'text',
    tokenizerRepo: 'distilbert/distilbert-base-uncased',
    onnxUrl: null,
  },
  {
    id: 'gpt2',
    label: 'GPT-2 (planned)',
    architecture: 'decoder',
    domain: 'text',
    tokenizerRepo: 'openai-community/gpt2',
    onnxUrl: null,
  },
  {
    // Same architecture as bert-base (12 layers × 12 heads), trained on DNA 6-mers.
    id: 'dnabert-6',
    label: 'DNABERT-6 (6-mers)',
    architecture: 'encoder',
    domain: 'dna',
    kmer: 6,
    // fp32 export (scripts/export_onnx.py --kmer 6 --with-qk) of zhihan1996/DNA_bert_6
    // (Apache-2.0), with tokenizer.json, which the original repo doesn't have.
    tokenizerRepo: 'elyyyyysa/bertvizjs-dnabert-6',
    onnxUrl: 'https://huggingface.co/elyyyyysa/bertvizjs-dnabert-6/resolve/main/model.onnx',
  },
];

/** The two app modes, each with its default model and example input. */
export const DOMAINS: Record<
  ModelDomain,
  { label: string; inputLabel: string; defaultModelId: string; example: string }
> = {
  text: {
    label: 'Standard BERT (Text)',
    inputLabel: 'Input text',
    defaultModelId: 'bert-base-uncased',
    example: 'The cat sat on the mat.',
  },
  dna: {
    label: 'DNABERT (Genomic DNA)',
    inputLabel: 'DNA sequence',
    defaultModelId: 'dnabert-6',
    example: 'ACGTTGCATCGATCGTAGCTAGGCTAACGT',
  },
};

export const modelsFor = (domain: ModelDomain) => MODELS.filter((m) => m.domain === domain);

export const DEFAULT_MODEL_ID = 'bert-base-uncased';

export function getModelConfig(id: string): ModelConfig {
  const model = MODELS.find((m) => m.id === id);
  if (!model) throw new Error(`Unknown model id: ${id}`);
  return model;
}
