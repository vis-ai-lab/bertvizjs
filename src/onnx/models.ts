import type { ModelConfig } from '../types';

/**
 * Models selectable in the UI. Stock Hub ONNX exports don't expose attention
 * tensors, so each entry needs an `onnxUrl` from `scripts/export_onnx.py`.
 */
export const MODELS: ModelConfig[] = [
  {
    id: 'bert-base-uncased',
    label: 'BERT base (uncased)',
    architecture: 'encoder',
    tokenizerRepo: 'google-bert/bert-base-uncased',
    onnxUrl: null,
  },
  {
    id: 'distilbert-base-uncased',
    label: 'DistilBERT base (uncased)',
    architecture: 'encoder',
    tokenizerRepo: 'distilbert/distilbert-base-uncased',
    onnxUrl: null,
  },
  {
    id: 'gpt2',
    label: 'GPT-2 (planned)',
    architecture: 'decoder',
    tokenizerRepo: 'openai-community/gpt2',
    onnxUrl: null,
  },
];

export const DEFAULT_MODEL_ID = 'bert-base-uncased';

export function getModelConfig(id: string): ModelConfig {
  const model = MODELS.find((m) => m.id === id);
  if (!model) throw new Error(`Unknown model id: ${id}`);
  return model;
}
