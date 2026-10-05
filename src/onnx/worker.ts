/// <reference lib="webworker" />
import type { Tokenizer } from '@huggingface/tokenizers';
import type { ModelConfig, ModelOutput } from '../types';
import { getModelConfig } from './models';
import type { WorkerRequest, WorkerResponse } from './protocol';
import {
  int64Tensor,
  loadSession,
  OUTPUT_NAMES,
  type InferenceSession,
  type Tensor,
} from './session';
import { unstackAttention, unstackHeadVectors } from './tensors';
import { encode, loadTokenizer } from './tokenizer';

declare const self: DedicatedWorkerGlobalScope;

interface LoadedModel {
  config: ModelConfig;
  tokenizer: Tokenizer;
  session: InferenceSession;
}

let model: LoadedModel | null = null;

async function load(modelId: string): Promise<void> {
  const config = getModelConfig(modelId);
  if (!config.onnxUrl) {
    throw new Error(`No ONNX export configured for ${modelId}. See scripts/export_onnx.py.`);
  }
  const [tokenizer, session] = await Promise.all([
    loadTokenizer(config.tokenizerRepo),
    loadSession(config.onnxUrl),
  ]);
  model = { config, tokenizer, session };
}

async function run(text: string): Promise<ModelOutput> {
  if (!model) throw new Error('No model loaded');
  const { config, tokenizer, session } = model;
  const encoding = encode(tokenizer, text);

  const feeds: Record<string, Tensor> = {
    input_ids: int64Tensor(encoding.ids),
    attention_mask: int64Tensor(encoding.attentionMask),
  };
  if (session.inputNames.includes('token_type_ids')) {
    feeds.token_type_ids = int64Tensor(encoding.ids.map(() => 0));
  }

  const outputs = await session.run(feeds);
  const attn = outputs[OUTPUT_NAMES.attentions];
  if (!attn) throw new Error(`Model has no "${OUTPUT_NAMES.attentions}" output`);

  const result: ModelOutput = {
    modelId: config.id,
    attention: {
      tokens: encoding.tokens,
      attention: unstackAttention(attn.data as Float32Array, attn.dims),
    },
  };

  const q = outputs[OUTPUT_NAMES.queries];
  const k = outputs[OUTPUT_NAMES.keys];
  if (q && k) {
    result.neuron = {
      queries: unstackHeadVectors(q.data as Float32Array, q.dims),
      keys: unstackHeadVectors(k.data as Float32Array, k.dims),
    };
  }
  return result;
}

function reply(message: WorkerResponse) {
  self.postMessage(message);
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'load') {
      await load(msg.modelId);
      reply({ type: 'loaded', requestId: msg.requestId, modelId: msg.modelId });
    } else {
      reply({ type: 'result', requestId: msg.requestId, output: await run(msg.text) });
    }
  } catch (err) {
    reply({
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
