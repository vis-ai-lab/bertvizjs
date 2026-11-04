/// <reference lib="webworker" />
import type { Tokenizer } from '@huggingface/tokenizers';
import type { ModelConfig, ModelLoadInfo, ModelOutput } from '../types';
import { getModelConfig } from './models';
import type { WorkerRequest, WorkerResponse } from './protocol';
import {
  int64Tensor,
  loadSession,
  OUTPUT_NAMES,
  type InferenceSession,
  type Tensor,
} from './session';
import { resolveModelSource } from './source';
import { unstackAttention, unstackHeadVectors } from './tensors';
import { encode, loadTokenizer } from './tokenizer';

declare const self: DedicatedWorkerGlobalScope;

interface LoadedModel {
  config: ModelConfig;
  tokenizer: Tokenizer;
  session: InferenceSession;
}

let model: LoadedModel | null = null;

const SELF_TEST_TEXT = 'The cat sat on the mat.';

async function load(modelId: string): Promise<ModelLoadInfo> {
  const config = getModelConfig(modelId);
  const source = await resolveModelSource(config);
  if (!source) {
    throw new Error(`No ONNX export found for ${modelId}. See scripts/export_onnx.py.`);
  }
  // Free the previous model's ONNX session (hundreds of MB of WASM memory) first.
  // Until this load succeeds no model is loaded, so runs fail instead of using it.
  model?.session.release().catch(() => {});
  model = null;

  const loadStart = performance.now();
  const [tokenizer, session] = await Promise.all([
    loadTokenizer(source.tokenizerBaseUrl),
    loadSession(source.onnxUrl),
  ]);
  const loadMs = performance.now() - loadStart;
  const loaded: LoadedModel = { config, tokenizer, session };
  model = loaded;

  // Self-test: run a fixed sentence so the UI can confirm the outputs are usable.
  const runStart = performance.now();
  const { tokens, outputs } = await infer(loaded, SELF_TEST_TEXT);
  const info: ModelLoadInfo = {
    modelId,
    source,
    inputNames: [...session.inputNames],
    outputNames: [...session.outputNames],
    selfTest: { text: SELF_TEST_TEXT, tokens, shapes: dimsOf(outputs) },
    loadMs,
    runMs: performance.now() - runStart,
  };
  console.info(
    `[bertvizjs] loaded ${modelId} from ${source.description} in ${Math.round(loadMs)} ms; ` +
      `self-test ${formatDims(info.selfTest.shapes)}`,
  );
  return info;
}

/** Runs `text` through `target`, which callers capture before awaiting. */
async function infer(target: LoadedModel, text: string) {
  const { tokenizer, session } = target;
  const encoding = encode(tokenizer, text);

  const feeds: Record<string, Tensor> = {
    input_ids: int64Tensor(encoding.ids),
    attention_mask: int64Tensor(encoding.attentionMask),
  };
  if (session.inputNames.includes('token_type_ids')) {
    feeds.token_type_ids = int64Tensor(encoding.ids.map(() => 0));
  }

  const outputs = await session.run(feeds);
  return { tokens: encoding.tokens, outputs };
}

function dimsOf(outputs: InferenceSession.OnnxValueMapType): Record<string, number[]> {
  return Object.fromEntries(Object.entries(outputs).map(([name, t]) => [name, [...t.dims]]));
}

function formatDims(shapes: Record<string, number[]>): string {
  return Object.entries(shapes)
    .map(([name, dims]) => `${name} [${dims.join(', ')}]`)
    .join(', ');
}

async function run(text: string): Promise<ModelOutput> {
  // Capture the model now: `model` may change while inference is awaited.
  const current = model;
  if (!current) throw new Error('No model loaded');
  const { tokens, outputs } = await infer(current, text);
  console.info(`[bertvizjs] ${tokens.length} tokens -> ${formatDims(dimsOf(outputs))}`);
  const attn = outputs[OUTPUT_NAMES.attentions];
  if (!attn) throw new Error(`Model has no "${OUTPUT_NAMES.attentions}" output`);

  const result: ModelOutput = {
    modelId: current.config.id,
    attention: {
      tokens,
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

async function handle(msg: WorkerRequest): Promise<void> {
  try {
    if (msg.type === 'load') {
      reply({ type: 'loaded', requestId: msg.requestId, info: await load(msg.modelId) });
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
}

// Handle one message at a time, in arrival order, so a `load` can never swap
// the model while an earlier `run` is still awaiting inference.
let queue: Promise<void> = Promise.resolve();
self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  queue = queue.then(() => handle(msg));
};
