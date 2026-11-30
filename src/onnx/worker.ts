/// <reference lib="webworker" />
import type { Tokenizer } from '@huggingface/tokenizers';
import type { ModelConfig, ModelLoadInfo, ModelOutput } from '../types';
import { getModelConfig } from './models';
import type { WorkerRequest, WorkerResponse } from './protocol';
import type { ExecutionBackend } from '../types';
import {
  candidateBackends,
  createSession,
  fetchModelBytes,
  int64Tensor,
  OUTPUT_NAMES,
  type InferenceSession,
  type Tensor,
} from './session';
import { resolveModelSource } from './source';
import { findAttentionProblem, unstackAttention, unstackHeadVectors } from './tensors';
import { toKmerText } from './kmer';
import { encode, loadTokenizer } from './tokenizer';

declare const self: DedicatedWorkerGlobalScope;

interface LoadedModel {
  config: ModelConfig;
  tokenizer: Tokenizer;
  session: InferenceSession;
  backend: ExecutionBackend;
}

let model: LoadedModel | null = null;

const SELF_TEST_TEXT = 'The cat sat on the mat.';
const DNA_SELF_TEST_TEXT = 'ACGTTGCATCGATCGTAGCTA';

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
  const [tokenizer, bytes] = await Promise.all([
    loadTokenizer(source.tokenizerBaseUrl),
    fetchModelBytes(source.onnxUrl),
  ]);

  // Try each backend and keep the first whose self-test output is valid attention.
  // WebGPU can return correctly shaped but all-zero tensors (see findAttentionProblem).
  const selfTestText = config.domain === 'dna' ? DNA_SELF_TEST_TEXT : SELF_TEST_TEXT;
  const failures: string[] = [];
  for (const backend of await candidateBackends()) {
    let session: InferenceSession | null = null;
    try {
      session = await createSession(bytes, backend);
      const loadMs = performance.now() - loadStart;
      const loaded: LoadedModel = { config, tokenizer, session, backend };
      model = loaded;
      const runStart = performance.now();
      const { tokens, outputs } = await infer(loaded, selfTestText);
      const problem = attentionProblem(outputs);
      if (problem) throw new Error(problem);

      const info: ModelLoadInfo = {
        modelId,
        source,
        inputNames: [...session.inputNames],
        outputNames: [...session.outputNames],
        backend,
        ...(failures.length > 0 && { fallbackReason: failures.join('; ') }),
        selfTest: { text: selfTestText, tokens, shapes: dimsOf(outputs) },
        loadMs,
        runMs: performance.now() - runStart,
      };
      console.info(
        `[bertvizjs] loaded ${modelId} from ${source.description} on ${backend} in ` +
          `${Math.round(loadMs)} ms; self-test ${formatDims(info.selfTest.shapes)}`,
      );
      return info;
    } catch (err) {
      const reason = `${backend}: ${err instanceof Error ? err.message : String(err)}`;
      console.warn(`[bertvizjs] ${modelId} failed on ${reason}`);
      failures.push(reason);
      model = null;
      session?.release().catch(() => {});
    }
  }
  throw new Error(`Could not run ${modelId} on any backend. ${failures.join('; ')}`);
}

/** Why the `attentions` output can't be visualized, or `null` if it is valid. */
function attentionProblem(outputs: InferenceSession.OnnxValueMapType): string | null {
  const attn = outputs[OUTPUT_NAMES.attentions];
  if (!attn) return `model has no "${OUTPUT_NAMES.attentions}" output`;
  return findAttentionProblem(attn.data as Float32Array, attn.dims);
}

/** Runs `text` through `target`, which callers capture before awaiting. */
async function infer(target: LoadedModel, text: string, textB?: string) {
  const { tokenizer, session, config } = target;
  // DNABERT reads overlapping k-mers: "ACGTTGCA" → "ACGTTG CGTTGC GTTGCA".
  const toModelText = (t: string) => (config.kmer ? toKmerText(t, config.kmer) : t);
  const encoding = encode(tokenizer, toModelText(text), textB && toModelText(textB));

  const feeds: Record<string, Tensor> = {
    input_ids: int64Tensor(encoding.ids),
    attention_mask: int64Tensor(encoding.attentionMask),
  };
  if (session.inputNames.includes('token_type_ids')) {
    // Segment ids from the tokenizer: 1 for sentence B. DistilBERT has no such input.
    feeds.token_type_ids = int64Tensor(encoding.tokenTypeIds);
  }

  const outputs = await session.run(feeds);
  return { tokens: encoding.tokens, sentenceBStart: encoding.sentenceBStart, outputs };
}

function dimsOf(outputs: InferenceSession.OnnxValueMapType): Record<string, number[]> {
  return Object.fromEntries(Object.entries(outputs).map(([name, t]) => [name, [...t.dims]]));
}

function formatDims(shapes: Record<string, number[]>): string {
  return Object.entries(shapes)
    .map(([name, dims]) => `${name} [${dims.join(', ')}]`)
    .join(', ');
}

async function run(text: string, textB?: string): Promise<ModelOutput> {
  // Capture the model now: `model` may change while inference is awaited.
  const current = model;
  if (!current) throw new Error('No model loaded');
  const { tokens, sentenceBStart, outputs } = await infer(current, text, textB);
  console.info(`[bertvizjs] ${tokens.length} tokens -> ${formatDims(dimsOf(outputs))}`);
  const problem = attentionProblem(outputs);
  if (problem) throw new Error(`Invalid attention from ${current.backend}: ${problem}`);
  const attn = outputs[OUTPUT_NAMES.attentions];
  if (!attn) throw new Error(`Model has no "${OUTPUT_NAMES.attentions}" output`);

  const result: ModelOutput = {
    modelId: current.config.id,
    attention: {
      tokens,
      attention: unstackAttention(attn.data as Float32Array, attn.dims),
      ...(sentenceBStart !== undefined && { sentenceBStart }),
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
      reply({ type: 'result', requestId: msg.requestId, output: await run(msg.text, msg.textB) });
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
