import * as ort from 'onnxruntime-web';
import type { ExecutionBackend } from '../types';

/**
 * Output names produced by `scripts/export_onnx.py`. Keep in sync with
 * `OUTPUT_NAMES` there.
 */
export const OUTPUT_NAMES = {
  attentions: 'attentions',
  queries: 'queries',
  keys: 'keys',
} as const;

// GitHub Pages can't send the COOP/COEP headers that SharedArrayBuffer needs,
// so multi-threaded WASM is unavailable there. Stay single-threaded everywhere
// to keep dev and production behaviour identical.
ort.env.wasm.numThreads = 1;

/** Downloads an ONNX file once so sessions on several backends can share it. */
export async function fetchModelBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

/**
 * Backends to try, fastest first. WebGPU is only listed when an adapter exists:
 * ORT silently drops an unavailable provider, which would misreport the backend.
 */
export async function candidateBackends(): Promise<ExecutionBackend[]> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  const adapter = await gpu?.requestAdapter().catch(() => null);
  return adapter ? ['webgpu', 'wasm'] : ['wasm'];
}

/** Creates a session on exactly one backend, so the caller knows which one runs. */
export async function createSession(
  model: Uint8Array,
  backend: ExecutionBackend,
): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(model, {
    executionProviders: [backend],
    graphOptimizationLevel: 'all',
  });
}

export function int64Tensor(values: number[]): ort.Tensor {
  return new ort.Tensor('int64', BigInt64Array.from(values.map(BigInt)), [1, values.length]);
}

export type { InferenceSession, Tensor } from 'onnxruntime-web';
