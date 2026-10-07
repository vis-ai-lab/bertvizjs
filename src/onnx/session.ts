import * as ort from 'onnxruntime-web';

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

export async function loadSession(url: string): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(url, {
    executionProviders: ['webgpu', 'wasm'],
    graphOptimizationLevel: 'all',
  });
}

export function int64Tensor(values: number[]): ort.Tensor {
  return new ort.Tensor('int64', BigInt64Array.from(values.map(BigInt)), [1, values.length]);
}

export type { InferenceSession, Tensor } from 'onnxruntime-web';
