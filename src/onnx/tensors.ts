import type { AttentionData, HeadVectors, LayerAttention } from '../types';

type NumericArray = ArrayLike<number>;

/**
 * Converts the stacked tensor emitted by `scripts/export_onnx.py`
 * (`[layers, batch, heads, seq, seq]`, row-major) into nested arrays for batch 0.
 */
export function unstackAttention(data: NumericArray, dims: readonly number[]): LayerAttention[] {
  const [layers, batch, heads, seq, seqK] = expectDims(dims, 5, 'attentions');
  if (seq !== seqK) throw new Error(`attentions must be square, got ${seq}x${seqK}`);
  return unstack(data, layers, batch, heads, seq, seqK);
}

/**
 * Converts stacked query or key vectors (`[layers, batch, heads, seq, headDim]`)
 * into nested arrays for batch 0.
 */
export function unstackHeadVectors(data: NumericArray, dims: readonly number[]): HeadVectors[][] {
  const [layers, batch, heads, seq, headDim] = expectDims(dims, 5, 'queries/keys');
  return unstack(data, layers, batch, heads, seq, headDim);
}

function unstack(
  data: NumericArray,
  layers: number,
  batch: number,
  heads: number,
  rows: number,
  cols: number,
): number[][][][] {
  const expected = layers * batch * heads * rows * cols;
  if (data.length !== expected) {
    throw new Error(`Tensor has ${data.length} values, expected ${expected}`);
  }
  const layerStride = batch * heads * rows * cols;
  const headStride = rows * cols;
  return Array.from({ length: layers }, (_, l) =>
    Array.from({ length: heads }, (_, h) =>
      Array.from({ length: rows }, (_, r) => {
        const start = l * layerStride + h * headStride + r * cols;
        return Array.from({ length: cols }, (_, c) => data[start + c] as number);
      }),
    ),
  );
}

function expectDims(dims: readonly number[], rank: 5, name: string) {
  if (dims.length !== rank) {
    throw new Error(`${name} must have rank ${rank}, got [${dims.join(', ')}]`);
  }
  return dims as [number, number, number, number, number];
}

/** Throws if `data` is not a consistent `[layer][head][seq][seq]` attention set. */
export function validateAttentionData(data: AttentionData, tolerance = 1e-3): void {
  const seq = data.tokens.length;
  if (data.attention.length === 0) throw new Error('attention has no layers');
  const heads = data.attention[0]?.length ?? 0;
  data.attention.forEach((layer, l) => {
    if (layer.length !== heads)
      throw new Error(`layer ${l} has ${layer.length} heads, expected ${heads}`);
    layer.forEach((matrix, h) => {
      if (matrix.length !== seq)
        throw new Error(`L${l}H${h} has ${matrix.length} rows, expected ${seq}`);
      matrix.forEach((row, r) => {
        if (row.length !== seq) throw new Error(`L${l}H${h} row ${r} has ${row.length} cols`);
        const sum = row.reduce((a, b) => a + b, 0);
        if (Math.abs(sum - 1) > tolerance) throw new Error(`L${l}H${h} row ${r} sums to ${sum}`);
      });
    });
  });
}
