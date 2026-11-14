import { describe, expect, it } from 'vitest';
import type { ModelOutput } from '../../types';
import {
  cellWidthFor,
  dot,
  elementwise,
  getHeadData,
  getNeuronScales,
  getNeuronShape,
  inspectQuery,
  softmax,
  softmaxMismatch,
} from './neuronViewUtils';

/** 1 layer, 1 head, 2 tokens, headDim 4; attention is softmax(q·k/2) to 4 decimals. */
const q = [
  [1, 0, 2, -1],
  [0, 1, 0, 1],
];
const k = [
  [1, 1, 0, 0],
  [0, -2, 1, 3],
];
function attentionOf(qs: number[][], ks: number[][]) {
  return qs.map((qi) => softmax(ks.map((kj) => dot(qi, kj) / 2)));
}
const output: ModelOutput = {
  modelId: 'test',
  attention: { tokens: ['a', 'b'], attention: [[attentionOf(q, k)]] },
  neuron: { queries: [[q]], keys: [[k]] },
};

describe('vector maths', () => {
  it('computes dot and element-wise products', () => {
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
    expect(elementwise([1, -2], [3, 4])).toEqual([3, -8]);
  });

  it('computes a stable softmax', () => {
    const [a, b] = softmax([1000, 1000]);
    expect(a).toBeCloseTo(0.5);
    expect(b).toBeCloseTo(0.5);
  });
});

describe('getNeuronShape', () => {
  it('returns the attention shape plus the head dimension', () => {
    expect(getNeuronShape(output)).toEqual({
      numLayers: 1,
      numHeads: 1,
      sequenceLength: 2,
      headDim: 4,
    });
  });

  it('reports missing or mismatched query/key vectors', () => {
    expect(getNeuronShape({ ...output, neuron: undefined })).toEqual({
      error: 'This model output has no query/key vectors.',
    });
    expect(
      getNeuronShape({ ...output, neuron: { queries: [[q]], keys: [[[[1, 2, 3, 4]]]] } }),
    ).toEqual({ error: 'Key vectors for layer 0 head 0 are not 2×4.' });
  });
});

describe('inspectQuery', () => {
  it('breaks a query’s attention into q × k, q · k, the scaled score and softmax', () => {
    const { contributions } = inspectQuery(getHeadData(output, { layer: 0, head: 0 }), 0);
    const [toA, toB] = contributions;
    expect(toA?.product).toEqual([1, 0, 0, -0]);
    expect(toA?.dot).toBe(1);
    expect(toA?.score).toBe(0.5);
    expect(toB?.dot).toBe(-1); // 0 + 0 + 2 - 3
    expect(toA?.softmax).toBeCloseTo(1 / (1 + Math.exp(-1)));
    expect(toA?.softmax).toBeCloseTo(toA?.attention ?? NaN, 10);
  });
});

describe('softmaxMismatch', () => {
  it('is ~0 when q/k reproduce the attention and large when they do not', () => {
    const data = getHeadData(output, { layer: 0, head: 0 });
    expect(softmaxMismatch(data)).toBeLessThan(1e-12);
    expect(
      softmaxMismatch({
        ...data,
        attention: [
          [1, 0],
          [1, 0],
        ],
      }),
    ).toBeGreaterThan(0.1);
  });
});

describe('scales and layout', () => {
  it('uses the largest absolute vector value and product in the head', () => {
    expect(getNeuronScales(getHeadData(output, { layer: 0, head: 0 }))).toEqual({
      vectorMax: 3,
      productMax: 3, // q[1][3] × k[1][3] = 1 × 3
    });
  });

  it('keeps strips about 128px wide', () => {
    expect(cellWidthFor(64)).toBe(2);
    expect(cellWidthFor(16)).toBe(8);
    expect(cellWidthFor(256)).toBe(2);
  });
});
