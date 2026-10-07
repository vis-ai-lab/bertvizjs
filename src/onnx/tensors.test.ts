import { describe, expect, it } from 'vitest';
import { sampleOutput } from '../fixtures';
import { unstackAttention, unstackHeadVectors, validateAttentionData } from './tensors';

describe('unstackAttention', () => {
  it('reshapes [layers, batch, heads, seq, seq] row-major data', () => {
    // 1 layer, 1 batch, 2 heads, 2x2
    const data = Float32Array.from([1, 0, 0.5, 0.5, 0, 1, 0.25, 0.75]);
    expect(unstackAttention(data, [1, 1, 2, 2, 2])).toEqual([
      [
        [
          [1, 0],
          [0.5, 0.5],
        ],
        [
          [0, 1],
          [0.25, 0.75],
        ],
      ],
    ]);
  });

  it('rejects mismatched sizes and non-square matrices', () => {
    expect(() => unstackAttention([1, 2, 3], [1, 1, 1, 2, 2])).toThrow(/expected 4/);
    expect(() => unstackAttention([1, 2], [1, 1, 1, 1, 2])).toThrow(/square/);
    expect(() => unstackAttention([1], [1, 1, 1, 1])).toThrow(/rank 5/);
  });
});

describe('unstackHeadVectors', () => {
  it('reshapes [layers, batch, heads, seq, headDim] data', () => {
    const data = [1, 2, 3, 4, 5, 6];
    expect(unstackHeadVectors(data, [1, 1, 1, 2, 3])).toEqual([
      [
        [
          [1, 2, 3],
          [4, 5, 6],
        ],
      ],
    ]);
  });
});

describe('validateAttentionData', () => {
  it('accepts the sample fixture', () => {
    expect(() => validateAttentionData(sampleOutput.attention)).not.toThrow();
  });

  it('rejects rows that do not sum to 1', () => {
    expect(() => validateAttentionData({ tokens: ['a'], attention: [[[[0.5]]]] })).toThrow(
      /sums to 0.5/,
    );
  });
});
