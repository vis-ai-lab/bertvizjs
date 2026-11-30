import { interpolateRdBu, scaleDiverging } from 'd3';
import type { HeadRef, ModelOutput } from '../../types';
import { getAttentionShape } from '../shared/attention';
import type {
  KeyContribution,
  NeuronHeadData,
  NeuronScales,
  NeuronShape,
  NeuronVector,
  QueryInspection,
} from './types';

/** Largest gap between `softmax(q·k/√d)` and the model's attention still counted as a match. */
export const SOFTMAX_TOLERANCE = 1e-3;

export function dot(a: NeuronVector, b: NeuronVector): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] ?? 0) * (b[i] ?? 0);
  return sum;
}

export function elementwise(a: NeuronVector, b: NeuronVector): number[] {
  return a.map((v, i) => v * (b[i] ?? 0));
}

/** Numerically stable softmax. */
export function softmax(scores: readonly number[]): number[] {
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

/**
 * Checks that `output.neuron` holds `[layers][heads][tokens][headDim]` query and
 * key vectors matching the attention tensor, and returns the dimensions.
 */
export function getNeuronShape(output: ModelOutput): NeuronShape | { error: string } {
  const { tokens, attention } = output.attention;
  const shape = getAttentionShape(attention, tokens.length);
  if ('error' in shape) return shape;
  const neuron = output.neuron;
  if (!neuron) return { error: 'This model output has no query/key vectors.' };

  const headDim = neuron.queries[0]?.[0]?.[0]?.length ?? 0;
  if (headDim === 0) return { error: 'Query vectors are empty.' };
  for (const [name, vectors] of [
    ['Query', neuron.queries],
    ['Key', neuron.keys],
  ] as const) {
    if (vectors.length !== shape.numLayers) {
      return {
        error: `${name} vectors have ${vectors.length} layers, expected ${shape.numLayers}.`,
      };
    }
    for (const [l, layer] of vectors.entries()) {
      if (layer.length !== shape.numHeads) {
        return { error: `${name} vectors in layer ${l} have ${layer.length} heads.` };
      }
      for (const [h, head] of layer.entries()) {
        if (head.length !== tokens.length || head.some((v) => v.length !== headDim)) {
          return {
            error: `${name} vectors for layer ${l} head ${h} are not ${tokens.length}×${headDim}.`,
          };
        }
      }
    }
  }
  return { ...shape, headDim };
}

/** The tokens, q/k vectors and attention of one head. Call after `getNeuronShape` succeeds. */
export function getHeadData(output: ModelOutput, selection: HeadRef): NeuronHeadData {
  const { layer, head } = selection;
  return {
    selection,
    tokens: output.attention.tokens,
    queries: output.neuron?.queries[layer]?.[head] ?? [],
    keys: output.neuron?.keys[layer]?.[head] ?? [],
    attention: output.attention.attention[layer]?.[head] ?? [],
  };
}

/** How query token `query` attends to every key: q × k, q · k, the scaled score and softmax. */
export function inspectQuery(data: NeuronHeadData, query: number): QueryInspection {
  const q = data.queries[query] ?? [];
  const scale = 1 / Math.sqrt(q.length || 1);
  const partial = data.keys.map((k, key) => {
    const product = elementwise(q, k);
    const sum = product.reduce((a, b) => a + b, 0);
    return { key, product, dot: sum, score: sum * scale };
  });
  const weights = softmax(partial.map((c) => c.score));
  const contributions: KeyContribution[] = partial.map((c, i) => ({
    ...c,
    softmax: weights[i] ?? 0,
    attention: data.attention[query]?.[c.key] ?? 0,
  }));
  return { query, contributions };
}

/** Largest absolute q/k value and q × k value in the head, for symmetric colour scales. */
export function getNeuronScales(data: NeuronHeadData): NeuronScales {
  let vectorMax = 0;
  for (const v of [...data.queries, ...data.keys]) {
    for (const x of v) vectorMax = Math.max(vectorMax, Math.abs(x));
  }
  let productMax = 0;
  for (const q of data.queries) {
    for (const k of data.keys) {
      for (let i = 0; i < q.length; i++) {
        productMax = Math.max(productMax, Math.abs((q[i] ?? 0) * (k[i] ?? 0)));
      }
    }
  }
  return { vectorMax: vectorMax || 1, productMax: productMax || 1 };
}

/**
 * Largest difference between `softmax(q·k/√d)` and the model's attention over
 * every query of the head. Near 0 means the q/k vectors explain the attention.
 */
export function softmaxMismatch(data: NeuronHeadData): number {
  let max = 0;
  for (let query = 0; query < data.queries.length; query++) {
    for (const c of inspectQuery(data, query).contributions) {
      max = Math.max(max, Math.abs(c.softmax - c.attention));
    }
  }
  return max;
}

/**
 * Pixel width of one neuron cell, keeping each strip about 128px wide: 2px for
 * bert-base's 64 dims (so all nine columns fit the panel), wider for small heads.
 */
export const cellWidthFor = (headDim: number) => Math.max(2, Math.floor(128 / headDim));

/** Diverging colour for values in [−max, max]: red negative, white 0, blue positive. */
export function divergingColor(max: number): (value: number) => string {
  const scale = scaleDiverging(interpolateRdBu).domain([-max, 0, max]).clamp(true);
  return (value) => scale(value);
}
