import type { AttentionMatrix, AttentionShape, HeadRef, HeadVectors } from '../../types';

/** One token's query or key vector in one head: `[headDim]` (64 for bert-base-uncased). */
export type NeuronVector = readonly number[];

/** Query vectors `q` of one head: `[sequenceLength][headDim]`. */
export type QueryVectors = HeadVectors;

/** Key vectors `k` of one head: `[sequenceLength][headDim]`. */
export type KeyVectors = HeadVectors;

/** Element-wise product `q × k` of one query and one key vector: `[headDim]`. Sums to `q · k`. */
export type ElementwiseProduct = number[];

/** Dimensions of the attention and query/key tensors: `AttentionShape` plus the head size. */
export interface NeuronShape extends AttentionShape {
  headDim: number;
}

/** Everything Neuron View draws for one layer and head. */
export interface NeuronHeadData {
  selection: HeadRef;
  tokens: readonly string[];
  queries: QueryVectors;
  keys: KeyVectors;
  /** The model's attention weights for this head: `[query][key]`. */
  attention: AttentionMatrix;
}

/** How one query token's attention to one key token is computed. */
export interface KeyContribution {
  key: number;
  /** `q × k`, one value per neuron. */
  product: ElementwiseProduct;
  /** `q · k`, the sum of `product`. */
  dot: number;
  /** `q · k / √headDim`, the softmax input. */
  score: number;
  /** Softmax of `score` over all keys. */
  softmax: number;
  /** The model's attention weight, which `softmax` reproduces. */
  attention: number;
}

/** A query token and how its attention to every key token is computed. */
export interface QueryInspection {
  query: number;
  contributions: KeyContribution[];
}

/** Largest absolute values in one head, so colours are comparable across tokens. */
export interface NeuronScales {
  /** Over every query and key vector. */
  vectorMax: number;
  /** Over every query × key product. */
  productMax: number;
}

/** Which strip a hovered neuron belongs to. */
export type StripKind = 'query' | 'key' | 'product';

/** A hovered neuron: strip kind, the token row it is in, and the dimension. */
export interface NeuronHover {
  kind: StripKind;
  token: number;
  dim: number;
}
