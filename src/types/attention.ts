/**
 * Shared data shapes for attention visualizations.
 *
 * These mirror the data BertViz's Python package passes to its JS views, with
 * the batch dimension dropped (we always visualize a single input).
 */

/** Attention weights from one head: `[queryToken][keyToken]`, rows sum to 1. */
export type AttentionMatrix = number[][];

/** All heads in one layer: `[head][queryToken][keyToken]`. */
export type LayerAttention = AttentionMatrix[];

/** Per-token vectors for one head: `[token][headDim]`. */
export type HeadVectors = number[][];

export interface AttentionData {
  /** Display tokens, e.g. `['[CLS]', 'the', 'cat', '[SEP]']`. */
  tokens: string[];
  /** `[layer][head][queryToken][keyToken]`. */
  attention: LayerAttention[];
  /**
   * Index where the second sentence begins for sentence-pair inputs
   * (BertViz `sentence_b_start`). Undefined for single-sentence inputs.
   */
  sentenceBStart?: number;
}

/** Query/key vectors needed by Neuron View: `[layer][head][token][headDim]`. */
export interface NeuronData {
  queries: HeadVectors[][];
  keys: HeadVectors[][];
}

export interface ModelOutput {
  modelId: string;
  attention: AttentionData;
  /** Only present when the ONNX export includes query/key outputs. */
  neuron?: NeuronData;
}

/** Identifies one attention head. Both indices are 0-based, as in BertViz. */
export interface HeadRef {
  layer: number;
  head: number;
}

/** Dimensions of `AttentionData.attention`: `[numLayers][numHeads][seq][seq]`. */
export interface AttentionShape {
  numLayers: number;
  numHeads: number;
  sequenceLength: number;
}

/** `query`: the token attending (matrix row); `key`: the token attended to (column). */
export type TokenSide = 'query' | 'key';

/** A token whose attention lines are highlighted. */
export interface TokenFocus {
  index: number;
  side: TokenSide;
}

/**
 * BertViz's attention filter for sentence pairs: which query (source) → key
 * (target) segments to show. `ab` is sentence A attending to sentence B.
 */
export type AttentionFilter = 'all' | 'aa' | 'bb' | 'ab' | 'ba';

export type VisualizationView = 'model' | 'head' | 'neuron';
