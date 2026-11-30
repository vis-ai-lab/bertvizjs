import type { ModelLoadInfo, ModelOutput } from '../types';

/** Messages sent from the UI thread to the inference worker. */
export type WorkerRequest =
  | { type: 'load'; requestId: number; modelId: string }
  /** `textB` makes a sentence pair, as in BertViz's `sentence_a` / `sentence_b`. */
  | { type: 'run'; requestId: number; text: string; textB?: string };

/** Messages sent from the inference worker back to the UI thread. */
export type WorkerResponse =
  | { type: 'loaded'; requestId: number; info: ModelLoadInfo }
  | { type: 'result'; requestId: number; output: ModelOutput }
  | { type: 'error'; requestId: number; message: string };
