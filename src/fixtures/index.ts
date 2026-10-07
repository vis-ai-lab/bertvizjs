import type { ModelOutput } from '../types';
import sample from './sample-attention.json';

/**
 * Synthetic sample output (see scripts/make_synthetic_fixture.mjs). Used as
 * demo data until an exported ONNX model is configured, and in tests.
 */
export const sampleOutput: ModelOutput = sample;
