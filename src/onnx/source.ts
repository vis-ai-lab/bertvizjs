import type { ModelConfig, ModelSource } from '../types';

const HUB = 'https://huggingface.co';

/** `manifest.json` written next to a local export by `scripts/export_onnx.py`. */
export interface ModelManifest {
  modelId: string;
  /** ONNX file to load, relative to the manifest. */
  onnx: string;
  inputs: string[];
  outputs: string[];
  sampleText?: string;
  sampleShapes?: Record<string, number[]>;
}

/** Directory a local export is served from, e.g. `/models/bert-base-uncased/`. */
export function localModelDir(modelId: string, baseUrl = import.meta.env.BASE_URL): string {
  return `${baseUrl}models/${modelId}/`;
}

/**
 * Finds where to load a model from: a local export under `public/models/<id>/`
 * (preferred), the configured `onnxUrl`, or `null` when neither exists.
 */
export async function resolveModelSource(
  config: ModelConfig,
  fetchFn: typeof fetch = fetch,
): Promise<ModelSource | null> {
  const dir = localModelDir(config.id);
  const manifest = await fetchManifest(dir, fetchFn);
  if (manifest) {
    return {
      kind: 'local',
      onnxUrl: dir + manifest.onnx,
      tokenizerBaseUrl: dir,
      description: `${dir}${manifest.onnx}`,
    };
  }
  if (config.onnxUrl) {
    return {
      kind: 'remote',
      onnxUrl: config.onnxUrl,
      tokenizerBaseUrl: `${HUB}/${config.tokenizerRepo}/resolve/main/`,
      description: config.onnxUrl,
    };
  }
  return null;
}

async function fetchManifest(dir: string, fetchFn: typeof fetch): Promise<ModelManifest | null> {
  try {
    const res = await fetchFn(`${dir}manifest.json`);
    if (!res.ok) return null;
    // Dev servers answer unknown paths with index.html, so check the body too.
    const body: unknown = await res.json();
    return isManifest(body) ? body : null;
  } catch {
    return null;
  }
}

function isManifest(value: unknown): value is ModelManifest {
  if (typeof value !== 'object' || value === null) return false;
  const m = value as Partial<ModelManifest>;
  return typeof m.onnx === 'string' && Array.isArray(m.outputs);
}
