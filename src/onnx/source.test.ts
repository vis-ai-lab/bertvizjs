import { describe, expect, it, vi } from 'vitest';
import type { ModelConfig } from '../types';
import { localModelDir, resolveModelSource } from './source';

const config: ModelConfig = {
  id: 'bert-base-uncased',
  label: 'BERT',
  architecture: 'encoder',
  domain: 'text',
  tokenizerRepo: 'google-bert/bert-base-uncased',
  onnxUrl: null,
};

const manifest = {
  modelId: 'x',
  onnx: 'model_quantized.onnx',
  inputs: [],
  outputs: ['attentions'],
};
const json = (body: unknown) => async () => Response.json(body);

describe('localModelDir', () => {
  it('prefixes the Vite base path', () => {
    expect(localModelDir('bert-base-uncased', '/bertvizjs/')).toBe(
      '/bertvizjs/models/bert-base-uncased/',
    );
  });
});

describe('resolveModelSource', () => {
  it('prefers a local export described by manifest.json', async () => {
    const fetchFn = vi.fn(json(manifest));
    const source = await resolveModelSource(config, fetchFn);

    expect(fetchFn).toHaveBeenCalledWith('/models/bert-base-uncased/manifest.json');
    expect(source).toEqual({
      kind: 'local',
      onnxUrl: '/models/bert-base-uncased/model_quantized.onnx',
      tokenizerBaseUrl: '/models/bert-base-uncased/',
      description: '/models/bert-base-uncased/model_quantized.onnx',
    });
  });

  it('falls back to onnxUrl and the Hub tokenizer', async () => {
    const remote = { ...config, onnxUrl: 'https://example.com/model.onnx' };
    const source = await resolveModelSource(
      remote,
      async () => new Response(null, { status: 404 }),
    );

    expect(source).toMatchObject({
      kind: 'remote',
      onnxUrl: 'https://example.com/model.onnx',
      tokenizerBaseUrl: 'https://huggingface.co/google-bert/bert-base-uncased/resolve/main/',
    });
  });

  it('returns null when nothing is available', async () => {
    await expect(
      resolveModelSource(config, async () => new Response(null, { status: 404 })),
    ).resolves.toBeNull();
  });

  it('ignores SPA fallback HTML and network errors', async () => {
    const html = async () => new Response('<!doctype html>', { status: 200 });
    await expect(resolveModelSource(config, html)).resolves.toBeNull();
    await expect(resolveModelSource(config, json({ hello: 1 }))).resolves.toBeNull();
    await expect(
      resolveModelSource(config, () => Promise.reject(new TypeError('offline'))),
    ).resolves.toBeNull();
  });
});
