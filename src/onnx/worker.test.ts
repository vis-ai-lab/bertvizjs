import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { WorkerRequest, WorkerResponse } from './protocol';

/** Holds the next `session.run` call open until `release()`; other calls resolve at once. */
const gate = vi.hoisted(() => ({
  armed: false,
  release: () => {},
  /** Ids of sessions whose `release()` was called; sessions are numbered by creation. */
  released: [] as number[],
  created: 0,
  /** Inputs fed to the last `session.run`. */
  feeds: {} as Record<string, number[]>,
  /** Text passed to the last `encode`, after any k-mer conversion. */
  encoded: '',
}));

vi.mock('./source', () => ({
  resolveModelSource: async () => ({
    kind: 'local',
    onnxUrl: 'model.onnx',
    tokenizerBaseUrl: '/',
    description: 'model.onnx',
  }),
}));

vi.mock('./tokenizer', () => ({
  loadTokenizer: async () => ({}),
  encode: (_tokenizer: unknown, text: string, textB?: string) => {
    gate.encoded = text;
    // A pair encodes as [CLS] a [SEP] b [SEP], with segment id 1 for sentence B.
    return textB
      ? {
          ids: [101, 1, 102, 2, 102],
          tokens: ['[CLS]', 'a', '[SEP]', 'b', '[SEP]'],
          attentionMask: [1, 1, 1, 1, 1],
          tokenTypeIds: [0, 0, 0, 1, 1],
          sentenceBStart: 3,
        }
      : { ids: [1, 2], tokens: ['a', 'b'], attentionMask: [1, 1], tokenTypeIds: [0, 0] };
  },
}));

vi.mock('./session', () => ({
  OUTPUT_NAMES: { attentions: 'attentions', queries: 'queries', keys: 'keys' },
  int64Tensor: (values: number[]) => values,
  fetchModelBytes: async () => new Uint8Array(),
  candidateBackends: async () => ['wasm'],
  createSession: async () => ({
    id: ++gate.created,
    async release(this: { id: number }) {
      gate.released.push(this.id);
    },
    inputNames: ['input_ids', 'attention_mask', 'token_type_ids'],
    outputNames: ['attentions'],
    run: async (feeds: Record<string, number[]>) => {
      gate.feeds = feeds;
      if (gate.armed) {
        gate.armed = false;
        await new Promise<void>((resolve) => {
          gate.release = resolve;
        });
      }
      return { attentions: { data: Float32Array.from([1, 0, 0, 1]), dims: [1, 1, 1, 2, 2] } };
    },
  }),
}));

let replies: WorkerResponse[];

beforeEach(async () => {
  replies = [];
  gate.armed = false;
  gate.released = [];
  gate.created = 0;
  vi.spyOn(console, 'info').mockImplementation(() => {});
  vi.spyOn(self, 'postMessage').mockImplementation((msg: unknown) => {
    replies.push(msg as WorkerResponse);
  });
  vi.resetModules();
  await import('./worker');
});

afterEach(() => {
  vi.restoreAllMocks();
});

const send = (request: WorkerRequest) =>
  self.onmessage?.(new MessageEvent('message', { data: request }));
const replyTo = (requestId: number) => replies.find((r) => r.requestId === requestId);

describe('inference worker', () => {
  it('labels a pending run with the model it ran on, even if another model loads', async () => {
    send({ type: 'load', requestId: 1, modelId: 'bert-base-uncased' });
    await vi.waitFor(() => expect(replyTo(1)?.type).toBe('loaded'));

    gate.armed = true;
    send({ type: 'run', requestId: 2, text: 'hello' });
    send({ type: 'load', requestId: 3, modelId: 'distilbert-base-uncased' });

    // Messages are handled in order: the second load waits for the pending run.
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(replyTo(2)).toBeUndefined();
    expect(replyTo(3)).toBeUndefined();

    gate.release();
    await vi.waitFor(() => expect(replyTo(3)?.type).toBe('loaded'));
    const result = replyTo(2);
    expect(result?.type === 'result' && result.output.modelId).toBe('bert-base-uncased');
    expect(replies.map((r) => r.requestId)).toEqual([1, 2, 3]);
  });

  it('keeps handling messages after a request fails', async () => {
    send({ type: 'run', requestId: 1, text: 'too early' });
    send({ type: 'load', requestId: 2, modelId: 'bert-base-uncased' });

    await vi.waitFor(() => expect(replyTo(2)?.type).toBe('loaded'));
    expect(replyTo(1)).toMatchObject({ type: 'error', message: 'No model loaded' });
  });

  it('releases the previous model’s session when another model loads', async () => {
    send({ type: 'load', requestId: 1, modelId: 'bert-base-uncased' });
    await vi.waitFor(() => expect(replyTo(1)?.type).toBe('loaded'));
    expect(gate.released).toEqual([]);

    send({ type: 'load', requestId: 2, modelId: 'distilbert-base-uncased' });
    await vi.waitFor(() => expect(replyTo(2)?.type).toBe('loaded'));
    expect(gate.released).toEqual([1]);
  });

  it('runs a sentence pair with the tokenizer’s segment ids and marks where B starts', async () => {
    send({ type: 'load', requestId: 1, modelId: 'bert-base-uncased' });
    await vi.waitFor(() => expect(replyTo(1)?.type).toBe('loaded'));

    send({ type: 'run', requestId: 2, text: 'a', textB: 'b' });
    await vi.waitFor(() => expect(replyTo(2)?.type).toBe('result'));
    expect(gate.feeds.token_type_ids).toEqual([0, 0, 0, 1, 1]);
    const reply = replyTo(2);
    expect(reply?.type === 'result' && reply.output.attention.sentenceBStart).toBe(3);

    send({ type: 'run', requestId: 3, text: 'a' });
    await vi.waitFor(() => expect(replyTo(3)?.type).toBe('result'));
    expect(gate.feeds.token_type_ids).toEqual([0, 0]);
    const single = replyTo(3);
    expect(single?.type === 'result' && 'sentenceBStart' in single.output.attention).toBe(false);
  });

  it('splits DNA into k-mers for DNABERT and reports invalid sequences', async () => {
    send({ type: 'load', requestId: 1, modelId: 'dnabert-6' });
    await vi.waitFor(() => expect(replyTo(1)?.type).toBe('loaded'));
    const loaded = replyTo(1);
    // The self-test runs a DNA sequence, not English.
    expect(loaded?.type === 'loaded' && loaded.info.selfTest.text).toBe('ACGTTGCATCGATCGTAGCTA');

    send({ type: 'run', requestId: 2, text: 'acgttg\nca' });
    await vi.waitFor(() => expect(replyTo(2)?.type).toBe('result'));
    expect(gate.encoded).toBe('ACGTTG CGTTGC GTTGCA');

    send({ type: 'run', requestId: 3, text: 'ACGT-XYZ' });
    await vi.waitFor(() => expect(replyTo(3)?.type).toBe('error'));
    expect(replyTo(3)).toMatchObject({ message: expect.stringMatching(/^Not a DNA sequence/) });
  });

  it('leaves text unchanged for text models', async () => {
    send({ type: 'load', requestId: 1, modelId: 'bert-base-uncased' });
    await vi.waitFor(() => expect(replyTo(1)?.type).toBe('loaded'));
    send({ type: 'run', requestId: 2, text: 'acgt cat' });
    await vi.waitFor(() => expect(replyTo(2)?.type).toBe('result'));
    expect(gate.encoded).toBe('acgt cat');
  });
});
