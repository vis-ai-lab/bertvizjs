import { describe, expect, it } from 'vitest';
import { sampleOutput } from '../fixtures';
import { InferenceClient } from './client';
import type { WorkerRequest, WorkerResponse } from './protocol';

/** In-memory stand-in for the inference worker. */
class FakeWorker {
  onmessage: ((event: MessageEvent<WorkerResponse>) => void) | null = null;
  terminated = false;

  private handle: (req: WorkerRequest) => WorkerResponse;

  constructor(handle: (req: WorkerRequest) => WorkerResponse) {
    this.handle = handle;
  }

  postMessage(req: WorkerRequest) {
    const res = this.handle(req);
    queueMicrotask(() => this.onmessage?.({ data: res } as MessageEvent<WorkerResponse>));
  }

  terminate() {
    this.terminated = true;
  }
}

const asWorker = (fake: FakeWorker) => fake as unknown as Worker;

describe('InferenceClient', () => {
  it('resolves run() with the worker result', async () => {
    const fake = new FakeWorker((req) =>
      req.type === 'run'
        ? { type: 'result', requestId: req.requestId, output: sampleOutput }
        : { type: 'loaded', requestId: req.requestId, modelId: req.modelId },
    );
    const client = new InferenceClient(asWorker(fake));

    await expect(client.load('bert-base-uncased')).resolves.toBeUndefined();
    await expect(client.run('hello')).resolves.toBe(sampleOutput);
  });

  it('rejects with the worker error message', async () => {
    const fake = new FakeWorker((req) => ({
      type: 'error',
      requestId: req.requestId,
      message: 'boom',
    }));
    const client = new InferenceClient(asWorker(fake));

    await expect(client.load('x')).rejects.toThrow('boom');
  });

  it('rejects pending requests on dispose', async () => {
    const fake = new FakeWorker((req) => ({
      type: 'loaded',
      requestId: req.requestId,
      modelId: '',
    }));
    fake.postMessage = () => {}; // never replies
    const client = new InferenceClient(asWorker(fake));

    const pending = client.load('x');
    client.dispose();
    await expect(pending).rejects.toThrow(/terminated/);
    expect(fake.terminated).toBe(true);
  });
});
