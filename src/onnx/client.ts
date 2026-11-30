import type { ModelLoadInfo, ModelOutput } from '../types';
import type { WorkerRequest, WorkerResponse } from './protocol';

type DistributiveOmit<T, K extends keyof T> = T extends unknown ? Omit<T, K> : never;

/**
 * Promise-based wrapper around the inference worker. Inference runs off the
 * main thread so the UI stays responsive while ONNX Runtime executes.
 */
export class InferenceClient {
  private worker: Worker;
  private nextId = 0;
  private pending = new Map<
    number,
    { resolve: (msg: WorkerResponse) => void; reject: (err: Error) => void }
  >();

  constructor(worker?: Worker) {
    this.worker = worker ?? new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.requestId);
      if (!entry) return;
      this.pending.delete(msg.requestId);
      if (msg.type === 'error') entry.reject(new Error(msg.message));
      else entry.resolve(msg);
    };
  }

  /** Loads the model and runs a self-test input; resolves with its output shapes. */
  async load(modelId: string): Promise<ModelLoadInfo> {
    const msg = await this.send({ type: 'load', modelId });
    if (msg.type !== 'loaded') throw new Error(`Unexpected worker response: ${msg.type}`);
    return msg.info;
  }

  /** Runs `text`, or the sentence pair `text` + `textB`. */
  async run(text: string, textB?: string): Promise<ModelOutput> {
    const msg = await this.send({ type: 'run', text, ...(textB && { textB }) });
    if (msg.type !== 'result') throw new Error(`Unexpected worker response: ${msg.type}`);
    return msg.output;
  }

  dispose(): void {
    this.worker.terminate();
    this.pending.forEach(({ reject }) => reject(new Error('Inference worker terminated')));
    this.pending.clear();
  }

  private send(request: DistributiveOmit<WorkerRequest, 'requestId'>): Promise<WorkerResponse> {
    const requestId = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject });
      this.worker.postMessage({ ...request, requestId } satisfies WorkerRequest);
    });
  }
}
