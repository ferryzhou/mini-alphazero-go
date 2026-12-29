/**
 * Singleton client bridge to the ES-module AI Web Worker.
 * Shares cached ONNX Runtime Web sessions across Black/White players and games.
 */

class AiWorkerClient {
  constructor() {
    this._worker = null;
    this._nextId = 1;
    this._pending = new Map(); // requestId -> { resolve, reject, onStatus, onProgress }
  }

  _ensureWorker() {
    if (this._worker) return this._worker;
    const url = new URL("../workers/ai_worker.js", import.meta.url);
    const worker = new Worker(url, { type: "module" });
    worker.addEventListener("message", (ev) => this._handleMessage(ev.data));
    worker.addEventListener("error", (ev) => {
      const msg = ev?.message || "AI Worker crashed unexpectedly.";
      for (const [, p] of this._pending) {
        p.reject(new Error(msg));
      }
      this._pending.clear();
    });
    this._worker = worker;
    return worker;
  }

  _handleMessage(msg) {
    if (!msg || !msg.requestId) return;
    const entry = this._pending.get(msg.requestId);
    if (!entry) return;

    if (msg.type === "status") {
      entry.onStatus?.(msg);
      return;
    }
    if (msg.type === "progress") {
      entry.onProgress?.(msg.progress);
      return;
    }
    this._pending.delete(msg.requestId);
    if (msg.type === "initDone") {
      entry.resolve({ modelKey: msg.modelKey, backend: msg.backend });
    } else if (msg.type === "result") {
      entry.resolve(msg.result);
    } else if (msg.type === "cancelled") {
      entry.resolve(null);
    } else if (msg.type === "error") {
      entry.reject(new Error(msg.message || "AI Worker error"));
    }
  }

  _send(payload, { signal, onStatus, onProgress } = {}, transfer = []) {
    const worker = this._ensureWorker();
    const requestId = this._nextId++;
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        if (signal && onAbort) signal.removeEventListener("abort", onAbort);
      };
      const wrappedResolve = (v) => {
        cleanup();
        resolve(v);
      };
      const wrappedReject = (e) => {
        cleanup();
        reject(e);
      };
      let onAbort = null;
      if (signal) {
        if (signal.aborted) {
          resolve(null);
          return;
        }
        onAbort = () => {
          worker.postMessage({ type: "cancel", requestId });
          this._pending.delete(requestId);
          resolve(null);
        };
        signal.addEventListener("abort", onAbort, { once: true });
      }
      this._pending.set(requestId, {
        resolve: wrappedResolve,
        reject: wrappedReject,
        onStatus,
        onProgress,
      });
      worker.postMessage({ ...payload, requestId }, transfer);
    });
  }

  initModel({ engine, modelKey, modelUrl, modelBytes, preferWebGpu, label, onStatus }) {
    const transfer = [];
    let bytesCopy = null;
    if (modelBytes) {
      bytesCopy =
        modelBytes instanceof Uint8Array
          ? modelBytes.slice()
          : new Uint8Array(modelBytes.slice(0));
      transfer.push(bytesCopy.buffer);
    }
    return this._send(
      {
        type: "initModel",
        engine,
        modelKey,
        modelUrl,
        modelBytes: bytesCopy,
        preferWebGpu: Boolean(preferWebGpu),
        label,
      },
      { onStatus },
      transfer
    );
  }

  search({ engine, modelKey, snapshot, config, signal, onProgress }) {
    return this._send(
      {
        type: "search",
        engine,
        modelKey,
        snapshot,
        config,
      },
      { signal, onProgress }
    );
  }
}

export const sharedAiWorker = new AiWorkerClient();
