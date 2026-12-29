/**
 * ES-module Web Worker hosting ONNX Runtime Web sessions and MCTS search.
 * Supports:
 *   - "alphazero": mini-alphazero-go ResNet (WASM CPU, fast for 5x5/7x7 187K-param nets)
 *   - "katago":    online KataGo b10c128 ONNX (WebGPU preferred, auto-fallback to WASM CPU)
 *   - "pure-mcts": eye-preserving Pure UCT baseline (zero model download)
 */

import { GoBoard, NUM_AZ_PLANES } from "../core/go_board.js";
import {
  KATAGO_GLOBAL_FEATURES,
  KATAGO_SPATIAL_PLANES,
  decodeKataGoOutputs,
  encodeKataGoFeatures,
} from "../core/katago_features.js";
import { runBatchedPuctMcts, runPureMcts } from "../core/mcts.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ORT_MODULE_URL = `${ORT_BASE}ort.all.bundle.min.mjs`;
const ORT_FALLBACK_URL = `${ORT_BASE}ort.all.min.mjs`;
const MODEL_CACHE_NAME = "azgo-onnx-models-v1";

let ortPromise = null;
const sessionCache = new Map(); // modelKey -> { session, backend, engine }
const cancelledIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

async function getOrt() {
  if (!ortPromise) {
    ortPromise = (async () => {
      let mod;
      try {
        mod = await import(ORT_MODULE_URL);
      } catch {
        mod = await import(ORT_FALLBACK_URL);
      }
      const ort = mod.default?.InferenceSession ? mod.default : mod;
      if (ort.env?.wasm) {
        ort.env.wasm.wasmPaths = ORT_BASE;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      }
      return ort;
    })();
  }
  return ortPromise;
}

async function fetchModelBytesWithProgress(url, requestId, label) {
  // Try Cache API first so repeat visits / refreshes load instantaneously
  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 0) {
          post({
            type: "status",
            requestId,
            phase: "cached",
            message: `Loaded ${label} from browser cache`,
            loaded: buf.byteLength,
            total: buf.byteLength,
          });
          return new Uint8Array(buf);
        }
      }
    }
  } catch {
    cache = null;
  }

  post({
    type: "status",
    requestId,
    phase: "downloading",
    message: `Downloading ${label}…`,
    loaded: 0,
    total: 0,
  });

  const resp = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch model (${resp.status} ${resp.statusText}): ${url}`);
  }

  const total = Number.parseInt(resp.headers.get("content-length") || "0", 10) || 0;
  let bytes;

  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    let lastReport = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastReport > 90 || (total > 0 && loaded >= total)) {
        lastReport = now;
        post({
          type: "status",
          requestId,
          phase: "downloading",
          message:
            total > 0
              ? `Downloading ${label} (${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)`
              : `Downloading ${label} (${(loaded / 1e6).toFixed(1)} MB)`,
          loaded,
          total,
        });
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    const ab = await resp.arrayBuffer();
    bytes = new Uint8Array(ab);
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes.slice().buffer, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(bytes.byteLength),
          },
        })
      );
    } catch {
      // Ignore quota / opaque storage errors
    }
  }

  return bytes;
}

async function detectWebGpu() {
  try {
    if (typeof navigator === "undefined" || !navigator.gpu) return false;
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function testSessionRun(ort, session, engine) {
  const n = engine === "katago" ? 9 : 5;
  if (engine === "katago") {
    const bT = new ort.Tensor("float32", new Float32Array(KATAGO_SPATIAL_PLANES * n * n), [
      1,
      KATAGO_SPATIAL_PLANES,
      n,
      n,
    ]);
    const gT = new ort.Tensor("float32", new Float32Array(KATAGO_GLOBAL_FEATURES), [
      1,
      KATAGO_GLOBAL_FEATURES,
    ]);
    let out;
    try {
      out = await session.run({ bin_inputs: bT, global_inputs: gT });
    } finally {
      bT.dispose?.();
      gT.dispose?.();
      if (out) {
        for (const t of Object.values(out)) t.dispose?.();
      }
    }
  } else {
    const fT = new ort.Tensor("float32", new Float32Array(NUM_AZ_PLANES * n * n), [
      1,
      NUM_AZ_PLANES,
      n,
      n,
    ]);
    let out;
    try {
      out = await session.run({ features: fT });
    } finally {
      fT.dispose?.();
      if (out) {
        for (const t of Object.values(out)) t.dispose?.();
      }
    }
  }
}

async function ensureSession({ requestId, engine, modelKey, modelUrl, modelBytes, preferWebGpu, label }) {
  if (sessionCache.has(modelKey)) {
    return sessionCache.get(modelKey);
  }

  const ort = await getOrt();
  const displayName = label || modelKey;
  let bytes;
  if (modelBytes) {
    bytes = modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes);
  } else {
    bytes = await fetchModelBytesWithProgress(modelUrl, requestId, displayName);
  }

  post({
    type: "status",
    requestId,
    phase: "initializing",
    message: `Initializing ${displayName}…`,
  });

  let session = null;
  let backend = "WASM CPU";

  if (preferWebGpu && (await detectWebGpu())) {
    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      // Smoke-test one run so broken drivers gracefully fall back to WASM
      await testSessionRun(ort, session, engine);
      backend = "WebGPU";
    } catch {
      try {
        session?.release?.();
      } catch {}
      session = null;
    }
  }

  if (!session) {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    backend = "WASM CPU";
  }

  const entry = { session, backend, engine, ort };
  sessionCache.set(modelKey, entry);
  return entry;
}

async function evalAlphaZeroBatch(entry, boards) {
  const { session, ort } = entry;
  const B = boards.length;
  const n = boards[0].boardSize;
  const nc = n * n;
  const featSize = NUM_AZ_PLANES * nc;
  const numActions = nc + 1;

  const flatFeats = new Float32Array(B * featSize);
  for (let i = 0; i < B; i++) {
    const view = flatFeats.subarray(i * featSize, (i + 1) * featSize);
    boards[i].extractAlphaZeroFeatures(view);
  }

  const featTensor = new ort.Tensor("float32", flatFeats, [B, NUM_AZ_PLANES, n, n]);
  let outputs;
  try {
    outputs = await session.run({ features: featTensor });
    const pData = outputs.policy_logits.data;
    const vData = outputs.value.data;
    const oData = outputs.ownership.data;
    const sData = outputs.score.data;

    const results = new Array(B);
    for (let i = 0; i < B; i++) {
      const policyLogits = Float32Array.from(
        pData.subarray(i * numActions, (i + 1) * numActions)
      );
      const ownership = Float32Array.from(oData.subarray(i * nc, (i + 1) * nc));
      const scoreNorm = Number(sData[i]);
      results[i] = {
        policyLogits,
        value: Number(vData[i]),
        scoreLead: scoreNorm * nc, // AlphaZeroNet score head predicts margin / N^2
        ownership,
      };
    }
    return results;
  } finally {
    featTensor.dispose?.();
    if (outputs) {
      for (const t of Object.values(outputs)) t.dispose?.();
    }
  }
}

async function evalKataGoBatch(entry, boards) {
  const { session, ort } = entry;
  const B = boards.length;
  const n = boards[0].boardSize;
  const nc = n * n;
  const spSize = KATAGO_SPATIAL_PLANES * nc;

  const flatBin = new Float32Array(B * spSize);
  const flatGlob = new Float32Array(B * KATAGO_GLOBAL_FEATURES);

  for (let i = 0; i < B; i++) {
    const enc = encodeKataGoFeatures(boards[i]);
    flatBin.set(enc.binInputs, i * spSize);
    flatGlob.set(enc.globalInputs, i * KATAGO_GLOBAL_FEATURES);
  }

  const binTensor = new ort.Tensor("float32", flatBin, [B, KATAGO_SPATIAL_PLANES, n, n]);
  const globTensor = new ort.Tensor("float32", flatGlob, [B, KATAGO_GLOBAL_FEATURES]);
  let outputs;
  try {
    outputs = await session.run({ bin_inputs: binTensor, global_inputs: globTensor });
    const raw = {
      policy_board: outputs.policy_board.data,
      policy_pass: outputs.policy_pass.data,
      value_logits: outputs.value_logits.data,
      score_raw: outputs.score_raw.data,
      ownership: outputs.ownership.data,
    };
    const results = new Array(B);
    for (let i = 0; i < B; i++) {
      results[i] = decodeKataGoOutputs(raw, n, i);
    }
    return results;
  } finally {
    binTensor.dispose?.();
    globTensor.dispose?.();
    if (outputs) {
      for (const t of Object.values(outputs)) t.dispose?.();
    }
  }
}

self.addEventListener("message", async (ev) => {
  const msg = ev.data;
  if (!msg || !msg.type) return;

  if (msg.type === "cancel") {
    cancelledIds.add(msg.requestId);
    return;
  }

  const { requestId } = msg;

  try {
    if (msg.type === "initModel") {
      const entry = await ensureSession(msg);
      post({
        type: "initDone",
        requestId,
        modelKey: msg.modelKey,
        backend: entry.backend,
      });
      return;
    }

    if (msg.type === "search") {
      const board = GoBoard.fromSnapshot(msg.snapshot);
      const cfg = msg.config || {};
      const shouldAbort = () => cancelledIds.has(requestId);

      if (msg.engine === "pure-mcts") {
        const res = runPureMcts(board, {
          numSims: cfg.sims ?? 150,
          shouldAbort,
          onProgress: (p) => post({ type: "progress", requestId, progress: { ...p, backend: "Pure JS" } }),
        });
        cancelledIds.delete(requestId);
        if (!res) {
          post({ type: "cancelled", requestId });
          return;
        }
        post({ type: "result", requestId, result: { ...res, backend: "Pure JS" } });
        return;
      }

      const entry = sessionCache.get(msg.modelKey);
      if (!entry) {
        throw new Error(`Model session not initialized: ${msg.modelKey}`);
      }

      const evaluator =
        msg.engine === "katago"
          ? (boards) => evalKataGoBatch(entry, boards)
          : (boards) => evalAlphaZeroBatch(entry, boards);

      const defaultBatch =
        msg.engine === "katago"
          ? board.boardSize >= 13
            ? 2
            : 4
          : 8;

      const res = await runBatchedPuctMcts(board, evaluator, {
        numSims: cfg.sims ?? (msg.engine === "katago" ? 16 : 64),
        batchSize: cfg.batchSize ?? defaultBatch,
        temperature: cfg.temperature ?? 0.0,
        cInit: cfg.cInit ?? 1.25,
        fpuReduction: cfg.fpuReduction ?? 0.2,
        shouldAbort,
        onProgress: (p) =>
          post({ type: "progress", requestId, progress: { ...p, backend: entry.backend } }),
      });

      cancelledIds.delete(requestId);
      if (!res) {
        post({ type: "cancelled", requestId });
        return;
      }
      post({ type: "result", requestId, result: { ...res, backend: entry.backend } });
      return;
    }
  } catch (err) {
    cancelledIds.delete(requestId);
    post({
      type: "error",
      requestId,
      message: err?.message || String(err),
    });
  }
});
