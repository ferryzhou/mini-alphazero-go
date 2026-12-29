/**
 * KataGoPlayer: loads the online MIT-licensed KataGo b10c128 ONNX model from Hugging Face
 * (dlwj/gobanlens-v3) directly in the browser via ONNX Runtime Web (WebGPU -> WASM fallback).
 */

import { sharedAiWorker } from "./worker_client.js";

const KATAGO_URLS = {
  fp16: "https://huggingface.co/dlwj/gobanlens-v3/resolve/main/katago_b10c128_fp16.onnx",
  int8: "https://huggingface.co/dlwj/gobanlens-v3/resolve/main/katago_b10c128_int8.onnx",
};

export class KataGoPlayer {
  constructor() {
    this.id = "katago-online";
    this.name = "KataGo b10c128 (Online)";
    this.modelKey = null;
    this.backend = "WASM CPU";
    this.config = {};
  }

  async init({ config = {}, onStatus }) {
    this.config = { ...config };
    const precision = config.precision === "int8" ? "int8" : "fp16";
    const url = KATAGO_URLS[precision];
    this.modelKey = `katago:${precision}:${url}`;

    try {
      const res = await sharedAiWorker.initModel({
        engine: "katago",
        modelKey: this.modelKey,
        modelUrl: url,
        preferWebGpu: true,
        label: `KataGo b10c128 (${precision.toUpperCase()})`,
        onStatus,
      });
      this.backend = res.backend;
    } catch (err) {
      const detail = err?.message || String(err);
      throw new Error(
        `Could not load online KataGo model (${detail}). Check your internet connection or try the local Mini-AlphaZero / Pure MCTS engines.`
      );
    }
  }

  async chooseMove(snapshot, { signal, onProgress } = {}) {
    if (!this.modelKey) {
      throw new Error("KataGo model is not initialized.");
    }
    const n = snapshot.boardSize;
    const defaultBatch = n >= 13 ? 2 : 4;
    const res = await sharedAiWorker.search({
      engine: "katago",
      modelKey: this.modelKey,
      snapshot,
      config: {
        sims: Number(this.config.sims ?? 16),
        temperature: Number(this.config.temperature ?? 0.0),
        batchSize: defaultBatch,
      },
      signal,
      onProgress,
    });
    if (!res) return null;
    return {
      action: res.action,
      analysis: {
        ...res,
        backend: res.backend || this.backend,
      },
    };
  }

  async dispose() {
    // Shared worker keeps ONNX session & Cache API copy alive
  }
}

export const kataGoDescriptor = {
  id: "katago-online",
  name: "KataGo b10c128 (Online)",
  shortName: "KataGo b10c128",
  category: "online-nn",
  badge: "HF · 5.8 MB",
  description:
    "Official KataGo v8 neural network (kata1-b10c128, MIT) streamed from Hugging Face and cached locally.",
  // Verified sane on 7x7 (D4 99%), 9x9, 13x13, and 19x19
  supportedBoardSizes: [7, 9, 13, 19],
  defaultKomi: 7.5,
  settingsSchema: [
    {
      key: "sims",
      label: "Simulations",
      type: "select",
      default: 16,
      options: [
        { value: 1, label: "1 (Instant Policy)" },
        { value: 8, label: "8 (Fast)" },
        { value: 16, label: "16 (Balanced)" },
        { value: 32, label: "32 (Strong)" },
        { value: 64, label: "64 (Deep)" },
        { value: 128, label: "128 (Slow / Very Deep)" },
      ],
    },
    {
      key: "precision",
      label: "Model Precision",
      type: "select",
      default: "fp16",
      options: [
        { value: "fp16", label: "FP16 (5.8 MB, exact)" },
        { value: "int8", label: "INT8 (3.2 MB, compact)" },
      ],
    },
    {
      key: "temperature",
      label: "Temperature",
      type: "range",
      min: 0.0,
      max: 0.5,
      step: 0.05,
      default: 0.0,
    },
  ],
  create: () => new KataGoPlayer(),
};
