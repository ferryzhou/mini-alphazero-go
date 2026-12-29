/**
 * AlphaZeroPlayer: runs mini-alphazero-go ONNX checkpoints (5x5, 7x7, or user-loaded .onnx)
 * inside the shared Web Worker using ONNX Runtime Web (WASM CPU) + PUCT MCTS.
 */

import { sharedAiWorker } from "./worker_client.js";

export class AlphaZeroPlayer {
  constructor({ id, name, modelUrl, customModelStore, boardSize }) {
    this.id = id;
    this.name = name;
    this.modelUrl = modelUrl || null;
    this.customModelStore = customModelStore || null;
    this.defaultBoardSize = boardSize || null;
    this.modelKey = null;
    this.backend = "WASM CPU";
    this.config = {};
  }

  async init({ config = {}, onStatus }) {
    this.config = { ...config };
    if (this.customModelStore) {
      const custom = this.customModelStore();
      if (!custom || !custom.bytes) {
        throw new Error("Upload a local .onnx model file in Match Setup before starting.");
      }
      this.modelKey = custom.key;
      const res = await sharedAiWorker.initModel({
        engine: "alphazero",
        modelKey: this.modelKey,
        modelBytes: custom.bytes,
        preferWebGpu: false,
        label: custom.name || this.name,
        onStatus,
      });
      this.backend = res.backend;
      return;
    }

    this.modelKey = `az:${this.modelUrl}`;
    const res = await sharedAiWorker.initModel({
      engine: "alphazero",
      modelKey: this.modelKey,
      modelUrl: this.modelUrl,
      preferWebGpu: false,
      label: this.name,
      onStatus,
    });
    this.backend = res.backend;
  }

  async chooseMove(snapshot, { signal, onProgress } = {}) {
    if (!this.modelKey) {
      throw new Error("AlphaZero model is not initialized.");
    }
    const res = await sharedAiWorker.search({
      engine: "alphazero",
      modelKey: this.modelKey,
      snapshot,
      config: {
        sims: Number(this.config.sims ?? 64),
        temperature: Number(this.config.temperature ?? 0.0),
        batchSize: 8,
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
    // Shared worker keeps ONNX session cached for fast resets & side swaps
  }
}

const AZ_SETTINGS_SCHEMA = [
  {
    key: "sims",
    label: "Simulations",
    type: "select",
    default: 64,
    options: [
      { value: 1, label: "1 (Raw Policy)" },
      { value: 16, label: "16 (Fast)" },
      { value: 64, label: "64 (Balanced)" },
      { value: 128, label: "128 (Strong)" },
      { value: 256, label: "256 (Deep)" },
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
];

export const az5x5Descriptor = {
  id: "az-5x5",
  name: "Mini-AlphaZero 5×5",
  shortName: "Mini-AZ 5×5",
  category: "local-nn",
  badge: "0.76 MB",
  description: "Trained 3.5 min on 4 Xeon vCPUs (909 self-play games, 6-6 vs GNU Go L10).",
  supportedBoardSizes: [5],
  defaultKomi: 2.5,
  settingsSchema: AZ_SETTINGS_SCHEMA,
  create: () =>
    new AlphaZeroPlayer({
      id: "az-5x5",
      name: "Mini-AlphaZero 5×5",
      modelUrl: new URL("../../models/az_5x5_tiny.onnx", import.meta.url).href,
      boardSize: 5,
    }),
};

export const az7x7Descriptor = {
  id: "az-7x7",
  name: "Mini-AlphaZero 7×7",
  shortName: "Mini-AZ 7×7",
  category: "local-nn",
  badge: "0.76 MB",
  description: "Trained 9.5 min on 4 Xeon vCPUs (736 self-play games, 7-5 vs GNU Go L5).",
  supportedBoardSizes: [7],
  defaultKomi: 7.5,
  settingsSchema: AZ_SETTINGS_SCHEMA,
  create: () =>
    new AlphaZeroPlayer({
      id: "az-7x7",
      name: "Mini-AlphaZero 7×7",
      modelUrl: new URL("../../models/az_7x7_tiny.onnx", import.meta.url).href,
      boardSize: 7,
    }),
};

export function createCustomAzDescriptor(getCustomModel) {
  return {
    id: "az-custom",
    name: "Custom AlphaZero (.onnx)",
    shortName: "Custom AZ",
    category: "custom-nn",
    badge: "BYO File",
    description: "Load any locally trained mini-alphazero-go ONNX file without uploading it anywhere.",
    supportedBoardSizes: [5, 7, 9, 13, 19],
    settingsSchema: [
      { key: "onnxFile", label: "Local .onnx file", type: "file", accept: ".onnx", default: "" },
      ...AZ_SETTINGS_SCHEMA,
    ],
    create: () =>
      new AlphaZeroPlayer({
        id: "az-custom",
        name: "Custom AlphaZero",
        customModelStore: getCustomModel,
      }),
  };
}
