/**
 * PureMctsPlayer: eye-preserving UCT + random rollouts baseline running in the AI Web Worker.
 * Zero model download required.
 */

import { sharedAiWorker } from "./worker_client.js";

export class PureMctsPlayer {
  constructor() {
    this.id = "pure-mcts";
    this.name = "Pure MCTS";
    this.config = {};
  }

  async init({ config = {} }) {
    this.config = { ...config };
  }

  async chooseMove(snapshot, { signal, onProgress } = {}) {
    const res = await sharedAiWorker.search({
      engine: "pure-mcts",
      modelKey: null,
      snapshot,
      config: { sims: Number(this.config.sims ?? 150) },
      signal,
      onProgress,
    });
    if (!res) return null;
    return { action: res.action, analysis: res };
  }

  async dispose() {}
}

export const pureMctsDescriptor = {
  id: "pure-mcts",
  name: "Pure MCTS (UCT)",
  shortName: "Pure MCTS",
  category: "classical",
  badge: "0 KB",
  description: "Classic eye-preserving UCT Monte Carlo Tree Search with random rollouts (no neural net).",
  supportedBoardSizes: [5, 7, 9, 13, 19],
  settingsSchema: [
    {
      key: "sims",
      label: "Rollouts",
      type: "select",
      default: 150,
      options: [
        { value: 50, label: "50 (Beginner)" },
        { value: 150, label: "150 (Fast)" },
        { value: 300, label: "300 (Standard)" },
        { value: 600, label: "600 (Heavy)" },
      ],
    },
  ],
  create: () => new PureMctsPlayer(),
};
