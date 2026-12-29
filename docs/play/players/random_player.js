/**
 * RandomPlayer: instant eye-preserving random legal moves with a brief readable pacing delay.
 */

import { GoBoard } from "../core/go_board.js";
import { isSimpleEye } from "../core/mcts.js";

function delay(ms, signal) {
  return new Promise((resolve) => {
    if (ms <= 0 || signal?.aborted) return resolve();
    const timer = setTimeout(() => {
      if (signal) signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    if (signal) signal.addEventListener("abort", onAbort, { once: true });
  });
}

export class RandomPlayer {
  constructor() {
    this.id = "random";
    this.name = "Random (Eye-Safe)";
    this.config = {};
  }

  async init({ config = {} }) {
    this.config = { ...config };
  }

  async chooseMove(snapshot, { signal } = {}) {
    await delay(180, signal);
    if (signal?.aborted) return null;

    const board = GoBoard.fromSnapshot(snapshot);
    const candidates = [];
    for (let a = 0; a < board.numCells; a++) {
      if (board.isLegal(a) && !isSimpleEye(board, a, board.toPlay)) {
        candidates.push(a);
      }
    }
    const action =
      candidates.length > 0
        ? candidates[Math.floor(Math.random() * candidates.length)]
        : board.passAction;

    return { action, analysis: null };
  }

  async dispose() {}
}

export const randomDescriptor = {
  id: "random",
  name: "Random (Eye-Safe)",
  shortName: "Random",
  category: "classical",
  badge: "0 KB",
  description: "Picks uniformly among legal moves without filling its own simple eyes.",
  supportedBoardSizes: [5, 7, 9, 13, 19],
  settingsSchema: [],
  create: () => new RandomPlayer(),
};
