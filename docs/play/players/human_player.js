/**
 * HumanPlayer: awaits the next legal click, Pass, or Resign event from the UI.
 */

export class HumanPlayer {
  constructor() {
    this.id = "human";
    this.name = "Human";
    this._pendingResolve = null;
    this._cleanupAbort = null;
  }

  async init() {
    // No initialization required
  }

  chooseMove(_snapshot, { signal } = {}) {
    this._clearPending();
    if (signal?.aborted) return Promise.resolve(null);

    return new Promise((resolve) => {
      this._pendingResolve = resolve;
      if (signal) {
        const onAbort = () => {
          this._clearPending();
          resolve(null);
        };
        signal.addEventListener("abort", onAbort, { once: true });
        this._cleanupAbort = () => signal.removeEventListener("abort", onAbort);
      }
    });
  }

  submitMove(action) {
    if (!this._pendingResolve) return false;
    const resolve = this._pendingResolve;
    this._clearPending();
    resolve({ action, analysis: null });
    return true;
  }

  _clearPending() {
    this._pendingResolve = null;
    if (this._cleanupAbort) {
      this._cleanupAbort();
      this._cleanupAbort = null;
    }
  }

  async dispose() {
    this._clearPending();
  }
}

export const humanPlayerDescriptor = {
  id: "human",
  name: "Human",
  shortName: "Human",
  category: "human",
  isHuman: true,
  badge: "Local",
  description: "Play moves by clicking the board (or pressing Pass / Resign).",
  supportedBoardSizes: [5, 7, 9, 13, 19],
  settingsSchema: [],
  create: () => new HumanPlayer(),
};
