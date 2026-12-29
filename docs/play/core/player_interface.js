/**
 * Decoupled GoPlayer interface contract and pluggable PlayerRegistry.
 *
 * Every player (including HumanPlayer) exposes:
 *   id: string
 *   name: string
 *   supportedBoardSizes: number[]
 *   init({ boardSize, komi, color, config, onStatus? }): Promise<void>
 *   chooseMove(snapshot, { signal, onProgress? }): Promise<{ action: number | "pass" | "resign", analysis? }>
 *   dispose(): Promise<void>
 *
 * All UI-facing analysis values are standardized to BLACK's perspective:
 *   blackWinrate: number in [0, 1] (0.5 = even, 1 = Black winning)
 *   blackScoreLead: number | null (points ahead for Black; negative = White ahead)
 *   blackOwnership: Float32Array | null (+1 Black, -1 White)
 *   topMoves: Array<{ action, coord, visits, prior, blackWinrate }>
 */

export class PlayerRegistry {
  constructor() {
    this._entries = new Map();
  }

  register(descriptor) {
    if (!descriptor || !descriptor.id) {
      throw new Error("Player descriptor must include an id.");
    }
    this._entries.set(descriptor.id, descriptor);
    return this;
  }

  get(id) {
    return this._entries.get(id) || null;
  }

  listAll() {
    return Array.from(this._entries.values());
  }

  listForBoardSize(boardSize) {
    return this.listAll().filter((d) => d.supportedBoardSizes.includes(boardSize));
  }

  isSupported(id, boardSize) {
    const desc = this.get(id);
    return Boolean(desc && desc.supportedBoardSizes.includes(boardSize));
  }

  defaultConfig(id) {
    const desc = this.get(id);
    const cfg = {};
    if (!desc || !Array.isArray(desc.settingsSchema)) return cfg;
    for (const field of desc.settingsSchema) {
      cfg[field.key] = field.default;
    }
    return cfg;
  }
}

export function normalizeAnalysis(raw, meta = {}) {
  if (!raw) return null;
  return {
    blackWinrate:
      typeof raw.blackWinrate === "number"
        ? Math.max(0, Math.min(1, raw.blackWinrate))
        : 0.5,
    blackScoreLead:
      typeof raw.blackScoreLead === "number" && Number.isFinite(raw.blackScoreLead)
        ? raw.blackScoreLead
        : null,
    blackOwnership: raw.blackOwnership || null,
    topMoves: Array.isArray(raw.topMoves) ? raw.topMoves : [],
    sims: raw.simsCompleted ?? raw.sims ?? 0,
    evalsPerSec: raw.evalsPerSec ?? null,
    elapsedMs: raw.elapsedMs ?? null,
    backend: meta.backend ?? raw.backend ?? null,
    playerName: meta.playerName ?? raw.playerName ?? null,
  };
}
