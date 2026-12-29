/**
 * Exact JavaScript port of cpp/go_board.hpp (Tromp-Taylor / Chinese rules).
 * Zero DOM dependencies — runs identically in browsers, Web Workers, and Node.js.
 */

export const MAX_N = 19;
export const MAX_CELLS = MAX_N * MAX_N;
export const MAX_HASH_HISTORY = 1024;
export const NUM_AZ_PLANES = 17;

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;

export const GTP_COLS = "ABCDEFGHJKLMNOPQRST";

const MASK64 = 0xffffffffffffffffn;

export function opponent(color) {
  return 3 - color;
}

function buildZobristTable() {
  let state = 0x9e3779b97f4a7c15n;
  const nextU64 = () => {
    state = (state + 0x9e3779b97f4a7c15n) & MASK64;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
    return (z ^ (z >> 31n)) & MASK64;
  };
  const keys = [
    new BigUint64Array(MAX_CELLS),
    new BigUint64Array(MAX_CELLS),
    new BigUint64Array(MAX_CELLS),
  ];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < MAX_CELLS; i++) {
      keys[c][i] = c === EMPTY ? 0n : nextU64();
    }
  }
  return keys;
}

const ZOBRIST = buildZobristTable();

const NEIGHBOR_TABLES = new Array(MAX_N + 1);
export function getNeighbors(n) {
  let cached = NEIGHBOR_TABLES[n];
  if (cached) return cached;
  const nb = new Int16Array(n * n * 4);
  const count = new Uint8Array(n * n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const p = r * n + c;
      const base = p * 4;
      let k = 0;
      if (r > 0) nb[base + k++] = p - n;
      if (r + 1 < n) nb[base + k++] = p + n;
      if (c > 0) nb[base + k++] = p - 1;
      if (c + 1 < n) nb[base + k++] = p + 1;
      count[p] = k;
    }
  }
  cached = { nb, count };
  NEIGHBOR_TABLES[n] = cached;
  return cached;
}

export function actionToGtp(action, boardSize) {
  if (action < 0 || action >= boardSize * boardSize) return "pass";
  const r = Math.floor(action / boardSize);
  const c = action % boardSize;
  return GTP_COLS[c] + String(r + 1);
}

export function gtpToAction(vertex, boardSize) {
  const s = String(vertex || "").trim().toUpperCase();
  if (s === "PASS") return boardSize * boardSize;
  if (s === "RESIGN" || s.length < 2) return null;
  const col = GTP_COLS.slice(0, boardSize).indexOf(s[0]);
  if (col < 0) return null;
  const row = Number.parseInt(s.slice(1), 10) - 1;
  if (!Number.isFinite(row) || row < 0 || row >= boardSize) return null;
  return row * boardSize + col;
}

export function actionToSgf(action, boardSize) {
  if (action < 0 || action >= boardSize * boardSize) return "";
  const r = Math.floor(action / boardSize);
  const c = action % boardSize;
  const sgfRow = boardSize - 1 - r;
  return String.fromCharCode(97 + c) + String.fromCharCode(97 + sgfRow);
}

export function hashToHex(hashBigInt) {
  return (hashBigInt & MASK64).toString(16).padStart(16, "0");
}

// Reusable scratch buffers (safe because JS is single-threaded per worker/page)
const _seen16 = new Uint16Array(MAX_CELLS);
const _visited8 = new Uint8Array(MAX_CELLS);
const _stack = new Int16Array(MAX_CELLS);
const _group = new Int16Array(MAX_CELLS);
const _libStamp = new Uint16Array(MAX_CELLS);

export class GoBoard {
  constructor(boardSize = 7, komi = 7.5, maxMoves = -1) {
    this.reset(boardSize, komi, maxMoves);
  }

  reset(boardSize = 7, komi = 7.5, maxMoves = -1) {
    const n = Math.max(1, Math.min(MAX_N, Math.trunc(boardSize)));
    this.boardSize = n;
    this.numCells = n * n;
    this.komi = Number(komi);
    let mm = maxMoves > 0 ? Math.trunc(maxMoves) : 2 * this.numCells + 20;
    if (mm >= MAX_HASH_HISTORY) mm = MAX_HASH_HISTORY - 1;
    this.maxMoves = mm;

    this.grid = new Int8Array(this.numCells);
    this.boardHash = 0n;
    this.hashHistory = [0n];
    this.hashSet = new Set([0n]);
    this.lastMoves = new Int16Array([-1, -1, -1, -1]);
    this.moveHistory = []; // Array of { color, action, captured }
    this.recentGrids = []; // [0] = board 1 move ago, [1] = board 2 moves ago
    this.simpleKo = -1;
    this.moveCount = 0;
    this.toPlay = BLACK;
    this.consecutivePasses = 0;
    this.gameOver = false;
    this.capturedByBlack = 0;
    this.capturedByWhite = 0;
  }

  get passAction() {
    return this.numCells;
  }

  get numActions() {
    return this.numCells + 1;
  }

  clone() {
    const b = Object.create(GoBoard.prototype);
    b.boardSize = this.boardSize;
    b.numCells = this.numCells;
    b.komi = this.komi;
    b.maxMoves = this.maxMoves;
    b.grid = new Int8Array(this.grid);
    b.boardHash = this.boardHash;
    b.hashHistory = this.hashHistory.slice();
    b.hashSet = new Set(this.hashSet);
    b.lastMoves = new Int16Array(this.lastMoves);
    b.moveHistory = this.moveHistory.slice();
    b.recentGrids = this.recentGrids.map((g) => new Int8Array(g));
    b.simpleKo = this.simpleKo;
    b.moveCount = this.moveCount;
    b.toPlay = this.toPlay;
    b.consecutivePasses = this.consecutivePasses;
    b.gameOver = this.gameOver;
    b.capturedByBlack = this.capturedByBlack;
    b.capturedByWhite = this.capturedByWhite;
    return b;
  }

  /**
   * Check whether playing on-board `action` would fail legality or trigger positional superko.
   * Returns { legal: boolean, superKoBanned: boolean }.
   */
  _checkMove(action) {
    if (this.gameOver) return { legal: false, superKoBanned: false };
    if (action === this.numCells) return { legal: true, superKoBanned: false };
    if (action < 0 || action >= this.numCells) return { legal: false, superKoBanned: false };
    if (this.grid[action] !== EMPTY) return { legal: false, superKoBanned: false };
    if (action === this.simpleKo) return { legal: false, superKoBanned: true };

    const grid = this.grid;
    const { nb, count } = getNeighbors(this.boardSize);
    const color = this.toPlay;
    const opp = opponent(color);
    const kColor = ZOBRIST[color];
    const kOpp = ZOBRIST[opp];

    let hasEmptyNb = false;
    let hasOppNb = false;
    const base = action * 4;
    const nc = count[action];
    for (let k = 0; k < nc; k++) {
      const st = grid[nb[base + k]];
      if (st === EMPTY) hasEmptyNb = true;
      else if (st === opp) hasOppNb = true;
    }

    let newHash = (this.boardHash ^ kColor[action]) & MASK64;
    let capturedCount = 0;
    _seen16.fill(0, 0, this.numCells);
    let stamp = 1;

    if (hasOppNb) {
      for (let k = 0; k < nc; k++) {
        const adj = nb[base + k];
        if (grid[adj] !== opp || _seen16[adj] !== 0) continue;

        let sp = 0;
        let gcount = 0;
        let hasOtherLib = false;
        _stack[sp++] = adj;
        _seen16[adj] = stamp;

        while (sp > 0) {
          const cur = _stack[--sp];
          _group[gcount++] = cur;
          const cb = cur * 4;
          const cnc = count[cur];
          for (let j = 0; j < cnc; j++) {
            const n2 = nb[cb + j];
            if (n2 === action) continue;
            const st2 = grid[n2];
            if (st2 === EMPTY) {
              hasOtherLib = true;
            } else if (st2 === opp && _seen16[n2] !== stamp) {
              _seen16[n2] = stamp;
              _stack[sp++] = n2;
            }
          }
        }
        stamp++;

        if (!hasOtherLib) {
          capturedCount += gcount;
          for (let i = 0; i < gcount; i++) {
            newHash = (newHash ^ kOpp[_group[i]]) & MASK64;
          }
        }
      }
    }

    if (capturedCount > 0 || hasEmptyNb) {
      const banned = this.hashSet.has(newHash);
      return { legal: !banned, superKoBanned: banned };
    }

    // No empty neighbor and no captures: legal only if an adjacent own group has another liberty.
    let hasOwnLib = false;
    for (let k = 0; k < nc && !hasOwnLib; k++) {
      const adj = nb[base + k];
      if (grid[adj] !== color || _seen16[adj] !== 0) continue;
      let sp = 0;
      _stack[sp++] = adj;
      _seen16[adj] = stamp;
      while (sp > 0 && !hasOwnLib) {
        const cur = _stack[--sp];
        const cb = cur * 4;
        const cnc = count[cur];
        for (let j = 0; j < cnc; j++) {
          const n2 = nb[cb + j];
          if (n2 === action) continue;
          const st2 = grid[n2];
          if (st2 === EMPTY) {
            hasOwnLib = true;
            break;
          } else if (st2 === color && _seen16[n2] !== stamp) {
            _seen16[n2] = stamp;
            _stack[sp++] = n2;
          }
        }
      }
      stamp++;
    }

    if (!hasOwnLib) return { legal: false, superKoBanned: false };
    const banned = this.hashSet.has(newHash);
    return { legal: !banned, superKoBanned: banned };
  }

  isLegal(action) {
    return this._checkMove(action).legal;
  }

  isSuperKoBanned(action) {
    if (action < 0 || action >= this.numCells || this.grid[action] !== EMPTY) return false;
    return this._checkMove(action).superKoBanned;
  }

  getLegalMask(out) {
    const mask = out || new Uint8Array(this.numCells + 1);
    if (this.gameOver) {
      mask.fill(0, 0, this.numCells + 1);
      return mask;
    }
    for (let i = 0; i < this.numCells; i++) {
      mask[i] = this.isLegal(i) ? 1 : 0;
    }
    mask[this.numCells] = 1;
    return mask;
  }

  play(action) {
    if (!this.isLegal(action)) return false;

    // Save previous grid snapshot for KataGo ladder history planes (15, 16)
    const prevGrid = new Int8Array(this.grid);
    if (this.recentGrids.length === 0) {
      this.recentGrids = [prevGrid];
    } else {
      this.recentGrids = [prevGrid, this.recentGrids[0]];
    }

    const color = this.toPlay;
    const opp = opponent(color);

    if (action === this.numCells) {
      this.simpleKo = -1;
      this.consecutivePasses++;
      this.moveCount++;
      this.moveHistory.push({ color, action, captured: 0 });
      this.toPlay = opp;
      if (this.consecutivePasses >= 2 || this.moveCount >= this.maxMoves) {
        this.gameOver = true;
      }
      return true;
    }

    const grid = this.grid;
    const { nb, count } = getNeighbors(this.boardSize);
    const kColor = ZOBRIST[color];
    const kOpp = ZOBRIST[opp];

    grid[action] = color;
    this.boardHash = (this.boardHash ^ kColor[action]) & MASK64;

    let totalCaptured = 0;
    let singleCapturedPos = -1;
    _visited8.fill(0, 0, this.numCells);

    const base = action * 4;
    const nc = count[action];
    for (let k = 0; k < nc; k++) {
      const adj = nb[base + k];
      if (grid[adj] !== opp || _visited8[adj]) continue;

      let sp = 0;
      let gcount = 0;
      let hasLib = false;
      _stack[sp++] = adj;
      _visited8[adj] = 1;
      while (sp > 0) {
        const cur = _stack[--sp];
        _group[gcount++] = cur;
        const cb = cur * 4;
        const cnc = count[cur];
        for (let j = 0; j < cnc; j++) {
          const n2 = nb[cb + j];
          const st2 = grid[n2];
          if (st2 === EMPTY) {
            hasLib = true;
          } else if (st2 === opp && !_visited8[n2]) {
            _visited8[n2] = 1;
            _stack[sp++] = n2;
          }
        }
      }

      if (!hasLib) {
        totalCaptured += gcount;
        if (gcount === 1) singleCapturedPos = _group[0];
        for (let i = 0; i < gcount; i++) {
          const p = _group[i];
          grid[p] = EMPTY;
          this.boardHash = (this.boardHash ^ kOpp[p]) & MASK64;
        }
      }
    }

    if (color === BLACK) this.capturedByBlack += totalCaptured;
    else this.capturedByWhite += totalCaptured;

    this.simpleKo = -1;
    if (totalCaptured === 1) {
      let ownNbs = 0;
      let emptyNbs = 0;
      for (let k = 0; k < nc; k++) {
        const st = grid[nb[base + k]];
        if (st === color) ownNbs++;
        else if (st === EMPTY) emptyNbs++;
      }
      if (ownNbs === 0 && emptyNbs === 1) {
        this.simpleKo = singleCapturedPos;
      }
    }

    this.lastMoves[3] = this.lastMoves[2];
    this.lastMoves[2] = this.lastMoves[1];
    this.lastMoves[1] = this.lastMoves[0];
    this.lastMoves[0] = action;

    this.consecutivePasses = 0;
    this.moveCount++;
    if (this.hashHistory.length < MAX_HASH_HISTORY) {
      this.hashHistory.push(this.boardHash);
      this.hashSet.add(this.boardHash);
    }
    this.moveHistory.push({ color, action, captured: totalCaptured });
    this.toPlay = opp;
    if (this.moveCount >= this.maxMoves) {
      this.gameOver = true;
    }
    return true;
  }

  /**
   * Exact Tromp-Taylor / Chinese Area Scoring.
   * ownership: Int8Array(numCells), +1 Black, -1 White, 0 neutral.
   */
  computeScoreAndOwnership() {
    const ncTotal = this.numCells;
    const grid = this.grid;
    const { nb, count } = getNeighbors(this.boardSize);
    const ownership = new Int8Array(ncTotal);
    _visited8.fill(0, 0, ncTotal);

    let blackArea = 0;
    let whiteArea = 0;

    for (let i = 0; i < ncTotal; i++) {
      if (grid[i] === BLACK) {
        blackArea++;
        ownership[i] = 1;
      } else if (grid[i] === WHITE) {
        whiteArea++;
        ownership[i] = -1;
      } else if (!_visited8[i]) {
        let sp = 0;
        let rcount = 0;
        let touchesBlack = false;
        let touchesWhite = false;
        _stack[sp++] = i;
        _visited8[i] = 1;
        while (sp > 0) {
          const cur = _stack[--sp];
          _group[rcount++] = cur;
          const cb = cur * 4;
          const cnc = count[cur];
          for (let j = 0; j < cnc; j++) {
            const n2 = nb[cb + j];
            const st2 = grid[n2];
            if (st2 === EMPTY) {
              if (!_visited8[n2]) {
                _visited8[n2] = 1;
                _stack[sp++] = n2;
              }
            } else if (st2 === BLACK) {
              touchesBlack = true;
            } else if (st2 === WHITE) {
              touchesWhite = true;
            }
          }
        }
        let owner = 0;
        if (touchesBlack && !touchesWhite) {
          owner = 1;
          blackArea += rcount;
        } else if (touchesWhite && !touchesBlack) {
          owner = -1;
          whiteArea += rcount;
        }
        for (let k = 0; k < rcount; k++) {
          ownership[_group[k]] = owner;
        }
      }
    }

    const blackScore = blackArea;
    const whiteScore = whiteArea + this.komi;
    const diff = blackScore - whiteScore;
    const winner = diff > 0 ? BLACK : diff < 0 ? WHITE : 0;
    return { winner, blackScore, whiteScore, ownership };
  }

  /**
   * Extract 17 feature planes of shape (17, N, N) from `toPlay`'s perspective.
   * Exact match to cpp/go_board.hpp::extract_features.
   */
  extractAlphaZeroFeatures(out) {
    const ncTotal = this.numCells;
    const feats = out || new Float32Array(NUM_AZ_PLANES * ncTotal);
    feats.fill(0, 0, NUM_AZ_PLANES * ncTotal);

    const grid = this.grid;
    const selfC = this.toPlay;
    const oppC = opponent(selfC);

    for (let i = 0; i < ncTotal; i++) {
      const s = grid[i];
      if (s === selfC) feats[i] = 1.0;
      else if (s === oppC) feats[ncTotal + i] = 1.0;
      else feats[2 * ncTotal + i] = 1.0;
    }

    const { nb, count } = getNeighbors(this.boardSize);
    _visited8.fill(0, 0, ncTotal);
    _libStamp.fill(0, 0, ncTotal);
    let curStamp = 1;

    for (let i = 0; i < ncTotal; i++) {
      const color = grid[i];
      if (color === EMPTY || _visited8[i]) continue;

      let sp = 0;
      let gcount = 0;
      let libs = 0;
      _stack[sp++] = i;
      _visited8[i] = 1;

      while (sp > 0) {
        const cur = _stack[--sp];
        _group[gcount++] = cur;
        const cb = cur * 4;
        const cnc = count[cur];
        for (let j = 0; j < cnc; j++) {
          const n2 = nb[cb + j];
          const st2 = grid[n2];
          if (st2 === EMPTY) {
            if (_libStamp[n2] !== curStamp) {
              _libStamp[n2] = curStamp;
              libs++;
            }
          } else if (st2 === color && !_visited8[n2]) {
            _visited8[n2] = 1;
            _stack[sp++] = n2;
          }
        }
      }
      curStamp++;

      const planeOffset = libs === 1 ? 0 : libs === 2 ? 1 : 2;
      const basePlane = color === selfC ? 3 : 6;
      const offset = (basePlane + planeOffset) * ncTotal;
      for (let k = 0; k < gcount; k++) {
        feats[offset + _group[k]] = 1.0;
      }
    }

    // Plane 9: simple ko point
    if (this.simpleKo >= 0 && this.simpleKo < ncTotal) {
      feats[9 * ncTotal + this.simpleKo] = 1.0;
    }

    // Planes 10..13: last 4 on-board moves
    for (let m = 0; m < 4; m++) {
      const pos = this.lastMoves[m];
      if (pos >= 0 && pos < ncTotal) {
        feats[(10 + m) * ncTotal + pos] = 1.0;
      }
    }

    // Plane 14: previous move was PASS
    if (this.consecutivePasses > 0) {
      feats.fill(1.0, 14 * ncTotal, 15 * ncTotal);
    }

    // Plane 15: toPlay == BLACK
    if (selfC === BLACK) {
      feats.fill(1.0, 15 * ncTotal, 16 * ncTotal);
    }

    // Plane 16: legal on-board move mask
    const maskOffset = 16 * ncTotal;
    if (!this.gameOver) {
      for (let i = 0; i < ncTotal; i++) {
        if (this.isLegal(i)) feats[maskOffset + i] = 1.0;
      }
    }

    return feats;
  }

  toSnapshot() {
    return {
      boardSize: this.boardSize,
      komi: this.komi,
      maxMoves: this.maxMoves,
      grid: Array.from(this.grid),
      boardHashHex: hashToHex(this.boardHash),
      hashHistoryHex: this.hashHistory.map(hashToHex),
      lastMoves: Array.from(this.lastMoves),
      moveHistory: this.moveHistory.map((m) => ({
        color: m.color,
        action: m.action,
        captured: m.captured,
      })),
      recentGrids: this.recentGrids.map((g) => Array.from(g)),
      simpleKo: this.simpleKo,
      moveCount: this.moveCount,
      toPlay: this.toPlay,
      consecutivePasses: this.consecutivePasses,
      gameOver: this.gameOver,
      capturedByBlack: this.capturedByBlack,
      capturedByWhite: this.capturedByWhite,
    };
  }

  static fromSnapshot(snap) {
    const b = Object.create(GoBoard.prototype);
    b.boardSize = snap.boardSize;
    b.numCells = snap.boardSize * snap.boardSize;
    b.komi = snap.komi;
    b.maxMoves = snap.maxMoves;
    b.grid = Int8Array.from(snap.grid);
    b.boardHash = BigInt("0x" + snap.boardHashHex);
    b.hashHistory = snap.hashHistoryHex.map((h) => BigInt("0x" + h));
    b.hashSet = new Set(b.hashHistory);
    b.lastMoves = Int16Array.from(snap.lastMoves);
    b.moveHistory = snap.moveHistory.map((m) => ({
      color: m.color,
      action: m.action,
      captured: m.captured,
    }));
    b.recentGrids = (snap.recentGrids || []).map((g) => Int8Array.from(g));
    b.simpleKo = snap.simpleKo;
    b.moveCount = snap.moveCount;
    b.toPlay = snap.toPlay;
    b.consecutivePasses = snap.consecutivePasses;
    b.gameOver = Boolean(snap.gameOver);
    b.capturedByBlack = snap.capturedByBlack || 0;
    b.capturedByWhite = snap.capturedByWhite || 0;
    return b;
  }
}

export function exportSgf(board, meta = {}) {
  const n = board.boardSize;
  const pb = (meta.blackName || "Black").replace(/[\]\\]/g, "\\$&");
  const pw = (meta.whiteName || "White").replace(/[\]\\]/g, "\\$&");
  const result = meta.result || "";
  const dt = meta.date || new Date().toISOString().slice(0, 10);
  const parts = [
    `(;GM[1]FF[4]CA[UTF-8]AP[mini-alphazero-go:web]RU[Tromp-Taylor]SZ[${n}]KM[${board.komi}]DT[${dt}]PB[${pb}]PW[${pw}]`,
  ];
  if (result) parts[0] += `RE[${result}]`;
  for (const m of board.moveHistory) {
    const tag = m.color === BLACK ? "B" : "W";
    parts.push(`;${tag}[${actionToSgf(m.action, n)}]`);
  }
  parts.push(")");
  return parts.join("");
}
