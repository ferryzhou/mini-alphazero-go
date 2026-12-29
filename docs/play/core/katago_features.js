/**
 * KataGo NNInputs::fillRowV7 spatial (22 planes) and global (19 floats) encoder
 * plus output decoder for dlwj/gobanlens-v3 (kata1-b10c128).
 *
 * Coordinate convention:
 *   - Engine uses bottom-up row r=0 (A1) .. r=N-1 (A{N}), action = r * N + c.
 *   - KataGo ONNX uses top-down y=0 (A{N}) .. y=N-1 (A1), pos = y * N + x.
 *   - Conversion: y = N - 1 - r, x = c.
 */

import { BLACK, EMPTY, WHITE, getNeighbors, opponent } from "./go_board.js";

export const KATAGO_SPATIAL_PLANES = 22;
export const KATAGO_GLOBAL_FEATURES = 19;

function computeGroupInfo(grid, boardSize) {
  const nc = boardSize * boardSize;
  const { nb, count } = getNeighbors(boardSize);
  const groupId = new Int16Array(nc);
  groupId.fill(-1);
  const groups = [];
  const stack = new Int16Array(nc);
  const libStamp = new Int32Array(nc);
  let stamp = 1;

  for (let i = 0; i < nc; i++) {
    const color = grid[i];
    if (color === EMPTY || groupId[i] !== -1) continue;

    const id = groups.length;
    const stones = [];
    const libs = [];
    let sp = 0;
    stack[sp++] = i;
    groupId[i] = id;

    while (sp > 0) {
      const cur = stack[--sp];
      stones.push(cur);
      const base = cur * 4;
      const cnc = count[cur];
      for (let j = 0; j < cnc; j++) {
        const n2 = nb[base + j];
        const st2 = grid[n2];
        if (st2 === EMPTY) {
          if (libStamp[n2] !== stamp) {
            libStamp[n2] = stamp;
            libs.push(n2);
          }
        } else if (st2 === color && groupId[n2] === -1) {
          groupId[n2] = id;
          stack[sp++] = n2;
        }
      }
    }
    stamp++;
    groups.push({ id, color, stones, libs });
  }
  return { groupId, groups };
}

function getChainStonesAndLibs(grid, boardSize, startPos) {
  const color = grid[startPos];
  if (color === EMPTY) return { stones: [], libs: [] };
  const nc = boardSize * boardSize;
  const { nb, count } = getNeighbors(boardSize);
  const seen = new Uint8Array(nc);
  const libSeen = new Uint8Array(nc);
  const stack = [startPos];
  const stones = [];
  const libs = [];
  seen[startPos] = 1;
  while (stack.length > 0) {
    const cur = stack.pop();
    stones.push(cur);
    const base = cur * 4;
    const cnc = count[cur];
    for (let j = 0; j < cnc; j++) {
      const n2 = nb[base + j];
      const st = grid[n2];
      if (st === EMPTY) {
        if (!libSeen[n2]) {
          libSeen[n2] = 1;
          libs.push(n2);
        }
      } else if (st === color && !seen[n2]) {
        seen[n2] = 1;
        stack.push(n2);
      }
    }
  }
  return { stones, libs };
}

function playSimpleOnGrid(grid, boardSize, pos, color) {
  const next = new Int8Array(grid);
  if (next[pos] !== EMPTY) return null;
  const opp = opponent(color);
  const { nb, count } = getNeighbors(boardSize);
  next[pos] = color;
  let captured = 0;
  const base = pos * 4;
  for (let k = 0; k < count[pos]; k++) {
    const adj = nb[base + k];
    if (next[adj] === opp) {
      const { stones, libs } = getChainStonesAndLibs(next, boardSize, adj);
      if (libs.length === 0) {
        captured += stones.length;
        for (const s of stones) next[s] = EMPTY;
      }
    }
  }
  const own = getChainStonesAndLibs(next, boardSize, pos);
  if (own.libs.length === 0) return null; // suicide
  return { grid: next, ownLibs: own.libs.length, captured };
}

function findCapturingAtariMoves(grid, boardSize, targetPos, attacker) {
  const { stones, libs } = getChainStonesAndLibs(grid, boardSize, targetPos);
  if (stones.length === 0) return [];
  const moves = new Set();
  for (const l of libs) moves.add(l);
  const { nb, count } = getNeighbors(boardSize);
  for (const s of stones) {
    const base = s * 4;
    for (let k = 0; k < count[s]; k++) {
      const adj = nb[base + k];
      if (grid[adj] === attacker) {
        const adjInfo = getChainStonesAndLibs(grid, boardSize, adj);
        if (adjInfo.libs.length === 1) {
          moves.add(adjInfo.libs[0]);
        }
      }
    }
  }
  return Array.from(moves);
}

/**
 * Bounded ladder search matching KataGo's ladder planes (14..17).
 * Tests if `targetPos` (with 1 or 2 liberties) can be captured in a forcing ladder.
 */
function searchIsLadder(grid, boardSize, targetPos, attackerTurns, budget, depth) {
  if (depth <= 0 || budget.nodes <= 0) return false;
  budget.nodes--;

  const targetColor = grid[targetPos];
  if (targetColor === EMPTY) return true; // already captured
  const attacker = opponent(targetColor);
  const { libs } = getChainStonesAndLibs(grid, boardSize, targetPos);
  if (libs.length === 0) return true;
  if (libs.length >= 3) return false;

  if (attackerTurns) {
    if (libs.length === 1) return true;
    // Try each of the 2 liberties to put target in atari
    for (const move of libs) {
      const res = playSimpleOnGrid(grid, boardSize, move, attacker);
      if (!res) continue;
      if (res.ownLibs <= 1) {
        // Self-atari unless it immediately captures target (impossible with 2 libs)
        continue;
      }
      if (!searchIsLadder(res.grid, boardSize, targetPos, false, budget, depth - 1)) {
        return true; // Defender cannot escape
      }
    }
    return false;
  } else {
    // Defender to move: can defender escape?
    if (libs.length >= 2) return true; // Already >=2 liberties on defender turn -> escaped
    const escapeMoves = findCapturingAtariMoves(grid, boardSize, targetPos, attacker);
    for (const move of escapeMoves) {
      const res = playSimpleOnGrid(grid, boardSize, move, targetColor);
      if (!res) continue;
      const after = getChainStonesAndLibs(res.grid, boardSize, targetPos);
      if (after.libs.length >= 3) return true; // Escaped
      if (after.libs.length === 2) {
        if (!searchIsLadder(res.grid, boardSize, targetPos, true, budget, depth - 1)) {
          return true; // Escaped against best chase
        }
      }
    }
    return false;
  }
}

/**
 * Compute ladder capture mask and working-move mask (in engine indexing).
 * Returns { ladderStones: Uint8Array(N*N), workingMoves: Uint8Array(N*N) }.
 */
export function analyzeLadders(grid, boardSize, pla = 0) {
  const nc = boardSize * boardSize;
  const ladderStones = new Uint8Array(nc);
  const workingMoves = new Uint8Array(nc);
  const { groups } = computeGroupInfo(grid, boardSize);
  const opp = pla ? opponent(pla) : 0;

  for (const g of groups) {
    const numLibs = g.libs.length;
    if (numLibs !== 1 && numLibs !== 2) continue;

    const anchor = g.stones[0];
    const attacker = opponent(g.color);
    let captured = false;

    if (numLibs === 1) {
      // A 1-liberty group is in a ladder if the defender cannot escape on its turn
      const budget = { nodes: 96 };
      captured = !searchIsLadder(grid, boardSize, anchor, false, budget, 36);
    } else if (numLibs === 2) {
      const foundWorking = [];
      for (const libPos of g.libs) {
        const res = playSimpleOnGrid(grid, boardSize, libPos, attacker);
        if (!res || res.ownLibs <= 1) continue;
        const budget = { nodes: 96 };
        const defEscapes = searchIsLadder(res.grid, boardSize, anchor, false, budget, 36);
        if (!defEscapes) {
          captured = true;
          foundWorking.push(libPos);
        }
      }
      if (captured && g.color === opp && foundWorking.length > 0) {
        for (const wm of foundWorking) workingMoves[wm] = 1;
      }
    }

    if (captured) {
      for (const s of g.stones) ladderStones[s] = 1;
    }
  }

  return { ladderStones, workingMoves };
}

export function computeKomiParityWave(selfKomi, boardSize) {
  const boardAreaIsEven = (boardSize * boardSize) % 2 === 0;
  const komiFloor = boardAreaIsEven
    ? Math.floor(selfKomi / 2.0) * 2.0
    : Math.floor((selfKomi - 1.0) / 2.0) * 2.0 + 1.0;
  let delta = selfKomi - komiFloor;
  if (delta < 0.0) delta = 0.0;
  if (delta > 2.0) delta = 2.0;
  if (delta < 0.5) return delta;
  if (delta < 1.5) return 1.0 - delta;
  return delta - 2.0;
}

/**
 * Encode a GoBoard into KataGo V7 ONNX tensors (NCHW, top-down y=0 at top).
 * Returns { binInputs: Float32Array(22*N*N), globalInputs: Float32Array(19) }.
 */
export function encodeKataGoFeatures(board) {
  const n = board.boardSize;
  const nc = n * n;
  const binInputs = new Float32Array(KATAGO_SPATIAL_PLANES * nc);
  const globalInputs = new Float32Array(KATAGO_GLOBAL_FEATURES);

  const pla = board.toPlay;
  const opp = opponent(pla);
  const grid = board.grid;

  const toKataPos = (action) => {
    const r = Math.floor(action / n);
    const c = action % n;
    const y = n - 1 - r;
    return y * n + c;
  };

  // Plane 0: on-board mask; Planes 1, 2: pla/opp stones
  for (let a = 0; a < nc; a++) {
    const kp = toKataPos(a);
    binInputs[kp] = 1.0;
    const st = grid[a];
    if (st === pla) binInputs[nc + kp] = 1.0;
    else if (st === opp) binInputs[2 * nc + kp] = 1.0;
  }

  // Planes 3, 4, 5: stones in groups with strictly 1, 2, or 3 liberties
  const { groups } = computeGroupInfo(grid, n);
  for (const g of groups) {
    const l = g.libs.length;
    const plane = l === 1 ? 3 : l === 2 ? 4 : l === 3 ? 5 : -1;
    if (plane >= 0) {
      const off = plane * nc;
      for (const s of g.stones) {
        binInputs[off + toKataPos(s)] = 1.0;
      }
    }
  }

  // Plane 6: simple ko and positional superko banned intersections
  const koOff = 6 * nc;
  if (board.simpleKo >= 0 && board.simpleKo < nc) {
    binInputs[koOff + toKataPos(board.simpleKo)] = 1.0;
  }
  for (let a = 0; a < nc; a++) {
    if (grid[a] === EMPTY && a !== board.simpleKo && board.isSuperKoBanned(a)) {
      binInputs[koOff + toKataPos(a)] = 1.0;
    }
  }

  // Planes 9..13 and global[0..4]: up to 5 alternating recent moves
  const hist = board.moveHistory;
  const hLen = hist.length;
  const expectedColors = [opp, pla, opp, pla, opp];
  let numHistoryIncluded = 0;
  for (let k = 0; k < 5; k++) {
    if (hLen - 1 - k < 0) break;
    const entry = hist[hLen - 1 - k];
    if (entry.color !== expectedColors[k]) break;
    numHistoryIncluded = k + 1;
    if (entry.action >= nc) {
      globalInputs[k] = 1.0;
    } else if (entry.action >= 0) {
      binInputs[(9 + k) * nc + toKataPos(entry.action)] = 1.0;
    }
  }

  // Planes 14..17: ladders on current, prev, prev-prev boards
  const curLad = analyzeLadders(grid, n, pla);
  const off14 = 14 * nc;
  const off17 = 17 * nc;
  for (let a = 0; a < nc; a++) {
    const kp = toKataPos(a);
    if (curLad.ladderStones[a]) binInputs[off14 + kp] = 1.0;
    if (curLad.workingMoves[a]) binInputs[off17 + kp] = 1.0;
  }

  const prevGrid =
    numHistoryIncluded < 1 || !board.recentGrids || board.recentGrids.length < 1
      ? grid
      : board.recentGrids[0];
  const prevLad = prevGrid === grid ? curLad : analyzeLadders(prevGrid, n, 0);
  const off15 = 15 * nc;
  for (let a = 0; a < nc; a++) {
    if (prevLad.ladderStones[a]) binInputs[off15 + toKataPos(a)] = 1.0;
  }

  const prevPrevGrid =
    numHistoryIncluded < 2 || !board.recentGrids || board.recentGrids.length < 2
      ? prevGrid
      : board.recentGrids[1];
  const prevPrevLad =
    prevPrevGrid === prevGrid ? prevLad : analyzeLadders(prevPrevGrid, n, 0);
  const off16 = 16 * nc;
  for (let a = 0; a < nc; a++) {
    if (prevPrevLad.ladderStones[a]) binInputs[off16 + toKataPos(a)] = 1.0;
  }

  // Planes 18, 19: current Tromp-Taylor area (pla = 18, opp = 19)
  const { ownership } = board.computeScoreAndOwnership();
  const plaSign = pla === BLACK ? 1 : -1;
  const off18 = 18 * nc;
  const off19 = 19 * nc;
  for (let a = 0; a < nc; a++) {
    const ow = ownership[a];
    if (ow === plaSign) binInputs[off18 + toKataPos(a)] = 1.0;
    else if (ow === -plaSign) binInputs[off19 + toKataPos(a)] = 1.0;
  }

  // Global features
  const clipRadius = 20.0;
  let selfKomi = pla === WHITE ? board.komi : -board.komi;
  if (selfKomi > nc + clipRadius) selfKomi = nc + clipRadius;
  if (selfKomi < -(nc + clipRadius)) selfKomi = -(nc + clipRadius);
  globalInputs[5] = selfKomi / 20.0;
  // Positional superko (matches GoBoard)
  globalInputs[6] = 1.0;
  globalInputs[7] = 0.5;
  // Area scoring, no suicide, no tax, encore=0
  globalInputs[14] = board.consecutivePasses >= 1 ? 1.0 : 0.0;
  globalInputs[18] = computeKomiParityWave(selfKomi, n);

  return { binInputs, globalInputs };
}

function softmax3(a, b, c) {
  const m = Math.max(a, b, c);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const ec = Math.exp(c - m);
  const inv = 1.0 / (ea + eb + ec);
  return [ea * inv, eb * inv, ec * inv];
}

/**
 * Decode KataGo ONNX output buffers for sample `batchIdx` back to engine bottom-up coordinates.
 * All returned metrics are from side-to-play (`pla`) perspective.
 */
export function decodeKataGoOutputs(outputs, boardSize, batchIdx = 0) {
  const nc = boardSize * boardSize;
  const policyBoard = outputs.policy_board;
  const policyPass = outputs.policy_pass;
  const valueLogits = outputs.value_logits;
  const scoreRaw = outputs.score_raw;
  const ownData = outputs.ownership;

  const policyLogits = new Float32Array(nc + 1);
  const ownership = new Float32Array(nc);
  const spatialBase = batchIdx * nc;

  for (let r = 0; r < boardSize; r++) {
    const y = boardSize - 1 - r;
    for (let c = 0; c < boardSize; c++) {
      const a = r * boardSize + c;
      const kp = y * boardSize + c;
      policyLogits[a] = policyBoard[spatialBase + kp];
      ownership[a] = ownData[spatialBase + kp];
    }
  }
  policyLogits[nc] = policyPass[batchIdx];

  const vBase = batchIdx * 3;
  const [pWin, pLoss, pDraw] = softmax3(
    valueLogits[vBase],
    valueLogits[vBase + 1],
    valueLogits[vBase + 2]
  );
  const value = pWin - pLoss; // in [-1, 1] from pla perspective
  const winrate = pWin + 0.5 * pDraw; // in [0, 1] from pla perspective

  const sBase = batchIdx * 4;
  const scoreLead = 20.0 * scoreRaw[sBase + 2];

  return { policyLogits, value, winrate, scoreLead, ownership };
}
