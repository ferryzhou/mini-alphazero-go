/**
 * GameController: decoupled game loop and state machine.
 * Zero DOM, ONNX, MCTS, or Worker knowledge — interacts solely through the GoPlayer contract.
 */

import {
  BLACK,
  WHITE,
  GoBoard,
  actionToGtp,
  exportSgf as boardExportSgf,
} from "./go_board.js";
import { normalizeAnalysis } from "./player_interface.js";

function formatFinalResult(board, resignedBy) {
  if (resignedBy === BLACK) return "W+R";
  if (resignedBy === WHITE) return "B+R";
  const { winner, blackScore, whiteScore } = board.computeScoreAndOwnership();
  if (winner === 0) return "0";
  const diff = Math.abs(blackScore - whiteScore);
  const diffStr = Number.isInteger(diff) ? String(diff) : diff.toFixed(1);
  return `${winner === BLACK ? "B" : "W"}+${diffStr}`;
}

function formatPoints(v) {
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
}

function buildResultInfo(board, resignedBy, blackName, whiteName) {
  const score = board.computeScoreAndOwnership();
  const shortCode = formatFinalResult(board, resignedBy);
  let winner = 0;
  let loser = 0;
  let reason = "draw";
  let margin = 0;

  if (resignedBy === BLACK) {
    winner = WHITE;
    loser = BLACK;
    reason = "resign";
  } else if (resignedBy === WHITE) {
    winner = BLACK;
    loser = WHITE;
    reason = "resign";
  } else {
    winner = score.winner;
    loser = winner === BLACK ? WHITE : winner === WHITE ? BLACK : 0;
    reason = winner === 0 ? "draw" : "score";
    margin = Math.abs(score.blackScore - score.whiteScore);
  }

  const winnerColorName = winner === BLACK ? "Black" : winner === WHITE ? "White" : null;
  const loserColorName = loser === BLACK ? "Black" : loser === WHITE ? "White" : null;
  const winnerName = winner === BLACK ? blackName : winner === WHITE ? whiteName : null;
  const loserName = loser === BLACK ? blackName : loser === WHITE ? whiteName : null;

  let headline;
  let summary;
  if (reason === "resign") {
    headline = `${winnerColorName} Wins by Resignation`;
    summary = `${winnerColorName} (${winnerName}) won after ${loserColorName} (${loserName}) resigned`;
  } else if (reason === "score") {
    headline = `${winnerColorName} Wins by ${formatPoints(margin)} pts`;
    summary = `${winnerColorName} (${winnerName}) defeated ${loserColorName} (${loserName}) — ${score.blackScore.toFixed(1)} to ${score.whiteScore.toFixed(1)}`;
  } else {
    headline = "Draw (Jigo)";
    summary = `Black (${blackName}) tied White (${whiteName}) — ${score.blackScore.toFixed(1)} to ${score.whiteScore.toFixed(1)}`;
  }

  return {
    winner,
    loser,
    reason,
    margin,
    shortCode,
    blackScore: score.blackScore,
    whiteScore: score.whiteScore,
    komi: board.komi,
    blackName,
    whiteName,
    winnerColorName,
    loserColorName,
    winnerName,
    loserName,
    headline,
    summary,
  };
}

export class GameController extends EventTarget {
  constructor(registry) {
    super();
    this.registry = registry;
    this.board = new GoBoard(7, 7.5);
    this.players = { [BLACK]: null, [WHITE]: null };
    this.playerSpecs = {
      [BLACK]: { id: "human", config: {} },
      [WHITE]: { id: "human", config: {} },
    };
    this.snapshots = [this.board.toSnapshot()];
    // analysisHistory[ply] holds the analysis produced BEFORE playing move ply (at ply 0 -> before move 1)
    this.analysisHistory = [null];
    this.status = "idle"; // idle | playing | paused | thinking | gameover
    this.resignedBy = null;
    this.lastResultText = "";
    this.resultInfo = null;
    this.lastThinking = null;
    this.lastError = null;
    this.activeAbort = null;
    this.turnToken = 0;
    this._loopRunning = false;
    this._disposed = false;
  }

  _emit(type, detail = {}) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  _isHumanColor(color) {
    const desc = this.registry.get(this.playerSpecs[color]?.id);
    return Boolean(desc && desc.isHuman);
  }

  _playerDisplayName(color) {
    const desc = this.registry.get(this.playerSpecs[color]?.id);
    return desc?.shortName || desc?.name || (color === BLACK ? "Black" : "White");
  }

  _finalizeGame(resignedBy) {
    this.resignedBy = resignedBy;
    this.status = "gameover";
    const info = buildResultInfo(
      this.board,
      resignedBy,
      this._playerDisplayName(BLACK),
      this._playerDisplayName(WHITE)
    );
    this.resultInfo = info;
    this.lastResultText = info.shortCode;
    this._emit("gameover", {
      resignedBy,
      resultText: this.lastResultText,
      resultInfo: info,
      score: this.board.computeScoreAndOwnership(),
    });
    this._emitState();
  }

  getState() {
    const board = this.board;
    const score = board.computeScoreAndOwnership();
    const currentSpec = this.playerSpecs[board.toPlay];
    const currentDesc = this.registry.get(currentSpec?.id);
    return {
      snapshot: board.toSnapshot(),
      snapshots: this.snapshots,
      analysisHistory: this.analysisHistory,
      latestAnalysis: this.analysisHistory[this.analysisHistory.length - 1] || null,
      playerSpecs: {
        [BLACK]: { ...this.playerSpecs[BLACK], config: { ...(this.playerSpecs[BLACK].config || {}) } },
        [WHITE]: { ...this.playerSpecs[WHITE], config: { ...(this.playerSpecs[WHITE].config || {}) } },
      },
      status: this.status,
      resignedBy: this.resignedBy,
      resultText: this.lastResultText,
      resultInfo: this.status === "gameover" ? this.resultInfo : null,
      score,
      isHumanTurn:
        this.status === "playing" &&
        !board.gameOver &&
        this.resignedBy === null &&
        this._isHumanColor(board.toPlay),
      isAiVsAi: !this._isHumanColor(BLACK) && !this._isHumanColor(WHITE),
      activePlayerName: currentDesc ? currentDesc.name : "",
      thinking: this.lastThinking,
      error: this.lastError,
    };
  }

  _emitState() {
    this._emit("statechange", this.getState());
  }

  _cancelActiveTurn() {
    this.turnToken++;
    this._loopRunning = false;
    if (this.activeAbort) {
      try {
        this.activeAbort.abort();
      } catch {}
      this.activeAbort = null;
    }
    this.lastThinking = null;
  }

  async _createAndInitPlayer(color, spec) {
    const desc = this.registry.get(spec.id);
    if (!desc) throw new Error(`Unknown player id: ${spec.id}`);
    const player = desc.create(spec.config || {});
    await player.init({
      boardSize: this.board.boardSize,
      komi: this.board.komi,
      color,
      config: spec.config || {},
      onStatus: (statusInfo) => {
        if (this._disposed) return;
        this.lastThinking = {
          color,
          playerName: desc.shortName || desc.name,
          ...statusInfo,
        };
        this._emit("thinking", this.lastThinking);
      },
    });
    return player;
  }

  async _disposePlayer(color) {
    const p = this.players[color];
    this.players[color] = null;
    if (p && typeof p.dispose === "function") {
      try {
        await p.dispose();
      } catch {}
    }
  }

  async newGame({ boardSize, komi, blackSpec, whiteSpec, autoStart = true } = {}) {
    this._cancelActiveTurn();
    this.lastError = null;
    this.resignedBy = null;
    this.lastResultText = "";
    this.resultInfo = null;

    const n = boardSize ?? this.board.boardSize;
    const k = komi ?? this.board.komi;
    this.board = new GoBoard(n, k);
    this.snapshots = [this.board.toSnapshot()];
    this.analysisHistory = [null];

    const nextBlack = blackSpec || this.playerSpecs[BLACK];
    const nextWhite = whiteSpec || this.playerSpecs[WHITE];
    this.playerSpecs = {
      [BLACK]: { id: nextBlack.id, config: { ...(nextBlack.config || {}) } },
      [WHITE]: { id: nextWhite.id, config: { ...(nextWhite.config || {}) } },
    };

    await this._disposePlayer(BLACK);
    await this._disposePlayer(WHITE);

    const token = ++this.turnToken;
    this.status = "idle";
    this._emitState();

    try {
      const [pb, pw] = await Promise.all([
        this._createAndInitPlayer(BLACK, this.playerSpecs[BLACK]),
        this._createAndInitPlayer(WHITE, this.playerSpecs[WHITE]),
      ]);
      if (token !== this.turnToken || this._disposed) {
        await pb.dispose?.();
        await pw.dispose?.();
        return;
      }
      this.players[BLACK] = pb;
      this.players[WHITE] = pw;
    } catch (err) {
      if (token !== this.turnToken || this._disposed) return;
      this.status = "paused";
      this.lastError = err?.message || String(err);
      this._emit("error", { message: this.lastError });
      this._emitState();
      return;
    }

    this.status = autoStart ? "playing" : "paused";
    this._emitState();
    if (autoStart) {
      this._runTurn();
    }
  }

  async setPlayer(color, spec) {
    if (color !== BLACK && color !== WHITE) return;
    const wasActiveColor = this.board.toPlay === color && this.status === "thinking";
    const shouldResume =
      this.status === "playing" || this.status === "thinking" || this.status === "idle";
    if (wasActiveColor) {
      this._cancelActiveTurn();
    }
    this.lastError = null;
    this.playerSpecs[color] = { id: spec.id, config: { ...(spec.config || {}) } };
    await this._disposePlayer(color);
    try {
      this.players[color] = await this._createAndInitPlayer(color, this.playerSpecs[color]);
    } catch (err) {
      this.status = "paused";
      this.lastError = err?.message || String(err);
      this._emit("error", { message: this.lastError });
      this._emitState();
      return;
    }
    if (!this.board.gameOver && this.resignedBy === null && shouldResume) {
      this.status = "playing";
      this._emitState();
      if (this.board.toPlay === color || !this.activeAbort) {
        this._runTurn();
      }
    } else {
      this._emitState();
    }
  }

  async swapPlayers() {
    const blackSpec = {
      id: this.playerSpecs[WHITE].id,
      config: { ...(this.playerSpecs[WHITE].config || {}) },
    };
    const whiteSpec = {
      id: this.playerSpecs[BLACK].id,
      config: { ...(this.playerSpecs[BLACK].config || {}) },
    };
    this._cancelActiveTurn();
    this.lastError = null;
    this.playerSpecs = { [BLACK]: blackSpec, [WHITE]: whiteSpec };
    await this._disposePlayer(BLACK);
    await this._disposePlayer(WHITE);
    try {
      this.players[BLACK] = await this._createAndInitPlayer(BLACK, blackSpec);
      this.players[WHITE] = await this._createAndInitPlayer(WHITE, whiteSpec);
    } catch (err) {
      this.status = "paused";
      this.lastError = err?.message || String(err);
      this._emit("error", { message: this.lastError });
      this._emitState();
      return;
    }
    if (!this.board.gameOver && this.resignedBy === null && this.status !== "paused") {
      this.status = "playing";
      this._emitState();
      this._runTurn();
    } else {
      this._emitState();
    }
  }

  playHumanMove(action) {
    if (this.board.gameOver || this.resignedBy !== null) return false;
    const color = this.board.toPlay;
    if (!this._isHumanColor(color)) return false;
    const player = this.players[color];
    if (!player || typeof player.submitMove !== "function") return false;
    if (action !== "resign" && action !== "pass") {
      if (!this.board.isLegal(action)) return false;
    }
    return player.submitMove(action);
  }

  resignCurrent() {
    if (this.board.gameOver || this.resignedBy !== null) return;
    const isHva = this._isHumanColor(BLACK) !== this._isHumanColor(WHITE);
    const color = isHva
      ? this._isHumanColor(BLACK)
        ? BLACK
        : WHITE
      : this.board.toPlay;
    this._cancelActiveTurn();
    this._finalizeGame(color);
  }

  undo() {
    if (this.snapshots.length <= 1) return;
    this._cancelActiveTurn();
    this.lastError = null;

    // If it was a resignation with no new move played, just clear the resignation first
    if (this.resignedBy !== null) {
      this.resignedBy = null;
      this.lastResultText = "";
      this.resultInfo = null;
      this.status = this._isHumanColor(this.board.toPlay) ? "playing" : "paused";
      this._emitState();
      if (this._isHumanColor(this.board.toPlay)) this._runTurn();
      return;
    }

    const colorToMove = this.board.toPlay;
    const isHva = this._isHumanColor(BLACK) !== this._isHumanColor(WHITE);
    let popCount = 1;
    if (isHva && this._isHumanColor(colorToMove) && this.snapshots.length >= 3) {
      popCount = 2;
    }
    const targetLen = Math.max(1, this.snapshots.length - popCount);
    this.snapshots.length = targetLen;
    this.analysisHistory.length = targetLen;
    this.board = GoBoard.fromSnapshot(this.snapshots[targetLen - 1]);
    this.resignedBy = null;
    this.lastResultText = "";
    this.resultInfo = null;

    // In AI-vs-AI, pause on undo so the user can inspect or step; in H-vs-A, stay live if human's turn
    const resumeNow = this._isHumanColor(this.board.toPlay);
    this.status = resumeNow ? "playing" : "paused";
    this._emitState();
    if (resumeNow) {
      this._runTurn();
    }
  }

  pause() {
    if (this.status === "gameover" || this.status === "paused") return;
    this._cancelActiveTurn();
    this.status = "paused";
    this._emitState();
  }

  resume() {
    if (this.board.gameOver || this.resignedBy !== null) return;
    this.lastError = null;
    this.status = "playing";
    this._emitState();
    this._runTurn();
  }

  async stepOnce() {
    if (this.board.gameOver || this.resignedBy !== null) return;
    if (this.status === "thinking") return;
    this.lastError = null;
    await this._runTurn({ singleStep: true });
  }

  async _runTurn({ singleStep = false } = {}) {
    if (this._disposed || this.board.gameOver || this.resignedBy !== null) return;
    if (this._loopRunning && !singleStep) return;

    const color = this.board.toPlay;
    const player = this.players[color];
    if (!player) return;

    const desc = this.registry.get(this.playerSpecs[color]?.id);
    const token = ++this.turnToken;
    const abort = new AbortController();
    this.activeAbort = abort;
    this._loopRunning = true;

    const isHuman = this._isHumanColor(color);
    this.status = isHuman ? "playing" : "thinking";
    this.lastThinking = isHuman
      ? null
      : {
          color,
          playerName: desc?.shortName || desc?.name || "AI",
          phase: "thinking",
          message: "Thinking…",
          simsCompleted: 0,
          simsTarget: this.playerSpecs[color]?.config?.sims ?? 0,
        };
    this._emitState();

    try {
      const snap = this.board.toSnapshot();
      const result = await player.chooseMove(snap, {
        signal: abort.signal,
        onProgress: (info) => {
          if (token !== this.turnToken || this._disposed) return;
          this.lastThinking = {
            color,
            playerName: desc?.shortName || desc?.name || "AI",
            ...info,
          };
          this._emit("thinking", this.lastThinking);
        },
      });

      if (token !== this.turnToken || this._disposed || abort.signal.aborted) {
        return;
      }

      this.activeAbort = null;
      this.lastThinking = null;

      if (!result) return;

      if (result.action === "resign") {
        this._finalizeGame(color);
        return;
      }

      let action =
        result.action === "pass" ? this.board.passAction : Math.trunc(result.action);
      if (!this.board.isLegal(action)) {
        // Safety fallback: never stall on an illegal engine output
        action = this.board.passAction;
      }

      const normAnalysis = normalizeAnalysis(result.analysis, {
        playerName: desc?.shortName || desc?.name || null,
        backend: result.analysis?.backend || null,
      });

      const prevCaptured =
        color === BLACK ? this.board.capturedByBlack : this.board.capturedByWhite;
      this.board.play(action);
      const nextCaptured =
        color === BLACK ? this.board.capturedByBlack : this.board.capturedByWhite;
      const captured = nextCaptured - prevCaptured;

      // Store pre-move decision analysis at plyBefore (candidates visible when reviewing),
      // and carry evaluation forward to plyAfter without stale candidate circles over the board.
      const plyBefore = this.snapshots.length - 1;
      if (normAnalysis) {
        this.analysisHistory[plyBefore] = {
          ...normAnalysis,
          forPly: plyBefore,
          forColor: color,
          showCandidatesOnBoard: true,
        };
      }
      this.snapshots.push(this.board.toSnapshot());
      this.analysisHistory.push(
        normAnalysis
          ? {
              ...normAnalysis,
              forPly: plyBefore,
              forColor: color,
              showCandidatesOnBoard: false,
            }
          : null
      );

      this._emit("move", {
        color,
        action,
        coord: actionToGtp(action, this.board.boardSize),
        captured,
        ply: this.board.moveCount,
        analysis: normAnalysis,
      });

      if (this.board.gameOver) {
        this._finalizeGame(null);
        return;
      }

      if (singleStep) {
        this.status = "paused";
        this._emitState();
        return;
      }

      this.status = "playing";
      this._emitState();

      // Schedule next turn cleanly via microtask/timeout so UI paints between moves
      this._loopRunning = false;
      const delayMs = this._isHumanColor(color) || this._isHumanColor(this.board.toPlay) ? 0 : 120;
      setTimeout(() => {
        if (token === this.turnToken && !this._disposed && this.status === "playing") {
          this._runTurn();
        }
      }, delayMs);
      return;
    } catch (err) {
      if (abort.signal.aborted || token !== this.turnToken || this._disposed) return;
      this.activeAbort = null;
      this.lastThinking = null;
      this.status = "paused";
      this.lastError = err?.message || String(err);
      this._emit("error", { message: this.lastError });
      this._emitState();
    } finally {
      if (token === this.turnToken) {
        this._loopRunning = false;
      }
    }
  }

  exportSgf() {
    const blackDesc = this.registry.get(this.playerSpecs[BLACK]?.id);
    const whiteDesc = this.registry.get(this.playerSpecs[WHITE]?.id);
    return boardExportSgf(this.board, {
      blackName: blackDesc ? blackDesc.name : "Black",
      whiteName: whiteDesc ? whiteDesc.name : "White",
      result: this.lastResultText || "",
    });
  }

  async dispose() {
    this._disposed = true;
    this._cancelActiveTurn();
    await this._disposePlayer(BLACK);
    await this._disposePlayer(WHITE);
  }
}
