/**
 * Application wiring layer connecting DOM controls, BoardView, AnalysisView,
 * PlayerRegistry, and GameController.
 *
 * Strict separation: this module never imports ONNX Runtime, MCTS, or feature encoders.
 */

import { BLACK, WHITE, GoBoard, actionToGtp } from "../core/go_board.js";
import { GameController } from "../core/game_controller.js";
import { QUICK_PRESETS, createDefaultRegistry } from "../players/register_players.js";
import { AnalysisView } from "./analysis_view.js";
import { BoardView } from "./board_view.js";

// Subtle wooden stone clack via Web Audio API
class SoundPlayer {
  constructor() {
    this.enabled = true;
    this.ctx = null;
  }

  _ensureCtx() {
    if (!this.ctx && typeof window !== "undefined") {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    return this.ctx;
  }

  playClack(captured = 0) {
    if (!this.enabled) return;
    try {
      const ctx = this._ensureCtx();
      if (!ctx) return;
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
      const t = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(captured > 0 ? 520 : 390, t);
      osc.frequency.exponentialRampToValueAtTime(115, t + 0.045);
      gain.gain.setValueAtTime(0.11, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.055);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.06);
    } catch {}
  }
}

const el = (id) => document.getElementById(id);

const customModels = {
  [BLACK]: null,
  [WHITE]: null,
};

let pendingBoardSize = 7;
let pendingKomi = 7.5;
let pendingSpecs = {
  [BLACK]: { id: "human", config: {} },
  [WHITE]: { id: "az-7x7", config: { sims: 64, temperature: 0.0 } },
};

let viewPly = null; // null = live edge; integer = reviewing historical ply
let showMoveNumbers = false;
let showTopMoves = true;
let showOwnership = false;

const sound = new SoundPlayer();

// Registry holds a single custom getter per slot? Use active slot getter cleanly.
let activeCustomSlot = BLACK;
const registry = createDefaultRegistry(() => customModels[activeCustomSlot] || customModels[BLACK] || customModels[WHITE]);

const controller = new GameController(registry);

const boardView = new BoardView(el("goban-container"), {
  onIntersectionClick: (action) => {
    if (viewPly !== null) return; // Disable playing while reviewing history
    controller.playHumanMove(action);
  },
});

const analysisView = new AnalysisView(
  {
    wrBlack: el("wr-black"),
    wrWhite: el("wr-white"),
    wrLead: el("wr-lead"),
    wrBarBlack: el("wr-bar-black"),
    wrChart: el("wr-chart"),
    topMovesBody: el("top-moves-body"),
    telemetry: el("analysis-telemetry"),
    backendBadge: el("backend-badge"),
  },
  {
    onHoverMove: (action) => boardView.setHighlightAction(action),
    onJumpPly: (ply) => setViewPly(ply),
  }
);

function setTheme(theme) {
  const isLight = theme === "light";
  document.documentElement.classList.toggle("light", isLight);
  el("btn-theme").textContent = isLight ? "Dark" : "Light";
  try {
    localStorage.setItem("azgo-theme", theme);
  } catch {}
}

function initThemeAndSound() {
  let theme = "dark";
  try {
    const saved = localStorage.getItem("azgo-theme");
    if (saved === "light" || saved === "dark") theme = saved;
    else if (window.matchMedia("(prefers-color-scheme: light)").matches) theme = "light";
  } catch {}
  setTheme(theme);
  el("btn-theme").addEventListener("click", () => {
    setTheme(document.documentElement.classList.contains("light") ? "dark" : "light");
  });

  el("btn-sound").addEventListener("click", () => {
    sound.enabled = !sound.enabled;
    el("btn-sound").textContent = sound.enabled ? "Sound: On" : "Sound: Off";
  });
}

function renderPresets() {
  const container = el("quick-presets");
  container.innerHTML = "";
  for (const preset of QUICK_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = `preset-${preset.id}`;
    btn.className = "preset-btn";
    btn.textContent = preset.label;
    btn.addEventListener("click", async () => {
      pendingBoardSize = preset.boardSize;
      pendingKomi = preset.komi;
      pendingSpecs = {
        [BLACK]: { id: preset.black.id, config: { ...preset.black.config } },
        [WHITE]: { id: preset.white.id, config: { ...preset.white.config } },
      };
      syncSetupControls();
      await startNewGame();
    });
    container.appendChild(btn);
  }
}

function renderBoardSizeButtons() {
  const seg = el("board-size-seg");
  seg.innerHTML = "";
  for (const size of [5, 7, 9, 13, 19]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = `size-${size}`;
    btn.dataset.size = String(size);
    btn.className = `seg-btn${pendingBoardSize === size ? " active" : ""}`;
    btn.textContent = `${size}×${size}`;
    btn.addEventListener("click", () => {
      pendingBoardSize = size;
      pendingKomi = size === 5 ? 2.5 : 7.5;
      ensureCompatibleSpecs();
      syncSetupControls();
    });
    seg.appendChild(btn);
  }
}

function ensureCompatibleSpecs() {
  for (const color of [BLACK, WHITE]) {
    const spec = pendingSpecs[color];
    if (!registry.isSupported(spec.id, pendingBoardSize)) {
      const candidates = registry.listForBoardSize(pendingBoardSize);
      const fallback =
        candidates.find((d) => d.category === "local-nn") ||
        candidates.find((d) => d.id === "katago-online") ||
        candidates.find((d) => d.id === "pure-mcts") ||
        candidates[0];
      if (fallback) {
        pendingSpecs[color] = { id: fallback.id, config: registry.defaultConfig(fallback.id) };
      }
    }
  }
}

function renderPlayerSelect(color) {
  const sel = el(color === BLACK ? "select-black" : "select-white");
  const descEl = el(color === BLACK ? "desc-black" : "desc-white");
  const settingsEl = el(color === BLACK ? "settings-black" : "settings-white");

  const supported = registry.listForBoardSize(pendingBoardSize);
  const all = registry.listAll();
  sel.innerHTML = "";
  for (const d of all) {
    const opt = document.createElement("option");
    opt.value = d.id;
    const isOk = supported.some((s) => s.id === d.id);
    opt.textContent = isOk
      ? `${d.name}${d.badge ? ` (${d.badge})` : ""}`
      : `${d.name} [${d.supportedBoardSizes.join("/")}× only]`;
    opt.disabled = !isOk;
    sel.appendChild(opt);
  }
  sel.value = pendingSpecs[color].id;

  const activeDesc = registry.get(pendingSpecs[color].id);
  descEl.textContent = activeDesc ? activeDesc.description : "";

  settingsEl.innerHTML = "";
  if (!activeDesc || !activeDesc.settingsSchema?.length) {
    settingsEl.style.display = "none";
    return;
  }
  settingsEl.style.display = "flex";

  for (const field of activeDesc.settingsSchema) {
    const row = document.createElement("div");
    row.className = "setting-line";

    const label = document.createElement("label");
    label.textContent = field.label;
    row.appendChild(label);

    const cfg = pendingSpecs[color].config;
    if (cfg[field.key] === undefined) cfg[field.key] = field.default;

    if (field.type === "select") {
      const s = document.createElement("select");
      s.id = `cfg-${color === BLACK ? "b" : "w"}-${field.key}`;
      for (const optDef of field.options) {
        const o = document.createElement("option");
        o.value = String(optDef.value);
        o.textContent = optDef.label;
        s.appendChild(o);
      }
      s.value = String(cfg[field.key]);
      s.addEventListener("change", () => {
        const parsed = Number(s.value);
        cfg[field.key] = Number.isNaN(parsed) ? s.value : parsed;
      });
      row.appendChild(s);
    } else if (field.type === "range") {
      const wrap = document.createElement("div");
      wrap.style.display = "flex";
      wrap.style.alignItems = "center";
      wrap.style.gap = "6px";
      const valSpan = document.createElement("span");
      valSpan.style.fontFamily = "var(--font-mono)";
      valSpan.textContent = Number(cfg[field.key]).toFixed(2);
      const r = document.createElement("input");
      r.type = "range";
      r.min = String(field.min);
      r.max = String(field.max);
      r.step = String(field.step);
      r.value = String(cfg[field.key]);
      r.addEventListener("input", () => {
        cfg[field.key] = Number(r.value);
        valSpan.textContent = cfg[field.key].toFixed(2);
      });
      wrap.append(r, valSpan);
      row.appendChild(wrap);
    } else if (field.type === "file") {
      const f = document.createElement("input");
      f.type = "file";
      f.accept = field.accept || ".onnx";
      f.addEventListener("change", async () => {
        const file = f.files?.[0];
        if (!file) return;
        const buf = await file.arrayBuffer();
        customModels[color] = {
          key: `az-custom:${file.name}:${file.size}:${file.lastModified}`,
          name: file.name,
          bytes: new Uint8Array(buf),
        };
        activeCustomSlot = color;
        cfg[field.key] = file.name;
      });
      row.appendChild(f);
    }

    settingsEl.appendChild(row);
  }
}

function syncSetupControls() {
  renderBoardSizeButtons();
  el("komi-input").value = String(pendingKomi);
  renderPlayerSelect(BLACK);
  renderPlayerSelect(WHITE);
}

async function startNewGame() {
  viewPly = null;
  activeCustomSlot = pendingSpecs[BLACK].id === "az-custom" ? BLACK : WHITE;
  await controller.newGame({
    boardSize: pendingBoardSize,
    komi: pendingKomi,
    blackSpec: pendingSpecs[BLACK],
    whiteSpec: pendingSpecs[WHITE],
    autoStart: true,
  });
}

function setViewPly(ply) {
  const st = controller.getState();
  const livePly = st.snapshots.length - 1;
  if (ply === null || ply >= livePly) {
    viewPly = null;
  } else {
    viewPly = Math.max(0, ply);
  }
  renderState(st);
}

function renderMoveHistory(st, shownPly) {
  const grid = el("move-history-grid");
  grid.innerHTML = "";
  const moves = st.snapshot.moveHistory;
  if (moves.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.style.gridColumn = "1 / -1";
    empty.textContent = "No moves yet.";
    grid.appendChild(empty);
    return;
  }

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const ply = i + 1;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `hist-chip${shownPly === ply ? " active" : ""}`;
    const dot = m.color === BLACK ? "●" : "○";
    const coord = actionToGtp(m.action, st.snapshot.boardSize);
    chip.innerHTML = `<span class="ply-num">${ply}.</span><span>${dot} ${coord}</span>`;
    chip.addEventListener("click", () => setViewPly(ply));
    grid.appendChild(chip);
  }
  // Keep latest move visible when at live edge
  if (viewPly === null) {
    grid.scrollTop = grid.scrollHeight;
  }
}

function renderThinkingBanner(thinking) {
  const sec = el("turn-secondary");
  const spin = el("turn-spinner");
  const progWrap = el("download-progress-wrap");
  const progFill = el("download-progress-fill");

  if (!thinking) {
    spin.style.display = "none";
    progWrap.style.display = "none";
    return;
  }

  spin.style.display = "inline-block";
  if (thinking.phase === "downloading" || thinking.phase === "initializing" || thinking.phase === "cached") {
    sec.textContent = thinking.message || "Loading model…";
    if (thinking.phase === "downloading" && thinking.total > 0) {
      progWrap.style.display = "block";
      progFill.style.width = `${Math.min(100, (thinking.loaded / thinking.total) * 100).toFixed(1)}%`;
    } else {
      progWrap.style.display = "none";
    }
    return;
  }

  progWrap.style.display = "none";
  if (thinking.simsTarget > 0 && thinking.simsCompleted > 0) {
    const eps = thinking.evalsPerSec ? ` · ${thinking.evalsPerSec} ev/s` : "";
    const bk = thinking.backend ? ` · ${thinking.backend}` : "";
    sec.textContent = `${thinking.simsCompleted}/${thinking.simsTarget} sims${eps}${bk}`;
  } else {
    sec.textContent = thinking.message || "Thinking…";
  }
}

function applyOutcomePill(node, outcome) {
  if (!outcome) {
    node.style.display = "none";
    node.className = "outcome-pill";
    node.textContent = "";
    return;
  }
  node.style.display = "inline-flex";
  node.className = `outcome-pill ${outcome.toLowerCase()}`;
  node.textContent = outcome;
}

function renderGameOverCard(ri) {
  const chip = el("go-winner-chip");
  chip.className = `stone-chip ${ri.winner === BLACK ? "black" : ri.winner === WHITE ? "white" : "draw"}`;
  el("go-headline").textContent = ri.headline;
  el("go-code").textContent = ri.shortCode;
  el("banner-gameover-text").textContent = ri.summary;

  const bOutcome = ri.winner === 0 ? "DRAW" : ri.winner === BLACK ? "WIN" : "LOSS";
  const wOutcome = ri.winner === 0 ? "DRAW" : ri.winner === WHITE ? "WIN" : "LOSS";

  const rowB = el("go-row-black");
  const rowW = el("go-row-white");
  rowB.className = `go-player-row${ri.winner === BLACK ? " winner" : ri.loser === BLACK ? " loser" : ""}`;
  rowW.className = `go-player-row${ri.winner === WHITE ? " winner" : ri.loser === WHITE ? " loser" : ""}`;

  el("go-black-name").textContent = ri.blackName;
  el("go-white-name").textContent = ri.whiteName;

  if (ri.reason === "resign") {
    el("go-black-score").textContent = ri.loser === BLACK ? "Resigned" : "—";
    el("go-white-score").textContent = ri.loser === WHITE ? "Resigned" : "—";
  } else {
    el("go-black-score").textContent = `${ri.blackScore.toFixed(1)} pts`;
    el("go-white-score").textContent = `${ri.whiteScore.toFixed(1)} pts (komi ${ri.komi})`;
  }

  applyOutcomePill(el("go-black-badge"), bOutcome);
  applyOutcomePill(el("go-white-badge"), wOutcome);
}

function renderState(st) {
  const livePly = st.snapshots.length - 1;
  const shownPly = viewPly !== null ? Math.min(viewPly, livePly) : livePly;
  const isReviewing = viewPly !== null && shownPly < livePly;
  const shownSnap = st.snapshots[shownPly];
  const shownBoard = GoBoard.fromSnapshot(shownSnap);
  const shownScore = isReviewing ? shownBoard.computeScoreAndOwnership() : st.score;
  const shownAnalysis = st.analysisHistory[shownPly] || st.latestAnalysis;
  const ri = st.status === "gameover" ? st.resultInfo : null;

  // Turn strip
  const chip = el("turn-stone-chip");
  const primary = el("turn-primary-text");
  const sec = el("turn-secondary");

  if (!isReviewing && ri) {
    chip.className = `stone-chip ${ri.winner === BLACK ? "black" : ri.winner === WHITE ? "white" : "draw"}`;
    primary.textContent =
      ri.winner === 0
        ? "Game Over — Draw (0)"
        : `${ri.winnerColorName} (${ri.winnerName}) Wins — ${ri.shortCode}`;
    sec.textContent =
      ri.reason === "resign"
        ? `${ri.loserColorName} (${ri.loserName}) resigned`
        : `Black ${ri.blackScore.toFixed(1)} · White ${ri.whiteScore.toFixed(1)} (komi ${ri.komi})`;
    el("turn-spinner").style.display = "none";
    el("download-progress-wrap").style.display = "none";
  } else {
    chip.className = `stone-chip ${shownSnap.toPlay === BLACK ? "black" : "white"}`;
    if (isReviewing) {
      primary.textContent = `Reviewing move ${shownPly} / ${livePly}`;
      sec.textContent = shownSnap.toPlay === BLACK ? "Black to play" : "White to play";
      el("turn-spinner").style.display = "none";
      el("download-progress-wrap").style.display = "none";
    } else if (st.status === "idle") {
      primary.textContent = "Loading engines…";
      if (st.thinking) {
        renderThinkingBanner(st.thinking);
      } else {
        sec.textContent = "Preparing board & players…";
        el("turn-spinner").style.display = "inline-block";
        el("download-progress-wrap").style.display = "none";
      }
    } else if (st.status === "thinking") {
      primary.textContent = `${st.activePlayerName} thinking`;
      renderThinkingBanner(st.thinking);
    } else if (st.status === "paused") {
      primary.textContent = `Paused · ${shownSnap.toPlay === BLACK ? "Black" : "White"} to play`;
      sec.textContent = `Move ${shownSnap.moveCount} · ${st.activePlayerName}`;
      el("turn-spinner").style.display = "none";
      el("download-progress-wrap").style.display = "none";
    } else {
      primary.textContent = `${shownSnap.toPlay === BLACK ? "Black" : "White"} to play`;
      if (shownSnap.consecutivePasses === 1) {
        const passer = shownSnap.toPlay === BLACK ? "White" : "Black";
        sec.textContent = `${passer} passed · Play or click Pass to end & score`;
      } else {
        sec.textContent = st.isHumanTurn
          ? `Your turn · Move ${shownSnap.moveCount + 1}`
          : `${st.activePlayerName} · Move ${shownSnap.moveCount + 1}`;
      }
      el("turn-spinner").style.display = "none";
      el("download-progress-wrap").style.display = "none";
    }
  }

  el("cap-black").textContent = String(shownSnap.capturedByBlack || 0);
  el("cap-white").textContent = String(shownSnap.capturedByWhite || 0);

  // Persistent WIN/LOSS/DRAW pills on Match Setup player slots
  if (ri) {
    applyOutcomePill(el("outcome-black"), ri.winner === 0 ? "DRAW" : ri.winner === BLACK ? "WIN" : "LOSS");
    applyOutcomePill(el("outcome-white"), ri.winner === 0 ? "DRAW" : ri.winner === WHITE ? "WIN" : "LOSS");
  } else {
    applyOutcomePill(el("outcome-black"), null);
    applyOutcomePill(el("outcome-white"), null);
  }

  // Review / Game Over / Error banners
  const reviewBanner = el("banner-review");
  reviewBanner.classList.toggle("visible", isReviewing);
  if (isReviewing) {
    el("banner-review-text").textContent = `Viewing historical move ${shownPly} of ${livePly}.`;
  }

  const goBanner = el("banner-gameover");
  goBanner.classList.toggle("visible", !isReviewing && Boolean(ri));
  if (ri) {
    renderGameOverCard(ri);
  }

  const errBanner = el("banner-error");
  errBanner.classList.toggle("visible", Boolean(st.error));
  if (st.error) {
    el("banner-error-text").textContent = st.error;
  }

  // Board & analysis
  boardView.render({
    snapshot: shownSnap,
    analysis: shownAnalysis,
    finalScore: shownScore,
    showMoveNumbers,
    showTopMoves: showTopMoves && (!isReviewing || Boolean(st.analysisHistory[shownPly])),
    showOwnership,
    isGameOver: !isReviewing && st.status === "gameover" && st.resignedBy === null,
    interactive: !isReviewing && st.isHumanTurn,
  });

  analysisView.render({
    analysis: shownAnalysis,
    analysisHistory: st.analysisHistory,
    currentPly: shownPly,
  });

  renderMoveHistory(st, shownPly);

  // Toolbar button states
  const canActHuman = !isReviewing && st.isHumanTurn && st.status !== "gameover";
  el("btn-pass").disabled = !canActHuman;
  el("btn-resign").disabled = isReviewing || st.status === "gameover";
  el("btn-undo").disabled = st.snapshots.length <= 1;

  const isPaused = st.status === "paused";
  const showAiControls = st.isAiVsAi || st.status === "paused" || st.status === "thinking";
  el("btn-pause-resume").style.display = showAiControls && st.status !== "gameover" ? "inline-flex" : "none";
  el("btn-pause-resume").textContent = isPaused ? "Resume" : "Pause";
  el("btn-step").style.display = showAiControls && st.status !== "gameover" ? "inline-flex" : "none";
  el("btn-step").disabled = st.status === "thinking";
}

function wireEvents() {
  el("select-black").addEventListener("change", (ev) => {
    const id = ev.target.value;
    pendingSpecs[BLACK] = { id, config: registry.defaultConfig(id) };
    renderPlayerSelect(BLACK);
  });

  el("select-white").addEventListener("change", (ev) => {
    const id = ev.target.value;
    pendingSpecs[WHITE] = { id, config: registry.defaultConfig(id) };
    renderPlayerSelect(WHITE);
  });

  el("komi-input").addEventListener("change", (ev) => {
    const v = Number(ev.target.value);
    if (Number.isFinite(v)) pendingKomi = v;
  });

  el("btn-swap").addEventListener("click", async () => {
    const tmp = pendingSpecs[BLACK];
    pendingSpecs[BLACK] = pendingSpecs[WHITE];
    pendingSpecs[WHITE] = tmp;
    syncSetupControls();
    await controller.swapPlayers();
  });

  el("btn-start").addEventListener("click", () => startNewGame());
  el("btn-new-game").addEventListener("click", () => startNewGame());
  el("btn-play-again").addEventListener("click", () => startNewGame());
  el("btn-pass").addEventListener("click", () => controller.playHumanMove("pass"));
  el("btn-undo").addEventListener("click", () => {
    viewPly = null;
    controller.undo();
  });
  el("btn-resign").addEventListener("click", () => controller.resignCurrent());

  el("btn-pause-resume").addEventListener("click", () => {
    const st = controller.getState();
    if (st.status === "paused") controller.resume();
    else controller.pause();
  });

  el("btn-step").addEventListener("click", () => controller.stepOnce());
  el("btn-return-live").addEventListener("click", () => setViewPly(null));

  el("btn-export-sgf").addEventListener("click", () => {
    const sgf = controller.exportSgf();
    const blob = new Blob([sgf], { type: "application/x-go-sgf" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mini-alphazero-go-${pendingBoardSize}x${pendingBoardSize}.sgf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  el("chk-numbers").addEventListener("change", (ev) => {
    showMoveNumbers = ev.target.checked;
    renderState(controller.getState());
  });
  el("chk-top").addEventListener("change", (ev) => {
    showTopMoves = ev.target.checked;
    renderState(controller.getState());
  });
  el("chk-ownership").addEventListener("change", (ev) => {
    showOwnership = ev.target.checked;
    renderState(controller.getState());
  });

  // Controller events
  controller.addEventListener("statechange", (ev) => renderState(ev.detail));
  controller.addEventListener("move", (ev) => {
    sound.playClack(ev.detail.captured || 0);
  });
  controller.addEventListener("thinking", (ev) => {
    if (viewPly !== null) return;
    renderThinkingBanner(ev.detail);
    if (ev.detail.topMoves) {
      const st = controller.getState();
      const partial = {
        ...ev.detail,
        sims: ev.detail.simsCompleted,
        showCandidatesOnBoard: true,
      };
      boardView.render({
        snapshot: st.snapshot,
        analysis: partial,
        finalScore: st.score,
        showMoveNumbers,
        showTopMoves,
        showOwnership,
        isGameOver: false,
        interactive: false,
      });
      analysisView.render({
        analysis: partial,
        analysisHistory: st.analysisHistory,
        currentPly: st.snapshots.length - 1,
      });
    }
  });
  controller.addEventListener("error", (ev) => {
    el("banner-error").classList.add("visible");
    el("banner-error-text").textContent = ev.detail.message;
  });
}

// Bootstrap
initThemeAndSound();
renderPresets();
syncSetupControls();
wireEvents();
startNewGame();
