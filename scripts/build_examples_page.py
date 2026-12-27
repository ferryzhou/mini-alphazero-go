"""Build docs/examples.html (GitHub Pages) and local artifact alphazero_examples.html from runs/examples_data.json."""

from __future__ import annotations

import json
import os
import re

DATA_PATH = "runs/examples_data.json"
DOCS_OUT = "docs/examples.html"
ARTIFACT_OUT = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/55663fd2-b04a-4216-afab-04a97df75f76/alphazero_examples.html"

THEME_CSS = """  :root {
    --background: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --foreground: #e6edf3;
    --muted-foreground: #8b949e;
    --code-foreground: #79c0ff;
    --primary: #58a6ff;
    --primary-foreground: #0d1117;
    --accent: #58a6ff;
    --success: #3fb950;
    --warning: #d29922;
    --error: #f85149;
    --chart-1: #58a6ff;
    --chart-2: #3fb950;
    --chart-3: #d29922;
    --chart-4: #f85149;
    --chart-5: #bc8cff;
    --chart-6: #39c5cf;
  }
  :root.light {
    --background: #f6f8fa;
    --card: #ffffff;
    --border: #d0d7de;
    --foreground: #1f2328;
    --muted-foreground: #656d76;
    --code-foreground: #0550ae;
    --primary: #0969da;
    --primary-foreground: #ffffff;
    --accent: #0969da;
    --success: #1a7f37;
    --warning: #9a6700;
    --error: #cf222e;
    --chart-1: #0969da;
    --chart-2: #1a7f37;
    --chart-3: #9a6700;
    --chart-4: #cf222e;
    --chart-5: #8250df;
    --chart-6: #0e7490;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
  }"""

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>mini-alphazero-go — Concrete End-to-End Examples</title>
<script src="__TAILWIND_URL__"></script>
<style>
__THEME_CSS__
  .tab-btn.active {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }
  .board-wood {
    background: #d8ae5e;
    border-color: #8c6626;
  }
  .step-card {
    transition: border-color 0.2s ease, opacity 0.2s ease;
  }
  .step-card.step-active {
    border-color: var(--primary);
  }
  .step-dim {
    opacity: 0.42;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .fade-in { animation: fadeIn 0.22s ease-out; }
</style>
__THEME_INIT__
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
<div class="max-w-6xl mx-auto px-4 py-5 space-y-5">

  <!-- Header -->
  <header class="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3 pb-4 border-b border-[var(--border)]">
    <div>
      <div class="flex items-center gap-2 flex-wrap">
        <h1 class="text-2xl font-bold tracking-tight">End-to-End Walkthrough Examples</h1>
        <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[var(--card)] border border-[var(--border)] text-[var(--success)]">100% Real Checkpoint Numbers</span>
      </div>
      <p class="text-sm text-[var(--muted-foreground)] mt-1">
        Every tensor, logit, MCTS visit, pruning adjustment, Tromp-Taylor score, D4 rotation, and AdamW gradient step traced directly from your trained models.
      </p>
    </div>
    <div class="flex items-center gap-2 flex-wrap text-xs">__NAV_LINKS__</div>
  </header>

  <!-- Example Selector & Step Controls -->
  <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
    <nav class="flex gap-2 overflow-x-auto pb-1 whitespace-nowrap">
      <button data-ex="ex1" class="tab-btn active px-3.5 py-2 rounded-lg text-xs font-semibold border border-[var(--border)] bg-[var(--card)] cursor-pointer">1. 5×5 Move Decision</button>
      <button data-ex="ex2" class="tab-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[var(--border)] bg-[var(--card)] cursor-pointer">2. Full Training Sample</button>
      <button data-ex="ex3" class="tab-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[var(--border)] bg-[var(--card)] cursor-pointer">3. 7×7 vs GNU Go L10</button>
    </nav>
    <div class="flex items-center gap-2 flex-wrap text-xs">
      <button id="btn-mode" class="px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--card)] font-semibold cursor-pointer">Mode: Show All Steps</button>
      <div id="step-nav" class="hidden flex items-center gap-1.5">
        <button id="btn-step-prev" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--card)] font-semibold cursor-pointer">← Prev</button>
        <span id="step-indicator" class="font-mono px-2 text-[var(--muted-foreground)]">Step 1/5</span>
        <button id="btn-step-next" class="px-2.5 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold cursor-pointer">Next →</button>
      </div>
    </div>
  </div>

  <!-- Main Content -->
  <div id="example-container" class="space-y-4"></div>

</div>

<script>
const EX = __DATA_JSON__;
const COLS = "ABCDEFGHJKLMNOPQRST";
const GH = "https://github.com/ferryzhou/mini-alphazero-go/blob/main/";
const gl = (path, label, lines) => `<a href="${GH}${path}${lines ? "#" + lines : ""}" target="_blank" rel="noopener" class="font-mono text-[var(--code-foreground)] underline decoration-dotted hover:decoration-solid">${label} ↗</a>`;
const coordOf = (a, n) => (a < 0 || a >= n * n) ? "pass" : COLS[a % n] + (Math.floor(a / n) + 1);
const fmtSigned = (v, d = 3) => (v >= 0 ? "+" : "") + Number(v).toFixed(d);

let activeEx = "ex1";
let stepMode = false;
let curStep = 0;

// Sub-state
let ex1Plane = 0;
let ex1SimIdx = 0;
let ex2GameIdx = 5;
let ex2Timer = null;

const PLANE_NAMES = [
  "0: Self stones","1: Opp stones","2: Empty",
  "3: Self 1 lib","4: Self 2 libs","5: Self 3+ libs",
  "6: Opp 1 lib","7: Opp 2 libs","8: Opp 3+ libs",
  "9: Simple ko","10: Last move 1","11: Last move 2",
  "12: Last move 3","13: Last move 4","14: Prev=PASS",
  "15: To play=B","16: Legal mask"
];

function drawBoardSVG(n, grid, opts = {}) {
  const W = opts.size || 260, pad = opts.pad || 26;
  const step = (W - 2 * pad) / (n - 1);
  const cx = c => pad + c * step;
  const cy = r => W - pad - r * step;
  const sr = step * 0.42;
  let out = "";
  for (let i = 0; i < n; i++) {
    out += `<line x1="${cx(0)}" y1="${cy(i)}" x2="${cx(n-1)}" y2="${cy(i)}" stroke="#5c4220" stroke-width="1.2"/>`;
    out += `<line x1="${cx(i)}" y1="${cy(0)}" x2="${cx(i)}" y2="${cy(n-1)}" stroke="#5c4220" stroke-width="1.2"/>`;
    out += `<text x="${cx(i)}" y="${W-7}" font-size="12" fill="#463116" text-anchor="middle" font-weight="600">${COLS[i]}</text>`;
    out += `<text x="11" y="${cy(i)+4}" font-size="12" fill="#463116" text-anchor="middle" font-weight="600">${i+1}</text>`;
  }
  const stars = n === 5 ? [[2,2]] : [[2,2],[2,4],[4,2],[4,4],[3,3]];
  stars.forEach(([r, c]) => { out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="2.8" fill="#4a3519"/>`; });

  // Ownership overlay (under stones)
  if (opts.own) {
    const hs = step * 0.44;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const v = opts.own[r][c];
      if (Math.abs(v) < 0.08) continue;
      const a = Math.min(0.75, 0.18 + Math.abs(v) * 0.55);
      const fill = v > 0 ? `rgba(15,23,42,${a.toFixed(2)})` : `rgba(255,255,255,${a.toFixed(2)})`;
      out += `<rect x="${cx(c)-hs}" y="${cy(r)-hs}" width="${hs*2}" height="${hs*2}" rx="3" fill="${fill}" stroke="rgba(0,0,0,0.12)" stroke-width="0.6"/>`;
    }
  }
  // Binary plane highlight
  if (opts.plane) {
    const hs = step * 0.42;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      if (opts.plane[r][c] > 0) {
        out += `<rect x="${cx(c)-hs}" y="${cy(r)-hs}" width="${hs*2}" height="${hs*2}" rx="6" fill="rgba(59,130,246,0.38)" stroke="rgba(29,78,216,0.95)" stroke-width="2"/>`;
      }
    }
  }
  // Stones
  if (grid) {
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const s = grid[r][c];
      if (!s) continue;
      out += s === 1
        ? `<circle cx="${cx(c)}" cy="${cy(r)}" r="${sr}" fill="#111827" stroke="#000"/>`
        : `<circle cx="${cx(c)}" cy="${cy(r)}" r="${sr}" fill="#f8fafc" stroke="#64748b"/>`;
    }
  }
  // Numbered last moves
  if (opts.last4) {
    opts.last4.forEach((act, idx) => {
      if (act < 0 || act >= n*n) return;
      const r = Math.floor(act / n), c = act % n;
      const stone = grid ? grid[r][c] : 0;
      const txtCol = stone === 1 ? "#f8fafc" : "#111827";
      out += `<text x="${cx(c)}" y="${cy(r)+4}" font-size="12" font-weight="700" fill="${txtCol}" text-anchor="middle">${idx === 0 ? "★" : (idx + 1)}</text>`;
    });
  }
  // Highlighted candidate circles: [{action, text, color}]
  if (opts.markers) {
    opts.markers.forEach(mk => {
      if (mk.action < 0 || mk.action >= n*n) return;
      const r = Math.floor(mk.action / n), c = mk.action % n;
      out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="${sr*0.72}" fill="${mk.color}" stroke="#fff" stroke-width="1.5"/>`;
      if (mk.text) out += `<text x="${cx(c)}" y="${cy(r)+4}" font-size="12" font-weight="700" fill="#0b1020" text-anchor="middle">${mk.text}</text>`;
    });
  }
  return `<div class="rounded-xl p-2 border-2 board-wood"><svg viewBox="0 0 ${W} ${W}" class="w-full h-auto">${out}</svg></div>`;
}

function ownershipGridHTML(own, flipLabel) {
  const n = own.length;
  let cells = "";
  for (let r = n - 1; r >= 0; r--) for (let c = 0; c < n; c++) {
    const v = own[r][c];
    const bg = v > 0.08 ? `rgba(88,166,255,${(0.18 + Math.min(1,v)*0.62).toFixed(2)})`
             : v < -0.08 ? `rgba(248,81,73,${(0.18 + Math.min(1,-v)*0.62).toFixed(2)})`
             : "var(--card)";
    cells += `<div class="aspect-square rounded border border-[var(--border)] flex items-center justify-center font-mono text-xs font-semibold" style="background:${bg}">${v === 0 ? "0" : (v > 0 ? "+" : "") + (Number.isInteger(v) ? v : v.toFixed(1))}</div>`;
  }
  return `<div class="space-y-1.5">
    <div class="grid gap-1" style="grid-template-columns:repeat(${n},minmax(0,1fr))">${cells}</div>
    ${flipLabel ? `<div class="text-xs text-[var(--muted-foreground)]">${flipLabel}</div>` : ""}
  </div>`;
}

function wrapStep(idx, num, title, srcHtml, bodyHtml) {
  if (stepMode && idx > curStep) return "";
  const isCur = stepMode && idx === curStep;
  return `<section class="step-card bg-[var(--card)] border ${isCur ? "step-active" : "border-[var(--border)]"} rounded-xl p-4 sm:p-5 space-y-3 fade-in">
    <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
      <div class="flex items-center gap-2.5">
        <span class="w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] shrink-0">${num}</span>
        <h3 class="text-sm sm:text-base font-bold">${title}</h3>
      </div>
      <div class="text-xs">${srcHtml}</div>
    </div>
    ${bodyHtml}
  </section>`;
}

function replayMovesToGrid(n, moves, count) {
  let grid = Array.from({length: n}, () => Array(n).fill(0));
  const nbs = (r, c) => [[r-1,c],[r+1,c],[r,c-1],[r,c+1]].filter(([nr,nc])=>nr>=0&&nr<n&&nc>=0&&nc<n);
  const glf = (gr, r, c) => {
    const col = gr[r][c], seen = new Set([r*n+c]), st = [[r,c]], grp = [];
    let lib = false;
    while (st.length) {
      const [cr, cc] = st.pop(); grp.push([cr,cc]);
      for (const [nr, nc] of nbs(cr, cc)) {
        if (gr[nr][nc] === 0) lib = true;
        else if (gr[nr][nc] === col && !seen.has(nr*n+nc)) { seen.add(nr*n+nc); st.push([nr,nc]); }
      }
    }
    return { grp, lib };
  };
  for (let i = 0; i < Math.min(count, moves.length); i++) {
    const mv = moves[i];
    if (mv.action < n*n) {
      const r = Math.floor(mv.action / n), c = mv.action % n;
      const col = mv.color === "B" ? 1 : 2, opp = 3 - col;
      grid[r][c] = col;
      for (const [nr, nc] of nbs(r, c)) if (grid[nr][nc] === opp) {
        const { grp, lib } = glf(grid, nr, nc);
        if (!lib) grp.forEach(([gr, gc]) => { grid[gr][gc] = 0; });
      }
    }
  }
  return grid;
}

// ================= EXAMPLE 1: 5x5 END-TO-END INFERENCE =================
function renderEx1() {
  const e = EX.ex1;
  const maxStep = 4;
  updateStepNav(maxStep);
  const sim = e.sim_trace[ex1SimIdx];

  const planeGrid = e.features[ex1Plane];
  let hm = "";
  for (let r = 4; r >= 0; r--) for (let c = 0; c < 5; c++) {
    const v = planeGrid[r][c];
    hm += `<div class="w-9 h-9 rounded-md border flex items-center justify-center font-mono text-xs font-bold ${v ? "bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]" : "bg-[var(--background)] text-[var(--muted-foreground)] border-[var(--border)]"}">${v}</div>`;
  }

  const s1 = wrapStep(0, 1, "Initial Board State (Move 7, Black to Play)", gl("cpp/go_board.hpp", "GoBoard", "L90"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
      <div class="md:col-span-4 max-w-[260px] mx-auto w-full">${drawBoardSVG(5, e.grid, { last4: e.last_4 })}</div>
      <div class="md:col-span-8 space-y-2.5 text-xs">
        <p class="text-[var(--muted-foreground)]">This is the exact position reached after 6 moves of your real game <b>5×5: AlphaZero vs GNU Go L10 (B+2.5)</b>.</p>
        <div class="flex flex-wrap gap-1.5">
          ${e.prefix_moves.map((m, i) => `<span class="px-2 py-1 rounded-lg bg-[var(--background)] border border-[var(--border)] font-mono">${i+1}. ${m.color}:${m.coord}</span>`).join("")}
        </div>
        <div class="grid grid-cols-2 sm:grid-cols-3 gap-2">
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">To play</div><div class="font-bold mt-0.5">Black (●)</div></div>
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Legal actions</div><div class="font-bold font-mono mt-0.5">${e.legal_count} / 26</div></div>
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Komi</div><div class="font-bold font-mono mt-0.5">${e.komi}</div></div>
        </div>
      </div>
    </div>`
  );

  const s2 = wrapStep(1, 2, "Extract 17-Plane Input Tensor (17 × 5 × 5)", gl("cpp/go_board.hpp", "extract_features", "L474"),
    `<div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
      <div class="lg:col-span-6 grid grid-cols-2 sm:grid-cols-3 gap-1.5">
        ${PLANE_NAMES.map((nm, i) => {
          const sum = e.features[i].flat().reduce((a, b) => a + b, 0);
          return `<button data-ex1-p="${i}" class="px-2 py-1.5 rounded-lg border text-xs flex justify-between items-center cursor-pointer ${i===ex1Plane ? "border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold" : "border-[var(--border)] bg-[var(--background)]"}"><span class="truncate">${nm}</span><span class="font-mono ml-1">${sum}</span></button>`;
        }).join("")}
      </div>
      <div class="lg:col-span-3 max-w-[210px] mx-auto w-full">${drawBoardSVG(5, e.grid, { size: 220, pad: 24, plane: planeGrid })}</div>
      <div class="lg:col-span-3 flex flex-col items-center gap-2">
        <div class="grid grid-cols-5 gap-1">${hm}</div>
        <div class="text-xs text-[var(--muted-foreground)] font-mono">Plane ${ex1Plane} raw 0/1 values</div>
      </div>
    </div>`
  );

  const s3 = wrapStep(2, 3, "Real AlphaZeroNet.forward() Outputs (runs/exp_5x5_katago/final.pt)", gl("azgo/model.py", "AlphaZeroNet.forward", "L130-L156"),
    `<div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div class="lg:col-span-5 space-y-2 text-xs">
        <div class="font-semibold">Policy Head — Top-6 Legal Moves (after masked softmax)</div>
        ${e.top_raw_priors.map((r, i) => `
          <div class="space-y-0.5">
            <div class="flex justify-between font-mono">
              <span><b>#${i+1} ${r.coord}</b> <span class="text-[var(--muted-foreground)]">(logit ${fmtSigned(r.logit, 2)})</span></span>
              <span><b>${(r.prob*100).toFixed(1)}%</b></span>
            </div>
            <div class="h-2.5 rounded-full bg-[var(--background)] border border-[var(--border)] overflow-hidden">
              <div class="h-full" style="width:${(r.prob*100).toFixed(1)}%;background:var(--chart-1)"></div>
            </div>
          </div>`).join("")}
        <div class="pt-1 text-[var(--muted-foreground)]">
          PASS logit: <code class="font-mono">${fmtSigned(e.pass_logit, 2)}</code> → prior <code class="font-mono">${(e.pass_prior*100).toFixed(2)}%</code> ·
          ${e.illegal_actions.length} occupied/illegal squares masked to <code class="font-mono">0.0</code>.
        </div>
      </div>
      <div class="lg:col-span-3 space-y-2.5 text-xs">
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3">
          <div class="text-[var(--muted-foreground)]">Value Head (tanh)</div>
          <div class="text-2xl font-bold font-mono mt-0.5" style="color:var(--success)">${fmtSigned(e.raw_value, 4)}</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">≈ ${((e.raw_value*0.5+0.5)*100).toFixed(1)}% win est. for Black</div>
        </div>
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3">
          <div class="text-[var(--muted-foreground)]">Score Head (linear / 25)</div>
          <div class="text-xl font-bold font-mono mt-0.5" style="color:var(--chart-3)">${fmtSigned(e.raw_score_norm, 4)}</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">≈ <b>${fmtSigned(e.raw_score_pts, 1)} pts</b> margin</div>
        </div>
      </div>
      <div class="lg:col-span-4 space-y-2 text-xs">
        <div class="font-semibold">Ownership Head (5×5, +1 = Black mine)</div>
        ${ownershipGridHTML(e.raw_ownership, "Predicted end-of-game territory from move 7 (blue = Black, red = White).")}
      </div>
    </div>`
  );

  const s4 = wrapStep(3, 4, "Step-by-Step MCTS Trace (First 6 Real Sims → 128-Sim Final Tree)", gl("cpp/mcts.hpp", "select_edge & backup", "L126-L283"),
    `<div class="space-y-4 text-xs">
      <div class="flex flex-wrap items-center justify-between gap-2 bg-[var(--background)] border border-[var(--border)] rounded-lg p-3">
        <div class="flex items-center gap-1.5 flex-wrap">
          <span class="font-semibold mr-1">Inspect real sim:</span>
          ${e.sim_trace.map((st, i) => `<button data-ex1-sim="${i}" class="px-2.5 py-1 rounded border font-mono cursor-pointer ${i===ex1SimIdx ? "border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)] font-bold" : "border-[var(--border)] bg-[var(--card)]"}">#${st.sim}</button>`).join("")}
        </div>
        <span class="font-mono text-[var(--muted-foreground)]">Path: <b class="text-[var(--foreground)]">root${sim.path_coords.length ? " → " + sim.path_coords.join(" → ") : " (expand root)"}</b></span>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3 space-y-2">
          <div class="font-bold" style="color:var(--chart-1)">Selection (max Q + U)</div>
          ${sim.select_steps.length ? sim.select_steps.map(ss => `
            <div class="space-y-1">
              <div class="font-mono">Depth ${ss.depth} (${ss.to_play}): picked <b>${ss.picked}</b> (fpu=${ss.fpu_q}, c_puct=${ss.cpuct})</div>
              <div class="grid grid-cols-3 gap-1 font-mono text-[var(--muted-foreground)]">
                ${ss.top3.map(c => `<div class="p-1.5 rounded bg-[var(--card)] border ${c.coord===ss.picked ? "border-[var(--primary)] text-[var(--foreground)]" : "border-[var(--border)]"}">${c.coord}: P=${c.P} N=${c.N}<br>Q=${c.Q} U=${c.U}</div>`).join("")}
              </div>
            </div>`).join("") : `<div class="text-[var(--muted-foreground)]">Root isn't expanded yet — evaluate root first to create legal edges &amp; priors!</div>`}
        </div>
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3 space-y-2">
          <div class="font-bold" style="color:var(--chart-2)">Leaf Eval (${sim.ev_kind}) &amp; Sign-Flip Backup</div>
          <div class="font-mono">Leaf (${sim.leaf_to_play} to play): <b>v = ${fmtSigned(sim.leaf_v, 4)}</b></div>
          ${sim.backups.length ? sim.backups.map(b => `
            <div class="p-2 rounded bg-[var(--card)] border border-[var(--border)] font-mono">
              edge <b>${b.edge_coord}</b> (${b.parent_to_play}): flip <span style="color:var(--chart-4)">${fmtSigned(b.v_in, 3)}</span> → <span style="color:var(--success)"><b>${fmtSigned(b.v_flipped, 3)}</b></span> · N=${b.new_N} · Q=${fmtSigned(b.new_Q, 3)}
            </div>`).join("") : `<div class="text-[var(--muted-foreground)]">Root expanded with nn_value = ${fmtSigned(sim.leaf_v, 4)} (no parent edge to back up).</div>`}
        </div>
      </div>

      <div class="pt-1 overflow-x-auto">
        <div class="font-semibold mb-1.5">After all ${e.mcts_total_sims} simulations (C++ SingleSearch root table):</div>
        <table class="w-full text-left border-collapse font-mono">
          <thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
            <th class="py-1.5 pr-3">Move</th><th class="py-1.5 pr-3">Raw Prior P</th><th class="py-1.5 pr-3">Visits N</th><th class="py-1.5 pr-3">Share π</th><th class="py-1.5">Mean Q (Black)</th>
          </tr></thead>
          <tbody>${e.mcts_top.map((r, i) => `<tr class="border-b border-[var(--border)] ${i===0 ? "font-bold text-[var(--success)]" : ""}">
            <td class="py-1.5 pr-3">${r.coord}${i===0 ? " ★" : ""}</td>
            <td class="py-1.5 pr-3">${(r.prior*100).toFixed(1)}%</td>
            <td class="py-1.5 pr-3">${r.visits}</td>
            <td class="py-1.5 pr-3">${(r.pi*100).toFixed(1)}%</td>
            <td class="py-1.5">${fmtSigned(r.q, 3)}</td>
          </tr>`).join("")}</tbody>
        </table>
      </div>
    </div>`
  );

  const afterGrid = replayMovesToGrid(5, [...e.prefix_moves, { color: "B", action: e.chosen_action }], 7);
  const s5 = wrapStep(4, 5, `Final Committed Move: Black plays ${e.chosen_coord}`, gl("azgo/engine.py", "MCTSPlayer.select_move"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
      <div class="md:col-span-4 max-w-[260px] mx-auto w-full">${drawBoardSVG(5, afterGrid, { markers: [{ action: e.chosen_action, color: "rgba(63,185,80,0.88)", text: "★" }] })}</div>
      <div class="md:col-span-8 space-y-2 text-xs text-[var(--muted-foreground)]">
        <div class="text-sm font-bold text-[var(--foreground)]">Most-visited move chosen: <span class="font-mono" style="color:var(--success)">${e.chosen_coord}</span> (${e.mcts_top[0].visits} / ${e.mcts_total_sims} visits)</div>
        <p>Raw network value was <code class="font-mono">${fmtSigned(e.raw_value, 3)}</code>; after 128-sim lookahead, MCTS root Q settled at <code class="font-mono">${fmtSigned(e.mcts_root_value, 3)}</code>.</p>
        <p>The C++ engine now calls <code class="font-mono">board.play(${e.chosen_action})</code>, flips <code class="font-mono">to_play</code> to <b>White</b>, updates liberty &amp; ko planes, and begins the next turn from White's perspective.</p>
      </div>
    </div>`
  );

  return `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
      <h2 class="text-lg font-bold">${e.title}</h2>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">${e.subtitle}</p>
    </div>
    ${s1}${s2}${s3}${s4}${s5}`;
}

// ================= EXAMPLE 2: FULL TRAINING SAMPLE LIFECYCLE =================
function renderEx2() {
  const e = EX.ex2;
  const maxStep = 4;
  updateStepNav(maxStep);
  const gNow = replayMovesToGrid(5, e.game_moves, ex2GameIdx);
  const lm = ex2GameIdx > 0 ? e.game_moves[ex2GameIdx - 1] : null;
  const augGrid = Array.from({length: 5}, (_, r) => Array.from({length: 5}, (_, c) =>
    e.d4_aug_self[r][c] ? 1 : (e.d4_aug_opp[r][c] ? 2 : 0)
  ));

  const s1 = wrapStep(0, 1, `Stage A · Full-Cap Move #${e.sample_move_num} (${e.sample_to_play}) & Policy Target Pruning`, gl("cpp/mcts.hpp", "commit_move & get_policy_target", "L286"),
    `<div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start text-xs">
      <div class="lg:col-span-4 max-w-[250px] mx-auto w-full">${drawBoardSVG(5, e.sample_grid, { markers: [{ action: e.d4_orig_peak.action, color: "rgba(63,185,80,0.85)", text: "π" }] })}</div>
      <div class="lg:col-span-8 space-y-2.5 overflow-x-auto">
        <p class="text-[var(--muted-foreground)]">Playout-cap coin flip landed <b>Full Cap</b> → run 128 sims with Dirichlet noise &amp; forced playouts. KataGo pruning strips forced exploratory visits (total L1 shift = <code class="font-mono font-bold text-[var(--foreground)]">${e.prune_diff_l1}</code>):</p>
        <table class="w-full text-left border-collapse font-mono">
          <thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
            <th class="py-1 pr-2">Move</th><th class="py-1 pr-2">P</th><th class="py-1 pr-2">Raw N</th><th class="py-1 pr-2">n_forced</th><th class="py-1 pr-2">Q</th><th class="py-1 pr-2">Raw π</th><th class="py-1">Pruned π</th>
          </tr></thead>
          <tbody>${e.prune_rows.map((r, i) => `<tr class="border-b border-[var(--border)] ${i===0 ? "font-bold text-[var(--success)]" : ""}">
            <td class="py-1 pr-2">${r.coord}</td>
            <td class="py-1 pr-2">${(r.prior*100).toFixed(1)}%</td>
            <td class="py-1 pr-2">${r.raw_visits}</td>
            <td class="py-1 pr-2">${r.n_forced}</td>
            <td class="py-1 pr-2">${fmtSigned(r.q, 2)}</td>
            <td class="py-1 pr-2 text-[var(--muted-foreground)]">${(r.pi_raw*100).toFixed(1)}%</td>
            <td class="py-1"><b>${(r.pi_pruned*100).toFixed(1)}%</b></td>
          </tr>`).join("")}</tbody>
        </table>
        <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)] font-mono text-[var(--muted-foreground)]">
          Saved PendingSample: { features: (17,5,5), policy: π_pruned, player_color: "${e.sample_to_play}", <span style="color:var(--warning)">value: ?, ownership: ?, score: ?</span> }
        </div>
      </div>
    </div>`
  );

  const s2 = wrapStep(1, 2, `Finish the Real Game (${e.game_moves.length} moves → ${e.winner}+${Math.abs(e.score_diff_black).toFixed(1)})`, gl("cpp/mcts.hpp", "finalize_game", "L682-L712"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-center text-xs">
      <div class="md:col-span-4 space-y-2 max-w-[250px] mx-auto w-full">
        ${drawBoardSVG(5, gNow, { markers: lm && lm.action < 25 ? [{ action: lm.action, color: "rgba(210,153,34,0.8)", text: String(ex2GameIdx) }] : [] })}
        <div class="flex items-center gap-1.5">
          <button id="ex2-play" class="px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold cursor-pointer">Play</button>
          <input id="ex2-slider" type="range" min="0" max="${e.game_moves.length}" value="${ex2GameIdx}" class="flex-1 accent-[var(--primary)]" />
          <span class="font-mono w-12 text-right">${ex2GameIdx}/${e.game_moves.length}</span>
        </div>
      </div>
      <div class="md:col-span-8 space-y-2.5">
        <p class="text-[var(--muted-foreground)]">Play continues with fast/full caps until <b>two consecutive passes</b> end the game. Scrub the slider to watch all ${e.game_moves.length} moves:</p>
        <div class="flex flex-wrap gap-1 font-mono">
          ${e.game_moves.map((m, i) => `<button data-ex2-mv="${i+1}" class="px-1.5 py-0.5 rounded border cursor-pointer ${i+1===e.sample_move_num ? "border-[var(--success)] font-bold" : (i+1===ex2GameIdx ? "border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)]" : "border-[var(--border)] bg-[var(--background)]")}">${i+1}:${m.color}${m.coord}${i+1===e.sample_move_num ? "★" : ""}</button>`).join("")}
        </div>
        <div class="text-[var(--muted-foreground)]">★ = Move #${e.sample_move_num} where our <code class="font-mono">PendingSample</code> was saved.</div>
      </div>
    </div>`
  );

  const s3 = wrapStep(2, 3, "Stage B · Exact Tromp-Taylor Scoring Stamps All Outcome Labels", gl("cpp/go_board.hpp", "compute_score_and_ownership", "L381"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-start text-xs">
      <div class="md:col-span-4 space-y-1.5">
        <div class="font-semibold">Final Board + Ownership (Black=+1)</div>
        ${drawBoardSVG(5, e.final_grid, { own: e.own_black })}
      </div>
      <div class="md:col-span-4 space-y-2">
        <div class="font-semibold">Exact Score Calculation</div>
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3 font-mono space-y-1">
          <div>Black area: <b>${e.black_area.toFixed(1)}</b></div>
          <div>White area: <b>${e.white_area_no_komi.toFixed(1)}</b> + komi ${e.komi} = <b>${e.white_score.toFixed(1)}</b></div>
          <div class="pt-1 border-t border-[var(--border)]">Diff (B−W): <b>${fmtSigned(e.score_diff_black, 1)}</b> → Winner: <b style="color:var(--success)">${e.winner === "B" ? "Black" : "White"}</b></div>
        </div>
        <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3 font-mono space-y-1">
          <div class="text-[var(--muted-foreground)]">Stamped onto Move #${e.sample_move_num} (${e.sample_to_play}):</div>
          <div>value = <b style="color:var(--success)">${fmtSigned(e.target_value, 1)}</b></div>
          <div>score = <b style="color:var(--chart-3)">${fmtSigned(e.target_score, 4)}</b> (${fmtSigned(e.score_diff_black, 1)} / 25)</div>
        </div>
      </div>
      <div class="md:col-span-4 space-y-1.5">
        <div class="font-semibold">target_ownership (${e.sample_to_play} perspective)</div>
        ${ownershipGridHTML(e.target_ownership, e.sample_to_play === "B" ? "Black to move → same sign as own_black." : "White to move → sign-flipped (× −1)!")}
      </div>
    </div>`
  );

  const s4 = wrapStep(3, 4, `Stage C · Random D4 Symmetry (sym=${e.d4_sym}: ${e.d4_name})`, gl("azgo/symmetry.py", "apply_symmetry"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-center text-xs">
      <div class="md:col-span-3 max-w-[210px] mx-auto w-full text-center space-y-1">
        <div class="font-semibold">Before (Original)</div>
        ${drawBoardSVG(5, e.sample_grid, { size: 220, pad: 24, markers: [{ action: e.d4_orig_peak.action, color: "rgba(63,185,80,0.85)", text: "π" }] })}
        <div class="font-mono text-[var(--muted-foreground)]">π peak: <b>${e.d4_orig_peak.coord}</b></div>
      </div>
      <div class="md:col-span-2 text-center font-mono font-bold text-sm" style="color:var(--chart-5)">
        FlipH +<br>Rot 90°<br>→
      </div>
      <div class="md:col-span-3 max-w-[210px] mx-auto w-full text-center space-y-1">
        <div class="font-semibold">After (Augmented)</div>
        ${drawBoardSVG(5, augGrid, { size: 220, pad: 24, markers: [{ action: e.d4_aug_peak.action, color: "rgba(63,185,80,0.85)", text: "π" }] })}
        <div class="font-mono text-[var(--muted-foreground)]">π peak: <b>${e.d4_aug_peak.coord}</b></div>
      </div>
      <div class="md:col-span-4 space-y-2">
        <div class="font-semibold">Augmented target_ownership</div>
        ${ownershipGridHTML(e.d4_aug_own, `PASS prob (${(e.d4_pass_prob*100).toFixed(2)}%) at index 25, value (${fmtSigned(e.target_value,1)}), and score (${fmtSigned(e.target_score,3)}) stay invariant!`)}
      </div>
    </div>`
  );

  const l0 = e.loss_before, l1 = e.loss_after;
  const rows = [
    ["Total Loss (weighted)", l0.loss_total, l1.loss_total, "var(--foreground)"],
    ["Policy CE (×1.0)", l0.loss_policy, l1.loss_policy, "var(--chart-1)"],
    ["Value MSE (×1.5)", l0.loss_value, l1.loss_value, "var(--chart-4)"],
    ["Ownership MSE (×1.5)", l0.loss_ownership, l1.loss_ownership, "var(--chart-2)"],
    ["Score SmoothL1 (×0.5)", l0.loss_score, l1.loss_score, "var(--chart-3)"]
  ];
  const s5 = wrapStep(4, 5, "Stage D · Multi-Task Loss & 1 Real AdamW Gradient Step (lr=2e-4)", gl("azgo/train.py", "compute_loss", "L22-L55"),
    `<div class="grid grid-cols-1 lg:grid-cols-12 gap-4 text-xs">
      <div class="lg:col-span-7 overflow-x-auto">
        <table class="w-full text-left border-collapse font-mono">
          <thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
            <th class="py-1.5 pr-3">Term</th><th class="py-1.5 pr-3">Before</th><th class="py-1.5 pr-3">After 1 Step</th><th class="py-1.5">Δ</th>
          </tr></thead>
          <tbody>${rows.map(([nm, b, a, col]) => `<tr class="border-b border-[var(--border)]">
            <td class="py-1.5 pr-3 font-semibold" style="color:${col}">${nm}</td>
            <td class="py-1.5 pr-3">${b.toFixed(4)}</td>
            <td class="py-1.5 pr-3"><b>${a.toFixed(4)}</b></td>
            <td class="py-1.5" style="color:var(--success)"><b>${(a-b).toFixed(4)}</b></td>
          </tr>`).join("")}</tbody>
        </table>
        <div class="mt-2 text-[var(--muted-foreground)]">Raw grad norm <code class="font-mono">||∇|| = ${e.grad_norm}</code> (clipped to <code class="font-mono">2.0</code> before AdamW step).</div>
      </div>
      <div class="lg:col-span-5 rounded-xl bg-[var(--background)] border border-[var(--border)] p-3.5 space-y-2 font-mono">
        <div class="font-sans font-bold text-sm">Predictions Moving Toward Labels</div>
        <div>π peak (${e.d4_aug_peak.coord}): ${(e.pred_before.peak_prob*100).toFixed(1)}% → <b style="color:var(--success)">${(e.pred_after.peak_prob*100).toFixed(1)}%</b> <span class="text-[var(--muted-foreground)]">(tgt ${(e.d4_aug_pi[e.d4_aug_peak.action]*100).toFixed(1)}%)</span></div>
        <div>value: ${fmtSigned(e.pred_before.value, 3)} → <b style="color:var(--success)">${fmtSigned(e.pred_after.value, 3)}</b> <span class="text-[var(--muted-foreground)]">(tgt ${fmtSigned(e.target_value, 1)})</span></div>
        <div>score: ${fmtSigned(e.pred_before.score, 4)} → <b style="color:var(--success)">${fmtSigned(e.pred_after.score, 4)}</b> <span class="text-[var(--muted-foreground)]">(tgt ${fmtSigned(e.target_score, 4)})</span></div>
      </div>
    </div>`
  );

  return `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
      <h2 class="text-lg font-bold">${e.title}</h2>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">${e.subtitle}</p>
    </div>
    ${s1}${s2}${s3}${s4}${s5}`;
}

// ================= EXAMPLE 3: 7x7 PIVOT vs GNU GO L10 =================
function renderEx3() {
  const e = EX.ex3;
  const maxStep = 3;
  updateStepNav(maxStep);

  const s1 = wrapStep(0, 1, `Move ${e.move_num} Board Position vs GNU Go L10 (White to Play)`, gl("runs/exp_7x7_katago/eval_results.json", "eval_results.json"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-center text-xs">
      <div class="md:col-span-5 max-w-[300px] mx-auto w-full">${drawBoardSVG(7, e.grid, { size: 320, pad: 28, last4: e.last_4 })}</div>
      <div class="md:col-span-7 space-y-2.5">
        <p class="text-[var(--muted-foreground)]">Right after GNU Go L10 played <b>${e.prev_move.color}:${e.prev_move.coord}</b> (★), the game is razor-close (Black winrate ≈ 50.6%). Let's see how our 9.5-minute 7×7 model reads this fight.</p>
        <div class="grid grid-cols-2 sm:grid-cols-3 gap-2">
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Raw NN Winrate (B)</div><div class="font-bold font-mono mt-0.5">${(e.raw_wr_black*100).toFixed(1)}%</div></div>
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Post-MCTS (B)</div><div class="font-bold font-mono mt-0.5" style="color:var(--success)">${(e.mcts_wr_black*100).toFixed(1)}%</div></div>
          <div class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Final Result</div><div class="font-bold font-mono mt-0.5" style="color:var(--success)">${e.result}</div></div>
        </div>
      </div>
    </div>`
  );

  const s2 = wrapStep(1, 2, "MCTS Lookahead Overrides Raw NN Intuition (B5 → A5!)", gl("cpp/mcts.hpp", "MCTSTree::select_edge", "L126"),
    `<div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center text-xs">
      <div class="lg:col-span-4 max-w-[260px] mx-auto w-full">
        ${drawBoardSVG(7, e.grid, { size: 300, pad: 28, markers: [
          { action: e.mcts_top[0].action, color: "rgba(63,185,80,0.9)", text: "A5" },
          { action: e.raw_top[0].action, color: "rgba(88,166,255,0.85)", text: "B5" }
        ] })}
      </div>
      <div class="lg:col-span-4 space-y-1.5">
        <div class="font-bold" style="color:var(--chart-1)">Raw AlphaZeroNet Prior P (0 sims)</div>
        ${e.raw_top.slice(0,5).map((r, i) => `
          <div class="flex items-center gap-2 font-mono">
            <span class="w-10 font-bold">${r.coord}</span>
            <div class="flex-1 h-2.5 rounded-full bg-[var(--background)] border border-[var(--border)] overflow-hidden"><div class="h-full" style="width:${(r.prob*100).toFixed(1)}%;background:var(--chart-1)"></div></div>
            <span class="w-12 text-right">${(r.prob*100).toFixed(1)}%</span>
          </div>`).join("")}
      </div>
      <div class="lg:col-span-4 space-y-1.5">
        <div class="font-bold" style="color:var(--success)">After 128-Sim MCTS Visits π</div>
        ${e.mcts_top.slice(0,5).map((r, i) => `
          <div class="flex items-center gap-2 font-mono">
            <span class="w-10 font-bold ${i===0 ? "text-[var(--success)]" : ""}">${r.coord}</span>
            <div class="flex-1 h-2.5 rounded-full bg-[var(--background)] border border-[var(--border)] overflow-hidden"><div class="h-full" style="width:${(r.prob*100).toFixed(1)}%;background:${i===0 ? "var(--success)" : "var(--chart-2)"}"></div></div>
            <span class="w-16 text-right">${r.visits} (${(r.prob*100).toFixed(0)}%)</span>
          </div>`).join("")}
      </div>
    </div>
    <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3 text-xs text-[var(--muted-foreground)]">
      Raw intuition favored <b class="font-mono text-[var(--foreground)]">${e.raw_argmax_coord} (${(e.raw_top[0].prob*100).toFixed(1)}%)</b> slightly over <b class="font-mono text-[var(--foreground)]">${e.mcts_argmax_coord} (${(e.raw_top[1].prob*100).toFixed(1)}%)</b>.
      128 simulations of PUCT search flipped the ranking and pushed <b>${e.mcts_argmax_coord}</b> all the way to <b>${(e.mcts_top[0].prob*100).toFixed(1)}%</b> — demonstrating why MCTS acts as a policy improvement operator!
    </div>`
  );

  const s3 = wrapStep(2, 3, `Midgame Ownership Prediction vs Actual Final Territory (${(e.own_sign_acc*100).toFixed(0)}% Accurate!)`, gl("azgo/model.py", "Ownership Head", "L153-L154"),
    `<div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-start text-xs">
      <div class="md:col-span-5 space-y-1.5 max-w-[300px] mx-auto w-full">
        <div class="font-semibold text-center">Predicted on Move 22 (Black=+1)</div>
        ${drawBoardSVG(7, e.grid, { size: 300, pad: 28, own: e.pred_own_black })}
      </div>
      <div class="md:col-span-2 flex flex-col justify-center items-center gap-2 py-4">
        <div class="p-3 rounded-xl bg-[var(--background)] border border-[var(--border)] text-center">
          <div class="text-[var(--muted-foreground)]">Sign Acc.</div>
          <div class="text-xl font-bold font-mono" style="color:var(--success)">${(e.own_sign_acc*100).toFixed(0)}%</div>
        </div>
        <div class="p-3 rounded-xl bg-[var(--background)] border border-[var(--border)] text-center">
          <div class="text-[var(--muted-foreground)]">MAE</div>
          <div class="text-lg font-bold font-mono">${e.own_mae}</div>
        </div>
      </div>
      <div class="md:col-span-5 space-y-1.5 max-w-[300px] mx-auto w-full">
        <div class="font-semibold text-center">Actual End-of-Game (Move 38, ${e.result})</div>
        ${drawBoardSVG(7, e.grid, { size: 300, pad: 28, own: e.final_own_black })}
      </div>
    </div>`
  );

  const s4 = wrapStep(3, 4, "Takeaway: Why This Loop Works Under Tight CPU Budgets", gl("azgo/train.py", "compute_loss", "L22-L55"),
    `<div class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
      <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3">
        <div class="font-bold mb-1" style="color:var(--chart-1)">Policy Improvement</div>
        <div class="text-[var(--muted-foreground)]">Search turns uncertain 15%/17% intuition into a crisp 48% decision — then training distills that sharper decision back into raw intuition.</div>
      </div>
      <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3">
        <div class="font-bold mb-1" style="color:var(--chart-2)">Dense Spatial Credit</div>
        <div class="text-[var(--muted-foreground)]">Even 16 moves before the end, the ownership head already predicts ${(e.own_sign_acc*100).toFixed(0)}% of the final board owners accurately because every intersection produces a label.</div>
      </div>
      <div class="rounded-lg bg-[var(--background)] border border-[var(--border)] p-3">
        <div class="font-bold mb-1" style="color:var(--chart-5)">Self-Consistent Perspective</div>
        <div class="text-[var(--muted-foreground)]">Every input plane, output head, backup flip, and outcome label stays strictly in <code class="font-mono">to_play</code> coordinates — zero symmetry or sign bugs.</div>
      </div>
    </div>`
  );

  return `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
      <h2 class="text-lg font-bold">${e.title}</h2>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">${e.subtitle}</p>
    </div>
    ${s1}${s2}${s3}${s4}`;
}

function updateStepNav(maxStep) {
  const nav = document.getElementById("step-nav");
  if (stepMode) {
    nav.classList.remove("hidden");
    document.getElementById("step-indicator").textContent = `Step ${curStep + 1} / ${maxStep + 1}`;
    document.getElementById("btn-step-prev").disabled = curStep <= 0;
    document.getElementById("btn-step-next").disabled = curStep >= maxStep;
  } else {
    nav.classList.add("hidden");
  }
}

function renderActive() {
  const c = document.getElementById("example-container");
  if (activeEx === "ex1") c.innerHTML = renderEx1();
  else if (activeEx === "ex2") c.innerHTML = renderEx2();
  else c.innerHTML = renderEx3();

  // Wire sub-controls
  c.querySelectorAll("[data-ex1-p]").forEach(b => b.onclick = () => { ex1Plane = Number(b.dataset.ex1P); renderActive(); });
  c.querySelectorAll("[data-ex1-sim]").forEach(b => b.onclick = () => { ex1SimIdx = Number(b.dataset.ex1Sim); renderActive(); });

  const s2 = document.getElementById("ex2-slider");
  if (s2) s2.oninput = ev => { stopEx2Play(); ex2GameIdx = Number(ev.target.value); renderActive(); };
  c.querySelectorAll("[data-ex2-mv]").forEach(b => b.onclick = () => { stopEx2Play(); ex2GameIdx = Number(b.dataset.ex2Mv); renderActive(); });
  const p2 = document.getElementById("ex2-play");
  if (p2) p2.onclick = () => {
    if (ex2Timer) { stopEx2Play(); return; }
    if (ex2GameIdx >= EX.ex2.game_moves.length) ex2GameIdx = 0;
    p2.textContent = "Pause";
    ex2Timer = setInterval(() => {
      if (ex2GameIdx >= EX.ex2.game_moves.length) { stopEx2Play(); return; }
      ex2GameIdx++; renderActive();
    }, 550);
  };
}

function stopEx2Play() {
  if (ex2Timer) { clearInterval(ex2Timer); ex2Timer = null; }
  const p2 = document.getElementById("ex2-play");
  if (p2) p2.textContent = "Play";
}

document.querySelectorAll("[data-ex]").forEach(b => b.onclick = () => {
  stopEx2Play();
  activeEx = b.dataset.ex;
  curStep = 0;
  document.querySelectorAll("[data-ex]").forEach(x => x.classList.toggle("active", x === b));
  renderActive();
});
document.getElementById("btn-mode").onclick = e => {
  stepMode = !stepMode;
  curStep = 0;
  e.target.textContent = stepMode ? "Mode: Step-by-Step" : "Mode: Show All Steps";
  renderActive();
};
document.getElementById("btn-step-prev").onclick = () => { if (curStep > 0) { curStep--; renderActive(); } };
document.getElementById("btn-step-next").onclick = () => {
  const maxStep = activeEx === "ex3" ? 3 : 4;
  if (curStep < maxStep) { curStep++; renderActive(); }
};

renderActive();
__THEME_JS__
</script>
</body>
</html>
"""


def build_variant(data_json: str, is_pages: bool) -> str:
    if is_pages:
        tw_url = "https://cdn.tailwindcss.com"
        theme_css = THEME_CSS
        theme_init = """<script>
  try {
    const saved = localStorage.getItem("azgo-theme");
    if (saved === "light" || (!saved && window.matchMedia("(prefers-color-scheme: light)").matches)) {
      document.documentElement.classList.add("light");
    }
  } catch (e) {}
</script>"""
        nav_links = (
            '\n      <a href="index.html" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold">← Architecture</a>'
            '\n      <a href="report.html" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold">Full Report ↗</a>'
            '\n      <a href="https://github.com/ferryzhou/mini-alphazero-go" target="_blank" rel="noopener" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold">GitHub ↗</a>'
            '\n      <button id="theme-toggle" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold cursor-pointer">☀ Light</button>\n    '
        )
        theme_js = """
function syncThemeBtn() {
  const b = document.getElementById("theme-toggle");
  if (!b) return;
  b.textContent = document.documentElement.classList.contains("light") ? "☾ Dark" : "☀ Light";
}
document.getElementById("theme-toggle").onclick = () => {
  const isLight = document.documentElement.classList.toggle("light");
  try { localStorage.setItem("azgo-theme", isLight ? "light" : "dark"); } catch (e) {}
  syncThemeBtn();
};
syncThemeBtn();"""
    else:
        tw_url = "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"
        theme_css = ""
        theme_init = ""
        nav_links = (
            '\n      <a href="https://ferryzhou.github.io/mini-alphazero-go/" target="_blank" rel="noopener" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold">Architecture ↗</a>'
            '\n      <a href="https://github.com/ferryzhou/mini-alphazero-go" target="_blank" rel="noopener" class="px-2.5 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] hover:border-[var(--primary)] font-semibold">GitHub ↗</a>\n    '
        )
        theme_js = ""

    return (
        TEMPLATE
        .replace("__TAILWIND_URL__", tw_url)
        .replace("__THEME_CSS__", theme_css)
        .replace("__THEME_INIT__", theme_init)
        .replace("__NAV_LINKS__", nav_links)
        .replace("__DATA_JSON__", data_json)
        .replace("__THEME_JS__", theme_js)
    )


def main():
    data = json.load(open(DATA_PATH))
    data_json = json.dumps(data, separators=(",", ":"))

    pages_html = build_variant(data_json, is_pages=True)
    art_html = build_variant(data_json, is_pages=False)

    os.makedirs("docs", exist_ok=True)
    with open(DOCS_OUT, "w") as f:
        f.write(pages_html)
    print(f"Wrote {DOCS_OUT} ({len(pages_html):,} bytes)")

    os.makedirs(os.path.dirname(ARTIFACT_OUT), exist_ok=True)
    with open(ARTIFACT_OUT, "w") as f:
        f.write(art_html)
    print(f"Wrote {ARTIFACT_OUT} ({len(art_html):,} bytes)")

    # Verify CSS vars in pages_html
    defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", THEME_CSS.split(":root.light")[0]))
    used = set(re.findall(r"var\((--[a-z0-9-]+)\)", pages_html))
    missing = used - defined
    assert not missing, f"Undefined CSS vars: {missing}"
    print(f"All {len(used)} CSS vars defined!")


if __name__ == "__main__":
    main()
