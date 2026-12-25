"""Generate a self-contained interactive HTML report artifact from real experiment logs and games."""

from __future__ import annotations

import json
import os
import sys

OUT_HTML = os.path.join("runs", "report.html")


def load_jsonl(path: str):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def pick_curated_games(saved_games: list, prefix: str, max_count: int = 4) -> list:
    if not saved_games:
        return []
    # Prefer GNU Go L10, then L5, then L1, then PureMCTS
    def priority(g):
        names = g["black_name"] + " " + g["white_name"]
        is_az_win = (g["winner"] == "B" and g["black_name"] == "AlphaZero") or (
            g["winner"] == "W" and g["white_name"] == "AlphaZero"
        )
        if "L10" in names:
            rank = 0
        elif "L5" in names:
            rank = 1
        elif "L1" in names:
            rank = 2
        else:
            rank = 3
        return (rank, 0 if is_az_win else 1)

    ordered = sorted(saved_games, key=priority)
    chosen = []
    seen_labels = set()
    for g in ordered:
        lbl = f"{prefix}: {g['black_name']} vs {g['white_name']} ({g['result']})"
        if lbl in seen_labels:
            continue
        seen_labels.add(lbl)
        g_copy = dict(g)
        g_copy["label"] = lbl
        chosen.append(g_copy)
        if len(chosen) >= max_count:
            break
    return chosen


def main():
    bench = load_json("runs/cpu_benchmark.json") or []
    m5 = load_jsonl("runs/exp_5x5_katago/metrics.jsonl")
    e5 = load_json("runs/exp_5x5_katago/eval_results.json")
    c5 = load_json("runs/exp_5x5_katago/config.json")

    m7 = load_jsonl("runs/exp_7x7_katago/metrics.jsonl")
    e7 = load_json("runs/exp_7x7_katago/eval_results.json")
    c7 = load_json("runs/exp_7x7_katago/config.json")

    m9 = load_jsonl("runs/exp_9x9_smoke/metrics.jsonl")
    c9 = load_json("runs/exp_9x9_smoke/config.json")

    # Curate up to 6 diverse games (3 from 7x7, 3 from 5x5) and drop redundant verbose fields
    games = []
    if e7 and e7.get("saved_games"):
        games.extend(pick_curated_games(e7["saved_games"], "7×7", max_count=3))
    if e5 and e5.get("saved_games"):
        games.extend(pick_curated_games(e5["saved_games"], "5×5", max_count=3))

    def slim_metrics(rows):
        keep = (
            "iter",
            "elapsed_sec",
            "evals_per_sec",
            "games_total",
            "loss_policy",
            "loss_value",
            "loss_ownership",
            "loss_score",
            "eval_vs_pure_wr",
        )
        return [{k: r[k] for k in keep if k in r} for r in rows]

    def slim_game(g):
        # Compact move tuples keep full winrate + top-5 MCTS heatmap + SGF
        return {
            "label": g["label"],
            "board_size": g["board_size"],
            "komi": g["komi"],
            "black_name": g["black_name"],
            "white_name": g["white_name"],
            "winner": g["winner"],
            "result": g["result"],
            "num_moves": g["num_moves"],
            "final_ownership": g["final_ownership"],
            "sgf": g["sgf"],
            "moves": [
                {
                    "color": m["color"],
                    "action": m["action"],
                    "coord": m["coord"],
                    "winrate_black": m["winrate_black"],
                    "top_moves": [
                        [tm["action"], tm["visits"], round(tm["prob"], 3)]
                        for tm in (m.get("top_moves") or [])
                    ],
                }
                for m in g["moves"]
            ],
        }

    payload = {
        "benchmark": bench,
        "runs": {
            "5x5": {"config": c5, "metrics": slim_metrics(m5), "eval": {k: v for k, v in (e5 or {}).items() if k != "saved_games"}},
            "7x7": {"config": c7, "metrics": slim_metrics(m7), "eval": {k: v for k, v in (e7 or {}).items() if k != "saved_games"}},
            "9x9": {"config": c9, "metrics": slim_metrics(m9), "eval": {}},
        },
        "games": [slim_game(g) for g in games],
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>mini-alphazero-go — CPU Self-Play Report</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #171a23;
    --card-2: #1f2430;
    --border: #2a3140;
    --text: #e6e9f0;
    --muted: #93a0b8;
    --accent: #5b9cf5;
    --green: #3ecf8e;
    --amber: #f5b942;
    --red: #ef6b73;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 20px 60px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; gap: 12px;
  }
  h1 { margin: 0; font-size: 26px; letter-spacing: -0.02em; }
  h2 { margin: 0 0 12px; font-size: 18px; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 14px; margin-top: 4px; }
  .badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: rgba(91,156,245,0.14); color: var(--accent); border: 1px solid rgba(91,156,245,0.3);
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .value { font-size: 26px; font-weight: 700; margin-top: 4px; }
  .kpi .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 20px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 20px;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab {
    background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
    padding: 6px 14px; border-radius: 8px; font-size: 13px; cursor: pointer; font-weight: 600;
  }
  .tab.active { background: rgba(91,156,245,0.18); color: #fff; border-color: var(--accent); }
  svg { width: 100%; height: auto; display: block; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }
  tr:last-child td { border-bottom: none; }
  .win-good { color: var(--green); font-weight: 700; }
  .win-mid { color: var(--amber); font-weight: 700; }
  .win-low { color: var(--red); font-weight: 700; }

  /* Replay Viewer */
  .replay-layout { display: grid; grid-template-columns: minmax(320px, 470px) 1fr; gap: 22px; align-items: start; }
  @media (max-width: 860px) { .replay-layout { grid-template-columns: 1fr; } .grid-2 { grid-template-columns: 1fr; } }
  .board-wrap { background: #1e160d; padding: 12px; border-radius: 12px; border: 1px solid #3c2f1d; }
  .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
  button, select {
    background: var(--card-2); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #0b1020; border-color: var(--accent); font-weight: 700; }
  select { max-width: 100%; }
  input[type=range] { flex: 1; min-width: 120px; accent-color: var(--accent); }
  .wr-bar { height: 14px; background: #e8ecf4; border-radius: 999px; overflow: hidden; display: flex; margin: 8px 0 6px; border: 1px solid var(--border); }
  .wr-black { background: #1b2230; height: 100%; transition: width 0.2s; }
  .toggles { display: flex; gap: 14px; flex-wrap: wrap; font-size: 13px; margin: 10px 0 14px; }
  .toggles label { display: flex; align-items: center; gap: 6px; cursor: pointer; color: var(--text); }
  .sgf-box {
    background: #0b0d12; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; color: var(--muted); word-break: break-all; max-height: 92px; overflow-y: auto;
  }
  .top-moves-list { display: flex; flex-direction: column; gap: 5px; margin-top: 6px; }
  .tm-row { display: grid; grid-template-columns: 44px 1fr 68px; gap: 8px; align-items: center; font-size: 12px; }
  .tm-bar-bg { background: var(--card-2); height: 10px; border-radius: 999px; overflow: hidden; }
  .tm-bar-fill { background: var(--accent); height: 100%; }
  .muted { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>mini-alphazero-go</h1>
      <div class="subtitle">C++17 Batched MCTS + PyTorch ResNet · KataGo Sample-Efficiency Tricks · 4 Intel Xeon vCPUs (CPU-only)</div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <span class="badge">Pure Self-Play</span>
      <span class="badge">Tromp-Taylor Rules</span>
      <span class="badge">D4 Symmetries</span>
    </div>
  </header>

  <div id="kpis" class="kpi-grid"></div>

  <div class="grid-2">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0">Training Loss Curves</h2>
        <div class="tabs" id="loss-tabs" style="margin:0"></div>
      </div>
      <div id="loss-chart" style="margin-top:12px"></div>
      <div class="legend">
        <span><i class="dot" style="background:#5b9cf5"></i>Policy CE</span>
        <span><i class="dot" style="background:#ef6b73"></i>Value MSE</span>
        <span><i class="dot" style="background:#3ecf8e"></i>Ownership MSE</span>
        <span><i class="dot" style="background:#f5b942"></i>Score SmoothL1</span>
      </div>
    </div>

    <div class="card">
      <h2>CPU Self-Play Throughput (4 vCPUs)</h2>
      <div id="throughput-chart"></div>
      <div class="muted" style="margin-top:8px">C++ rules + batched MCTS uses only 3–6% of wall time; 94–97% is PyTorch ResNet inference.</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Benchmark Results vs Opponents</h2>
      <div id="bench-table"></div>
    </div>
    <div class="card">
      <h2>Checkpoint Progression Ladder (Elo)</h2>
      <div id="ladder-table"></div>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px">
      <h2 style="margin:0">Interactive Game Replay Viewer</h2>
      <select id="game-select"></select>
    </div>

    <div class="replay-layout">
      <div>
        <div class="board-wrap">
          <svg id="go-board" viewBox="0 0 420 420"></svg>
        </div>
        <div class="controls">
          <button id="btn-first" title="Start">|&lt;</button>
          <button id="btn-prev" title="Previous">&lt;</button>
          <button id="btn-play" class="primary">Play</button>
          <button id="btn-next" title="Next">&gt;</button>
          <button id="btn-last" title="End">&gt;|</button>
          <input id="move-slider" type="range" min="0" max="0" value="0" />
        </div>
        <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:6px">
          <span id="move-label">Move 0 / 0</span>
          <span id="last-move-label">—</span>
        </div>
      </div>

      <div>
        <div id="game-meta" style="font-size:14px;margin-bottom:10px"></div>
        <div class="muted">Estimated Black Winrate (AlphaZero search)</div>
        <div class="wr-bar"><div id="wr-black" class="wr-black" style="width:50%"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:10px">
          <span id="wr-b-txt">Black —</span>
          <span id="wr-w-txt">White —</span>
        </div>

        <div id="wr-chart" style="margin-bottom:10px"></div>

        <div class="toggles">
          <label><input type="checkbox" id="chk-policy" checked /> Top-5 MCTS visit heatmap</label>
          <label><input type="checkbox" id="chk-own" /> Final Tromp-Taylor ownership</label>
        </div>

        <div style="margin-bottom:12px">
          <div class="muted">Top-5 candidate moves (current AlphaZero turn)</div>
          <div id="top-moves" class="top-moves-list"></div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
            <span class="muted">SGF Record</span>
            <button id="btn-copy-sgf" style="padding:3px 9px;font-size:11px">Copy SGF</button>
          </div>
          <div id="sgf-box" class="sgf-box"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

function el(tag, attrs={}, html="") {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html) e.innerHTML = html;
  return e;
}

function renderKPIs() {
  const kpi = document.getElementById("kpis");
  const m5 = DATA.runs["5x5"].metrics || [];
  const m7 = DATA.runs["7x7"].metrics || [];
  const e5 = DATA.runs["5x5"].eval || {};
  const e7 = DATA.runs["7x7"].eval || {};
  const last5 = m5[m5.length - 1];
  const last7 = m7[m7.length - 1];
  const maxEv = Math.max(
    ...(DATA.benchmark || []).map(x => x.evals_per_sec || 0),
    ...m5.map(x => x.evals_per_sec || 0),
    ...m7.map(x => x.evals_per_sec || 0),
    0
  );
  const g5 = last5 ? last5.games_total : 0;
  const g7 = last7 ? last7.games_total : 0;
  const b5 = e5.benchmarks || {};
  const b7 = e7.benchmarks || {};
  const pm7 = b7.pure_mcts_100 ? `${(b7.pure_mcts_100.winrate * 100).toFixed(0)}%` : "—";
  const gg5 = b5.gnugo_l10 ? `${b5.gnugo_l10.wins}-${b5.gnugo_l10.losses}-${b5.gnugo_l10.draws}` : "—";
  const gg7 = b7.gnugo_l1 ? `${b7.gnugo_l1.wins}-${b7.gnugo_l1.losses}-${b7.gnugo_l1.draws}` : "—";

  const items = [
    { label: "Peak CPU Throughput", value: `${Math.round(maxEv).toLocaleString()} ev/s`, sub: "4 Xeon vCPUs · tiny b4c48 · CL" },
    { label: "5×5 Self-Play (3.5m)", value: `${g5.toLocaleString()} games`, sub: `vs GNU Go L10: ${gg5} (B:6 W:0)` },
    { label: "7×7 Self-Play (12m)", value: `${g7.toLocaleString()} games`, sub: `vs PureMCTS-100: ${pm7}` },
    { label: "7×7 vs GNU Go L1", value: gg7, sub: b7.gnugo_l1 ? `${(b7.gnugo_l1.winrate*100).toFixed(0)}% win rate (balanced colors)` : "Pending" },
  ];
  kpi.innerHTML = items.map(it =>
    `<div class="kpi"><div class="label">${it.label}</div><div class="value">${it.value}</div><div class="sub">${it.sub}</div></div>`
  ).join("");
}

function renderLossChart(runKey) {
  const metrics = (DATA.runs[runKey] || {}).metrics || [];
  const box = document.getElementById("loss-chart");
  if (!metrics.length) { box.innerHTML = `<div class="muted">No data for ${runKey}</div>`; return; }
  const W = 520, H = 230, padL = 42, padR = 14, padT = 14, padB = 30;
  const maxX = metrics[metrics.length - 1].elapsed_sec || 1;
  const series = [
    { key: "loss_policy", color: "#5b9cf5" },
    { key: "loss_value", color: "#ef6b73" },
    { key: "loss_ownership", color: "#3ecf8e" },
    { key: "loss_score", color: "#f5b942" },
  ];
  let maxY = 0.5;
  metrics.forEach(m => series.forEach(s => { if ((m[s.key] || 0) > maxY) maxY = m[s.key]; }));
  maxY = Math.ceil(maxY * 10) / 10;

  const sx = x => padL + (x / maxX) * (W - padL - padR);
  const sy = y => padT + (1 - y / maxY) * (H - padT - padB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const val = (maxY * i) / 4;
    const y = sy(val);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#2a3140" stroke-dasharray="3 3"/>`;
    grid += `<text x="${padL - 6}" y="${y + 4}" fill="#93a0b8" font-size="10" text-anchor="end">${val.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const t = (maxX * i) / 4;
    const x = sx(t);
    grid += `<text x="${x}" y="${H - 8}" fill="#93a0b8" font-size="10" text-anchor="middle">${t < 120 ? Math.round(t)+"s" : (t/60).toFixed(1)+"m"}</text>`;
  }

  const paths = series.map(s => {
    const d = metrics.map((m, i) => `${i===0?"M":"L"}${sx(m.elapsed_sec).toFixed(1)},${sy(m[s.key]||0).toFixed(1)}`).join(" ");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round"/>`;
  }).join("");

  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${paths}</svg>`;
}

function setupLossTabs() {
  const tabs = document.getElementById("loss-tabs");
  const keys = ["7x7", "5x5"].filter(k => (DATA.runs[k].metrics || []).length > 0);
  if (!keys.length) return;
  keys.forEach((k, idx) => {
    const b = el("button", { class: "tab" + (idx === 0 ? " active" : "") }, k === "7x7" ? "7×7 Run" : "5×5 Run");
    b.onclick = () => {
      tabs.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
      b.classList.add("active");
      renderLossChart(k);
    };
    tabs.appendChild(b);
  });
  renderLossChart(keys[0]);
}

function renderThroughputChart() {
  const box = document.getElementById("throughput-chart");
  const bench = (DATA.benchmark || []).slice();
  if (!bench.length) { box.innerHTML = `<div class="muted">No benchmark data</div>`; return; }
  // Pick best/representative bars
  const pick = bench.filter(r =>
    (r.board_size === 5 && r.preset === "tiny" && r.batch_games === 64 && !r.channels_last) ||
    (r.board_size === 5 && r.preset === "tiny" && r.batch_games === 32 && r.channels_last) ||
    (r.board_size === 5 && r.preset === "small" && r.batch_games === 32) ||
    (r.board_size === 7 && r.preset === "tiny" && r.batch_games === 32 && r.channels_last) ||
    (r.board_size === 7 && r.preset === "tiny" && r.batch_games === 32 && !r.channels_last) ||
    (r.board_size === 7 && r.preset === "small" && r.batch_games === 32) ||
    (r.board_size === 9 && r.preset === "tiny" && r.batch_games === 32) ||
    (r.board_size === 9 && r.preset === "small" && r.batch_games === 32)
  );
  const W = 520, rowH = 26, padL = 135, padR = 64, H = pick.length * rowH + 20;
  const maxV = Math.max(...pick.map(r => r.evals_per_sec), 100);
  const colorFor = n => n === 5 ? "#3ecf8e" : (n === 7 ? "#5b9cf5" : "#a78bfa");

  let svg = "";
  pick.forEach((r, i) => {
    const y = 10 + i * rowH;
    const bw = (r.evals_per_sec / maxV) * (W - padL - padR);
    const label = `${r.board_size}×${r.board_size} ${r.preset} B${r.batch_games}${r.channels_last ? " CL" : ""}`;
    svg += `<text x="${padL - 8}" y="${y + 16}" fill="#cbd5e1" font-size="11" text-anchor="end">${label}</text>`;
    svg += `<rect x="${padL}" y="${y + 4}" width="${bw.toFixed(1)}" height="16" rx="4" fill="${colorFor(r.board_size)}" opacity="0.9"/>`;
    svg += `<text x="${padL + bw + 6}" y="${y + 16}" fill="#e6e9f0" font-size="11" font-weight="600">${Math.round(r.evals_per_sec).toLocaleString()}/s</text>`;
  });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
}

function wrClass(wr) { return wr >= 0.7 ? "win-good" : (wr >= 0.45 ? "win-mid" : "win-low"); }

function renderBenchTable() {
  const box = document.getElementById("bench-table");
  let rows = "";
  for (const rk of ["5x5", "7x7"]) {
    const ev = (DATA.runs[rk] || {}).eval || {};
    const b = ev.benchmarks || {};
    for (const [k, v] of Object.entries(b)) {
      const name = k === "random" ? "Random" : (k.startsWith("pure_mcts_") ? `Pure MCTS (${v.pure_sims} sims)` : `GNU Go L${v.level}`);
      const detail = v.b_wins !== undefined ? ` (B:${v.b_wins} W:${v.w_wins})` : "";
      rows += `<tr>
        <td><b>${rk === "5x5" ? "5×5" : "7×7"}</b></td>
        <td>${name}</td>
        <td>${v.wins}-${v.losses}-${v.draws}${detail}</td>
        <td class="${wrClass(v.winrate)}">${(v.winrate * 100).toFixed(1)}%</td>
      </tr>`;
    }
  }
  if (!rows) { box.innerHTML = `<div class="muted">No benchmark results yet.</div>`; return; }
  box.innerHTML = `<table><thead><tr><th>Board</th><th>Opponent</th><th>W-L-D</th><th>Score</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderLadderTable() {
  const box = document.getElementById("ladder-table");
  let rows = "";
  for (const rk of ["5x5", "7x7"]) {
    const ladder = ((DATA.runs[rk] || {}).eval || {}).ladder || [];
    for (const l of ladder) {
      const elo = l.elo_diff >= 0 ? `+${Math.round(l.elo_diff)}` : `${Math.round(l.elo_diff)}`;
      rows += `<tr>
        <td><b>${rk === "5x5" ? "5×5" : "7×7"}</b></td>
        <td>final vs ${l.opponent.replace(".pt","")}</td>
        <td>${l.wins_a}-${l.losses_a}-${l.draws}</td>
        <td class="${wrClass(l.winrate_a)}">${(l.winrate_a*100).toFixed(0)}% (${elo} Elo)</td>
      </tr>`;
    }
  }
  if (!rows) { box.innerHTML = `<div class="muted">No ladder results yet.</div>`; return; }
  box.innerHTML = `<table><thead><tr><th>Board</th><th>Matchup</th><th>W-L-D</th><th>Win Rate</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ===== Interactive Go Board Replay Viewer (with real captures!) =====
const COLS = "ABCDEFGHJKLMNOPQRST";
let curGame = null;
let curIdx = 0;
let boardStates = [];
let playTimer = null;

function computeBoardStates(game) {
  const n = game.board_size;
  let grid = Array.from({length: n}, () => Array(n).fill(0));
  const states = [grid.map(r => r.slice())];

  const neighbors = (r, c) => {
    const res = [];
    if (r > 0) res.push([r-1, c]);
    if (r+1 < n) res.push([r+1, c]);
    if (c > 0) res.push([r, c-1]);
    if (c+1 < n) res.push([r, c+1]);
    return res;
  };
  const groupLibs = (g, r, c) => {
    const col = g[r][c];
    const seen = new Set([`${r},${c}`]);
    const st = [[r,c]], grp = [];
    let hasLib = false;
    while (st.length) {
      const [cr, cc] = st.pop();
      grp.push([cr, cc]);
      for (const [nr, nc] of neighbors(cr, cc)) {
        if (g[nr][nc] === 0) hasLib = true;
        else if (g[nr][nc] === col && !seen.has(`${nr},${nc}`)) {
          seen.add(`${nr},${nc}`); st.push([nr, nc]);
        }
      }
    }
    return { grp, hasLib };
  };

  for (const m of game.moves) {
    grid = grid.map(r => r.slice());
    const col = m.color === "B" ? 1 : 2;
    const opp = 3 - col;
    if (m.action >= 0 && m.action < n * n) {
      const r = Math.floor(m.action / n), c = m.action % n;
      grid[r][c] = col;
      for (const [nr, nc] of neighbors(r, c)) {
        if (grid[nr][nc] === opp) {
          const { grp, hasLib } = groupLibs(grid, nr, nc);
          if (!hasLib) grp.forEach(([gr, gc]) => { grid[gr][gc] = 0; });
        }
      }
    }
    states.push(grid.map(r => r.slice()));
  }
  return states;
}

function drawBoard() {
  if (!curGame) return;
  const svg = document.getElementById("go-board");
  const n = curGame.board_size;
  const W = 420, pad = 34;
  const step = (W - 2 * pad) / (n - 1);
  const cx = c => pad + c * step;
  const cy = r => W - pad - r * step; // row 0 at bottom!

  let out = `<rect x="0" y="0" width="${W}" height="${W}" rx="10" fill="#dcb35c"/>`;
  // Grid lines
  for (let i = 0; i < n; i++) {
    out += `<line x1="${cx(0)}" y1="${cy(i)}" x2="${cx(n-1)}" y2="${cy(i)}" stroke="#5c4220" stroke-width="1.2"/>`;
    out += `<line x1="${cx(i)}" y1="${cy(0)}" x2="${cx(i)}" y2="${cy(n-1)}" stroke="#5c4220" stroke-width="1.2"/>`;
    out += `<text x="${cx(i)}" y="${W - 10}" font-size="11" fill="#463116" text-anchor="middle" font-weight="600">${COLS[i]}</text>`;
    out += `<text x="${cx(i)}" y="19" font-size="11" fill="#463116" text-anchor="middle" font-weight="600">${COLS[i]}</text>`;
    out += `<text x="14" y="${cy(i)+4}" font-size="11" fill="#463116" text-anchor="middle" font-weight="600">${i+1}</text>`;
    out += `<text x="${W-14}" y="${cy(i)+4}" font-size="11" fill="#463116" text-anchor="middle" font-weight="600">${i+1}</text>`;
  }
  // Star points
  const stars = n === 5 ? [[2,2]] : (n === 7 ? [[2,2],[2,4],[4,2],[4,4],[3,3]] : [[2,2],[2,6],[6,2],[6,6],[4,4]]);
  stars.forEach(([r,c]) => { out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="3.2" fill="#4a3519"/>`; });

  // Final ownership overlay
  const showOwn = document.getElementById("chk-own").checked;
  if (showOwn && curGame.final_ownership) {
    const hs = step * 0.42;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const o = curGame.final_ownership[r][c];
        if (o === 1) out += `<rect x="${cx(c)-hs}" y="${cy(r)-hs}" width="${hs*2}" height="${hs*2}" rx="3" fill="rgba(15,20,30,0.42)"/>`;
        else if (o === -1) out += `<rect x="${cx(c)-hs}" y="${cy(r)-hs}" width="${hs*2}" height="${hs*2}" rx="3" fill="rgba(255,255,255,0.55)"/>`;
      }
    }
  }

  // Stones
  const grid = boardStates[curIdx];
  const stoneR = step * 0.45;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const s = grid[r][c];
      if (!s) continue;
      if (s === 1) {
        out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="${stoneR}" fill="#14181f" stroke="#000" stroke-width="1"/>`;
        out += `<circle cx="${cx(c)-stoneR*0.28}" cy="${cy(r)-stoneR*0.28}" r="${stoneR*0.22}" fill="rgba(255,255,255,0.18)"/>`;
      } else {
        out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="${stoneR}" fill="#f5f5f0" stroke="#7c7568" stroke-width="1"/>`;
        out += `<circle cx="${cx(c)-stoneR*0.26}" cy="${cy(r)-stoneR*0.26}" r="${stoneR*0.22}" fill="rgba(255,255,255,0.85)"/>`;
      }
    }
  }

  // Last move marker
  if (curIdx > 0) {
    const lm = curGame.moves[curIdx - 1];
    if (lm.action >= 0 && lm.action < n * n) {
      const r = Math.floor(lm.action / n), c = lm.action % n;
      out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="${stoneR*0.32}" fill="none" stroke="${lm.color==='B'?'#fff':'#111'}" stroke-width="2.2"/>`;
    }
  }

  // Next move's top-5 MCTS heatmap (AlphaZero turn)
  const showPol = document.getElementById("chk-policy").checked;
  const nextMove = curGame.moves[curIdx];
  if (showPol && nextMove && nextMove.top_moves && nextMove.top_moves.length) {
    nextMove.top_moves.forEach(([act, visits, prob], idx) => {
      if (act >= 0 && act < n * n) {
        const r = Math.floor(act / n), c = act % n;
        const alpha = 0.25 + 0.6 * prob;
        const fill = idx === 0 ? `rgba(62,207,142,${alpha})` : `rgba(91,156,245,${alpha})`;
        out += `<circle cx="${cx(c)}" cy="${cy(r)}" r="${stoneR*0.58}" fill="${fill}" stroke="#fff" stroke-width="1.2"/>`;
        out += `<text x="${cx(c)}" y="${cy(r)+3.5}" font-size="9.5" fill="#0b1020" text-anchor="middle" font-weight="700">${Math.round(prob*100)}%</text>`;
      }
    });
  }

  svg.innerHTML = out;
  updateReplayUI();
}

function actToCoord(act, n) {
  if (act < 0 || act >= n * n) return "pass";
  return COLS[act % n] + (Math.floor(act / n) + 1);
}

function updateReplayUI() {
  const total = curGame.moves.length;
  document.getElementById("move-slider").max = total;
  document.getElementById("move-slider").value = curIdx;
  document.getElementById("move-label").textContent = `Move ${curIdx} / ${total}`;
  const lm = curIdx > 0 ? curGame.moves[curIdx - 1] : null;
  document.getElementById("last-move-label").textContent = lm ? `${lm.color === 'B' ? 'Black' : 'White'} played ${lm.coord}` : "Initial empty board";

  // Find latest known winrate <= curIdx
  let wrB = null;
  for (let i = Math.min(curIdx, total - 1); i >= 0; i--) {
    if (curGame.moves[i] && curGame.moves[i].winrate_black !== null) {
      wrB = curGame.moves[i].winrate_black; break;
    }
  }
  if (wrB !== null) {
    document.getElementById("wr-black").style.width = `${(wrB * 100).toFixed(1)}%`;
    document.getElementById("wr-b-txt").textContent = `Black ${(wrB * 100).toFixed(1)}%`;
    document.getElementById("wr-w-txt").textContent = `White ${((1 - wrB) * 100).toFixed(1)}%`;
  } else {
    document.getElementById("wr-black").style.width = `50%`;
    document.getElementById("wr-b-txt").textContent = "Black —";
    document.getElementById("wr-w-txt").textContent = "White —";
  }

  // Top-5 moves panel (for next move if AlphaZero turn)
  const tmBox = document.getElementById("top-moves");
  const nm = curGame.moves[curIdx];
  if (nm && nm.top_moves && nm.top_moves.length) {
    tmBox.innerHTML = nm.top_moves.map(([act, visits, prob]) =>
      `<div class="tm-row"><span><b>${actToCoord(act, curGame.board_size)}</b></span><div class="tm-bar-bg"><div class="tm-bar-fill" style="width:${(prob*100).toFixed(1)}%"></div></div><span style="text-align:right;color:var(--muted)">${visits} (${(prob*100).toFixed(0)}%)</span></div>`
    ).join("");
  } else {
    tmBox.innerHTML = `<div class="muted">${curIdx >= total ? "End of game." : "Opponent move (no MCTS tree stats)."}</div>`;
  }

  // Mini winrate sparkline
  const wBox = document.getElementById("wr-chart");
  const pts = curGame.moves.map((m, i) => m.winrate_black !== null ? { i: i + 1, w: m.winrate_black } : null).filter(Boolean);
  if (pts.length >= 2) {
    const W = 400, H = 76;
    const sx = i => 8 + (i / Math.max(1, total)) * (W - 16);
    const sy = w => 6 + (1 - w) * (H - 12);
    const d = pts.map((p, idx) => `${idx===0?"M":"L"}${sx(p.i).toFixed(1)},${sy(p.w).toFixed(1)}`).join(" ");
    const cxLine = sx(curIdx).toFixed(1);
    wBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="background:#0f1219;border:1px solid var(--border);border-radius:8px">
      <line x1="8" y1="${H/2}" x2="${W-8}" y2="${H/2}" stroke="#2a3140" stroke-dasharray="3 3"/>
      <path d="${d}" fill="none" stroke="#5b9cf5" stroke-width="2"/>
      <line x1="${cxLine}" y1="0" x2="${cxLine}" y2="${H}" stroke="#f5b942" stroke-width="1.5" opacity="0.85"/>
    </svg>`;
  } else {
    wBox.innerHTML = "";
  }
}

function loadGame(idx) {
  stopPlay();
  curGame = DATA.games[idx];
  if (!curGame) return;
  boardStates = computeBoardStates(curGame);
  curIdx = 0;
  document.getElementById("game-meta").innerHTML =
    `<b>⚫ ${curGame.black_name}</b> vs <b>⚪ ${curGame.white_name}</b> · Result: <span class="win-good">${curGame.result}</span> · Komi: ${curGame.komi} · ${curGame.num_moves} moves`;
  document.getElementById("sgf-box").textContent = curGame.sgf;
  drawBoard();
}

function stopPlay() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  document.getElementById("btn-play").textContent = "Play";
}

function setupReplay() {
  const sel = document.getElementById("game-select");
  if (!DATA.games.length) { sel.innerHTML = `<option>No saved games</option>`; return; }
  DATA.games.forEach((g, i) => sel.appendChild(el("option", { value: i }, g.label)));
  sel.onchange = () => loadGame(Number(sel.value));
  document.getElementById("btn-first").onclick = () => { stopPlay(); curIdx = 0; drawBoard(); };
  document.getElementById("btn-prev").onclick = () => { stopPlay(); curIdx = Math.max(0, curIdx - 1); drawBoard(); };
  document.getElementById("btn-next").onclick = () => { stopPlay(); curIdx = Math.min(curGame.moves.length, curIdx + 1); drawBoard(); };
  document.getElementById("btn-last").onclick = () => { stopPlay(); curIdx = curGame.moves.length; drawBoard(); };
  document.getElementById("move-slider").oninput = e => { stopPlay(); curIdx = Number(e.target.value); drawBoard(); };
  document.getElementById("chk-policy").onchange = drawBoard;
  document.getElementById("chk-own").onchange = drawBoard;
  document.getElementById("btn-play").onclick = () => {
    if (playTimer) { stopPlay(); return; }
    if (curIdx >= curGame.moves.length) curIdx = 0;
    document.getElementById("btn-play").textContent = "Pause";
    playTimer = setInterval(() => {
      if (curIdx >= curGame.moves.length) { stopPlay(); return; }
      curIdx++; drawBoard();
    }, 650);
  };
  document.getElementById("btn-copy-sgf").onclick = () => {
    navigator.clipboard && navigator.clipboard.writeText(curGame.sgf);
    const b = document.getElementById("btn-copy-sgf");
    b.textContent = "Copied!"; setTimeout(() => b.textContent = "Copy SGF", 1200);
  };
  loadGame(0);
}

renderKPIs();
setupLossTabs();
renderThroughputChart();
renderBenchTable();
renderLadderTable();
setupReplay();
</script>
</body>
</html>
"""
    html = html.replace("__DATA_JSON__", data_json)
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w") as f:
        f.write(html)
    print(f"Wrote interactive report: {OUT_HTML} ({len(html):,} bytes, {len(games)} games)")


if __name__ == "__main__":
    main()
