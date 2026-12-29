/**
 * AnalysisView: winrate bar, score lead, live SVG winrate chart, and Top-5 candidate table.
 * Strictly decoupled from AI/ONNX/MCTS.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function fmtLead(lead) {
  if (lead === null || lead === undefined || !Number.isFinite(lead)) return "—";
  if (Math.abs(lead) < 0.05) return "Even";
  return `${lead > 0 ? "B" : "W"}+${Math.abs(lead).toFixed(1)}`;
}

export class AnalysisView {
  constructor(els, { onHoverMove, onJumpPly } = {}) {
    this.els = els;
    this.onHoverMove = onHoverMove || (() => {});
    this.onJumpPly = onJumpPly || (() => {});
  }

  render({ analysis, analysisHistory, currentPly }) {
    const bwr = analysis ? analysis.blackWinrate : 0.5;
    const bPct = Math.round(bwr * 1000) / 10;
    const wPct = Math.round((1 - bwr) * 1000) / 10;

    this.els.wrBlack.textContent = analysis ? `B ${bPct.toFixed(1)}%` : "B —";
    this.els.wrWhite.textContent = analysis ? `W ${wPct.toFixed(1)}%` : "W —";
    this.els.wrLead.textContent = analysis ? fmtLead(analysis.blackScoreLead) : "Even";
    this.els.wrBarBlack.style.width = `${(bwr * 100).toFixed(1)}%`;

    if (analysis?.backend) {
      this.els.backendBadge.textContent = analysis.backend;
      this.els.backendBadge.style.display = "inline-block";
    } else {
      this.els.backendBadge.style.display = "none";
    }

    // Telemetry line
    if (analysis) {
      const parts = [];
      if (analysis.playerName) parts.push(analysis.playerName);
      if (analysis.sims) parts.push(`${analysis.sims} sims`);
      if (analysis.elapsedMs != null) parts.push(`${Math.round(analysis.elapsedMs)} ms`);
      this.els.telemetry.textContent = parts.join(" · ");
    } else {
      this.els.telemetry.textContent = "Play a move or run AI to inspect winrate & candidates.";
    }

    this._renderChart(analysisHistory, currentPly);
    this._renderTopMoves(analysis);
  }

  _renderChart(history, currentPly) {
    const svg = this.els.wrChart;
    svg.innerHTML = "";
    const W = 340;
    const H = 76;
    const padX = 6;
    const padY = 6;

    const add = (tag, attrs) => {
      const node = document.createElementNS(SVG_NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      svg.appendChild(node);
      return node;
    };

    // 50% midline
    add("line", {
      x1: padX,
      y1: H / 2,
      x2: W - padX,
      y2: H / 2,
      stroke: "var(--border-strong)",
      "stroke-width": 1,
      "stroke-dasharray": "3 3",
    });

    const pts = [];
    for (let i = 0; i < (history?.length || 0); i++) {
      const a = history[i];
      if (a && typeof a.blackWinrate === "number") {
        pts.push({ ply: i, wr: a.blackWinrate });
      }
    }
    if (pts.length === 0) return;

    const maxPly = Math.max(1, history.length - 1);
    const xOf = (ply) => padX + (ply / maxPly) * (W - padX * 2);
    const yOf = (wr) => padY + (1 - wr) * (H - padY * 2);

    if (pts.length >= 2) {
      const d = pts
        .map((p, idx) => `${idx === 0 ? "M" : "L"}${xOf(p.ply).toFixed(1)},${yOf(p.wr).toFixed(1)}`)
        .join(" ");
      add("path", {
        d,
        fill: "none",
        stroke: "var(--info)",
        "stroke-width": 2,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      });
    }

    for (const p of pts) {
      const isCur = p.ply === currentPly;
      const dot = add("circle", {
        cx: xOf(p.ply).toFixed(1),
        cy: yOf(p.wr).toFixed(1),
        r: isCur ? 4 : 2.3,
        fill: isCur ? "var(--accent)" : "var(--info)",
        stroke: isCur ? "var(--surface)" : "none",
        "stroke-width": isCur ? 1.4 : 0,
        cursor: "pointer",
      });
      dot.addEventListener("click", () => this.onJumpPly(p.ply));
    }
  }

  _renderTopMoves(analysis) {
    const tbody = this.els.topMovesBody;
    tbody.innerHTML = "";
    const moves = analysis?.topMoves || [];
    if (moves.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "empty-note";
      td.textContent = "No neural/MCTS analysis yet.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const m of moves) {
      const tr = document.createElement("tr");
      tr.addEventListener("pointerenter", () => this.onHoverMove(m.action));
      tr.addEventListener("pointerleave", () => this.onHoverMove(-1));

      const tdCoord = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = "move-badge";
      badge.textContent = m.coord;
      tdCoord.appendChild(badge);

      const tdVisits = document.createElement("td");
      tdVisits.textContent = m.visits > 0 ? String(m.visits) : "—";

      const tdPrior = document.createElement("td");
      tdPrior.textContent = `${(m.prior * 100).toFixed(1)}%`;

      const tdWr = document.createElement("td");
      tdWr.textContent = `${(m.blackWinrate * 100).toFixed(1)}%`;

      tr.append(tdCoord, tdVisits, tdPrior, tdWr);
      tbody.appendChild(tr);
    }
  }
}
