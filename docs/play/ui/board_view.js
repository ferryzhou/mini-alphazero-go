/**
 * Pure SVG Go board renderer (kaya wood texture, realistic stones, overlays).
 * Strictly decoupled from AI/ONNX/MCTS — driven entirely by board snapshots and UI overlays.
 */

import { BLACK, EMPTY, GTP_COLS, WHITE, GoBoard } from "../core/go_board.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function getStarPoints(n) {
  if (n === 5) return [[2, 2]];
  if (n === 7) return [[2, 2], [2, 4], [4, 2], [4, 4], [3, 3]];
  if (n === 9) return [[2, 2], [2, 6], [6, 2], [6, 6], [4, 4]];
  if (n === 13) return [[3, 3], [3, 9], [9, 3], [9, 9], [6, 6]];
  if (n === 19) {
    return [
      [3, 3], [3, 9], [3, 15],
      [9, 3], [9, 9], [9, 15],
      [15, 3], [15, 9], [15, 15],
    ];
  }
  return [];
}

export class BoardView {
  constructor(container, { onIntersectionClick } = {}) {
    this.container = container;
    this.onIntersectionClick = onIntersectionClick || (() => {});
    this.svg = el("svg", { viewBox: "0 0 600 600", role: "img", "aria-label": "Go board" });
    this.container.innerHTML = "";
    this.container.appendChild(this.svg);

    this.hoverAction = -1;
    this.highlightAction = -1;
    this.lastProps = null;
    this._geometry = null;

    this._defsBuilt = false;
    this._layerBoard = el("g", { class: "layer-board" }, this.svg);
    this._layerOwn = el("g", { class: "layer-ownership" }, this.svg);
    this._layerStones = el("g", { class: "layer-stones" }, this.svg);
    this._layerOverlays = el("g", { class: "layer-overlays" }, this.svg);
    this._layerHover = el("g", { class: "layer-hover" }, this.svg);
    this._layerHit = el("g", { class: "layer-hit" }, this.svg);

    this._ensureDefs();
  }

  _ensureDefs() {
    if (this._defsBuilt) return;
    this._defsBuilt = true;
    const defs = el("defs", {}, this.svg);

    // Rich kaya wood linear gradient
    const wood = el("linearGradient", { id: "kaya-grad", x1: "0", y1: "0", x2: "1", y2: "1" }, defs);
    el("stop", { offset: "0%", "stop-color": "#e3bd78" }, wood);
    el("stop", { offset: "48%", "stop-color": "#d8ae61" }, wood);
    el("stop", { offset: "100%", "stop-color": "#c99b4d" }, wood);

    // Subtle organic wood-grain filter
    const grain = el("filter", { id: "kaya-grain", x: "0%", y: "0%", width: "100%", height: "100%" }, defs);
    el("feTurbulence", {
      type: "fractalNoise",
      baseFrequency: "0.015 0.16",
      numOctaves: "3",
      seed: "7",
      result: "noise",
    }, grain);
    el("feColorMatrix", {
      type: "matrix",
      values: "0 0 0 0 0.45  0 0 0 0 0.28  0 0 0 0 0.08  0 0 0 0.11 0",
      in: "noise",
      result: "tinted",
    }, grain);
    el("feBlend", { in: "SourceGraphic", in2: "tinted", mode: "multiply" }, grain);

    // Realistic slate black stone
    const blk = el("radialGradient", { id: "stone-black-grad", cx: "33%", cy: "28%", r: "70%" }, defs);
    el("stop", { offset: "0%", "stop-color": "#5d6470" }, blk);
    el("stop", { offset: "26%", "stop-color": "#262a31" }, blk);
    el("stop", { offset: "78%", "stop-color": "#111317" }, blk);
    el("stop", { offset: "100%", "stop-color": "#050608" }, blk);

    // Realistic shell white stone
    const wht = el("radialGradient", { id: "stone-white-grad", cx: "34%", cy: "28%", r: "72%" }, defs);
    el("stop", { offset: "0%", "stop-color": "#ffffff" }, wht);
    el("stop", { offset: "55%", "stop-color": "#ece8df" }, wht);
    el("stop", { offset: "88%", "stop-color": "#d4cec2" }, wht);
    el("stop", { offset: "100%", "stop-color": "#bbb3a4" }, wht);

    // Soft stone drop shadow
    const sh = el("filter", { id: "stone-shadow", x: "-25%", y: "-25%", width: "160%", height: "160%" }, defs);
    el("feDropShadow", {
      dx: "1.4",
      dy: "2.2",
      stdDeviation: "2.1",
      "flood-color": "#241807",
      "flood-opacity": "0.42",
    }, sh);

    this.svg.insertBefore(defs, this._layerBoard);
  }

  setHighlightAction(action) {
    this.highlightAction = action;
    if (this.lastProps) this._renderOverlaysAndHover(this.lastProps);
  }

  _computeGeometry(n) {
    const W = 600;
    const labelMargin = n >= 19 ? 20 : n >= 13 ? 22 : 24;
    const cell = (W - 2 * labelMargin) / n;
    const pad = labelMargin + 0.5 * cell;
    const span = W - pad * 2;
    const stoneR = cell * 0.465;
    const cx = (c) => pad + c * cell;
    const cy = (r) => W - pad - r * cell; // r=0 at bottom (row 1)
    return { W, pad, labelMargin, span, cell, stoneR, cx, cy };
  }

  render(props) {
    const prevN = this.lastProps?.snapshot?.boardSize;
    this.lastProps = props;
    const snap = props.snapshot;
    const n = snap.boardSize;

    if (prevN !== n) {
      this._geometry = this._computeGeometry(n);
      this._renderStaticBoard(n);
      this._renderHitTargets(n);
    }

    this._renderOwnership(props);
    this._renderStones(props);
    this._renderOverlaysAndHover(props);
  }

  _renderStaticBoard(n) {
    this._layerBoard.innerHTML = "";
    const { W, labelMargin, cell, cx, cy } = this._geometry;

    // Wood slab with subtle inner bevel
    el("rect", {
      x: 0,
      y: 0,
      width: W,
      height: W,
      fill: "url(#kaya-grad)",
      filter: "url(#kaya-grain)",
    }, this._layerBoard);
    el("rect", {
      x: 2,
      y: 2,
      width: W - 4,
      height: W - 4,
      fill: "none",
      stroke: "rgba(92, 60, 18, 0.35)",
      "stroke-width": 4,
    }, this._layerBoard);

    // Grid lines
    const strokeW = n >= 19 ? 0.9 : n >= 13 ? 1.15 : 1.35;
    for (let i = 0; i < n; i++) {
      const x = cx(i);
      const y = cy(i);
      el("line", {
        x1: x,
        y1: cy(0),
        x2: x,
        y2: cy(n - 1),
        stroke: "#463116",
        "stroke-width": i === 0 || i === n - 1 ? strokeW * 1.45 : strokeW,
        "stroke-linecap": "square",
      }, this._layerBoard);
      el("line", {
        x1: cx(0),
        y1: y,
        x2: cx(n - 1),
        y2: y,
        stroke: "#463116",
        "stroke-width": i === 0 || i === n - 1 ? strokeW * 1.45 : strokeW,
        "stroke-linecap": "square",
      }, this._layerBoard);
    }

    // Star points (hoshi)
    const starR = Math.max(2.6, Math.min(4.8, cell * 0.095));
    for (const [r, c] of getStarPoints(n)) {
      el("circle", {
        cx: cx(c),
        cy: cy(r),
        r: starR,
        fill: "#3a270f",
      }, this._layerBoard);
    }

    // GTP coordinate labels centered cleanly inside labelMargin
    const labelSize = n >= 19 ? 10.5 : n >= 13 ? 12 : 13;
    const labelOffset = labelMargin * 0.52;
    for (let i = 0; i < n; i++) {
      const letter = GTP_COLS[i];
      const num = String(i + 1);
      const x = cx(i);
      const y = cy(i);

      const tTop = el("text", {
        x,
        y: labelOffset,
        "font-size": labelSize,
        "font-weight": "700",
        fill: "rgba(62, 41, 14, 0.78)",
        "text-anchor": "middle",
        "dominant-baseline": "middle",
        "font-family": "var(--font-mono)",
      }, this._layerBoard);
      tTop.textContent = letter;

      const tBot = el("text", {
        x,
        y: W - labelOffset,
        "font-size": labelSize,
        "font-weight": "700",
        fill: "rgba(62, 41, 14, 0.78)",
        "text-anchor": "middle",
        "dominant-baseline": "middle",
        "font-family": "var(--font-mono)",
      }, this._layerBoard);
      tBot.textContent = letter;

      const tLeft = el("text", {
        x: labelOffset,
        y,
        "font-size": labelSize,
        "font-weight": "700",
        fill: "rgba(62, 41, 14, 0.78)",
        "text-anchor": "middle",
        "dominant-baseline": "middle",
        "font-family": "var(--font-mono)",
      }, this._layerBoard);
      tLeft.textContent = num;

      const tRight = el("text", {
        x: W - labelOffset,
        y,
        "font-size": labelSize,
        "font-weight": "700",
        fill: "rgba(62, 41, 14, 0.78)",
        "text-anchor": "middle",
        "dominant-baseline": "middle",
        "font-family": "var(--font-mono)",
      }, this._layerBoard);
      tRight.textContent = num;
    }
  }

  _renderOwnership({ snapshot, analysis, finalScore, showOwnership, isGameOver }) {
    this._layerOwn.innerHTML = "";
    const n = snapshot.boardSize;
    const { cell, cx, cy } = this._geometry;

    const map = isGameOver && finalScore?.ownership
      ? finalScore.ownership
      : showOwnership && analysis?.blackOwnership
      ? analysis.blackOwnership
      : null;

    if (!map) return;

    const sq = cell * 0.42;
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const a = r * n + c;
        const val = map[a];
        const mag = Math.abs(val);
        if (mag < 0.14) continue;
        // Skip drawing tiny markers directly under same-color stone unless game over
        if (!isGameOver && snapshot.grid[a] === BLACK && val > 0) continue;
        if (!isGameOver && snapshot.grid[a] === WHITE && val < 0) continue;
        const opacity = isGameOver ? 0.68 : Math.min(0.72, mag * 0.78);
        const fill = val > 0 ? "#12151a" : "#fcfbf7";
        const stroke = val > 0 ? "rgba(255,255,255,0.22)" : "rgba(0,0,0,0.26)";
        const size = isGameOver ? cell * 0.3 : Math.max(cell * 0.18, sq * mag);
        el("rect", {
          x: cx(c) - size / 2,
          y: cy(r) - size / 2,
          width: size,
          height: size,
          rx: Math.max(1.5, size * 0.16),
          fill,
          stroke,
          "stroke-width": 0.7,
          "fill-opacity": opacity,
        }, this._layerOwn);
      }
    }
  }

  _renderStones({ snapshot, showMoveNumbers }) {
    this._layerStones.innerHTML = "";
    const n = snapshot.boardSize;
    const { stoneR, cx, cy } = this._geometry;

    // Build move number lookup for stones still on the board
    let stoneMoveNum = null;
    if (showMoveNumbers) {
      stoneMoveNum = new Int16Array(n * n);
      for (let i = 0; i < snapshot.moveHistory.length; i++) {
        const m = snapshot.moveHistory[i];
        if (m.action >= 0 && m.action < n * n) {
          stoneMoveNum[m.action] = i + 1;
        }
      }
    }

    const lastAction =
      snapshot.moveHistory.length > 0
        ? snapshot.moveHistory[snapshot.moveHistory.length - 1].action
        : -1;

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const a = r * n + c;
        const st = snapshot.grid[a];
        if (st === EMPTY) continue;
        const x = cx(c);
        const y = cy(r);

        el("circle", {
          cx: x,
          cy: y,
          r: stoneR,
          fill: st === BLACK ? "url(#stone-black-grad)" : "url(#stone-white-grad)",
          stroke: st === BLACK ? "rgba(0,0,0,0.4)" : "rgba(70,58,42,0.42)",
          "stroke-width": 0.8,
          filter: "url(#stone-shadow)",
        }, this._layerStones);

        if (showMoveNumbers && stoneMoveNum[a] > 0) {
          const isLast = a === lastAction;
          const lbl = el("text", {
            x,
            y: y + 0.5,
            "font-size": Math.max(8, stoneR * (stoneMoveNum[a] >= 100 ? 0.68 : 0.8)),
            "font-weight": "700",
            fill: isLast
              ? st === BLACK
                ? "#f5be67"
                : "#b8451f"
              : st === BLACK
              ? "rgba(240,242,245,0.9)"
              : "rgba(24,26,30,0.88)",
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            "font-family": "var(--font-mono)",
          }, this._layerStones);
          lbl.textContent = String(stoneMoveNum[a]);
        } else if (a === lastAction) {
          el("circle", {
            cx: x,
            cy: y,
            r: stoneR * 0.36,
            fill: "none",
            stroke: st === BLACK ? "#f0ba60" : "#c14424",
            "stroke-width": Math.max(1.8, stoneR * 0.14),
          }, this._layerStones);
        }
      }
    }

    // Subtle simple ko ban indicator
    if (snapshot.simpleKo >= 0 && snapshot.simpleKo < n * n) {
      const kr = Math.floor(snapshot.simpleKo / n);
      const kc = snapshot.simpleKo % n;
      const x = cx(kc);
      const y = cy(kr);
      const d = stoneR * 0.3;
      el("line", {
        x1: x - d, y1: y - d, x2: x + d, y2: y + d,
        stroke: "#b23a2c", "stroke-width": 2, "stroke-linecap": "round",
      }, this._layerStones);
      el("line", {
        x1: x + d, y1: y - d, x2: x - d, y2: y + d,
        stroke: "#b23a2c", "stroke-width": 2, "stroke-linecap": "round",
      }, this._layerStones);
    }
  }

  _renderOverlaysAndHover(props) {
    this._layerOverlays.innerHTML = "";
    this._layerHover.innerHTML = "";

    const { snapshot, analysis, showTopMoves, interactive } = props;
    const n = snapshot.boardSize;
    const { stoneR, cx, cy } = this._geometry;

    // Top-5 candidate move heatmap (shown during live thinking & pre-move history review)
    if (showTopMoves && analysis?.topMoves?.length && analysis.showCandidatesOnBoard !== false) {
      const useVisits = (analysis.sims || 0) > 1;
      const maxVisits = Math.max(1, ...analysis.topMoves.map((m) => m.visits || 0));
      const maxPrior = Math.max(0.001, ...analysis.topMoves.map((m) => m.prior || 0));
      analysis.topMoves.forEach((m, idx) => {
        if (m.action < 0 || m.action >= n * n) return;
        if (snapshot.grid[m.action] !== EMPTY) return;
        const r = Math.floor(m.action / n);
        const c = m.action % n;
        const x = cx(c);
        const y = cy(r);
        const isBest = idx === 0;
        const isHighlighted = m.action === this.highlightAction;
        const strength = useVisits ? (m.visits || 0) / maxVisits : (m.prior || 0) / maxPrior;
        const radius = stoneR * (0.72 + 0.16 * Math.sqrt(Math.max(0, strength)));

        el("circle", {
          cx: x,
          cy: y,
          r: radius,
          fill: isBest
            ? "rgba(38, 138, 92, 0.86)"
            : isHighlighted
            ? "rgba(214, 146, 48, 0.9)"
            : "rgba(39, 98, 184, 0.72)",
          stroke: isHighlighted ? "#ffffff" : "rgba(255,255,255,0.65)",
          "stroke-width": isHighlighted ? 2.4 : 1.2,
        }, this._layerOverlays);

        const label = useVisits ? String(m.visits || 0) : `${Math.round((m.prior || 0) * 100)}%`;
        const txt = el("text", {
          x,
          y: y + 0.5,
          "font-size": Math.max(8, stoneR * (label.length >= 3 ? 0.56 : 0.68)),
          "font-weight": "700",
          fill: "#ffffff",
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          "font-family": "var(--font-mono)",
        }, this._layerOverlays);
        txt.textContent = label;
      });
    } else if (this.highlightAction >= 0 && this.highlightAction < n * n) {
      const r = Math.floor(this.highlightAction / n);
      const c = this.highlightAction % n;
      el("circle", {
        cx: cx(c),
        cy: cy(r),
        r: stoneR * 0.78,
        fill: "rgba(214, 164, 91, 0.35)",
        stroke: "#9a6721",
        "stroke-width": 2.4,
      }, this._layerOverlays);
    }

    // Legal hover ghost stone during human turn
    if (interactive && this.hoverAction >= 0 && this.hoverAction < n * n) {
      const board = GoBoard.fromSnapshot(snapshot);
      if (board.isLegal(this.hoverAction)) {
        const r = Math.floor(this.hoverAction / n);
        const c = this.hoverAction % n;
        el("circle", {
          cx: cx(c),
          cy: cy(r),
          r: stoneR * 0.94,
          fill: snapshot.toPlay === BLACK ? "rgba(18, 20, 24, 0.45)" : "rgba(250, 248, 242, 0.58)",
          stroke: snapshot.toPlay === BLACK ? "rgba(0,0,0,0.45)" : "rgba(70,58,42,0.45)",
          "stroke-width": 1.2,
          "pointer-events": "none",
        }, this._layerHover);
      }
    }
  }

  _renderHitTargets(n) {
    this._layerHit.innerHTML = "";
    const { cell, cx, cy } = this._geometry;

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const action = r * n + c;
        const coord = `${GTP_COLS[c]}${r + 1}`;
        const hit = el("rect", {
          x: cx(c) - cell / 2,
          y: cy(r) - cell / 2,
          width: cell,
          height: cell,
          fill: "transparent",
          cursor: "pointer",
          "data-action": String(action),
          "data-coord": coord,
          tabindex: "0",
          role: "button",
          "aria-label": `Play at ${coord}`,
        }, this._layerHit);

        hit.addEventListener("pointerenter", () => {
          this.hoverAction = action;
          if (this.lastProps) this._renderOverlaysAndHover(this.lastProps);
        });
        hit.addEventListener("pointerleave", () => {
          if (this.hoverAction === action) {
            this.hoverAction = -1;
            if (this.lastProps) this._renderOverlaysAndHover(this.lastProps);
          }
        });
        hit.addEventListener("click", () => {
          this.onIntersectionClick(action);
        });
        hit.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            this.onIntersectionClick(action);
          }
        });
      }
    }
  }
}
