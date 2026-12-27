"""Generate 100% real, step-by-step traced end-to-end examples for docs/examples.html."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from azgo.engine import (
    BLACK,
    GoBoard,
    MCTSConfig,
    MCTSPlayer,
    WHITE,
    eval_tree_policy_target,
)
from azgo.gtp import action_to_gtp
from azgo.model import load_checkpoint
from azgo.symmetry import apply_symmetry
from azgo.train import compute_loss


def masked_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    valid = legal_mask.astype(bool)
    out = np.zeros_like(logits, dtype=np.float32)
    if not np.any(valid):
        return out
    m = float(np.max(logits[valid]))
    ex = np.exp(logits[valid] - m)
    out[valid] = ex / np.sum(ex)
    return out


def top_k_actions(probs: np.ndarray, logits: np.ndarray | None, legal: np.ndarray, n: int, k: int = 6):
    order = np.argsort(-probs)
    rows = []
    for a in order:
        if len(rows) >= k:
            break
        a = int(a)
        rows.append(
            {
                "action": a,
                "coord": action_to_gtp(a, n),
                "prob": round(float(probs[a]), 4),
                "logit": round(float(logits[a]), 3) if logits is not None else None,
                "legal": bool(legal[a]),
            }
        )
    return rows


def trace_first_sims_python(board: GoBoard, model: torch.nn.Module, num_sims: int = 8, c_init: float = 1.25, c_base: float = 19652.0, fpu_red: float = 0.2):
    """Exact replica of cpp/mcts.hpp PUCT/FPU/sign-flip backup for the first N simulations."""
    model.eval()
    n = board.board_size
    na = board.num_actions

    def nn_eval(b: GoBoard):
        with torch.inference_mode():
            feats = b.extract_features()
            x = torch.from_numpy(feats[None, ...])
            pol, val, own, scr = model(x)
            return pol[0].numpy(), float(val[0].item()), own[0].numpy(), float(scr[0].item())

    def make_node(b: GoBoard):
        return {"board": b.clone(), "expanded": False, "terminal": False, "nn_v": 0.0, "visits": 0, "edges": []}

    root = make_node(board)
    trace = []

    for sim in range(1, num_sims + 1):
        path = []  # (node, edge)
        cur = root
        select_steps = []

        while cur["expanded"]:
            if cur["terminal"]:
                break
            cpuct = c_init + math.log((1.0 + cur["visits"] + c_base) / c_base)
            sqrt_n = math.sqrt(max(1, cur["visits"]))
            visited_p = sum(e["P"] for e in cur["edges"] if e["N"] > 0)
            fpu_q = cur["nn_v"] - fpu_red * math.sqrt(max(0.0, visited_p))

            best_e = None
            best_sc = -1e30
            cands = []
            for e in cur["edges"]:
                q = (e["W"] / e["N"]) if e["N"] > 0 else fpu_q
                u = cpuct * e["P"] * sqrt_n / (1.0 + e["N"])
                sc = q + u
                cands.append((e["action"], e["N"], e["P"], q, u, sc))
                if sc > best_sc:
                    best_sc = sc
                    best_e = e

            cands.sort(key=lambda t: -t[5])
            select_steps.append(
                {
                    "depth": len(path),
                    "to_play": "B" if cur["board"].to_play == BLACK else "W",
                    "picked": action_to_gtp(best_e["action"], n),
                    "picked_action": best_e["action"],
                    "fpu_q": round(fpu_q, 3),
                    "cpuct": round(cpuct, 3),
                    "top3": [
                        {
                            "coord": action_to_gtp(a, n),
                            "N": nv,
                            "P": round(pv, 3),
                            "Q": round(qv, 3),
                            "U": round(uv, 3),
                            "score": round(sv, 3),
                        }
                        for (a, nv, pv, qv, uv, sv) in cands[:3]
                    ],
                }
            )
            if best_e["child"] is None:
                cb = cur["board"].clone()
                cb.play(best_e["action"])
                best_e["child"] = make_node(cb)
            path.append((cur, best_e))
            cur = best_e["child"]

        # Expand / evaluate leaf
        if cur["board"].is_game_over:
            winner, _, _, _ = cur["board"].compute_score_and_ownership()
            leaf_v = 0.0 if winner == 0 else (1.0 if winner == cur["board"].to_play else -1.0)
            cur["expanded"] = True
            cur["terminal"] = True
            cur["nn_v"] = leaf_v
            ev_kind = "terminal"
        else:
            logits, leaf_v, _, _ = nn_eval(cur["board"])
            legal = cur["board"].get_legal_mask()
            priors = masked_softmax(logits, legal)
            cur["edges"] = [
                {"action": a, "P": float(priors[a]), "N": 0, "W": 0.0, "child": None}
                for a in range(na)
                if legal[a]
            ]
            cur["nn_v"] = leaf_v
            cur["expanded"] = True
            ev_kind = "nn"

        leaf_to_play = "B" if cur["board"].to_play == BLACK else "W"

        # Backup with sign flips
        backups = []
        v = leaf_v
        for parent, edge in reversed(path):
            v_before = v
            v = -v
            edge["W"] += v
            edge["N"] += 1
            parent["visits"] += 1
            backups.append(
                {
                    "edge_coord": action_to_gtp(edge["action"], n),
                    "parent_to_play": "B" if parent["board"].to_play == BLACK else "W",
                    "v_in": round(v_before, 4),
                    "v_flipped": round(v, 4),
                    "new_N": edge["N"],
                    "new_Q": round(edge["W"] / edge["N"], 4),
                }
            )

        trace.append(
            {
                "sim": sim,
                "path_coords": [action_to_gtp(e["action"], n) for _, e in path],
                "select_steps": select_steps,
                "ev_kind": ev_kind,
                "leaf_to_play": leaf_to_play,
                "leaf_v": round(leaf_v, 4),
                "backups": backups,
            }
        )

    return trace


def build_example_1(model5, e5):
    """Real 5x5 midgame inference & 128-sim MCTS decision."""
    n = 5
    komi = 2.5
    # Take move 1..6 from real 5x5: AlphaZero vs GNU Go L10 (B+2.5)
    g5 = [g for g in e5["saved_games"] if "L10" in g["white_name"]][0]
    prefix = g5["moves"][:6]  # 6 moves played -> move 7, Black to play!

    b = GoBoard(board_size=n, komi=komi)
    last_4 = []
    for mv in prefix:
        b.play(mv["action"])
        if mv["action"] < n * n:
            last_4.insert(0, mv["action"])
    last_4 = last_4[:4]

    feats = b.extract_features()
    legal = b.get_legal_mask()

    with torch.inference_mode():
        pol_t, val_t, own_t, scr_t = model5(torch.from_numpy(feats[None, ...]))
        logits = pol_t[0].numpy()
        raw_v = float(val_t[0].item())
        raw_own = own_t[0].numpy()
        raw_scr = float(scr_t[0].item())

    priors = masked_softmax(logits, legal)
    illegal_actions = [
        {"action": a, "coord": action_to_gtp(a, n), "logit": round(float(logits[a]), 3)}
        for a in range(n * n)
        if not legal[a]
    ]

    # Exact first 6 simulations trace (same PUCT/FPU/sign-flip math as C++)
    sim_trace = trace_first_sims_python(b, model5, num_sims=6)

    # Full 128-sim C++ MCTS search
    player = MCTSPlayer(model5, num_sims=128, batch_size=8, seed=42)
    res = player.search(b)
    visits = res["visits"]
    v_sum = float(np.sum(visits))
    mcts_order = np.argsort(-visits)[:6]
    mcts_top = [
        {
            "action": int(a),
            "coord": action_to_gtp(int(a), n),
            "prior": round(float(res["prior"][a]), 4),
            "visits": int(visits[a]),
            "pi": round(float(visits[a] / v_sum), 4) if v_sum > 0 else 0.0,
            "q": round(float(res["q"][a]), 4),
        }
        for a in mcts_order
        if visits[a] > 0
    ]

    return {
        "title": "Example 1: End-to-End Move Decision (5×5 Midgame)",
        "subtitle": "Real forward pass & MCTS search on move 7 of AlphaZero vs GNU Go L10 (B+2.5) using runs/exp_5x5_katago/checkpoints/final.pt",
        "board_size": n,
        "komi": komi,
        "move_num": b.move_count + 1,
        "to_play": "B" if b.to_play == BLACK else "W",
        "grid": b.get_grid().astype(int).tolist(),
        "prefix_moves": [{"color": m["color"], "action": m["action"], "coord": m["coord"]} for m in prefix],
        "last_4": last_4,
        "features": feats.astype(int).tolist(),
        "legal_count": int(legal.sum()),
        "illegal_actions": illegal_actions,
        "policy_logits": [round(float(x), 3) for x in logits],
        "pass_logit": round(float(logits[n * n]), 3),
        "pass_prior": round(float(priors[n * n]), 4),
        "raw_priors": [round(float(x), 4) for x in priors],
        "top_raw_priors": top_k_actions(priors, logits, legal, n, k=6),
        "raw_value": round(raw_v, 4),
        "raw_ownership": [[round(float(c), 3) for c in row] for row in raw_own],
        "raw_score_norm": round(raw_scr, 4),
        "raw_score_pts": round(raw_scr * (n * n), 2),
        "sim_trace": sim_trace,
        "mcts_total_sims": int(round(v_sum)),
        "mcts_root_value": round(float(res["root_value"]), 4),
        "mcts_top": mcts_top,
        "chosen_action": int(res["move"]),
        "chosen_coord": action_to_gtp(int(res["move"]), n),
    }


def build_example_2(model5):
    """Real 5x5 full self-play game -> Stage A (commit_move + pruning) -> Stage B (finalize_game) -> Stage C (D4) -> Stage D (loss + 1 AdamW step)."""
    n = 5
    komi = 2.5
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    model5.eval()

    # Play one real 5x5 game using our trained model (temp=1.0 for first 8 moves, then 0.1)
    b = GoBoard(board_size=n, komi=komi)
    game_moves = []
    snapshots = []
    cfg_raw = MCTSConfig(use_forced_playouts=False, use_dirichlet=True)
    cfg_pruned = MCTSConfig(use_forced_playouts=True, forced_playout_k=2.0, use_dirichlet=True)

    # Search player (no dirichlet needed for fast playout of remaining moves)
    player = MCTSPlayer(model5, num_sims=128, batch_size=8, seed=11)

    while not b.is_game_over and b.move_count < 40:
        res = player.search(b)
        visits = res["visits"].astype(np.float32)
        v_sum = float(np.sum(visits))
        probs = visits / max(1.0, v_sum)

        # Save snapshot for moves 4..10 to pick the most illustrative full-cap turn
        if 4 <= b.move_count <= 10:
            # Synthesize noisy Dirichlet spike effect ONLY via actual MCTS priors + forced-playout pruning helper
            # Better: inspect exact pruning result directly on the real MCTS root visits & priors!
            priors_arr = res["prior"].astype(np.float32)
            visits_i32 = res["visits"].astype(np.int32)
            w_sums = (res["q"] * visits).astype(np.float32)
            pi_raw = eval_tree_policy_target(b, priors_arr, visits_i32, w_sums, float(res["root_value"]), cfg_raw, noisy_root=True)
            pi_pruned = eval_tree_policy_target(b, priors_arr, visits_i32, w_sums, float(res["root_value"]), cfg_pruned, noisy_root=True)
            diff_l1 = float(np.abs(pi_raw - pi_pruned).sum())
            snapshots.append(
                {
                    "move_idx": b.move_count,
                    "grid": b.get_grid().astype(int).tolist(),
                    "to_play": "B" if b.to_play == BLACK else "W",
                    "to_play_int": int(b.to_play),
                    "features": b.extract_features(),
                    "priors": priors_arr,
                    "visits": visits_i32,
                    "q": res["q"].astype(np.float32),
                    "pi_raw": pi_raw,
                    "pi_pruned": pi_pruned,
                    "diff_l1": diff_l1,
                    "root_value": float(res["root_value"]),
                    "legal": b.get_legal_mask(),
                }
            )

        temp = 1.0 if b.move_count < 8 else 0.1
        if temp >= 0.9:
            act = int(rng.choice(len(probs), p=probs / probs.sum()))
        else:
            act = int(res["move"])
        if not b.is_legal(act):
            act = b.pass_action
        game_moves.append({"color": "B" if b.to_play == BLACK else "W", "action": act, "coord": action_to_gtp(act, n)})
        b.play(act)

    # Ensure game ended cleanly
    while not b.is_game_over:
        game_moves.append({"color": "B" if b.to_play == BLACK else "W", "action": b.pass_action, "coord": "pass"})
        b.play(b.pass_action)

    winner, own_black, bs, ws = b.compute_score_and_ownership()
    score_diff_b = bs - ws

    # Pick snapshot with largest pruning difference (so pruning visibly changes raw -> pruned!)
    snap = max(snapshots, key=lambda s: (s["diff_l1"], s["move_idx"]))
    sign = 1.0 if snap["to_play_int"] == BLACK else -1.0
    osign = 1 if snap["to_play_int"] == BLACK else -1

    target_value = 0.0 if winner == 0 else (1.0 if winner == snap["to_play_int"] else -1.0)
    target_own = (own_black * osign).astype(np.int8)
    target_score = float(score_diff_b * sign / (n * n))

    # Build top-6 pruning comparison rows
    order = np.argsort(-snap["visits"])
    prune_rows = []
    n_tot = int(np.sum(snap["visits"]))
    for a in order:
        if len(prune_rows) >= 7:
            break
        if snap["visits"][a] <= 0 and snap["pi_raw"][a] <= 0:
            continue
        a = int(a)
        n_forced = int(math.floor(math.sqrt(2.0 * float(snap["priors"][a]) * max(1, n_tot))))
        prune_rows.append(
            {
                "action": a,
                "coord": action_to_gtp(a, n),
                "prior": round(float(snap["priors"][a]), 4),
                "raw_visits": int(snap["visits"][a]),
                "n_forced": n_forced,
                "q": round(float(snap["q"][a]), 3),
                "pi_raw": round(float(snap["pi_raw"][a]), 4),
                "pi_pruned": round(float(snap["pi_pruned"][a]), 4),
            }
        )

    # Stage C: Real D4 symmetry transform (sym=5: FlipH + Rot90)
    sym = 5
    f_aug, p_aug, o_aug = apply_symmetry(snap["features"], snap["pi_pruned"], target_own, sym)
    orig_peak = int(np.argmax(snap["pi_pruned"]))
    aug_peak = int(np.argmax(p_aug))

    # Stage D: Real loss + 1 AdamW step on a COPY of model5 so we don't mutate the checkpoint!
    m_copy, _ = load_checkpoint("runs/exp_5x5_katago/checkpoints/final.pt", eval_mode=False)
    m_copy.eval()  # avoid single-sample BatchNorm variance crash
    opt = torch.optim.AdamW(m_copy.parameters(), lr=2e-4, weight_decay=1e-4)

    fx = torch.from_numpy(f_aug[None, ...].astype(np.float32))
    py = torch.from_numpy(p_aug[None, ...].astype(np.float32))
    vy = torch.tensor([target_value], dtype=torch.float32)
    oy = torch.from_numpy(o_aug[None, ...].astype(np.float32))
    sy = torch.tensor([target_score], dtype=torch.float32)

    with torch.inference_mode():
        pl0, pv0, po0, ps0 = m_copy(fx)
        p0_probs = F.softmax(pl0[0], dim=-1).numpy()

    opt.zero_grad()
    loss_before, dict_before = compute_loss(m_copy, fx, py, vy, oy, sy, use_aux_heads=True)
    loss_before.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(m_copy.parameters(), 2.0).item())
    opt.step()

    with torch.inference_mode():
        pl1, pv1, po1, ps1 = m_copy(fx)
        p1_probs = F.softmax(pl1[0], dim=-1).numpy()
        _, dict_after = compute_loss(m_copy, fx, py, vy, oy, sy, use_aux_heads=True)

    return {
        "title": "Example 2: Complete Self-Play Training Sample (Move → Labels → D4 → Grad Step)",
        "subtitle": f"Real 5×5 game played by final.pt ({len(game_moves)} moves, final {('B+' if winner==BLACK else 'W+')}{abs(score_diff_b):.1f}). Tracking move #{snap['move_idx']+1} ({'Black' if snap['to_play']=='B' else 'White'} to play).",
        "board_size": n,
        "komi": komi,
        "game_moves": game_moves,
        "final_grid": b.get_grid().astype(int).tolist(),
        "black_area": float(bs),
        "white_area_no_komi": float(ws - komi),
        "white_score": float(ws),
        "winner": "B" if winner == BLACK else ("W" if winner == WHITE else "D"),
        "score_diff_black": round(float(score_diff_b), 1),
        "own_black": own_black.astype(int).tolist(),
        "sample_move_idx": int(snap["move_idx"]),
        "sample_move_num": int(snap["move_idx"]) + 1,
        "sample_to_play": snap["to_play"],
        "sample_grid": snap["grid"],
        "prune_diff_l1": round(snap["diff_l1"], 4),
        "prune_rows": prune_rows,
        "pi_raw": [round(float(x), 4) for x in snap["pi_raw"]],
        "pi_pruned": [round(float(x), 4) for x in snap["pi_pruned"]],
        "target_value": float(target_value),
        "target_ownership": target_own.astype(int).tolist(),
        "target_score": round(float(target_score), 4),
        "d4_sym": sym,
        "d4_name": "FlipH + Rot 90°",
        "d4_orig_peak": {"action": orig_peak, "coord": action_to_gtp(orig_peak, n)},
        "d4_aug_peak": {"action": aug_peak, "coord": action_to_gtp(aug_peak, n)},
        "d4_pass_prob": round(float(snap["pi_pruned"][n * n]), 4),
        "d4_aug_pi": [round(float(x), 4) for x in p_aug],
        "d4_aug_own": o_aug.astype(int).tolist(),
        "d4_aug_self": f_aug[0].astype(int).tolist(),
        "d4_aug_opp": f_aug[1].astype(int).tolist(),
        "loss_before": {k: round(v, 4) for k, v in dict_before.items()},
        "loss_after": {k: round(v, 4) for k, v in dict_after.items()},
        "grad_norm": round(grad_norm, 3),
        "pred_before": {
            "peak_prob": round(float(p0_probs[aug_peak]), 4),
            "value": round(float(pv0[0].item()), 4),
            "score": round(float(ps0[0].item()), 4),
        },
        "pred_after": {
            "peak_prob": round(float(p1_probs[aug_peak]), 4),
            "value": round(float(pv1[0].item()), 4),
            "score": round(float(ps1[0].item()), 4),
        },
    }


def build_example_3(model7, e7):
    """Real pivotal 7x7 turn from GNU Go L10 vs AlphaZero (W+12.5): raw intuition vs MCTS vs actual final ownership."""
    n = 7
    komi = 7.5
    g7 = [g for g in e7["saved_games"] if "L10" in g["black_name"]][0]
    target_idx = 21  # move 22 (0-indexed 21): W:A5 (61/128 = 48%, wrB drops 0.506 -> 0.410!)
    prefix = g7["moves"][:target_idx]

    b = GoBoard(board_size=n, komi=komi)
    last_4 = []
    for mv in prefix:
        b.play(mv["action"])
        if mv["action"] < n * n:
            last_4.insert(0, mv["action"])
    last_4 = last_4[:4]

    feats = b.extract_features()
    legal = b.get_legal_mask()
    with torch.inference_mode():
        pol_t, val_t, own_t, scr_t = model7(torch.from_numpy(feats[None, ...]))
        logits = pol_t[0].numpy()
        raw_v = float(val_t[0].item())
        raw_own_w = own_t[0].numpy()  # White to play -> +1 means White!
        raw_scr_w = float(scr_t[0].item())

    priors = masked_softmax(logits, legal)
    raw_top = top_k_actions(priors, logits, legal, n, k=6)
    actual_mv = g7["moves"][target_idx]

    # Convert White-perspective ownership prediction to Black perspective to compare directly with final_ownership
    pred_own_black = -raw_own_w
    final_own_black = np.array(g7["final_ownership"], dtype=np.float32)
    abs_err = np.abs(pred_own_black - final_own_black)
    mae = float(abs_err.mean())
    non_dame = final_own_black != 0
    sign_acc = float(((np.sign(pred_own_black[non_dame]) == np.sign(final_own_black[non_dame])).mean()))

    return {
        "title": "Example 3: Real 7×7 Pivot Move vs GNU Go L10 (W+12.5)",
        "subtitle": "Move 22 (W:A5) — comparing AlphaZeroNet's raw prior vs 128-sim MCTS search, and midgame ownership prediction vs the actual final board.",
        "board_size": n,
        "komi": komi,
        "move_num": target_idx + 1,
        "to_play": "W",
        "grid": b.get_grid().astype(int).tolist(),
        "last_4": last_4,
        "prev_move": {"color": prefix[-1]["color"], "coord": prefix[-1]["coord"], "action": prefix[-1]["action"]},
        "features_atari_self": feats[3].astype(int).tolist(),
        "features_atari_opp": feats[6].astype(int).tolist(),
        "raw_value_white": round(raw_v, 4),
        "raw_wr_black": round(float((-raw_v) * 0.5 + 0.5), 4),
        "raw_score_white_pts": round(raw_scr_w * (n * n), 2),
        "raw_top": raw_top,
        "raw_priors": [round(float(x), 4) for x in priors],
        "mcts_top": actual_mv["top_moves"],
        "mcts_wr_black": actual_mv["winrate_black"],
        "played_coord": actual_mv["coord"],
        "played_action": actual_mv["action"],
        "pred_own_black": [[round(float(c), 3) for c in row] for row in pred_own_black],
        "final_own_black": g7["final_ownership"],
        "own_mae": round(mae, 3),
        "own_sign_acc": round(sign_acc, 3),
        "result": g7["result"],
        "raw_argmax_coord": action_to_gtp(int(np.argmax(priors)), n),
        "mcts_argmax_coord": actual_mv["top_moves"][0]["coord"],
    }


def main():
    torch.set_num_threads(4)
    m5, _ = load_checkpoint("runs/exp_5x5_katago/checkpoints/final.pt", eval_mode=True)
    m7, _ = load_checkpoint("runs/exp_7x7_katago/checkpoints/final.pt", eval_mode=True)
    e5 = json.load(open("runs/exp_5x5_katago/eval_results.json"))
    e7 = json.load(open("runs/exp_7x7_katago/eval_results.json"))

    ex1 = build_example_1(m5, e5)
    ex2 = build_example_2(m5)
    ex3 = build_example_3(m7, e7)

    out = {"ex1": ex1, "ex2": ex2, "ex3": ex3}
    os.makedirs("runs", exist_ok=True)
    out_path = "runs/examples_data.json"
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")
    print(f"  Ex1 chosen={ex1['chosen_coord']} (raw v={ex1['raw_value']}, mcts v={ex1['mcts_root_value']}, sims={ex1['mcts_total_sims']})")
    print(f"  Ex2 game={len(ex2['game_moves'])}mv winner={ex2['winner']} diff={ex2['score_diff_black']} sample_mv={ex2['sample_move_num']}({ex2['sample_to_play']}) prune_L1={ex2['prune_diff_l1']} loss {ex2['loss_before']['loss_total']} -> {ex2['loss_after']['loss_total']}")
    print(f"  Ex3 raw_top1={ex3['raw_argmax_coord']} vs mcts_top1={ex3['mcts_argmax_coord']} | own_acc={ex3['own_sign_acc']*100:.1f}% MAE={ex3['own_mae']}")


if __name__ == "__main__":
    main()
