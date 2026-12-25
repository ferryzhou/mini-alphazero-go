"""Comprehensive post-training benchmark script for Random, Pure MCTS, GNU Go, and checkpoint ladders."""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch

from azgo.engine import MCTSPlayer
from azgo.evaluate import (
    evaluate_arena,
    evaluate_vs_gnugo,
    evaluate_vs_pure_mcts,
    evaluate_vs_random,
    find_gnugo,
)
from azgo.model import load_checkpoint


def main():
    p = argparse.ArgumentParser(description="Benchmark a trained mini-alphazero-go run.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default=None, help="Defaults to <run-dir>/checkpoints/final.pt")
    p.add_argument("--eval-sims", type=int, default=128)
    p.add_argument("--random-games", type=int, default=20)
    p.add_argument("--pure-games", type=int, default=20)
    p.add_argument("--pure-sims", type=int, default=100)
    p.add_argument("--gnugo-levels", type=int, nargs="*", default=[1, 5])
    p.add_argument("--gnugo-games", type=int, default=12)
    p.add_argument("--ladder-games", type=int, default=20)
    p.add_argument("--ladder-sims", type=int, default=64)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.set_num_threads(4)
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    ckpt_path = args.checkpoint or os.path.join(ckpt_dir, "final.pt")
    model, meta = load_checkpoint(ckpt_path, eval_mode=True)
    n = model.board_size
    komi = float(meta.get("komi", 2.5 if n == 5 else 7.5))
    player = MCTSPlayer(model, num_sims=args.eval_sims, batch_size=8)

    results = {
        "run_dir": args.run_dir,
        "checkpoint": ckpt_path,
        "board_size": n,
        "komi": komi,
        "eval_sims": args.eval_sims,
        "meta": meta,
        "benchmarks": {},
        "ladder": [],
        "saved_games": [],
    }

    print(f"=== Evaluating {ckpt_path} ({n}x{n}, komi={komi}, sims={args.eval_sims}) ===", flush=True)

    # 1. vs Random
    if args.random_games > 0:
        r_rnd = evaluate_vs_random(player, n, komi, num_games=args.random_games, seed=101, save_games=0)
        results["benchmarks"]["random"] = {k: v for k, v in r_rnd.items() if k != "saved_games"}
        print(f"  vs Random ({args.random_games}g): {r_rnd['wins']}-{r_rnd['losses']}-{r_rnd['draws']} ({r_rnd['winrate']*100:.1f}%)", flush=True)

    # 2. vs Pure MCTS
    if args.pure_games > 0:
        r_pm = evaluate_vs_pure_mcts(player, n, komi, num_games=args.pure_games, pure_sims=args.pure_sims, seed=202, save_games=1)
        results["benchmarks"][f"pure_mcts_{args.pure_sims}"] = {k: v for k, v in r_pm.items() if k != "saved_games"}
        results["saved_games"].extend(r_pm["saved_games"])
        print(f"  vs PureMCTS-{args.pure_sims} ({args.pure_games}g): {r_pm['wins']}-{r_pm['losses']}-{r_pm['draws']} ({r_pm['winrate']*100:.1f}%)", flush=True)

    # 3. vs GNU Go
    if find_gnugo() is not None and args.gnugo_games > 0:
        for lvl in args.gnugo_levels:
            r_gg = evaluate_vs_gnugo(player, n, komi, level=lvl, num_games=args.gnugo_games, save_games=2)
            results["benchmarks"][f"gnugo_l{lvl}"] = {k: v for k, v in r_gg.items() if k != "saved_games"}
            results["saved_games"].extend(r_gg["saved_games"])
            print(
                f"  vs GNU Go L{lvl} ({args.gnugo_games}g): {r_gg['wins']}-{r_gg['losses']}-{r_gg['draws']} "
                f"(B:{r_gg['b_wins']} W:{r_gg['w_wins']}) ({r_gg['winrate']*100:.1f}%)",
                flush=True,
            )

    # 4. Checkpoint ladder (final vs iter_000 and intermediate checkpoints)
    if args.ladder_games > 0:
        iter_ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "iter_*.pt")))
        # Pick up to 4 evenly spaced checkpoints including iter_000
        selected = []
        if iter_ckpts:
            if len(iter_ckpts) <= 4:
                selected = iter_ckpts
            else:
                idxs = [0, len(iter_ckpts) // 3, (2 * len(iter_ckpts)) // 3, len(iter_ckpts) - 1]
                selected = [iter_ckpts[i] for i in sorted(set(idxs))]
        for cpath in selected:
            opp_m, opp_meta = load_checkpoint(cpath, eval_mode=True)
            cname = os.path.basename(cpath)
            r_ar = evaluate_arena(
                model, opp_m, n, komi,
                num_games=args.ladder_games,
                batch_games=min(16, args.ladder_games),
                sims_a=args.ladder_sims,
                sims_b=args.ladder_sims,
                seed=303,
            )
            entry = {"opponent": cname, "opp_iter": opp_meta.get("iter", 0), **r_ar}
            results["ladder"].append(entry)
            print(
                f"  final vs {cname} ({args.ladder_games}g @ {args.ladder_sims} sims): "
                f"{r_ar['wins_a']}-{r_ar['losses_a']}-{r_ar['draws']} "
                f"({r_ar['winrate_a']*100:.1f}%, {r_ar['elo_diff']:+.0f} Elo)",
                flush=True,
            )

    out_path = args.out or os.path.join(args.run_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
