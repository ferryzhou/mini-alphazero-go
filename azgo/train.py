"""Main AlphaZero + KataGo self-play training loop for CPU/GPU."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .engine import BatchedSelfPlay, MCTSConfig, MCTSPlayer
from .evaluate import evaluate_arena, evaluate_vs_pure_mcts, evaluate_vs_random
from .model import AlphaZeroNet, load_checkpoint, save_checkpoint
from .replay_buffer import ReplayBuffer


def compute_loss(
    model: AlphaZeroNet,
    features: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
    target_ownership: torch.Tensor,
    target_score: torch.Tensor,
    use_aux_heads: bool = True,
):
    pol_logits, pred_value, pred_own, pred_score = model(features)

    # Policy soft cross-entropy
    log_probs = F.log_softmax(pol_logits, dim=-1)
    pol_loss = -(target_policy * log_probs).sum(dim=-1).mean()

    # Value MSE
    val_loss = F.mse_loss(pred_value, target_value)

    if use_aux_heads:
        own_loss = F.mse_loss(pred_own, target_ownership)
        scr_loss = F.smooth_l1_loss(pred_score, target_score)
        total = pol_loss + 1.5 * val_loss + 1.5 * own_loss + 0.5 * scr_loss
    else:
        own_loss = torch.zeros((), device=features.device)
        scr_loss = torch.zeros((), device=features.device)
        total = pol_loss + 1.5 * val_loss

    return total, {
        "loss_total": float(total.item()),
        "loss_policy": float(pol_loss.item()),
        "loss_value": float(val_loss.item()),
        "loss_ownership": float(own_loss.item()),
        "loss_score": float(scr_loss.item()),
    }


def default_komi(board_size: int) -> float:
    if board_size == 5:
        return 2.5
    if board_size == 7:
        return 7.5
    if board_size == 9:
        return 7.5
    return 7.5


def default_temp_drop(board_size: int) -> int:
    if board_size <= 5:
        return 8
    if board_size <= 7:
        return 14
    return 20


def train(args: argparse.Namespace):
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    metrics_path = os.path.join(args.run_dir, "metrics.jsonl")

    board_size = args.board_size
    komi = args.komi if args.komi is not None else default_komi(board_size)
    temp_drop = args.temp_drop_move if args.temp_drop_move is not None else default_temp_drop(board_size)
    use_aux = not args.vanilla
    use_gpool = not args.vanilla

    mcts_cfg = MCTSConfig(
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        p_full=1.0 if args.vanilla else args.p_full,
        temp_drop_move=temp_drop,
        temp_high=1.0,
        temp_low=0.1,
        use_playout_cap=not args.vanilla,
        use_forced_playouts=not args.vanilla,
        use_fpu=not args.vanilla,
        use_dirichlet=True,
    )

    model = AlphaZeroNet.from_preset(
        board_size=board_size,
        preset=args.preset,
        use_aux_heads=use_aux,
        use_gpool=use_gpool,
    )
    if args.resume:
        model, _ = load_checkpoint(args.resume, eval_mode=False)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    replay = ReplayBuffer(
        board_size=board_size,
        max_size=args.buffer_size,
        min_window=args.min_window,
        seed=args.seed,
    )

    selfplay = BatchedSelfPlay(
        board_size=board_size,
        komi=komi,
        batch_games=args.batch_games,
        config=mcts_cfg,
        seed=args.seed,
    )

    # Save initial checkpoint for progression benchmarking
    init_path = os.path.join(ckpt_dir, "iter_000.pt")
    save_checkpoint(init_path, model, optimizer, {"iter": 0, "komi": komi, "games": 0})
    save_checkpoint(os.path.join(ckpt_dir, "best.pt"), model, optimizer, {"iter": 0, "komi": komi, "games": 0})

    config_log = {
        "board_size": board_size,
        "preset": args.preset,
        "params": model.num_parameters(),
        "komi": komi,
        "vanilla": args.vanilla,
        "full_sims": args.full_sims,
        "fast_sims": args.fast_sims,
        "p_full": mcts_cfg.p_full,
        "batch_games": args.batch_games,
        "channels_last": args.channels_last,
        "train_batch_size": args.train_batch_size,
        "lr": args.lr,
        "lr_min": args.lr_min,
        "time_budget_min": args.time_budget_min,
        "num_games": args.num_games,
        "threads": args.threads,
    }
    with open(os.path.join(args.run_dir, "config.json"), "w") as f:
        json.dump(config_log, f, indent=2)

    print(
        f"[train] {board_size}x{board_size} | preset={args.preset} ({model.num_parameters():,} params) | "
        f"komi={komi} | katago={'OFF' if args.vanilla else 'ON'} | "
        f"full={args.full_sims} fast={args.fast_sims} p_full={mcts_cfg.p_full} | "
        f"batch_games={args.batch_games} cl={args.channels_last} | run_dir={args.run_dir}",
        flush=True,
    )

    t_start = time.time()
    time_budget_sec = args.time_budget_min * 60.0 if args.time_budget_min else None
    iteration = 0
    total_grad_steps = 0
    prev_games = 0
    prev_evals = 0
    prev_samples = 0

    def lr_for_progress(frac: float) -> float:
        frac = max(0.0, min(1.0, frac))
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))

    while True:
        elapsed = time.time() - t_start
        stats_now = selfplay.get_stats()
        if time_budget_sec is not None and elapsed >= time_budget_sec and iteration > 0:
            break
        if args.num_games is not None and stats_now["games_finished"] >= args.num_games:
            break

        iteration += 1
        t_iter = time.time()

        # 1. Self-play generation phase
        model.eval()
        sp_target = args.samples_per_iter
        collected = 0
        evals_iter = 0
        games_start = stats_now["games_finished"]
        evals_start = stats_now["total_evals"]

        with torch.inference_mode():
            while collected < sp_target:
                feats_np, k = selfplay.step()
                if k > 0:
                    x = torch.from_numpy(feats_np)
                    if args.channels_last:
                        x = x.to(memory_format=torch.channels_last)
                    logits, values, _, _ = model(x)
                    selfplay.apply_evals(logits.numpy(), values.numpy(), k)
                    evals_iter += k
                else:
                    # Safety guard
                    break

                ready = selfplay.num_ready_samples()
                if ready >= args.pop_threshold or (collected + ready >= sp_target):
                    popped = selfplay.pop_samples(max_count=ready)
                    if popped is not None:
                        replay.add_batch(*popped)
                        collected += popped[0].shape[0]

                # Respect time budget during long self-play iterations if we have enough samples
                if time_budget_sec is not None and (time.time() - t_start) >= time_budget_sec and collected >= args.train_batch_size:
                    break

        t_sp = time.time() - t_iter
        stats_after = selfplay.get_stats()
        new_games = stats_after["games_finished"] - games_start
        evals_per_sec = evals_iter / max(1e-6, t_sp)

        # 2. Training phase
        t_tr_start = time.time()
        loss_accum = {
            "loss_total": 0.0,
            "loss_policy": 0.0,
            "loss_value": 0.0,
            "loss_ownership": 0.0,
            "loss_score": 0.0,
        }
        grad_steps_iter = 0
        current_lr = args.lr

        if replay.size >= args.min_train_samples:
            model.train()
            if time_budget_sec is not None:
                prog = (time.time() - t_start) / time_budget_sec
            elif args.num_games is not None:
                prog = stats_after["games_finished"] / max(1, args.num_games)
            else:
                prog = 0.0
            current_lr = lr_for_progress(prog)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            # Ratio of training samples to new self-play samples (replay ratio)
            n_steps = max(args.min_steps_per_iter, int(math.ceil(collected * args.train_ratio / args.train_batch_size)))
            n_steps = min(n_steps, args.max_steps_per_iter)

            for _ in range(n_steps):
                fb, pb, vb, ob, sb = replay.sample_batch(args.train_batch_size, augment=True)
                optimizer.zero_grad(set_to_none=True)
                loss, ldict = compute_loss(
                    model,
                    torch.from_numpy(fb),
                    torch.from_numpy(pb),
                    torch.from_numpy(vb),
                    torch.from_numpy(ob),
                    torch.from_numpy(sb),
                    use_aux_heads=use_aux,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                for k_l, v_l in ldict.items():
                    loss_accum[k_l] += v_l
                grad_steps_iter += 1
                total_grad_steps += 1

            for k_l in loss_accum:
                loss_accum[k_l] /= max(1, grad_steps_iter)

        t_tr = time.time() - t_tr_start
        total_elapsed = time.time() - t_start

        meta = {
            "iter": iteration,
            "elapsed_sec": round(total_elapsed, 2),
            "komi": komi,
            "games_finished": stats_after["games_finished"],
            "total_samples": stats_after["total_samples"],
            "total_evals": stats_after["total_evals"],
            "grad_steps": total_grad_steps,
        }
        save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), model, optimizer, meta)

        record = {
            "iter": iteration,
            "elapsed_sec": round(total_elapsed, 2),
            "sp_sec": round(t_sp, 2),
            "tr_sec": round(t_tr, 2),
            "evals_iter": evals_iter,
            "evals_per_sec": round(evals_per_sec, 1),
            "new_games": new_games,
            "games_total": stats_after["games_finished"],
            "black_win_pct": round(stats_after["black_wins"] / max(1, stats_after["games_finished"]), 3),
            "samples_new": collected,
            "samples_total": stats_after["total_samples"],
            "buffer_size": replay.size,
            "buffer_window": replay.effective_window(),
            "grad_steps_iter": grad_steps_iter,
            "grad_steps_total": total_grad_steps,
            "lr": round(current_lr, 6),
            **{k_l: round(v_l, 4) for k_l, v_l in loss_accum.items()},
        }

        # 3. Periodic checkpoint & quick strength check
        if args.save_every > 0 and iteration % args.save_every == 0:
            p = os.path.join(ckpt_dir, f"iter_{iteration:03d}.pt")
            save_checkpoint(p, model, optimizer, meta)

        if args.eval_every > 0 and iteration % args.eval_every == 0:
            model.eval()
            ev_player = MCTSPlayer(model, num_sims=args.eval_sims, batch_size=8)
            vs_pm = evaluate_vs_pure_mcts(
                ev_player,
                board_size=board_size,
                komi=komi,
                num_games=args.eval_games,
                pure_sims=args.eval_pure_sims,
                seed=1000 + iteration * 13,
            )
            record["eval_vs_pure_wr"] = round(vs_pm["winrate"], 3)
            record["eval_vs_pure_wld"] = f"{vs_pm['wins']}-{vs_pm['losses']}-{vs_pm['draws']}"
            # Save best.pt against latest best checkpoint via arena? Also snapshot milestone
            p = os.path.join(ckpt_dir, f"iter_{iteration:03d}.pt")
            if not os.path.exists(p):
                save_checkpoint(p, model, optimizer, meta)
            save_checkpoint(os.path.join(ckpt_dir, "best.pt"), model, optimizer, meta)

        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        eval_str = ""
        if "eval_vs_pure_wr" in record:
            eval_str = f" | vsPure{args.eval_pure_sims}={record['eval_vs_pure_wld']} ({record['eval_vs_pure_wr']*100:.0f}%)"
        print(
            f"it={iteration:02d} t={total_elapsed:5.1f}s | "
            f"g={stats_after['games_finished']:4d} (+{new_games:2d}) s={collected:4d} "
            f"ev/s={evals_per_sec:6.0f} | "
            f"L={record['loss_total']:.3f} (p={record['loss_policy']:.3f} v={record['loss_value']:.3f} "
            f"o={record['loss_ownership']:.3f} sc={record['loss_score']:.3f}) | "
            f"lr={current_lr:.5f}{eval_str}",
            flush=True,
        )

    final_path = os.path.join(ckpt_dir, "final.pt")
    stats_end = selfplay.get_stats()
    save_checkpoint(
        final_path,
        model,
        optimizer,
        {
            "iter": iteration,
            "elapsed_sec": round(time.time() - t_start, 2),
            "komi": komi,
            "games_finished": stats_end["games_finished"],
            "total_samples": stats_end["total_samples"],
            "total_evals": stats_end["total_evals"],
            "grad_steps": total_grad_steps,
        },
    )
    print(f"[train] Done! Saved {final_path} ({stats_end['games_finished']} games, {stats_end['total_evals']:,} evals).", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train mini-alphazero-go via self-play.")
    p.add_argument("--board-size", type=int, default=5)
    p.add_argument("--preset", type=str, default="tiny", choices=["tiny", "small", "medium"])
    p.add_argument("--komi", type=float, default=None)
    p.add_argument("--vanilla", action="store_true", help="Disable KataGo tricks (for ablation)")
    p.add_argument("--num-games", type=int, default=None)
    p.add_argument("--time-budget-min", type=float, default=None)
    p.add_argument("--batch-games", type=int, default=32)
    p.add_argument("--full-sims", type=int, default=128)
    p.add_argument("--fast-sims", type=int, default=24)
    p.add_argument("--p-full", type=float, default=0.25)
    p.add_argument("--temp-drop-move", type=int, default=None)
    p.add_argument("--samples-per-iter", type=int, default=400)
    p.add_argument("--pop-threshold", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=40000)
    p.add_argument("--min-window", type=int, default=4000)
    p.add_argument("--min-train-samples", type=int, default=256)
    p.add_argument("--train-batch-size", type=int, default=64)
    p.add_argument("--train-ratio", type=float, default=4.0, help="Target sample reads per new sample")
    p.add_argument("--min-steps-per-iter", type=int, default=16)
    p.add_argument("--max-steps-per-iter", type=int, default=80)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-min", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--channels-last", action="store_true", help="Use NHWC memory format for faster CPU convs")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-sims", type=int, default=64)
    p.add_argument("--eval-games", type=int, default=10)
    p.add_argument("--eval-pure-sims", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
