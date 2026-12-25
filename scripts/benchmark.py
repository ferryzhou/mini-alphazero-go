"""CPU throughput microbenchmark for batched C++ MCTS + PyTorch ResNet."""

from __future__ import annotations

import json
import os
import time

import torch

from azgo.engine import BatchedSelfPlay, MCTSConfig
from azgo.model import AlphaZeroNet


def bench_one(board_size: int, preset: str, batch_games: int, channels_last: bool, duration_sec: float = 4.0):
    torch.set_num_threads(4)
    model = AlphaZeroNet.from_preset(board_size=board_size, preset=preset)
    model.eval()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    cfg = MCTSConfig(full_sims=128, fast_sims=24, p_full=0.25, temp_drop_move=12)
    sp = BatchedSelfPlay(board_size=board_size, komi=2.5 if board_size == 5 else 7.5, batch_games=batch_games, config=cfg, seed=0)

    # Warmup
    with torch.inference_mode():
        for _ in range(5):
            feats, k = sp.step()
            if k > 0:
                x = torch.from_numpy(feats)
                if channels_last:
                    x = x.to(memory_format=torch.channels_last)
                p, v, _, _ = model(x)
                sp.apply_evals(p.numpy(), v.numpy(), k)

    stats0 = sp.get_stats()
    t0 = time.time()
    iters = 0
    nn_time = 0.0
    mcts_time = 0.0
    with torch.inference_mode():
        while (time.time() - t0) < duration_sec:
            ts = time.time()
            feats, k = sp.step()
            mcts_time += time.time() - ts
            if k <= 0:
                break
            tn = time.time()
            x = torch.from_numpy(feats)
            if channels_last:
                x = x.to(memory_format=torch.channels_last)
            p, v, _, _ = model(x)
            p_np = p.numpy()
            v_np = v.numpy()
            nn_time += time.time() - tn
            ts2 = time.time()
            sp.apply_evals(p_np, v_np, k)
            mcts_time += time.time() - ts2
            iters += 1

    elapsed = time.time() - t0
    stats1 = sp.get_stats()
    evals = stats1["total_evals"] - stats0["total_evals"]
    moves = stats1["total_moves"] - stats0["total_moves"]
    games = stats1["games_finished"] - stats0["games_finished"]
    evals_per_sec = evals / elapsed
    avg_moves_per_game = 24 if board_size == 5 else (44 if board_size == 7 else 70)
    # Estimate games/min from moves/sec when short duration finishes few full games
    moves_per_sec = moves / elapsed
    est_games_per_min = (moves_per_sec * 60.0) / avg_moves_per_game
    return {
        "board_size": board_size,
        "preset": preset,
        "params": model.num_parameters(),
        "batch_games": batch_games,
        "channels_last": channels_last,
        "evals_per_sec": round(evals_per_sec, 1),
        "moves_per_sec": round(moves_per_sec, 2),
        "games_finished": games,
        "est_games_per_min": round(est_games_per_min, 1),
        "nn_pct": round(100.0 * nn_time / max(1e-6, nn_time + mcts_time), 1),
    }


def main():
    os.makedirs("runs", exist_ok=True)
    results = []
    configs = [
        # (board_size, preset, batch_games, channels_last)
        (5, "tiny", 16, False),
        (5, "tiny", 32, False),
        (5, "tiny", 32, True),
        (5, "tiny", 64, False),
        (5, "small", 32, False),
        (7, "tiny", 16, False),
        (7, "tiny", 32, False),
        (7, "tiny", 32, True),
        (7, "tiny", 64, False),
        (7, "small", 32, False),
        (7, "small", 64, False),
        (9, "tiny", 32, False),
        (9, "small", 32, False),
    ]
    print(f"{'N':>2} {'preset':>6} {'params':>8} {'B':>3} {'CL':>3} | {'ev/s':>7} {'mv/s':>6} {'g/min*':>7} {'NN%':>5}")
    print("-" * 62)
    for n, preset, b, cl in configs:
        r = bench_one(n, preset, b, cl, duration_sec=3.5)
        results.append(r)
        print(
            f"{r['board_size']:>2} {r['preset']:>6} {r['params']:>8,} {r['batch_games']:>3} "
            f"{'Y' if r['channels_last'] else 'N':>3} | "
            f"{r['evals_per_sec']:>7.1f} {r['moves_per_sec']:>6.2f} {r['est_games_per_min']:>7.1f} {r['nn_pct']:>5.1f}",
            flush=True,
        )

    out_path = "runs/cpu_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
