"""Interactive terminal CLI to play Go against any trained mini-alphazero-go checkpoint."""

from __future__ import annotations

import argparse

import numpy as np

from .engine import BLACK, GoBoard, MCTSPlayer, WHITE
from .gtp import action_to_gtp, gtp_to_action
from .model import load_checkpoint


def format_ownership_map(own: np.ndarray) -> str:
    n = own.shape[0]
    lines = ["Ownership estimate (+ = Black, - = White):"]
    for r in range(n - 1, -1, -1):
        row_s = []
        for c in range(n):
            v = own[r, c]
            if v > 0.5:
                row_s.append("X")
            elif v > 0.15:
                row_s.append("x")
            elif v < -0.5:
                row_s.append("O")
            elif v < -0.15:
                row_s.append("o")
            else:
                row_s.append(".")
        lines.append(f"{r+1:2d} " + " ".join(row_s))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Play human vs mini-alphazero-go in the terminal.")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--color", default="black", choices=["black", "white"], help="Your color")
    p.add_argument("--sims", type=int, default=128, help="MCTS simulations per AI move")
    p.add_argument("--komi", type=float, default=None, help="Override komi")
    p.add_argument("--show-ownership", action="store_true", help="Print AI ownership map each turn")
    args = p.parse_args()

    model, meta = load_checkpoint(args.checkpoint, eval_mode=True)
    n = model.board_size
    komi = args.komi if args.komi is not None else float(meta.get("komi", 2.5 if n == 5 else 7.5))
    human_color = BLACK if args.color == "black" else WHITE
    board = GoBoard(board_size=n, komi=komi)
    player = MCTSPlayer(model, num_sims=args.sims, batch_size=8)

    print(f"Loaded {args.checkpoint} ({n}x{n}, komi={komi}, sims={args.sims})")
    print("Enter moves like 'C3', 'pass', or 'quit'.\n")

    while not board.is_game_over:
        print(board.render())
        if board.to_play == human_color:
            while True:
                raw = input("Your move> ").strip()
                if raw.lower() in ("quit", "exit"):
                    return
                act = gtp_to_action(raw, n)
                if act is not None and board.is_legal(act):
                    board.play(act)
                    break
                print("Illegal or invalid move. Try again (e.g. C3 or pass).")
        else:
            info = player.search(board)
            act = info["move"]
            wr = (info["root_value"] * 0.5 + 0.5) * 100.0
            visits = info["visits"]
            top = np.argsort(-visits)[:5]
            top_str = ", ".join(
                f"{action_to_gtp(int(i), n)}({int(visits[i])})" for i in top if visits[i] > 0
            )
            print(
                f"\nAI plays {action_to_gtp(act, n)} | winrate={wr:.1f}% | "
                f"est_score={info['score']:+.1f} | top: {top_str}"
            )
            if args.show_ownership:
                # Ownership head predicts from side-to-play perspective
                own_black = info["ownership"] if board.to_play == BLACK else -info["ownership"]
                print(format_ownership_map(own_black))
            print()
            board.play(act)

    print(board.render())
    winner, _, bs, ws = board.compute_score_and_ownership()
    w_str = "Black" if winner == BLACK else ("White" if winner == WHITE else "Draw")
    print(f"Game over! Black={bs:.1f}, White={ws:.1f} -> Winner: {w_str}")


if __name__ == "__main__":
    main()
