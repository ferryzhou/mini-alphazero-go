"""GTP v2 engine and coordinate conversion utilities for mini-alphazero-go."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from .engine import BLACK, GoBoard, MCTSPlayer, WHITE
from .model import load_checkpoint

GTP_COLS = "ABCDEFGHJKLMNOPQRST"


def action_to_gtp(action: int, board_size: int) -> str:
    """Convert flat action index (0..N*N) to GTP coordinate ('A1'..'T19' or 'pass')."""
    if action < 0 or action >= board_size * board_size:
        return "pass"
    r = action // board_size
    c = action % board_size
    return f"{GTP_COLS[c]}{r + 1}"


def gtp_to_action(vertex: str, board_size: int) -> Optional[int]:
    """Convert GTP coordinate ('A1', 'd4', 'pass') to flat action index, or None if invalid."""
    s = vertex.strip().upper()
    if s == "PASS":
        return board_size * board_size
    if s == "RESIGN":
        return None
    if len(s) < 2:
        return None
    col_char = s[0]
    row_str = s[1:]
    if col_char not in GTP_COLS[:board_size]:
        return None
    try:
        row = int(row_str) - 1
    except ValueError:
        return None
    if row < 0 or row >= board_size:
        return None
    col = GTP_COLS.index(col_char)
    return row * board_size + col


def action_to_sgf(action: int, board_size: int) -> str:
    """Convert flat action index to SGF coordinate (top-down 'aa'..'ss', '' for pass)."""
    if action < 0 or action >= board_size * board_size:
        return ""
    r = action // board_size  # 0 is bottom in our engine
    c = action % board_size
    sgf_row = board_size - 1 - r
    return f"{chr(ord('a') + c)}{chr(ord('a') + sgf_row)}"


class GTPEngine:
    """Minimal complete GTP v2 protocol server."""

    COMMANDS = [
        "protocol_version",
        "name",
        "version",
        "known_command",
        "list_commands",
        "boardsize",
        "clear_board",
        "komi",
        "play",
        "genmove",
        "final_score",
        "showboard",
        "quit",
    ]

    def __init__(self, player: MCTSPlayer, board_size: int = 7, komi: float = 7.5):
        self.player = player
        self.board = GoBoard(board_size=board_size, komi=komi)

    def handle_command(self, line: str) -> tuple[bool, str, bool]:
        """Process one GTP line. Returns (ok, response_text, should_quit)."""
        line = line.split("#", 1)[0].strip()
        if not line:
            return True, "", False
        parts = line.split()
        # Optional numeric ID
        if parts[0].isdigit():
            parts = parts[1:]
            if not parts:
                return True, "", False
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == "protocol_version":
            return True, "2", False
        if cmd == "name":
            return True, "mini-alphazero-go", False
        if cmd == "version":
            return True, "0.1.0", False
        if cmd == "known_command":
            known = bool(args and args[0].lower() in self.COMMANDS)
            return True, "true" if known else "false", False
        if cmd == "list_commands":
            return True, "\n".join(self.COMMANDS), False
        if cmd == "boardsize":
            if not args:
                return False, "syntax error", False
            try:
                n = int(args[0])
            except ValueError:
                return False, "invalid size", False
            if n < 5 or n > 19:
                return False, "unacceptable size", False
            self.board.reset(board_size=n, komi=self.board.komi)
            return True, "", False
        if cmd == "clear_board":
            self.board.reset(board_size=self.board.board_size, komi=self.board.komi)
            return True, "", False
        if cmd == "komi":
            if not args:
                return False, "syntax error", False
            try:
                k = float(args[0])
            except ValueError:
                return False, "syntax error", False
            self.board.reset(board_size=self.board.board_size, komi=k)
            return True, "", False
        if cmd == "play":
            if len(args) < 2:
                return False, "syntax error", False
            color_s = args[0].lower()
            expected = BLACK if color_s.startswith("b") else (WHITE if color_s.startswith("w") else 0)
            if expected == 0:
                return False, "invalid color", False
            # Handle move if color matches side to play (or allow out-of-turn cleanly?)
            act = gtp_to_action(args[1], self.board.board_size)
            if act is None:
                return False, "illegal move", False
            if not self.board.play(act):
                return False, "illegal move", False
            return True, "", False
        if cmd == "genmove":
            if not args:
                return False, "syntax error", False
            if self.board.is_game_over:
                return True, "pass", False
            act = self.player.select_move(self.board)
            if not self.board.play(act):
                act = self.board.pass_action
                self.board.play(act)
            return True, action_to_gtp(act, self.board.board_size), False
        if cmd == "final_score":
            winner, _, bs, ws = self.board.compute_score_and_ownership()
            diff = bs - ws
            if abs(diff) < 1e-5:
                return True, "0", False
            return True, f"B+{diff:.1f}" if winner == BLACK else f"W+{-diff:.1f}", False
        if cmd == "showboard":
            return True, "\n" + self.board.render(), False
        if cmd == "quit":
            return True, "", True
        return False, "unknown command", False

    def run_stdio(self):
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            parts = raw.split()
            cmd_id = parts[0] if parts[0].isdigit() else ""
            ok, resp, should_quit = self.handle_command(raw)
            prefix = "=" if ok else "?"
            sys.stdout.write(f"{prefix}{cmd_id} {resp}\n\n" if resp else f"{prefix}{cmd_id}\n\n")
            sys.stdout.flush()
            if should_quit:
                break


def main():
    parser = argparse.ArgumentParser(description="Run mini-alphazero-go as a GTP v2 engine.")
    parser.add_argument("--checkpoint", required=True, help="Path to model .pt checkpoint")
    parser.add_argument("--sims", type=int, default=128, help="MCTS simulations per move")
    parser.add_argument("--batch-size", type=int, default=8, help="MCTS leaf eval batch size")
    parser.add_argument("--komi", type=float, default=None, help="Override komi")
    args = parser.parse_args()

    model, meta = load_checkpoint(args.checkpoint, eval_mode=True)
    n = model.board_size
    komi = args.komi if args.komi is not None else float(meta.get("komi", 2.5 if n == 5 else 7.5))
    player = MCTSPlayer(model, num_sims=args.sims, batch_size=args.batch_size)
    GTPEngine(player, board_size=n, komi=komi).run_stdio()


if __name__ == "__main__":
    main()
