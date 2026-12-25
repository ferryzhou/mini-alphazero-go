"""Benchmarking suite: Model vs Model (BatchedArena), Random, Pure MCTS, and GNU Go."""

from __future__ import annotations

import math
import shutil
import subprocess
from typing import Dict, List, Optional

import numpy as np
import torch

from .engine import BLACK, BatchedArena, GoBoard, MCTSPlayer, PureMCTSPlayer, WHITE
from .gtp import action_to_gtp, action_to_sgf, gtp_to_action


def find_gnugo() -> Optional[str]:
    found = shutil.which("gnugo")
    if found:
        return found
    for candidate in ("/usr/games/gnugo", "/usr/local/bin/gnugo"):
        try:
            res = subprocess.run([candidate, "--version"], capture_output=True, timeout=5)
            if res.returncode == 0:
                return candidate
        except OSError:
            continue
    return None


def winrate_to_elo(wr: float) -> float:
    wr = max(1e-3, min(1.0 - 1e-3, wr))
    return -400.0 * math.log10((1.0 / wr) - 1.0)


class RandomPlayer:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def select_move(self, board: GoBoard) -> int:
        mask = board.get_legal_mask()
        # Avoid passing immediately if on-board moves exist (still allow with small prob)
        on_board = np.nonzero(mask[:-1])[0]
        if len(on_board) > 0 and self.rng.random() > 0.05:
            return int(self.rng.choice(on_board))
        legal = np.nonzero(mask)[0]
        return int(self.rng.choice(legal))


class GnuGoGTPClient:
    """Thin subprocess wrapper talking GTP v2 to GNU Go with Chinese rules."""

    def __init__(self, board_size: int, komi: float, level: int = 1, gnugo_path: Optional[str] = None):
        exe = gnugo_path or find_gnugo()
        if not exe:
            raise RuntimeError("gnugo binary not found. Install gnugo or check /usr/games/gnugo.")
        self.board_size = int(board_size)
        self.komi = float(komi)
        self.level = int(level)
        self.proc = subprocess.Popen(
            [
                exe,
                "--mode",
                "gtp",
                "--chinese-rules",
                "--boardsize",
                str(self.board_size),
                "--komi",
                str(self.komi),
                "--level",
                str(self.level),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._cmd("clear_board")

    def _cmd(self, command: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        lines: List[str] = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"GNU Go closed unexpectedly on command: {command}")
            stripped = line.rstrip("\n")
            if stripped == "":
                if lines:
                    break
                continue
            lines.append(stripped)
        full = "\n".join(lines)
        if not full.startswith("="):
            raise RuntimeError(f"GNU Go error on '{command}': {full}")
        return full[1:].strip()

    def play(self, color: int, action: int):
        c_str = "black" if color == BLACK else "white"
        v_str = action_to_gtp(action, self.board_size)
        self._cmd(f"play {c_str} {v_str}")

    def genmove(self, color: int) -> int:
        c_str = "black" if color == BLACK else "white"
        resp = self._cmd(f"genmove {c_str}")
        if resp.lower() == "resign":
            return -1
        act = gtp_to_action(resp, self.board_size)
        if act is None:
            return self.board_size * self.board_size
        return act

    def close(self):
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


@torch.inference_mode()
def evaluate_arena(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    board_size: int,
    komi: float,
    num_games: int = 20,
    batch_games: int = 16,
    sims_a: int = 64,
    sims_b: int = 64,
    seed: int = 123,
) -> dict:
    """Fast parallel evaluation between Model A and Model B using C++ BatchedArena."""
    model_a.eval()
    model_b.eval()
    arena = BatchedArena(
        board_size=board_size,
        komi=komi,
        total_games=num_games,
        batch_games=batch_games,
        sims_a=sims_a,
        sims_b=sims_b,
        seed=seed,
    )
    while not arena.done:
        fa, ka, fb, kb = arena.step()
        if ka > 0:
            pa, va, _, _ = model_a(torch.from_numpy(fa))
            arena.apply_evals(0, pa.numpy(), va.numpy(), ka)
        if kb > 0:
            pb, vb, _, _ = model_b(torch.from_numpy(fb))
            arena.apply_evals(1, pb.numpy(), vb.numpy(), kb)
        if ka == 0 and kb == 0 and not arena.done:
            break

    res = arena.get_results()
    total = max(1, res["finished"])
    wr = (res["wins_a"] + 0.5 * res["draws"]) / total
    res["winrate_a"] = wr
    res["elo_diff"] = winrate_to_elo(wr)
    return res


def play_single_game_recorded(
    black_fn,
    white_fn,
    board_size: int,
    komi: float,
    black_name: str = "Black",
    white_name: str = "White",
    record_ownership_model: Optional[torch.nn.Module] = None,
    gnugo_client: Optional[GnuGoGTPClient] = None,
    model_color_for_gnugo: int = BLACK,
) -> dict:
    """Play one game and return full structured record + SGF for replay visualization."""
    board = GoBoard(board_size=board_size, komi=komi)
    moves: List[dict] = []
    resigned_by = 0

    while not board.is_game_over:
        color = board.to_play
        fn = black_fn if color == BLACK else white_fn
        info = fn(board)
        if isinstance(info, dict):
            act = int(info["move"])
            winrate_black = None
            rv = info.get("root_value")
            if rv is not None:
                # rv is from `color` perspective in [-1, 1] -> convert to Black winrate [0, 1]
                winrate_black = float((rv if color == BLACK else -rv) * 0.5 + 0.5)
            visits = info.get("visits")
            top_moves = []
            if visits is not None:
                v_sum = float(np.sum(visits))
                order = np.argsort(-visits)[:5]
                for idx in order:
                    if visits[idx] <= 0:
                        break
                    top_moves.append(
                        {
                            "coord": action_to_gtp(int(idx), board_size),
                            "action": int(idx),
                            "visits": int(visits[idx]),
                            "prob": round(float(visits[idx] / v_sum), 4) if v_sum > 0 else 0.0,
                        }
                    )
        else:
            act = int(info)
            winrate_black = None
            top_moves = []

        if act < 0:
            resigned_by = color
            break

        if not board.play(act):
            act = board.pass_action
            board.play(act)

        moves.append(
            {
                "move_num": board.move_count,
                "color": "B" if color == BLACK else "W",
                "action": act,
                "coord": action_to_gtp(act, board_size),
                "sgf": action_to_sgf(act, board_size),
                "winrate_black": round(winrate_black, 4) if winrate_black is not None else None,
                "top_moves": top_moves,
            }
        )

    winner, ownership, b_score, w_score = board.compute_score_and_ownership()
    if resigned_by != 0:
        winner = WHITE if resigned_by == BLACK else BLACK
        result_str = f"{'W' if winner == WHITE else 'B'}+R"
    else:
        diff = b_score - w_score
        if winner == BLACK:
            result_str = f"B+{diff:.1f}"
        elif winner == WHITE:
            result_str = f"W+{-diff:.1f}"
        else:
            result_str = "0"

    sgf_moves = "".join(f";{m['color']}[{m['sgf']}]" for m in moves)
    sgf = f"(;GM[1]FF[4]SZ[{board_size}]KM[{komi}]RU[Chinese]PB[{black_name}]PW[{white_name}]RE[{result_str}]{sgf_moves})"

    return {
        "board_size": board_size,
        "komi": komi,
        "black_name": black_name,
        "white_name": white_name,
        "winner": "B" if winner == BLACK else ("W" if winner == WHITE else "D"),
        "result": result_str,
        "black_score": round(b_score, 2),
        "white_score": round(w_score, 2),
        "num_moves": len(moves),
        "final_ownership": ownership.tolist(),
        "moves": moves,
        "sgf": sgf,
    }


def evaluate_vs_random(
    player: MCTSPlayer,
    board_size: int,
    komi: float,
    num_games: int = 20,
    seed: int = 0,
    save_games: int = 0,
) -> dict:
    wins = losses = draws = 0
    saved: List[dict] = []
    for gi in range(num_games):
        model_is_black = (gi % 2 == 0)
        rnd = RandomPlayer(seed=seed + gi * 17 + 1)
        m_fn = lambda b: player.search(b)
        r_fn = lambda b, _r=rnd: _r.select_move(b)
        rec = play_single_game_recorded(
            m_fn if model_is_black else r_fn,
            r_fn if model_is_black else m_fn,
            board_size=board_size,
            komi=komi,
            black_name="AlphaZero" if model_is_black else "Random",
            white_name="Random" if model_is_black else "AlphaZero",
        )
        m_char = "B" if model_is_black else "W"
        if rec["winner"] == m_char:
            wins += 1
        elif rec["winner"] == "D":
            draws += 1
        else:
            losses += 1
        if len(saved) < save_games:
            saved.append(rec)
    wr = (wins + 0.5 * draws) / max(1, num_games)
    return {"wins": wins, "losses": losses, "draws": draws, "games": num_games, "winrate": wr, "saved_games": saved}


def evaluate_vs_pure_mcts(
    player: MCTSPlayer,
    board_size: int,
    komi: float,
    num_games: int = 20,
    pure_sims: int = 100,
    seed: int = 0,
    save_games: int = 0,
) -> dict:
    wins = losses = draws = 0
    saved: List[dict] = []
    for gi in range(num_games):
        model_is_black = (gi % 2 == 0)
        pm = PureMCTSPlayer(num_sims=pure_sims, seed=seed + gi * 31 + 7)
        m_fn = lambda b: player.search(b)
        p_fn = lambda b, _p=pm: _p.select_move(b)
        rec = play_single_game_recorded(
            m_fn if model_is_black else p_fn,
            p_fn if model_is_black else m_fn,
            board_size=board_size,
            komi=komi,
            black_name="AlphaZero" if model_is_black else f"PureMCTS-{pure_sims}",
            white_name=f"PureMCTS-{pure_sims}" if model_is_black else "AlphaZero",
        )
        m_char = "B" if model_is_black else "W"
        if rec["winner"] == m_char:
            wins += 1
        elif rec["winner"] == "D":
            draws += 1
        else:
            losses += 1
        if len(saved) < save_games:
            saved.append(rec)
    wr = (wins + 0.5 * draws) / max(1, num_games)
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "games": num_games,
        "pure_sims": pure_sims,
        "winrate": wr,
        "saved_games": saved,
    }


def evaluate_vs_gnugo(
    player: MCTSPlayer,
    board_size: int,
    komi: float,
    level: int = 1,
    num_games: int = 10,
    save_games: int = 0,
) -> dict:
    wins = losses = draws = 0
    b_wins = w_wins = 0
    saved: List[dict] = []
    exe = find_gnugo()
    if not exe:
        raise RuntimeError("gnugo not found")

    for gi in range(num_games):
        model_is_black = (gi % 2 == 0)
        gnugo = GnuGoGTPClient(board_size=board_size, komi=komi, level=level, gnugo_path=exe)
        board = GoBoard(board_size=board_size, komi=komi)
        moves: List[dict] = []
        resigned_by = 0
        try:
            while not board.is_game_over:
                color = board.to_play
                is_model = (color == BLACK) == model_is_black
                if is_model:
                    info = player.search(board)
                    act = int(info["move"])
                    if not board.is_legal(act):
                        act = board.pass_action
                    rv = info.get("root_value")
                    winrate_black = float((rv if color == BLACK else -rv) * 0.5 + 0.5) if rv is not None else None
                    visits = info["visits"]
                    v_sum = float(np.sum(visits))
                    order = np.argsort(-visits)[:5]
                    top_moves = []
                    for idx in order:
                        if visits[idx] <= 0:
                            break
                        top_moves.append(
                            {
                                "coord": action_to_gtp(int(idx), board_size),
                                "action": int(idx),
                                "visits": int(visits[idx]),
                                "prob": round(float(visits[idx] / v_sum), 4) if v_sum > 0 else 0.0,
                            }
                        )
                    board.play(act)
                    gnugo.play(color, act)
                else:
                    act = gnugo.genmove(color)
                    winrate_black = None
                    top_moves = []
                    if act < 0:
                        resigned_by = color
                        break
                    if not board.play(act):
                        act = board.pass_action
                        board.play(act)

                moves.append(
                    {
                        "move_num": board.move_count,
                        "color": "B" if color == BLACK else "W",
                        "action": act,
                        "coord": action_to_gtp(act, board_size),
                        "sgf": action_to_sgf(act, board_size),
                        "winrate_black": round(winrate_black, 4) if winrate_black is not None else None,
                        "top_moves": top_moves,
                    }
                )
        finally:
            gnugo.close()

        winner, ownership, bs, ws = board.compute_score_and_ownership()
        if resigned_by != 0:
            winner = WHITE if resigned_by == BLACK else BLACK
            res_str = f"{'W' if winner == WHITE else 'B'}+R"
        else:
            diff = bs - ws
            res_str = f"B+{diff:.1f}" if winner == BLACK else (f"W+{-diff:.1f}" if winner == WHITE else "0")

        model_color = BLACK if model_is_black else WHITE
        if winner == model_color:
            wins += 1
            if model_is_black:
                b_wins += 1
            else:
                w_wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

        black_name = "AlphaZero" if model_is_black else f"GNU Go L{level}"
        white_name = f"GNU Go L{level}" if model_is_black else "AlphaZero"
        sgf_moves = "".join(f";{m['color']}[{m['sgf']}]" for m in moves)
        rec = {
            "board_size": board_size,
            "komi": komi,
            "black_name": black_name,
            "white_name": white_name,
            "winner": "B" if winner == BLACK else ("W" if winner == WHITE else "D"),
            "result": res_str,
            "black_score": round(bs, 2),
            "white_score": round(ws, 2),
            "num_moves": len(moves),
            "final_ownership": ownership.tolist(),
            "moves": moves,
            "sgf": f"(;GM[1]FF[4]SZ[{board_size}]KM[{komi}]RU[Chinese]PB[{black_name}]PW[{white_name}]RE[{res_str}]{sgf_moves})",
        }
        if len(saved) < save_games:
            saved.append(rec)

    wr = (wins + 0.5 * draws) / max(1, num_games)
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "b_wins": b_wins,
        "w_wins": w_wins,
        "games": num_games,
        "level": level,
        "winrate": wr,
        "saved_games": saved,
    }
