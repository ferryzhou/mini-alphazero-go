"""ctypes bindings and Python wrappers for libgo_engine.so."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

EMPTY = 0
BLACK = 1
WHITE = 2
NUM_FEATURE_PLANES = 17

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgo_engine.so")


class _CMCTSConfig(ctypes.Structure):
    _fields_ = [
        ("c_init", ctypes.c_float),
        ("c_base", ctypes.c_float),
        ("fpu_reduction", ctypes.c_float),
        ("dirichlet_alpha_scale", ctypes.c_float),
        ("dirichlet_eps", ctypes.c_float),
        ("forced_playout_k", ctypes.c_float),
        ("p_full", ctypes.c_float),
        ("full_sims", ctypes.c_int),
        ("fast_sims", ctypes.c_int),
        ("temp_drop_move", ctypes.c_int),
        ("temp_high", ctypes.c_float),
        ("temp_low", ctypes.c_float),
        ("use_playout_cap", ctypes.c_int),
        ("use_forced_playouts", ctypes.c_int),
        ("use_fpu", ctypes.c_int),
        ("use_dirichlet", ctypes.c_int),
    ]


@dataclass
class MCTSConfig:
    c_init: float = 1.25
    c_base: float = 19652.0
    fpu_reduction: float = 0.2
    dirichlet_alpha_scale: float = 10.83
    dirichlet_eps: float = 0.25
    forced_playout_k: float = 2.0
    p_full: float = 0.25
    full_sims: int = 128
    fast_sims: int = 24
    temp_drop_move: int = 12
    temp_high: float = 1.0
    temp_low: float = 0.1
    use_playout_cap: bool = True
    use_forced_playouts: bool = True
    use_fpu: bool = True
    use_dirichlet: bool = True

    def to_c(self) -> _CMCTSConfig:
        return _CMCTSConfig(
            c_init=self.c_init,
            c_base=self.c_base,
            fpu_reduction=self.fpu_reduction,
            dirichlet_alpha_scale=self.dirichlet_alpha_scale,
            dirichlet_eps=self.dirichlet_eps,
            forced_playout_k=self.forced_playout_k,
            p_full=self.p_full,
            full_sims=self.full_sims,
            fast_sims=self.fast_sims,
            temp_drop_move=self.temp_drop_move,
            temp_high=self.temp_high,
            temp_low=self.temp_low,
            use_playout_cap=1 if self.use_playout_cap else 0,
            use_forced_playouts=1 if self.use_forced_playouts else 0,
            use_fpu=1 if self.use_fpu else 0,
            use_dirichlet=1 if self.use_dirichlet else 0,
        )


def _load_lib() -> ctypes.CDLL:
    if not os.path.exists(_LIB_PATH):
        raise FileNotFoundError(
            f"Shared library not found at {_LIB_PATH}. Run scripts/build_cpp.sh first."
        )
    lib = ctypes.CDLL(_LIB_PATH)
    c_vp = ctypes.c_void_p
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_cfgp = ctypes.POINTER(_CMCTSConfig)

    # GoBoard
    lib.board_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.board_create.restype = c_vp
    lib.board_destroy.argtypes = [c_vp]
    lib.board_destroy.restype = None
    lib.board_clone.argtypes = [c_vp]
    lib.board_clone.restype = c_vp
    lib.board_reset.argtypes = [c_vp, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.board_reset.restype = None
    lib.board_is_legal.argtypes = [c_vp, ctypes.c_int]
    lib.board_is_legal.restype = ctypes.c_int
    lib.board_play.argtypes = [c_vp, ctypes.c_int]
    lib.board_play.restype = ctypes.c_int
    lib.board_get_legal_mask.argtypes = [c_vp, c_u8p]
    lib.board_get_legal_mask.restype = None
    lib.board_extract_features.argtypes = [c_vp, c_fp]
    lib.board_extract_features.restype = None
    lib.board_get_grid.argtypes = [c_vp, c_i8p]
    lib.board_get_grid.restype = None
    lib.board_to_play.argtypes = [c_vp]
    lib.board_to_play.restype = ctypes.c_int
    lib.board_move_count.argtypes = [c_vp]
    lib.board_move_count.restype = ctypes.c_int
    lib.board_simple_ko.argtypes = [c_vp]
    lib.board_simple_ko.restype = ctypes.c_int
    lib.board_consecutive_passes.argtypes = [c_vp]
    lib.board_consecutive_passes.restype = ctypes.c_int
    lib.board_is_game_over.argtypes = [c_vp]
    lib.board_is_game_over.restype = ctypes.c_int
    lib.board_size.argtypes = [c_vp]
    lib.board_size.restype = ctypes.c_int
    lib.board_komi.argtypes = [c_vp]
    lib.board_komi.restype = ctypes.c_float
    lib.board_hash.argtypes = [c_vp]
    lib.board_hash.restype = ctypes.c_uint64
    lib.board_compute_score.argtypes = [c_vp, c_i8p, c_fp, c_fp]
    lib.board_compute_score.restype = ctypes.c_int
    lib.board_set_state.argtypes = [
        c_vp,
        c_i8p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.board_set_state.restype = None

    # Pure MCTS
    lib.pure_mcts_move.argtypes = [c_vp, ctypes.c_int, ctypes.c_uint32]
    lib.pure_mcts_move.restype = ctypes.c_int

    # BatchedSelfPlay
    lib.selfplay_create.argtypes = [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        c_cfgp,
        ctypes.c_uint32,
    ]
    lib.selfplay_create.restype = c_vp
    lib.selfplay_destroy.argtypes = [c_vp]
    lib.selfplay_destroy.restype = None
    lib.selfplay_step.argtypes = [c_vp, c_fp]
    lib.selfplay_step.restype = ctypes.c_int
    lib.selfplay_apply_evals.argtypes = [c_vp, c_fp, c_fp, ctypes.c_int]
    lib.selfplay_apply_evals.restype = None
    lib.selfplay_num_ready_samples.argtypes = [c_vp]
    lib.selfplay_num_ready_samples.restype = ctypes.c_int
    lib.selfplay_pop_samples.argtypes = [
        c_vp,
        ctypes.c_int,
        c_fp,
        c_fp,
        c_fp,
        c_i8p,
        c_fp,
    ]
    lib.selfplay_pop_samples.restype = ctypes.c_int
    lib.selfplay_get_stats.argtypes = [
        c_vp,
        c_i64p,
        c_i64p,
        c_i64p,
        c_i64p,
        c_i64p,
        c_i64p,
        c_i64p,
    ]
    lib.selfplay_get_stats.restype = None

    # SingleSearch
    lib.search_create.argtypes = [c_cfgp, ctypes.c_uint32]
    lib.search_create.restype = c_vp
    lib.search_destroy.argtypes = [c_vp]
    lib.search_destroy.restype = None
    lib.search_init.argtypes = [c_vp, c_vp]
    lib.search_init.restype = None
    lib.search_step_batch.argtypes = [c_vp, ctypes.c_int, c_fp]
    lib.search_step_batch.restype = ctypes.c_int
    lib.search_apply_batch.argtypes = [c_vp, c_fp, c_fp, ctypes.c_int]
    lib.search_apply_batch.restype = None
    lib.search_best_move.argtypes = [c_vp]
    lib.search_best_move.restype = ctypes.c_int
    lib.search_get_root_stats.argtypes = [c_vp, c_fp, c_fp, c_fp]
    lib.search_get_root_stats.restype = None
    lib.search_root_value.argtypes = [c_vp]
    lib.search_root_value.restype = ctypes.c_float

    # Test helper
    lib.test_tree_policy_target.argtypes = [
        c_vp,
        c_fp,
        c_i32p,
        c_fp,
        ctypes.c_float,
        c_cfgp,
        ctypes.c_int,
        c_fp,
    ]
    lib.test_tree_policy_target.restype = None

    # BatchedArena
    lib.arena_create.argtypes = [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_cfgp,
        ctypes.c_uint32,
    ]
    lib.arena_create.restype = c_vp
    lib.arena_destroy.argtypes = [c_vp]
    lib.arena_destroy.restype = None
    lib.arena_step.argtypes = [c_vp, c_fp, c_ip, c_fp, c_ip]
    lib.arena_step.restype = None
    lib.arena_apply_evals.argtypes = [c_vp, ctypes.c_int, c_fp, c_fp, ctypes.c_int]
    lib.arena_apply_evals.restype = None
    lib.arena_done.argtypes = [c_vp]
    lib.arena_done.restype = ctypes.c_int
    lib.arena_get_results.argtypes = [c_vp, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
    lib.arena_get_results.restype = None

    return lib


_LIB = _load_lib()


def _as_fp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _as_i8p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _as_u8p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _as_i32p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


class GoBoard:
    """Fast C++-backed Go board (Tromp-Taylor / Chinese rules)."""

    def __init__(self, board_size: int = 7, komi: float = 7.5, max_moves: int = -1, _ptr=None):
        if _ptr is not None:
            self._ptr = _ptr
        else:
            self._ptr = _LIB.board_create(int(board_size), float(komi), int(max_moves))
        self.board_size = int(_LIB.board_size(self._ptr))
        self.num_cells = self.board_size * self.board_size
        self.pass_action = self.num_cells
        self.num_actions = self.num_cells + 1
        self.komi = float(_LIB.board_komi(self._ptr))

    def __del__(self):
        if getattr(self, "_ptr", None):
            _LIB.board_destroy(self._ptr)
            self._ptr = None

    def clone(self) -> "GoBoard":
        return GoBoard(_ptr=_LIB.board_clone(self._ptr))

    def reset(self, board_size: Optional[int] = None, komi: Optional[float] = None, max_moves: int = -1):
        n = self.board_size if board_size is None else int(board_size)
        k = self.komi if komi is None else float(komi)
        _LIB.board_reset(self._ptr, n, k, int(max_moves))
        self.board_size = n
        self.num_cells = n * n
        self.pass_action = self.num_cells
        self.num_actions = self.num_cells + 1
        self.komi = k

    def is_legal(self, action: int) -> bool:
        return bool(_LIB.board_is_legal(self._ptr, int(action)))

    def play(self, action: int) -> bool:
        return bool(_LIB.board_play(self._ptr, int(action)))

    def get_legal_mask(self) -> np.ndarray:
        mask = np.empty(self.num_actions, dtype=np.uint8)
        _LIB.board_get_legal_mask(self._ptr, _as_u8p(mask))
        return mask

    def extract_features(self) -> np.ndarray:
        feats = np.empty((NUM_FEATURE_PLANES, self.board_size, self.board_size), dtype=np.float32)
        _LIB.board_extract_features(self._ptr, _as_fp(feats))
        return feats

    def get_grid(self) -> np.ndarray:
        grid = np.empty((self.board_size, self.board_size), dtype=np.int8)
        _LIB.board_get_grid(self._ptr, _as_i8p(grid))
        return grid

    def set_state(
        self,
        grid: np.ndarray,
        to_play: int = BLACK,
        simple_ko: int = -1,
        consecutive_passes: int = 0,
        move_count: int = 0,
    ):
        g = np.ascontiguousarray(grid, dtype=np.int8).reshape(-1)
        assert g.size == self.num_cells
        _LIB.board_set_state(
            self._ptr, _as_i8p(g), int(to_play), int(simple_ko), int(consecutive_passes), int(move_count)
        )

    @property
    def to_play(self) -> int:
        return int(_LIB.board_to_play(self._ptr))

    @property
    def move_count(self) -> int:
        return int(_LIB.board_move_count(self._ptr))

    @property
    def simple_ko(self) -> int:
        return int(_LIB.board_simple_ko(self._ptr))

    @property
    def consecutive_passes(self) -> int:
        return int(_LIB.board_consecutive_passes(self._ptr))

    @property
    def is_game_over(self) -> bool:
        return bool(_LIB.board_is_game_over(self._ptr))

    @property
    def board_hash(self) -> int:
        return int(_LIB.board_hash(self._ptr))

    def compute_score_and_ownership(self) -> Tuple[int, np.ndarray, float, float]:
        own = np.empty((self.board_size, self.board_size), dtype=np.int8)
        b_score = ctypes.c_float(0.0)
        w_score = ctypes.c_float(0.0)
        winner = int(_LIB.board_compute_score(self._ptr, _as_i8p(own), ctypes.byref(b_score), ctypes.byref(w_score)))
        return winner, own, float(b_score.value), float(w_score.value)

    def render(self) -> str:
        cols = "ABCDEFGHJKLMNOPQRST"[: self.board_size]
        grid = self.get_grid()
        lines = ["   " + " ".join(cols)]
        for r in range(self.board_size - 1, -1, -1):
            row_label = f"{r + 1:2d}"
            syms = []
            for c in range(self.board_size):
                v = grid[r, c]
                syms.append("." if v == EMPTY else ("X" if v == BLACK else "O"))
            lines.append(f"{row_label} " + " ".join(syms) + f" {row_label}")
        lines.append("   " + " ".join(cols))
        to_p = "Black (X)" if self.to_play == BLACK else "White (O)"
        lines.append(f"Move {self.move_count} | To play: {to_p} | Komi: {self.komi}")
        return "\n".join(lines)


class BatchedSelfPlay:
    """Runs B concurrent Go self-play games with batched leaf NN evaluation."""

    def __init__(
        self,
        board_size: int,
        komi: float,
        batch_games: int,
        config: MCTSConfig,
        seed: int = 0,
    ):
        self.board_size = int(board_size)
        self.num_cells = self.board_size * self.board_size
        self.num_actions = self.num_cells + 1
        self.batch_games = int(batch_games)
        self._c_cfg = config.to_c()
        self._ptr = _LIB.selfplay_create(
            self.board_size, float(komi), self.batch_games, ctypes.byref(self._c_cfg), int(seed)
        )
        self._feat_buf = np.empty(
            (self.batch_games, NUM_FEATURE_PLANES, self.board_size, self.board_size),
            dtype=np.float32,
        )

    def __del__(self):
        if getattr(self, "_ptr", None):
            _LIB.selfplay_destroy(self._ptr)
            self._ptr = None

    def step(self) -> Tuple[np.ndarray, int]:
        k = int(_LIB.selfplay_step(self._ptr, _as_fp(self._feat_buf)))
        return self._feat_buf[:k], k

    def apply_evals(self, policy_logits: np.ndarray, values: np.ndarray, k: int):
        pl = np.ascontiguousarray(policy_logits[:k], dtype=np.float32)
        vl = np.ascontiguousarray(values[:k], dtype=np.float32)
        _LIB.selfplay_apply_evals(self._ptr, _as_fp(pl), _as_fp(vl), int(k))

    def num_ready_samples(self) -> int:
        return int(_LIB.selfplay_num_ready_samples(self._ptr))

    def pop_samples(self, max_count: int = 10000):
        avail = self.num_ready_samples()
        n = min(avail, int(max_count))
        if n <= 0:
            return None
        feats = np.empty((n, NUM_FEATURE_PLANES, self.board_size, self.board_size), dtype=np.float32)
        policies = np.empty((n, self.num_actions), dtype=np.float32)
        values = np.empty(n, dtype=np.float32)
        ownership = np.empty((n, self.board_size, self.board_size), dtype=np.int8)
        scores = np.empty(n, dtype=np.float32)
        got = int(
            _LIB.selfplay_pop_samples(
                self._ptr,
                n,
                _as_fp(feats),
                _as_fp(policies),
                _as_fp(values),
                _as_i8p(ownership),
                _as_fp(scores),
            )
        )
        return feats[:got], policies[:got], values[:got], ownership[:got], scores[:got]

    def get_stats(self) -> dict:
        gf = ctypes.c_int64()
        bw = ctypes.c_int64()
        ww = ctypes.c_int64()
        dr = ctypes.c_int64()
        ev = ctypes.c_int64()
        mv = ctypes.c_int64()
        sm = ctypes.c_int64()
        _LIB.selfplay_get_stats(
            self._ptr,
            ctypes.byref(gf),
            ctypes.byref(bw),
            ctypes.byref(ww),
            ctypes.byref(dr),
            ctypes.byref(ev),
            ctypes.byref(mv),
            ctypes.byref(sm),
        )
        return {
            "games_finished": int(gf.value),
            "black_wins": int(bw.value),
            "white_wins": int(ww.value),
            "draws": int(dr.value),
            "total_evals": int(ev.value),
            "total_moves": int(mv.value),
            "total_samples": int(sm.value),
        }


class BatchedArena:
    """Runs parallel Model A vs Model B matches with balanced colors."""

    def __init__(
        self,
        board_size: int,
        komi: float,
        total_games: int,
        batch_games: int,
        sims_a: int,
        sims_b: int,
        config: Optional[MCTSConfig] = None,
        seed: int = 123,
    ):
        self.board_size = int(board_size)
        self.batch_games = min(int(batch_games), int(total_games))
        self.num_actions = self.board_size * self.board_size + 1
        cfg = config if config is not None else MCTSConfig(
            use_playout_cap=False,
            use_forced_playouts=False,
            use_dirichlet=False,
        )
        self._c_cfg = cfg.to_c()
        self._ptr = _LIB.arena_create(
            self.board_size,
            float(komi),
            int(total_games),
            self.batch_games,
            int(sims_a),
            int(sims_b),
            ctypes.byref(self._c_cfg),
            int(seed),
        )
        self._feat_a = np.empty(
            (self.batch_games, NUM_FEATURE_PLANES, self.board_size, self.board_size),
            dtype=np.float32,
        )
        self._feat_b = np.empty(
            (self.batch_games, NUM_FEATURE_PLANES, self.board_size, self.board_size),
            dtype=np.float32,
        )

    def __del__(self):
        if getattr(self, "_ptr", None):
            _LIB.arena_destroy(self._ptr)
            self._ptr = None

    def step(self) -> Tuple[np.ndarray, int, np.ndarray, int]:
        ka = ctypes.c_int(0)
        kb = ctypes.c_int(0)
        _LIB.arena_step(
            self._ptr,
            _as_fp(self._feat_a),
            ctypes.byref(ka),
            _as_fp(self._feat_b),
            ctypes.byref(kb),
        )
        return self._feat_a[: ka.value], int(ka.value), self._feat_b[: kb.value], int(kb.value)

    def apply_evals(self, model_id: int, policy_logits: np.ndarray, values: np.ndarray, k: int):
        if k <= 0:
            return
        pl = np.ascontiguousarray(policy_logits[:k], dtype=np.float32)
        vl = np.ascontiguousarray(values[:k], dtype=np.float32)
        _LIB.arena_apply_evals(self._ptr, int(model_id), _as_fp(pl), _as_fp(vl), int(k))

    @property
    def done(self) -> bool:
        return bool(_LIB.arena_done(self._ptr))

    def get_results(self) -> dict:
        wa = ctypes.c_int()
        la = ctypes.c_int()
        dr = ctypes.c_int()
        abw = ctypes.c_int()
        aww = ctypes.c_int()
        fin = ctypes.c_int()
        _LIB.arena_get_results(
            self._ptr,
            ctypes.byref(wa),
            ctypes.byref(la),
            ctypes.byref(dr),
            ctypes.byref(abw),
            ctypes.byref(aww),
            ctypes.byref(fin),
        )
        return {
            "wins_a": int(wa.value),
            "losses_a": int(la.value),
            "draws": int(dr.value),
            "a_black_wins": int(abw.value),
            "a_white_wins": int(aww.value),
            "finished": int(fin.value),
        }


class MCTSPlayer:
    """Single-position batched MCTS player for GTP, interactive play, and benchmarking."""

    def __init__(
        self,
        model: torch.nn.Module,
        num_sims: int = 128,
        batch_size: int = 8,
        config: Optional[MCTSConfig] = None,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.model = model
        self.num_sims = int(num_sims)
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.cfg = config if config is not None else MCTSConfig(
            use_playout_cap=False,
            use_forced_playouts=False,
            use_dirichlet=False,
        )
        self._c_cfg = self.cfg.to_c()
        self._ptr = _LIB.search_create(ctypes.byref(self._c_cfg), int(seed))

    def __del__(self):
        if getattr(self, "_ptr", None):
            _LIB.search_destroy(self._ptr)
            self._ptr = None

    @torch.inference_mode()
    def search(self, board: GoBoard, num_sims: Optional[int] = None) -> dict:
        sims = self.num_sims if num_sims is None else int(num_sims)
        n = board.board_size
        na = board.num_actions
        _LIB.search_init(self._ptr, board._ptr)
        feat_buf = np.empty((self.batch_size, NUM_FEATURE_PLANES, n, n), dtype=np.float32)

        sims_done = 0
        empty_iters = 0
        while sims_done < sims and empty_iters < 4:
            req = min(self.batch_size, sims - sims_done)
            k = int(_LIB.search_step_batch(self._ptr, req, _as_fp(feat_buf)))
            if k <= 0:
                empty_iters += 1
                sims_done += req
                continue
            empty_iters = 0
            x = torch.from_numpy(feat_buf[:k]).to(self.device)
            policy_logits, value, _, _ = self.model(x)
            pl_np = policy_logits.cpu().numpy()
            vl_np = value.cpu().numpy()
            _LIB.search_apply_batch(self._ptr, _as_fp(pl_np), _as_fp(vl_np), k)
            sims_done += k

        move = int(_LIB.search_best_move(self._ptr))
        visits = np.empty(na, dtype=np.float32)
        q_vals = np.empty(na, dtype=np.float32)
        priors = np.empty(na, dtype=np.float32)
        _LIB.search_get_root_stats(self._ptr, _as_fp(visits), _as_fp(q_vals), _as_fp(priors))
        root_v = float(_LIB.search_root_value(self._ptr))

        # Also fetch raw ownership estimate for root position
        root_x = torch.from_numpy(board.extract_features()[None, ...]).to(self.device)
        _, _, ownership, score = self.model(root_x)
        own_np = ownership[0].cpu().numpy()
        score_val = float(score[0].cpu().item())

        return {
            "move": move,
            "visits": visits,
            "q": q_vals,
            "prior": priors,
            "root_value": root_v,
            "ownership": own_np,
            "score": score_val * board.num_cells,
        }

    def select_move(self, board: GoBoard, num_sims: Optional[int] = None) -> int:
        if board.is_game_over:
            return board.pass_action
        res = self.search(board, num_sims=num_sims)
        move = res["move"]
        if move < 0 or not board.is_legal(move):
            return board.pass_action
        return move


class PureMCTSPlayer:
    """Classical UCT + eye-preserving random rollout baseline (C++)."""

    def __init__(self, num_sims: int = 100, seed: int = 0):
        self.num_sims = int(num_sims)
        self.rng = np.random.default_rng(seed)

    def select_move(self, board: GoBoard) -> int:
        if board.is_game_over:
            return board.pass_action
        s = int(self.rng.integers(0, 2**31 - 1))
        return int(_LIB.pure_mcts_move(board._ptr, self.num_sims, s))


def eval_tree_policy_target(
    board: GoBoard,
    priors: np.ndarray,
    visits: np.ndarray,
    w_sums: np.ndarray,
    nn_value: float,
    config: MCTSConfig,
    noisy_root: bool = True,
) -> np.ndarray:
    """Helper to test C++ forced playout / policy target pruning directly."""
    p = np.ascontiguousarray(priors, dtype=np.float32)
    v = np.ascontiguousarray(visits, dtype=np.int32)
    w = np.ascontiguousarray(w_sums, dtype=np.float32)
    out = np.empty(board.num_actions, dtype=np.float32)
    c_cfg = config.to_c()
    _LIB.test_tree_policy_target(
        board._ptr, _as_fp(p), _as_i32p(v), _as_fp(w), float(nn_value), ctypes.byref(c_cfg), int(noisy_root), _as_fp(out)
    )
    return out
