"""Tests for C++ MCTS sign convention, BatchedSelfPlay, KataGo policy pruning, and Pure MCTS."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from azgo.engine import (
    BLACK,
    BatchedSelfPlay,
    EMPTY,
    GoBoard,
    MCTSConfig,
    MCTSPlayer,
    NUM_FEATURE_PLANES,
    PureMCTSPlayer,
    WHITE,
    eval_tree_policy_target,
)
from azgo.model import AlphaZeroNet


def test_mcts_sign_convention_one_move_to_win():
    # Construct a 5x5 board where Black is to play with komi=0.5.
    # Almost the whole board is Black territory except playing at (0,0) vs passing:
    # Actually make a clear 1-move capture win:
    # Suppose board has Black stones everywhere? Better:
    # Fill 5x5 except (2,2) where Black passing -> White gets (2,2)?
    # Even cleaner: give Black a winning pass-after-play move where if White replies anywhere,
    # Black wins! Or use a dummy model that evaluates terminal positions accurately
    # and assigns 0.0 value + uniform policy to non-terminal positions.
    class UniformZeroModel(torch.nn.Module):
        def forward(self, x):
            b, _, n, _ = x.shape
            logits = torch.zeros((b, n * n + 1), dtype=torch.float32)
            value = torch.zeros(b, dtype=torch.float32)
            own = torch.zeros((b, n, n), dtype=torch.float32)
            score = torch.zeros(b, dtype=torch.float32)
            return logits, value, own, score

    # Board after 1 PASS by White: Black to play!
    # Under Tromp-Taylor: Black stone at (2,2) wins 25 - 0.5 = +24.5 if Black passes now!
    # Wait: if Black plays pass -> game ends immediately -> Black wins (+1)!
    # If Black plays anywhere else, the dummy model returns 0.0, so pass has Q = +1.0!
    b = GoBoard(board_size=5, komi=0.5)
    b.play(12)  # Black at (2,2)
    b.play(b.pass_action)  # White passes -> now Black passing immediately WINS!
    assert b.to_play == BLACK
    player = MCTSPlayer(UniformZeroModel(), num_sims=80, batch_size=4)
    res = player.search(b)
    pass_idx = b.pass_action
    assert res["move"] == pass_idx, f"Expected immediate winning pass ({pass_idx}), got {res['move']}"
    assert res["q"][pass_idx] > 0.9, f"Expected positive Q for winning move, got {res['q'][pass_idx]}"

    # Now flip: White is to play after Black passed on a White-winning board -> White MUST pass with Q > 0.9!
    b2 = GoBoard(board_size=5, komi=2.5)
    b2.play(b2.pass_action)  # Black passes on empty board -> White passing wins because komi=2.5!
    assert b2.to_play == WHITE
    res2 = player.search(b2)
    assert res2["move"] == b2.pass_action
    assert res2["q"][b2.pass_action] > 0.9


@pytest.mark.parametrize("board_size", [5, 7, 9])
def test_batched_selfplay_smoke(board_size: int):
    torch.manual_seed(0)
    model = AlphaZeroNet.from_preset(board_size=board_size, preset="tiny")
    model.eval()
    cfg = MCTSConfig(
        full_sims=10,
        fast_sims=4,
        p_full=0.5,
        temp_drop_move=6,
        use_playout_cap=True,
        use_forced_playouts=True,
    )
    sp = BatchedSelfPlay(board_size=board_size, komi=2.5 if board_size == 5 else 7.5, batch_games=8, config=cfg, seed=7)

    with torch.inference_mode():
        for _ in range(2500):
            feats, k = sp.step()
            assert k > 0
            logits, values, _, _ = model(torch.from_numpy(feats))
            sp.apply_evals(logits.numpy(), values.numpy(), k)
            if sp.num_ready_samples() >= 20:
                break

    assert sp.num_ready_samples() >= 20
    feats, pols, vals, owns, scores = sp.pop_samples(20)
    assert feats.shape == (20, NUM_FEATURE_PLANES, board_size, board_size)
    assert pols.shape == (20, board_size * board_size + 1)
    assert vals.shape == (20,)
    assert owns.shape == (20, board_size, board_size)
    assert scores.shape == (20,)

    # Check valid distributions and value ranges
    assert np.all(pols >= 0.0)
    assert np.allclose(pols.sum(axis=1), 1.0, atol=1e-4)
    assert set(np.unique(vals)).issubset({-1.0, 0.0, 1.0})
    assert set(np.unique(owns)).issubset({-1, 0, 1})
    assert np.all(np.isfinite(scores))


def test_katago_policy_target_pruning_reduces_noisy_outliers():
    b = GoBoard(board_size=5, komi=2.5)
    na = b.num_actions
    priors = np.zeros(na, dtype=np.float32)
    visits = np.zeros(na, dtype=np.int32)
    w_sums = np.zeros(na, dtype=np.float32)

    # Best move (action 12): 80 visits, Q = +0.5
    priors[12] = 0.50
    visits[12] = 80
    w_sums[12] = 40.0

    # Good second move (action 6): 15 visits, Q = +0.3
    priors[6] = 0.25
    visits[6] = 15
    w_sums[6] = 4.5

    # Noisy low-value move with Dirichlet spike (action 0): forced into 5 visits, Q = -0.8
    priors[0] = 0.20
    visits[0] = 5
    w_sums[0] = -4.0

    # Single-visit outlier (action 1)
    priors[1] = 0.05
    visits[1] = 1
    w_sums[1] = -0.5

    cfg_raw = MCTSConfig(use_forced_playouts=False)
    cfg_pruned = MCTSConfig(use_forced_playouts=True, forced_playout_k=2.0)

    pi_raw = eval_tree_policy_target(b, priors, visits, w_sums, nn_value=0.4, config=cfg_raw, noisy_root=True)
    pi_pruned = eval_tree_policy_target(b, priors, visits, w_sums, nn_value=0.4, config=cfg_pruned, noisy_root=True)

    assert np.isclose(pi_raw.sum(), 1.0, atol=1e-5)
    assert np.isclose(pi_pruned.sum(), 1.0, atol=1e-5)
    assert pi_pruned[0] < pi_raw[0], "Pruning must reduce probability mass on noisy low-value move"
    assert pi_pruned[1] == 0.0, "Single-visit noisy outlier should be pruned to 0"
    assert pi_pruned[12] > pi_raw[12], "Main move should gain probability mass after pruning"


def test_pure_mcts_returns_legal_move():
    b = GoBoard(board_size=5, komi=2.5)
    pm = PureMCTSPlayer(num_sims=40, seed=99)
    for _ in range(5):
        m = pm.select_move(b)
        assert b.is_legal(m)
        b.play(m)
