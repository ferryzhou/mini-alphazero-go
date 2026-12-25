"""Tests for AlphaZeroNet, D4 symmetries, replay buffer, training step, GTP, and GNU Go."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from azgo.engine import GoBoard, MCTSPlayer, NUM_FEATURE_PLANES
from azgo.evaluate import evaluate_vs_gnugo, find_gnugo
from azgo.gtp import GTPEngine, action_to_gtp, gtp_to_action
from azgo.model import AlphaZeroNet, load_checkpoint, save_checkpoint
from azgo.replay_buffer import ReplayBuffer
from azgo.symmetry import (
    apply_symmetry_features,
    apply_symmetry_ownership,
    apply_symmetry_policy,
    inverse_symmetry,
)
from azgo.train import compute_loss


@pytest.mark.parametrize("board_size", [5, 7, 9])
@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_model_forward_backward(board_size: int, preset: str):
    model = AlphaZeroNet.from_preset(board_size=board_size, preset=preset)
    x = torch.randn(4, NUM_FEATURE_PLANES, board_size, board_size)
    pol, val, own, score = model(x)
    assert pol.shape == (4, board_size * board_size + 1)
    assert val.shape == (4,)
    assert own.shape == (4, board_size, board_size)
    assert score.shape == (4,)
    assert torch.all(val >= -1.0) and torch.all(val <= 1.0)
    assert torch.all(own >= -1.0) and torch.all(own <= 1.0)

    # Backward pass
    tgt_p = torch.softmax(torch.randn(4, board_size * board_size + 1), dim=-1)
    tgt_v = torch.tensor([1.0, -1.0, 0.0, 1.0])
    tgt_o = torch.randint(-1, 2, (4, board_size, board_size)).float()
    tgt_s = torch.randn(4)
    loss, ldict = compute_loss(model, x, tgt_p, tgt_v, tgt_o, tgt_s, use_aux_heads=True)
    loss.backward()
    assert np.isfinite(ldict["loss_total"])
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def test_training_step_reduces_loss():
    torch.manual_seed(0)
    model = AlphaZeroNet.from_preset(board_size=5, preset="tiny")
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    x = torch.randn(16, NUM_FEATURE_PLANES, 5, 5)
    tgt_p = torch.softmax(torch.randn(16, 26), dim=-1)
    tgt_v = torch.sign(torch.randn(16))
    tgt_o = torch.sign(torch.randn(16, 5, 5))
    tgt_s = torch.randn(16)

    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss, _ = compute_loss(model, x, tgt_p, tgt_v, tgt_o, tgt_s)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected loss decrease, got {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_d4_symmetry_bijections():
    rng = np.random.default_rng(7)
    n = 7
    feats = rng.standard_normal((3, NUM_FEATURE_PLANES, n, n)).astype(np.float32)
    pol = rng.random((3, n * n + 1)).astype(np.float32)
    pol /= pol.sum(axis=1, keepdims=True)
    own = rng.integers(-1, 2, size=(3, n, n), dtype=np.int8)

    for s in range(8):
        inv = inverse_symmetry(s)
        ft = apply_symmetry_features(feats, s)
        pt = apply_symmetry_policy(pol, n, s)
        ot = apply_symmetry_ownership(own, s)

        if s == 0:
            assert np.array_equal(ft, feats)
            assert np.array_equal(pt, pol)
            assert np.array_equal(ot, own)

        # PASS logit stays untouched
        assert np.array_equal(pt[:, -1], pol[:, -1])

        assert np.allclose(apply_symmetry_features(ft, inv), feats, atol=1e-6)
        assert np.allclose(apply_symmetry_policy(pt, n, inv), pol, atol=1e-6)
        assert np.array_equal(apply_symmetry_ownership(ot, inv), own)

    # Verify all 8 symmetries are distinct on an asymmetric matrix
    asym = np.arange(n * n, dtype=np.float32).reshape(1, 1, n, n)
    transformed = [apply_symmetry_features(asym, s).tobytes() for s in range(8)]
    assert len(set(transformed)) == 8


def test_replay_buffer_and_checkpoint(tmp_path):
    rb = ReplayBuffer(board_size=5, max_size=100, min_window=20, seed=0)
    rng = np.random.default_rng(0)
    f = rng.standard_normal((50, NUM_FEATURE_PLANES, 5, 5)).astype(np.float32)
    p = rng.random((50, 26)).astype(np.float32)
    p /= p.sum(axis=1, keepdims=True)
    v = rng.choice([-1.0, 1.0], size=50).astype(np.float32)
    o = rng.choice([-1, 0, 1], size=(50, 5, 5)).astype(np.int8)
    s = rng.standard_normal(50).astype(np.float32)
    rb.add_batch(f, p, v, o, s)
    fb, pb, vb, ob, sb = rb.sample_batch(16, augment=True)
    assert fb.shape == (16, NUM_FEATURE_PLANES, 5, 5)
    assert np.allclose(pb.sum(axis=1), 1.0, atol=1e-5)

    model = AlphaZeroNet.from_preset(5, "tiny")
    ckpt = str(tmp_path / "m.pt")
    save_checkpoint(ckpt, model, meta={"komi": 2.5, "step": 42})
    m2, meta = load_checkpoint(ckpt)
    assert meta["komi"] == 2.5 and meta["step"] == 42
    x = torch.randn(2, NUM_FEATURE_PLANES, 5, 5)
    with torch.inference_mode():
        assert torch.allclose(model.eval()(x)[0], m2(x)[0], atol=1e-6)


def test_gtp_coords_and_engine():
    for n in (5, 7, 9, 19):
        for a in range(n * n + 1):
            v = action_to_gtp(a, n)
            assert gtp_to_action(v, n) == a
    # 'I' must be skipped in GTP columns
    assert action_to_gtp(8, 9) == "J1"
    assert gtp_to_action("i1", 9) is None
    assert gtp_to_action("pass", 7) == 49
    assert gtp_to_action("D4", 7) == 3 * 7 + 3

    model = AlphaZeroNet.from_preset(5, "tiny").eval()
    eng = GTPEngine(MCTSPlayer(model, num_sims=8, batch_size=4), board_size=5, komi=2.5)
    ok, resp, q = eng.handle_command("protocol_version")
    assert ok and resp == "2" and not q
    ok, resp, _ = eng.handle_command("play b C3")
    assert ok
    ok, resp, _ = eng.handle_command("genmove w")
    assert ok and gtp_to_action(resp, 5) is not None
    ok, _, q = eng.handle_command("quit")
    assert ok and q


@pytest.mark.parametrize("board_size", [5, 7])
def test_gnugo_integration(board_size: int):
    if find_gnugo() is None:
        pytest.skip("gnugo not installed")
    model = AlphaZeroNet.from_preset(board_size, "tiny").eval()
    player = MCTSPlayer(model, num_sims=10, batch_size=4)
    komi = 2.5 if board_size == 5 else 7.5
    res = evaluate_vs_gnugo(player, board_size=board_size, komi=komi, level=1, num_games=2, save_games=1)
    assert res["games"] == 2
    assert res["wins"] + res["losses"] + res["draws"] == 2
    assert len(res["saved_games"]) == 1
    assert res["saved_games"][0]["sgf"].startswith("(;GM[1]")
