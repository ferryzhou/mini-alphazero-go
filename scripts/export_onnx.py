"""Export trained AlphaZeroNet checkpoints to single-file ONNX models and generate web parity fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from azgo.engine import BLACK, GoBoard, WHITE  # noqa: E402
from azgo.model import load_checkpoint  # noqa: E402


class ExportWrapper(nn.Module):
    """Wrap AlphaZeroNet so scalar batch-1 outputs remain 1-D [B] tensors."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        policy_logits, value, ownership, score = self.model(features)
        return policy_logits, value.reshape(-1), ownership, score.reshape(-1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model(ckpt_path: Path, out_path: Path) -> dict:
    model, meta = load_checkpoint(str(ckpt_path), device="cpu", eval_mode=True)
    wrapper = ExportWrapper(model).eval()
    board_size = model.board_size
    dummy = torch.zeros(1, model.in_channels, board_size, board_size, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale sidecar file
    data_sidecar = Path(str(out_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    exported_with = "legacy"
    try:
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["features"],
            output_names=["policy_logits", "value", "ownership", "score"],
            dynamic_axes={
                "features": {0: "batch", 2: "height", 3: "width"},
                "policy_logits": {0: "batch", 1: "num_actions"},
                "value": {0: "batch"},
                "ownership": {0: "batch", 1: "height", 2: "width"},
                "score": {0: "batch"},
            },
            dynamo=False,
        )
    except Exception as exc:
        print(f"Legacy ONNX export failed ({exc}); retrying with dynamo=True...")
        exported_with = "dynamo"
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            export_params=True,
            opset_version=17,
            input_names=["features"],
            output_names=["policy_logits", "value", "ownership", "score"],
            dynamic_shapes={
                "features": {
                    0: torch.export.Dim("batch", min=1, max=64),
                    2: torch.export.Dim("height", min=5, max=19),
                    3: torch.export.Dim("width", min=5, max=19),
                }
            },
            dynamo=True,
        )

    # Ensure strictly single-file inline weights (no external data sidecars)
    m = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(m, str(out_path), save_as_external_data=False)
    if data_sidecar.exists():
        data_sidecar.unlink()

    m_check = onnx.load(str(out_path), load_external_data=False)
    onnx.checker.check_model(m_check)
    for init in m_check.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise RuntimeError(f"Initializer {init.name} is still external in {out_path}")

    # Verify numerical parity against PyTorch for B=1 and B=8
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(12345 + board_size)
    max_diffs: Dict[str, float] = {}
    for batch in (1, 8):
        x_np = (rng.random((batch, model.in_channels, board_size, board_size)) > 0.7).astype(
            np.float32
        )
        with torch.no_grad():
            pt_out = [t.numpy() for t in wrapper(torch.from_numpy(x_np))]
        ort_out = sess.run(None, {"features": x_np})
        names = ["policy_logits", "value", "ownership", "score"]
        for name, p, o in zip(names, pt_out, ort_out):
            if p.shape != o.shape:
                raise AssertionError(
                    f"Shape mismatch for {name} (B={batch}): PT {p.shape} vs ORT {o.shape}"
                )
            diff = float(np.max(np.abs(p - o)))
            max_diffs[f"{name}_b{batch}"] = diff
            if diff >= 1e-5:
                raise AssertionError(
                    f"Parity failed for {name} (B={batch}) in {out_path}: max_abs_diff={diff}"
                )

    komi = float(meta.get("komi", 2.5 if board_size == 5 else 7.5))
    size_bytes = out_path.stat().st_size
    digest = sha256_file(out_path)
    print(
        f"Exported {out_path.relative_to(ROOT)} ({exported_with}, {size_bytes:,} B, "
        f"params={model.num_parameters():,}, sha256={digest[:12]}..., "
        f"max_diff={max(max_diffs.values()):.2e})"
    )
    return {
        "id": f"az-{board_size}x{board_size}",
        "name": f"Mini-AlphaZero {board_size}×{board_size} (tiny)",
        "board_size": board_size,
        "komi": komi,
        "params": model.num_parameters(),
        "path": f"models/{out_path.name}",
        "size_bytes": size_bytes,
        "sha256": digest,
        "opset": 17,
        "precision": "fp32",
        "max_parity_diff": max(max_diffs.values()),
        "meta": meta,
    }


def _record_fixture(
    name: str,
    board_size: int,
    komi: float,
    moves: List[int],
    model: nn.Module,
    illegal_probes: List[int] | None = None,
    max_moves: int = -1,
) -> dict:
    b = GoBoard(board_size=board_size, komi=komi, max_moves=max_moves)
    played: List[int] = []
    for a in moves:
        ok = b.play(a)
        if not ok:
            raise RuntimeError(f"Fixture '{name}': move {a} was unexpectedly illegal")
        played.append(int(a))

    if illegal_probes:
        for a in illegal_probes:
            if b.is_legal(a):
                raise RuntimeError(f"Fixture '{name}': probe {a} was unexpectedly legal")

    feats = b.extract_features()
    legal = b.get_legal_mask()
    winner, own, b_score, w_score = b.compute_score_and_ownership()

    with torch.no_grad():
        p_logits, val, m_own, score = ExportWrapper(model)(torch.from_numpy(feats[None, ...]))

    return {
        "name": name,
        "board_size": board_size,
        "komi": komi,
        "max_moves": max_moves,
        "moves": played,
        "illegal_probes": illegal_probes or [],
        "grid": b.get_grid().reshape(-1).tolist(),
        "to_play": int(b.to_play),
        "simple_ko": int(b.simple_ko),
        "consecutive_passes": int(b.consecutive_passes),
        "move_count": int(b.move_count),
        "game_over": bool(b.is_game_over),
        "board_hash_hex": f"{b.board_hash:016x}",
        "legal_mask": legal.tolist(),
        "features": np.round(feats.reshape(-1), 6).tolist(),
        "winner": int(winner),
        "black_score": float(b_score),
        "white_score": float(w_score),
        "ownership": own.reshape(-1).tolist(),
        "model_output": {
            "policy_logits": [round(float(v), 6) for v in p_logits[0].numpy()],
            "value": round(float(val[0].item()), 6),
            "ownership": [round(float(v), 6) for v in m_own[0].numpy().reshape(-1)],
            "score": round(float(score[0].item()), 6),
        },
    }


def build_fixtures(model5: nn.Module, model7: nn.Module) -> List[dict]:
    fixtures: List[dict] = []
    rc5 = lambda r, c: r * 5 + c
    rc7 = lambda r, c: r * 7 + c

    # 1. Empty 5x5
    fixtures.append(_record_fixture("5x5_empty", 5, 2.5, [], model5))

    # 2. 5x5 single move (C3)
    fixtures.append(_record_fixture("5x5_center_opening", 5, 2.5, [rc5(2, 2)], model5))

    # 3. 5x5 corner capture (W at A1, B surrounds at B1 then A2)
    fixtures.append(
        _record_fixture(
            "5x5_corner_capture",
            5,
            2.5,
            [rc5(0, 1), rc5(0, 0), rc5(1, 0)],
            model5,
        )
    )

    # 4. 5x5 illegal suicide at A1 (W at B1 and A2; B to play A1 is suicide)
    fixtures.append(
        _record_fixture(
            "5x5_suicide_illegal",
            5,
            2.5,
            [rc5(4, 4), rc5(0, 1), rc5(4, 3), rc5(1, 0)],
            model5,
            illegal_probes=[rc5(0, 0)],
        )
    )

    # 5. 5x5 multi-stone group capture (W 2 stones at C3,D3 captured by B)
    fixtures.append(
        _record_fixture(
            "5x5_multi_stone_capture",
            5,
            2.5,
            [
                rc5(1, 2), rc5(2, 2),
                rc5(1, 3), rc5(2, 3),
                rc5(3, 2), rc5(0, 0),
                rc5(3, 3), rc5(0, 1),
                rc5(2, 1), rc5(4, 4),
                rc5(2, 4),
            ],
            model5,
        )
    )

    # 6. 5x5 simple ko ban (W captures B at C2 -> B cannot recapture C2 immediately)
    # Setup: B at (1,2),(3,2),(2,3),(2,1); W at (1,1),(3,1),(2,0), then W plays (2,2) capturing (2,1)
    ko_moves_5 = [
        rc5(1, 2), rc5(1, 1),
        rc5(3, 2), rc5(3, 1),
        rc5(2, 3), rc5(2, 0),
        rc5(2, 1), rc5(2, 2),  # W captures (2,1) -> simple_ko = (2,1)
    ]
    fixtures.append(
        _record_fixture(
            "5x5_simple_ko",
            5,
            2.5,
            ko_moves_5,
            model5,
            illegal_probes=[rc5(2, 1)],
        )
    )

    # 7. 5x5 pass clears simple ko
    fixtures.append(
        _record_fixture(
            "5x5_pass_clears_ko",
            5,
            2.5,
            ko_moves_5 + [25],
            model5,
        )
    )

    # 8. 5x5 ko recapture legal after pass + throwaway elsewhere (changes hash)
    fixtures.append(
        _record_fixture(
            "5x5_ko_resolved_after_threat",
            5,
            2.5,
            ko_moves_5 + [25, rc5(0, 0), rc5(2, 1)],
            model5,
        )
    )

    # 9. 5x5 positional superko (recapture after ko-like loop where simple_ko was cleared by pass)
    # Let's build a real 2-stone/loop positional superko test:
    # B captures W at (0,1) after B plays (0,0)? Classic snapback:
    # W: (1,0), (1,1), (0,2)  -> play seq so W plays (0,0) capturing 2 B stones at (0,1)? Wait:
    # B plays (0,1), (0,2); W surrounds (1,0),(1,1),(1,2),(0,3) -> W captures 2 stones at (0,0), NOT ko.
    fixtures.append(
        _record_fixture(
            "5x5_snapback_double_capture",
            5,
            2.5,
            [
                rc5(0, 1), rc5(1, 0),
                rc5(0, 2), rc5(1, 1),
                rc5(4, 0), rc5(1, 2),
                rc5(4, 1), rc5(0, 3),
                rc5(4, 2), rc5(0, 0),  # W captures 2 B stones at (0,1),(0,2)
            ],
            model5,
        )
    )

    # 10. 5x5 double-pass game over
    fixtures.append(
        _record_fixture(
            "5x5_double_pass_game_over",
            5,
            2.5,
            [rc5(2, 2), rc5(1, 1), rc5(3, 3), rc5(1, 3), 25, 25],
            model5,
        )
    )

    # 11. 5x5 max_moves termination
    fixtures.append(
        _record_fixture(
            "5x5_max_moves_over",
            5,
            2.5,
            [rc5(2, 2), rc5(1, 1), rc5(3, 2)],
            model5,
            max_moves=3,
        )
    )

    # 12. 5x5 midgame fight with dame / neutral points & captures
    fixtures.append(
        _record_fixture(
            "5x5_midgame_fight",
            5,
            2.5,
            [
                rc5(2, 2), rc5(1, 2),
                rc5(2, 1), rc5(3, 2),
                rc5(1, 1), rc5(2, 3),
                rc5(3, 1), rc5(1, 3),
                rc5(0, 2), rc5(3, 3),
                rc5(2, 0), rc5(4, 2),
                rc5(1, 0), rc5(0, 1),
            ],
            model5,
        )
    )

    # 13. 7x7 empty
    fixtures.append(_record_fixture("7x7_empty", 7, 7.5, [], model7))

    # 14. 7x7 midgame opening + fight
    fixtures.append(
        _record_fixture(
            "7x7_midgame_fight",
            7,
            7.5,
            [
                rc7(3, 3), rc7(2, 2),
                rc7(4, 4), rc7(4, 2),
                rc7(2, 4), rc7(2, 3),
                rc7(3, 4), rc7(1, 4),
                rc7(2, 5), rc7(3, 2),
                rc7(4, 3), rc7(5, 3),
                rc7(5, 4), rc7(4, 5),
                rc7(3, 5), rc7(5, 2),
            ],
            model7,
        )
    )

    # 15. 7x7 simple ko + superko-friendly late game + pass
    fixtures.append(
        _record_fixture(
            "7x7_ko_and_dame",
            7,
            7.5,
            [
                rc7(3, 3), rc7(3, 2),
                rc7(2, 2), rc7(2, 1),
                rc7(4, 2), rc7(4, 1),
                rc7(3, 1), rc7(3, 0),  # B has (3,1) in atari? No, W (3,0) captures nothing yet; next B (1,2)
                rc7(1, 2), rc7(1, 1),
                rc7(3, 2) if False else rc7(5, 2), rc7(5, 1),
                rc7(3, 4), rc7(0, 0),
                rc7(4, 3), rc7(0, 1),
                rc7(2, 3), 49,
                rc7(6, 6),
            ],
            model7,
        )
    )

    # 16. 7x7 positional superko (double-ko cycle where simple_ko != target)
    psk7_moves = [
        # Ko A: B surrounds (2,2); W surrounds (2,1).
        rc7(1, 2), rc7(1, 1),  # 1 B, 2 W
        rc7(3, 2), rc7(3, 1),  # 3 B, 4 W
        rc7(2, 3), rc7(2, 0),  # 5 B, 6 W
        rc7(2, 1), rc7(6, 0),  # 7 B@(2,1), 8 W elsewhere (keep color parity)
        # Ko B: B surrounds (5,4); W surrounds (5,5).
        rc7(4, 4), rc7(4, 5),  # 9 B, 10 W
        rc7(6, 4), rc7(6, 5),  # 11 B, 12 W
        rc7(5, 3), rc7(5, 6),  # 13 B, 14 W
        rc7(0, 0), rc7(5, 4),  # 15 B, 16 W -> S0: A=B@(2,1), B=W@(5,4), B to play
        rc7(5, 5),             # 17 B captures W(5,4) -> S1 (A=B, B=B)
        rc7(2, 2),             # 18 W captures B(2,1) -> S2 (A=W, B=B)
        49,                    # 19 B passes (clears simple_ko=(2,1)) -> S2
        rc7(5, 4),             # 20 W captures B(5,5) -> S3 (A=W, B=W), simple_ko=(5,5)
        # 21 B playing (2,1) captures W(2,2) and restores S0 -> banned purely by positional superko!
    ]
    fixtures.append(
        _record_fixture(
            "7x7_positional_superko_only",
            7,
            7.5,
            psk7_moves,
            model7,
            illegal_probes=[rc7(2, 1)],
        )
    )

    # 17. 7x7 double-pass game over
    fixtures.append(
        _record_fixture(
            "7x7_double_pass_game_over",
            7,
            7.5,
            [rc7(3, 3), rc7(2, 2), rc7(4, 4), rc7(2, 4), rc7(4, 2), 49, 49],
            model7,
        )
    )

    return fixtures


def main():
    ckpt5 = ROOT / "runs/exp_5x5_katago/checkpoints/final.pt"
    ckpt7 = ROOT / "runs/exp_7x7_katago/checkpoints/final.pt"
    out5 = ROOT / "docs/models/az_5x5_tiny.onnx"
    out7 = ROOT / "docs/models/az_7x7_tiny.onnx"

    m5_info = export_model(ckpt5, out5)
    m7_info = export_model(ckpt7, out7)

    manifest = {
        "schema_version": 1,
        "local_models": [m5_info, m7_info],
        "online_models": [
            {
                "id": "katago-b10c128-fp16",
                "name": "KataGo b10c128 (Online, FP16)",
                "precision": "fp16",
                "url": "https://huggingface.co/dlwj/gobanlens-v3/resolve/main/katago_b10c128_fp16.onnx",
                "size_bytes": 6059041,
                "sha256": "c543b8fd3b30318c0aeee76a78d3b5ac12d0242925563b814121e399ab7c82c5",
                "license": "MIT",
                "source": "https://huggingface.co/dlwj/gobanlens-v3",
                "upstream": "kata1-b10c128-s1141046784-d204142634 (KataGo / David Wu et al.)",
            },
            {
                "id": "katago-b10c128-int8",
                "name": "KataGo b10c128 (Online, INT8)",
                "precision": "int8",
                "url": "https://huggingface.co/dlwj/gobanlens-v3/resolve/main/katago_b10c128_int8.onnx",
                "size_bytes": 3344721,
                "sha256": "e49fe8199a5338cdbfaab28da618e9e27643af478c49580eb3b53a63806f3717",
                "license": "MIT",
                "source": "https://huggingface.co/dlwj/gobanlens-v3",
                "upstream": "kata1-b10c128-s1141046784-d204142634 (KataGo / David Wu et al.)",
            },
        ],
    }
    manifest_path = ROOT / "docs/models/manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path.relative_to(ROOT)}")

    model5, _ = load_checkpoint(str(ckpt5), device="cpu", eval_mode=True)
    model7, _ = load_checkpoint(str(ckpt7), device="cpu", eval_mode=True)
    fixtures = build_fixtures(model5, model7)
    fixtures_path = ROOT / "tests/web_fixtures.json"
    fixtures_path.write_text(json.dumps({"fixtures": fixtures}, separators=(",", ":")) + "\n")
    print(
        f"Wrote {fixtures_path.relative_to(ROOT)} "
        f"({len(fixtures)} fixtures, {fixtures_path.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
