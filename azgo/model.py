"""AlphaZero + KataGo ResNet with global pooling, ownership, and score heads."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import NUM_FEATURE_PLANES

PRESETS: Dict[str, Tuple[int, int]] = {
    "tiny": (4, 48),
    "small": (6, 64),
    "medium": (8, 96),
}


class GlobalPoolBias(nn.Module):
    """KataGo global pooling layer: mean+max spatial pool -> linear -> broadcast add."""

    def __init__(self, channels: int, gpool_channels: Optional[int] = None):
        super().__init__()
        gc = gpool_channels or max(16, channels // 2)
        self.fc = nn.Linear(gc * 2, channels)
        self.conv_reduce = nn.Conv2d(channels, gc, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.relu(self.bn(self.conv_reduce(x)))
        g_mean = g.mean(dim=(-2, -1))
        g_max = g.amax(dim=(-2, -1))
        g_cat = torch.cat([g_mean, g_max], dim=-1)
        bias = self.fc(g_cat).unsqueeze(-1).unsqueeze(-1)
        return x + bias


class ResBlock(nn.Module):
    """Pre-activation-style residual block with optional KataGo global pooling."""

    def __init__(self, channels: int, use_gpool: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gpool = GlobalPoolBias(channels) if use_gpool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        if self.gpool is not None:
            out = self.gpool(out)
        out = self.bn2(self.conv2(out))
        return F.relu(x + out)


class AlphaZeroNet(nn.Module):
    """Configurable ResNet for any Go board size (5x5..19x19)."""

    def __init__(
        self,
        board_size: int = 7,
        num_blocks: int = 4,
        channels: int = 48,
        in_channels: int = NUM_FEATURE_PLANES,
        use_aux_heads: bool = True,
        use_gpool: bool = True,
    ):
        super().__init__()
        self.board_size = int(board_size)
        self.num_blocks = int(num_blocks)
        self.channels = int(channels)
        self.in_channels = int(in_channels)
        self.use_aux_heads = bool(use_aux_heads)
        self.use_gpool = bool(use_gpool)

        # Stem
        self.stem_conv = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)

        # Residual tower with KataGo global pooling on every 2nd block
        self.blocks = nn.ModuleList(
            [
                ResBlock(channels, use_gpool=(use_gpool and (i % 2 == 1)))
                for i in range(num_blocks)
            ]
        )

        # Policy head: board logits + pass logit from global pool
        pol_c = max(16, channels // 2)
        self.pol_conv1 = nn.Conv2d(channels, pol_c, kernel_size=1, bias=False)
        self.pol_bn1 = nn.BatchNorm2d(pol_c)
        self.pol_conv2 = nn.Conv2d(pol_c, 1, kernel_size=1, bias=True)
        self.pass_fc = nn.Linear(pol_c * 2, 1)

        # Value & Score head from shared global pool
        val_c = max(16, channels // 2)
        self.val_conv = nn.Conv2d(channels, val_c, kernel_size=1, bias=False)
        self.val_bn = nn.BatchNorm2d(val_c)
        self.val_fc1 = nn.Linear(val_c * 2, channels)
        self.val_fc2 = nn.Linear(channels, 1)
        self.score_fc = nn.Linear(channels, 1)

        # Ownership head (KataGo auxiliary dense supervision)
        own_c = max(16, channels // 2)
        self.own_conv1 = nn.Conv2d(channels, own_c, kernel_size=1, bias=False)
        self.own_bn1 = nn.BatchNorm2d(own_c)
        self.own_conv2 = nn.Conv2d(own_c, 1, kernel_size=1, bias=True)

    @classmethod
    def from_preset(
        cls,
        board_size: int,
        preset: str = "tiny",
        use_aux_heads: bool = True,
        use_gpool: bool = True,
    ) -> "AlphaZeroNet":
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS.keys())}")
        blocks, ch = PRESETS[preset]
        return cls(
            board_size=board_size,
            num_blocks=blocks,
            channels=ch,
            use_aux_heads=use_aux_heads,
            use_gpool=use_gpool,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, 17, N, N)
        h = F.relu(self.stem_bn(self.stem_conv(x)))
        for blk in self.blocks:
            h = blk(h)

        # Policy
        p = F.relu(self.pol_bn1(self.pol_conv1(h)))
        board_logits = self.pol_conv2(p).flatten(1)  # (B, N*N)
        p_pool = torch.cat([p.mean(dim=(-2, -1)), p.amax(dim=(-2, -1))], dim=-1)
        pass_logit = self.pass_fc(p_pool)  # (B, 1)
        policy_logits = torch.cat([board_logits, pass_logit], dim=1)  # (B, N*N + 1)

        # Value & Score
        v = F.relu(self.val_bn(self.val_conv(h)))
        v_pool = torch.cat([v.mean(dim=(-2, -1)), v.amax(dim=(-2, -1))], dim=-1)
        v_hidden = F.relu(self.val_fc1(v_pool))
        value = torch.tanh(self.val_fc2(v_hidden)).squeeze(-1)  # (B,)
        score = self.score_fc(v_hidden).squeeze(-1)  # (B,)

        # Ownership
        o = F.relu(self.own_bn1(self.own_conv1(h)))
        ownership = torch.tanh(self.own_conv2(o)).squeeze(1)  # (B, N, N)

        return policy_logits, value, ownership, score

    def config_dict(self) -> dict:
        return {
            "board_size": self.board_size,
            "num_blocks": self.num_blocks,
            "channels": self.channels,
            "in_channels": self.in_channels,
            "use_aux_heads": self.use_aux_heads,
            "use_gpool": self.use_gpool,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_checkpoint(
    path: str,
    model: AlphaZeroNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict] = None,
):
    payload = {
        "model_config": model.config_dict(),
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    device: str = "cpu",
    eval_mode: bool = True,
) -> Tuple[AlphaZeroNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = AlphaZeroNet(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    if eval_mode:
        model.eval()
    return model, ckpt.get("meta", {})
