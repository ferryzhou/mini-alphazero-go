"""Circular NumPy replay buffer with KataGo dynamic window and D4 symmetry augmentation."""

from __future__ import annotations

import numpy as np

from .engine import NUM_FEATURE_PLANES
from .symmetry import apply_symmetry_features, apply_symmetry_ownership, apply_symmetry_policy


class ReplayBuffer:
    """Stores self-play training samples in pre-allocated NumPy arrays."""

    def __init__(
        self,
        board_size: int,
        max_size: int = 50000,
        min_window: int = 4000,
        window_growth_power: float = 0.75,
        seed: int = 0,
    ):
        self.board_size = int(board_size)
        self.num_cells = self.board_size * self.board_size
        self.num_actions = self.num_cells + 1
        self.max_size = int(max_size)
        self.min_window = min(int(min_window), self.max_size)
        self.window_growth_power = float(window_growth_power)
        self.rng = np.random.default_rng(seed)

        self.features = np.empty(
            (self.max_size, NUM_FEATURE_PLANES, self.board_size, self.board_size),
            dtype=np.float32,
        )
        self.policies = np.empty((self.max_size, self.num_actions), dtype=np.float32)
        self.values = np.empty(self.max_size, dtype=np.float32)
        self.ownership = np.empty(
            (self.max_size, self.board_size, self.board_size), dtype=np.int8
        )
        self.scores = np.empty(self.max_size, dtype=np.float32)

        self._write_idx = 0
        self.size = 0
        self.total_added = 0

    def add_batch(
        self,
        features: np.ndarray,
        policies: np.ndarray,
        values: np.ndarray,
        ownership: np.ndarray,
        scores: np.ndarray,
    ):
        n = int(features.shape[0])
        if n == 0:
            return
        if n >= self.max_size:
            features = features[-self.max_size :]
            policies = policies[-self.max_size :]
            values = values[-self.max_size :]
            ownership = ownership[-self.max_size :]
            scores = scores[-self.max_size :]
            n = self.max_size

        end = self._write_idx + n
        if end <= self.max_size:
            sl = slice(self._write_idx, end)
            self.features[sl] = features
            self.policies[sl] = policies
            self.values[sl] = values
            self.ownership[sl] = ownership
            self.scores[sl] = scores
        else:
            first = self.max_size - self._write_idx
            rem = n - first
            self.features[self._write_idx :] = features[:first]
            self.policies[self._write_idx :] = policies[:first]
            self.values[self._write_idx :] = values[:first]
            self.ownership[self._write_idx :] = ownership[:first]
            self.scores[self._write_idx :] = scores[:first]

            self.features[:rem] = features[first:]
            self.policies[:rem] = policies[first:]
            self.values[:rem] = values[first:]
            self.ownership[:rem] = ownership[first:]
            self.scores[:rem] = scores[first:]

        self._write_idx = (self._write_idx + n) % self.max_size
        self.size = min(self.max_size, self.size + n)
        self.total_added += n

    def effective_window(self) -> int:
        """KataGo-style dynamic window: small early on so weak games age out quickly."""
        if self.size == 0:
            return 0
        if self.total_added <= self.min_window:
            return self.size
        grown = int(self.min_window * (self.total_added / self.min_window) ** self.window_growth_power)
        return min(self.size, max(self.min_window, grown))

    def sample_batch(self, batch_size: int, augment: bool = True):
        win = self.effective_window()
        assert win > 0, "Cannot sample from empty ReplayBuffer"
        offsets = self.rng.integers(1, win + 1, size=batch_size)
        idxs = (self._write_idx - offsets) % self.max_size

        feat_b = self.features[idxs].copy()
        pol_b = self.policies[idxs].copy()
        val_b = self.values[idxs].copy()
        own_b = self.ownership[idxs].copy().astype(np.float32)
        scr_b = self.scores[idxs].copy()

        if augment:
            syms = self.rng.integers(0, 8, size=batch_size)
            for s in range(1, 8):
                mask = syms == s
                if not np.any(mask):
                    continue
                feat_b[mask] = apply_symmetry_features(feat_b[mask], s)
                pol_b[mask] = apply_symmetry_policy(pol_b[mask], self.board_size, s)
                own_b[mask] = apply_symmetry_ownership(own_b[mask], s)

        return feat_b, pol_b, val_b, own_b, scr_b
