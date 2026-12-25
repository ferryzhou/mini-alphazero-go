"""Exact D4 dihedral group symmetries (8 rotations/reflections) for Go tensors."""

from __future__ import annotations

import numpy as np

# Inverse mapping for D4 symmetries:
# sym = 0..3: rot90(k=sym)
# sym = 4..7: flip horizontal (axis=-1), then rot90(k=sym-4)
# Let's verify inverses mathematically:
# If f(x) = rot90(x, k): f^-1(y) = rot90(y, (4 - k) % 4)
# If f(x) = rot90(flip(x), k): f^-1(y) = flip(rot90(y, (4 - k) % 4))
# Since flip(rot90(rot90(flip(x), k), -k)) = flip(flip(x)) = x!
# Wait: what is the sym id of `rot90(flip(x), k)` applied twice?
# rot90(flip(rot90(flip(x), k)), k) = rot90(rot90(flip(flip(x)), -k), k) = x!
# Every reflection in D4 is its own inverse! So for sym in 4..7, inverse(sym) == sym!
_INVERSE_SYM = [0, 3, 2, 1, 4, 5, 6, 7]


def inverse_symmetry(sym: int) -> int:
    return _INVERSE_SYM[sym & 7]


def _transform_spatial(arr: np.ndarray, sym: int) -> np.ndarray:
    """Apply D4 symmetry `sym` (0..7) on the last two axes (H, W)."""
    sym = sym & 7
    if sym == 0:
        return arr
    if sym < 4:
        return np.rot90(arr, k=sym, axes=(-2, -1))
    flipped = np.flip(arr, axis=-1)
    k = sym - 4
    if k == 0:
        return flipped
    return np.rot90(flipped, k=k, axes=(-2, -1))


def apply_symmetry_features(features: np.ndarray, sym: int) -> np.ndarray:
    """Transform features of shape (..., C, N, N)."""
    return np.ascontiguousarray(_transform_spatial(features, sym))


def apply_symmetry_ownership(ownership: np.ndarray, sym: int) -> np.ndarray:
    """Transform ownership map of shape (..., N, N)."""
    return np.ascontiguousarray(_transform_spatial(ownership, sym))


def apply_symmetry_policy(policy: np.ndarray, board_size: int, sym: int) -> np.ndarray:
    """Transform policy vector(s) of shape (..., N*N + 1), keeping PASS unchanged."""
    sym = sym & 7
    if sym == 0:
        return np.ascontiguousarray(policy)
    orig_shape = policy.shape
    n = board_size
    board_part = policy[..., : n * n].reshape(*orig_shape[:-1], n, n)
    pass_part = policy[..., n * n :]
    board_t = _transform_spatial(board_part, sym).reshape(*orig_shape[:-1], n * n)
    return np.ascontiguousarray(np.concatenate([board_t, pass_part], axis=-1))


def apply_symmetry(
    features: np.ndarray,
    policy: np.ndarray,
    ownership: np.ndarray,
    sym: int,
):
    """Apply the same D4 symmetry to a single or batched (features, policy, ownership)."""
    n = features.shape[-1]
    return (
        apply_symmetry_features(features, sym),
        apply_symmetry_policy(policy, n, sym),
        apply_symmetry_ownership(ownership, sym),
    )
