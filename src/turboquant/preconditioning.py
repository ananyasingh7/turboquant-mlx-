from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np


def _fix_qr_signs(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1.0
    return q * diag


@lru_cache(maxsize=None)
def _rotation_np(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gaussian = rng.standard_normal((d, d), dtype=np.float32)
    q, r = np.linalg.qr(gaussian)
    return _fix_qr_signs(q.astype(np.float32), r.astype(np.float32))


@lru_cache(maxsize=None)
def _jl_sketch_np(m: int, d: int, seed: int, orthogonalize: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gaussian = rng.standard_normal((m, d), dtype=np.float32)
    if not orthogonalize:
        return gaussian.astype(np.float32)

    if m > d:
        raise ValueError("Cannot orthogonalize more rows than dimensions.")
    q, r = np.linalg.qr(gaussian.T)
    return _fix_qr_signs(q.astype(np.float32), r.astype(np.float32)).T[:m]


def make_rotation_matrix(d: int, seed: int = 42) -> mx.array:
    return mx.array(_rotation_np(d, seed))


def make_jl_sketch(
    m: int,
    d: int,
    seed: int = 137,
    orthogonalize: bool = False,
) -> mx.array:
    return mx.array(_jl_sketch_np(m, d, seed, orthogonalize))
