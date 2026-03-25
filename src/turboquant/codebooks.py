from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np
from scipy import special


def polar_angle_pdf(psi: np.ndarray, level: int) -> np.ndarray:
    if level < 1:
        raise ValueError("level must be >= 1")
    if level == 1:
        return np.full_like(psi, 1.0 / (2.0 * np.pi), dtype=np.float64)

    exponent = (2 ** (level - 1)) - 1
    numerator = special.gamma(2 ** (level - 1))
    denominator = (2 ** ((2 ** (level - 1)) - 2)) * (special.gamma(2 ** (level - 2)) ** 2)
    return (numerator / denominator) * np.sin(2.0 * psi) ** exponent


def turbo_coordinate_pdf(x: np.ndarray, d: int) -> np.ndarray:
    coefficient = special.gamma(d / 2.0) / (np.sqrt(np.pi) * special.gamma((d - 1) / 2.0))
    return coefficient * np.maximum(0.0, 1.0 - x**2) ** ((d - 3) / 2.0)


def _weighted_lloyd_max(grid: np.ndarray, pdf: np.ndarray, k: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    pdf = pdf / np.trapezoid(pdf, grid)
    cdf = np.cumsum(pdf)
    cdf = cdf / cdf[-1]
    quantiles = (np.arange(k) + 0.5) / k
    centroids = np.interp(quantiles, cdf, grid)

    for _ in range(max_iter):
        boundaries = np.empty(k + 1, dtype=np.float64)
        boundaries[0] = grid[0]
        boundaries[-1] = grid[-1]
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        new_centroids = centroids.copy()
        for idx in range(k):
            if idx == k - 1:
                mask = (grid >= boundaries[idx]) & (grid <= boundaries[idx + 1])
            else:
                mask = (grid >= boundaries[idx]) & (grid < boundaries[idx + 1])
            mass = np.trapezoid(pdf[mask], grid[mask]) if np.any(mask) else 0.0
            if mass > 0:
                numerator = np.trapezoid(grid[mask] * pdf[mask], grid[mask])
                new_centroids[idx] = numerator / mass
        if np.allclose(new_centroids, centroids, atol=1e-8, rtol=1e-6):
            centroids = new_centroids
            break
        centroids = new_centroids

    boundaries = np.empty(k + 1, dtype=np.float64)
    boundaries[0] = grid[0]
    boundaries[-1] = grid[-1]
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])
    return boundaries.astype(np.float32), centroids.astype(np.float32)


def build_polar_codebook(
    level: int,
    n_bits: int,
    n_grid: int = 32769,
) -> tuple[np.ndarray, np.ndarray]:
    k = 2**n_bits
    domain = (0.0, 2.0 * np.pi) if level == 1 else (0.0, np.pi / 2.0)
    grid = np.linspace(domain[0], domain[1], n_grid, dtype=np.float64)
    pdf = polar_angle_pdf(grid, level)
    return _weighted_lloyd_max(grid, pdf, k)


def build_turbo_scalar_codebook(
    d: int,
    n_bits: int,
    n_grid: int = 32769,
) -> tuple[np.ndarray, np.ndarray]:
    k = 2**n_bits
    grid = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    pdf = turbo_coordinate_pdf(grid, d)
    return _weighted_lloyd_max(grid, pdf, k)


def precompute_all_codebooks(
    d: int = 128,
    polar_levels: int = 4,
    polar_bits: tuple[int, ...] = (4, 2, 2, 2),
    turbo_bits: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[str, object]:
    if len(polar_bits) != polar_levels:
        raise ValueError("polar_bits length must match polar_levels.")

    polar = {}
    for level in range(1, polar_levels + 1):
        boundaries, centroids = build_polar_codebook(level, polar_bits[level - 1])
        polar[f"level_{level}"] = {
            "bits": polar_bits[level - 1],
            "boundaries": mx.array(boundaries),
            "centroids": mx.array(centroids),
        }

    turbo = {}
    for bits in turbo_bits:
        boundaries, centroids = build_turbo_scalar_codebook(d, bits)
        turbo[bits] = {
            "bits": bits,
            "boundaries": mx.array(boundaries),
            "centroids": mx.array(centroids),
        }
    return {"polar": polar, "turbo": turbo}


@lru_cache(maxsize=None)
def default_codebooks(
    d: int = 128,
    polar_levels: int = 4,
    polar_bits: tuple[int, ...] = (4, 2, 2, 2),
    turbo_bits: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[str, object]:
    return precompute_all_codebooks(d=d, polar_levels=polar_levels, polar_bits=polar_bits, turbo_bits=turbo_bits)
