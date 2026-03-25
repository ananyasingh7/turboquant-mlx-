from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import special


def _print_pass(name: str) -> None:
    print(f"PASS: {name}")


def _qjl_check() -> None:
    rng = np.random.default_rng(0)
    n_pairs, d = 4000, 128
    q = rng.standard_normal((n_pairs, d))
    k = rng.standard_normal((n_pairs, d))
    errors = []
    distortions = []
    for m in (128, 256, 384):
        s = rng.standard_normal((n_pairs, m, d))
        sq = np.einsum("nmd,nd->nm", s, q)
        sk = np.einsum("nmd,nd->nm", s, k)
        estimate = math.sqrt(math.pi / 2.0) * np.linalg.norm(k, axis=1) * np.mean(sq * np.sign(sk), axis=1)
        truth = np.sum(q * k, axis=1)
        errors.append(np.mean(estimate - truth))
        distortions.append(np.mean(np.abs(estimate - truth) / (np.abs(truth) + 1e-6)))
    assert abs(errors[0]) < 0.2
    _print_pass("QJL unbiasedness")
    assert distortions[2] < distortions[0]
    _print_pass("QJL distortion trend")


def _polar_transform_np(x: np.ndarray, n_levels: int = 4) -> tuple[np.ndarray, list[np.ndarray]]:
    current = x
    angles: list[np.ndarray] = []
    for level in range(1, n_levels + 1):
        pairs = current.reshape(current.shape[:-1] + (current.shape[-1] // 2, 2))
        left, right = pairs[..., 0], pairs[..., 1]
        theta = np.arctan2(right, left)
        if level == 1:
            theta = np.where(theta < 0, theta + 2 * np.pi, theta)
        angles.append(theta)
        current = np.sqrt(left**2 + right**2)
    return current, angles


def _polar_inverse_np(radius: np.ndarray, angles: Iterable[np.ndarray]) -> np.ndarray:
    current = radius
    for theta in reversed(list(angles)):
        left = current * np.cos(theta)
        right = current * np.sin(theta)
        current = np.stack([left, right], axis=-1).reshape(current.shape[:-1] + (current.shape[-1] * 2,))
    return current


def _polar_check() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((512, 128))
    radius, angles = _polar_transform_np(x)
    recovered = _polar_inverse_np(radius, angles)
    assert np.max(np.abs(x - recovered)) < 1e-4
    level_1 = angles[0].reshape(-1)
    hist, _ = np.histogram(level_1, bins=32, range=(0.0, 2.0 * np.pi), density=True)
    assert np.max(np.abs(hist - (1.0 / (2.0 * np.pi)))) < 0.05
    _print_pass("Polar round-trip and angle sanity")


def _turbo_pdf(x: np.ndarray, d: int) -> np.ndarray:
    coefficient = special.gamma(d / 2.0) / (np.sqrt(np.pi) * special.gamma((d - 1) / 2.0))
    return coefficient * np.maximum(0.0, 1.0 - x**2) ** ((d - 3) / 2.0)


def _lloyd_max(grid: np.ndarray, pdf: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
    pdf = pdf / np.trapezoid(pdf, grid)
    cdf = np.cumsum(pdf)
    cdf = cdf / cdf[-1]
    centroids = np.interp((np.arange(k) + 0.5) / k, cdf, grid)
    for _ in range(max_iter):
        boundaries = np.concatenate([[grid[0]], 0.5 * (centroids[:-1] + centroids[1:]), [grid[-1]]])
        new = centroids.copy()
        for idx in range(k):
            mask = (grid >= boundaries[idx]) & (grid <= boundaries[idx + 1])
            mass = np.trapezoid(pdf[mask], grid[mask]) if np.any(mask) else 0.0
            if mass > 0:
                new[idx] = np.trapezoid(grid[mask] * pdf[mask], grid[mask]) / mass
        if np.allclose(new, centroids, atol=1e-8, rtol=1e-6):
            centroids = new
            break
        centroids = new
    return centroids


def _turbo_checks() -> None:
    rng = np.random.default_rng(2)
    n_pairs, d = 4000, 128
    q = rng.standard_normal((n_pairs, d))
    x = rng.standard_normal((n_pairs, d))
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)

    grid = np.linspace(-1.0, 1.0, 32769)
    pdf = _turbo_pdf(grid, d)
    mse_by_bits = []
    for bits in (1, 2, 3):
        centroids = _lloyd_max(grid, pdf, 2**bits)
        boundaries = np.concatenate([[-1.0], 0.5 * (centroids[:-1] + centroids[1:]), [1.0]])
        indices = np.clip(np.sum(x[..., None] >= boundaries[1:-1], axis=-1), 0, len(centroids) - 1)
        x_hat = centroids[indices]
        mse_by_bits.append(np.mean(np.sum((x - x_hat) ** 2, axis=1)))
    assert mse_by_bits[2] < mse_by_bits[1] < mse_by_bits[0]

    s = rng.standard_normal((d, d))
    coarse = np.sign(x)
    residual = x - coarse * np.sqrt(2.0 / (math.pi * d))
    estimate_coarse = np.sum(q * coarse * np.sqrt(2.0 / (math.pi * d)), axis=1)
    estimate_residual = math.sqrt(math.pi / 2.0) * np.linalg.norm(residual, axis=1) * np.mean(
        (q @ s.T) * np.sign(residual @ s.T),
        axis=1,
    )
    truth = np.sum(q * x, axis=1)
    combined = estimate_coarse + estimate_residual
    assert abs(np.mean(combined - truth)) < 0.1
    _print_pass("Turbo stage-1 MSE trend and combined unbiasedness")


def main() -> None:
    _qjl_check()
    _polar_check()
    _turbo_checks()


if __name__ == "__main__":
    main()
