from __future__ import annotations

import math

import mlx.core as mx


def bucketize(values: mx.array, boundaries: mx.array) -> mx.array:
    comparisons = values[..., None] >= boundaries[1:-1]
    return mx.sum(comparisons.astype(mx.int32), axis=-1).astype(mx.uint8)


def quantize_with_codebook(values: mx.array, boundaries: mx.array) -> mx.array:
    return bucketize(values, boundaries)


def dequantize_with_codebook(indices: mx.array, centroids: mx.array) -> mx.array:
    return centroids[indices]


def polar_transform(x: mx.array, n_levels: int = 4) -> tuple[mx.array, list[mx.array]]:
    current = x
    angles: list[mx.array] = []
    for level in range(1, n_levels + 1):
        if current.shape[-1] % 2 != 0:
            raise ValueError("Polar transform requires an even last dimension at every level.")
        pairs = current.reshape(*current.shape[:-1], current.shape[-1] // 2, 2)
        left = pairs[..., 0]
        right = pairs[..., 1]
        theta = mx.arctan2(right, left)
        if level == 1:
            theta = mx.where(theta < 0, theta + (2.0 * math.pi), theta)
        angles.append(theta)
        current = mx.sqrt(mx.square(left) + mx.square(right) + 1e-12)
    return current, angles


def polar_inverse(radius: mx.array, angles: list[mx.array]) -> mx.array:
    current = radius
    for theta in reversed(angles):
        left = current * mx.cos(theta)
        right = current * mx.sin(theta)
        stacked = mx.stack([left, right], axis=-1)
        current = stacked.reshape(*stacked.shape[:-2], stacked.shape[-2] * 2)
    return current


def quantize_angles(angles: mx.array, codebook_boundaries: mx.array, codebook_centroids: mx.array) -> mx.array:
    return quantize_with_codebook(angles, codebook_boundaries)


def dequantize_angles(indices: mx.array, codebook_centroids: mx.array) -> mx.array:
    return dequantize_with_codebook(indices, codebook_centroids)
