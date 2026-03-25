from __future__ import annotations

from typing import Any

import mlx.core as mx

from .bits import pack_sign_bits, unpack_sign_bits
from .polar import bucketize
from .qjl import l2_norm


def turbo_quantize(
    x: mx.array,
    rotation: mx.array,
    sketch: mx.array,
    scalar_codebook: dict[str, mx.array] | tuple[mx.array, mx.array],
) -> dict[str, Any]:
    boundaries, centroids = (
        scalar_codebook
        if isinstance(scalar_codebook, tuple)
        else (scalar_codebook["boundaries"], scalar_codebook["centroids"])
    )
    norm = l2_norm(x, keepdims=True)
    x_unit = x / norm
    x_rot = mx.matmul(x_unit, rotation.T)
    stage1_indices = bucketize(x_rot, boundaries)
    x_hat_rot = centroids[stage1_indices]
    residual = x_rot - x_hat_rot
    residual_signs = pack_sign_bits(mx.matmul(residual, sketch.T))
    residual_norm = l2_norm(residual).astype(mx.float16)
    return {
        "stage1_indices": stage1_indices,
        "norm": mx.squeeze(norm, axis=-1).astype(mx.float16),
        "residual_signs": residual_signs,
        "residual_norm": residual_norm,
    }


def turbo_dequantize(
    encoded: dict[str, Any],
    rotation: mx.array,
    scalar_codebook: dict[str, mx.array] | tuple[mx.array, mx.array],
) -> mx.array:
    _, centroids = (
        scalar_codebook
        if isinstance(scalar_codebook, tuple)
        else (scalar_codebook["boundaries"], scalar_codebook["centroids"])
    )
    x_hat_rot = centroids[encoded["stage1_indices"]]
    scaled = x_hat_rot * mx.expand_dims(encoded["norm"].astype(x_hat_rot.dtype), axis=-1)
    return mx.matmul(scaled, rotation)


def turbo_estimate_scores(
    query: mx.array,
    encoded_keys: dict[str, Any],
    rotation: mx.array,
    sketch: mx.array,
    scalar_codebook: dict[str, mx.array] | tuple[mx.array, mx.array],
) -> mx.array:
    _, centroids = (
        scalar_codebook
        if isinstance(scalar_codebook, tuple)
        else (scalar_codebook["boundaries"], scalar_codebook["centroids"])
    )
    q_rot = mx.matmul(query, rotation.T)
    x_hat_rot = centroids[encoded_keys["stage1_indices"]]
    stage1 = mx.matmul(
        q_rot,
        mx.swapaxes(
            x_hat_rot * mx.expand_dims(encoded_keys["norm"].astype(q_rot.dtype), axis=-1),
            -1,
            -2,
        ),
    )

    residual_query = mx.matmul(q_rot, sketch.T)
    sketch_dim = sketch.shape[0]
    residual_signs = unpack_sign_bits(encoded_keys["residual_signs"], sketch_dim)
    stage2 = mx.matmul(residual_query, mx.swapaxes(residual_signs, -1, -2))
    stage2 = stage2 * mx.expand_dims(encoded_keys["residual_norm"].astype(q_rot.dtype), axis=-2)
    stage2 = stage2 * ((mx.pi / 2.0) ** 0.5 / float(sketch_dim))
    return stage1 + stage2
