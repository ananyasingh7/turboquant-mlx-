from __future__ import annotations

import math

import mlx.core as mx

from .bits import pack_sign_bits, unpack_sign_bits


def l2_norm(x: mx.array, axis: int = -1, keepdims: bool = False) -> mx.array:
    return mx.sqrt(mx.sum(mx.square(x), axis=axis, keepdims=keepdims) + 1e-12)


def qjl_quantize_keys(keys: mx.array, sketch: mx.array) -> tuple[mx.array, mx.array]:
    projected = mx.matmul(keys, sketch.T)
    signs = pack_sign_bits(projected)
    norms = l2_norm(keys).astype(mx.float16)
    return signs, norms


def qjl_project_query(query: mx.array, sketch: mx.array) -> mx.array:
    return mx.matmul(query, sketch.T)


def qjl_estimate_scores(
    query_projected: mx.array,
    key_signs: mx.array,
    key_norms: mx.array,
    sketch_dim: int | None = None,
) -> mx.array:
    if sketch_dim is None:
        sketch_dim = key_signs.shape[-1] * 8
    unpacked = unpack_sign_bits(key_signs, sketch_dim)
    raw_scores = mx.matmul(query_projected, mx.swapaxes(unpacked, -1, -2))
    scale = math.sqrt(math.pi / 2.0) / float(sketch_dim)
    return raw_scores * mx.expand_dims(key_norms.astype(query_projected.dtype), axis=-2) * scale
