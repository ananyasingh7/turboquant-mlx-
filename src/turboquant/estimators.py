from __future__ import annotations

import mlx.core as mx

from .bits import unpack_indices
from .polar import dequantize_angles, polar_inverse
from .qjl import qjl_estimate_scores, qjl_project_query
from .turbo import turbo_estimate_scores


def attention_scores_qjl(query, cache_state, sketch, scale) -> mx.array:
    projected = qjl_project_query(query * scale, sketch)
    return qjl_estimate_scores(projected, cache_state["key_signs"], cache_state["key_norms"], sketch_dim=sketch.shape[0])


def attention_scores_polar(query, cache_state, rotation, codebooks, scale) -> mx.array:
    n_levels = len(cache_state["keys_angles"])
    angles = []
    head_dim = query.shape[-1]
    for level in range(1, n_levels + 1):
        packed = cache_state["keys_angles"][f"level_{level}"]
        spec = codebooks["polar"][f"level_{level}"]
        n_values = head_dim // (2**level)
        indices = unpack_indices(packed, spec["bits"], n_values)
        angles.append(dequantize_angles(indices, spec["centroids"]))
    keys = mx.matmul(polar_inverse(cache_state["keys_radii"].astype(mx.float32), angles), rotation)
    return mx.matmul(query * scale, mx.swapaxes(keys, -1, -2))


def attention_scores_turbo(query, cache_state, rotation, sketch, codebooks, scale) -> mx.array:
    return turbo_estimate_scores(query * scale, cache_state["encoded"], rotation, sketch, codebooks)
