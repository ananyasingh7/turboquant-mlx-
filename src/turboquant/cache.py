from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import create_attention_mask as _create_cache_mask

from .bits import pack_indices, unpack_indices
from .codebooks import default_codebooks
from .polar import dequantize_angles, polar_inverse, polar_transform, quantize_angles
from .preconditioning import make_jl_sketch, make_rotation_matrix
from .qjl import qjl_estimate_scores, qjl_project_query, qjl_quantize_keys
from .turbo import turbo_dequantize, turbo_estimate_scores, turbo_quantize


def _concat_or_init(current: mx.array | None, new: mx.array) -> mx.array:
    if current is None:
        return new
    axis = -2 if new.ndim >= 4 else -1
    return mx.concatenate([current, new], axis=axis)


def _apply_attention_mask(scores: mx.array, mask: mx.array | str | None) -> mx.array:
    if mask is None:
        return scores
    if isinstance(mask, str):
        q_len, k_len = scores.shape[-2:]
        q_indices = mx.arange(k_len - q_len, k_len)
        k_indices = mx.arange(k_len)
        mask = q_indices[:, None] >= k_indices[None]
    if mask.dtype == mx.bool_:
        return mx.where(mask, scores, mx.finfo(scores.dtype).min)
    return scores + mask


def _softmax_attention(scores: mx.array, values: mx.array) -> mx.array:
    weights = mx.softmax(scores, axis=-1, precise=True)
    return mx.matmul(weights, values)


@dataclass
class PolarEncoded:
    packed_angles: dict[str, mx.array]
    radii: mx.array


class _BaseTurboQuantCache:
    def __init__(self) -> None:
        self.offset = 0

    def make_mask(self, *args, **kwargs):
        return _create_cache_mask(*args, offset=self.offset, **kwargs)

    def empty(self) -> bool:
        return self.offset == 0

    def _gqa_attend(self, scaled_queries: mx.array, values: mx.array, mask, score_fn) -> mx.array:
        bsz, n_q_heads, q_len, dim = scaled_queries.shape
        n_repeats = n_q_heads // self.n_kv_heads
        if n_repeats > 1:
            sq = scaled_queries.reshape(bsz, self.n_kv_heads, n_repeats, q_len, dim)
            scores = score_fn(sq, gqa=True)
            scores = _apply_attention_mask(scores, mask)
            out = _softmax_attention(scores, mx.expand_dims(values.astype(sq.dtype), axis=2))
            return out.reshape(bsz, n_q_heads, q_len, values.shape[-1])
        scores = score_fn(scaled_queries, gqa=False)
        scores = _apply_attention_mask(scores, mask)
        return _softmax_attention(scores, values.astype(scaled_queries.dtype))


class PolarKVCache(_BaseTurboQuantCache):
    def __init__(
        self,
        head_dim: int = 128,
        n_kv_heads: int = 8,
        n_levels: int = 4,
        bits_per_level: tuple[int, ...] = (4, 2, 2, 2),
        rotation: mx.array | None = None,
        codebooks: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        max_levels = int(math.log2(head_dim))
        self.n_levels = min(n_levels, max_levels)
        self.bits_per_level = bits_per_level[: self.n_levels]
        self.rotation = rotation if rotation is not None else make_rotation_matrix(head_dim)
        self.codebooks = codebooks if codebooks is not None else default_codebooks(d=head_dim)
        self.keys_state: PolarEncoded | None = None
        self.values_state: PolarEncoded | None = None

    def _encode(self, x: mx.array) -> PolarEncoded:
        rotated = mx.matmul(x, self.rotation.T)
        radii, angles = polar_transform(rotated, n_levels=self.n_levels)
        packed_angles: dict[str, mx.array] = {}
        for level, angle in enumerate(angles, start=1):
            spec = self.codebooks["polar"][f"level_{level}"]
            indices = quantize_angles(angle, spec["boundaries"], spec["centroids"])
            packed_angles[f"level_{level}"] = pack_indices(indices, self.bits_per_level[level - 1])
        return PolarEncoded(packed_angles=packed_angles, radii=radii.astype(mx.float16))

    def _decode(self, state: PolarEncoded) -> mx.array:
        angles = []
        for level in range(1, self.n_levels + 1):
            spec = self.codebooks["polar"][f"level_{level}"]
            n_values = self.head_dim // (2**level)
            packed = state.packed_angles[f"level_{level}"]
            indices = unpack_indices(packed, self.bits_per_level[level - 1], n_values)
            angles.append(dequantize_angles(indices, spec["centroids"]))
        rotated = polar_inverse(state.radii.astype(mx.float32), angles)
        return mx.matmul(rotated, self.rotation)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        encoded_keys = self._encode(keys)
        encoded_values = self._encode(values)

        if self.keys_state is None:
            self.keys_state = encoded_keys
            self.values_state = encoded_values
        else:
            for level in range(1, self.n_levels + 1):
                name = f"level_{level}"
                self.keys_state.packed_angles[name] = _concat_or_init(self.keys_state.packed_angles[name], encoded_keys.packed_angles[name])
                self.values_state.packed_angles[name] = _concat_or_init(self.values_state.packed_angles[name], encoded_values.packed_angles[name])
            self.keys_state.radii = _concat_or_init(self.keys_state.radii, encoded_keys.radii)
            self.values_state.radii = _concat_or_init(self.values_state.radii, encoded_values.radii)

        self.offset += keys.shape[-2]
        return self._decode(self.keys_state), self._decode(self.values_state)

    @property
    def state(self):
        if self.keys_state is None or self.values_state is None:
            return None
        return {
            "keys_angles": self.keys_state.packed_angles,
            "keys_radii": self.keys_state.radii,
            "values_angles": self.values_state.packed_angles,
            "values_radii": self.values_state.radii,
            "offset": self.offset,
        }


class QJLCache(_BaseTurboQuantCache):
    def __init__(
        self,
        head_dim: int = 128,
        n_kv_heads: int = 8,
        sketch: mx.array | None = None,
        bits_per_dim: int = 3,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        self.sketch = sketch if sketch is not None else make_jl_sketch(bits_per_dim * head_dim, head_dim)
        self.key_signs: mx.array | None = None
        self.key_norms: mx.array | None = None
        self.values: mx.array | None = None

    def update(self, keys: mx.array, values: mx.array) -> None:
        signs, norms = qjl_quantize_keys(keys, self.sketch)
        self.key_signs = _concat_or_init(self.key_signs, signs)
        self.key_norms = _concat_or_init(self.key_norms, norms)
        self.values = _concat_or_init(self.values, values.astype(mx.float16))
        self.offset += keys.shape[-2]

    def attend(self, queries: mx.array, scale: float, mask: mx.array | str | None) -> mx.array:
        if self.values is None or self.key_signs is None or self.key_norms is None:
            raise ValueError("Cache is empty.")
        scaled_queries = queries * scale
        sketch_dim = self.sketch.shape[0]

        def score_fn(sq, gqa):
            projected = qjl_project_query(sq, self.sketch)
            signs = mx.expand_dims(self.key_signs, axis=2) if gqa else self.key_signs
            norms = mx.expand_dims(self.key_norms, axis=2) if gqa else self.key_norms
            return qjl_estimate_scores(projected, signs, norms, sketch_dim=sketch_dim)

        return self._gqa_attend(scaled_queries, self.values, mask, score_fn)

    @property
    def state(self):
        if self.empty():
            return None
        return {
            "key_signs": self.key_signs,
            "key_norms": self.key_norms,
            "values": self.values,
            "offset": self.offset,
        }


class TurboCache(_BaseTurboQuantCache):
    def __init__(
        self,
        head_dim: int = 128,
        n_kv_heads: int = 8,
        rotation: mx.array | None = None,
        sketch: mx.array | None = None,
        codebooks: dict[str, Any] | None = None,
        stage1_bits: int = 2,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        self.rotation = rotation if rotation is not None else make_rotation_matrix(head_dim)
        self.sketch = sketch if sketch is not None else make_jl_sketch(head_dim, head_dim)
        self.codebooks = codebooks if codebooks is not None else default_codebooks(d=head_dim)
        self.stage1_bits = stage1_bits
        self.encoded: dict[str, mx.array] | None = None
        self.values: mx.array | None = None

    def update(self, keys: mx.array, values: mx.array) -> None:
        encoded = turbo_quantize(keys, self.rotation, self.sketch, self.codebooks["turbo"][self.stage1_bits])
        if self.encoded is None:
            self.encoded = encoded
        else:
            for key, value in encoded.items():
                self.encoded[key] = _concat_or_init(self.encoded[key], value)
        self.values = _concat_or_init(self.values, values.astype(mx.float16))
        self.offset += keys.shape[-2]

    def attend(self, queries: mx.array, scale: float, mask: mx.array | str | None) -> mx.array:
        if self.encoded is None or self.values is None:
            raise ValueError("Cache is empty.")
        scaled_queries = queries * scale
        codebook = self.codebooks["turbo"][self.stage1_bits]

        def score_fn(sq, gqa):
            enc = {k: mx.expand_dims(v, axis=2) for k, v in self.encoded.items()} if gqa else self.encoded
            return turbo_estimate_scores(sq, enc, self.rotation, self.sketch, codebook)

        return self._gqa_attend(scaled_queries, self.values, mask, score_fn)

    def dequantized_keys(self) -> mx.array:
        if self.encoded is None:
            raise ValueError("Cache is empty.")
        return turbo_dequantize(self.encoded, self.rotation, self.codebooks["turbo"][self.stage1_bits])

    @property
    def state(self):
        if self.empty():
            return None
        return {
            "encoded": self.encoded,
            "values": self.values,
            "offset": self.offset,
        }
