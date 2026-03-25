from __future__ import annotations

import mlx.core as mx


def _require_last_dim_multiple(length: int, block: int) -> None:
    if length % block != 0:
        raise ValueError(f"Last dimension {length} must be divisible by {block}.")


def pack_sign_bits(signs: mx.array) -> mx.array:
    bits = (signs > 0).astype(mx.uint8)
    n_bits = bits.shape[-1]
    _require_last_dim_multiple(n_bits, 8)
    reshaped = bits.reshape(*bits.shape[:-1], n_bits // 8, 8)
    weights = mx.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=mx.uint8)
    return mx.sum(reshaped * weights, axis=-1)


def unpack_sign_bits(packed: mx.array, n_bits: int) -> mx.array:
    _require_last_dim_multiple(n_bits, 8)
    weights = mx.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=mx.uint8)
    expanded = mx.expand_dims(packed, axis=-1)
    unpacked = ((expanded // weights) % 2).astype(mx.float32)
    unpacked = unpacked.reshape(*packed.shape[:-1], n_bits)
    return unpacked * 2.0 - 1.0


def pack_indices(values: mx.array, bits: int) -> mx.array:
    if bits not in (1, 2, 4, 8):
        raise ValueError("Supported index widths are 1, 2, 4, and 8 bits.")
    if bits == 8:
        return values.astype(mx.uint8)

    per_byte = 8 // bits
    n_values = values.shape[-1]
    padded_values = values.astype(mx.uint8)
    remainder = n_values % per_byte
    if remainder:
        pad = per_byte - remainder
        zeros = mx.zeros((*values.shape[:-1], pad), dtype=mx.uint8)
        padded_values = mx.concatenate([padded_values, zeros], axis=-1)
    reshaped = padded_values.reshape(*padded_values.shape[:-1], padded_values.shape[-1] // per_byte, per_byte)
    weights = mx.array([1 << (bits * i) for i in range(per_byte)], dtype=mx.uint8)
    return mx.sum(reshaped * weights, axis=-1)


def unpack_indices(packed: mx.array, bits: int, n_values: int) -> mx.array:
    if bits not in (1, 2, 4, 8):
        raise ValueError("Supported index widths are 1, 2, 4, and 8 bits.")
    if bits == 8:
        return packed.astype(mx.uint8)[..., :n_values]

    per_byte = 8 // bits
    weights = mx.array([1 << (bits * i) for i in range(per_byte)], dtype=mx.uint8)
    mask = mx.array((1 << bits) - 1, dtype=mx.uint8)
    expanded = mx.expand_dims(packed.astype(mx.uint8), axis=-1)
    unpacked = ((expanded // weights) & mask).astype(mx.uint8)
    return unpacked.reshape(*packed.shape[:-1], packed.shape[-1] * per_byte)[..., :n_values]
