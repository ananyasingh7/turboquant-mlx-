import mlx.core as mx

from turboquant.bits import pack_indices, pack_sign_bits, unpack_indices, unpack_sign_bits


def test_sign_pack_round_trip():
    x = mx.array([[[[1, -1, 1, -1, 1, -1, 1, -1]]]], dtype=mx.float32)
    packed = pack_sign_bits(x)
    unpacked = unpack_sign_bits(packed, 8)
    assert mx.all(unpacked == x).item()


def test_index_pack_round_trip():
    x = mx.array([0, 1, 2, 3], dtype=mx.uint8)
    packed = pack_indices(x, 2)
    unpacked = unpack_indices(packed, 2, 4)
    assert mx.all(unpacked == x).item()
