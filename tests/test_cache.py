import mlx.core as mx

from turboquant.cache import PolarKVCache, QJLCache, TurboCache
from turboquant.codebooks import default_codebooks
from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix


def test_polar_cache_update_and_fetch_shapes():
    cache = PolarKVCache(head_dim=8, n_kv_heads=2, rotation=make_rotation_matrix(8, seed=7), codebooks=default_codebooks(d=8))
    keys = mx.random.normal((1, 2, 3, 8))
    values = mx.random.normal((1, 2, 3, 8))
    all_keys, all_values = cache.update_and_fetch(keys, values)
    assert all_keys.shape == keys.shape
    assert all_values.shape == values.shape


def test_qjl_cache_attend_gqa_shape():
    cache = QJLCache(head_dim=8, n_kv_heads=2, sketch=make_jl_sketch(16, 8, seed=8))
    keys = mx.random.normal((1, 2, 3, 8))
    values = mx.random.normal((1, 2, 3, 8))
    queries = mx.random.normal((1, 4, 1, 8))
    cache.update(keys, values)
    output = cache.attend(queries, scale=8 ** -0.5, mask="causal")
    assert output.shape == (1, 4, 1, 8)


def test_turbo_cache_attend_gqa_shape():
    cache = TurboCache(
        head_dim=8,
        n_kv_heads=2,
        rotation=make_rotation_matrix(8, seed=9),
        sketch=make_jl_sketch(8, 8, seed=10),
        codebooks=default_codebooks(d=8),
        stage1_bits=2,
    )
    keys = mx.random.normal((1, 2, 3, 8))
    values = mx.random.normal((1, 2, 3, 8))
    queries = mx.random.normal((1, 4, 1, 8))
    cache.update(keys, values)
    output = cache.attend(queries, scale=8 ** -0.5, mask="causal")
    assert output.shape == (1, 4, 1, 8)
