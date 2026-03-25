import mlx.core as mx

from turboquant.codebooks import default_codebooks
from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix
from turboquant.turbo import turbo_dequantize, turbo_estimate_scores, turbo_quantize


def test_turbo_shapes():
    x = mx.random.normal((2, 4, 3, 8))
    q = mx.random.normal((2, 4, 1, 8))
    rotation = make_rotation_matrix(8, seed=4)
    sketch = make_jl_sketch(8, 8, seed=5)
    codebook = default_codebooks(d=8)["turbo"][2]
    encoded = turbo_quantize(x, rotation, sketch, codebook)
    dequant = turbo_dequantize(encoded, rotation, codebook)
    scores = turbo_estimate_scores(q, encoded, rotation, sketch, codebook)
    assert dequant.shape == x.shape
    assert scores.shape == (2, 4, 1, 3)
