import mlx.core as mx

from turboquant.preconditioning import make_jl_sketch
from turboquant.qjl import qjl_estimate_scores, qjl_project_query, qjl_quantize_keys


def test_qjl_shapes():
    keys = mx.random.normal((2, 4, 3, 8))
    query = mx.random.normal((2, 4, 1, 8))
    sketch = make_jl_sketch(16, 8, seed=3)
    signs, norms = qjl_quantize_keys(keys, sketch)
    projected = qjl_project_query(query, sketch)
    scores = qjl_estimate_scores(projected, signs, norms, sketch_dim=16)
    assert signs.shape == (2, 4, 3, 2)
    assert norms.shape == (2, 4, 3)
    assert scores.shape == (2, 4, 1, 3)
