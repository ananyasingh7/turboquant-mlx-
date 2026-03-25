import mlx.core as mx

from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix


def test_rotation_is_orthogonal():
    p = make_rotation_matrix(8, seed=1)
    eye = mx.matmul(p.T, p)
    assert mx.allclose(eye, mx.eye(8), atol=1e-4).item()


def test_jl_sketch_deterministic():
    s1 = make_jl_sketch(8, 8, seed=2)
    s2 = make_jl_sketch(8, 8, seed=2)
    assert mx.allclose(s1, s2).item()
