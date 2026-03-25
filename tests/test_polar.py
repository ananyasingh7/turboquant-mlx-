import mlx.core as mx

from turboquant.polar import polar_inverse, polar_transform


def test_polar_round_trip():
    x = mx.random.normal((4, 8))
    radius, angles = polar_transform(x, n_levels=3)
    recovered = polar_inverse(radius, angles)
    assert mx.allclose(x, recovered, atol=1e-4).item()
