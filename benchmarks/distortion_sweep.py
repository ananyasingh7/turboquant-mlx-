from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mlx.core as mx

from turboquant.codebooks import default_codebooks
from turboquant.polar import bucketize, dequantize_angles, polar_inverse, polar_transform
from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix
from turboquant.qjl import qjl_estimate_scores, qjl_project_query, qjl_quantize_keys
from turboquant.turbo import turbo_estimate_scores, turbo_quantize


def run(method: str, d: int, n_vectors: int) -> list[dict[str, float]]:
    rows = []
    x = mx.random.normal((1, 1, n_vectors, d))
    q = mx.random.normal((1, 1, 1, d))
    if method in {"qjl", "all"}:
        for bits in (1, 3, 5):
            sketch = make_jl_sketch(bits * d, d, seed=bits)
            signs, norms = qjl_quantize_keys(x, sketch)
            scores = qjl_estimate_scores(qjl_project_query(q, sketch), signs, norms, sketch_dim=bits * d)
            truth = mx.matmul(q, mx.swapaxes(x, -1, -2))
            distortion = mx.mean(mx.abs(scores - truth) / (mx.abs(truth) + 1e-6)).item()
            rows.append({"method": "qjl", "bits": bits, "distortion": distortion})
    if method in {"polar", "all"}:
        rotation = make_rotation_matrix(d, seed=11)
        codebooks = default_codebooks(d=d)
        rotated = mx.matmul(x, rotation.T)
        radii, angles = polar_transform(rotated, n_levels=4)
        quantized = []
        for level, angle in enumerate(angles, start=1):
            spec = codebooks["polar"][f"level_{level}"]
            indices = bucketize(angle, spec["boundaries"])
            quantized.append(dequantize_angles(indices, spec["centroids"]))
        recovered = mx.matmul(polar_inverse(radii, quantized), rotation)
        mse = mx.mean(mx.sum(mx.square(x - recovered), axis=-1) / (mx.sum(mx.square(x), axis=-1) + 1e-6)).item()
        rows.append({"method": "polar", "bits": 3.875, "distortion": mse})
    if method in {"turbo", "all"}:
        rotation = make_rotation_matrix(d, seed=12)
        sketch = make_jl_sketch(d, d, seed=13)
        codebook = default_codebooks(d=d)["turbo"][2]
        encoded = turbo_quantize(x, rotation, sketch, codebook, n_bits_stage1=2)
        scores = turbo_estimate_scores(q, encoded, rotation, sketch, codebook)
        truth = mx.matmul(q, mx.swapaxes(x, -1, -2))
        distortion = mx.mean(mx.abs(scores - truth) / (mx.abs(truth) + 1e-6)).item()
        rows.append({"method": "turbo", "bits": 3.0, "distortion": distortion})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="all", choices=["qjl", "polar", "turbo", "all"])
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--n-vectors", type=int, default=1000)
    args = parser.parse_args()

    rows = run(args.method, args.d, args.n_vectors)
    output = Path("benchmarks/distortion_sweep.csv")
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "bits", "distortion"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
