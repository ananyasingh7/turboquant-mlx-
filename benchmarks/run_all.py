from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from turboquant import PolarKVCache, QJLCache, TurboCache, patch_llama_attention, unpatch_llama_attention
from turboquant.codebooks import default_codebooks
from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix


def _sum_nbytes(value) -> int:
    if value is None:
        return 0
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_sum_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_sum_nbytes(v) for v in value)
    return 0


def _layer_caches(model, kind: str):
    num_layers = len(model.layers)
    head_dim = model.layers[0].self_attn.head_dim
    n_kv_heads = model.layers[0].self_attn.n_kv_heads
    rotation = make_rotation_matrix(head_dim)
    codebooks = default_codebooks(d=head_dim)
    sketch_qjl = make_jl_sketch(3 * head_dim, head_dim)
    sketch_turbo = make_jl_sketch(head_dim, head_dim, seed=211)

    if kind == "baseline":
        return [KVCache() for _ in range(num_layers)]
    if kind == "quantized_baseline":
        return [QuantizedKVCache(bits=4, group_size=64) for _ in range(num_layers)]
    if kind == "polar":
        return [PolarKVCache(head_dim=head_dim, n_kv_heads=n_kv_heads, rotation=rotation, codebooks=codebooks) for _ in range(num_layers)]
    if kind == "qjl":
        return [QJLCache(head_dim=head_dim, n_kv_heads=n_kv_heads, sketch=sketch_qjl) for _ in range(num_layers)]
    if kind == "turbo":
        return [TurboCache(head_dim=head_dim, n_kv_heads=n_kv_heads, rotation=rotation, sketch=sketch_turbo, codebooks=codebooks) for _ in range(num_layers)]
    raise ValueError(kind)


def _measure_generation(model, tokenizer, prompt: str, cache_kind: str, max_tokens: int):
    use_patch = cache_kind in {"qjl", "turbo"}
    if use_patch:
        patch_llama_attention()
    else:
        unpatch_llama_attention()

    cache = _layer_caches(model, cache_kind)
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, prompt_cache=cache, verbose=False)
    elapsed = time.perf_counter() - start
    peak = int(mx.get_peak_memory())
    resident = sum(_sum_nbytes(getattr(layer_cache, "state", None)) for layer_cache in cache)
    return {
        "text_preview": text[:80],
        "elapsed_sec": elapsed,
        "decode_tok_per_sec": max_tokens / elapsed if elapsed > 0 else 0.0,
        "peak_bytes": peak,
        "resident_bytes": resident,
        "temp_peak_minus_resident": peak - resident,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--prompt", default="Summarize the role of KV cache compression in one paragraph.")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    methods = ["baseline", "quantized_baseline", "polar", "qjl", "turbo"]
    results = {method: _measure_generation(model, tokenizer, args.prompt, method, args.max_tokens) for method in methods}
    unpatch_llama_attention()

    baseline = results["baseline"]
    summary = []
    for method in methods:
        current = results[method]
        summary.append(
            {
                "method": method,
                "peak_bytes": current["peak_bytes"],
                "peak_delta_pct": 100.0 * (current["peak_bytes"] - baseline["peak_bytes"]) / max(baseline["peak_bytes"], 1),
                "decode_tok_per_sec": current["decode_tok_per_sec"],
                "decode_delta_pct": 100.0 * (current["decode_tok_per_sec"] - baseline["decode_tok_per_sec"]) / max(baseline["decode_tok_per_sec"], 1e-6),
                "resident_bytes": current["resident_bytes"],
                "temp_peak_minus_resident": current["temp_peak_minus_resident"],
            }
        )

    print("| method | peak_bytes | peak_delta_pct | decode_tok_per_sec | decode_delta_pct | resident_bytes | temp_peak_minus_resident |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        print(
            f"| {row['method']} | {row['peak_bytes']} | {row['peak_delta_pct']:.2f} | "
            f"{row['decode_tok_per_sec']:.2f} | {row['decode_delta_pct']:.2f} | "
            f"{row['resident_bytes']} | {row['temp_peak_minus_resident']} |"
        )

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
