# Benchmarks & Evaluation

How to validate that the implementation is correct and matches paper claims.

---

## 0. Before/After Comparison (Primary Entry Point)

`benchmarks/run_all.py` is the primary benchmark script. It runs a **paired** baseline vs. compressed comparison: the same model, same prompt, same hardware, in the same Python process (model weights loaded once). This is the fairest way to measure the before/after impact of each cache method.

### What it measures

For each cache type (Baseline, QJLKVCache, PolarKVCache, TurboKVCache):
1. **Peak memory** during prefill (via `mx.metal.get_peak_memory()` after resetting with `mx.metal.reset_peak_memory()`)
2. **Prefill throughput** in tokens/sec (`n_prompt_tokens / time_to_first_token`)
3. **Decode throughput** in tokens/sec
4. **Perplexity** on the same 512-token Wikitext-2 slice (via mlx-lm's built-in `perplexity()`)

### Output

```
┌─────────────────┬──────────────┬──────────┬─────────────┬────────────┐
│ Cache           │ Peak Mem (GB)│ Mem Δ    │ Prefill t/s │ Decode t/s │
├─────────────────┼──────────────┼──────────┼─────────────┼────────────┤
│ Baseline        │ 2.41         │ —        │ 1847        │ 43.2       │
│ QJLKVCache      │ 1.42         │ -41%     │ 1204        │ 38.7       │
│ PolarKVCache    │ 0.59         │ -76%     │ 980         │ 35.1       │
│ TurboKVCache    │ 1.51         │ -37%     │ 1156        │ 37.9       │
└─────────────────┴──────────────┴──────────┴─────────────┴────────────┘
Perplexity (WikiText-2, 512 tokens):
  Baseline: 8.34 | QJL: 8.37 (+0.36%) | PolarQuant: 8.39 (+0.60%) | TurboQuant: 8.36 (+0.24%)
```

Results are saved to `benchmarks/results/YYYY-MM-DD_HH-MM.json` for reproducibility.

### Running conditions

- Allow a 30s hardware warm-up before timing (M-series chips can throttle from cold)
- Run on consistent thermal state — avoid running benchmarks while model is downloading or other GPU work is active
- Use longer prompt strings to test larger effective prefill lengths such as 1K, 4K, and 8K tokens

### Phase 1 throughput expectations

Phase 1 throughput will be **slower** than baseline because:
- Quantization adds compute at every encode step (rotation, transform, codebook lookup)
- Dequantization adds a full pass over stored data at every attention step
- No fused Metal kernels — dequantize then matmul is two separate GPU passes

Expected Phase 1 throughput: 50–90% of baseline. This is acceptable — memory savings are the Phase 1 win. Throughput improvements come in Phase 2 with fused quantized-attention kernels.

---

## 1. Distortion Validation

The most important correctness check. Each algorithm has provable distortion bounds — our implementation must match.

### 1.1 Inner Product Distortion

For a set of n random key vectors and a query q, measure:

```
relative_distortion = |⟨q, k⟩_estimated - ⟨q, k⟩_true| / |⟨q, k⟩_true|
```

Averaged over many random (q, k) pairs with d=128.

**Expected results by method and bit-width:**

| Method | Bits/dim | Mean Relative Distortion | Source |
|--------|----------|-------------------------|--------|
| QJL | 1 (m=d) | ~15-20% | Fig 3 of QJL paper |
| QJL | 3 (m=3d) | ~5-8% | Fig 3 of QJL paper |
| QJL | 5 (m=5d) | ~2-3% | Fig 3 of QJL paper |
| PolarQuant | 3.875 | ~3-5% | Theorem 1 bound |
| TurboQuant | 2.5 | ~8-10% | Section 5 of TurboQuant paper |
| TurboQuant | 3.5 | ~3-5% | Section 5 of TurboQuant paper |

### 1.2 MSE Distortion

For vector reconstruction quality:

```
normalized_mse = ||x - x_hat||² / ||x||²
```

**Expected:**
- PolarQuant at 3.875 bits: normalized MSE < 0.05
- TurboQuant at 3.5 bits: normalized MSE < 0.04 (within 2.7× of information-theoretic lower bound)

### 1.3 Angle Distribution Validation (PolarQuant-specific)

After preconditioning random vectors with the orthogonal matrix, the polar angles at each level should match the analytical distributions from Lemma 2.

**Test procedure:**
1. Generate 10,000 random vectors in ℝ^128
2. Multiply by random orthogonal P
3. Apply polar transform (4 levels)
4. For each level, compute histogram of angles
5. Compare to analytical PDF via Kolmogorov-Smirnov test

**Expected:** KS-test p-value > 0.05 for all levels. Level 1 should be approximately uniform on [0, 2π). Levels 2-4 should be increasingly concentrated around π/4.

---

## 2. Memory Profiling

### 2.1 Methodology

```python
import mlx.core as mx

mx.metal.clear_cache()
baseline_mem = mx.metal.get_active_memory()

# Run generation with cache
# ...

peak_mem = mx.metal.get_peak_memory()
cache_mem = peak_mem - baseline_mem - model_mem
```

### 2.2 Expected Compression Ratios

For Llama-3.2-3B with d=128, 8 KV heads, 32 layers:

**KV cache memory per token (both keys + values, all layers, all heads):**

| Method | Key bits/dim | Value bits/dim | Bytes/token (keys) | Bytes/token (values) | Total bytes/token | Compression vs FP16 |
|--------|-------------|----------------|--------------------|--------------------|-------------------|-------------------|
| Baseline (FP16) | 16 | 16 | 32,768 | 32,768 | 65,536 | 1.0× |
| QJLKVCache (keys only) | 3 | 16 | 6,144 + overhead | 32,768 | ~39,424 | ~1.7× |
| PolarKVCache (K+V) | 3.875 | 3.875 | ~7,936 | ~7,936 | ~15,872 | ~4.1× |
| TurboKVCache (keys only) | 3.5 | 16 | ~7,168 + overhead | 32,768 | ~40,448 | ~1.6× |

Note: To get the full compression from PolarQuant and TurboQuant, apply to BOTH keys and values. Phase 1 can start with keys-only for QJL (as the paper does) and both K+V for PolarQuant.

### 2.3 Context Length Scaling

Measure memory at various context lengths to verify linear scaling with expected slope:

```
context_lengths = [1024, 4096, 8192, 16384, 32768]
```

Plot: memory vs context length for each method. Should be linear with slope = bytes_per_token.

---

## 3. Generation Quality

### 3.1 Perplexity

Measure perplexity on a fixed evaluation text (e.g., first 2048 tokens of a Wikipedia article).

**Procedure:**
1. Load model with baseline KVCache, compute perplexity
2. Load model with each custom cache, compute perplexity
3. Report: absolute perplexity and relative change

**Expected:**
- PolarQuant at 3.875 bits: < 0.5% perplexity increase
- QJL at 3 bits: < 1% perplexity increase
- TurboQuant at 3.5 bits: < 0.5% perplexity increase ("absolute quality neutrality")

### 3.2 Needle-in-a-Haystack (Stretch Goal)

Embed a specific fact in a long context, ask the model to retrieve it.

**Procedure:**
1. Create a ~4K token "haystack" document
2. Insert a specific "needle" sentence at various positions
3. Ask the model to retrieve the needle
4. Score: retrieval accuracy at different depths

**Expected (from PolarQuant paper):**
- PolarQuant: 0.991 score (vs 0.995 exact) on Llama-3.1-8B
- Scaled expectations for Llama-3.2-3B: scores should be within 1-2% of exact baseline

---

## 4. Throughput

### 4.1 Methodology

Measure tokens per second during generation (decode phase only, not prefill).

```python
import time

start = time.perf_counter()
output = generate(model, tokenizer, prompt=prompt, prompt_cache=cache, max_tokens=200)
elapsed = time.perf_counter() - start
tok_per_sec = 200 / elapsed
```

### 4.2 Expected Results (Phase 1)

Phase 1 will likely be SLOWER than baseline because:
- Quantization adds computation at each token (rotation, transform, codebook lookup)
- Dequantization adds computation at each attention step
- No fused kernels — dequantize then matmul is two passes over data

**Realistic expectations:**
- QJL: 70-90% of baseline throughput (sign-bit ops are cheap, but the projection adds cost)
- PolarQuant: 50-80% of baseline throughput (polar transform + dequant is more work)
- TurboQuant: 50-70% of baseline throughput (two stages of decode)

The throughput win comes in Phase 2 with fused quantized-attention kernels. Phase 1's value is memory savings, which lets you run longer contexts that wouldn't fit otherwise.

---

## 5. Benchmark Scripts

### `benchmarks/run_all.py` (Primary)

```
Usage: python benchmarks/run_all.py \
    --model mlx-community/Llama-3.2-3B-Instruct-4bit \
    --max-tokens 32

Output: prints before/after table to stdout + saves benchmarks/results/<timestamp>.json
```

### `benchmarks/distortion_sweep.py`

```
Usage: python benchmarks/distortion_sweep.py [--method qjl|polar|turbo|all] [--d 128] [--n_vectors 10000]

Output: distortion_sweep.png (plot) + distortion_sweep.csv (raw data)
```

### `benchmarks/memory_profile.py`

```
Usage: python benchmarks/memory_profile.py [--model mlx-community/Llama-3.2-3B-Instruct-4bit] [--context_lengths 1024,4096,8192,16384]

Output: memory_profile.png + memory_profile.csv
```

### `benchmarks/generation_quality.py`

```
Usage: python benchmarks/generation_quality.py [--model ...] [--eval_text path/to/text.txt] [--max_tokens 2048]

Output: quality_report.txt (perplexity comparisons)
```

### `benchmarks/throughput.py`

```
Usage: python benchmarks/throughput.py [--model ...] [--prompt "Hello world"] [--max_tokens 200] [--warmup_tokens 50]

Output: throughput_report.txt (tok/s comparisons)
```
