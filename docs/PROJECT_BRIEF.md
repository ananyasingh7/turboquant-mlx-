# TurboQuant-MLX: KV Cache Quantization for Apple Silicon

## What This Is

A from-scratch implementation of three research algorithms — **QJL**, **PolarQuant**, and **TurboQuant** — as drop-in KV cache backends for `mlx-lm` on Apple Silicon. These replace the existing `QuantizedKVCache` (which uses standard block-wise scalar quantization) with theoretically near-optimal, zero-overhead quantization methods from Google Research.

## Why It Matters

Standard KV cache quantization (what mlx-lm ships today) stores scale + zero-point constants per block, adding 1–2 bits of overhead per number. At 2-bit quantization, that overhead can double the effective bit-width. QJL/PolarQuant/TurboQuant eliminate this overhead entirely through mathematical properties of random projections and polar coordinate transforms, achieving 3–4 bit KV cache compression with zero accuracy loss and no fine-tuning.

## Target Hardware

- Apple M4 Max (Mac Studio) — primary development target
- Any Apple Silicon Mac with MLX support (M1+)
- All computation via MLX (Metal GPU acceleration, unified memory)

## Target Model

- **Llama-3.2-3B-Instruct** (4-bit MLX variant from mlx-community)
- Chosen because: pure attention architecture (no SSM/Mamba hybrid issues), well-tested in mlx-lm, small enough for fast iteration, KVCache-compatible (not RotatingKVCache)
- Head dimension: d=128, 32 layers, GQA with 8 KV heads
- The implementation should be model-agnostic — any mlx-lm model using standard `KVCache` should work

## Papers Implemented

1. **QJL** — "1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead" (Zandieh, Daliri, Han — AAAI 2025). [arXiv:2406.03482](https://arxiv.org/abs/2406.03482), [Code](https://github.com/amirzandieh/QJL)
2. **PolarQuant** — "Quantizing KV Caches with Polar Transformation" (Han, Kacham, Karbasi, Mirrokni, Zandieh — AISTATS 2026). [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
3. **TurboQuant** — "Online Vector Quantization with Near-optimal Distortion Rate" (Zandieh, Daliri, Hadian, Mirrokni — ICLR 2026). [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)

## Architecture Overview

```
turboquant-mlx/
├── README.md
├── CLAUDE.md
├── docs/
│   ├── PROJECT_BRIEF.md          # This file
│   ├── ALGORITHMS.md             # Mathematical specifications for all 3 algorithms
│   ├── ARCHITECTURE.md           # Code architecture and mlx-lm integration design
│   ├── MILESTONES.md             # Phased build plan with acceptance criteria
│   ├── BENCHMARKS.md             # Evaluation methodology and expected results
│   └── plan.md                   # Cross-reference implementation guide (milestone map)
├── src/
│   └── turboquant/
│       ├── __init__.py
│       ├── qjl.py                # QJL: random projection + sign-bit quantization
│       ├── polar.py              # PolarQuant: recursive polar transform + angle quantization
│       ├── turbo.py              # TurboQuant: PolarQuant stage 1 + QJL residual stage 2
│       ├── codebook.py           # 1D k-means codebook construction for angle quantization
│       ├── preconditioning.py    # Random rotation matrix generation (shared across all methods)
│       ├── cache.py              # mlx-lm KVCache-compatible wrappers (QJLKVCache, PolarKVCache, TurboKVCache)
│       └── estimators.py         # Inner product estimators (asymmetric for QJL, polar dequant, turbo combined)
├── tests/
│   ├── test_qjl.py              # Unit: projection, sign-bit, inner product estimator accuracy
│   ├── test_polar.py            # Unit: polar transform, angle distributions, codebook, round-trip
│   ├── test_turbo.py            # Unit: combined pipeline, distortion bounds
│   ├── test_cache.py            # Integration: drop-in with mlx-lm generate loop
│   └── test_distortion.py       # Numerical: verify distortion matches paper's theoretical bounds
├── benchmarks/
│   ├── run_all.py               # PRIMARY: paired before/after comparison (all methods vs baseline)
│   ├── memory_profile.py        # Measure KV cache memory at various context lengths
│   ├── distortion_sweep.py      # Distortion vs bit-width across dimensions
│   ├── generation_quality.py    # Perplexity and needle-in-haystack on Llama-3.2-3B
│   └── throughput.py            # Tokens/sec comparison vs baseline and QuantizedKVCache
├── scripts/
│   ├── verify_math.py           # GATE: math correctness checks (must pass before cache code)
│   ├── run_demo.py              # Quick interactive demo
│   └── compare_methods.py       # Side-by-side comparison of all cache backends
├── pyproject.toml
└── README.md
```

## Key Constraints

1. **Pure MLX** — no PyTorch, no CUDA. All tensor ops via `mlx.core`. No custom Metal kernels in phase 1 (pure MLX ops only; Metal kernels are a phase 2 optimization).
2. **Drop-in compatible** — each cache backend must implement the same interface as `mlx_lm.models.cache.KVCache` so it works with `mlx_lm.generate()` without model modifications.
3. **Online/streaming** — quantization happens token-by-token as KV pairs arrive during generation, not as a batch post-hoc step.
4. **Deterministic randomness** — all random matrices (JL sketches, rotation matrices) are seeded and regenerated from seed, never stored. This is what makes the overhead "zero."

## Dependencies

```
mlx >= 0.22.0
mlx-lm >= 0.22.0
numpy  # for codebook precomputation only
scipy  # for special functions in angle distribution (Gamma, Beta)
```

## How to Read the Docs

1. Start with `ALGORITHMS.md` — it specifies exactly what each function computes, mathematically
2. Then `ARCHITECTURE.md` — it maps the math to code modules and the mlx-lm integration surface
3. Then `MILESTONES.md` — phased build plan, what to implement in what order
4. `BENCHMARKS.md` is reference for validation — use it to verify correctness after each milestone
5. `plan.md` is the cross-reference guide — maps milestones to files and flags critical math dependencies

**Implementation gate:** `scripts/verify_math.py` must print 4× PASS before any cache code is written (see MILESTONES.md M0).
