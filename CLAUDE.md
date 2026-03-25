# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

Math-first MLX implementation of three KV cache quantization algorithms for Apple Silicon, targeting Llama-3.2-3B-Instruct:

- **QJL** (AAAI 2025) — Quantized Johnson-Lindenstrauss: binary sign quantization of projected keys, asymmetric estimator for attention scores
- **PolarQuant** (AISTATS 2026) — Recursive Cartesian→polar transform with level-specific angle codebooks; 4.1× compression
- **TurboQuant** (ICLR 2026) — Two-stage: scalar quantization on rotated keys + QJL residual correction

All three achieve 3–4× memory reduction with near-zero accuracy loss. See `ALGORITHMS.md` for exact math, `ARCHITECTURE.md` for module design, `MILESTONES.md` for the phased build plan.

## Commands

```bash
# Install (editable, with dev deps)
pip install -e ".[dev]"

# Run all tests
pytest -q tests

# Run a single test file
pytest tests/test_cache.py -v

# Math gate (must pass before any algorithm work)
python scripts/verify_math.py

# Full benchmark (requires downloaded model)
python benchmarks/run_all.py --model mlx-community/Llama-3.2-3B-Instruct-4bit --max-tokens 32

# Distortion sweep (no model needed)
python benchmarks/distortion_sweep.py
```

## Architecture

### Module Map (`src/turboquant/`)

| Module | Role |
|---|---|
| `bits.py` | Pack/unpack 1/2/4/8-bit values into uint8 arrays |
| `preconditioning.py` | Cached generation of orthogonal rotation matrix P and JL sketch S |
| `qjl.py` | QJL core: project keys via S, sign-quantize, estimate ⟨q,k⟩ via arcsine law |
| `polar.py` | 4-level Cartesian↔polar transform; angle quantization/dequantization |
| `turbo.py` | Two-stage pipeline: Stage1 rotation+scalar quant, Stage2 QJL on residual |
| `codebooks.py` | Lloyd-Max codebook precomputation from analytical angle/Gaussian PDFs |
| `cache.py` | `PolarKVCache`, `QJLCache`, `TurboCache` — drop-in `mlx_lm.models.cache.KVCache` replacements |
| `estimators.py` | Attention score computation for each method |
| `llama_patch.py` | Monkey-patches Llama attention to call `cache.attend()` for QJL/Turbo |

### Cache Interface Split

**PolarKVCache** uses `update_and_fetch()` — dequantizes K/V back to full precision before attention. Standard mlx-lm attention computes scores normally.

**QJLCache / TurboCache** use `update()` + `attend()` — these never dequantize; attention scores are estimated directly from compressed representations. Requires `patch_llama_attention()` to be called first so the Llama model dispatches to `cache.attend()`.

### Codebook Precomputation

`default_codebooks()` in `codebooks.py` builds all codebooks once at import time. Polar codebooks are per-level (4 levels, different bit budgets: 4/2/2/2 bits). TurboQuant scalar codebooks target a Beta distribution optimal for rotated Gaussian vectors.

## Critical Math Constraints

Violating these silently breaks correctness — no runtime error will surface:

- **Do NOT row-normalize sketch S** — QJL estimator becomes biased (`preconditioning.py`)
- **TurboQuant b=1 has 2/π scaling bias** — must apply correction factor in `turbo_estimate_scores()`
- **d must be power of 2** — polar transform assumes exactly 4 recursive levels
- **Stage 2 sketch must reuse the same S as QJL** — not a fresh matrix
- **Call `mx.eval()` after `update_and_fetch()`** — MLX lazy eval won't flush otherwise

## Testing Approach

Tests use small dims (d=8, m=16) for speed. Each module has a dedicated test file checking: shape correctness, round-trip accuracy, orthogonality, and GQA support (`n_heads > n_kv_heads`). `test_llama_patch.py` verifies the monkey-patch routes through `cache.attend()`.

The math gate (`scripts/verify_math.py`) runs 4 pure-NumPy checks: QJL unbiasedness, polar round-trip error < 1e-5, TurboQuant 2/π bias correction, Lloyd-Max MSE within 5% of theoretical bound.

## Dependencies

- `mlx >= 0.22`, `mlx-lm >= 0.22` — Apple Silicon only
- `numpy >= 1.26`, `scipy >= 1.12` — codebook optimization (Lloyd-Max via k-means)
- Python 3.11+
