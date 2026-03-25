# Implementation Plan

Cross-reference guide tying together the 5 spec documents. Read this alongside the individual files, not instead of them.

---

## Quick Reference

| Document | Covers |
|----------|--------|
| `docs/ALGORITHMS.md` | Exact math: estimators, transforms, codebooks, proofs |
| `docs/ARCHITECTURE.md` | Code modules, function signatures, mlx-lm integration, memory layout |
| `docs/MILESTONES.md` | What to build in what order, acceptance criteria per milestone |
| `docs/BENCHMARKS.md` | How to validate correctness + before/after performance comparison |
| `docs/PROJECT_BRIEF.md` | Why this project, constraints, directory layout |

---

## Milestone Sequence

Each milestone is a hard gate — acceptance criteria must pass before proceeding.

```
M0: Math Verification     → scripts/verify_math.py prints 4× PASS
M1: Scaffolding           → pip install + import + pytest --collect-only
M2: Preconditioning       → orthogonal matrices + codebooks tested
M3: QJL Core              → quantize / project / estimate tested
M4: PolarQuant Core       → transform / inverse / angle quant tested
M5: TurboQuant Core       → two-stage pipeline + combined estimator tested
M6: KVCache Wrappers      → all 3 caches produce coherent text via mlx-lm
M7: Benchmarks            → run_all.py prints before/after table
M8: Polish                → README, docstrings, mypy clean
```

**M0 is a hard gate.** Do not write any MLX code until `verify_math.py` passes.

---

## Algorithm Implementation Order

1. **QJL** — simplest (sign bits + asymmetric estimator). No codebooks needed.
2. **TurboQuant** — builds on QJL for Stage 2 residual correction. Shares sketch S.
3. **PolarQuant** — independent of the above, most complex (recursive transform + codebooks).

This order minimizes blocked work: TurboQuant reuses QJL code directly, so implement QJL first.

---

## Critical Math Dependencies

These are implementation pitfalls where the math has a non-obvious constraint. Violating any of them produces silently incorrect results.

| Constraint | Where documented | What breaks if violated |
|------------|-----------------|------------------------|
| Do not row-normalize sketch S | ALGORITHMS.md §1.5 | QJL estimator becomes biased |
| TurboQuant b=1 has 2/π bias | ALGORITHMS.md §3.2 | Attention scores systematically wrong at 1-bit |
| PolarQuant: d must be power of 2 | ALGORITHMS.md §2.3 | Transform produces wrong number of levels |
| Codebooks: precompute once per process | ALGORITHMS.md §4.2 | Duplicate allocation across 32 layers |
| Stage 2 sketch: same S as QJL standalone | ALGORITHMS.md §3.3 | Two different matrices instead of one shared |
| mx.eval() after update_and_fetch | ARCHITECTURE.md §1 | MLX lazy eval may not flush |

---

## Key Files by Milestone

```
M0  scripts/verify_math.py
M1  pyproject.toml
    src/turboquant/__init__.py  (stubs for all 7 modules)
    tests/conftest.py
M2  src/turboquant/preconditioning.py
    src/turboquant/codebook.py
    tests/test_preconditioning.py
    tests/test_codebook.py
M3  src/turboquant/qjl.py
    tests/test_qjl.py
M4  src/turboquant/polar.py
    tests/test_polar.py
M5  src/turboquant/turbo.py
    tests/test_turbo.py
M6  src/turboquant/cache.py
    src/turboquant/estimators.py
    tests/test_cache.py
M7  benchmarks/run_all.py
    benchmarks/distortion_sweep.py
    benchmarks/memory_profile.py
    benchmarks/generation_quality.py
    benchmarks/throughput.py
M8  README.md
    scripts/run_demo.py
    scripts/compare_methods.py
```

---

## Before/After Performance Testing

The primary validation for Phase 1 is memory reduction, not throughput.

**Run:** `python benchmarks/run_all.py --model mlx-community/Llama-3.2-3B-Instruct-4bit --max-tokens 32`

**Expected outcomes:**
- PolarKVCache: ~4.1× memory reduction, < 0.5% perplexity delta
- QJLKVCache: ~1.7× memory reduction (keys only), < 1% perplexity delta
- TurboKVCache: ~1.6× memory reduction (keys only), < 0.5% perplexity delta
- Throughput: 50–90% of baseline (slower is expected in Phase 1)

See `docs/BENCHMARKS.md §0` for measurement methodology and output format.

---

## Shared Infrastructure

Both QJL and TurboQuant use the same sketch matrix S (same seed). PolarQuant shares the rotation matrix P across all layers and heads. Codebooks are the same for every layer. These should all be singletons initialized once and passed into each cache constructor.

```python
# Initialization pattern (once per process):
from turboquant.preconditioning import make_jl_sketch, make_rotation_matrix
from turboquant.codebook import precompute_all_codebooks

sketch = make_jl_sketch(m=384, d=128, seed=137)     # shared by QJL + TurboQuant
rotation = make_rotation_matrix(d=128, seed=42)      # shared by PolarQuant + TurboQuant
codebooks = precompute_all_codebooks(d=128)          # shared by PolarQuant + TurboQuant

cache = [QJLKVCache(head_dim=128, n_kv_heads=8, sketch=sketch) for _ in range(32)]
```
