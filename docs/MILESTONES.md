# Milestones

Phased build plan. Each milestone is independently testable. Do not proceed to the next milestone until the current one's acceptance criteria are met.

---

## Milestone 0: Math Verification (Gate)

**Goal:** Prove the mathematical foundations are correct in pure NumPy before writing any MLX or mlx-lm code. This milestone is a hard gate — nothing downstream should be started until all 4 checks pass.

**Tasks:**
1. Write `scripts/verify_math.py` with 4 standalone checks (see ARCHITECTURE.md for check specs):
   - Check 1: QJL estimator unbiasedness (arcsine law)
   - Check 2: PolarQuant round-trip identity (lossless transform)
   - Check 3: TurboQuant 2/π bias and correction factor
   - Check 4: Lloyd-Max MSE vs Bennett's theoretical bound
2. Run all checks. Fix implementation until all print PASS.

**Acceptance:**
- `python scripts/verify_math.py` prints exactly 4 lines of `PASS` with no failures
- Script completes in < 60s
- Zero external dependencies beyond numpy and scipy

---

## Milestone 1: Project Scaffolding

**Goal:** Working dev environment, empty module structure, can import and run tests.

**Tasks:**
1. Create `pyproject.toml` with dependencies: `mlx>=0.22.0`, `mlx-lm>=0.22.0`, `numpy`, `scipy`, `pytest`
2. Create `src/turboquant/__init__.py` and all module stubs from ARCHITECTURE.md
3. Create `tests/` with empty test files
4. Verify: `pip install -e .` succeeds, `import turboquant` works, `pytest` discovers tests

**Acceptance:**
- `pip install -e ".[dev]"` installs without errors
- `python -c "import turboquant"` succeeds
- `pytest --collect-only` finds all test files

---

## Milestone 2: Preconditioning & Codebooks

**Goal:** Shared infrastructure that all three methods depend on.

**Tasks:**
1. Implement `make_rotation_matrix(d, seed)` — generate d×d orthogonal matrix via QR of random Gaussian
2. Implement `make_jl_sketch(m, d, seed, orthogonalize)` — generate m×d sketch, optionally QR-orthogonalize rows
3. Implement `polar_angle_pdf(psi, level)` — analytical PDF from Lemma 2 of PolarQuant paper
4. Implement `build_polar_codebook(level, n_bits)` — sample from PDF, run 1D k-means, return boundaries + centroids
5. Implement `build_beta_codebook(d, n_bits)` — for TurboQuant Stage 1 scalar quantization
6. Implement `precompute_all_codebooks()` — bundle everything

**Tests:**
- `make_rotation_matrix`: P^T @ P = I (within 1e-5), deterministic from same seed, different from different seed
- `make_jl_sketch`: orthogonalized rows have unit norm and are pairwise orthogonal
- `polar_angle_pdf`: integrates to 1.0 over the domain, matches histogram of sampled Gaussian polar angles
- `build_polar_codebook`: centroids are sorted, within the domain [0, π/2] (or [0, 2π) for level 1), MSE on held-out samples is lower than uniform quantization
- `build_beta_codebook`: centroids are sorted, within [0, 1] range

**Acceptance:**
- All tests pass
- Codebook construction completes in < 10 seconds for all levels
- PDF validation: KL divergence between analytical and empirical distributions < 0.01

---

## Milestone 3: QJL Core

**Goal:** Working QJL quantization, dequantization, and inner product estimation.

**Tasks:**
1. Implement `qjl_quantize_keys(keys, sketch)` — project + sign + store norms
2. Implement `qjl_project_query(query, sketch)` — full-precision projection
3. Implement `qjl_estimate_scores(query_projected, key_signs, key_norms)` — asymmetric estimator
4. Implement bit packing: sign bits → uint8 arrays and back

**Tests:**
- Unbiasedness: over 10,000 random (q, k) pairs with random sketch, mean(estimated - true) < 0.01
- Distortion: relative error |estimated - true| / |true| < ε for m ≥ 2r²ε⁻²log(n), as per Theorem 3.4
- Bit packing round-trip: pack → unpack = identity
- Shape correctness: all intermediate tensors have expected shapes for batch/heads/seq dims

**Acceptance:**
- Mean relative distortion on attention scores < 5% for m = 3 × d (3-bit equivalent)
- Mean relative distortion < 2% for m = 5 × d (5-bit equivalent)
- All ops work on batched inputs with multiple heads

---

## Milestone 4: PolarQuant Core

**Goal:** Working polar transform, angle quantization, and reconstruction.

**Tasks:**
1. Implement `polar_transform(x, n_levels)` — recursive Cartesian → polar (Algorithm 1 from paper)
2. Implement `polar_inverse(radius, angles)` — reverse transform
3. Implement `quantize_angles(angles, boundaries, centroids)` — nearest-centroid assignment
4. Implement `dequantize_angles(indices, centroids)` — index → centroid lookup

**Tests:**
- Round-trip without quantization: `polar_inverse(polar_transform(x)) ≈ x` (within 1e-6)
- Round-trip with quantization: MSE matches theoretical bound from Theorem 1 (O(ε) per O(log(1/ε)) bits)
- Angle distributions: empirical histogram of angles at each level matches analytical PDF from Lemma 2 (KS-test p > 0.05 on preconditioned Gaussian vectors)
- Correct dimensions: level ℓ produces d/2^ℓ angles

**Acceptance:**
- Lossless round-trip error < 1e-5 (no quantization)
- Quantized round-trip: normalized MSE < 0.05 for 4/2/2/2 bit config (~3.875 bits/dim)
- Angle distribution KS-test passes for all 4 levels

---

## Milestone 5: TurboQuant Core

**Goal:** Working two-stage quantization with combined estimator.

**Tasks:**
1. Implement `turbo_quantize(x, rotation, sketch, codebook, n_bits_stage1)` — full encode
2. Implement `turbo_dequantize(encoded, rotation, codebook)` — Stage 1 reconstruction
3. Implement `turbo_estimate_scores(query, encoded_keys, ...)` — combined estimator (Stage 1 + Stage 2 QJL correction)

**Tests:**
- Stage 1 only MSE: matches scalar quantization bounds for Beta distribution
- Combined estimator unbiasedness: mean error < 0.01 over 10,000 random pairs
- Combined estimator distortion: within ~2.7× of information-theoretic lower bound (from paper)
- Residual norm: ||e|| / ||x|| decreases with more Stage 1 bits (sanity check)

**Acceptance:**
- Combined estimator is measurably less biased than Stage 1 alone
- Distortion at 3.5 bits/dim is comparable to PolarQuant at 3.875 bits/dim
- All ops handle batched multi-head inputs

---

## Milestone 6: KVCache Wrappers

**Goal:** Drop-in cache classes that work with `mlx_lm.generate()`.

**Tasks:**
1. Implement `QJLKVCache` with full `update_and_fetch` interface
2. Implement `PolarKVCache` with full `update_and_fetch` interface
3. Implement `TurboKVCache` with full `update_and_fetch` interface
4. Implement `offset` property and `state` property for all three
5. Handle edge cases: first token (empty cache), batched prefill (multiple tokens at once)

**Tests:**
- Load `mlx-community/Llama-3.2-3B-Instruct-4bit`, generate 50 tokens with each cache type — no crashes
- Output is coherent English (manual inspection)
- `cache.offset` correctly tracks token count
- Prefill: process 100 tokens at once, then generate 1 at a time — same result as 1 at a time throughout

**Acceptance:**
- All three cache types produce coherent text on at least 5 different prompts
- No shape errors or NaN values during generation
- Memory usage (via `mx.metal.get_active_memory()`) is measurably lower than baseline KVCache

---

## Milestone 7: Benchmarks & Validation

**Goal:** Quantitative evidence that the implementations match paper claims, with paired before/after comparison.

**Tasks:**
1. `benchmarks/run_all.py`: paired before/after comparison — baseline KVCache vs all 3 custom caches on same model/prompt. Outputs table + JSON. See ARCHITECTURE.md Section 5 for output format and measurement methodology.
2. `memory_profile.py`: measure peak memory at context lengths 1K, 4K, 8K, 16K, 32K for each cache type. Verify linear scaling.
3. `distortion_sweep.py`: plot distortion vs bits for QJL, PolarQuant, TurboQuant — compare to paper's theoretical curves
4. `generation_quality.py`: measure perplexity on a fixed 512-token Wikitext-2 slice for each method
5. `throughput.py`: prefill and decode tokens/sec for each method vs baseline

**Expected Results (from papers):**
- PolarQuant: ≥4.1× memory compression with < 0.5% perplexity degradation
- QJL: ~1.7× memory compression on keys at 3 bits
- TurboQuant: ~1.6× memory compression on keys at 3.5 bits/dim
- Throughput: Phase 1 will be **slower** than baseline (dequantization overhead, no fused kernels). Expected 50–90% of baseline. This is expected — memory savings are the Phase 1 win.

**Acceptance:**
- `run_all.py` produces complete before/after table for all 3 methods vs baseline
- Memory reduction matches expected ratios (within 20%)
- Perplexity degradation < 2% for all methods at their recommended bit-widths
- Distortion curves qualitatively match paper figures
- All benchmark scripts run to completion and produce plots/tables
- Results JSON saved to `benchmarks/results/`

---

## Milestone 8: Polish & Documentation

**Goal:** Clean, documented, usable project.

**Tasks:**
1. Write `README.md` with installation, quickstart, method comparison
2. Add docstrings to all public functions
3. Add type hints throughout
4. Create `scripts/run_demo.py` — interactive demo comparing all methods
5. Create `scripts/compare_methods.py` — automated comparison table

**Acceptance:**
- A new user can clone, install, and run the demo in < 5 minutes
- All public APIs have docstrings
- `mypy` passes with no errors (or minimal ignores for MLX internals)
