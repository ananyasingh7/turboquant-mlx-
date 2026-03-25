# Architecture & Integration Design

This document maps the algorithms from `ALGORITHMS.md` to Python modules and defines how they integrate with `mlx-lm`.

---

## 1. mlx-lm KVCache Interface

Our custom caches must be drop-in replacements for `mlx_lm.models.cache.KVCache`. The existing interface (as of mlx-lm ~0.22):

```python
class KVCache:
    def __init__(self, head_dim: int = 0, n_kv_heads: int = 0):
        ...

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """
        Append new keys/values and return the full cache contents.
        keys shape:   (batch, n_kv_heads, seq_len, head_dim)
        values shape: (batch, n_kv_heads, seq_len, head_dim)
        Returns:      (all_keys, all_values) with same shape convention
        """
        ...

    @property
    def offset(self) -> int:
        """Number of tokens currently in cache."""
        ...

    @property
    def state(self):
        """Serializable state for prompt caching."""
        ...
```

The attention layers in mlx-lm models call `cache.update_and_fetch(keys, values)` and use the returned full K, V tensors for `mx.fast.scaled_dot_product_attention()`.

**Key design decision:** Our caches store quantized representations internally but return **dequantized** full-precision tensors from `update_and_fetch`. This means the attention computation itself is unchanged — only the storage format is compressed. Phase 2 can optimize this with fused quantized-attention ops, but phase 1 keeps it simple.

---

## 2. Module Breakdown

### `scripts/verify_math.py` — Math Verification Gate

**Must pass before any cache code is written.** Four pure-NumPy checks that validate the mathematical foundations of all three algorithms. Runs in < 60s.

```
Check 1: QJL estimator unbiasedness
  - Generate N=10,000 random (q, k) pairs, d=128, m=128
  - Compute: estimated = (‖k‖/m) * ⟨S·q, sign(S·k)⟩ for each pair
  - Assert: |mean(estimated - true)| / mean(|true|) < 0.01  → PASS/FAIL

Check 2: PolarQuant round-trip identity (lossless transform)
  - Generate 1,000 random unit vectors in ℝ^128
  - Assert: max(|polar_inverse(polar_transform(x)) - x|) < 1e-5  → PASS/FAIL

Check 3: TurboQuant 2/π bias verification
  - Generate N=10,000 Gaussian pairs (x, y)
  - Assert: |E[sign(x_i)·y_i] / E[x_i·y_i] - 2/π| < 0.01  → PASS/FAIL
  - Assert: applying correction π/2 restores unbiasedness within 1%  → PASS/FAIL

Check 4: Lloyd-Max MSE vs Bennett's theoretical bound
  - Build b-bit Gaussian codebooks for b in {1, 2, 3, 4}
  - Assert: empirical_MSE / (π√3/2 · 2^(-2b) · σ²) < 1.05 for all b  → PASS/FAIL
```

All 4 checks printing PASS is a hard gate — no subsequent milestones should be started until this passes.

---

### `src/turboquant/preconditioning.py`

Shared random matrix generation.

```python
def make_rotation_matrix(d: int, seed: int = 42) -> mx.array:
    """Generate d×d random orthogonal matrix from seed. Returns P where P^T @ P = I."""

def make_jl_sketch(m: int, d: int, seed: int = 137, orthogonalize: bool = True) -> mx.array:
    """Generate m×d JL sketch matrix. If orthogonalize=True, QR-orthogonalize the rows."""
```

Both functions are deterministic given seed. Matrices are generated lazily on first use and cached in-memory for the session (they're needed at every encode/decode step).

### `src/turboquant/qjl.py`

QJL core operations.

```python
def qjl_quantize_keys(keys: mx.array, sketch: mx.array) -> tuple[mx.array, mx.array]:
    """
    Quantize keys via JL projection + sign.
    keys: (batch, n_heads, seq_len, head_dim)
    sketch: (m, head_dim)
    Returns: (signs: uint8 packed bits, norms: float16 per token)
    """

def qjl_project_query(query: mx.array, sketch: mx.array) -> mx.array:
    """
    Project query through sketch WITHOUT quantization.
    query: (batch, n_heads, 1, head_dim)  [current token only]
    Returns: (batch, n_heads, 1, m) in full precision
    """

def qjl_estimate_scores(query_projected: mx.array, key_signs: mx.array, key_norms: mx.array) -> mx.array:
    """
    Compute asymmetric inner product estimates for attention scores.
    Returns: (batch, n_heads, 1, seq_len) attention logits
    """
```

**Bit packing:** Store sign bits as uint8 arrays (8 signs per byte). For m=384: 48 bytes per token per head.

### `src/turboquant/polar.py`

PolarQuant core operations.

```python
def polar_transform(x: mx.array, n_levels: int = 4) -> tuple[mx.array, list[mx.array]]:
    """
    Recursive Cartesian → Polar transform.
    x: (..., d) — last dim is the vector to transform
    n_levels: number of recursion levels (paper uses 4)
    Returns: (radius_vectors, [angle_level_1, ..., angle_level_L])
      radius_vectors shape: (..., d // 2^n_levels)
      angle_level_ℓ shape: (..., d // 2^ℓ)
    """

def polar_inverse(radius: mx.array, angles: list[mx.array]) -> mx.array:
    """
    Polar → Cartesian reconstruction.
    Reverses polar_transform.
    Returns: (..., d)
    """

def quantize_angles(angles: mx.array, codebook_boundaries: mx.array, codebook_centroids: mx.array) -> mx.array:
    """
    Quantize angles to nearest centroid index.
    Returns: uint8 indices
    """

def dequantize_angles(indices: mx.array, codebook_centroids: mx.array) -> mx.array:
    """
    Map indices back to centroid values.
    Returns: float angles
    """
```

### `src/turboquant/codebook.py`

Codebook construction for PolarQuant and TurboQuant. See ALGORITHMS.md Section 4.2 for the precompute-once-per-process requirement.

```python
def polar_angle_pdf(psi: np.ndarray, level: int) -> np.ndarray:
    """
    Analytical PDF of angle at given level after Gaussian preconditioning.
    Level 1: uniform on [0, 2π)
    Level ℓ≥2: f(ψ) = [Γ(2^{ℓ-1}) / (2^{2^{ℓ-1}-2} × Γ(2^{ℓ-2})²)] × sin^{2^{ℓ-1}-1}(2ψ)
    """

def build_polar_codebook(level: int, n_bits: int, n_samples: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """
    Build optimal codebook for a PolarQuant level via 1D k-means on sampled angles.
    Returns: (boundaries, centroids) as numpy arrays.
    Boundaries has 2^n_bits + 1 entries, centroids has 2^n_bits entries.
    """

def build_beta_codebook(d: int, n_bits: int, n_samples: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """
    Build optimal codebook for TurboQuant Stage 1 per-coordinate quantization.
    Distribution: after rotation, each coordinate of the unit vector ~ Beta(1/2, (d-1)/2).
    Returns: (boundaries, centroids)
    """

def precompute_all_codebooks(d: int = 128, polar_levels: int = 4,
                              polar_bits: list[int] = [4, 2, 2, 2],
                              turbo_bits: int = 2) -> dict:
    """
    Precompute all codebooks needed for PolarQuant and TurboQuant.
    Returns dict of mx.array codebooks ready for quantize/dequantize ops.
    Call once at initialization.
    """
```

Uses numpy/scipy for the one-time precomputation (scipy.special.gamma, scipy.stats.beta, sklearn.cluster.KMeans or custom 1D k-means). Results converted to mx.array for runtime use.

### `src/turboquant/turbo.py`

TurboQuant combined pipeline.

```python
def turbo_quantize(x: mx.array, rotation: mx.array, sketch: mx.array,
                   scalar_codebook: tuple, n_bits_stage1: int = 2) -> dict:
    """
    Full TurboQuant encode: Stage 1 (rotation + scalar quant) + Stage 2 (QJL on residual).
    x: (..., d)
    Returns dict with keys:
      'stage1_indices': uint8 per-coordinate quantized indices
      'norm': float16 vector norm
      'residual_signs': uint8 packed QJL signs of residual
      'residual_norm': float16 residual norm
    """

def turbo_dequantize(encoded: dict, rotation: mx.array, scalar_codebook: tuple) -> mx.array:
    """
    Reconstruct vector from Stage 1 only (for standard attention path).
    Returns: (..., d)
    """

def turbo_estimate_scores(query: mx.array, encoded_keys: list[dict],
                           rotation: mx.array, sketch: mx.array,
                           scalar_codebook: tuple) -> mx.array:
    """
    Compute attention logits using Stage 1 reconstruction + Stage 2 QJL correction.
    This is the full unbiased estimator.
    Returns: (batch, n_heads, 1, seq_len)
    """
```

### `src/turboquant/estimators.py`

Unified attention score estimation.

```python
def attention_scores_qjl(query, cache_state, sketch, scale) -> mx.array:
    """Full QJL attention score computation."""

def attention_scores_polar(query, cache_state, rotation, codebooks, scale) -> mx.array:
    """Full PolarQuant attention: dequant all keys, matmul with query."""

def attention_scores_turbo(query, cache_state, rotation, sketch, codebooks, scale) -> mx.array:
    """Full TurboQuant attention: Stage 1 matmul + Stage 2 correction."""
```

### `src/turboquant/cache.py`

The mlx-lm compatible cache wrappers.

```python
class QJLKVCache:
    """
    Drop-in KVCache replacement using QJL for keys.
    Values stored in float16 (or standard QuantizedKVCache).

    Constructor args:
      head_dim: int (e.g., 128)
      n_kv_heads: int (e.g., 8)
      bits_per_dim: int = 3 (controls sketch dimension m = bits * head_dim)
      seed: int = 42
    """

    def update_and_fetch(self, keys, values):
        # 1. Quantize new keys via QJL
        # 2. Append to internal binary cache
        # 3. For return: dequantize all keys (or use estimator)
        # 4. Return (all_keys_dequantized, all_values)
        ...

class PolarKVCache:
    """
    Drop-in KVCache replacement using PolarQuant for keys and values.

    Constructor args:
      head_dim: int
      n_kv_heads: int
      n_levels: int = 4
      bits_per_level: list[int] = [4, 2, 2, 2]
      seed: int = 42
    """

    def update_and_fetch(self, keys, values):
        # 1. Precondition new keys/values: x_rot = x @ P
        # 2. Polar transform
        # 3. Quantize angles with level-specific codebooks
        # 4. Store: quantized angles + radius vectors
        # 5. For return: dequantize (polar inverse + P^T) all tokens
        # 6. Return (all_keys, all_values)
        ...

class TurboKVCache:
    """
    Drop-in KVCache replacement using TurboQuant for keys.

    Constructor args:
      head_dim: int
      n_kv_heads: int
      stage1_bits: int = 2
      seed: int = 42
    """

    def update_and_fetch(self, keys, values):
        # 1. TurboQuant encode new keys (Stage 1 + Stage 2)
        # 2. Append encoded state to internal cache
        # 3. For return: dequantize via Stage 1 only (fast path)
        # 4. Return (all_keys_dequantized, all_values)
        # Note: Stage 2 correction is applied when using turbo_estimate_scores
        ...
```

---

## 3. Integration with mlx-lm

### Usage Pattern

```python
from mlx_lm import load, generate
from turboquant.cache import PolarKVCache

model, tokenizer = load("mlx-community/Llama-3.2-3B-Instruct-4bit")

# Create custom cache — one per layer
num_layers = len(model.layers)
cache = [PolarKVCache(head_dim=128, n_kv_heads=8) for _ in range(num_layers)]

# Generate using mlx-lm's standard generate loop
response = generate(
    model, tokenizer,
    prompt="What is the meaning of life?",
    prompt_cache=cache,
    max_tokens=200
)
```

### What `generate()` Does Internally

1. Tokenizes prompt
2. Runs model forward pass with `cache=cache`
3. Each attention layer calls `cache[layer].update_and_fetch(keys, values)`
4. Uses returned K, V for `mx.fast.scaled_dot_product_attention()`
5. Repeats for each generated token

Our caches intercept at step 3 — compress on write, decompress on read.

### Phase 1 vs Phase 2

**Phase 1 (this project):** Dequantize in `update_and_fetch`, return full-precision tensors. The attention computation is unchanged. This validates correctness and measures memory savings.

**Phase 2 (future):** Custom attention that operates directly on quantized representations (e.g., QJL's asymmetric estimator computes scores without ever dequantizing). This would require either:
- Custom MLX ops / Metal kernels for quantized matmul
- Or monkey-patching the model's attention forward to use our estimators

Phase 2 is where the throughput gains come from. Phase 1 gets memory savings only.

---

## 4. Memory Layout

### QJLKVCache Internal Storage

Per layer, per head:
```
key_signs:  mx.array of uint8, shape (max_seq, m // 8)    # packed sign bits
key_norms:  mx.array of float16, shape (max_seq,)          # one norm per token
values:     mx.array of float16, shape (max_seq, head_dim)  # uncompressed
```

Memory per token per head (d=128, m=384):
- Keys: 384 bits + 16 bits = 400 bits = 50 bytes
- Values: 128 × 16 = 2048 bits = 256 bytes (uncompressed)
- Key compression: 50/256 = ~5x reduction on keys

### PolarKVCache Internal Storage

Per layer, per head (L=4, d=128):
```
key_angles_L1:  mx.array of uint8, shape (max_seq, 32)     # 4-bit × 64 angles → 2 angles/byte
key_angles_L2:  mx.array of uint8, shape (max_seq, 8)      # 2-bit × 32 angles → 4 angles/byte
key_angles_L3:  mx.array of uint8, shape (max_seq, 4)      # 2-bit × 16 angles → 4 angles/byte
key_angles_L4:  mx.array of uint8, shape (max_seq, 2)      # 2-bit × 8 angles  → 4 angles/byte
key_radii:      mx.array of float16, shape (max_seq, 8)    # 8-dim radius vector, full precision
```

Bit packing: Level 1 (4-bit) uses 2 angles per byte via `(a0 << 4) | a1`. Levels 2–4 (2-bit) use 4 angles per byte via `(a0 << 6) | (a1 << 4) | (a2 << 2) | a3`. Use `mx.packbits` / manual shifting; standard `mx.packbits` only handles 1-bit so manual shifting is needed for 2-bit and 4-bit packing.

Memory per token per head: 256 + 64 + 32 + 16 + 128 = 496 bits = 62 bytes (vs 256 bytes uncompressed) = **4.1× reduction**

### TurboKVCache Internal Storage

Per layer, per head (stage1=2bit, stage2=1bit, d=128):
```
key_stage1_indices:  mx.array of uint8, shape (max_seq, d // 4)  # 2-bit packed
key_norm:            mx.array of float16, shape (max_seq,)
key_residual_signs:  mx.array of uint8, shape (max_seq, d // 8)  # 1-bit packed
key_residual_norm:   mx.array of float16, shape (max_seq,)
```

Memory per token per head: 2×128 + 16 + 128 + 16 = 416 bits = 52 bytes = **~5x reduction on keys**

---

## 5. Before/After Performance Benchmarking

### `benchmarks/run_all.py` — Primary Comparison Entry Point

Runs a **paired** baseline vs. compressed benchmark on the same model, prompt, and hardware. Every metric is collected twice — once with stock `mlx_lm.models.cache.KVCache` (baseline), then once for each custom cache — in the same Python process (model weights loaded once).

**Output format:**
```
┌─────────────────┬──────────────┬──────────┬─────────────┬────────────┐
│ Cache           │ Peak Mem (GB)│ Mem Δ    │ Prefill t/s │ Decode t/s │
├─────────────────┼──────────────┼──────────┼─────────────┼────────────┤
│ Baseline        │ 2.41         │ —        │ 1847        │ 43.2       │
│ QJLKVCache      │ 1.42         │ -41%     │ 1204        │ 38.7       │
│ PolarKVCache    │ 0.59         │ -76%     │ 980         │ 35.1       │
│ TurboKVCache    │ 1.51         │ -37%     │ 1156        │ 37.9       │
└─────────────────┴──────────────┴──────────┴─────────────┴────────────┘
Perplexity (WikiText-2 512 tokens):
  Baseline: 8.34 | QJL: 8.37 (+0.36%) | PolarQuant: 8.39 (+0.60%) | TurboQuant: 8.36 (+0.24%)
```

**Measurement methodology:**
- **Memory:** `mx.metal.reset_peak_memory()` before each run; `mx.metal.get_peak_memory()` after prefill
- **Prefill t/s:** `n_prompt_tokens / time_to_first_token`
- **Decode t/s:** `n_decode_tokens / decode_elapsed`
- **Perplexity:** mlx-lm's built-in `perplexity()` on the same fixed 512-token Wikitext-2 slice for all methods
- Results written to `benchmarks/results/YYYY-MM-DD_HH-MM.json` for reproducibility

**CLI:**
```
python benchmarks/run_all.py \
    --model mlx-community/Llama-3.2-3B-Instruct-4bit \
    --max-tokens 32
```

**Phase 1 note:** Throughput will be slower than baseline because dequantization adds compute at every attention step and there are no fused Metal kernels. The Phase 1 win is memory reduction. Throughput improvements come in Phase 2 with fused quantized-attention ops.

---

## 6. Testing Strategy

### Unit Tests (per module)
- `preconditioning.py`: verify orthogonality (P^T @ P = I within float tolerance), determinism from seed
- `qjl.py`: estimator is unbiased (mean over many random draws), distortion within bounds
- `polar.py`: round-trip accuracy (transform → inverse = identity within tolerance), angle distribution matches analytical form
- `codebook.py`: codebook centroids minimize MSE on sampled angles, codebook is monotonic
- `turbo.py`: combined estimator is unbiased, distortion within paper's ~2.7× bound

### Integration Tests
- Drop each cache type into `mlx_lm.generate()` and verify it produces coherent text
- Compare perplexity on a fixed prompt against baseline (full-precision KVCache)
- Measure actual memory reduction via `mx.metal.get_active_memory()`

### Numerical Validation
- Plot empirical distortion vs theoretical bounds from each paper
- Reproduce Figure 2 from PolarQuant paper: angle distribution with/without preconditioning
- Reproduce distortion-vs-bits curves from TurboQuant paper
