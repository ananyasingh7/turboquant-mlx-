# Algorithm Specifications

This document specifies the exact mathematical operations for QJL, PolarQuant, and TurboQuant. All notation follows the original papers. Implementations should be verifiable against these specs.

---

## 1. QJL (Quantized Johnson-Lindenstrauss)

### 1.1 Core Idea

Compress each key vector k ∈ ℝ^d to a binary vector in {-1, +1}^m using a random Gaussian projection followed by sign quantization. The query is projected but NOT quantized. An asymmetric estimator recovers inner products with provably minimal distortion.

### 1.2 Setup (One-Time)

Generate a random sketch matrix S ∈ ℝ^{m×d}:
- Draw S with i.i.d. entries S_{i,j} ~ N(0, 1)
- Orthogonalize the rows via QR decomposition: S = Q[:m, :] from QR(S) (the paper found orthogonalized rows consistently improve quality)
- S is shared across ALL layers and ALL attention heads
- S is generated from a fixed seed and regenerated on-the-fly (never stored)
- m controls the sketch dimension (trade-off: larger m = more bits but lower distortion)

For KV cache at b bits per dimension: m = b × d (e.g., for 3-bit keys with d=128: m = 384)

### 1.3 Key Quantization (Per Token)

Given a new key vector k ∈ ℝ^d:

```
projected = S @ k          # ∈ ℝ^m
k_quantized = sign(projected)  # ∈ {-1, +1}^m
nu_k = ||k||_2             # scalar, stored in full precision
```

Store: `k_quantized` (m bits) + `nu_k` (1 float16/32 scalar per token)

### 1.4 Query Projection (At Attention Time)

Given query q ∈ ℝ^d (NOT quantized):

```
q_projected = S @ q        # ∈ ℝ^m, kept in full precision
```

### 1.5 Inner Product Estimator

The asymmetric estimator for ⟨q, k⟩:

```
⟨q, k⟩ ≈ (nu_k / m) × ⟨q_projected, k_quantized⟩
        = (||k||_2 / m) × Σ_{i=1}^{m} (S @ q)_i × sign((S @ k)_i)
```

This is **unbiased**: E[estimator] = ⟨q, k⟩

**Why it's unbiased — the arcsine law:** For rows S_i drawn i.i.d. from N(0, I_d):
```
E[sign(⟨S_i, k⟩) · ⟨S_i, q⟩] = (2/π) · arcsin(⟨q/‖q‖, k/‖k‖⟩) · ‖q‖
```
Summing over all m rows and multiplying by (‖k‖/m) recovers ⟨q, k⟩ in expectation.

**Critical implementation note:** This identity holds **only** when S has i.i.d. Gaussian rows. Do **not** row-normalize S (e.g., to make each row a unit vector) — normalization breaks the arcsine identity and makes the estimator biased. The QR orthogonalization in Section 1.2 orthogonalizes rows but does not normalize them.

### 1.6 Distortion Bound

For any keys k_1,...,k_n with max norm ≤ r, and m ≥ 2r²ε⁻²log(n):

```
|estimated_score_i - true_score_i| ≤ ε  for all i ∈ [n]
```

with high probability.

### 1.7 Value Cache

QJL is applied to keys only. Values use standard token-wise quantization (the existing `QuantizedKVCache` approach in mlx-lm is fine for values, or keep values in full precision for phase 1).

---

## 2. PolarQuant

### 2.1 Core Idea

Transform KV vectors from Cartesian to polar coordinates using a recursive algorithm, then quantize the resulting angles. After random preconditioning, the angle distributions are analytically known and tightly concentrated, eliminating the need for per-block normalization constants.

### 2.2 Random Preconditioning (One-Time)

Generate a random orthogonal matrix P ∈ ℝ^{d×d}:
- Draw a d×d matrix with i.i.d. N(0,1) entries
- Compute P via QR decomposition (P = Q from QR)
- P is shared across ALL keys, values, layers, and heads
- P preserves norms and inner products exactly (orthogonal)
- Generated from seed, never stored

### 2.3 Recursive Polar Transform

Assumes d is a power of 2 (d=128 for Llama).

**Definition:** For vector x ∈ ℝ^d, compute angles in log₂(d) levels:

**Level 1** (d/2 angles in [0, 2π)):
```
ψ^(1)_j = atan2(x_{2j}, x_{2j-1})    for j = 1, ..., d/2
r^(1)_j = sqrt(x_{2j-1}² + x_{2j}²)  for j = 1, ..., d/2
```

**Level ℓ ≥ 2** (d/2^ℓ angles in [0, π/2]):
```
ψ^(ℓ)_j = atan2(r^(ℓ-1)_{2j}, r^(ℓ-1)_{2j-1})
r^(ℓ)_j = sqrt((r^(ℓ-1)_{2j-1})² + (r^(ℓ-1)_{2j})²)
```

Continue for ℓ = 1, 2, ..., log₂(d).

Output: final radius r^(log₂d) ∈ ℝ (= ||x||_2), and angle vectors ψ^(1), ..., ψ^(log₂d).

### 2.4 Practical Implementation (L=4 Levels)

The paper recurses only L=4 levels (not full log₂(128)=7). For d=128:

- Level 1: 64 angles in [0, 2π), quantized to **4 bits** each = 256 bits
- Level 2: 32 angles in [0, π/2], quantized to **2 bits** each = 64 bits
- Level 3: 16 angles in [0, π/2], quantized to **2 bits** each = 32 bits
- Level 4: 8 angles in [0, π/2], quantized to **2 bits** each = 16 bits
- Remaining: 8-dimensional radius vector stored in float16 = 128 bits

**Total per token:** 256 + 64 + 32 + 16 + 128 = 496 bits for 128 dimensions = **3.875 bits/dim**

### 2.5 Angle Distributions After Preconditioning

After multiplying by random orthogonal P, the preconditioned vector behaves as multivariate Gaussian. The angle distributions at each level are:

**Level 1:** Uniform on [0, 2π)

**Level ℓ ≥ 2:** Each angle ψ^(ℓ)_i has PDF:
```
f(ψ) = [Γ(2^{ℓ-1}) / (2^{2^{ℓ-1}-2} × Γ(2^{ℓ-2})²)] × sin^{2^{ℓ-1}-1}(2ψ)
```

Key property: higher levels → more concentrated around π/4 → fewer bits needed.

### 2.6 Codebook Construction

For each level ℓ, build a quantization codebook by solving the 1D k-means problem on the known angle distribution:

**Offline approach (recommended for phase 1):**
1. Sample N=100,000 angles from the distribution f_ℓ(ψ)
2. Run 1D k-means++ with k=2^b centroids (b = bit-width for that level)
3. Store the interval boundaries and centroids (small fixed-size lookup table per level, shared across all tokens/layers)

**Quantization:** Given angle ψ, find nearest centroid index j = argmin_k |θ_k - ψ|

**Dequantization:** Replace quantized index j with centroid value θ_j

### 2.7 Dequantization (Polar → Cartesian)

To reconstruct the vector for attention computation:

```
For ℓ = log₂(d) down to 1:
    For j = 1, ..., d/2^ℓ:
        r^(ℓ-1)_{2j-1} = r^(ℓ)_j × cos(θ^(ℓ)_{j_index})
        r^(ℓ-1)_{2j}   = r^(ℓ)_j × sin(θ^(ℓ)_{j_index})
x_reconstructed = r^(0) @ P^T  (undo preconditioning)
```

### 2.8 Attention Computation

Standard: `softmax(K̂ @ q / √d) @ V̂` where K̂, V̂ are dequantized from polar form.

---

## 3. TurboQuant

### 3.1 Core Idea

Two-stage quantization:
- **Stage 1:** Random rotation → per-coordinate scalar quantization (MSE-optimal, induces concentrated Beta distribution)
- **Stage 2:** 1-bit QJL applied to the residual error from Stage 1

Stage 1 minimizes MSE but introduces bias in inner product estimation. Stage 2 corrects this bias using QJL's unbiased estimator on the quantization error, producing an overall unbiased inner product estimator.

### 3.2 Stage 1: Rotation + Scalar Quantization

Given vector x ∈ ℝ^d:

```
x_rot = P @ x                     # random orthogonal rotation (same P as PolarQuant)
x_norm = x_rot / ||x_rot||_2      # unit vector on sphere S^{d-1}
```

After rotation, each coordinate x_norm_i is approximately distributed as Beta(½, (d-1)/2) (concentrated near 0 for large d). The key insight: coordinates become nearly independent in high dimensions, so optimal scalar quantization per coordinate achieves near-optimal vector quantization.

**Per-coordinate quantization to b bits:**
- Partition the range of the Beta distribution into 2^b intervals with centroids optimized for MSE
- The codebook is data-oblivious (derived from the Beta distribution, not from data)
- Store: quantized indices (b bits per coordinate) + ||x||_2 (one scalar)

**Explicit codebook values (from paper, for unit-normalized inputs):**
- b=1: `{-√(2/(π·d)), +√(2/(π·d))}`
- b=2: `{-1.510/√d, -0.453/√d, +0.453/√d, +1.510/√d}`

**⚠️ b=1 inner product bias:** At b=1, MSE-optimal scalar quantization introduces a `2/π` multiplicative bias on inner product estimates (not just MSE). When computing attention scores (not reconstruction), you must use the `TurboQuant_prod` variant which corrects for this bias via the Stage 2 QJL term. Do not use the b=1 MSE codebook directly for inner product estimation without correction.

**Reconstruction:**
```
x_hat_norm_i = centroid[index_i]   # per-coordinate dequantization
x_hat = ||x||_2 × P^T @ x_hat_norm
```

### 3.3 Stage 2: QJL Residual Correction

The MSE-optimal quantizer from Stage 1 is biased for inner products. Compute the residual:

```
e = x_rot - x_hat_rot             # quantization error in rotated space
```

Apply QJL (Section 1) to the error vector e using 1 additional bit per coordinate (m = d):

```
e_sketch = sign(S @ e)            # ∈ {-1, +1}^d
nu_e = ||e||_2                    # stored per token
```

**Sketch sharing:** The sketch S used for Stage 2 residual correction should be the **same S matrix** as used for standalone QJL (same seed). This lets callers share a single sketch matrix across both use cases. m=d is the default; smaller m (e.g., m=d/2) is a valid trade-off that reduces storage but weakens residual correction quality.

### 3.4 Combined Inner Product Estimator

For query q and key k:

```
⟨q, k⟩ ≈ ⟨q, k_hat⟩ + (nu_e / d) × ⟨S @ q, sign(S @ e_k)⟩
```

Where k_hat is the Stage 1 reconstruction and e_k is the Stage 1 residual for key k. This is unbiased and achieves near-optimal distortion (within ~2.7× of information-theoretic lower bound).

### 3.5 Total Bit Budget

For b-bit Stage 1 + 1-bit Stage 2:
- Stage 1: b × d bits + 1 scalar (||x||_2)
- Stage 2: d bits + 1 scalar (||e||_2)
- **Total: (b+1) × d bits + 2 scalars ≈ (b+1) bits/dim**

For 2.5 bits/dim total: use b=1.5 (mixed) for Stage 1 + 1 bit for QJL.
For 3.5 bits/dim total: use b=2.5 for Stage 1 + 1 bit for QJL.

---

## 4. Shared Components

### 4.1 Random Orthogonal Matrix Generation

Used by all three methods. For d×d orthogonal P:

```python
key = mx.random.key(seed)
G = mx.random.normal(shape=(d, d), key=key)
P, R = mx.linalg.qr(G)
# P is orthogonal: P^T @ P = I
```

**CRITICAL:** The matrix P (and sketch S for QJL) must be regenerated identically from seed at both encode and decode time. Never store these matrices.

### 4.2 Codebook Precomputation

For PolarQuant angle codebooks and TurboQuant scalar codebooks:
- These are small fixed-size lookup tables computed once at initialization
- Derived from known analytical distributions (not from data)
- Can use scipy/numpy for the one-time precomputation, then convert to mx.array
- Codebooks are shared across all tokens, layers, and heads

**⚠️ Precomputation timing:** Call `precompute_all_codebooks()` **once per process** at startup, not once per layer or head. The codebooks are identical for every layer and head with the same `d` — duplicating them wastes memory and initialization time. Store the results in a module-level singleton and pass them into each cache constructor.

### 4.3 Inner Product Estimation Modes

All three methods ultimately need to compute attention scores = K_quantized @ q_current:
- **QJL:** Asymmetric binary-float dot product + norm scaling
- **PolarQuant:** Full dequantization to Cartesian, then standard matmul
- **TurboQuant:** Stage 1 dequant matmul + QJL correction term
