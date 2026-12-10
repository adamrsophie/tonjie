# tonjie spec v1

Status: frozen for milestone 1. `TJ_SPEC_VERSION` is 1 and `TJ_ABI_VERSION` is 1.

This document is normative. It defines the model, the log target, the proposal, the random number streams, the independence Metropolis Hastings (IMH) sampler and its prefix scan, the C ABI semantics, and the conformance fixtures. Two engines implement it independently: `tonjie-rs` (Rust) and `tonjie-cpp` (C++17). The binary layout lives in `src/tonjie_abi.h`; where this document and the header disagree on a name or type, the header wins, and on semantics this document wins.

"Must" marks a requirement. Text marked "Informative" explains but does not constrain.

## 1. Conventions

* Every real number is an IEEE 754 binary64 value (`double`) with round to nearest even. `log` is the natural logarithm. `-inf` and `+inf` are the IEEE infinities.
* Indices are 0 based unless stated otherwise. Candidates are numbered 1 to M; index 0 is the initial state.
* Matrices are column major: element `(i, k)` of an `n` by `p` matrix `x` is `x[i + n*k]`.
* `n = n_obs`, `p = n_coef`, `J = n_smooth`, `C = n_chains`, `M = n_draws`.
* `log1p`, `exp`, `log`, `cos`, `sin`, `lgamma` refer to the platform C library functions (or the language equivalents that call them). They are not required to be correctly rounded, so values that pass through them agree across engines only to a few ulp. `sqrt`, `+`, `-`, `*`, `/` are correctly rounded by IEEE 754.
* `logsumexp(x1, x2) = m + log1p(exp(min(x1, x2) - m))` with `m = max(x1, x2)`; if `x2 = -inf` the result is `x1`, and symmetrically.

## 2. Model inputs and parameter ordering

A model is a `tj_model` struct:

* `family`: `0` Gaussian with identity link, `1` Bernoulli with logit link, `2` Poisson with log link.
* `n_obs = n >= 1`, `n_coef = p >= 1`.
* `y`: length n.
* `x`: the n by p design, column major.
* `offset`: length n, or NULL meaning every `offset_i = 0`.
* Linear predictor: `eta_i = offset_i + sum_k x[i + n*k] * beta_k`.
* `n_smooth = J >= 0`. For each smooth `j`: `smooth_start[j]` and `smooth_rank[j] >= 1`. The penalized columns of smooth j are the half open range `[smooth_start[j], smooth_start[j] + smooth_rank[j])`.
* `lambda[j]`: the prior precision of every penalized column of smooth j.
* `fixed_prior_sd`: length p, the prior standard deviation of each column that lies in no penalized range. Entries for penalized columns are never read, not even for validation, and may hold any bit pattern including NaN.
* `sigma`: the Gaussian residual standard deviation. Ignored, never read for validation, when the family is not Gaussian.

The coefficient vector `beta` has length p and follows the column order of `x`. Engines attach no other meaning to the order.

Informative: the R layer builds `x` from an mgcv model and reparameterizes each smooth whose penalty is a single matrix `S_j` (symmetric, positive semidefinite, rank `r_j`). With the eigendecomposition `S_j = U diag(d) U^T`, `d_1 >= ... >= d_{r_j} > 0` and the rest zero, the smooth's columns `X_j` become `X_j [U_r diag(d_r)^{-1/2}, U_0]`, where `U_r` holds the first `r_j` eigenvectors and `U_0` the null space. In the new coordinates `beta_j^T S_j beta_j` is the sum of squares of the first `r_j` coordinates, so the penalized columns come first within the smooth's column range and the null space columns become ordinary unpenalized columns with the fixed effect prior. The fixed smoothing parameters are `lambda_j = sp_j / scale` for the Gaussian family (mgcv's penalized least squares objective is `||y - X b||^2 + sum_j sp_j b^T S_j b`, and the posterior divides it by `2 sigma^2`) and `lambda_j = sp_j` otherwise; `sigma = sqrt(scale)`. `inst/conformance/make-fixtures.R` implements exactly this.

## 3. Validation

Engines validate every input before any computation, in the order below. The first failing check determines the status and the error message (section 13).

Model checks (used by `log_target` and `fit`):

1. `model` is not NULL, else `TJ_E_INVALID`.
2. `model->abi_version == TJ_ABI_VERSION`, else `TJ_E_ABI`.
3. `model->spec_version == TJ_SPEC_VERSION`, else `TJ_E_UNSUPPORTED`.
4. `family` is 0, 1 or 2, else `TJ_E_UNSUPPORTED`.
5. `n_obs >= 1` and `n_coef >= 1`, and the product `n_obs * n_coef`, computed without overflow, is at most `SIZE_MAX / 8`, else `TJ_E_INVALID`.
6. `y`, `x` and `fixed_prior_sd` are not NULL, and if `n_smooth > 0` then `smooth_start`, `smooth_rank` and `lambda` are not NULL, else `TJ_E_INVALID`.
7. Every `y_i` is valid for the family, else `TJ_E_INVALID`:
   * Gaussian: finite.
   * Bernoulli: exactly `0.0` or `1.0`.
   * Poisson: finite, `>= 0`, and integral (`y_i == floor(y_i)`).
8. Every element of `x` is finite, and every `offset_i` is finite when `offset` is not NULL, else `TJ_E_INVALID`.
9. For every smooth j: `smooth_rank[j] >= 1`, `smooth_start[j] < p`, and `smooth_rank[j] <= p - smooth_start[j]` (this form cannot overflow); the ranges of different smooths do not overlap; `lambda[j]` is finite and `> 0`. Else `TJ_E_INVALID`.
10. For every column k in no penalized range, `fixed_prior_sd[k]` is finite and `> 0`, and the precision `1 / (fixed_prior_sd[k] * fixed_prior_sd[k])` is finite and `> 0`, else `TJ_E_INVALID`. The second condition rejects values so large or so small that the precision underflows to 0 or overflows to `+inf`.
11. Gaussian only: `sigma` is finite and `> 0`, else `TJ_E_INVALID`.

`log_target` then checks: `theta` and `out` are not NULL when `n_points > 0`, and `n_points * p`, computed without overflow, is at most `SIZE_MAX / 8`; else `TJ_E_INVALID`. `n_points = 0` is a successful no op. Non-finite entries of `theta` are valid input (section 5).

`fit` then checks the configuration and output:

1. `config` and `output` are not NULL, else `TJ_E_INVALID`.
2. `config->abi_version == TJ_ABI_VERSION`, else `TJ_E_ABI`.
3. `scan_method` is 0 or 1, else `TJ_E_UNSUPPORTED`.
4. `1 <= n_chains <= 2^32 - 1` and `1 <= n_draws <= TJ_MAX_DRAWS` (`2^31 - 2`), and `n_chains * (n_draws + 1) * p`, computed without overflow, is at most `SIZE_MAX / 8`, else `TJ_E_INVALID`.
5. `nu >= 1` and `p + nu <= 2^32`, else `TJ_E_INVALID`.
6. `defensive_weight` is finite with `0 <= eps < 1`; `defensive_scale` is finite with `c >= 1`. Else `TJ_E_INVALID`.
7. `max_newton_iter >= 1`; `newton_tol` is finite and `> 0`. Else `TJ_E_INVALID`.
8. `candidates`, `log_target`, `log_q`, `state`, `mode` and `n_accepted` are not NULL, and `error_message` is not NULL when `error_capacity > 0`. Else `TJ_E_INVALID`.

`n_threads` and `seed` accept every value. Recommended defaults for callers: `max_newton_iter = 100`, `newton_tol = 1e-10`. Step halving is disabled once the decrement is at most `1e-8` (section 6), so the loop does not stall on rounding noise in `L`. A `newton_tol` below the rounding floor of the decrement (observed near `1e-17` at fixture sizes; it grows with n) can still exhaust `max_newton_iter`, which ends in `TJ_E_NUMERICAL`.

## 4. Prior precision

The prior is `beta ~ N(0, P^{-1})` with diagonal precision

* `P_kk = lambda_j` if column k lies in the penalized range of smooth j,
* `P_kk = 1 / fixed_prior_sd_k^2` otherwise.

Every `P_kk` is finite and positive after validation, so the prior is proper.

## 5. Log target

With constants dropped,

```
L(beta) = ell(beta) - 0.5 * sum_k P_kk * beta_k^2
```

where

* Gaussian: `ell = -0.5 * sum_i (y_i - eta_i)^2 / sigma^2`
* Bernoulli: `ell = sum_i [ y_i * eta_i - log1pexp(eta_i) ]`, with `log1pexp(t) = t + log1p(exp(-t))` if `t > 0`, else `log1p(exp(t))`
* Poisson: `ell = sum_i [ y_i * eta_i - exp(eta_i) ]`

The dropped constants are, per observation, `-0.5 log(2 pi sigma^2)` (Gaussian) and `-log(y_i!)` (Poisson), plus the prior normalizing constant. They are the same for every beta, so they cancel in every ratio the sampler uses.

Non-finite rules, applied in this order:

1. If any `beta_k` is NaN or infinite, `L = -inf` without evaluating the formula.
2. Otherwise evaluate the formula in IEEE arithmetic. Overflow is not an error: `exp(eta_i) = +inf` gives `ell = -inf` (Poisson), and `0.5 * P_kk * beta_k^2 = +inf` gives `L = -inf`.
3. If the result is NaN (for example `+inf - inf` from an infinite `eta_i`), `L = -inf`.

`L` is never `+inf`: each family's `ell` is bounded above for valid `y`, and rule 3 removes the `inf - inf` cases.

Evaluation order: the value of `L` at one point is computed by one thread. The sum over observations is accumulated in index order `i = 0, 1, ..., n-1` starting from `0.0`, and the prior sum in order `k = 0, ..., p-1`. The order of the inner products that form `eta_i` is engine defined but must not depend on `n_threads`. Results therefore never depend on the thread count. Across engines, `L` agrees to rounding (section 14 gives the tolerance).

## 6. Reference point: Newton mode and Cholesky

Per observation quantities at the current `beta`:

* Gaussian: `d_i = (y_i - eta_i) / sigma^2`, `W_i = 1 / sigma^2`.
* Bernoulli: `mu_i = 1 / (1 + exp(-eta_i))`, `d_i = y_i - mu_i`, `W_i = mu_i * (1 - mu_i)`.
* Poisson: `mu_i = exp(eta_i)`, `d_i = y_i - mu_i`, `W_i = mu_i`.

Gradient `g = X^T d - P beta`. Negative Hessian `H = X^T diag(W) X + P`. Each family's `L` is concave and `H` is positive definite.

Cholesky: `chol(A)` is the lower triangular `L_c` with positive diagonal such that `A = L_c L_c^T`. It fails, with `TJ_E_NUMERICAL`, if any pivot `A_jj - sum_{m<j} L_c[j,m]^2` is not finite or is `<= 0`. Engines implement their own dense Cholesky and triangular solves; no external linear algebra library is used.

Algorithm (normative):

```
beta = 0 (length p)
for it = 0, 1, 2, ...:
    compute d, W, g, H at beta
    L_c = chol(H)                              failure: TJ_E_NUMERICAL
    delta = H^{-1} g                           via L_c y = g, then L_c^T delta = y
    dec = 0.5 * g^T delta                      Newton decrement
    if any of g, H, delta, dec is not finite:  TJ_E_NUMERICAL
    if dec <= newton_tol:
        beta_hat = beta; Q = H; keep L_c; newton_iterations = it; stop
    if it == max_newton_iter:                  TJ_E_NUMERICAL
    if dec > 1e-8:                             step halving only far from the mode
        L0 = L(beta)
        h = 0
        while h < 30 and L(beta + delta) < L0:
            delta = delta / 2; h = h + 1
    beta = beta + delta                        taken even if 30 halvings did not help
```

`L` here is the function of section 5, including its non-finite rules, so a trial point with `L = -inf` counts as worse and is halved. Once `dec <= 1e-8` the iterate is inside the region of quadratic convergence for these concave targets and full steps are taken; comparing values of `L` there would compare differences below the rounding error of `L` and could stall the loop. `newton_iterations` is the number of steps taken. The convergence test precedes the step, so `Q = H(beta_hat)` is the matrix already factored at the final check and `L_c` is its factor. For the Gaussian family `H` does not depend on `beta`, the first step lands on the mode up to rounding, and `newton_iterations = 1`.

The Newton loop and the Cholesky run in a fixed operation order independent of `n_threads` (a single thread is the simple choice).

## 7. Proposal

The proposal is a defensive mixture of two multivariate Student t distributions with integer degrees of freedom `nu >= 1`, centered at `beta_hat`. Every expression below is evaluated in double precision; in particular `(nu + p) / 2` and `nu / w` are real divisions, never integer divisions.

```
q(beta) = (1 - eps) * t_nu(beta_hat, Q^{-1}) + eps * t_nu(beta_hat, c^2 Q^{-1})
```

with `eps = defensive_weight` and `c = defensive_scale`.

Sampling candidate `i` (1 to M) of chain `ch` (0 to C-1), using the streams of section 10 with `candidate = i` and `chain = ch`:

1. `u_c` is uniform index 0 of the purpose 0 stream. The candidate uses the defensive component if and only if `u_c < eps`. When `eps = 0` the uniform need not be generated.
2. Normals 0 to `p + nu - 1` of the purpose 1 stream: the first p are `z_0..z_{p-1}`, the next nu are `g_1..g_nu`. `w = sum_j g_j^2`, summed in order `j = 1..nu`.
3. `v` solves `L_c^T v = z` (back substitution). `beta_i = beta_hat + s * sqrt(nu / w) * v`, with `s = c` for the defensive component and `s = 1` otherwise, evaluated as `beta_hat_k + (s * sqrt(nu / w)) * v_k`.

Informative: `v` has covariance `L_c^{-T} L_c^{-1} = Q^{-1}` and `w` is chi squared with nu degrees of freedom, so `beta_i` follows the selected t component.

Log proposal density. With `delta2 = || L_c^T (beta - beta_hat) ||^2`, computed from the stored candidate `beta` (never from `z`):

```
l_main = -((nu + p) / 2) * log1p(delta2 / nu)
l_def  = -p * log(c) - ((nu + p) / 2) * log1p(delta2 / (c^2 * nu))
log q  = logsumexp(log1p(-eps) + l_main, log(eps) + l_def)     if eps > 0
log q  = l_main                                                if eps == 0
```

Constant convention: the reported `log q` equals the true log density minus

```
K = lgamma((nu + p) / 2) - lgamma(nu / 2) - (p / 2) * log(nu * pi) + sum_k log(L_c[k,k])
```

`K` is the same for every point of a fit, so it cancels in IMH ratios. At the mode, `delta2 = 0` and `log q(beta_hat) = logsumexp(log1p(-eps), log(eps) - p * log(c))`, which is `0` when `eps = 0`.

## 8. Initial state and log weights

Index 0 of every chain is the initial state `beta_hat`, with log weight

```
a_0 = L(beta_hat) - log q(beta_hat)
```

`a_0` must be finite, otherwise `TJ_E_NUMERICAL`. It is the same for every chain.

For candidate `i >= 1`: `a_i = L(beta_i) - log q(beta_i)`, except `a_i = -inf` when `L(beta_i) = -inf`, and `a_i = -inf` when the subtraction gives NaN. (A finite `L` with `log q = -inf` from an overflowing `delta2` gives `a_i = +inf`, which the scan handles; it does not occur in practice.)

## 9. Independence Metropolis Hastings and the scan

### 9.1 Transition rule

For `t = 1..M` in chain `ch`: `u_t` is uniform index 0 of the purpose 2 stream with `candidate = t`. Define the threshold

```
b_t = a_t - log(u_t)
```

With `s_0 = 0`, the state after step t is

```
s_t = t        if a_{s_{t-1}} <= b_t
s_t = s_{t-1}  otherwise
```

The comparison is `<=` everywhere: an exact tie accepts.

Derivation. The target density is proportional to `exp(L)` and `a = L - log q`, so the IMH acceptance probability for moving from state x to candidate t is `min(1, exp(a_t - a(x)))`; both dropped constants cancel. The usual test accepts iff `log u_t <= min(0, a_t - a(x))`. Because `u_t < 1`, `log u_t < 0`, so the `0` branch always holds and the test reduces to `log u_t <= a_t - a(x)`, which is `a(x) <= a_t - log u_t = b_t`. This also holds in the extended reals: when `a_t = -inf`, `b_t = -inf` and only a state with `a(x) = -inf` would move, which never happens from a finite `a_0`. Uniforms take values on a grid of spacing `2^-52`, which changes acceptance probabilities by at most `2^-53`.

Floating point note: `-log(u_t) > 0`, and IEEE subtraction is monotone, so the computed `b_t >= a_t` always; with `a_t = -inf`, `b_t = -inf`. The scan below relies on this.

### 9.2 Block summaries

A block summary is a triple `S = (B, v, a_v)` with the invariant `a_v <= B`. It represents the map on states

```
F_S(x) = v   if a(x) <= B
F_S(x) = x   otherwise
```

The singleton for candidate t is `(b_t, t, a_t)`; the invariant is `a_t <= b_t` and `F_S` is exactly the transition of step t.

Composition, "apply A, then B", written `A ⊗ B` so that `F_{A⊗B} = F_B ∘ F_A`:

```
B_AB          = max(B_A, B_B)
(v, a_v)_AB   = (v_B, a_B)   if a_A <= B_B
              = (v_A, a_A)   otherwise
```

Closure proof. Take any state x with `a(x)` in the extended reals.

* Case `a(x) <= B_A`. A maps x to `v_A`. B then maps `v_A` to `v_B` iff `a_A <= B_B`, else leaves `v_A`. The formula selects the same, and since `a(x) <= B_A <= B_AB` it applies.
* Case `B_A < a(x) <= B_B`. A leaves x; B maps x to `v_B`. The invariant gives `a_A <= B_A < a(x) <= B_B`, so the formula selects `v_B`, and `a(x) <= B_AB` so it applies.
* Case `a(x) > max(B_A, B_B)`. Both blocks leave x, and the composed summary leaves x because `a(x) > B_AB`.

The composed invariant holds: in the first branch `a_B <= B_B <= B_AB`, in the second `a_A <= B_A <= B_AB`. Associativity follows because every summary represents a function and function composition is associative. The operator uses only `max`, comparisons and selection, never arithmetic, so it is exact in floating point and every grouping produces the same states.

The invariant is necessary. Without it the second case fails: with `a_0 = 2`, candidate 1 `(a = 5, b = 0)` and candidate 2 `(a = 1, b = 3)`, the serial rule gives `s_1 = 0`, `s_2 = 2`, but the composed summary `(3, 1, 5)` gives `s_2 = 1`. Inputs with `a_t > b_t` are therefore invalid for `imh_indices`.

There is no exact identity element in this class when `-inf` weights occur (`(-inf, v, -inf)` moves a state whose weight is `-inf`). Implementations combine only nonempty blocks, using a flag or by special casing the first block.

### 9.3 States from the prefix

Let `(B_t, v_t, a_t')` be the inclusive prefix `S_1 ⊗ S_2 ⊗ ... ⊗ S_t`. Applying it to the initial state gives

```
s_t = v_t   if a_0 <= B_t
s_t = 0     otherwise
```

Only state indices are outputs; the summary triples themselves are internal.

### 9.4 Scan methods

* `0` serial: the loop of 9.1.
* `1` chunked parallel prefix scan. Reference algorithm: let `T = min(max(n_threads, 1), M)`; split candidates `1..M` into T contiguous chunks whose sizes differ by at most one, earlier chunks taking the larger sizes. Phase 1: each chunk computes its local inclusive prefixes in parallel. Phase 2: serially, the carry into chunk `k >= 1` is the composition of the totals of chunks `0..k-1`. Phase 3: in parallel, each element of chunk `k >= 1` becomes `carry_k ⊗ local`. Then apply 9.3. Any other partition or tree shape is conforming because the operator is exact.

Both methods must return identical `state` arrays for every valid input, including exact ties and infinite weights. `n_accepted` for chain ch counts the t with `s_t == t`.

## 10. Random numbers

All randomness comes from counter based streams built on Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011), exactly as in Random123. Uniforms are bit identical across engines.

### 10.1 Philox4x32-10

State: a counter of four 32 bit words `(c0, c1, c2, c3)` and a key of two 32 bit words `(k0, k1)`. All arithmetic is modulo `2^32` except the 64 bit products.

Constants: multipliers `M0 = 0xD2511F53`, `M1 = 0xCD9E8D57`; Weyl key increments `W0 = 0x9E3779B9`, `W1 = 0xBB67AE85`.

One round with key `(k0, k1)`:

```
prod0 = M0 * c0        (exact 64 bit product)   hi0 = prod0 >> 32, lo0 = prod0 & 0xffffffff
prod1 = M1 * c2        (exact 64 bit product)   hi1 = prod1 >> 32, lo1 = prod1 & 0xffffffff
(c0, c1, c2, c3) <- (hi1 XOR c1 XOR k0,  lo1,  hi0 XOR c3 XOR k1,  lo0)
```

Key schedule: round 1 uses the initial key. Before each of rounds 2 to 10 the key is bumped: `k0 <- k0 + W0`, `k1 <- k1 + W1` (mod `2^32`). Ten rounds, nine bumps. The output `(x0, x1, x2, x3)` is the counter after round 10.

Known answers (Random123 `tests/kat_vectors`, `philox4x32 10`), as counter, key, output words in hexadecimal:

```
ctr 00000000 00000000 00000000 00000000  key 00000000 00000000  out 6627e8d5 e169c58d bc57ac4c 9b00dbd8
ctr ffffffff ffffffff ffffffff ffffffff  key ffffffff ffffffff  out 408f276d 41c83b0e a20bc7c6 6d5451fd
ctr 243f6a88 85a308d3 13198a2e 03707344  key a4093822 299f31d0  out d16cfe09 94fdcceb 5001e420 24126ea1
```

These were reproduced by an independent C implementation written from this section.

### 10.2 Streams

A stream is identified by `(seed, chain, candidate, purpose)`:

* key: `k0 = seed & 0xffffffff`, `k1 = seed >> 32`;
* counter for block b: `(c0, c1, c2, c3) = (b, candidate, chain, purpose)`, with `b = 0, 1, 2, ...`.

`chain`, `candidate` and `purpose` are 32 bit words. A stream has `2^32` blocks, so at most `2^33` uniforms; requests for more are `TJ_E_INVALID`.

### 10.3 Uniforms

Block b gives uniform indices `2b` and `2b + 1`:

```
index 2b:      k = (x1 << 32) | x0
index 2b + 1:  k = (x3 << 32) | x2
u = ((k >> 12) + 0.5) * 2^-52
```

`k >> 12` is below `2^52`, so converting it to double, adding `0.5` and scaling by a power of two are all exact. Hence `u` lies in `[2^-53, 1 - 2^-53]`, never 0 or 1, and is bit identical everywhere. Equivalently `u = (x1 * 2^20 + floor(x0 / 2^12) + 0.5) * 2^-52`, which is how the fixture script derives it in R.

Uniform index i of a stream is therefore element `i mod 2` of block `floor(i / 2)`.

### 10.4 Normals

Normal indices `2j` and `2j + 1` come from uniform indices `2j` and `2j + 1` of the same stream (both from block j) by Box Muller:

```
r     = sqrt(-2 * log(U_{2j}))
theta = 6.283185307179586 * U_{2j+1}
N_{2j}     = r * cos(theta)
N_{2j+1}   = r * sin(theta)
```

`6.283185307179586` is the double nearest `2 pi`. When an odd count n is requested, the last pair is computed and its second value discarded. Normals agree across engines to a few ulp (they depend on `log`, `cos`, `sin`), not necessarily bit for bit.

### 10.5 Purposes

* `0` (`TJ_PURPOSE_COMPONENT`): defensive component selection, uniform index 0.
* `1` (`TJ_PURPOSE_PROPOSAL`): proposal normals, indices `0 .. p + nu - 1`.
* `2` (`TJ_PURPOSE_ACCEPT`): the IMH uniform `u_t`, uniform index 0.

In `fit`, `chain` is the 0 based chain index and `candidate` is the candidate index `1..M`. The initial state (index 0) uses no randomness. The ABI functions `uniforms` and `normals` expose any stream, including purposes other than 0 to 2.

## 11. Threads and determinism

* `n_threads = 0` means 1. Engines may use fewer threads than requested (never more than the number of independent work items), but the thread count never changes a result.
* Candidate generation and evaluation are parallel over (chain, candidate) pairs. Every computation for one pair runs on one thread in a fixed operation order.
* Within one engine build on one machine, every output except `timing` is bit identical for any `n_threads` and either scan method. `timing` is wall clock and is exempt.
* Floating point control state. Some math libraries compute `exp`, `log` or `log1p` with instructions whose precision or rounding depends on per thread control state (on x86, the x87 control word and MXCSR), and a newly created thread need not start with the caller's state (with R on Windows it does not). Every thread that computes for a call therefore uses the calling thread's control state at entry: an engine that starts worker threads captures that state on the calling thread and loads it in each worker before any floating point work. Engines do not otherwise change the caller's state.
* Across engines, uniforms and Philox outputs are bit identical. Normals, the mode, candidates, `log_target` and `log_q` agree to rounding (section 14). `state` and `n_accepted` from `fit` are compared only within one engine, because a weight within rounding of a threshold can flip a decision. `imh_indices` on the same `a`, `b`, `a0` inputs must agree exactly across engines.
* `fit` runs in separate passes so that timing phases are comparable: reference (Newton, Cholesky, row 0 of every chain), proposal (all candidates and their `log q`), target (`L` of all candidates), accept (uniforms, `b_t`, scan, `n_accepted`).
* Engines never call back into R, never print, and never let a Rust panic or C++ exception cross the ABI.

## 12. ABI semantics and output layouts

The header `src/tonjie_abi.h` declares the structs, the function table `tj_engine`, and the entry points `tj_engine_rust()` and `tj_engine_cpp()`, each defined by its own engine library and returning a table with static lifetime. Callers check `engine->abi_version == TJ_ABI_VERSION` before using any other field. `name` is `"rust"` or `"cpp"`; `version` is the engine's version string.

Integer counts and sizes are `uint64_t`; enumerations are `uint32_t`; state indices are `int32_t`. The caller allocates every buffer. Engines never retain a pointer after a call returns.

### 12.1 `log_target(model, theta, n_points, out, error_message, error_capacity)`

Point j occupies `theta[j*p .. j*p + p - 1]` (point major, contiguous). `out[j] = L(theta_j)` (section 5). Single threaded.

### 12.2 `fit(model, config, output)`

Computes everything in sections 6 to 9 for C chains of M candidates each. Output layout:

* `candidates`: length `C*(M+1)*p`, chain major, then point index `0..M`, then coefficient. Coefficient k of point i in chain ch is at `((ch*(M+1)) + i)*p + k`. Point 0 of every chain is `beta_hat`.
* `log_target`, `log_q`: length `C*(M+1)`; point i of chain ch at `ch*(M+1) + i`.
* `state`: length `C*M`, `int32_t`; `s_t` of chain ch at `ch*M + (t - 1)`, values in `0..M`.
* `mode`: length p, `beta_hat`.
* `n_accepted`: length C, the count of t with `s_t == t` in each chain.
* `timing[4]`: wall clock seconds for the phases reference, proposal, target, accept (`TJ_TIMING_*`).
* `newton_iterations`: Newton steps taken (section 6).
* `error_message`, `error_capacity`: see section 13.

On any status other than `TJ_OK` the contents of the output buffers are unspecified.

### 12.3 `imh_indices(a, b, a0, m, method, n_threads, out)`

`a[t-1]` and `b[t-1]` belong to candidate t; `out[t-1] = s_t` per section 9. Checks in order: `method` is 0 or 1, else `TJ_E_UNSUPPORTED`; `m <= TJ_MAX_DRAWS`, else `TJ_E_INVALID`; `a`, `b`, `out` are not NULL when `m > 0`, else `TJ_E_INVALID`; `a0` and every `a[t-1]`, `b[t-1]` are not NaN, else `TJ_E_INVALID`; `a[t-1] <= b[t-1]` for every t, else `TJ_E_INVALID`. Infinite values are valid, including `a0 = -inf` and `a0 = +inf`. Every check above applies even when `m = 0` (so `m = 0` with a NaN `a0` is `TJ_E_INVALID`); `m = 0` with otherwise valid inputs is a successful no op. `n_threads = 0` means 1.

### 12.4 `uniforms` and `normals(seed, chain, candidate, purpose, n, out)`

Write the first n values of the stream (sections 10.3 and 10.4). `out` is not NULL when `n > 0`, and `n <= 2^33`, else `TJ_E_INVALID`.

## 13. Status codes and error messages

* `TJ_OK = 0`: success.
* `TJ_E_ABI = 1`: an `abi_version` field differs from `TJ_ABI_VERSION`.
* `TJ_E_INVALID = 2`: a validation rule of sections 3 or 12 failed.
* `TJ_E_NUMERICAL = 3`: Cholesky failure, non-finite Newton quantities, no convergence within `max_newton_iter`, or non-finite `a_0`.
* `TJ_E_UNSUPPORTED = 4`: unknown `spec_version`, `family` or scan method.
* `TJ_E_INTERNAL = 5`: allocation failure, thread creation failure, or a caught panic or exception.

Error messages (`log_target` and `fit`): when `error_capacity > 0`, the engine always writes a NUL terminated string into `error_message`, truncating it to `error_capacity - 1` bytes. On `TJ_OK` the string is empty. Otherwise it is one line of ASCII without a trailing newline, starting with the offending field as named in the header (with an element index in brackets when relevant) or, for `TJ_E_NUMERICAL` and `TJ_E_INTERNAL`, the failing stage (`newton`, `cholesky`, `initial_weight`, `alloc`, `thread`, `panic`, `exception`), then a colon and a plain description. Examples: `y[17]: Bernoulli response must be 0 or 1`, `smooth_start[1]: penalized ranges overlap`, `newton: no convergence after 100 iterations`. Wording may differ between engines; tests compare status codes only. `imh_indices`, `uniforms` and `normals` report status codes only.

## 14. Fixtures and conformance tolerances

`inst/conformance/make-fixtures.R` regenerates every file in `inst/conformance/fixtures/` with mgcv (run `Rscript inst/conformance/make-fixtures.R` from the repository root). It uses fixed seeds, so regeneration is byte identical on one platform.

### 14.1 Text format

* One record per line: `key count v1 v2 ... vcount`, separated by single spaces. `count` may be 0 (then the line is `key 0`).
* Lines starting with `#` are comments; blank lines are ignored.
* Numbers are printed with `%.17g`, which round trips every double. Integers print without a decimal point. Non-finite values are written `Inf`, `-Inf` and `NaN`; both C `strtod` and Rust `str::parse::<f64>` accept these spellings (checked).
* Matrices are column major. Records listed per case or per point are concatenated in order.
* A 64 bit seed is stored as two 32 bit words, `seed = seed_hi * 2^32 + seed_lo`, because `%.17g` cannot carry every 64 bit integer.

### 14.2 Model fixtures: `gaussian_ps`, `bernoulli_ps`, `poisson_offset`

* `gaussian_ps`: n = 300, one P-spline smooth (`bs = "ps"`, k = 12) plus a linear covariate; p = 13.
* `bernoulli_ps`: n = 400, one P-spline smooth (k = 10); p = 10.
* `poisson_offset`: n = 300, a P-spline smooth (k = 10), a cubic regression spline smooth (`bs = "cr"`, k = 8), and an offset; p = 17.

In every model fixture column 0 is the intercept.

Model records (the `tj_model` fields):

* `family` (1), `n_obs` (1), `n_coef` (1)
* `y` (n), `x` (n*p, column major)
* `offset` (n, or 0 meaning NULL)
* `n_smooth` (1), `smooth_start` (J), `smooth_rank` (J), `lambda` (J)
* `fixed_prior_sd` (p): `NaN` in penalized columns, which engines must never read
* `sigma` (1): `NaN` for non-Gaussian families, which engines must never read

Expected values:

* `n_points` (1) and `theta` (n_points*p, point major): nine test points in this order: zero, the mode, three draws `mode + L_c^{-T} z` with standard normal z, three times the mode, the mode with 1000 added to the intercept (exercises both `log1pexp` branches for Bernoulli and `exp` overflow, hence `-Inf`, for Poisson), the mode with coefficient 1 set to `Inf`, and the mode with coefficient p-1 set to `NaN`.
* `log_target` (n_points): `L` at each test point from a direct R implementation of section 5.
* `mode` (p): the posterior mode. For the Gaussian fixture it is the analytic posterior mean `Q^{-1} X^T (y - offset) / sigma^2`; for the others an independent R Newton (not mgcv) that follows section 6 except that it applies step halving only while the decrement exceeds `1e-8` and then takes full steps until rounding stops progress, so the expected mode is accurate to rounding (final decrements below `1e-17`).
* `neg_hessian` (p*p, column major): `Q = H(mode)`.
* `gaussian_ps` only: `post_mean` (p), equal to `mode`, and `post_cov` (p*p), the analytic posterior covariance `Q^{-1}`.

### 14.3 Scan fixtures: `scan_ties`, `scan_random`

Records:

* `n_cases` (1)
* `a0` (n_cases), `m` (n_cases)
* `a` (sum of m), `b` (sum of m): case c occupies the slice after the first c cases
* `state` (sum of m): the expected `s_1..s_m` of each case, 1 based candidate indices local to the case, from a plain R serial loop (section 9.1) and confirmed by an R implementation of the composition law

Every case satisfies `a[t] <= b[t]` and contains no NaN.

* `scan_ties`: five hand built cases: exact ties (`a(x) == b_t`), `b_t == a_t`, `-Inf` candidates, a threshold one ulp below the current weight, `a0 = -Inf`, `a0 = Inf` with infinite thresholds, and a single candidate.
* `scan_random`: two cases of 5000: continuous weights (`a ~ N(0, 4)`, `b = a - log(u)`), and weights on the grid `{-Inf, -3, ..., 3}` with `b - a` in `{0, 1, 2}` (thresholds drawn from the grid when `a = -Inf`), which creates many exact ties.

Use: call `imh_indices` with each method and `n_threads` in `{1, 2, 3, 8}` and require exact equality with `state`.

### 14.4 `philox_kat`

* `n_kat` (1); `kat_ctr` (4 per vector), `kat_key` (2 per vector), `kat_out` (4 per vector): the three Random123 known answers of section 10.1 as unsigned 32 bit integers.
* `kat_uniform` (2 per vector): the uniforms of section 10.3 from each output block (`(x0, x1)` then `(x2, x3)`).
* `n_streams` (1); per stream: `stream_seed_lo`, `stream_seed_hi`, `stream_chain`, `stream_candidate`, `stream_purpose`, `stream_n` (one value each per stream).
* `stream_uniforms` (sum of stream_n): the first `stream_n` uniforms of each stream, from an exact R implementation of Philox with 16 bit limbs.
* `stream_normals` (sum of stream_n): the first `stream_n` normals of each stream, from the same uniforms with R's `log`, `cos`, `sin`.

The first known answer (zero counter and key) is also stream 0 of the stream records. The other two use block words `0xffffffff` and `0x243f6a88`, which `uniforms` cannot reach within its `2^33` limit, so engines test them against their internal Philox function. The stream records exercise the key split, the counter layout and odd counts through the ABI.

### 14.5 Tolerances

* Philox outputs, `kat_uniform`, `stream_uniforms`: exact (bit identical).
* `stream_normals`: `|N - N*| <= 1e-12`.
* `log_target`: `|L - L*| <= 1e-10 * max(1, |L*|)`; an expected `-Inf` requires exactly `-Inf`.
* `mode` from `fit`: `0.5 * (m - m*)^T Q* (m - m*) <= 1e-9`, where `Q*` is `neg_hessian`. This matches the Newton decrement scale (`newton_tol = 1e-10`) with a factor of 10 to spare.
* Gaussian `fit`: `newton_iterations == 1`.
* `state` from `imh_indices`: exact.
