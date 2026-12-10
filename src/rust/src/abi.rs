//! `#[repr(C)]` mirrors of the structs, function table and constants in
//! `src/tonjie_abi.h`. The header fixes names, types and layouts; the
//! semantics are in spec sections 12 and 13.

use std::os::raw::c_char;

/// Binary layout version of the structs and function table.
pub const TJ_ABI_VERSION: u32 = 1;
/// Model and algorithm semantics version: tonjie spec v1.
pub const TJ_SPEC_VERSION: u32 = 1;

/// Status code returned by every engine function (spec section 13).
pub type TjStatus = u32;
/// Success.
pub const TJ_OK: TjStatus = 0;
/// An `abi_version` field differs from [`TJ_ABI_VERSION`].
pub const TJ_E_ABI: TjStatus = 1;
/// An input violates a validation rule.
pub const TJ_E_INVALID: TjStatus = 2;
/// Newton failure, Cholesky failure, or a non-finite initial log weight.
pub const TJ_E_NUMERICAL: TjStatus = 3;
/// Unknown `spec_version`, family or scan method.
pub const TJ_E_UNSUPPORTED: TjStatus = 4;
/// Allocation failure, thread failure, or a caught panic.
pub const TJ_E_INTERNAL: TjStatus = 5;

/// Gaussian family with identity link and known sigma.
pub const TJ_FAMILY_GAUSSIAN: u32 = 0;
/// Bernoulli family with logit link.
pub const TJ_FAMILY_BERNOULLI: u32 = 1;
/// Poisson family with log link.
pub const TJ_FAMILY_POISSON: u32 = 2;

/// Serial IMH loop (spec section 9.4).
pub const TJ_SCAN_SERIAL: u32 = 0;
/// Chunked parallel prefix scan (spec section 9.4).
pub const TJ_SCAN_PARALLEL: u32 = 1;

/// Stream purpose: defensive component selection (spec section 10.5).
pub const TJ_PURPOSE_COMPONENT: u32 = 0;
/// Stream purpose: proposal normals.
pub const TJ_PURPOSE_PROPOSAL: u32 = 1;
/// Stream purpose: the Metropolis Hastings uniform.
pub const TJ_PURPOSE_ACCEPT: u32 = 2;

/// Largest number of draws per chain; state values fit `int32_t`.
pub const TJ_MAX_DRAWS: u64 = 2_147_483_646;

/// Index of the reference phase in [`TjFitOutput::timing`].
pub const TJ_TIMING_REFERENCE: usize = 0;
/// Index of the proposal phase.
pub const TJ_TIMING_PROPOSAL: usize = 1;
/// Index of the target phase.
pub const TJ_TIMING_TARGET: usize = 2;
/// Index of the accept phase.
pub const TJ_TIMING_ACCEPT: usize = 3;
/// Number of timing phases.
pub const TJ_N_TIMING: usize = 4;

/// Mirror of `tj_model`: data, design and fixed hyperparameters (spec sections 2 to 4).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TjModel {
    /// Must equal [`TJ_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal [`TJ_SPEC_VERSION`].
    pub spec_version: u32,
    /// One of the `TJ_FAMILY_*` constants.
    pub family: u32,
    /// `n >= 1`: number of observations.
    pub n_obs: u64,
    /// `p >= 1`: number of coefficients.
    pub n_coef: u64,
    /// Length n: responses.
    pub y: *const f64,
    /// Length n*p: design, column major, element `(i, k)` at `x[i + n*k]`.
    pub x: *const f64,
    /// Length n, or NULL meaning all zero: added to the linear predictor.
    pub offset: *const f64,
    /// `J >= 0`: number of penalized ranges.
    pub n_smooth: u64,
    /// Length J (NULL if J is 0): first penalized column of smooth j.
    pub smooth_start: *const u64,
    /// Length J (NULL if J is 0): number of penalized columns of smooth j.
    pub smooth_rank: *const u64,
    /// Length J (NULL if J is 0): prior precision of smooth j.
    pub lambda: *const f64,
    /// Length p: prior sd of unpenalized columns; penalized entries are never read.
    pub fixed_prior_sd: *const f64,
    /// Gaussian residual sd; never read for other families.
    pub sigma: f64,
}

/// Mirror of `tj_sampler_config` (spec sections 6 to 9).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TjSamplerConfig {
    /// Must equal [`TJ_ABI_VERSION`].
    pub abi_version: u32,
    /// Philox key: `k0` is the low 32 bits, `k1` the high 32 bits.
    pub seed: u64,
    /// `C`, from 1 to `2^32 - 1`: independent chains.
    pub n_chains: u64,
    /// `M`, from 1 to [`TJ_MAX_DRAWS`]: candidates per chain.
    pub n_draws: u64,
    /// Worker threads; 0 means 1; never changes results.
    pub n_threads: u64,
    /// One of the `TJ_SCAN_*` constants.
    pub scan_method: u32,
    /// Student t degrees of freedom, at least 1, with `p + nu <= 2^32`.
    pub nu: u64,
    /// `eps`, finite, `0 <= eps < 1`.
    pub defensive_weight: f64,
    /// `c`, finite, `c >= 1`.
    pub defensive_scale: f64,
    /// At least 1; 100 is recommended.
    pub max_newton_iter: u64,
    /// Newton decrement tolerance, finite and positive; `1e-10` is recommended.
    pub newton_tol: f64,
}

/// Mirror of `tj_fit_output`; every pointer is caller allocated (spec section 12.2).
#[repr(C)]
#[derive(Debug)]
pub struct TjFitOutput {
    /// Length `C*(M+1)*p`: coefficient k of point i in chain ch at `((ch*(M+1)) + i)*p + k`.
    pub candidates: *mut f64,
    /// Length `C*(M+1)`: `L` of point i in chain ch at `ch*(M+1) + i`.
    pub log_target: *mut f64,
    /// Length `C*(M+1)`: `log q` under the spec constant convention, same layout.
    pub log_q: *mut f64,
    /// Length `C*M`: `s_t` of chain ch at `ch*M + (t - 1)`.
    pub state: *mut i32,
    /// Length p: the Newton mode `beta_hat`.
    pub mode: *mut f64,
    /// Length C: per chain, the number of t with `s_t == t`.
    pub n_accepted: *mut u64,
    /// Wall clock seconds per phase, in `TJ_TIMING_*` order.
    pub timing: [f64; TJ_N_TIMING],
    /// Newton steps taken.
    pub newton_iterations: u64,
    /// Length `error_capacity`, or NULL if that is 0: NUL terminated message.
    pub error_message: *mut c_char,
    /// Bytes available in `error_message`, including the NUL.
    pub error_capacity: usize,
}

/// Mirror of the `tj_engine` function table.
#[repr(C)]
pub struct TjEngine {
    /// The [`TJ_ABI_VERSION`] the engine was built against; check before use.
    pub abi_version: u32,
    /// Static NUL terminated string: `"rust"`.
    pub name: *const c_char,
    /// Static NUL terminated string: the engine version.
    pub version: *const c_char,
    /// Log target `L` at `n_points` points (spec section 12.1).
    pub log_target: unsafe extern "C" fn(
        model: *const TjModel,
        theta: *const f64,
        n_points: u64,
        out: *mut f64,
        error_message: *mut c_char,
        error_capacity: usize,
    ) -> TjStatus,
    /// Full fit: mode, proposal draws, log weights and IMH states (spec section 12.2).
    pub fit: unsafe extern "C" fn(
        model: *const TjModel,
        config: *const TjSamplerConfig,
        output: *mut TjFitOutput,
    ) -> TjStatus,
    /// IMH state indices from precomputed weights (spec section 12.3).
    pub imh_indices: unsafe extern "C" fn(
        a: *const f64,
        b: *const f64,
        a0: f64,
        m: u64,
        method: u32,
        n_threads: u64,
        out: *mut i32,
    ) -> TjStatus,
    /// First n uniforms of a stream (spec section 12.4).
    pub uniforms: unsafe extern "C" fn(
        seed: u64,
        chain: u32,
        candidate: u32,
        purpose: u32,
        n: u64,
        out: *mut f64,
    ) -> TjStatus,
    /// First n standard normals of a stream (spec section 12.4).
    pub normals: unsafe extern "C" fn(
        seed: u64,
        chain: u32,
        candidate: u32,
        purpose: u32,
        n: u64,
        out: *mut f64,
    ) -> TjStatus,
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// Sizes printed by a C program compiled against `tonjie_abi.h` on a
    /// 64 bit platform; a field order slip in the mirrors changes them.
    #[test]
    fn struct_sizes_match_the_c_header() {
        assert_eq!(size_of::<TjModel>(), 104);
        assert_eq!(size_of::<TjSamplerConfig>(), 88);
        assert_eq!(size_of::<TjFitOutput>(), 104);
        assert_eq!(size_of::<TjEngine>(), 64);
    }
}
