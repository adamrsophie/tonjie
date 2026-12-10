//! Helpers shared by the integration tests, which call the engine only
//! through the C ABI table returned by `tj_engine_rust`.

// Each test crate uses a different subset of these helpers.
#![allow(dead_code)]

#[path = "../../src/fixture.rs"]
mod fixture;

use std::os::raw::c_char;
use std::ptr;

pub use fixture::Fixture;
use tonjie_rs::abi::{
    TjEngine, TjFitOutput, TjModel, TjSamplerConfig, TjStatus, TJ_ABI_VERSION, TJ_N_TIMING,
    TJ_SPEC_VERSION,
};
use tonjie_rs::ffi::tj_engine_rust;

/// The engine table.
pub fn engine() -> &'static TjEngine {
    // SAFETY: tj_engine_rust returns a pointer to a static table.
    unsafe { &*tj_engine_rust() }
}

/// The model records of a fixture, owned so a `TjModel` can point into them.
pub struct OwnedModel {
    pub family: u32,
    pub n: u64,
    pub p: usize,
    pub y: Vec<f64>,
    pub x: Vec<f64>,
    pub offset: Option<Vec<f64>>,
    pub start: Vec<u64>,
    pub rank: Vec<u64>,
    pub lambda: Vec<f64>,
    pub sd: Vec<f64>,
    pub sigma: f64,
}

impl OwnedModel {
    pub fn from_fixture(f: &Fixture) -> Self {
        let offset = f.get("offset");
        OwnedModel {
            family: f.get("family")[0] as u32,
            n: f.get("n_obs")[0] as u64,
            p: f.get("n_coef")[0] as usize,
            y: f.get("y").to_vec(),
            x: f.get("x").to_vec(),
            offset: if offset.is_empty() {
                None
            } else {
                Some(offset.to_vec())
            },
            start: f.get("smooth_start").iter().map(|&v| v as u64).collect(),
            rank: f.get("smooth_rank").iter().map(|&v| v as u64).collect(),
            lambda: f.get("lambda").to_vec(),
            sd: f.get("fixed_prior_sd").to_vec(),
            sigma: f.get("sigma")[0],
        }
    }

    /// A `tj_model` borrowing this data; valid while `self` is alive and unmoved.
    pub fn raw(&self) -> TjModel {
        TjModel {
            abi_version: TJ_ABI_VERSION,
            spec_version: TJ_SPEC_VERSION,
            family: self.family,
            n_obs: self.n,
            n_coef: self.p as u64,
            y: self.y.as_ptr(),
            x: self.x.as_ptr(),
            offset: self.offset.as_ref().map_or(ptr::null(), |o| o.as_ptr()),
            n_smooth: self.start.len() as u64,
            smooth_start: self.start.as_ptr(),
            smooth_rank: self.rank.as_ptr(),
            lambda: self.lambda.as_ptr(),
            fixed_prior_sd: self.sd.as_ptr(),
            sigma: self.sigma,
        }
    }
}

/// A sampler configuration with the recommended Newton settings.
pub fn config(
    seed: u64,
    n_chains: u64,
    n_draws: u64,
    n_threads: u64,
    scan_method: u32,
) -> TjSamplerConfig {
    TjSamplerConfig {
        abi_version: TJ_ABI_VERSION,
        seed,
        n_chains,
        n_draws,
        n_threads,
        scan_method,
        nu: 5,
        defensive_weight: 0.1,
        defensive_scale: 2.0,
        max_newton_iter: 100,
        newton_tol: 1e-10,
    }
}

/// Everything `fit` returns, in owned buffers.
#[derive(Debug)]
pub struct FitResult {
    pub status: TjStatus,
    pub message: String,
    pub candidates: Vec<f64>,
    pub log_target: Vec<f64>,
    pub log_q: Vec<f64>,
    pub state: Vec<i32>,
    pub mode: Vec<f64>,
    pub n_accepted: Vec<u64>,
    pub timing: [f64; TJ_N_TIMING],
    pub newton_iterations: u64,
}

/// Calls `fit` through the ABI with correctly sized buffers.
pub fn fit(model: &TjModel, cfg: &TjSamplerConfig) -> FitResult {
    let (c, m, p) = (
        cfg.n_chains as usize,
        cfg.n_draws as usize,
        model.n_coef as usize,
    );
    let mut message = vec![0 as c_char; 256];
    let mut r = FitResult {
        status: u32::MAX,
        message: String::new(),
        candidates: vec![0.0; c * (m + 1) * p],
        log_target: vec![0.0; c * (m + 1)],
        log_q: vec![0.0; c * (m + 1)],
        state: vec![-1; c * m],
        mode: vec![0.0; p],
        n_accepted: vec![0; c],
        timing: [0.0; TJ_N_TIMING],
        newton_iterations: 0,
    };
    let mut out = TjFitOutput {
        candidates: r.candidates.as_mut_ptr(),
        log_target: r.log_target.as_mut_ptr(),
        log_q: r.log_q.as_mut_ptr(),
        state: r.state.as_mut_ptr(),
        mode: r.mode.as_mut_ptr(),
        n_accepted: r.n_accepted.as_mut_ptr(),
        timing: [0.0; TJ_N_TIMING],
        newton_iterations: 0,
        error_message: message.as_mut_ptr(),
        error_capacity: message.len(),
    };
    // SAFETY: every buffer has the length spec section 12.2 requires.
    r.status = unsafe { (engine().fit)(model, cfg, &mut out) };
    r.timing = out.timing;
    r.newton_iterations = out.newton_iterations;
    r.message = message_text(&message);
    r
}

/// The NUL terminated contents of an error buffer.
pub fn message_text(buf: &[c_char]) -> String {
    buf.iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8 as char)
        .collect()
}

/// `0.5 (m - m*)^T Q* (m - m*)`, the mode metric of spec section 14.5.
pub fn mode_error(mode: &[f64], expected: &[f64], q: &[f64]) -> f64 {
    let p = mode.len();
    let diff: Vec<f64> = mode.iter().zip(expected).map(|(a, b)| a - b).collect();
    let mut s = 0.0;
    for (k, dk) in diff.iter().enumerate() {
        for (l, dl) in diff.iter().enumerate() {
            s += dk * q[k + p * l] * dl;
        }
    }
    0.5 * s
}
