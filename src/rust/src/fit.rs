//! The full fit of spec section 12.2: configuration checks (section 3), then
//! four timed passes (section 11): reference, proposal, target and accept.

use std::time::Instant;

use crate::abi::{
    TjSamplerConfig, TJ_ABI_VERSION, TJ_E_ABI, TJ_E_UNSUPPORTED, TJ_MAX_DRAWS, TJ_N_TIMING,
    TJ_PURPOSE_ACCEPT, TJ_SCAN_PARALLEL, TJ_TIMING_ACCEPT, TJ_TIMING_PROPOSAL, TJ_TIMING_REFERENCE,
    TJ_TIMING_TARGET,
};
use crate::error::{try_vec, Error, Result};
use crate::imh;
use crate::model::Model;
use crate::newton::find_mode;
use crate::parallel::{chunk_lengths, run, split, split_mut, thread_count};
use crate::proposal::Proposal;
use crate::rng::Stream;

/// A sampler configuration that passed fit checks 2 to 7.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub seed: u64,
    pub n_chains: usize,
    pub n_draws: usize,
    pub n_threads: u64,
    pub scan_method: u32,
    pub nu: u64,
    pub eps: f64,
    pub c: f64,
    pub max_newton_iter: u64,
    pub newton_tol: f64,
}

impl Config {
    /// Fit checks 2 to 7 for a model with `p` coefficients, in spec order.
    pub fn new(raw: &TjSamplerConfig, p: usize) -> Result<Self> {
        if raw.abi_version != TJ_ABI_VERSION {
            return Err(Error::new(
                TJ_E_ABI,
                format!(
                    "abi_version: {} differs from {}",
                    raw.abi_version, TJ_ABI_VERSION
                ),
            ));
        }
        if raw.scan_method > TJ_SCAN_PARALLEL {
            return Err(Error::new(
                TJ_E_UNSUPPORTED,
                format!(
                    "scan_method: {} is not a known scan method",
                    raw.scan_method
                ),
            ));
        }
        if raw.n_chains < 1 || raw.n_chains > u64::from(u32::MAX) {
            return Err(Error::invalid(
                "n_chains: must lie in 1 to 2^32 - 1".to_string(),
            ));
        }
        if raw.n_draws < 1 || raw.n_draws > TJ_MAX_DRAWS {
            return Err(Error::invalid(
                "n_draws: must lie in 1 to 2^31 - 2".to_string(),
            ));
        }
        let size = raw
            .n_chains
            .checked_mul(raw.n_draws + 1)
            .and_then(|v| v.checked_mul(p as u64));
        if !matches!(size, Some(v) if v <= (usize::MAX / 8) as u64) {
            return Err(Error::invalid(
                "n_draws: n_chains * (n_draws + 1) * n_coef exceeds SIZE_MAX / 8".to_string(),
            ));
        }
        if raw.nu < 1 || !matches!(raw.nu.checked_add(p as u64), Some(v) if v <= 1u64 << 32) {
            return Err(Error::invalid(
                "nu: must be at least 1 with n_coef + nu at most 2^32".to_string(),
            ));
        }
        let eps = raw.defensive_weight;
        if !(eps.is_finite() && (0.0..1.0).contains(&eps)) {
            return Err(Error::invalid(
                "defensive_weight: must be finite with 0 <= eps < 1".to_string(),
            ));
        }
        let c = raw.defensive_scale;
        if !(c.is_finite() && c >= 1.0) {
            return Err(Error::invalid(
                "defensive_scale: must be finite and at least 1".to_string(),
            ));
        }
        if raw.max_newton_iter < 1 {
            return Err(Error::invalid(
                "max_newton_iter: must be at least 1".to_string(),
            ));
        }
        if !(raw.newton_tol.is_finite() && raw.newton_tol > 0.0) {
            return Err(Error::invalid(
                "newton_tol: must be finite and positive".to_string(),
            ));
        }
        Ok(Config {
            seed: raw.seed,
            n_chains: raw.n_chains as usize,
            n_draws: raw.n_draws as usize,
            n_threads: raw.n_threads,
            scan_method: raw.scan_method,
            nu: raw.nu,
            eps,
            c,
            max_newton_iter: raw.max_newton_iter,
            newton_tol: raw.newton_tol,
        })
    }
}

/// Caller buffers of `tj_fit_output`, with the lengths of spec section 12.2.
#[derive(Debug)]
pub struct Outputs<'a> {
    pub candidates: &'a mut [f64],
    pub log_target: &'a mut [f64],
    pub log_q: &'a mut [f64],
    pub state: &'a mut [i32],
    pub mode: &'a mut [f64],
    pub n_accepted: &'a mut [u64],
}

/// The scalar results of a fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitInfo {
    /// Wall clock seconds per phase, in `TJ_TIMING_*` order.
    pub timing: [f64; TJ_N_TIMING],
    /// Newton steps taken.
    pub newton_iterations: u64,
}

/// Runs sections 6 to 9 for every chain and fills `out`.
pub fn fit(model: &Model<'_>, cfg: &Config, out: Outputs<'_>) -> Result<FitInfo> {
    let (n, p) = (model.n, model.p);
    let (chains, draws) = (cfg.n_chains, cfg.n_draws);
    let rows = draws + 1;
    let mut timing = [0.0; TJ_N_TIMING];

    let clock = Instant::now();
    let mode = find_mode(model, cfg.max_newton_iter, cfg.newton_tol)?;
    let proposal = Proposal::new(&mode, cfg.nu, cfg.eps, cfg.c, cfg.seed);
    let mut eta = try_vec(n, 0.0)?;
    let l0 = model.log_target(&mode.beta, &mut eta);
    let q0 = proposal.log_q(&mode.beta);
    let a0 = l0 - q0;
    if !a0.is_finite() {
        return Err(Error::numerical(format!(
            "initial_weight: log weight at the mode is {} (L = {}, log q = {})",
            a0, l0, q0
        )));
    }
    out.mode.copy_from_slice(&mode.beta);
    for ch in 0..chains {
        let row = ch * rows;
        out.candidates[row * p..(row + 1) * p].copy_from_slice(&mode.beta);
        out.log_target[row] = l0;
        out.log_q[row] = q0;
    }
    timing[TJ_TIMING_REFERENCE] = clock.elapsed().as_secs_f64();

    // Rows of all chains are split into contiguous chunks, one per thread.
    // Row 0 of every chain is the mode, already written above.
    let total_rows = chains * rows;
    let lengths = chunk_lengths(total_rows, thread_count(cfg.n_threads, total_rows));
    let starts: Vec<usize> = lengths
        .iter()
        .scan(0, |acc, &len| {
            let start = *acc;
            *acc += len;
            Some(start)
        })
        .collect();

    let clock = Instant::now();
    let parts = split_mut(out.candidates, &lengths, p)
        .into_iter()
        .zip(split_mut(out.log_q, &lengths, 1))
        .zip(starts.iter().copied());
    run(parts.collect(), |((cand, lq), start)| {
        for (r, (beta, q)) in cand.chunks_exact_mut(p).zip(lq.iter_mut()).enumerate() {
            let (ch, i) = ((start + r) / rows, (start + r) % rows);
            if i > 0 {
                proposal.draw(ch as u32, i as u32, beta);
                *q = proposal.log_q(beta);
            }
        }
        Ok(())
    })?;
    timing[TJ_TIMING_PROPOSAL] = clock.elapsed().as_secs_f64();

    let clock = Instant::now();
    let parts = split(out.candidates, &lengths, p)
        .into_iter()
        .zip(split_mut(out.log_target, &lengths, 1))
        .zip(starts.iter().copied());
    run(parts.collect(), |((cand, lt), start)| {
        let mut eta = try_vec(n, 0.0)?;
        for (r, (beta, l)) in cand.chunks_exact(p).zip(lt.iter_mut()).enumerate() {
            if (start + r) % rows > 0 {
                *l = model.log_target(beta, &mut eta);
            }
        }
        Ok(())
    })?;
    timing[TJ_TIMING_TARGET] = clock.elapsed().as_secs_f64();

    let clock = Instant::now();
    let mut a = try_vec(draws, 0.0)?;
    let mut b = try_vec(draws, 0.0)?;
    let states = out.state.chunks_exact_mut(draws);
    for (ch, (state, accepted)) in states.zip(out.n_accepted.iter_mut()).enumerate() {
        let row = ch * rows;
        let lt = &out.log_target[row + 1..row + rows];
        let lq = &out.log_q[row + 1..row + rows];
        for (t, (((at, bt), &l), &q)) in a.iter_mut().zip(b.iter_mut()).zip(lt).zip(lq).enumerate()
        {
            *at = log_weight(l, q);
            let u =
                Stream::new(cfg.seed, ch as u32, t as u32 + 1, TJ_PURPOSE_ACCEPT).first_uniform();
            *bt = *at - u.ln();
        }
        imh::states(&a, &b, a0, cfg.scan_method, cfg.n_threads, state)?;
        *accepted = state
            .iter()
            .enumerate()
            .filter(|&(t, &s)| s as usize == t + 1)
            .count() as u64;
    }
    timing[TJ_TIMING_ACCEPT] = clock.elapsed().as_secs_f64();

    Ok(FitInfo {
        timing,
        newton_iterations: mode.iterations,
    })
}

/// `a = L - log q` with the rules of spec section 8: `-inf` when `L = -inf`
/// or when the difference is NaN.
fn log_weight(l: f64, q: f64) -> f64 {
    let a = l - q;
    if l == f64::NEG_INFINITY || a.is_nan() {
        f64::NEG_INFINITY
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{TJ_E_INVALID, TJ_SCAN_SERIAL};
    use crate::fixture::Fixture;
    use crate::model::tests::Owned;

    fn raw_config() -> TjSamplerConfig {
        TjSamplerConfig {
            abi_version: TJ_ABI_VERSION,
            seed: 2026,
            n_chains: 2,
            n_draws: 40,
            n_threads: 3,
            scan_method: TJ_SCAN_SERIAL,
            nu: 5,
            defensive_weight: 0.1,
            defensive_scale: 2.0,
            max_newton_iter: 100,
            newton_tol: 1e-10,
        }
    }

    #[test]
    fn log_weight_rules() {
        assert_eq!(
            log_weight(f64::NEG_INFINITY, f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
        assert_eq!(log_weight(f64::NEG_INFINITY, 2.0), f64::NEG_INFINITY);
        assert_eq!(log_weight(1.0, f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(log_weight(1.0, 0.25), 0.75);
    }

    type Edit = fn(&mut TjSamplerConfig);

    #[test]
    fn config_checks_follow_spec_order() {
        assert!(Config::new(&raw_config(), 13).is_ok());
        let cases: [(Edit, u32, &str); 13] = [
            (|c| c.abi_version = 0, TJ_E_ABI, "abi_version"),
            (|c| c.scan_method = 2, TJ_E_UNSUPPORTED, "scan_method"),
            (|c| c.n_chains = 0, TJ_E_INVALID, "n_chains"),
            (|c| c.n_chains = 1 << 32, TJ_E_INVALID, "n_chains"),
            (|c| c.n_draws = TJ_MAX_DRAWS + 1, TJ_E_INVALID, "n_draws"),
            (
                |c| {
                    c.n_chains = u64::from(u32::MAX);
                    c.n_draws = 1 << 30;
                },
                TJ_E_INVALID,
                "n_draws",
            ),
            (|c| c.nu = 0, TJ_E_INVALID, "nu"),
            (|c| c.nu = (1 << 32) - 12, TJ_E_INVALID, "nu"),
            (
                |c| c.defensive_weight = 1.0,
                TJ_E_INVALID,
                "defensive_weight",
            ),
            (|c| c.defensive_scale = 0.5, TJ_E_INVALID, "defensive_scale"),
            (|c| c.max_newton_iter = 0, TJ_E_INVALID, "max_newton_iter"),
            (|c| c.newton_tol = f64::NAN, TJ_E_INVALID, "newton_tol"),
            // The earlier failure wins when two checks fail.
            (
                |c| {
                    c.nu = 0;
                    c.newton_tol = 0.0;
                },
                TJ_E_INVALID,
                "nu",
            ),
        ];
        for (edit, status, field) in cases {
            let mut raw = raw_config();
            edit(&mut raw);
            let err = Config::new(&raw, 13).unwrap_err();
            assert_eq!(
                (err.status, err.message.split(':').next().unwrap()),
                (status, field)
            );
        }
        let mut raw = raw_config();
        raw.nu = (1 << 32) - 13;
        assert!(Config::new(&raw, 13).is_ok());
    }

    #[test]
    fn fit_fills_every_output_consistently() {
        let f = Fixture::load("poisson_offset");
        let owned = Owned::from_fixture(&f);
        let model = owned.model();
        let cfg = Config::new(&raw_config(), model.p).unwrap();
        let (c, m, p) = (cfg.n_chains, cfg.n_draws, model.p);
        let mut candidates = vec![0.0; c * (m + 1) * p];
        let mut log_target = vec![0.0; c * (m + 1)];
        let mut log_q = vec![0.0; c * (m + 1)];
        let mut state = vec![-1; c * m];
        let mut mode = vec![0.0; p];
        let mut n_accepted = vec![0; c];
        let info = fit(
            &model,
            &cfg,
            Outputs {
                candidates: &mut candidates,
                log_target: &mut log_target,
                log_q: &mut log_q,
                state: &mut state,
                mode: &mut mode,
                n_accepted: &mut n_accepted,
            },
        )
        .unwrap();
        assert!(info.newton_iterations > 1);
        let mut eta = vec![0.0; model.n];
        for ch in 0..c {
            assert_eq!(&candidates[ch * (m + 1) * p..][..p], &mode[..]);
            for i in 0..=m {
                let beta = &candidates[(ch * (m + 1) + i) * p..][..p];
                assert_eq!(
                    log_target[ch * (m + 1) + i],
                    model.log_target(beta, &mut eta)
                );
            }
            let chain = &state[ch * m..(ch + 1) * m];
            assert!(chain.iter().all(|&s| (0..=m as i32).contains(&s)));
            let accepted = chain
                .iter()
                .enumerate()
                .filter(|&(t, &s)| s as usize == t + 1)
                .count();
            assert_eq!(n_accepted[ch], accepted as u64);
            assert!(accepted > 0);
        }
    }
}
