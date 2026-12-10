//! The defensive mixture of two multivariate Student t distributions centered
//! at the mode (spec section 7): candidate draws and `log q` under the spec's
//! constant convention.

use crate::abi::{TJ_PURPOSE_COMPONENT, TJ_PURPOSE_PROPOSAL};
use crate::linalg::solve_lower_transpose;
use crate::newton::Mode;
use crate::rng::Stream;

/// The proposal `q`. Everything a draw or a density evaluation needs is fixed
/// at construction, so one value is shared read only by all threads.
#[derive(Debug, Clone)]
pub struct Proposal<'a> {
    mode: &'a Mode,
    p: usize,
    nu: u64,
    eps: f64,
    c: f64,
    seed: u64,
}

impl<'a> Proposal<'a> {
    /// The proposal for a validated configuration (`nu >= 1`, `0 <= eps < 1`, `c >= 1`).
    pub fn new(mode: &'a Mode, nu: u64, eps: f64, c: f64, seed: u64) -> Self {
        Proposal {
            mode,
            p: mode.beta.len(),
            nu,
            eps,
            c,
            seed,
        }
    }

    /// Draws candidate `candidate` of chain `chain` into `beta` (length p).
    pub fn draw(&self, chain: u32, candidate: u32, beta: &mut [f64]) {
        let defensive = self.eps > 0.0
            && Stream::new(self.seed, chain, candidate, TJ_PURPOSE_COMPONENT).first_uniform()
                < self.eps;
        let mut normals = Stream::new(self.seed, chain, candidate, TJ_PURPOSE_PROPOSAL).normals();
        // `beta` leads the zip so no normal is consumed past the first p.
        for (slot, z) in beta.iter_mut().zip(normals.by_ref()) {
            *slot = z;
        }
        // nu can be close to 2^32, so the chi squared normals are summed as
        // they are produced and never stored.
        let mut w = 0.0;
        for g in normals.take(self.nu as usize) {
            w += g * g;
        }
        solve_lower_transpose(&self.mode.chol, self.p, beta);
        let s = if defensive { self.c } else { 1.0 };
        let scale = s * (self.nu as f64 / w).sqrt();
        for (b, &center) in beta.iter_mut().zip(&self.mode.beta) {
            *b = center + scale * *b;
        }
    }

    /// `log q(beta)` up to the constant `K` of spec section 7. The distance
    /// `delta2 = ||L_c^T (beta - beta_hat)||^2` is computed from `beta` itself.
    pub fn log_q(&self, beta: &[f64]) -> f64 {
        let p = self.p;
        let l = &self.mode.chol;
        let center = &self.mode.beta;
        let mut delta2 = 0.0;
        for k in 0..p {
            // Row k of L_c^T is column k of L_c, nonzero from the diagonal down.
            let mut yk = 0.0;
            for m in k..p {
                yk += l[m + p * k] * (beta[m] - center[m]);
            }
            delta2 += yk * yk;
        }
        let nu = self.nu as f64;
        let half = (nu + p as f64) / 2.0;
        let l_main = -half * (delta2 / nu).ln_1p();
        if self.eps == 0.0 {
            return l_main;
        }
        let c = self.c;
        let l_def = -(p as f64) * c.ln() - half * (delta2 / (c * c * nu)).ln_1p();
        logsumexp((-self.eps).ln_1p() + l_main, self.eps.ln() + l_def)
    }
}

/// `log(exp(x1) + exp(x2))` as defined in spec section 1.
pub fn logsumexp(x1: f64, x2: f64) -> f64 {
    if x2 == f64::NEG_INFINITY {
        return x1;
    }
    if x1 == f64::NEG_INFINITY {
        return x2;
    }
    let m = x1.max(x2);
    m + (x1.min(x2) - m).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mode with p = 2 and an exact factor.
    fn mode() -> Mode {
        Mode {
            beta: vec![0.5, -1.0],
            chol: vec![2.0, 1.0, 0.0, 3.0],
            iterations: 1,
        }
    }

    #[test]
    fn log_q_at_mode_matches_closed_form() {
        let m = mode();
        for &(eps, c) in &[(0.0f64, 1.0f64), (0.1, 2.0), (0.5, 1.0), (0.3, 3.5)] {
            let q = Proposal::new(&m, 5, eps, c, 7);
            let expected = if eps == 0.0 {
                0.0
            } else {
                logsumexp((-eps).ln_1p(), eps.ln() - 2.0 * c.ln())
            };
            assert_eq!(q.log_q(&m.beta), expected);
        }
    }

    #[test]
    fn log_q_matches_density_formula_off_mode() {
        let m = mode();
        let q = Proposal::new(&m, 3, 0.25, 2.0, 7);
        let beta = [1.0, 0.0];
        // L_c^T (beta - beta_hat) = [[2, 1], [0, 3]] (0.5, 1) = (2, 3).
        let delta2: f64 = 13.0;
        let main = -2.5 * (delta2 / 3.0).ln_1p();
        let def = -2.0 * 2f64.ln() - 2.5 * (delta2 / 12.0).ln_1p();
        let expected = (0.75 * main.exp() + 0.25 * def.exp()).ln();
        assert!((q.log_q(&beta) - expected).abs() < 1e-14);
    }

    #[test]
    fn logsumexp_handles_minus_infinity() {
        assert_eq!(logsumexp(1.5, f64::NEG_INFINITY), 1.5);
        assert_eq!(logsumexp(f64::NEG_INFINITY, -2.0), -2.0);
        assert!((logsumexp(0.0, 0.0) - 2f64.ln()).abs() < 1e-15);
    }

    #[test]
    fn draw_follows_the_spec_recipe() {
        let m = mode();
        let (seed, chain, cand, nu) = (99u64, 1u32, 4u32, 3u64);
        let mut beta = [0.0; 2];
        // eps = 0.999 makes the defensive branch almost certain; check both outcomes.
        for &eps in &[0.0, 0.999] {
            let q = Proposal::new(&m, nu, eps, 2.0, seed);
            q.draw(chain, cand, &mut beta);
            let mut z = [0.0; 5];
            Stream::new(seed, chain, cand, TJ_PURPOSE_PROPOSAL).fill_normals(&mut z);
            let w = z[2] * z[2] + z[3] * z[3] + z[4] * z[4];
            let mut v = [z[0], z[1]];
            solve_lower_transpose(&m.chol, 2, &mut v);
            let u = Stream::new(seed, chain, cand, TJ_PURPOSE_COMPONENT).first_uniform();
            let s = if eps > 0.0 && u < eps { 2.0 } else { 1.0 };
            let scale = s * (nu as f64 / w).sqrt();
            assert_eq!(beta, [0.5 + scale * v[0], -1.0 + scale * v[1]]);
        }
    }
}
