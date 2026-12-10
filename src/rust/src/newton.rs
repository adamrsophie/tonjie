//! Damped Newton iteration for the posterior mode and the Cholesky factor of
//! the negative Hessian there (spec section 6). Single threaded, so the
//! operation order is fixed.

use crate::error::{checked_len, try_vec, Error, Result};
use crate::linalg::{cholesky, solve_lower, solve_lower_transpose};
use crate::model::{Family, Model};

/// Below this decrement step halving is off: the change in `L` would be
/// under its own rounding error (spec section 6).
const HALVING_DECREMENT: f64 = 1e-8;
/// Most halvings of one Newton step.
const MAX_HALVINGS: u32 = 30;

/// The reference point of the proposal.
#[derive(Debug, Clone)]
pub struct Mode {
    /// `beta_hat`.
    pub beta: Vec<f64>,
    /// `L_c`, the Cholesky factor of `Q = H(beta_hat)`, column major.
    pub chol: Vec<f64>,
    /// Newton steps taken.
    pub iterations: u64,
}

/// Runs the algorithm of spec section 6 from `beta = 0`.
pub fn find_mode(model: &Model<'_>, max_iter: u64, tol: f64) -> Result<Mode> {
    let (n, p) = (model.n, model.p);
    let mut beta = try_vec(p, 0.0)?;
    let mut trial = try_vec(p, 0.0)?;
    let mut grad = try_vec(p, 0.0)?;
    let mut delta = try_vec(p, 0.0)?;
    let mut hess = try_vec(checked_len(p, p)?, 0.0)?;
    let mut eta = try_vec(n, 0.0)?;
    let mut d = try_vec(n, 0.0)?;
    let mut w = try_vec(n, 0.0)?;
    let mut it = 0u64;
    loop {
        model.linear_predictor(&beta, &mut eta);
        score_and_weights(model, &eta, &mut d, &mut w);
        gradient(model, &beta, &d, &mut grad);
        neg_hessian(model, &w, &mut hess);
        let chol = cholesky(&hess, p)?;
        delta.copy_from_slice(&grad);
        solve_lower(&chol, p, &mut delta);
        solve_lower_transpose(&chol, p, &mut delta);
        let dec = 0.5 * grad.iter().zip(&delta).map(|(g, s)| g * s).sum::<f64>();
        let all_finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !(all_finite(&grad) && all_finite(&hess) && all_finite(&delta) && dec.is_finite()) {
            return Err(Error::numerical(format!(
                "newton: non-finite gradient, Hessian or step at iteration {}",
                it
            )));
        }
        if dec <= tol {
            return Ok(Mode {
                beta,
                chol,
                iterations: it,
            });
        }
        if it == max_iter {
            return Err(Error::numerical(format!(
                "newton: no convergence after {} iterations",
                max_iter
            )));
        }
        if dec > HALVING_DECREMENT {
            let l0 = model.log_target(&beta, &mut eta);
            let mut halvings = 0;
            while halvings < MAX_HALVINGS {
                for ((t, &b), &s) in trial.iter_mut().zip(&beta).zip(&delta) {
                    *t = b + s;
                }
                if model.log_target(&trial, &mut eta) >= l0 {
                    break;
                }
                delta.iter_mut().for_each(|s| *s /= 2.0);
                halvings += 1;
            }
        }
        for (b, s) in beta.iter_mut().zip(&delta) {
            *b += s;
        }
        it += 1;
    }
}

/// Per observation score `d_i` and weight `W_i` at linear predictor `eta`.
fn score_and_weights(model: &Model<'_>, eta: &[f64], d: &mut [f64], w: &mut [f64]) {
    for (((di, wi), &e), &yi) in d.iter_mut().zip(w.iter_mut()).zip(eta).zip(model.y) {
        match model.family {
            Family::Gaussian { sigma } => {
                let s2 = sigma * sigma;
                *di = (yi - e) / s2;
                *wi = 1.0 / s2;
            }
            Family::Bernoulli => {
                let mu = 1.0 / (1.0 + (-e).exp());
                *di = yi - mu;
                *wi = mu * (1.0 - mu);
            }
            Family::Poisson => {
                let mu = e.exp();
                *di = yi - mu;
                *wi = mu;
            }
        }
    }
}

/// `g = X^T d - P beta`.
fn gradient(model: &Model<'_>, beta: &[f64], d: &[f64], grad: &mut [f64]) {
    let columns = model.x.chunks_exact(model.n);
    for (((g, column), &prec), &b) in grad.iter_mut().zip(columns).zip(&model.precision).zip(beta) {
        *g = dot(column, d) - prec * b;
    }
}

/// `H = X^T diag(W) X + P`, both triangles filled.
fn neg_hessian(model: &Model<'_>, w: &[f64], hess: &mut [f64]) {
    let (n, p) = (model.n, model.p);
    for k in 0..p {
        let xk = &model.x[n * k..n * (k + 1)];
        for l in k..p {
            let xl = &model.x[n * l..n * (l + 1)];
            let mut s = 0.0;
            for ((&a, &b), &wi) in xk.iter().zip(xl).zip(w) {
                s += a * wi * b;
            }
            hess[l + p * k] = s;
            hess[k + p * l] = s;
        }
        hess[k + p * k] += model.precision[k];
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::TJ_E_NUMERICAL;
    use crate::fixture::Fixture;
    use crate::model::tests::Owned;

    /// `0.5 (m - m*)^T Q* (m - m*)`, the mode tolerance metric of spec 14.5.
    fn mode_error(mode: &[f64], expected: &[f64], q: &[f64]) -> f64 {
        let p = mode.len();
        let diff: Vec<f64> = mode.iter().zip(expected).map(|(a, b)| a - b).collect();
        let mut s = 0.0;
        for k in 0..p {
            for l in 0..p {
                s += diff[k] * q[k + p * l] * diff[l];
            }
        }
        0.5 * s
    }

    #[test]
    fn newton_reaches_fixture_modes() {
        for name in ["gaussian_ps", "bernoulli_ps", "poisson_offset"] {
            let f = Fixture::load(name);
            let owned = Owned::from_fixture(&f);
            let model = owned.model();
            let mode = find_mode(&model, 100, 1e-10).unwrap();
            let err = mode_error(&mode.beta, f.get("mode"), f.get("neg_hessian"));
            assert!(err <= 1e-9, "{}: mode error {}", name, err);
            if name == "gaussian_ps" {
                assert_eq!(mode.iterations, 1);
            } else {
                assert!(mode.iterations > 1);
            }
            // L_c L_c^T reproduces the expected negative Hessian.
            let p = model.p;
            let q = f.get("neg_hessian");
            for i in 0..p {
                for j in 0..p {
                    let s = dot_rows(&mode.chol, p, i, j);
                    assert!((s - q[i + p * j]).abs() <= 1e-6 * q[i + p * i].abs().max(1.0));
                }
            }
        }
    }

    fn dot_rows(l: &[f64], p: usize, i: usize, j: usize) -> f64 {
        (0..p).map(|m| l[i + p * m] * l[j + p * m]).sum()
    }

    #[test]
    fn exhausted_iterations_are_numerical_errors() {
        let f = Fixture::load("bernoulli_ps");
        let owned = Owned::from_fixture(&f);
        let err = find_mode(&owned.model(), 1, 1e-10).unwrap_err();
        assert_eq!(err.status, TJ_E_NUMERICAL);
        assert_eq!(err.message, "newton: no convergence after 1 iterations");
    }
}
