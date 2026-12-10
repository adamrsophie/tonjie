//! Model validation (spec section 3), the prior precision (section 4) and the
//! log target `L` (section 5).

use crate::abi::{
    TJ_ABI_VERSION, TJ_E_ABI, TJ_E_UNSUPPORTED, TJ_FAMILY_BERNOULLI, TJ_FAMILY_GAUSSIAN,
    TJ_FAMILY_POISSON, TJ_SPEC_VERSION,
};
use crate::error::{try_vec, Error, Result};

/// Response distribution and link (spec section 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Family {
    /// Identity link with known residual standard deviation `sigma`.
    Gaussian { sigma: f64 },
    /// Logit link.
    Bernoulli,
    /// Log link.
    Poisson,
}

/// The scalar fields of `tj_model`, checked by model checks 2 to 5 before
/// any caller buffer is touched.
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub abi_version: u32,
    pub spec_version: u32,
    pub family: u32,
    pub n_obs: u64,
    pub n_coef: u64,
}

impl Header {
    /// Model checks 2 to 5. On success returns `(n, p)`, whose product is
    /// small enough that every buffer of the model can be addressed.
    pub fn check(&self) -> Result<(usize, usize)> {
        if self.abi_version != TJ_ABI_VERSION {
            return Err(Error::new(
                TJ_E_ABI,
                format!(
                    "abi_version: {} differs from {}",
                    self.abi_version, TJ_ABI_VERSION
                ),
            ));
        }
        if self.spec_version != TJ_SPEC_VERSION {
            return Err(Error::new(
                TJ_E_UNSUPPORTED,
                format!("spec_version: {} is not supported", self.spec_version),
            ));
        }
        if self.family > TJ_FAMILY_POISSON {
            return Err(Error::new(
                TJ_E_UNSUPPORTED,
                format!("family: {} is not a known family", self.family),
            ));
        }
        if self.n_obs < 1 || self.n_coef < 1 {
            return Err(Error::invalid(
                "n_obs: n_obs and n_coef must both be at least 1".to_string(),
            ));
        }
        match self.n_obs.checked_mul(self.n_coef) {
            Some(np) if np <= (usize::MAX / 8) as u64 => {
                Ok((self.n_obs as usize, self.n_coef as usize))
            }
            _ => Err(Error::invalid(
                "n_coef: n_obs * n_coef exceeds SIZE_MAX / 8".to_string(),
            )),
        }
    }
}

/// The buffers of `tj_model` after [`Header::check`]. `None` stands for a
/// NULL pointer. The smooth arrays hold at most `p + 1` entries: more than
/// `p` disjoint ranges of rank at least 1 cannot fit in `p` columns, so model
/// check 9 always fails within the first `p + 1` smooths and later entries
/// are never needed.
#[derive(Debug, Clone, Copy)]
pub struct ModelInput<'a> {
    pub header: Header,
    pub y: Option<&'a [f64]>,
    pub x: Option<&'a [f64]>,
    pub offset: Option<&'a [f64]>,
    pub n_smooth: u64,
    pub smooth_start: Option<&'a [u64]>,
    pub smooth_rank: Option<&'a [u64]>,
    pub lambda: Option<&'a [f64]>,
    pub fixed_prior_sd: Option<&'a [f64]>,
    pub sigma: f64,
}

/// A validated model. Borrowed buffers are the caller's; `precision` is the
/// diagonal prior precision `P_kk` of spec section 4.
#[derive(Debug, Clone)]
pub struct Model<'a> {
    pub family: Family,
    pub n: usize,
    pub p: usize,
    pub y: &'a [f64],
    pub x: &'a [f64],
    pub offset: Option<&'a [f64]>,
    pub precision: Vec<f64>,
}

impl<'a> Model<'a> {
    /// Model checks 2 to 11 in spec order; the first failure decides the
    /// status and message.
    pub fn new(input: ModelInput<'a>) -> Result<Self> {
        let (n, p) = input.header.check()?;
        let (y, x, fixed_prior_sd) = match (input.y, input.x, input.fixed_prior_sd) {
            (Some(y), Some(x), Some(sd)) => (y, x, sd),
            (None, _, _) => return Err(null("y")),
            (_, None, _) => return Err(null("x")),
            (_, _, None) => return Err(null("fixed_prior_sd")),
        };
        let smooths = if input.n_smooth > 0 {
            match (input.smooth_start, input.smooth_rank, input.lambda) {
                (Some(start), Some(rank), Some(lambda)) => Some((start, rank, lambda)),
                (None, _, _) => return Err(null("smooth_start")),
                (_, None, _) => return Err(null("smooth_rank")),
                (_, _, None) => return Err(null("lambda")),
            }
        } else {
            None
        };

        let family = match input.header.family {
            TJ_FAMILY_GAUSSIAN => Family::Gaussian { sigma: input.sigma },
            TJ_FAMILY_BERNOULLI => Family::Bernoulli,
            _ => Family::Poisson,
        };
        check_responses(family, y)?;
        if let Some(k) = x.iter().position(|v| !v.is_finite()) {
            return Err(Error::invalid(format!(
                "x[{}]: design entries must be finite",
                k
            )));
        }
        if let Some(offset) = input.offset {
            if let Some(i) = offset.iter().position(|v| !v.is_finite()) {
                return Err(Error::invalid(format!(
                    "offset[{}]: offsets must be finite",
                    i
                )));
            }
        }

        // NaN marks a column in no penalized range until its fixed prior is read.
        let mut precision = try_vec(p, f64::NAN)?;
        if let Some((start, rank, lambda)) = smooths {
            for (j, ((&s, &r), &l)) in start.iter().zip(rank).zip(lambda).enumerate() {
                if r < 1 {
                    return Err(Error::invalid(format!(
                        "smooth_rank[{}]: rank must be at least 1",
                        j
                    )));
                }
                if s >= p as u64 {
                    return Err(Error::invalid(format!(
                        "smooth_start[{}]: start must be below n_coef",
                        j
                    )));
                }
                if r > p as u64 - s {
                    return Err(Error::invalid(format!(
                        "smooth_rank[{}]: penalized range extends past n_coef",
                        j
                    )));
                }
                let range = s as usize..(s + r) as usize;
                if precision[range.clone()].iter().any(|v| !v.is_nan()) {
                    return Err(Error::invalid(format!(
                        "smooth_start[{}]: penalized ranges overlap",
                        j
                    )));
                }
                if !(l.is_finite() && l > 0.0) {
                    return Err(Error::invalid(format!(
                        "lambda[{}]: must be finite and positive",
                        j
                    )));
                }
                precision[range].iter_mut().for_each(|v| *v = l);
            }
        }
        for (k, prec) in precision.iter_mut().enumerate() {
            if prec.is_nan() {
                let sd = fixed_prior_sd[k];
                if !(sd.is_finite() && sd > 0.0) {
                    return Err(Error::invalid(format!(
                        "fixed_prior_sd[{}]: must be finite and positive",
                        k
                    )));
                }
                // Extreme sds pass the test above yet give a precision that
                // underflows to 0 or overflows to +inf.
                let p_kk = 1.0 / (sd * sd);
                if !(p_kk.is_finite() && p_kk > 0.0) {
                    return Err(Error::invalid(format!(
                        "fixed_prior_sd[{}]: precision 1 / sd^2 must be finite and positive",
                        k
                    )));
                }
                *prec = p_kk;
            }
        }
        if let Family::Gaussian { sigma } = family {
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(Error::invalid(
                    "sigma: must be finite and positive".to_string(),
                ));
            }
        }
        Ok(Model {
            family,
            n,
            p,
            y,
            x,
            offset: input.offset,
            precision,
        })
    }

    /// Writes the linear predictor `eta_i = offset_i + sum_k x_ik beta_k` into
    /// `eta` (length n). Columns are added in order `k = 0..p-1`, independent
    /// of any thread count.
    pub fn linear_predictor(&self, beta: &[f64], eta: &mut [f64]) {
        match self.offset {
            Some(offset) => eta.copy_from_slice(offset),
            None => eta.iter_mut().for_each(|e| *e = 0.0),
        }
        for (column, &b) in self.x.chunks_exact(self.n).zip(beta) {
            for (e, &xik) in eta.iter_mut().zip(column) {
                *e += xik * b;
            }
        }
    }

    /// The log target `L(beta)` of spec section 5, with `eta` (length n) as
    /// scratch space. Never `+inf` or NaN.
    pub fn log_target(&self, beta: &[f64], eta: &mut [f64]) -> f64 {
        if beta.iter().any(|b| !b.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.linear_predictor(beta, eta);
        let ell = match self.family {
            Family::Gaussian { sigma } => {
                let mut ss = 0.0;
                for (&yi, &e) in self.y.iter().zip(eta.iter()) {
                    let r = yi - e;
                    ss += r * r;
                }
                -0.5 * ss / (sigma * sigma)
            }
            Family::Bernoulli => {
                let mut s = 0.0;
                for (&yi, &e) in self.y.iter().zip(eta.iter()) {
                    s += yi * e - log1pexp(e);
                }
                s
            }
            Family::Poisson => {
                let mut s = 0.0;
                for (&yi, &e) in self.y.iter().zip(eta.iter()) {
                    s += yi * e - e.exp();
                }
                s
            }
        };
        let mut penalty = 0.0;
        for (&prec, &b) in self.precision.iter().zip(beta) {
            penalty += prec * b * b;
        }
        let l = ell - 0.5 * penalty;
        if l.is_nan() {
            f64::NEG_INFINITY
        } else {
            l
        }
    }
}

/// `log(1 + exp(t))` without overflow, in the two branches of spec section 5.
pub fn log1pexp(t: f64) -> f64 {
    if t > 0.0 {
        t + (-t).exp().ln_1p()
    } else {
        t.exp().ln_1p()
    }
}

fn null(field: &str) -> Error {
    Error::invalid(format!("{}: must not be NULL", field))
}

/// Model check 7: every response is valid for the family.
fn check_responses(family: Family, y: &[f64]) -> Result<()> {
    let (bad, rule) = match family {
        Family::Gaussian { .. } => (
            y.iter().position(|v| !v.is_finite()),
            "Gaussian response must be finite",
        ),
        Family::Bernoulli => (
            y.iter().position(|&v| v != 0.0 && v != 1.0),
            "Bernoulli response must be 0 or 1",
        ),
        Family::Poisson => (
            y.iter()
                .position(|&v| !(v.is_finite() && v >= 0.0 && v == v.floor())),
            "Poisson response must be a finite nonnegative integer",
        ),
    };
    match bad {
        Some(i) => Err(Error::invalid(format!("y[{}]: {}", i, rule))),
        None => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::abi::{TJ_E_INVALID, TJ_E_UNSUPPORTED};
    use crate::fixture::Fixture;

    /// The model records of a fixture, kept alive for borrowing.
    pub(crate) struct Owned {
        pub family: u32,
        pub n: u64,
        pub p: u64,
        pub y: Vec<f64>,
        pub x: Vec<f64>,
        pub offset: Option<Vec<f64>>,
        pub start: Vec<u64>,
        pub rank: Vec<u64>,
        pub lambda: Vec<f64>,
        pub sd: Vec<f64>,
        pub sigma: f64,
    }

    impl Owned {
        pub(crate) fn from_fixture(f: &Fixture) -> Self {
            let offset = f.get("offset");
            Owned {
                family: f.get("family")[0] as u32,
                n: f.get("n_obs")[0] as u64,
                p: f.get("n_coef")[0] as u64,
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

        pub(crate) fn input(&self) -> ModelInput<'_> {
            ModelInput {
                header: Header {
                    abi_version: TJ_ABI_VERSION,
                    spec_version: TJ_SPEC_VERSION,
                    family: self.family,
                    n_obs: self.n,
                    n_coef: self.p,
                },
                y: Some(&self.y),
                x: Some(&self.x),
                offset: self.offset.as_deref(),
                n_smooth: self.start.len() as u64,
                smooth_start: Some(&self.start),
                smooth_rank: Some(&self.rank),
                lambda: Some(&self.lambda),
                fixed_prior_sd: Some(&self.sd),
                sigma: self.sigma,
            }
        }

        pub(crate) fn model(&self) -> Model<'_> {
            Model::new(self.input()).unwrap()
        }
    }

    /// A tiny model: n = 3, p = 2, an intercept with a fixed prior and one
    /// penalized column.
    fn tiny(family: u32, y: [f64; 3]) -> Owned {
        Owned {
            family,
            n: 3,
            p: 2,
            y: y.to_vec(),
            x: vec![1.0, 1.0, 1.0, -1.0, 0.0, 2.0],
            offset: None,
            start: vec![1],
            rank: vec![1],
            lambda: vec![4.0],
            sd: vec![2.0, f64::NAN],
            sigma: f64::NAN,
        }
    }

    fn status(input: ModelInput<'_>) -> u32 {
        Model::new(input).unwrap_err().status
    }

    #[test]
    fn log1pexp_branches_are_accurate() {
        assert_eq!(log1pexp(0.0), 2f64.ln());
        // Negative branch: log1p(exp(t)) is about exp(t) for very negative t.
        assert!((log1pexp(-30.0) / (-30f64).exp() - 1.0).abs() < 1e-12);
        // Positive branch: t + log1p(exp(-t)).
        assert_eq!(log1pexp(30.0), 30.0 + (-30f64).exp());
        // log(1 + e^t) - log(1 + e^-t) = t links the two branches.
        for &t in &[0.25, 1.0, 3.5, 12.0] {
            assert!((log1pexp(t) - log1pexp(-t) - t).abs() < 4.0 * f64::EPSILON * t.max(1.0));
        }
        // The positive branch stays finite where exp(t) overflows.
        assert_eq!(log1pexp(1000.0), 1000.0);
        assert_eq!(log1pexp(-1000.0), 0.0);
    }

    #[test]
    fn log_target_matches_hand_computation() {
        let owned = tiny(TJ_FAMILY_BERNOULLI, [1.0, 0.0, 1.0]);
        let model = owned.model();
        assert_eq!(model.precision, vec![0.25, 4.0]);
        let beta = [0.5, -0.25];
        let mut eta = [0.0; 3];
        // eta = (0.75, 0.5, 0).
        let ell = 0.75 - log1pexp(0.75) - log1pexp(0.5) - log1pexp(0.0);
        let expected = ell - 0.5 * (0.25 * 0.25 + 4.0 * 0.0625);
        let got = model.log_target(&beta, &mut eta);
        assert!((got - expected).abs() < 1e-14);
        // A large eta takes the positive branch and stays finite.
        assert_eq!(
            model.log_target(&[1000.0, 0.0], &mut eta),
            -1000.0 - 0.5 * 0.25 * 1e6
        );
    }

    #[test]
    fn poisson_overflow_and_non_finite_theta_give_minus_infinity() {
        let owned = tiny(TJ_FAMILY_POISSON, [1.0, 0.0, 3.0]);
        let model = owned.model();
        let mut eta = [0.0; 3];
        assert!(model.log_target(&[0.1, 0.2], &mut eta).is_finite());
        assert_eq!(
            model.log_target(&[1000.0, 0.0], &mut eta),
            f64::NEG_INFINITY
        );
        assert_eq!(
            model.log_target(&[f64::NAN, 0.0], &mut eta),
            f64::NEG_INFINITY
        );
        assert_eq!(
            model.log_target(&[0.0, f64::INFINITY], &mut eta),
            f64::NEG_INFINITY
        );
        assert_eq!(
            model.log_target(&[0.0, -f64::INFINITY], &mut eta),
            f64::NEG_INFINITY
        );
        // Prior overflow: 0.5 * P * beta^2 = +inf.
        assert_eq!(model.log_target(&[1e300, 0.0], &mut eta), f64::NEG_INFINITY);
    }

    #[test]
    fn nan_from_infinite_eta_becomes_minus_infinity() {
        // eta overflows to +inf for a y = 0 Bernoulli observation: 0 * inf is NaN.
        let mut owned = tiny(TJ_FAMILY_BERNOULLI, [0.0, 0.0, 0.0]);
        owned.x = vec![1e300, 1e300, 1e300, 0.0, 0.0, 0.0];
        owned.sd = vec![1.0, f64::NAN];
        let model = owned.model();
        let mut eta = [0.0; 3];
        assert_eq!(model.log_target(&[1e10, 0.0], &mut eta), f64::NEG_INFINITY);
    }

    #[test]
    fn validation_reports_first_failing_check() {
        let no_sigma = tiny(TJ_FAMILY_GAUSSIAN, [0.5, -1.0, 2.0]);
        let mut owned = tiny(TJ_FAMILY_GAUSSIAN, [0.5, -1.0, 2.0]);
        owned.sigma = 0.5;
        assert!(Model::new(owned.input()).is_ok());
        // sigma is checked last and only for the Gaussian family.
        assert_eq!(status(no_sigma.input()), TJ_E_INVALID);
        let bern = tiny(TJ_FAMILY_BERNOULLI, [0.0, 1.0, 1.0]);
        assert!(Model::new(bern.input()).is_ok());

        let mut input = owned.input();
        input.header.abi_version = 2;
        assert_eq!(status(input), TJ_E_ABI);
        let mut input = owned.input();
        input.header.spec_version = 0;
        assert_eq!(status(input), TJ_E_UNSUPPORTED);
        let mut input = owned.input();
        input.header.family = 3;
        assert_eq!(status(input), TJ_E_UNSUPPORTED);
        let mut input = owned.input();
        input.header.n_obs = 0;
        assert_eq!(status(input), TJ_E_INVALID);
        let mut input = owned.input();
        input.header.n_obs = u64::MAX / 2;
        assert_eq!(status(input), TJ_E_INVALID);
        let mut input = owned.input();
        input.x = None;
        assert_eq!(
            Model::new(input).unwrap_err().message,
            "x: must not be NULL"
        );
        let mut input = owned.input();
        input.lambda = None;
        assert_eq!(status(input), TJ_E_INVALID);
        // With no smooths the smooth pointers are never inspected.
        let mut input = owned.input();
        input.n_smooth = 0;
        input.smooth_start = None;
        input.fixed_prior_sd = Some(&[2.0, 3.0]);
        assert!(Model::new(input).is_ok());
    }

    /// Smooth starts, ranks and lambdas with the field that should fail.
    type SmoothCase<'a> = (&'a [u64], &'a [u64], &'a [f64], &'a str);

    #[test]
    fn validation_rejects_bad_values() {
        let bern_bad = tiny(TJ_FAMILY_BERNOULLI, [0.0, 0.5, 1.0]);
        assert_eq!(
            Model::new(bern_bad.input()).unwrap_err().message,
            "y[1]: Bernoulli response must be 0 or 1"
        );
        let pois_bad = tiny(TJ_FAMILY_POISSON, [1.0, 2.5, 1.0]);
        assert_eq!(status(pois_bad.input()), TJ_E_INVALID);
        let pois_neg = tiny(TJ_FAMILY_POISSON, [1.0, -1.0, 1.0]);
        assert_eq!(status(pois_neg.input()), TJ_E_INVALID);

        let mut owned = tiny(TJ_FAMILY_POISSON, [1.0, 2.0, 0.0]);
        owned.x[4] = f64::INFINITY;
        assert_eq!(
            Model::new(owned.input())
                .unwrap_err()
                .message
                .split(':')
                .next(),
            Some("x[4]")
        );
        let mut owned = tiny(TJ_FAMILY_POISSON, [1.0, 2.0, 0.0]);
        owned.offset = Some(vec![0.0, f64::NAN, 0.0]);
        assert_eq!(status(owned.input()), TJ_E_INVALID);

        let cases: [SmoothCase<'_>; 5] = [
            (&[1], &[0], &[1.0], "smooth_rank[0]"),
            (&[2], &[1], &[1.0], "smooth_start[0]"),
            (&[1], &[2], &[1.0], "smooth_rank[0]"),
            (&[0, 0], &[1, 1], &[1.0, 1.0], "smooth_start[1]"),
            (&[1], &[1], &[0.0], "lambda[0]"),
        ];
        for (start, rank, lambda, field) in cases {
            let mut owned = tiny(TJ_FAMILY_POISSON, [1.0, 2.0, 0.0]);
            owned.start = start.to_vec();
            owned.rank = rank.to_vec();
            owned.lambda = lambda.to_vec();
            let err = Model::new(owned.input()).unwrap_err();
            assert_eq!(err.status, TJ_E_INVALID);
            assert_eq!(err.message.split(':').next(), Some(field));
        }

        // Unpenalized columns need a finite positive prior sd; penalized ones are never read.
        let mut owned = tiny(TJ_FAMILY_POISSON, [1.0, 2.0, 0.0]);
        owned.sd = vec![0.0, f64::NAN];
        assert_eq!(status(owned.input()), TJ_E_INVALID);
        // Finite positive sds whose precision overflows or underflows.
        for sd in [1e-200, 1e200] {
            owned.sd = vec![sd, f64::NAN];
            let err = Model::new(owned.input()).unwrap_err();
            assert_eq!(err.status, TJ_E_INVALID);
            assert!(err.message.starts_with("fixed_prior_sd[0]:"));
        }
    }

    #[test]
    fn fixture_log_targets_match() {
        for name in ["gaussian_ps", "bernoulli_ps", "poisson_offset"] {
            let f = Fixture::load(name);
            let owned = Owned::from_fixture(&f);
            let model = owned.model();
            let mut eta = vec![0.0; model.n];
            for (theta, &expected) in f.get("theta").chunks(model.p).zip(f.get("log_target")) {
                let got = model.log_target(theta, &mut eta);
                if expected == f64::NEG_INFINITY {
                    assert_eq!(got, expected, "{}", name);
                } else {
                    assert!(
                        (got - expected).abs() <= 1e-10 * expected.abs().max(1.0),
                        "{}",
                        name
                    );
                }
            }
        }
    }
}
