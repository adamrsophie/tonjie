//! A statistical check on `gaussian_ps`, whose posterior is Gaussian with a
//! known mean and covariance. With a fixed seed the outcome is deterministic;
//! the margins are wide enough that any correct engine passes comfortably.

mod common;

use std::time::Instant;

use common::{config, fit, Fixture, OwnedModel};
use tonjie_rs::abi::{TJ_OK, TJ_SCAN_PARALLEL};

const CHAINS: usize = 4;
const DRAWS: usize = 20_000;
/// Batches per chain for the batch means Monte Carlo standard error.
const BATCHES: usize = 40;

#[test]
fn imh_and_importance_sampling_recover_the_analytic_posterior() {
    let f = Fixture::load("gaussian_ps");
    let owned = OwnedModel::from_fixture(&f);
    let (p, post_mean, post_cov) = (owned.p, f.get("post_mean"), f.get("post_cov"));
    let mut cfg = config(20_261_209, CHAINS as u64, DRAWS as u64, 4, TJ_SCAN_PARALLEL);
    cfg.nu = 5;
    cfg.defensive_weight = 0.1;
    cfg.defensive_scale = 2.0;

    let clock = Instant::now();
    let r = fit(&owned.raw(), &cfg);
    println!(
        "fit wall time: {:.3} s ({} chains of {} draws)",
        clock.elapsed().as_secs_f64(),
        CHAINS,
        DRAWS
    );
    assert_eq!(r.status, TJ_OK);
    let rows = DRAWS + 1;
    let point = |ch: usize, i: usize| &r.candidates[(ch * rows + i) * p..(ch * rows + i + 1) * p];

    // IMH: the chain visits the candidate named by each state.
    let draws: Vec<&[f64]> = (0..CHAINS)
        .flat_map(|ch| {
            r.state[ch * DRAWS..(ch + 1) * DRAWS]
                .iter()
                .map(move |&s| (ch, s as usize))
        })
        .map(|(ch, s)| point(ch, s))
        .collect();
    let total = draws.len() as f64;
    let accepted: u64 = r.n_accepted.iter().sum();
    assert!(
        accepted as f64 > 0.3 * total,
        "acceptance rate {}",
        accepted as f64 / total
    );

    let batch = DRAWS / BATCHES;
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..p {
        let mean = draws.iter().map(|d| d[k]).sum::<f64>() / total;
        // Batch means within each chain capture the autocorrelation.
        let batch_means: Vec<f64> = draws
            .chunks(batch)
            .map(|b| b.iter().map(|d| d[k]).sum::<f64>() / batch as f64)
            .collect();
        let nb = batch_means.len() as f64;
        let var = batch_means.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (nb - 1.0);
        let mcse = (var / nb).sqrt();
        worst.0 = worst.0.max((mean - post_mean[k]).abs() / mcse);
        assert!(
            (mean - post_mean[k]).abs() <= 5.0 * mcse,
            "IMH mean {}: {} vs {} (mcse {})",
            k,
            mean,
            post_mean[k],
            mcse
        );
    }

    // IMH covariance against the analytic one, on the correlation scale.
    for k in 0..p {
        for l in 0..p {
            let (mk, ml) = (post_mean[k], post_mean[l]);
            let cov = draws.iter().map(|d| (d[k] - mk) * (d[l] - ml)).sum::<f64>() / total;
            let scale = (post_cov[k + p * k] * post_cov[l + p * l]).sqrt();
            let diff = (cov - post_cov[k + p * l]).abs() / scale;
            worst.1 = worst.1.max(diff);
            assert!(
                diff <= 0.05,
                "IMH covariance ({}, {}) off by {} sd units",
                k,
                l,
                diff
            );
        }
    }

    // Self normalized importance sampling over all candidates, using the
    // reported log target and log q.
    let mut log_w = Vec::with_capacity(CHAINS * DRAWS);
    let mut points = Vec::with_capacity(CHAINS * DRAWS);
    for ch in 0..CHAINS {
        for i in 1..rows {
            log_w.push(r.log_target[ch * rows + i] - r.log_q[ch * rows + i]);
            points.push(point(ch, i));
        }
    }
    let max = log_w.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = log_w.iter().map(|a| (a - max).exp()).collect();
    let w_sum: f64 = w.iter().sum();
    for k in 0..p {
        let mean = w.iter().zip(&points).map(|(wi, x)| wi * x[k]).sum::<f64>() / w_sum;
        let var = w
            .iter()
            .zip(&points)
            .map(|(wi, x)| (wi * (x[k] - mean)).powi(2))
            .sum::<f64>();
        let mcse = var.sqrt() / w_sum;
        worst.2 = worst.2.max((mean - post_mean[k]).abs() / mcse);
        assert!(
            (mean - post_mean[k]).abs() <= 5.0 * mcse,
            "importance sampling mean {}: {} vs {} (mcse {})",
            k,
            mean,
            post_mean[k],
            mcse
        );
    }
    println!(
        "worst |error| / mcse: IMH {:.2}, importance sampling {:.2}; worst covariance error {:.4} sd units",
        worst.0, worst.2, worst.1
    );
}
