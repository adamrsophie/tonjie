//! Spec section 11: every `fit` output except `timing` is bit identical for
//! any thread count and either scan method.

mod common;

use common::{config, fit, FitResult, Fixture, OwnedModel};
use tonjie_rs::abi::{TJ_OK, TJ_SCAN_PARALLEL, TJ_SCAN_SERIAL};

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same(a: &FitResult, b: &FitResult, label: &str) {
    assert_eq!(
        bits(&a.candidates),
        bits(&b.candidates),
        "{}: candidates",
        label
    );
    assert_eq!(
        bits(&a.log_target),
        bits(&b.log_target),
        "{}: log_target",
        label
    );
    assert_eq!(bits(&a.log_q), bits(&b.log_q), "{}: log_q", label);
    assert_eq!(a.state, b.state, "{}: state", label);
    assert_eq!(bits(&a.mode), bits(&b.mode), "{}: mode", label);
    assert_eq!(a.n_accepted, b.n_accepted, "{}: n_accepted", label);
    assert_eq!(
        a.newton_iterations, b.newton_iterations,
        "{}: newton_iterations",
        label
    );
}

#[test]
fn fit_is_bit_identical_across_threads_and_scan_methods() {
    for name in ["gaussian_ps", "bernoulli_ps", "poisson_offset"] {
        let owned = OwnedModel::from_fixture(&Fixture::load(name));
        let raw = owned.raw();
        let reference = fit(
            &raw,
            &config(0x5eed_0000_0000_0001, 3, 400, 1, TJ_SCAN_SERIAL),
        );
        assert_eq!(reference.status, TJ_OK);
        for scan in [TJ_SCAN_SERIAL, TJ_SCAN_PARALLEL] {
            for threads in [1u64, 2, 5] {
                let r = fit(&raw, &config(0x5eed_0000_0000_0001, 3, 400, threads, scan));
                assert_eq!(r.status, TJ_OK);
                assert_same(
                    &reference,
                    &r,
                    &format!("{} scan {} threads {}", name, scan, threads),
                );
            }
        }
    }
}
