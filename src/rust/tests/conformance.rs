//! Every fixture in `inst/conformance/fixtures/`, checked through the C ABI with
//! the tolerances of spec section 14.5, plus the status codes of the ABI
//! entry points.

mod common;

use std::os::raw::c_char;
use std::ptr;

use common::{config, engine, fit, message_text, mode_error, Fixture, OwnedModel};
use tonjie_rs::abi::{
    TjSamplerConfig, TJ_ABI_VERSION, TJ_E_ABI, TJ_E_INVALID, TJ_E_NUMERICAL, TJ_E_UNSUPPORTED,
    TJ_MAX_DRAWS, TJ_OK, TJ_SCAN_PARALLEL, TJ_SCAN_SERIAL,
};
use tonjie_rs::rng::{philox4x32_10, word_to_uniform};

const MODELS: [&str; 3] = ["gaussian_ps", "bernoulli_ps", "poisson_offset"];

fn words(v: &[f64]) -> Vec<u32> {
    v.iter().map(|&x| x as u32).collect()
}

#[test]
fn engine_table_identifies_itself() {
    let e = engine();
    assert_eq!(e.abi_version, TJ_ABI_VERSION);
    // SAFETY: name and version are static NUL terminated strings.
    let (name, version) = unsafe {
        (
            std::ffi::CStr::from_ptr(e.name).to_str().unwrap(),
            std::ffi::CStr::from_ptr(e.version).to_str().unwrap(),
        )
    };
    assert_eq!((name, version), ("rust", "0.1.0-dev"));
}

#[test]
fn philox_known_answers_and_streams() {
    let f = Fixture::load("philox_kat");
    let n_kat = f.get("n_kat")[0] as usize;
    let (ctr, key, out) = (
        words(f.get("kat_ctr")),
        words(f.get("kat_key")),
        words(f.get("kat_out")),
    );
    let kat_uniform = f.get("kat_uniform");
    for i in 0..n_kat {
        let c = [ctr[4 * i], ctr[4 * i + 1], ctr[4 * i + 2], ctr[4 * i + 3]];
        let x = philox4x32_10(c, [key[2 * i], key[2 * i + 1]]);
        assert_eq!(&x[..], &out[4 * i..4 * i + 4]);
        assert_eq!(
            word_to_uniform(x[0], x[1]).to_bits(),
            kat_uniform[2 * i].to_bits()
        );
        assert_eq!(
            word_to_uniform(x[2], x[3]).to_bits(),
            kat_uniform[2 * i + 1].to_bits()
        );
    }

    let (mut uniforms, mut normals) = (f.get("stream_uniforms"), f.get("stream_normals"));
    for s in 0..f.get("n_streams")[0] as usize {
        let field = |key: &str| f.get(key)[s];
        let seed = ((field("stream_seed_hi") as u64) << 32) | field("stream_seed_lo") as u64;
        let (chain, cand, purpose) = (
            field("stream_chain") as u32,
            field("stream_candidate") as u32,
            field("stream_purpose") as u32,
        );
        let n = field("stream_n") as usize;
        let mut got = vec![0.0; n];
        // SAFETY: got has n values.
        let status =
            unsafe { (engine().uniforms)(seed, chain, cand, purpose, n as u64, got.as_mut_ptr()) };
        assert_eq!(status, TJ_OK);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&uniforms[..n]), "stream {}", s);
        // SAFETY: got has n values.
        let status =
            unsafe { (engine().normals)(seed, chain, cand, purpose, n as u64, got.as_mut_ptr()) };
        assert_eq!(status, TJ_OK);
        for (g, e) in got.iter().zip(&normals[..n]) {
            assert!((g - e).abs() <= 1e-12, "stream {}: {} vs {}", s, g, e);
        }
        uniforms = &uniforms[n..];
        normals = &normals[n..];
    }
}

#[test]
fn log_target_matches_fixtures() {
    for name in MODELS {
        let f = Fixture::load(name);
        let owned = OwnedModel::from_fixture(&f);
        let n_points = f.get("n_points")[0] as usize;
        let mut out = vec![0.0; n_points];
        let mut msg = [0x55 as c_char; 64];
        // SAFETY: theta has n_points * p values, out n_points, msg 64 bytes.
        let status = unsafe {
            (engine().log_target)(
                &owned.raw(),
                f.get("theta").as_ptr(),
                n_points as u64,
                out.as_mut_ptr(),
                msg.as_mut_ptr(),
                msg.len(),
            )
        };
        assert_eq!(status, TJ_OK);
        assert_eq!(message_text(&msg), "");
        for (j, (&got, &expected)) in out.iter().zip(f.get("log_target")).enumerate() {
            if expected == f64::NEG_INFINITY {
                assert_eq!(got, expected, "{} point {}", name, j);
            } else {
                let tol = 1e-10 * expected.abs().max(1.0);
                assert!(
                    (got - expected).abs() <= tol,
                    "{} point {}: {} vs {}",
                    name,
                    j,
                    got,
                    expected
                );
            }
        }
    }
}

#[test]
fn fit_mode_matches_fixtures() {
    for name in MODELS {
        let f = Fixture::load(name);
        let owned = OwnedModel::from_fixture(&f);
        let r = fit(&owned.raw(), &config(7, 2, 25, 2, TJ_SCAN_PARALLEL));
        assert_eq!((r.status, r.message.as_str()), (TJ_OK, ""), "{}", name);
        let err = mode_error(&r.mode, f.get("mode"), f.get("neg_hessian"));
        assert!(err <= 1e-9, "{}: mode error {}", name, err);
        if name == "gaussian_ps" {
            assert_eq!(r.newton_iterations, 1);
        }
        assert!(r.timing.iter().all(|t| t.is_finite() && *t >= 0.0));
    }
}

#[test]
fn imh_indices_match_scan_fixtures() {
    for name in ["scan_ties", "scan_random"] {
        let f = Fixture::load(name);
        let (a0, m) = (f.get("a0"), f.get("m"));
        let (mut a, mut b, mut expected) = (f.get("a"), f.get("b"), f.get("state"));
        for case in 0..f.get("n_cases")[0] as usize {
            let len = m[case] as usize;
            for method in [TJ_SCAN_SERIAL, TJ_SCAN_PARALLEL] {
                for threads in [1u64, 2, 3, 8] {
                    let mut out = vec![-1i32; len];
                    // SAFETY: a, b and out each hold len values.
                    let status = unsafe {
                        (engine().imh_indices)(
                            a.as_ptr(),
                            b.as_ptr(),
                            a0[case],
                            len as u64,
                            method,
                            threads,
                            out.as_mut_ptr(),
                        )
                    };
                    assert_eq!(status, TJ_OK);
                    let want: Vec<i32> = expected[..len].iter().map(|&s| s as i32).collect();
                    assert_eq!(
                        out, want,
                        "{} case {} method {} threads {}",
                        name, case, method, threads
                    );
                }
            }
            a = &a[len..];
            b = &b[len..];
            expected = &expected[len..];
        }
    }
}

#[test]
fn imh_indices_status_codes() {
    let imh = engine().imh_indices;
    let (a, b) = ([0.0, 1.0], [0.5, 1.0]);
    let mut out = [0i32; 2];
    // SAFETY: every non-NULL pointer addresses at least m values.
    unsafe {
        assert_eq!(
            imh(a.as_ptr(), b.as_ptr(), 0.0, 2, 2, 1, out.as_mut_ptr()),
            TJ_E_UNSUPPORTED
        );
        assert_eq!(
            imh(
                ptr::null(),
                ptr::null(),
                0.0,
                TJ_MAX_DRAWS + 1,
                0,
                1,
                ptr::null_mut()
            ),
            TJ_E_INVALID
        );
        assert_eq!(
            imh(ptr::null(), b.as_ptr(), 0.0, 2, 0, 1, out.as_mut_ptr()),
            TJ_E_INVALID
        );
        assert_eq!(
            imh(a.as_ptr(), b.as_ptr(), f64::NAN, 2, 1, 1, out.as_mut_ptr()),
            TJ_E_INVALID
        );
        assert_eq!(
            imh(b.as_ptr(), a.as_ptr(), 0.0, 2, 0, 1, out.as_mut_ptr()),
            TJ_E_INVALID
        );
        assert_eq!(
            imh(
                ptr::null(),
                ptr::null(),
                f64::INFINITY,
                0,
                1,
                0,
                ptr::null_mut()
            ),
            TJ_OK
        );
        assert_eq!(
            imh(a.as_ptr(), b.as_ptr(), 0.0, 2, 1, 0, out.as_mut_ptr()),
            TJ_OK
        );
    }
    assert_eq!(out, [1, 2]);
}

#[test]
fn stream_status_codes() {
    let e = engine();
    let mut out = [0.0; 1];
    // SAFETY: out has one value; the other calls pass NULL or n = 0.
    unsafe {
        assert_eq!((e.uniforms)(1, 0, 0, 0, 1, ptr::null_mut()), TJ_E_INVALID);
        assert_eq!(
            (e.normals)(1, 0, 0, 0, (1 << 33) + 1, out.as_mut_ptr()),
            TJ_E_INVALID
        );
        assert_eq!((e.uniforms)(1, 0, 0, 0, 0, ptr::null_mut()), TJ_OK);
        assert_eq!((e.normals)(1, 0, 0, 7, 1, out.as_mut_ptr()), TJ_OK);
    }
    assert!(out[0].is_finite());
}

#[test]
fn log_target_status_codes_and_messages() {
    let f = Fixture::load("bernoulli_ps");
    let owned = OwnedModel::from_fixture(&f);
    let theta = vec![0.0; owned.p];
    let mut out = [0.0];
    let mut msg = [0 as c_char; 64];
    let call = |model: *const _, theta: *const f64, n: u64, out: *mut f64, msg: &mut [c_char]| {
        // SAFETY: the buffers outlive the call and have the stated lengths.
        unsafe { (engine().log_target)(model, theta, n, out, msg.as_mut_ptr(), msg.len()) }
    };
    assert_eq!(
        call(ptr::null(), theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_INVALID
    );
    assert_eq!(message_text(&msg), "model: must not be NULL");

    let mut raw = owned.raw();
    raw.abi_version = 9;
    assert_eq!(
        call(&raw, theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_ABI
    );
    assert!(message_text(&msg).starts_with("abi_version:"));

    let mut raw = owned.raw();
    raw.family = 7;
    assert_eq!(
        call(&raw, theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_UNSUPPORTED
    );

    let mut bad_y = owned.y.clone();
    bad_y[17] = 2.0;
    let mut bad = owned.raw();
    bad.y = bad_y.as_ptr();
    assert_eq!(
        call(&bad, theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_INVALID
    );
    assert_eq!(
        message_text(&msg),
        "y[17]: Bernoulli response must be 0 or 1"
    );

    // An absurd n_smooth is rejected after reading at most p + 1 smooths:
    // more than p disjoint ranges of rank at least 1 cannot fit in p columns.
    let (start, rank, lambda) = (
        vec![0u64; owned.p + 1],
        vec![1u64; owned.p + 1],
        vec![1.0; owned.p + 1],
    );
    let mut raw = owned.raw();
    raw.n_smooth = u64::MAX;
    raw.smooth_start = start.as_ptr();
    raw.smooth_rank = rank.as_ptr();
    raw.lambda = lambda.as_ptr();
    assert_eq!(
        call(&raw, theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_INVALID
    );
    assert_eq!(
        message_text(&msg),
        "smooth_start[1]: penalized ranges overlap"
    );

    // A capacity of 6 keeps the first five bytes.
    let mut short = [0x55 as c_char; 6];
    assert_eq!(
        call(&bad, theta.as_ptr(), 1, out.as_mut_ptr(), &mut short),
        TJ_E_INVALID
    );
    assert_eq!(message_text(&short), "y[17]");

    assert_eq!(
        call(&owned.raw(), ptr::null(), 1, out.as_mut_ptr(), &mut msg),
        TJ_E_INVALID
    );
    assert_eq!(
        call(&owned.raw(), ptr::null(), 0, ptr::null_mut(), &mut msg),
        TJ_OK
    );
    assert_eq!(message_text(&msg), "");
    assert_eq!(
        call(&owned.raw(), theta.as_ptr(), 1, out.as_mut_ptr(), &mut msg),
        TJ_OK
    );
    assert!((out[0] + 400.0 * 2f64.ln()).abs() < 1e-10);
}

#[test]
fn fit_status_codes() {
    let f = Fixture::load("bernoulli_ps");
    let owned = OwnedModel::from_fixture(&f);
    let raw = owned.raw();

    let mut cfg = config(1, 1, 5, 1, TJ_SCAN_SERIAL);
    cfg.max_newton_iter = 1;
    let r = fit(&raw, &cfg);
    assert_eq!(r.status, TJ_E_NUMERICAL);
    assert_eq!(r.message, "newton: no convergence after 1 iterations");

    type Edit = fn(&mut TjSamplerConfig);
    let edits: [(Edit, u32); 3] = [
        (|c| c.abi_version = 0, TJ_E_ABI),
        (|c| c.scan_method = 5, TJ_E_UNSUPPORTED),
        (|c| c.defensive_weight = -0.5, TJ_E_INVALID),
    ];
    for (edit, status) in edits {
        let mut cfg = config(1, 1, 5, 1, TJ_SCAN_SERIAL);
        edit(&mut cfg);
        assert_eq!(fit(&raw, &cfg).status, status);
    }

    // SAFETY: NULL config and output are rejected before any dereference.
    unsafe {
        assert_eq!(
            (engine().fit)(&raw, ptr::null(), ptr::null_mut()),
            TJ_E_INVALID
        );
        assert_eq!(
            (engine().fit)(ptr::null(), ptr::null(), ptr::null_mut()),
            TJ_E_INVALID
        );
    }
}
