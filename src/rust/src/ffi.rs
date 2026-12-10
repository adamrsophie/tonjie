//! The exported C ABI (spec section 12): the static `tj_engine` table and its
//! five functions.
//!
//! This is the only module with `unsafe` code. Each function turns raw
//! pointers into slices after the size checks of spec section 3 have bounded
//! every length, runs the safe engine inside `catch_unwind`, and maps the
//! outcome to a status code and, where the ABI has one, an error message.

use std::os::raw::c_char;
use std::panic::{self, AssertUnwindSafe};
use std::{ptr, slice};

use crate::abi::{
    TjEngine, TjFitOutput, TjModel, TjSamplerConfig, TjStatus, TJ_ABI_VERSION, TJ_E_UNSUPPORTED,
    TJ_MAX_DRAWS, TJ_OK, TJ_SCAN_PARALLEL,
};
use crate::error::{try_vec, Error, Result};
use crate::fit::{fit as run_fit, Config, Outputs};
use crate::imh;
use crate::model::{Header, Model, ModelInput};
use crate::rng::Stream;

/// Longest stream request: `2^32` blocks of two values (spec section 10.2).
const MAX_STREAM_VALUES: u64 = 1 << 33;

// SAFETY: the table is immutable, and its two pointers address static NUL
// terminated string literals, so sharing it between threads is sound.
unsafe impl Sync for TjEngine {}

static ENGINE: TjEngine = TjEngine {
    abi_version: TJ_ABI_VERSION,
    name: "rust\0".as_ptr() as *const c_char,
    version: concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char,
    log_target,
    fit,
    imh_indices,
    uniforms,
    normals,
};

/// The engine table of `tonjie-rs`, with static lifetime. Callers check
/// `abi_version` before using any other field (spec section 12). Returning
/// the address of a static cannot panic, so no unwind guard is needed here.
#[no_mangle]
pub extern "C" fn tj_engine_rust() -> *const TjEngine {
    &ENGINE
}

/// Runs `body`, turning a panic into a `TJ_E_INTERNAL` error so that no
/// unwind ever crosses the ABI.
fn guarded(body: impl FnOnce() -> Result<()>) -> Result<()> {
    panic::catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| {
        Err(Error::internal(
            "panic: unexpected internal error".to_string(),
        ))
    })
}

fn status(result: &Result<()>) -> TjStatus {
    match result {
        Ok(()) => TJ_OK,
        Err(e) => e.status,
    }
}

/// Writes the message for `result` (empty on success) into `buf` and returns
/// the status. Nothing here can panic: only bounded byte copies.
///
/// # Safety
/// `buf` is NULL or addresses `capacity` writable bytes.
unsafe fn finish(result: Result<()>, buf: *mut c_char, capacity: usize) -> TjStatus {
    if !buf.is_null() && capacity > 0 {
        let message = match &result {
            Ok(()) => "",
            Err(e) => e.message.as_str(),
        };
        let len = message.len().min(capacity - 1);
        for (i, byte) in message.bytes().take(len).enumerate() {
            // Messages are one line of ASCII (spec section 13).
            let byte = if byte.is_ascii() && byte != b'\n' {
                byte
            } else {
                b'?'
            };
            // SAFETY: i < len < capacity, inside the caller's buffer.
            unsafe { *buf.add(i) = byte as c_char };
        }
        // SAFETY: len <= capacity - 1, inside the caller's buffer.
        unsafe { *buf.add(len) = 0 };
    }
    status(&result)
}

/// A slice over a caller buffer, or `None` for NULL. Never builds a slice
/// from a NULL pointer, which would be undefined behavior even when empty.
///
/// # Safety
/// `ptr` is NULL or addresses `len` initialized, aligned values that stay
/// valid and unmodified for `'a`.
unsafe fn view<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: non-NULL, and the caller guarantees `len` valid values.
        Some(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

/// Mutable counterpart of [`view`].
///
/// # Safety
/// As for [`view`], with exclusive write access for `'a`.
unsafe fn view_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: non-NULL, and the caller guarantees `len` writable values.
        Some(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }
}

/// Model checks 1 to 5, then slices over the model buffers.
///
/// # Safety
/// `model` is NULL or points to a `tj_model` whose buffers have the lengths
/// stated in the header.
unsafe fn model_input<'a>(model: *const TjModel) -> Result<ModelInput<'a>> {
    // SAFETY: the caller passes NULL or a valid, aligned `tj_model`.
    let m = match unsafe { model.as_ref() } {
        Some(m) => m,
        None => return Err(Error::invalid("model: must not be NULL".to_string())),
    };
    let header = Header {
        abi_version: m.abi_version,
        spec_version: m.spec_version,
        family: m.family,
        n_obs: m.n_obs,
        n_coef: m.n_coef,
    };
    let (n, p) = header.check()?;
    // See `ModelInput`: entries past the first p + 1 smooths are never needed.
    let j = usize::try_from(m.n_smooth).unwrap_or(usize::MAX).min(p + 1);
    // SAFETY: the header check bounds n * p by SIZE_MAX / 8, so every length
    // below is representable, and the caller's buffers have at least these
    // lengths (j never exceeds n_smooth).
    unsafe {
        Ok(ModelInput {
            header,
            y: view(m.y, n),
            x: view(m.x, n * p),
            offset: view(m.offset, n),
            n_smooth: m.n_smooth,
            smooth_start: view(m.smooth_start, j),
            smooth_rank: view(m.smooth_rank, j),
            lambda: view(m.lambda, j),
            fixed_prior_sd: view(m.fixed_prior_sd, p),
            sigma: m.sigma,
        })
    }
}

unsafe extern "C" fn log_target(
    model: *const TjModel,
    theta: *const f64,
    n_points: u64,
    out: *mut f64,
    error_message: *mut c_char,
    error_capacity: usize,
) -> TjStatus {
    let result = guarded(|| {
        // SAFETY: the caller follows the header contract for `model`.
        let model = Model::new(unsafe { model_input(model) }?)?;
        if n_points == 0 {
            return Ok(());
        }
        if theta.is_null() {
            return Err(Error::invalid("theta: must not be NULL".to_string()));
        }
        if out.is_null() {
            return Err(Error::invalid("out: must not be NULL".to_string()));
        }
        let len = match n_points.checked_mul(model.p as u64) {
            Some(len) if len <= (usize::MAX / 8) as u64 => len as usize,
            _ => {
                return Err(Error::invalid(
                    "n_points: n_points * n_coef exceeds SIZE_MAX / 8".to_string(),
                ))
            }
        };
        // SAFETY: both pointers are non-NULL, the lengths are bounded above,
        // and the caller provides buffers of n_points * p and n_points values.
        let (theta, out) = unsafe {
            (
                slice::from_raw_parts(theta, len),
                slice::from_raw_parts_mut(out, n_points as usize),
            )
        };
        let mut eta = try_vec(model.n, 0.0)?;
        for (point, l) in theta.chunks_exact(model.p).zip(out.iter_mut()) {
            *l = model.log_target(point, &mut eta);
        }
        Ok(())
    });
    // SAFETY: the caller passes NULL or `error_capacity` writable bytes.
    unsafe { finish(result, error_message, error_capacity) }
}

unsafe extern "C" fn fit(
    model: *const TjModel,
    config: *const TjSamplerConfig,
    output: *mut TjFitOutput,
) -> TjStatus {
    let result = guarded(|| {
        // SAFETY: the caller follows the header contract for every pointer.
        let model = Model::new(unsafe { model_input(model) }?)?;
        // SAFETY: as above; NULL becomes None.
        let (config, output) = match unsafe { (config.as_ref(), output.as_mut()) } {
            (Some(c), Some(o)) => (c, o),
            (None, _) => return Err(Error::invalid("config: must not be NULL".to_string())),
            (_, None) => return Err(Error::invalid("output: must not be NULL".to_string())),
        };
        let cfg = Config::new(config, model.p)?;
        if output.error_capacity > 0 && output.error_message.is_null() {
            return Err(Error::invalid(
                "error_message: must not be NULL".to_string(),
            ));
        }
        let (c, m, p) = (cfg.n_chains, cfg.n_draws, model.p);
        let rows = c * (m + 1);
        // SAFETY: config check 4 bounds rows * p by SIZE_MAX / 8, and the
        // caller provides non-overlapping buffers of the lengths in spec 12.2.
        let views = unsafe {
            (
                view_mut(output.candidates, rows * p),
                view_mut(output.log_target, rows),
                view_mut(output.log_q, rows),
                view_mut(output.state, c * m),
                view_mut(output.mode, p),
                view_mut(output.n_accepted, c),
            )
        };
        let out = match views {
            (
                Some(candidates),
                Some(log_target),
                Some(log_q),
                Some(state),
                Some(mode),
                Some(n_accepted),
            ) => Outputs {
                candidates,
                log_target,
                log_q,
                state,
                mode,
                n_accepted,
            },
            (None, ..) => return Err(null_output("candidates")),
            (_, None, ..) => return Err(null_output("log_target")),
            (_, _, None, ..) => return Err(null_output("log_q")),
            (_, _, _, None, ..) => return Err(null_output("state")),
            (_, _, _, _, None, _) => return Err(null_output("mode")),
            (.., None) => return Err(null_output("n_accepted")),
        };
        let info = run_fit(&model, &cfg, out)?;
        output.timing = info.timing;
        output.newton_iterations = info.newton_iterations;
        Ok(())
    });
    // SAFETY: `output` is NULL or a valid `tj_fit_output`; the closure above
    // has released its borrow.
    let (buf, capacity) = match unsafe { output.as_ref() } {
        Some(o) => (o.error_message, o.error_capacity),
        None => (ptr::null_mut(), 0),
    };
    // SAFETY: the caller passes NULL or `capacity` writable bytes.
    unsafe { finish(result, buf, capacity) }
}

fn null_output(field: &str) -> Error {
    Error::invalid(format!("{}: must not be NULL", field))
}

unsafe extern "C" fn imh_indices(
    a: *const f64,
    b: *const f64,
    a0: f64,
    m: u64,
    method: u32,
    n_threads: u64,
    out: *mut i32,
) -> TjStatus {
    status(&guarded(|| {
        if method > TJ_SCAN_PARALLEL {
            return Err(Error::new(
                TJ_E_UNSUPPORTED,
                "method: unknown scan method".to_string(),
            ));
        }
        if m > TJ_MAX_DRAWS {
            return Err(Error::invalid("m: exceeds TJ_MAX_DRAWS".to_string()));
        }
        let m = m as usize;
        // SAFETY: m is at most TJ_MAX_DRAWS, and the caller provides buffers
        // of m values when the pointers are non-NULL.
        let views = unsafe { (view(a, m), view(b, m), view_mut(out, m)) };
        let (a, b, out) = match views {
            (Some(a), Some(b), Some(out)) => (a, b, out),
            _ if m == 0 => (&[][..], &[][..], &mut [][..]),
            _ => {
                return Err(Error::invalid(
                    "a: a, b and out must not be NULL".to_string(),
                ))
            }
        };
        if a0.is_nan() || a.iter().chain(b).any(|v| v.is_nan()) {
            return Err(Error::invalid("a: weights must not be NaN".to_string()));
        }
        if a.iter().zip(b).any(|(at, bt)| at > bt) {
            return Err(Error::invalid(
                "a: every a[t] must be at most b[t]".to_string(),
            ));
        }
        imh::states(a, b, a0, method, n_threads, out)
    }))
}

/// Shared checks and slice for `uniforms` and `normals` (spec section 12.4).
///
/// # Safety
/// `out` is NULL or addresses `n` writable values.
unsafe fn stream_output<'a>(n: u64, out: *mut f64) -> Result<&'a mut [f64]> {
    if n > MAX_STREAM_VALUES {
        return Err(Error::invalid("n: exceeds 2^33 values".to_string()));
    }
    // SAFETY: n is at most 2^33 and the caller provides n writable values.
    match unsafe { view_mut(out, n as usize) } {
        Some(out) => Ok(out),
        None if n == 0 => Ok(&mut []),
        None => Err(Error::invalid("out: must not be NULL".to_string())),
    }
}

unsafe extern "C" fn uniforms(
    seed: u64,
    chain: u32,
    candidate: u32,
    purpose: u32,
    n: u64,
    out: *mut f64,
) -> TjStatus {
    status(&guarded(|| {
        // SAFETY: the caller provides n writable values or NULL.
        let out = unsafe { stream_output(n, out) }?;
        Stream::new(seed, chain, candidate, purpose).fill_uniforms(out);
        Ok(())
    }))
}

unsafe extern "C" fn normals(
    seed: u64,
    chain: u32,
    candidate: u32,
    purpose: u32,
    n: u64,
    out: *mut f64,
) -> TjStatus {
    status(&guarded(|| {
        // SAFETY: the caller provides n writable values or NULL.
        let out = unsafe { stream_output(n, out) }?;
        Stream::new(seed, chain, candidate, purpose).fill_normals(out);
        Ok(())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{TJ_E_INTERNAL, TJ_E_INVALID};

    #[test]
    fn panics_become_internal_errors() {
        let result = guarded(|| panic!("deliberate test panic"));
        assert_eq!(status(&result), TJ_E_INTERNAL);
        assert!(result.unwrap_err().message.starts_with("panic:"));
    }

    #[test]
    fn messages_are_truncated_and_terminated() {
        let err = || Err(Error::invalid("y[3]: bad".to_string()));
        let mut buf = [0x55 as c_char; 6];
        // SAFETY: buf has 6 writable bytes; the capacities passed never exceed that.
        unsafe {
            assert_eq!(finish(err(), buf.as_mut_ptr(), 6), TJ_E_INVALID);
            assert_eq!(buf.map(|c| c as u8), *b"y[3]:\0");
            assert_eq!(finish(err(), buf.as_mut_ptr(), 1), TJ_E_INVALID);
            assert_eq!(buf[0], 0);
            buf[0] = 0x55;
            assert_eq!(finish(Ok(()), buf.as_mut_ptr(), 6), TJ_OK);
            assert_eq!(buf[0], 0);
            assert_eq!(finish(err(), ptr::null_mut(), 0), TJ_E_INVALID);
        }
    }
}
