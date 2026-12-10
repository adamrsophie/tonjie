//! Engine errors: a status code of spec section 13 and its one line message.

use crate::abi::{TJ_E_INTERNAL, TJ_E_INVALID, TJ_E_NUMERICAL};

/// A failed engine call. `message` starts with the offending field or the
/// failing stage, then a colon and a plain description (spec section 13).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// One of the `TJ_E_*` status codes.
    pub status: u32,
    /// ASCII text without a trailing newline.
    pub message: String,
}

impl Error {
    /// An error with an explicit status.
    pub fn new(status: u32, message: String) -> Self {
        Error { status, message }
    }

    /// A validation failure (`TJ_E_INVALID`).
    pub fn invalid(message: String) -> Self {
        Error::new(TJ_E_INVALID, message)
    }

    /// A numerical failure (`TJ_E_NUMERICAL`).
    pub fn numerical(message: String) -> Self {
        Error::new(TJ_E_NUMERICAL, message)
    }

    /// An internal failure (`TJ_E_INTERNAL`).
    pub fn internal(message: String) -> Self {
        Error::new(TJ_E_INTERNAL, message)
    }
}

/// Engine result type.
pub type Result<T> = std::result::Result<T, Error>;

/// A vector of `len` copies of `value`, reporting allocation failure as an
/// error. Plain `vec!` aborts the process when allocation fails, and every
/// buffer sized by caller data can be arbitrarily large.
pub fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::internal(format!("alloc: cannot allocate {} elements", len)))?;
    v.resize(len, value);
    Ok(v)
}

/// `a * b`, or an allocation error when the product overflows `usize`.
pub fn checked_len(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| {
        Error::internal(format!(
            "alloc: buffer of {} by {} elements overflows",
            a, b
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_allocations_fail_without_aborting() {
        let err = try_vec(usize::MAX / 4, 0.0f64).unwrap_err();
        assert_eq!(err.status, TJ_E_INTERNAL);
        assert!(err.message.starts_with("alloc:"));
        assert_eq!(
            checked_len(usize::MAX, 2).unwrap_err().status,
            TJ_E_INTERNAL
        );
        assert_eq!(try_vec(3, 1u8).unwrap(), vec![1, 1, 1]);
    }
}
