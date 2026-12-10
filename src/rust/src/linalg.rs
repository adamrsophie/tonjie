//! Dense Cholesky factorization and triangular solves (spec section 6).
//!
//! Matrices are `p` by `p`, column major, element `(i, k)` at `i + p*k`. The
//! spec rules out external linear algebra libraries, and the operation order
//! here is fixed, so results do not depend on the thread count.

use crate::error::{try_vec, Error, Result};

/// The lower triangular factor `L_c` of `a = L_c L_c^T`. Only the lower
/// triangle of `a` is read. Fails with `TJ_E_NUMERICAL` when a pivot
/// `a_jj - sum_{m<j} L_c[j,m]^2` is not finite or not positive. The strict
/// upper triangle of the result is zero.
pub fn cholesky(a: &[f64], p: usize) -> Result<Vec<f64>> {
    let mut l = try_vec(a.len(), 0.0)?;
    for j in 0..p {
        let mut pivot = a[j + p * j];
        for m in 0..j {
            pivot -= l[j + p * m] * l[j + p * m];
        }
        if !(pivot.is_finite() && pivot > 0.0) {
            return Err(Error::numerical(format!(
                "cholesky: pivot {} is {} (matrix not positive definite)",
                j, pivot
            )));
        }
        let diag = pivot.sqrt();
        l[j + p * j] = diag;
        for i in j + 1..p {
            let mut s = a[i + p * j];
            for m in 0..j {
                s -= l[i + p * m] * l[j + p * m];
            }
            l[i + p * j] = s / diag;
        }
    }
    Ok(l)
}

/// Solves `L_c y = b` in place by forward substitution.
pub fn solve_lower(l: &[f64], p: usize, b: &mut [f64]) {
    for j in 0..p {
        let mut s = b[j];
        for m in 0..j {
            s -= l[j + p * m] * b[m];
        }
        b[j] = s / l[j + p * j];
    }
}

/// Solves `L_c^T x = b` in place by back substitution. Column k of `L_c`
/// below the diagonal is row k of `L_c^T`, and it is contiguous in memory.
pub fn solve_lower_transpose(l: &[f64], p: usize, b: &mut [f64]) {
    for k in (0..p).rev() {
        let column = &l[p * k..p * (k + 1)];
        let mut s = b[k];
        for m in k + 1..p {
            s -= column[m] * b[m];
        }
        b[k] = s / column[k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::TJ_E_NUMERICAL;

    // A symmetric positive definite 3 by 3 matrix with an integer factor:
    // L = [[2, 0, 0], [1, 3, 0], [-1, 2, 4]] gives A = L L^T.
    const A: [f64; 9] = [4.0, 2.0, -2.0, 2.0, 10.0, 5.0, -2.0, 5.0, 21.0];
    const L: [f64; 9] = [2.0, 1.0, -1.0, 0.0, 3.0, 2.0, 0.0, 0.0, 4.0];

    #[test]
    fn cholesky_recovers_exact_factor() {
        assert_eq!(cholesky(&A, 3).unwrap(), L.to_vec());
    }

    #[test]
    fn triangular_solves_invert_the_factor() {
        // L y = b with y = (1, 2, 3): b = (2, 7, 15).
        let mut b = [2.0, 7.0, 15.0];
        solve_lower(&L, 3, &mut b);
        assert_eq!(b, [1.0, 2.0, 3.0]);
        // L^T x = b with x = (1, -1, 2): b = (2 - 1 - 2, -3 + 4, 8) = (-1, 1, 8).
        let mut b = [-1.0, 1.0, 8.0];
        solve_lower_transpose(&L, 3, &mut b);
        assert_eq!(b, [1.0, -1.0, 2.0]);
    }

    #[test]
    fn cholesky_rejects_indefinite_and_non_finite() {
        let indefinite = [1.0, 2.0, 2.0, 1.0];
        let err = cholesky(&indefinite, 2).unwrap_err();
        assert_eq!(err.status, TJ_E_NUMERICAL);
        assert!(err.message.starts_with("cholesky:"));
        assert!(cholesky(&[0.0], 1).is_err());
        assert!(cholesky(&[f64::NAN], 1).is_err());
        assert!(cholesky(&[f64::INFINITY], 1).is_err());
    }
}
