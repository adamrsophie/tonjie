// Dense Cholesky factorization and triangular solves (spec section 6). Matrices are p by p,
// column major; only the lower triangle of a symmetric input is read.
#ifndef TONJIE_LINALG_HPP
#define TONJIE_LINALG_HPP

#include <cstddef>

namespace tonjie {

/// Writes the lower Cholesky factor of `a` into `l` (upper triangle set to zero). Returns
/// false if a pivot is not finite or not positive, the failure rule of spec section 6.
bool cholesky(const double* a, std::size_t p, double* l);

/// Solves L x = b in place by forward substitution; `x` holds b on entry.
void solve_lower(const double* l, std::size_t p, double* x);

/// Solves L^T x = b in place by back substitution; `x` holds b on entry.
void solve_lower_transpose(const double* l, std::size_t p, double* x);

}  // namespace tonjie

#endif  // TONJIE_LINALG_HPP
