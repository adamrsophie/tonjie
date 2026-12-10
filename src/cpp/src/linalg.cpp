// Dense Cholesky and triangular solves; no external linear algebra (spec section 6).
#include "linalg.hpp"

#include <cmath>

namespace tonjie {

bool cholesky(const double* a, std::size_t p, double* l) {
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t i = 0; i < j; ++i) l[i + p * j] = 0.0;
    double pivot = a[j + p * j];
    for (std::size_t m = 0; m < j; ++m) pivot -= l[j + p * m] * l[j + p * m];
    if (!std::isfinite(pivot) || pivot <= 0.0) return false;
    const double diagonal = std::sqrt(pivot);
    l[j + p * j] = diagonal;
    for (std::size_t i = j + 1; i < p; ++i) {
      double s = a[i + p * j];
      for (std::size_t m = 0; m < j; ++m) s -= l[i + p * m] * l[j + p * m];
      l[i + p * j] = s / diagonal;
    }
  }
  return true;
}

void solve_lower(const double* l, std::size_t p, double* x) {
  for (std::size_t i = 0; i < p; ++i) {
    double s = x[i];
    for (std::size_t m = 0; m < i; ++m) s -= l[i + p * m] * x[m];
    x[i] = s / l[i + p * i];
  }
}

void solve_lower_transpose(const double* l, std::size_t p, double* x) {
  for (std::size_t i = p; i-- > 0;) {
    double s = x[i];
    // Row i of L^T is column i of L, which is contiguous.
    for (std::size_t m = i + 1; m < p; ++m) s -= l[m + p * i] * x[m];
    x[i] = s / l[i + p * i];
  }
}

}  // namespace tonjie
