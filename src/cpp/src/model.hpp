// Validated model, prior precision, and log target (spec sections 2 to 5).
#ifndef TONJIE_MODEL_HPP
#define TONJIE_MODEL_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "status.hpp"
#include "tonjie_abi.h"

namespace tonjie {

/// Largest element count of any buffer the spec allows (SIZE_MAX / 8, spec section 3).
constexpr uint64_t kMaxElements = static_cast<uint64_t>(SIZE_MAX / 8);

/// True if a * b, computed without overflow, is at most `limit`.
inline bool product_at_most(uint64_t a, uint64_t b, uint64_t limit) {
  return a == 0 || b <= limit / a;
}

/// A model that passed validation. It borrows the caller's arrays and owns the diagonal
/// prior precision P of spec section 4.
struct Model {
  uint32_t family = 0;
  std::size_t n = 0;
  std::size_t p = 0;
  const double* y = nullptr;
  const double* x = nullptr;
  const double* offset = nullptr;  // NULL means zero
  double sigma = 0.0;              // read only for the Gaussian family
  std::vector<double> precision;   // P_kk, length p
};

/// Runs the model checks of spec section 3 in order and, on success, fills `out`.
tj_status build_model(const tj_model* in, Model& out, Error& err);

/// eta = offset + X beta, accumulated column by column; `eta` has length n.
void linear_predictor(const Model& model, const double* beta, double* eta);

/// L(beta) of spec section 5 with its non-finite rules; `eta` is scratch of length n.
double log_target(const Model& model, const double* beta, double* eta);

/// log(1 + exp(t)) in the two branch form of spec section 5.
double log1pexp(double t);

}  // namespace tonjie

#endif  // TONJIE_MODEL_HPP
