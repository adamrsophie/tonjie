// Newton search for the posterior mode and its Cholesky factor (spec section 6).
#ifndef TONJIE_NEWTON_HPP
#define TONJIE_NEWTON_HPP

#include <cstdint>
#include <vector>

#include "model.hpp"
#include "status.hpp"

namespace tonjie {

/// The reference point: beta_hat, the lower Cholesky factor L_c of Q = H(beta_hat) (p by p,
/// column major), and the number of Newton steps taken.
struct Mode {
  std::vector<double> beta;
  std::vector<double> chol;
  uint64_t iterations = 0;
};

/// Runs the normative Newton loop of spec section 6, single threaded in a fixed order.
/// Fails with TJ_E_NUMERICAL on a Cholesky failure, non-finite quantities, or no
/// convergence within `max_iter` steps.
tj_status find_mode(const Model& model, uint64_t max_iter, double tol, Mode& out, Error& err);

}  // namespace tonjie

#endif  // TONJIE_NEWTON_HPP
