// Proposal draws and log density (spec section 7).
#include "proposal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "linalg.hpp"
#include "random.hpp"
#include "tonjie_abi.h"

namespace tonjie {

double logsumexp(double x1, double x2) {
  constexpr double kMinusInf = -std::numeric_limits<double>::infinity();
  if (x2 == kMinusInf) return x1;
  if (x1 == kMinusInf) return x2;
  const double m = std::max(x1, x2);
  return m + std::log1p(std::exp(std::min(x1, x2) - m));
}

Proposal::Proposal(const double* mode, const double* chol, std::size_t p, uint64_t nu,
                   double defensive_weight, double defensive_scale)
    : mode_(mode),
      chol_(chol),
      p_(p),
      nu_(nu),
      eps_(defensive_weight),
      scale_(defensive_scale),
      nu_real_(static_cast<double>(nu)),
      half_dof_((static_cast<double>(nu) + static_cast<double>(p)) / 2.0),
      defensive_nu_(defensive_scale * defensive_scale * static_cast<double>(nu)),
      p_log_scale_(static_cast<double>(p) * std::log(defensive_scale)),
      log_main_weight_(std::log1p(-defensive_weight)),
      log_def_weight_(std::log(defensive_weight)) {}

void Proposal::draw(uint64_t seed, uint32_t chain, uint32_t candidate, double* beta,
                    double* scratch) const {
  double s = 1.0;
  if (eps_ > 0.0) {
    const Stream component(seed, chain, candidate, TJ_PURPOSE_COMPONENT);
    if (component.uniform_pair(0)[0] < eps_) s = scale_;
  }

  NormalReader normals(Stream(seed, chain, candidate, TJ_PURPOSE_PROPOSAL));
  for (std::size_t k = 0; k < p_; ++k) scratch[k] = normals.next();
  double w = 0.0;
  for (uint64_t j = 0; j < nu_; ++j) {
    const double g = normals.next();
    w += g * g;
  }

  solve_lower_transpose(chol_, p_, scratch);
  const double factor = s * std::sqrt(nu_real_ / w);
  for (std::size_t k = 0; k < p_; ++k) beta[k] = mode_[k] + factor * scratch[k];
}

double Proposal::log_q(const double* beta, double* scratch) const {
  for (std::size_t k = 0; k < p_; ++k) scratch[k] = beta[k] - mode_[k];
  // delta2 = || L_c^T (beta - mode) ||^2; row k of L_c^T is column k of L_c.
  double delta2 = 0.0;
  for (std::size_t k = 0; k < p_; ++k) {
    const double* column = chol_ + p_ * k;
    double r = 0.0;
    for (std::size_t m = k; m < p_; ++m) r += column[m] * scratch[m];
    delta2 += r * r;
  }

  const double main = -half_dof_ * std::log1p(delta2 / nu_real_);
  if (eps_ == 0.0) return main;
  const double defensive = -p_log_scale_ - half_dof_ * std::log1p(delta2 / defensive_nu_);
  return logsumexp(log_main_weight_ + main, log_def_weight_ + defensive);
}

}  // namespace tonjie
