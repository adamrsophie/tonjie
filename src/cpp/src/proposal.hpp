// Defensive Student t mixture proposal: draws and log density (spec section 7).
#ifndef TONJIE_PROPOSAL_HPP
#define TONJIE_PROPOSAL_HPP

#include <cstddef>
#include <cstdint>

namespace tonjie {

/// logsumexp(x1, x2) of spec section 1; an argument equal to -inf returns the other.
double logsumexp(double x1, double x2);

/// The proposal q centered at the mode with scale matrix Q^{-1} = (L_c L_c^T)^{-1}. Borrows
/// `mode` and `chol`, which must outlive it.
class Proposal {
 public:
  Proposal(const double* mode, const double* chol, std::size_t p, uint64_t nu,
           double defensive_weight, double defensive_scale);

  /// Draws candidate `candidate` of chain `chain` into `beta` (length p) following the three
  /// steps of spec section 7; `scratch` has length p.
  void draw(uint64_t seed, uint32_t chain, uint32_t candidate, double* beta,
            double* scratch) const;

  /// log q(beta) in the constant convention of spec section 7, computed from the stored
  /// candidate; `scratch` has length p.
  double log_q(const double* beta, double* scratch) const;

 private:
  const double* mode_;
  const double* chol_;
  std::size_t p_;
  uint64_t nu_;
  double eps_;
  double scale_;
  double nu_real_;
  double half_dof_;         // (nu + p) / 2
  double defensive_nu_;     // c^2 * nu
  double p_log_scale_;      // p * log(c)
  double log_main_weight_;  // log1p(-eps)
  double log_def_weight_;   // log(eps)
};

}  // namespace tonjie

#endif  // TONJIE_PROPOSAL_HPP
