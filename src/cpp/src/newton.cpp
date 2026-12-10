// Newton mode search with step halving far from the mode (spec section 6).
#include "newton.hpp"

#include <cmath>
#include <utility>

#include "linalg.hpp"

namespace tonjie {

namespace {

// Below this decrement full steps are taken: comparing L there would compare differences
// under its rounding error and could stall the loop (spec section 6).
constexpr double kHalvingThreshold = 1e-8;
constexpr int kMaxHalvings = 30;

bool all_finite(const std::vector<double>& v) {
  for (double value : v) {
    if (!std::isfinite(value)) return false;
  }
  return true;
}

// Fills the score terms d and curvature weights W of spec section 6 from eta.
void score_terms(const Model& model, const std::vector<double>& eta, std::vector<double>& d,
                 std::vector<double>& w) {
  const double variance = model.sigma * model.sigma;
  for (std::size_t i = 0; i < model.n; ++i) {
    switch (model.family) {
      case TJ_FAMILY_GAUSSIAN:
        d[i] = (model.y[i] - eta[i]) / variance;
        w[i] = 1.0 / variance;
        break;
      case TJ_FAMILY_BERNOULLI: {
        const double mu = 1.0 / (1.0 + std::exp(-eta[i]));
        d[i] = model.y[i] - mu;
        w[i] = mu * (1.0 - mu);
        break;
      }
      default: {
        const double mu = std::exp(eta[i]);
        d[i] = model.y[i] - mu;
        w[i] = mu;
        break;
      }
    }
  }
}

}  // namespace

tj_status find_mode(const Model& model, uint64_t max_iter, double tol, Mode& out, Error& err) {
  const std::size_t n = model.n;
  const std::size_t p = model.p;
  std::vector<double> beta(p, 0.0), trial(p), gradient(p), delta(p);
  std::vector<double> eta(n), d(n), w(n), weighted(n);
  std::vector<double> hessian(p * p, 0.0), chol(p * p, 0.0);

  for (uint64_t it = 0;; ++it) {
    linear_predictor(model, beta.data(), eta.data());
    score_terms(model, eta, d, w);

    // g = X^T d - P beta and the lower triangle of H = X^T diag(W) X + P.
    for (std::size_t k = 0; k < p; ++k) {
      const double* xk = model.x + n * k;
      double s = 0.0;
      for (std::size_t i = 0; i < n; ++i) s += xk[i] * d[i];
      gradient[k] = s - model.precision[k] * beta[k];
      for (std::size_t i = 0; i < n; ++i) weighted[i] = w[i] * xk[i];
      for (std::size_t j = k; j < p; ++j) {
        const double* xj = model.x + n * j;
        double h = 0.0;
        for (std::size_t i = 0; i < n; ++i) h += xj[i] * weighted[i];
        hessian[j + p * k] = h;
      }
      hessian[k + p * k] += model.precision[k];
    }

    if (!cholesky(hessian.data(), p, chol.data())) {
      return set_error(err, TJ_E_NUMERICAL,
                       "cholesky: negative Hessian is not positive definite at iteration %llu",
                       static_cast<unsigned long long>(it));
    }
    delta = gradient;
    solve_lower(chol.data(), p, delta.data());
    solve_lower_transpose(chol.data(), p, delta.data());
    double g_delta = 0.0;
    for (std::size_t k = 0; k < p; ++k) g_delta += gradient[k] * delta[k];
    const double decrement = 0.5 * g_delta;

    bool finite = std::isfinite(decrement) && all_finite(gradient) && all_finite(delta);
    for (std::size_t k = 0; finite && k < p; ++k) {
      for (std::size_t j = k; j < p; ++j) finite = finite && std::isfinite(hessian[j + p * k]);
    }
    if (!finite) {
      return set_error(err, TJ_E_NUMERICAL, "newton: non-finite gradient, Hessian, or step");
    }

    if (decrement <= tol) {
      out.beta = std::move(beta);
      out.chol = std::move(chol);
      out.iterations = it;
      return TJ_OK;
    }
    if (it == max_iter) {
      return set_error(err, TJ_E_NUMERICAL, "newton: no convergence after %llu iterations",
                       static_cast<unsigned long long>(max_iter));
    }

    if (decrement > kHalvingThreshold) {
      const double current = log_target(model, beta.data(), eta.data());
      for (int halvings = 0; halvings < kMaxHalvings; ++halvings) {
        for (std::size_t k = 0; k < p; ++k) trial[k] = beta[k] + delta[k];
        if (!(log_target(model, trial.data(), eta.data()) < current)) break;
        for (double& step : delta) step /= 2.0;
      }
    }
    // The step is taken even if 30 halvings did not help.
    for (std::size_t k = 0; k < p; ++k) beta[k] = beta[k] + delta[k];
  }
}

}  // namespace tonjie
