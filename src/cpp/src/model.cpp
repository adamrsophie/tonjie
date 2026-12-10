// Model validation and the log target (spec sections 3 to 5).
#include "model.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace tonjie {

namespace {

unsigned long long ull(uint64_t v) { return static_cast<unsigned long long>(v); }

bool valid_response(uint32_t family, double y) {
  switch (family) {
    case TJ_FAMILY_GAUSSIAN:
      return std::isfinite(y);
    case TJ_FAMILY_BERNOULLI:
      return y == 0.0 || y == 1.0;
    default:
      return std::isfinite(y) && y >= 0.0 && y == std::floor(y);
  }
}

const char* response_rule(uint32_t family) {
  switch (family) {
    case TJ_FAMILY_GAUSSIAN:
      return "Gaussian response must be finite";
    case TJ_FAMILY_BERNOULLI:
      return "Bernoulli response must be 0 or 1";
    default:
      return "Poisson response must be a finite nonnegative integer";
  }
}

}  // namespace

tj_status build_model(const tj_model* in, Model& out, Error& err) {
  if (in == nullptr) return set_error(err, TJ_E_INVALID, "model: must not be NULL");
  if (in->abi_version != TJ_ABI_VERSION) {
    return set_error(err, TJ_E_ABI, "abi_version: expected %u, got %u",
                     static_cast<unsigned>(TJ_ABI_VERSION), static_cast<unsigned>(in->abi_version));
  }
  if (in->spec_version != TJ_SPEC_VERSION) {
    return set_error(err, TJ_E_UNSUPPORTED, "spec_version: unsupported version %u",
                     static_cast<unsigned>(in->spec_version));
  }
  if (in->family > TJ_FAMILY_POISSON) {
    return set_error(err, TJ_E_UNSUPPORTED, "family: unknown family %u",
                     static_cast<unsigned>(in->family));
  }
  if (in->n_obs < 1) return set_error(err, TJ_E_INVALID, "n_obs: must be at least 1");
  if (in->n_coef < 1) return set_error(err, TJ_E_INVALID, "n_coef: must be at least 1");
  if (!product_at_most(in->n_obs, in->n_coef, kMaxElements)) {
    return set_error(err, TJ_E_INVALID, "n_obs: n_obs * n_coef is too large");
  }
  if (in->y == nullptr) return set_error(err, TJ_E_INVALID, "y: must not be NULL");
  if (in->x == nullptr) return set_error(err, TJ_E_INVALID, "x: must not be NULL");
  if (in->fixed_prior_sd == nullptr) {
    return set_error(err, TJ_E_INVALID, "fixed_prior_sd: must not be NULL");
  }
  if (in->n_smooth > 0) {
    if (in->smooth_start == nullptr) {
      return set_error(err, TJ_E_INVALID, "smooth_start: must not be NULL when n_smooth > 0");
    }
    if (in->smooth_rank == nullptr) {
      return set_error(err, TJ_E_INVALID, "smooth_rank: must not be NULL when n_smooth > 0");
    }
    if (in->lambda == nullptr) {
      return set_error(err, TJ_E_INVALID, "lambda: must not be NULL when n_smooth > 0");
    }
  }

  const uint64_t n = in->n_obs;
  const uint64_t p = in->n_coef;
  for (uint64_t i = 0; i < n; ++i) {
    if (!valid_response(in->family, in->y[i])) {
      return set_error(err, TJ_E_INVALID, "y[%llu]: %s", ull(i), response_rule(in->family));
    }
  }
  for (uint64_t i = 0; i < n * p; ++i) {
    if (!std::isfinite(in->x[i])) {
      return set_error(err, TJ_E_INVALID, "x[%llu]: must be finite", ull(i));
    }
  }
  if (in->offset != nullptr) {
    for (uint64_t i = 0; i < n; ++i) {
      if (!std::isfinite(in->offset[i])) {
        return set_error(err, TJ_E_INVALID, "offset[%llu]: must be finite", ull(i));
      }
    }
  }

  // A column's precision stays NaN until a smooth claims it; that marks overlaps and tells
  // the fixed effect pass which columns are unpenalized. Each accepted smooth claims at least
  // one new column, so smooth p fails at the latest and a huge n_smooth never makes the loop
  // read more than p + 1 entries of the smooth arrays.
  std::vector<double> precision(static_cast<std::size_t>(p),
                                std::numeric_limits<double>::quiet_NaN());
  for (uint64_t j = 0; j < in->n_smooth; ++j) {
    const uint64_t start = in->smooth_start[j];
    const uint64_t rank = in->smooth_rank[j];
    if (rank < 1) {
      return set_error(err, TJ_E_INVALID, "smooth_rank[%llu]: must be at least 1", ull(j));
    }
    if (start >= p) {
      return set_error(err, TJ_E_INVALID, "smooth_start[%llu]: must be less than n_coef", ull(j));
    }
    if (rank > p - start) {
      return set_error(err, TJ_E_INVALID, "smooth_rank[%llu]: range extends past n_coef",
                       ull(j));
    }
    const double lambda = in->lambda[j];
    if (!std::isfinite(lambda) || lambda <= 0.0) {
      return set_error(err, TJ_E_INVALID, "lambda[%llu]: must be finite and positive", ull(j));
    }
    for (uint64_t k = start; k < start + rank; ++k) {
      if (!std::isnan(precision[static_cast<std::size_t>(k)])) {
        return set_error(err, TJ_E_INVALID, "smooth_start[%llu]: penalized ranges overlap",
                         ull(j));
      }
      precision[static_cast<std::size_t>(k)] = lambda;
    }
  }
  for (uint64_t k = 0; k < p; ++k) {
    double& prec = precision[static_cast<std::size_t>(k)];
    if (!std::isnan(prec)) continue;
    const double sd = in->fixed_prior_sd[k];
    if (!std::isfinite(sd) || sd <= 0.0) {
      return set_error(err, TJ_E_INVALID, "fixed_prior_sd[%llu]: must be finite and positive",
                       ull(k));
    }
    prec = 1.0 / (sd * sd);
    // sd * sd can overflow to inf or underflow to 0 for extreme finite sd.
    if (!std::isfinite(prec) || prec <= 0.0) {
      return set_error(err, TJ_E_INVALID,
                       "fixed_prior_sd[%llu]: prior precision 1 / sd^2 must be finite and positive",
                       ull(k));
    }
  }
  if (in->family == TJ_FAMILY_GAUSSIAN && (!std::isfinite(in->sigma) || in->sigma <= 0.0)) {
    return set_error(err, TJ_E_INVALID, "sigma: must be finite and positive");
  }

  out.family = in->family;
  out.n = static_cast<std::size_t>(n);
  out.p = static_cast<std::size_t>(p);
  out.y = in->y;
  out.x = in->x;
  out.offset = in->offset;
  out.sigma = in->family == TJ_FAMILY_GAUSSIAN ? in->sigma : 0.0;
  out.precision = std::move(precision);
  return TJ_OK;
}

void linear_predictor(const Model& model, const double* beta, double* eta) {
  const std::size_t n = model.n;
  for (std::size_t i = 0; i < n; ++i) eta[i] = model.offset != nullptr ? model.offset[i] : 0.0;
  for (std::size_t k = 0; k < model.p; ++k) {
    const double* column = model.x + n * k;
    const double b = beta[k];
    for (std::size_t i = 0; i < n; ++i) eta[i] += column[i] * b;
  }
}

double log1pexp(double t) {
  return t > 0.0 ? t + std::log1p(std::exp(-t)) : std::log1p(std::exp(t));
}

double log_target(const Model& model, const double* beta, double* eta) {
  constexpr double kMinusInf = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < model.p; ++k) {
    if (!std::isfinite(beta[k])) return kMinusInf;
  }
  linear_predictor(model, beta, eta);

  double ell = 0.0;
  const double* y = model.y;
  switch (model.family) {
    case TJ_FAMILY_GAUSSIAN: {
      double squares = 0.0;
      for (std::size_t i = 0; i < model.n; ++i) {
        const double r = y[i] - eta[i];
        squares += r * r;
      }
      ell = -0.5 * squares / (model.sigma * model.sigma);
      break;
    }
    case TJ_FAMILY_BERNOULLI:
      for (std::size_t i = 0; i < model.n; ++i) ell += y[i] * eta[i] - log1pexp(eta[i]);
      break;
    default:
      for (std::size_t i = 0; i < model.n; ++i) ell += y[i] * eta[i] - std::exp(eta[i]);
      break;
  }

  double penalty = 0.0;
  for (std::size_t k = 0; k < model.p; ++k) penalty += model.precision[k] * beta[k] * beta[k];
  const double value = ell - 0.5 * penalty;
  return std::isnan(value) ? kMinusInf : value;
}

}  // namespace tonjie
