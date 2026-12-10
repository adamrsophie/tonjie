// Fit driver: four passes over (chain, candidate) pairs (spec sections 6 to 12).
#include "fit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "model.hpp"
#include "newton.hpp"
#include "proposal.hpp"
#include "random.hpp"
#include "scan.hpp"
#include "threads.hpp"

namespace tonjie {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t kMaxChains = 0xffffffffu;
constexpr uint64_t kMaxStreamWords = uint64_t{1} << 32;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Configuration and output checks of spec section 3, run after the model checks.
tj_status check_config(const tj_sampler_config* config, const tj_fit_output* output, uint64_t p,
                       Error& err) {
  if (config == nullptr) return set_error(err, TJ_E_INVALID, "config: must not be NULL");
  if (output == nullptr) return set_error(err, TJ_E_INVALID, "output: must not be NULL");
  if (config->abi_version != TJ_ABI_VERSION) {
    return set_error(err, TJ_E_ABI, "abi_version: expected %u, got %u",
                     static_cast<unsigned>(TJ_ABI_VERSION),
                     static_cast<unsigned>(config->abi_version));
  }
  if (config->scan_method != TJ_SCAN_SERIAL && config->scan_method != TJ_SCAN_PARALLEL) {
    return set_error(err, TJ_E_UNSUPPORTED, "scan_method: unknown method %u",
                     static_cast<unsigned>(config->scan_method));
  }
  if (config->n_chains < 1 || config->n_chains > kMaxChains) {
    return set_error(err, TJ_E_INVALID, "n_chains: must be between 1 and 2^32 - 1");
  }
  if (config->n_draws < 1 || config->n_draws > TJ_MAX_DRAWS) {
    return set_error(err, TJ_E_INVALID, "n_draws: must be between 1 and TJ_MAX_DRAWS");
  }
  const uint64_t points = config->n_draws + 1;
  if (!product_at_most(config->n_chains, points, kMaxElements) ||
      !product_at_most(config->n_chains * points, p, kMaxElements)) {
    return set_error(err, TJ_E_INVALID, "n_chains: n_chains * (n_draws + 1) * n_coef is too large");
  }
  if (config->nu < 1) return set_error(err, TJ_E_INVALID, "nu: must be at least 1");
  if (p > kMaxStreamWords || config->nu > kMaxStreamWords - p) {
    return set_error(err, TJ_E_INVALID, "nu: n_coef + nu must be at most 2^32");
  }
  const double eps = config->defensive_weight;
  if (!std::isfinite(eps) || eps < 0.0 || eps >= 1.0) {
    return set_error(err, TJ_E_INVALID, "defensive_weight: must be finite and in [0, 1)");
  }
  const double c = config->defensive_scale;
  if (!std::isfinite(c) || c < 1.0) {
    return set_error(err, TJ_E_INVALID, "defensive_scale: must be finite and at least 1");
  }
  if (config->max_newton_iter < 1) {
    return set_error(err, TJ_E_INVALID, "max_newton_iter: must be at least 1");
  }
  if (!std::isfinite(config->newton_tol) || config->newton_tol <= 0.0) {
    return set_error(err, TJ_E_INVALID, "newton_tol: must be finite and positive");
  }
  const struct {
    const void* pointer;
    const char* name;
  } buffers[] = {{output->candidates, "candidates"}, {output->log_target, "log_target"},
                 {output->log_q, "log_q"},           {output->state, "state"},
                 {output->mode, "mode"},             {output->n_accepted, "n_accepted"}};
  for (const auto& buffer : buffers) {
    if (buffer.pointer == nullptr) {
      return set_error(err, TJ_E_INVALID, "%s: must not be NULL", buffer.name);
    }
  }
  if (output->error_capacity > 0 && output->error_message == nullptr) {
    return set_error(err, TJ_E_INVALID, "error_message: must not be NULL when error_capacity > 0");
  }
  return TJ_OK;
}

}  // namespace

tj_status fit(const tj_model* model_in, const tj_sampler_config* config, tj_fit_output* output,
              Error& err) {
  Model model;
  tj_status status = build_model(model_in, model, err);
  if (status != TJ_OK) return status;
  status = check_config(config, output, model.p, err);
  if (status != TJ_OK) return status;

  const std::size_t p = model.p;
  const std::size_t n_chains = static_cast<std::size_t>(config->n_chains);
  const std::size_t n_draws = static_cast<std::size_t>(config->n_draws);
  const std::size_t points = n_draws + 1;
  const uint64_t seed = config->seed;
  const uint64_t n_threads = config->n_threads;
  for (double& seconds : output->timing) seconds = 0.0;
  output->newton_iterations = 0;

  // Reference pass: Newton mode, Cholesky, and point 0 of every chain.
  Clock::time_point start = Clock::now();
  Mode mode;
  status = find_mode(model, config->max_newton_iter, config->newton_tol, mode, err);
  if (status != TJ_OK) return status;
  const Proposal proposal(mode.beta.data(), mode.chol.data(), p, config->nu,
                          config->defensive_weight, config->defensive_scale);
  std::vector<double> scratch(model.n > p ? model.n : p);
  const double target0 = log_target(model, mode.beta.data(), scratch.data());
  const double q0 = proposal.log_q(mode.beta.data(), scratch.data());
  const double a0 = target0 - q0;
  if (!std::isfinite(a0)) {
    return set_error(err, TJ_E_NUMERICAL, "initial_weight: L(mode) - log q(mode) is not finite");
  }
  for (std::size_t k = 0; k < p; ++k) output->mode[k] = mode.beta[k];
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    const std::size_t row = ch * points;
    for (std::size_t k = 0; k < p; ++k) output->candidates[row * p + k] = mode.beta[k];
    output->log_target[row] = target0;
    output->log_q[row] = q0;
  }
  output->newton_iterations = mode.iterations;
  output->timing[TJ_TIMING_REFERENCE] = seconds_since(start);

  // Pairs (chain, candidate) are numbered q = ch * M + (i - 1); each is computed on one
  // thread in a fixed order, so results do not depend on n_threads (spec section 11).
  const std::size_t n_pairs = n_chains * n_draws;
  const auto pair_row = [&](std::size_t q) { return (q / n_draws) * points + q % n_draws + 1; };

  start = Clock::now();
  status = parallel_for(
      n_pairs, n_threads,
      [&](std::size_t first, std::size_t last) {
        std::vector<double> work(p);
        for (std::size_t q = first; q < last; ++q) {
          const std::size_t row = pair_row(q);
          double* beta = output->candidates + row * p;
          proposal.draw(seed, static_cast<uint32_t>(q / n_draws),
                        static_cast<uint32_t>(q % n_draws + 1), beta, work.data());
          output->log_q[row] = proposal.log_q(beta, work.data());
        }
      },
      err);
  if (status != TJ_OK) return status;
  output->timing[TJ_TIMING_PROPOSAL] = seconds_since(start);

  start = Clock::now();
  status = parallel_for(
      n_pairs, n_threads,
      [&](std::size_t first, std::size_t last) {
        std::vector<double> eta(model.n);
        for (std::size_t q = first; q < last; ++q) {
          const std::size_t row = pair_row(q);
          output->log_target[row] = log_target(model, output->candidates + row * p, eta.data());
        }
      },
      err);
  if (status != TJ_OK) return status;
  output->timing[TJ_TIMING_TARGET] = seconds_since(start);

  // Accept pass, one chain at a time so the weight buffers hold M values.
  start = Clock::now();
  constexpr double kMinusInf = -std::numeric_limits<double>::infinity();
  std::vector<double> a(n_draws), b(n_draws);
  const std::size_t chunks =
      n_threads == 0 ? 1 : static_cast<std::size_t>(std::min<uint64_t>(n_threads, n_draws));
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    status = parallel_for(
        n_draws, n_threads,
        [&](std::size_t first, std::size_t last) {
          for (std::size_t j = first; j < last; ++j) {
            const std::size_t row = ch * points + j + 1;
            const double target = output->log_target[row];
            double weight = target - output->log_q[row];
            if (target == kMinusInf || std::isnan(weight)) weight = kMinusInf;
            const Stream accept(seed, static_cast<uint32_t>(ch), static_cast<uint32_t>(j + 1),
                                TJ_PURPOSE_ACCEPT);
            a[j] = weight;
            b[j] = weight - std::log(accept.uniform_pair(0)[0]);
          }
        },
        err);
    if (status != TJ_OK) return status;

    int32_t* states = output->state + ch * n_draws;
    if (config->scan_method == TJ_SCAN_SERIAL) {
      imh_serial(a.data(), b.data(), a0, n_draws, states);
    } else {
      status = imh_chunked(a.data(), b.data(), a0, n_draws, chunks, n_threads, states, err);
      if (status != TJ_OK) return status;
    }
    uint64_t accepted = 0;
    for (std::size_t j = 0; j < n_draws; ++j) {
      if (states[j] == static_cast<int32_t>(j + 1)) ++accepted;
    }
    output->n_accepted[ch] = accepted;
  }
  output->timing[TJ_TIMING_ACCEPT] = seconds_since(start);
  return TJ_OK;
}

}  // namespace tonjie
