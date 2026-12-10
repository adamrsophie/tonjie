// Sampler level tests: bit identical fits across thread counts and scan methods (spec section
// 11), and posterior accuracy of IMH and importance sampling on the Gaussian fixture, whose
// posterior is known exactly.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "fixture.hpp"
#include "harness.hpp"
#include "suites.hpp"
#include "tonjie_abi.h"

namespace tjtest {

namespace {

const tj_engine& engine() { return *tj_engine_cpp(); }

template <class T>
bool bitwise_equal(const std::vector<T>& u, const std::vector<T>& v) {
  return u.size() == v.size() && std::memcmp(u.data(), v.data(), u.size() * sizeof(T)) == 0;
}

void test_determinism() {
  const uint64_t n_chains = 3, n_draws = 400;
  for (const char* name : {"gaussian_ps", "bernoulli_ps", "poisson_offset"}) {
    const ModelData data = model_from_fixture(Fixture::load(name));
    const uint64_t p = data.model.n_coef;
    for (double eps : {0.0, 0.1}) {
      tj_sampler_config config = default_config(n_chains, n_draws, 1);
      config.defensive_weight = eps;
      FitBuffers base(n_chains, n_draws, p);
      TJT_CHECK_MSG(engine().fit(&data.model, &config, &base.output) == TJ_OK, base.message);

      for (uint64_t threads : {uint64_t{1}, uint64_t{2}, uint64_t{5}}) {
        for (uint32_t method : {uint32_t{TJ_SCAN_SERIAL}, uint32_t{TJ_SCAN_PARALLEL}}) {
          config.n_threads = threads;
          config.scan_method = method;
          FitBuffers run(n_chains, n_draws, p);
          TJT_CHECK_MSG(engine().fit(&data.model, &config, &run.output) == TJ_OK, run.message);
          const bool same =
              bitwise_equal(run.candidates, base.candidates) &&
              bitwise_equal(run.log_target, base.log_target) &&
              bitwise_equal(run.log_q, base.log_q) && bitwise_equal(run.mode, base.mode) &&
              bitwise_equal(run.state, base.state) &&
              bitwise_equal(run.n_accepted, base.n_accepted) &&
              run.output.newton_iterations == base.output.newton_iterations;
          TJT_CHECK_MSG(same, std::string(name) + " threads " + std::to_string(threads) +
                                  " method " + std::to_string(method));
        }
      }
    }
  }
}

void test_gaussian_posterior() {
  const Fixture fixture = Fixture::load("gaussian_ps");
  const ModelData data = model_from_fixture(fixture);
  const std::size_t p = static_cast<std::size_t>(data.model.n_coef);
  const std::vector<double>& post_mean = fixture.get("post_mean");
  const std::vector<double>& post_cov = fixture.get("post_cov");

  const std::size_t n_chains = 4, n_draws = 20000, batch = 500;
  tj_sampler_config config = default_config(n_chains, n_draws, 8);
  config.seed = 20261209;
  config.scan_method = TJ_SCAN_PARALLEL;
  FitBuffers out(n_chains, n_draws, p);
  const auto start = std::chrono::steady_clock::now();
  const tj_status status = engine().fit(&data.model, &config, &out.output);
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  TJT_CHECK_MSG(status == TJ_OK, out.message);
  if (status != TJ_OK) return;

  const std::size_t points = n_draws + 1;
  const auto draw = [&](std::size_t ch, std::size_t t) {
    const std::size_t s = static_cast<std::size_t>(out.state[ch * n_draws + t]);
    return out.candidates.data() + (ch * points + s) * p;
  };

  // IMH mean with a batch means Monte Carlo standard error, and the pooled covariance.
  const std::size_t n_batches = n_chains * (n_draws / batch);
  const double total = static_cast<double>(n_chains * n_draws);
  std::vector<double> mean(p, 0.0), cov(p * p, 0.0), batch_sq(p, 0.0);
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t t = 0; t < n_draws; ++t) {
      for (std::size_t k = 0; k < p; ++k) mean[k] += draw(ch, t)[k] / total;
    }
  }
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t start_t = 0; start_t < n_draws; start_t += batch) {
      std::vector<double> batch_mean(p, 0.0);
      for (std::size_t t = start_t; t < start_t + batch; ++t) {
        const double* beta = draw(ch, t);
        for (std::size_t k = 0; k < p; ++k) {
          batch_mean[k] += beta[k] / static_cast<double>(batch);
          for (std::size_t j = 0; j < p; ++j) {
            cov[j + p * k] += (beta[j] - mean[j]) * (beta[k] - mean[k]) / (total - 1.0);
          }
        }
      }
      for (std::size_t k = 0; k < p; ++k) {
        batch_sq[k] += (batch_mean[k] - mean[k]) * (batch_mean[k] - mean[k]);
      }
    }
  }

  // Self normalized importance sampling over every candidate.
  double max_log_w = -std::numeric_limits<double>::infinity();
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t i = 1; i < points; ++i) {
      const std::size_t row = ch * points + i;
      max_log_w = std::max(max_log_w, out.log_target[row] - out.log_q[row]);
    }
  }
  double w_sum = 0.0;
  std::vector<double> is_mean(p, 0.0);
  std::vector<double> weights(n_chains * n_draws);
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t i = 1; i < points; ++i) {
      const std::size_t row = ch * points + i;
      const double w = std::exp(out.log_target[row] - out.log_q[row] - max_log_w);
      weights[ch * n_draws + i - 1] = w;
      w_sum += w;
      for (std::size_t k = 0; k < p; ++k) is_mean[k] += w * out.candidates[row * p + k];
    }
  }
  for (double& v : is_mean) v /= w_sum;
  std::vector<double> is_var(p, 0.0);
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t i = 1; i < points; ++i) {
      const double w = weights[ch * n_draws + i - 1] / w_sum;
      const double* beta = out.candidates.data() + (ch * points + i) * p;
      for (std::size_t k = 0; k < p; ++k) {
        is_var[k] += w * w * (beta[k] - is_mean[k]) * (beta[k] - is_mean[k]);
      }
    }
  }

  double worst_imh = 0.0, worst_is = 0.0, worst_cov = 0.0;
  for (std::size_t k = 0; k < p; ++k) {
    const double batches = static_cast<double>(n_batches);
    const double imh_se = std::sqrt(batch_sq[k] / (batches - 1.0) / batches);
    const double imh_z = std::fabs(mean[k] - post_mean[k]) / imh_se;
    const double is_z = std::fabs(is_mean[k] - post_mean[k]) / std::sqrt(is_var[k]);
    worst_imh = std::max(worst_imh, imh_z);
    worst_is = std::max(worst_is, is_z);
    TJT_CHECK_MSG(imh_z <= 5.0, "IMH coefficient " + std::to_string(k) + " z " + show(imh_z));
    TJT_CHECK_MSG(is_z <= 5.0, "IS coefficient " + std::to_string(k) + " z " + show(is_z));
    for (std::size_t j = 0; j < p; ++j) {
      const double scale = std::sqrt(post_cov[j + p * j] * post_cov[k + p * k]);
      worst_cov = std::max(worst_cov, std::fabs(cov[j + p * k] - post_cov[j + p * k]) / scale);
    }
  }
  TJT_CHECK_MSG(worst_cov <= 0.05, "covariance deviation " + show(worst_cov));

  uint64_t accepted = 0;
  for (uint64_t a : out.n_accepted) accepted += a;
  std::printf(
      "gaussian_ps posterior: fit wall %.3f s (4 x 20000, 8 threads), acceptance %.3f, "
      "max |z| IMH %.2f, IS %.2f, max standardized covariance error %.4f\n",
      wall, static_cast<double>(accepted) / total, worst_imh, worst_is, worst_cov);
}

}  // namespace

void run_sampler_tests() {
  test_determinism();
  test_gaussian_posterior();
}

}  // namespace tjtest
