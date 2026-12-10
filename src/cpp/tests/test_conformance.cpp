// Conformance fixtures through the exported C ABI with the tolerances of spec 14.5.
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "fixture.hpp"
#include "harness.hpp"
#include "random.hpp"
#include "suites.hpp"
#include "tonjie_abi.h"

namespace tjtest {

namespace {

const tj_engine& engine() { return *tj_engine_cpp(); }

uint32_t word(double v) { return static_cast<uint32_t>(v); }

void test_philox_fixture() {
  const Fixture f = Fixture::load("philox_kat");
  const std::size_t n_kat = f.size("n_kat");
  const std::vector<double>& ctr = f.get("kat_ctr");
  const std::vector<double>& key = f.get("kat_key");
  const std::vector<double>& out = f.get("kat_out");
  const std::vector<double>& uniform = f.get("kat_uniform");
  for (std::size_t v = 0; v < n_kat; ++v) {
    const tonjie::PhiloxBlock x = tonjie::philox4x32_10(
        {word(ctr[4 * v]), word(ctr[4 * v + 1]), word(ctr[4 * v + 2]), word(ctr[4 * v + 3])},
        {word(key[2 * v]), word(key[2 * v + 1])});
    for (std::size_t i = 0; i < 4; ++i) TJT_CHECK(x[i] == word(out[4 * v + i]));
    TJT_CHECK(tonjie::words_to_uniform(x[0], x[1]) == uniform[2 * v]);
    TJT_CHECK(tonjie::words_to_uniform(x[2], x[3]) == uniform[2 * v + 1]);
  }

  const std::size_t n_streams = f.size("n_streams");
  const std::vector<double>& uniforms = f.get("stream_uniforms");
  const std::vector<double>& normals = f.get("stream_normals");
  std::size_t offset = 0;
  for (std::size_t s = 0; s < n_streams; ++s) {
    const uint64_t seed = (static_cast<uint64_t>(f.get("stream_seed_hi")[s]) << 32) |
                          static_cast<uint64_t>(f.get("stream_seed_lo")[s]);
    const uint32_t chain = word(f.get("stream_chain")[s]);
    const uint32_t candidate = word(f.get("stream_candidate")[s]);
    const uint32_t purpose = word(f.get("stream_purpose")[s]);
    const std::size_t n = static_cast<std::size_t>(f.get("stream_n")[s]);
    std::vector<double> u(n), z(n);
    TJT_CHECK(engine().uniforms(seed, chain, candidate, purpose, n, u.data()) == TJ_OK);
    TJT_CHECK(engine().normals(seed, chain, candidate, purpose, n, z.data()) == TJ_OK);
    for (std::size_t i = 0; i < n; ++i) {
      TJT_CHECK_MSG(u[i] == uniforms[offset + i], "stream " + std::to_string(s));
      TJT_CHECK_MSG(std::fabs(z[i] - normals[offset + i]) <= 1e-12, "stream " + std::to_string(s));
    }
    offset += n;
  }
}

void check_model_fixture(const char* name) {
  const Fixture f = Fixture::load(name);
  const ModelData data = model_from_fixture(f);
  const std::size_t p = static_cast<std::size_t>(data.model.n_coef);
  const std::size_t n_points = f.size("n_points");
  const std::vector<double>& theta = f.get("theta");
  const std::vector<double>& expected = f.get("log_target");

  std::vector<double> values(n_points);
  char message[128];
  TJT_CHECK(engine().log_target(&data.model, theta.data(), n_points, values.data(), message,
                                sizeof message) == TJ_OK);
  for (std::size_t j = 0; j < n_points; ++j) {
    const double want = expected[j];
    const bool ok = std::isinf(want)
                        ? values[j] == want
                        : std::fabs(values[j] - want) <= 1e-10 * std::fmax(1.0, std::fabs(want));
    TJT_CHECK_MSG(ok, std::string(name) + " point " + std::to_string(j) + ": " +
                          show(values[j]) + " vs " + show(want));
  }

  const uint64_t n_chains = 2, n_draws = 200;
  FitBuffers buffers(n_chains, n_draws, p);
  tj_sampler_config config = default_config(n_chains, n_draws, 4);
  config.scan_method = TJ_SCAN_PARALLEL;
  TJT_CHECK_MSG(engine().fit(&data.model, &config, &buffers.output) == TJ_OK, buffers.message);

  // 0.5 (m - m*)^T Q* (m - m*) <= 1e-9 (spec 14.5).
  const std::vector<double>& mode = f.get("mode");
  const std::vector<double>& q = f.get("neg_hessian");
  double quad = 0.0;
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t k = 0; k < p; ++k) {
      quad += (buffers.mode[j] - mode[j]) * q[j + p * k] * (buffers.mode[k] - mode[k]);
    }
  }
  TJT_CHECK_MSG(0.5 * quad <= 1e-9, std::string(name) + " mode criterion " + show(0.5 * quad));
  if (data.model.family == TJ_FAMILY_GAUSSIAN) {
    TJT_CHECK_EQ(buffers.output.newton_iterations, uint64_t{1});
  }

  // Point 0 of every chain is the mode, and the output layout is consistent.
  const std::size_t points = n_draws + 1;
  for (std::size_t ch = 0; ch < n_chains; ++ch) {
    for (std::size_t k = 0; k < p; ++k) {
      TJT_CHECK(buffers.candidates[ch * points * p + k] == buffers.mode[k]);
    }
    uint64_t accepted = 0;
    bool in_range = true;
    for (std::size_t t = 1; t <= n_draws; ++t) {
      const int32_t s = buffers.state[ch * n_draws + t - 1];
      in_range = in_range && s >= 0 && static_cast<std::size_t>(s) <= t;
      if (static_cast<std::size_t>(s) == t) ++accepted;
    }
    TJT_CHECK(in_range);
    TJT_CHECK(accepted == buffers.n_accepted[ch]);
    TJT_CHECK(buffers.n_accepted[ch] > 0);
  }
  double mode_target = 0.0;
  TJT_CHECK(engine().log_target(&data.model, buffers.mode.data(), 1, &mode_target, nullptr, 0) ==
            TJ_OK);
  TJT_CHECK(buffers.log_target[0] == mode_target);
}

void check_scan_fixture(const char* name) {
  const Fixture f = Fixture::load(name);
  const std::size_t n_cases = f.size("n_cases");
  const std::vector<double>& a = f.get("a");
  const std::vector<double>& b = f.get("b");
  const std::vector<double>& expected = f.get("state");
  std::size_t offset = 0;
  for (std::size_t c = 0; c < n_cases; ++c) {
    const std::size_t m = static_cast<std::size_t>(f.get("m")[c]);
    const double a0 = f.get("a0")[c];
    for (uint32_t method : {uint32_t{TJ_SCAN_SERIAL}, uint32_t{TJ_SCAN_PARALLEL}}) {
      for (uint64_t threads : {uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{8}}) {
        std::vector<int32_t> out(m, -1);
        TJT_CHECK(engine().imh_indices(a.data() + offset, b.data() + offset, a0, m, method,
                                       threads, out.data()) == TJ_OK);
        std::size_t wrong = 0;
        for (std::size_t t = 0; t < m; ++t) {
          if (out[t] != static_cast<int32_t>(expected[offset + t])) ++wrong;
        }
        TJT_CHECK_MSG(wrong == 0, std::string(name) + " case " + std::to_string(c) +
                                      " method " + std::to_string(method) + " threads " +
                                      std::to_string(threads));
      }
    }
    offset += m;
  }
}

}  // namespace

void run_conformance_tests() {
  test_philox_fixture();
  for (const char* name : {"gaussian_ps", "bernoulli_ps", "poisson_offset"}) {
    check_model_fixture(name);
  }
  check_scan_fixture("scan_ties");
  check_scan_fixture("scan_random");
}

}  // namespace tjtest
