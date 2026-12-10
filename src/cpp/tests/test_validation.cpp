// Validation through the exported C ABI: every status code, the check order, and the error
// message contract (spec sections 3, 12, and 13).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.hpp"
#include "harness.hpp"
#include "status.hpp"
#include "suites.hpp"
#include "tonjie_abi.h"

namespace tjtest {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Gaussian, n = 3, p = 3, columns 1..2 penalized; fixed_prior_sd is NaN where never read.
ModelData base_model() {
  ModelData d;
  d.y = {0.5, -1.0, 2.0};
  d.x = {1, 1, 1, 0.1, 0.4, -0.3, 2.0, -1.0, 0.5};
  d.offset = {0.0, 0.1, -0.1};
  d.smooth_start = {1};
  d.smooth_rank = {2};
  d.lambda = {3.0};
  d.fixed_prior_sd = {10.0, kNaN, kNaN};
  d.model.abi_version = TJ_ABI_VERSION;
  d.model.spec_version = TJ_SPEC_VERSION;
  d.model.family = TJ_FAMILY_GAUSSIAN;
  d.model.n_obs = 3;
  d.model.n_coef = 3;
  d.model.sigma = 0.7;
  d.bind();
  return d;
}

const tj_engine& engine() { return *tj_engine_cpp(); }

tj_status target_status(const ModelData& d, std::string* message = nullptr) {
  const double theta[3] = {0.1, 0.2, 0.3};
  double out[1];
  char buffer[128];
  const tj_status status =
      engine().log_target(&d.model, theta, 1, out, buffer, sizeof buffer);
  if (message != nullptr) *message = buffer;
  return status;
}

// Applies `mutate` to a copy of the base model and returns the log_target status.
tj_status mutated(const std::function<void(ModelData&)>& mutate) {
  ModelData d = base_model();
  mutate(d);
  return target_status(d);
}

void test_engine_table() {
  const tj_engine& e = engine();
  TJT_CHECK(e.abi_version == TJ_ABI_VERSION);
  TJT_CHECK(std::strcmp(e.name, "cpp") == 0);
  TJT_CHECK(std::strcmp(e.version, "0.1.0-dev") == 0);
  TJT_CHECK(&e == tj_engine_cpp());
}

void test_model_checks() {
  std::string message;
  TJT_CHECK(target_status(base_model(), &message) == TJ_OK);
  TJT_CHECK(message.empty());

  double out[1];
  TJT_CHECK(engine().log_target(nullptr, nullptr, 0, out, nullptr, 0) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.abi_version = 2; }) == TJ_E_ABI);
  TJT_CHECK(mutated([](ModelData& d) { d.model.spec_version = 2; }) == TJ_E_UNSUPPORTED);
  TJT_CHECK(mutated([](ModelData& d) { d.model.family = 3; }) == TJ_E_UNSUPPORTED);
  // The ABI check precedes the family check.
  TJT_CHECK(mutated([](ModelData& d) {
              d.model.abi_version = 0;
              d.model.family = 9;
            }) == TJ_E_ABI);
  TJT_CHECK(mutated([](ModelData& d) { d.model.n_obs = 0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.n_coef = 0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.n_obs = uint64_t{1} << 62; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.y = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.x = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.fixed_prior_sd = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.smooth_start = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.smooth_rank = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.lambda = nullptr; }) == TJ_E_INVALID);

  TJT_CHECK(mutated([](ModelData& d) { d.y[1] = kInf; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.model.family = TJ_FAMILY_BERNOULLI;
              d.y = {0.0, 1.0, 0.5};
              d.bind();
            }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.model.family = TJ_FAMILY_BERNOULLI;
              d.y = {0.0, 1.0, 1.0};
              d.model.sigma = kNaN;  // never read for this family
              d.bind();
            }) == TJ_OK);
  TJT_CHECK(mutated([](ModelData& d) {
              d.model.family = TJ_FAMILY_POISSON;
              d.y = {0.0, 1.5, 2.0};
              d.bind();
            }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.model.family = TJ_FAMILY_POISSON;
              d.y = {0.0, -1.0, 2.0};
              d.bind();
            }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.x[4] = kNaN; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.offset[2] = -kInf; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.offset.clear();
              d.bind();
            }) == TJ_OK);

  TJT_CHECK(mutated([](ModelData& d) { d.smooth_rank[0] = 0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.smooth_start[0] = 3; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.smooth_rank[0] = 3; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.smooth_rank[0] = UINT64_MAX; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.lambda[0] = 0.0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.lambda[0] = kInf; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.smooth_start = {1, 2};
              d.smooth_rank = {2, 1};
              d.lambda = {3.0, 4.0};
              d.bind();
            }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) {
              d.smooth_start = {2, 1};
              d.smooth_rank = {1, 1};
              d.lambda = {3.0, 4.0};
              d.bind();
            }) == TJ_OK);
  // A huge n_smooth fails after at most p + 1 entries; the arrays here hold exactly p + 1, so
  // the sanitizer build would flag any read past them.
  TJT_CHECK(mutated([](ModelData& d) {
              d.smooth_start = {0, 1, 2, 0};
              d.smooth_rank = {1, 1, 1, 1};
              d.lambda = {1.0, 1.0, 1.0, 1.0};
              d.bind();
              d.model.n_smooth = UINT64_MAX;
            }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.fixed_prior_sd[0] = 0.0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.fixed_prior_sd[0] = kInf; }) == TJ_E_INVALID);
  // Finite sd whose precision 1 / sd^2 underflows to 0 or overflows to inf.
  TJT_CHECK(mutated([](ModelData& d) { d.fixed_prior_sd[0] = 1e200; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.fixed_prior_sd[0] = 1e-200; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.sigma = 0.0; }) == TJ_E_INVALID);
  TJT_CHECK(mutated([](ModelData& d) { d.model.sigma = kNaN; }) == TJ_E_INVALID);

  // Theta and out checks follow the model checks.
  const ModelData d = base_model();
  const double theta[3] = {0.0, 0.0, 0.0};
  TJT_CHECK(engine().log_target(&d.model, nullptr, 0, nullptr, nullptr, 0) == TJ_OK);
  TJT_CHECK(engine().log_target(&d.model, nullptr, 1, out, nullptr, 0) == TJ_E_INVALID);
  TJT_CHECK(engine().log_target(&d.model, theta, 1, nullptr, nullptr, 0) == TJ_E_INVALID);
  TJT_CHECK(engine().log_target(&d.model, theta, uint64_t{1} << 62, out, nullptr, 0) ==
            TJ_E_INVALID);
  // Non-finite theta is valid input.
  const double bad_theta[3] = {0.0, kNaN, 0.0};
  TJT_CHECK(engine().log_target(&d.model, bad_theta, 1, out, nullptr, 0) == TJ_OK);
  TJT_CHECK(out[0] == -kInf);
}

void test_error_messages() {
  ModelData d = base_model();
  d.y[1] = kInf;
  std::string message;
  TJT_CHECK(target_status(d, &message) == TJ_E_INVALID);
  TJT_CHECK_MSG(message.rfind("y[1]: ", 0) == 0, message);

  const double theta[3] = {0.0, 0.0, 0.0};
  double out[1];
  char small[4] = {'x', 'x', 'x', 'x'};
  TJT_CHECK(engine().log_target(&d.model, theta, 1, out, small, sizeof small) == TJ_E_INVALID);
  TJT_CHECK(std::strcmp(small, "y[1") == 0);

  d.smooth_start = {1, 2};
  d.smooth_rank = {2, 1};
  d.lambda = {3.0, 4.0};
  d.y[1] = 0.0;
  d.bind();
  TJT_CHECK(target_status(d, &message) == TJ_E_INVALID);
  TJT_CHECK_MSG(message.rfind("smooth_start[1]: ", 0) == 0, message);

  char cleared[8] = {'s', 't', 'a', 'l', 'e', 0, 0, 0};
  const ModelData ok = base_model();
  TJT_CHECK(engine().log_target(&ok.model, theta, 1, out, cleared, sizeof cleared) == TJ_OK);
  TJT_CHECK(cleared[0] == '\0');
}

tj_status fit_status(const std::function<void(tj_sampler_config&, tj_fit_output&)>& mutate,
                     std::string* message = nullptr) {
  const ModelData d = base_model();
  FitBuffers buffers(2, 3, 3);
  tj_sampler_config config = default_config(2, 3, 2);
  mutate(config, buffers.output);
  const tj_status status = engine().fit(&d.model, &config, &buffers.output);
  if (message != nullptr) *message = buffers.message;
  return status;
}

void test_fit_checks() {
  std::string message = "unset";
  TJT_CHECK(fit_status([](tj_sampler_config&, tj_fit_output&) {}, &message) == TJ_OK);
  TJT_CHECK(message.empty());

  const ModelData d = base_model();
  FitBuffers buffers(1, 1, 3);
  tj_sampler_config config = default_config(1, 1, 1);
  TJT_CHECK(engine().fit(&d.model, nullptr, &buffers.output) == TJ_E_INVALID);
  TJT_CHECK(engine().fit(&d.model, &config, nullptr) == TJ_E_INVALID);
  // Model checks come first.
  TJT_CHECK(engine().fit(nullptr, nullptr, nullptr) == TJ_E_INVALID);
  ModelData bad = base_model();
  bad.model.abi_version = 7;
  TJT_CHECK(engine().fit(&bad.model, &config, &buffers.output) == TJ_E_ABI);

  using Config = tj_sampler_config;
  using Output = tj_fit_output;
  TJT_CHECK(fit_status([](Config& c, Output&) { c.abi_version = 0; }) == TJ_E_ABI);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.scan_method = 2; }) == TJ_E_UNSUPPORTED);
  TJT_CHECK(fit_status([](Config& c, Output&) {
              c.scan_method = 2;
              c.n_chains = 0;
            }) == TJ_E_UNSUPPORTED);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.n_chains = 0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.n_chains = uint64_t{1} << 32; }) ==
            TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.n_draws = 0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.n_draws = uint64_t{TJ_MAX_DRAWS} + 1; }) ==
            TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) {
              c.n_chains = 0xffffffffu;
              c.n_draws = TJ_MAX_DRAWS;
            }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.nu = 0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.nu = (uint64_t{1} << 32) - 2; }) ==
            TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.defensive_weight = -0.1; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.defensive_weight = 1.0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.defensive_weight = kNaN; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.defensive_scale = 0.99; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.defensive_scale = kInf; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.max_newton_iter = 0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.newton_tol = 0.0; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config& c, Output&) { c.newton_tol = kNaN; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.candidates = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.log_target = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.log_q = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.state = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.mode = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.n_accepted = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) { o.error_message = nullptr; }) == TJ_E_INVALID);
  TJT_CHECK(fit_status([](Config&, Output& o) {
              o.error_message = nullptr;
              o.error_capacity = 0;
            }) == TJ_OK);
  // Every n_threads and seed is accepted.
  TJT_CHECK(fit_status([](Config& c, Output&) {
              c.n_threads = UINT64_MAX;
              c.seed = UINT64_MAX;
              c.scan_method = TJ_SCAN_PARALLEL;
            }) == TJ_OK);

  // A Newton budget of one step cannot converge on a logistic model.
  const ModelData logistic = model_from_fixture(Fixture::load("bernoulli_ps"));
  FitBuffers logistic_buffers(1, 2, logistic.model.n_coef);
  tj_sampler_config tight = default_config(1, 2, 1);
  tight.max_newton_iter = 1;
  TJT_CHECK(engine().fit(&logistic.model, &tight, &logistic_buffers.output) == TJ_E_NUMERICAL);
  TJT_CHECK_MSG(std::strncmp(logistic_buffers.message, "newton: ", 8) == 0,
                logistic_buffers.message);
}

void test_imh_checks() {
  const double a[3] = {0.0, -kInf, 1.0};
  const double b[3] = {1.0, -kInf, kInf};
  int32_t out[3];
  const tj_engine& e = engine();
  TJT_CHECK(e.imh_indices(a, b, 0.0, 3, 2, 1, out) == TJ_E_UNSUPPORTED);
  TJT_CHECK(e.imh_indices(nullptr, nullptr, kNaN, uint64_t{TJ_MAX_DRAWS} + 1, 2, 1, nullptr) ==
            TJ_E_UNSUPPORTED);
  TJT_CHECK(e.imh_indices(a, b, 0.0, uint64_t{TJ_MAX_DRAWS} + 1, 0, 1, out) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(nullptr, nullptr, 0.0, 0, 1, 0, nullptr) == TJ_OK);
  // Every check applies even when m = 0 (spec 12.3).
  TJT_CHECK(e.imh_indices(nullptr, nullptr, kNaN, 0, 0, 1, nullptr) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(nullptr, nullptr, kNaN, 0, 1, 1, nullptr) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(nullptr, nullptr, kInf, 0, 0, 1, nullptr) == TJ_OK);
  TJT_CHECK(e.imh_indices(nullptr, nullptr, kNaN, 0, 5, 1, nullptr) == TJ_E_UNSUPPORTED);
  TJT_CHECK(e.imh_indices(nullptr, b, 0.0, 3, 0, 1, out) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(a, nullptr, 0.0, 3, 0, 1, out) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(a, b, 0.0, 3, 0, 1, nullptr) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(a, b, kNaN, 3, 0, 1, out) == TJ_E_INVALID);
  const double a_nan[3] = {0.0, kNaN, 1.0};
  const double b_nan[3] = {1.0, kNaN, kInf};
  TJT_CHECK(e.imh_indices(a_nan, b, 0.0, 3, 1, 1, out) == TJ_E_INVALID);
  TJT_CHECK(e.imh_indices(a, b_nan, 0.0, 3, 1, 1, out) == TJ_E_INVALID);
  const double b_low[3] = {1.0, -kInf, 0.5};
  TJT_CHECK(e.imh_indices(a, b_low, 0.0, 3, 0, 1, out) == TJ_E_INVALID);
  for (double a0 : {-kInf, kInf, 0.5}) {
    for (uint32_t method : {0u, 1u}) TJT_CHECK(e.imh_indices(a, b, a0, 3, method, 0, out) == TJ_OK);
  }
}

void test_stream_checks() {
  double out[3];
  const tj_engine& e = engine();
  for (auto fn : {e.uniforms, e.normals}) {
    TJT_CHECK(fn(1, 0, 0, 0, 0, nullptr) == TJ_OK);
    TJT_CHECK(fn(1, 0, 0, 0, 3, nullptr) == TJ_E_INVALID);
    TJT_CHECK(fn(1, 0, 0, 0, (uint64_t{1} << 33) + 1, out) == TJ_E_INVALID);
    TJT_CHECK(fn(1, 0, 0, 7, 3, out) == TJ_OK);  // any purpose word is a valid stream
  }
}

void test_internal_mapping() {
  // Exceptions map to TJ_E_INTERNAL with a stage prefix (spec section 13).
  tonjie::Error err;
  TJT_CHECK(tonjie::guarded(err, []() -> tj_status { throw std::bad_alloc(); }) ==
            TJ_E_INTERNAL);
  TJT_CHECK(std::strncmp(err.message, "alloc: ", 7) == 0);
  TJT_CHECK(tonjie::guarded(err, []() -> tj_status { throw std::runtime_error("boom"); }) ==
            TJ_E_INTERNAL);
  TJT_CHECK(std::strcmp(err.message, "exception: boom") == 0);
  TJT_CHECK(tonjie::guarded(err, []() -> tj_status { throw 42; }) == TJ_E_INTERNAL);
  TJT_CHECK(std::strncmp(err.message, "exception: ", 11) == 0);
  TJT_CHECK(tonjie::guarded(err, []() -> tj_status { return TJ_OK; }) == TJ_OK);
}

}  // namespace

void run_validation_tests() {
  test_engine_table();
  test_model_checks();
  test_error_messages();
  test_fit_checks();
  test_imh_checks();
  test_stream_checks();
  test_internal_mapping();
}

}  // namespace tjtest
