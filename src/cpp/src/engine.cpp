// The exported tonjie-cpp function table (spec section 12). Every entry point validates its
// arguments and catches all exceptions, so none crosses the C ABI.
#include <cmath>
#include <cstdint>
#include <vector>

#include "fit.hpp"
#include "model.hpp"
#include "random.hpp"
#include "scan.hpp"
#include "status.hpp"
#include "tonjie_abi.h"

namespace tonjie {

namespace {

constexpr uint64_t kMaxStreamValues = uint64_t{1} << 33;

tj_status engine_log_target(const tj_model* model, const double* theta, uint64_t n_points,
                            double* out, char* error_message, size_t error_capacity) {
  Error err;
  const tj_status status = guarded(err, [&]() -> tj_status {
    Model m;
    tj_status s = build_model(model, m, err);
    if (s != TJ_OK) return s;
    if (n_points == 0) return TJ_OK;
    if (theta == nullptr) return set_error(err, TJ_E_INVALID, "theta: must not be NULL");
    if (out == nullptr) return set_error(err, TJ_E_INVALID, "out: must not be NULL");
    if (!product_at_most(n_points, m.p, kMaxElements)) {
      return set_error(err, TJ_E_INVALID, "n_points: n_points * n_coef is too large");
    }
    std::vector<double> eta(m.n);
    for (uint64_t j = 0; j < n_points; ++j) {
      out[j] = log_target(m, theta + static_cast<std::size_t>(j) * m.p, eta.data());
    }
    return TJ_OK;
  });
  copy_message(err, error_message, error_capacity);
  return status;
}

tj_status engine_fit(const tj_model* model, const tj_sampler_config* config,
                     tj_fit_output* output) {
  Error err;
  const tj_status status = guarded(err, [&] { return fit(model, config, output, err); });
  if (output != nullptr) copy_message(err, output->error_message, output->error_capacity);
  return status;
}

tj_status engine_imh_indices(const double* a, const double* b, double a0, uint64_t m,
                             uint32_t method, uint64_t n_threads, int32_t* out) {
  Error err;
  return guarded(err, [&]() -> tj_status {
    if (method != TJ_SCAN_SERIAL && method != TJ_SCAN_PARALLEL) return TJ_E_UNSUPPORTED;
    if (m > TJ_MAX_DRAWS) return TJ_E_INVALID;
    if (m > 0 && (a == nullptr || b == nullptr || out == nullptr)) return TJ_E_INVALID;
    if (std::isnan(a0)) return TJ_E_INVALID;
    if (m == 0) return TJ_OK;
    // Rejects NaN and any a_t > b_t: the scan relies on the invariant a_t <= b_t (spec 9.2).
    for (uint64_t t = 0; t < m; ++t) {
      if (!(a[t] <= b[t])) return TJ_E_INVALID;
    }
    const std::size_t length = static_cast<std::size_t>(m);
    if (method == TJ_SCAN_SERIAL) {
      imh_serial(a, b, a0, length, out);
      return TJ_OK;
    }
    const std::size_t chunks =
        n_threads == 0 ? 1 : static_cast<std::size_t>(n_threads < m ? n_threads : m);
    return imh_chunked(a, b, a0, length, chunks, n_threads, out, err);
  });
}

tj_status check_stream_request(uint64_t n, const double* out) {
  if (n > 0 && out == nullptr) return TJ_E_INVALID;
  if (n > kMaxStreamValues) return TJ_E_INVALID;
  return TJ_OK;
}

tj_status engine_uniforms(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose,
                          uint64_t n, double* out) {
  Error err;
  return guarded(err, [&] {
    const tj_status s = check_stream_request(n, out);
    if (s == TJ_OK) fill_uniforms(Stream(seed, chain, candidate, purpose), n, out);
    return s;
  });
}

tj_status engine_normals(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose,
                         uint64_t n, double* out) {
  Error err;
  return guarded(err, [&] {
    const tj_status s = check_stream_request(n, out);
    if (s == TJ_OK) fill_normals(Stream(seed, chain, candidate, purpose), n, out);
    return s;
  });
}

}  // namespace

}  // namespace tonjie

extern "C" const tj_engine* tj_engine_cpp(void) {
  static const tj_engine table = {TJ_ABI_VERSION,
                                  "cpp",
                                  "0.1.0-dev",
                                  &tonjie::engine_log_target,
                                  &tonjie::engine_fit,
                                  &tonjie::engine_imh_indices,
                                  &tonjie::engine_uniforms,
                                  &tonjie::engine_normals};
  return &table;
}
