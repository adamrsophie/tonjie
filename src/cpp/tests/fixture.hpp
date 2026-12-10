// Reader for the conformance fixture text format (spec 14.1) and owning model builders.
#ifndef TONJIE_TESTS_FIXTURE_HPP
#define TONJIE_TESTS_FIXTURE_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tonjie_abi.h"

namespace tjtest {

/// Records of one fixture file, keyed by record name. Throws std::runtime_error on a missing
/// file, a malformed line, or a missing key.
class Fixture {
 public:
  static Fixture load(const std::string& name);

  const std::vector<double>& get(const std::string& key) const;
  double scalar(const std::string& key) const;
  std::size_t size(const std::string& key) const;

 private:
  std::map<std::string, std::vector<double>> records_;
};

/// A tj_model together with the arrays it points into.
struct ModelData {
  std::vector<double> y, x, offset, lambda, fixed_prior_sd;
  std::vector<uint64_t> smooth_start, smooth_rank;
  tj_model model{};

  ModelData() = default;
  ModelData(const ModelData& other);
  ModelData(ModelData&&) = default;
  ModelData& operator=(const ModelData&) = delete;

  /// Points `model` at the owned arrays; call after any change to the vectors.
  void bind();
};

/// The model records of a model fixture (spec 14.2).
ModelData model_from_fixture(const Fixture& fixture);

/// A sampler configuration with the recommended Newton settings.
tj_sampler_config default_config(uint64_t n_chains, uint64_t n_draws, uint64_t n_threads);

/// Caller owned output buffers sized for one fit.
struct FitBuffers {
  std::vector<double> candidates, log_target, log_q, mode;
  std::vector<int32_t> state;
  std::vector<uint64_t> n_accepted;
  char message[256] = {};
  tj_fit_output output{};

  FitBuffers(uint64_t n_chains, uint64_t n_draws, uint64_t p);
  FitBuffers(const FitBuffers&) = delete;
  FitBuffers& operator=(const FitBuffers&) = delete;
};

}  // namespace tjtest

#endif  // TONJIE_TESTS_FIXTURE_HPP
