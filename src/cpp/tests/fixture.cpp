// Fixture parsing: "key count v1 ... vcount" per line, '#' comments (spec 14.1).
#include "fixture.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tjtest {

Fixture Fixture::load(const std::string& name) {
  const std::string path = std::string(TONJIE_FIXTURE_DIR) + "/" + name + ".txt";
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open fixture " + path);
  Fixture fixture;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string key, token;
    std::size_t count = 0;
    if (!(fields >> key >> count)) throw std::runtime_error("malformed line in " + path);
    std::vector<double> values;
    values.reserve(count);
    while (fields >> token) {
      char* end = nullptr;
      const double value = std::strtod(token.c_str(), &end);
      if (end == token.c_str() || *end != '\0') {
        throw std::runtime_error("bad number '" + token + "' in " + path);
      }
      values.push_back(value);
    }
    if (values.size() != count) throw std::runtime_error("count mismatch for " + key);
    fixture.records_[key] = std::move(values);
  }
  return fixture;
}

const std::vector<double>& Fixture::get(const std::string& key) const {
  const auto it = records_.find(key);
  if (it == records_.end()) throw std::runtime_error("missing fixture record " + key);
  return it->second;
}

double Fixture::scalar(const std::string& key) const {
  const std::vector<double>& v = get(key);
  if (v.size() != 1) throw std::runtime_error("record " + key + " is not a scalar");
  return v[0];
}

std::size_t Fixture::size(const std::string& key) const {
  return static_cast<std::size_t>(scalar(key));
}

ModelData::ModelData(const ModelData& other)
    : y(other.y),
      x(other.x),
      offset(other.offset),
      lambda(other.lambda),
      fixed_prior_sd(other.fixed_prior_sd),
      smooth_start(other.smooth_start),
      smooth_rank(other.smooth_rank),
      model(other.model) {
  bind();
}

void ModelData::bind() {
  model.y = y.data();
  model.x = x.data();
  model.offset = offset.empty() ? nullptr : offset.data();
  model.n_smooth = smooth_start.size();
  model.smooth_start = smooth_start.empty() ? nullptr : smooth_start.data();
  model.smooth_rank = smooth_rank.empty() ? nullptr : smooth_rank.data();
  model.lambda = lambda.empty() ? nullptr : lambda.data();
  model.fixed_prior_sd = fixed_prior_sd.data();
}

ModelData model_from_fixture(const Fixture& fixture) {
  ModelData data;
  data.y = fixture.get("y");
  data.x = fixture.get("x");
  data.offset = fixture.get("offset");
  data.lambda = fixture.get("lambda");
  data.fixed_prior_sd = fixture.get("fixed_prior_sd");
  for (double v : fixture.get("smooth_start")) {
    data.smooth_start.push_back(static_cast<uint64_t>(v));
  }
  for (double v : fixture.get("smooth_rank")) {
    data.smooth_rank.push_back(static_cast<uint64_t>(v));
  }
  data.model.abi_version = TJ_ABI_VERSION;
  data.model.spec_version = TJ_SPEC_VERSION;
  data.model.family = static_cast<uint32_t>(fixture.scalar("family"));
  data.model.n_obs = static_cast<uint64_t>(fixture.scalar("n_obs"));
  data.model.n_coef = static_cast<uint64_t>(fixture.scalar("n_coef"));
  data.model.sigma = fixture.scalar("sigma");
  data.bind();
  return data;
}

tj_sampler_config default_config(uint64_t n_chains, uint64_t n_draws, uint64_t n_threads) {
  tj_sampler_config config{};
  config.abi_version = TJ_ABI_VERSION;
  config.seed = 0x0123456789abcdefULL;
  config.n_chains = n_chains;
  config.n_draws = n_draws;
  config.n_threads = n_threads;
  config.scan_method = TJ_SCAN_SERIAL;
  config.nu = 5;
  config.defensive_weight = 0.1;
  config.defensive_scale = 2.0;
  config.max_newton_iter = 100;
  config.newton_tol = 1e-10;
  return config;
}

FitBuffers::FitBuffers(uint64_t n_chains, uint64_t n_draws, uint64_t p)
    : candidates(n_chains * (n_draws + 1) * p),
      log_target(n_chains * (n_draws + 1)),
      log_q(n_chains * (n_draws + 1)),
      mode(p),
      state(n_chains * n_draws),
      n_accepted(n_chains) {
  output.candidates = candidates.data();
  output.log_target = log_target.data();
  output.log_q = log_q.data();
  output.state = state.data();
  output.mode = mode.data();
  output.n_accepted = n_accepted.data();
  output.error_message = message;
  output.error_capacity = sizeof message;
}

}  // namespace tjtest
