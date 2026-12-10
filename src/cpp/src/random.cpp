// Philox4x32-10 and stream helpers (spec section 10).
#include "random.hpp"

#include <cmath>

namespace tonjie {

namespace {

constexpr uint32_t kMultiplier0 = 0xD2511F53u;
constexpr uint32_t kMultiplier1 = 0xCD9E8D57u;
constexpr uint32_t kWeyl0 = 0x9E3779B9u;
constexpr uint32_t kWeyl1 = 0xBB67AE85u;
constexpr int kRounds = 10;
constexpr double kTwoPi = 6.283185307179586;  // the double nearest 2 pi, fixed by spec 10.4

}  // namespace

PhiloxBlock philox4x32_10(PhiloxBlock c, PhiloxKey key) {
  for (int round = 0; round < kRounds; ++round) {
    if (round > 0) {
      key[0] += kWeyl0;
      key[1] += kWeyl1;
    }
    const uint64_t product0 = static_cast<uint64_t>(kMultiplier0) * c[0];
    const uint64_t product1 = static_cast<uint64_t>(kMultiplier1) * c[2];
    c = {static_cast<uint32_t>(product1 >> 32) ^ c[1] ^ key[0], static_cast<uint32_t>(product1),
         static_cast<uint32_t>(product0 >> 32) ^ c[3] ^ key[1], static_cast<uint32_t>(product0)};
  }
  return c;
}

Stream::Stream(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose)
    : key_{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)},
      chain_(chain),
      candidate_(candidate),
      purpose_(purpose) {}

std::array<double, 2> Stream::uniform_pair(uint32_t block) const {
  const PhiloxBlock x = philox4x32_10({block, candidate_, chain_, purpose_}, key_);
  return {words_to_uniform(x[0], x[1]), words_to_uniform(x[2], x[3])};
}

std::array<double, 2> Stream::normal_pair(uint32_t block) const {
  const std::array<double, 2> u = uniform_pair(block);
  const double radius = std::sqrt(-2.0 * std::log(u[0]));
  const double angle = kTwoPi * u[1];
  return {radius * std::cos(angle), radius * std::sin(angle)};
}

double NormalReader::next() {
  if (has_pending_) {
    has_pending_ = false;
    return pending_;
  }
  const std::array<double, 2> pair = stream_.normal_pair(next_block_++);
  pending_ = pair[1];
  has_pending_ = true;
  return pair[0];
}

void fill_uniforms(const Stream& stream, uint64_t n, double* out) {
  for (uint64_t i = 0; i < n; i += 2) {
    const std::array<double, 2> pair = stream.uniform_pair(static_cast<uint32_t>(i >> 1));
    out[i] = pair[0];
    if (i + 1 < n) out[i + 1] = pair[1];
  }
}

void fill_normals(const Stream& stream, uint64_t n, double* out) {
  for (uint64_t i = 0; i < n; i += 2) {
    const std::array<double, 2> pair = stream.normal_pair(static_cast<uint32_t>(i >> 1));
    out[i] = pair[0];
    if (i + 1 < n) out[i + 1] = pair[1];
  }
}

}  // namespace tonjie
