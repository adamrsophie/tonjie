// Philox4x32-10 and the counter based random streams of spec section 10.
#ifndef TONJIE_RANDOM_HPP
#define TONJIE_RANDOM_HPP

#include <array>
#include <cstdint>

namespace tonjie {

using PhiloxBlock = std::array<uint32_t, 4>;
using PhiloxKey = std::array<uint32_t, 2>;

/// Philox4x32-10 block function exactly as in Random123 (spec 10.1).
PhiloxBlock philox4x32_10(PhiloxBlock counter, PhiloxKey key);

/// Uniform from two output words, low word first (spec 10.3). Every step is exact, so the
/// result lies in [2^-53, 1 - 2^-53] and is bit identical on every platform.
inline double words_to_uniform(uint32_t low, uint32_t high) {
  const uint64_t k = (static_cast<uint64_t>(high) << 32) | low;
  return (static_cast<double>(k >> 12) + 0.5) * 0x1p-52;
}

/// One stream (seed, chain, candidate, purpose) of spec 10.2. Block b of the stream is the
/// Philox output for counter (b, candidate, chain, purpose).
class Stream {
 public:
  Stream(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose);

  /// Uniform indices 2 * block and 2 * block + 1.
  std::array<double, 2> uniform_pair(uint32_t block) const;

  /// Normal indices 2 * block and 2 * block + 1 by Box Muller (spec 10.4).
  std::array<double, 2> normal_pair(uint32_t block) const;

 private:
  PhiloxKey key_;
  uint32_t chain_;
  uint32_t candidate_;
  uint32_t purpose_;
};

/// Reads the normals of a stream in index order, so that a proposal needing p + nu normals
/// (nu may be large) uses no buffer.
class NormalReader {
 public:
  explicit NormalReader(const Stream& stream) : stream_(stream) {}

  double next();

 private:
  Stream stream_;
  uint32_t next_block_ = 0;
  double pending_ = 0.0;
  bool has_pending_ = false;
};

/// First n uniforms of a stream (spec 12.4); n must be at most 2^33.
void fill_uniforms(const Stream& stream, uint64_t n, double* out);

/// First n normals of a stream; an odd n computes the last pair and drops its second value.
void fill_normals(const Stream& stream, uint64_t n, double* out);

}  // namespace tonjie

#endif  // TONJIE_RANDOM_HPP
