// Independence Metropolis Hastings states: serial loop and chunked prefix scan (spec 9).
#ifndef TONJIE_SCAN_HPP
#define TONJIE_SCAN_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "status.hpp"

namespace tonjie {

/// Block summary (B, v, a_v) of spec 9.2 with the invariant weight <= bound. It maps a state
/// x to `index` when a(x) <= bound and leaves x unchanged otherwise.
struct Summary {
  double bound;
  double weight;
  int32_t index;
};

/// "Apply first, then second" (spec 9.2). Only max, comparison and selection are used, so
/// the operator is exact and every grouping gives the same result.
inline Summary compose(const Summary& first, const Summary& second) {
  const double bound = std::max(first.bound, second.bound);
  if (first.weight <= second.bound) return {bound, second.weight, second.index};
  return {bound, first.weight, first.index};
}

/// Serial loop of spec 9.1: out[t-1] = s_t for t = 1..m, from a[t-1], b[t-1] and a0.
void imh_serial(const double* a, const double* b, double a0, std::size_t m, int32_t* out);

/// Chunked prefix scan of spec 9.4 over `n_chunks` contiguous chunks (clamped to 1..m), run
/// on up to `n_threads` threads. Gives the same states as imh_serial for every valid input.
tj_status imh_chunked(const double* a, const double* b, double a0, std::size_t m,
                      std::size_t n_chunks, uint64_t n_threads, int32_t* out, Error& err);

}  // namespace tonjie

#endif  // TONJIE_SCAN_HPP
