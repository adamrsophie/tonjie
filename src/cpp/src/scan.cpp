// Serial IMH loop and chunked parallel prefix scan (spec sections 9.1 to 9.4).
#include "scan.hpp"

#include <vector>

#include "threads.hpp"

namespace tonjie {

void imh_serial(const double* a, const double* b, double a0, std::size_t m, int32_t* out) {
  int32_t state = 0;
  double weight = a0;
  for (std::size_t t = 1; t <= m; ++t) {
    if (weight <= b[t - 1]) {
      state = static_cast<int32_t>(t);
      weight = a[t - 1];
    }
    out[t - 1] = state;
  }
}

tj_status imh_chunked(const double* a, const double* b, double a0, std::size_t m,
                      std::size_t n_chunks, uint64_t n_threads, int32_t* out, Error& err) {
  if (m == 0) return TJ_OK;
  const std::size_t chunks = std::min(std::max(n_chunks, std::size_t{1}), m);
  std::vector<Summary> prefix(m);
  const auto singleton = [&](std::size_t t) {
    return Summary{b[t - 1], a[t - 1], static_cast<int32_t>(t)};
  };

  // Phase 1: local inclusive prefixes; prefix[t-1] holds candidate t. Every chunk is
  // nonempty, so no identity element is needed (spec 9.2).
  tj_status status = parallel_for(
      chunks, n_threads,
      [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
          const std::size_t begin = part_begin(m, chunks, k);
          const std::size_t end = part_begin(m, chunks, k + 1);
          prefix[begin] = singleton(begin + 1);
          for (std::size_t i = begin + 1; i < end; ++i) {
            prefix[i] = compose(prefix[i - 1], singleton(i + 1));
          }
        }
      },
      err);
  if (status != TJ_OK) return status;

  // Phase 2: carry[k] composes the totals of chunks 0..k-1; carry[0] is unused.
  std::vector<Summary> carry(chunks);
  for (std::size_t k = 1; k < chunks; ++k) {
    const Summary& total = prefix[part_begin(m, chunks, k) - 1];
    carry[k] = k == 1 ? total : compose(carry[k - 1], total);
  }

  // Phase 3: prepend the carry, then read states off the prefixes (spec 9.3).
  return parallel_for(
      chunks, n_threads,
      [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
          const std::size_t end = part_begin(m, chunks, k + 1);
          for (std::size_t i = part_begin(m, chunks, k); i < end; ++i) {
            const Summary s = k == 0 ? prefix[i] : compose(carry[k], prefix[i]);
            out[i] = a0 <= s.bound ? s.index : 0;
          }
        }
      },
      err);
}

}  // namespace tonjie
