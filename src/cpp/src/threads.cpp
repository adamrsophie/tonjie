// Thread count policy for parallel passes (spec section 11).
#include "threads.hpp"

namespace tonjie {

std::size_t thread_count(uint64_t requested, std::size_t n_items) {
  const unsigned hardware = std::thread::hardware_concurrency();
  uint64_t count = requested == 0 ? 1 : requested;
  if (hardware > 0 && count > hardware) count = hardware;
  if (count > n_items) count = n_items;
  return count == 0 ? 1 : static_cast<std::size_t>(count);
}

}  // namespace tonjie
