// Contiguous range parallelism on std::thread (spec section 11).
#ifndef TONJIE_THREADS_HPP
#define TONJIE_THREADS_HPP

#include <atomic>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <thread>
#include <vector>

#include "status.hpp"

namespace tonjie {

/// Threads to use for `n_items` independent items: the request (0 means 1), capped by the
/// hardware concurrency and by `n_items`. Spec section 11 allows fewer threads than requested,
/// and the cap keeps absurd requests from exhausting the system.
std::size_t thread_count(uint64_t requested, std::size_t n_items);

/// Start of part `part` when `n_items` are split into `n_parts` contiguous parts whose sizes
/// differ by at most one, earlier parts taking the larger sizes (spec 9.4).
inline std::size_t part_begin(std::size_t n_items, std::size_t n_parts, std::size_t part) {
  const std::size_t base = n_items / n_parts;
  const std::size_t extra = n_items % n_parts;
  return part * base + (part < extra ? part : extra);
}

/// Calls body(begin, end) on contiguous parts of [0, n_items), one part per thread, with the
/// calling thread taking part 0. Results never depend on the split because each item is
/// computed independently. An exception thrown by `body` is rethrown here after every
/// thread has joined; a failure to start a thread returns TJ_E_INTERNAL.
///
/// Each worker loads the calling thread's floating point environment (rounding mode,
/// exception masks and, on x86, the x87 control word and MXCSR) before calling `body`, so
/// results do not depend on the state a new thread starts in (spec section 11). The caller's
/// own environment is only read. A failure to read or load it returns TJ_E_INTERNAL.
/// No `#pragma STDC FENV_ACCESS ON` is used: GCC warns that it is unknown, and the environment
/// is loaded by an opaque library call before any floating point work of the worker.
template <class Body>
tj_status parallel_for(std::size_t n_items, uint64_t n_threads, const Body& body, Error& err) {
  const std::size_t n_parts = thread_count(n_threads, n_items);
  if (n_parts <= 1) {
    if (n_items > 0) body(std::size_t{0}, n_items);
    return TJ_OK;
  }

  std::fenv_t caller_env;
  if (std::fegetenv(&caller_env) != 0) {
    return set_error(err, TJ_E_INTERNAL, "thread: could not read the floating point environment");
  }
  std::atomic<bool> env_failed{false};

  std::vector<std::exception_ptr> failures(n_parts);
  const auto run = [&](std::size_t part) {
    try {
      body(part_begin(n_items, n_parts, part), part_begin(n_items, n_parts, part + 1));
    } catch (...) {
      failures[part] = std::current_exception();
    }
  };

  // Every started thread is joined below. The objects live in slots that never run
  // ~thread, whose std::terminate branch for joinable threads R CMD check would flag.
  union Slot {
    Slot() {}
    ~Slot() {}
    std::thread thread;
  };
  std::vector<Slot> slots(n_parts - 1);
  std::size_t n_started = 0;
  bool started = true;
  try {
    for (; n_started < n_parts - 1; ++n_started) {
      new (&slots[n_started].thread) std::thread(
          [&](std::size_t part) {
            if (std::fesetenv(&caller_env) != 0) {
              env_failed = true;
              return;
            }
            run(part);
          },
          n_started + 1);
    }
  } catch (...) {
    started = false;
  }
  if (started) run(0);
  for (std::size_t i = 0; i < n_started; ++i) slots[i].thread.join();

  if (!started) return set_error(err, TJ_E_INTERNAL, "thread: could not start a worker thread");
  if (env_failed) {
    return set_error(err, TJ_E_INTERNAL, "thread: could not load the floating point environment");
  }
  for (const std::exception_ptr& failure : failures) {
    if (failure) std::rethrow_exception(failure);
  }
  return TJ_OK;
}

}  // namespace tonjie

#endif  // TONJIE_THREADS_HPP
