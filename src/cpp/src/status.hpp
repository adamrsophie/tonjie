// Status codes and error messages shared by every stage of the engine (spec section 13).
#ifndef TONJIE_STATUS_HPP
#define TONJIE_STATUS_HPP

#include <cstddef>
#include <new>
#include <stdexcept>

#include "tonjie_abi.h"

#if defined(__GNUC__) || defined(__clang__)
#define TONJIE_PRINTF_FORMAT(fmt, args) __attribute__((format(printf, fmt, args)))
#else
#define TONJIE_PRINTF_FORMAT(fmt, args)
#endif

namespace tonjie {

/// First failure of a call: its status and a one line message "field: description".
/// A fixed buffer keeps error reporting free of allocation.
struct Error {
  tj_status status = TJ_OK;
  char message[256] = {};
};

/// Records a failure in `err` and returns `status`, so callers can write
/// `return set_error(err, TJ_E_INVALID, "...")`.
tj_status set_error(Error& err, tj_status status, const char* format, ...) noexcept
    TONJIE_PRINTF_FORMAT(3, 4);

/// Writes the message of `err` (empty on success) into a caller buffer, truncated to
/// `capacity - 1` bytes and NUL terminated, as spec section 13 requires.
void copy_message(const Error& err, char* buffer, std::size_t capacity);

/// Runs `body` and maps any escaping exception to TJ_E_INTERNAL, so that no exception
/// crosses the C ABI (spec section 11).
template <class Body>
tj_status guarded(Error& err, Body&& body) {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    return set_error(err, TJ_E_INTERNAL, "alloc: out of memory");
  } catch (const std::exception& e) {
    return set_error(err, TJ_E_INTERNAL, "exception: %s", e.what());
  } catch (...) {
    return set_error(err, TJ_E_INTERNAL, "exception: unknown C++ exception");
  }
}

}  // namespace tonjie

#endif  // TONJIE_STATUS_HPP
