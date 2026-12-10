// Error message formatting for the engine's status reporting (spec section 13).
#include "status.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace tonjie {

tj_status set_error(Error& err, tj_status status, const char* format, ...) noexcept {
  err.status = status;
  va_list args;
  va_start(args, format);
  std::vsnprintf(err.message, sizeof err.message, format, args);
  va_end(args);
  return status;
}

void copy_message(const Error& err, char* buffer, std::size_t capacity) {
  if (buffer == nullptr || capacity == 0) return;
  const std::size_t length = std::strlen(err.message);
  const std::size_t kept = length < capacity - 1 ? length : capacity - 1;
  std::memcpy(buffer, err.message, kept);
  buffer[kept] = '\0';
}

}  // namespace tonjie
