// Assertion harness implementation.
#include "harness.hpp"

#include <cstdio>

namespace tjtest {

Counters& counters() {
  static Counters c;
  return c;
}

void record(bool ok, const char* file, int line, const std::string& what) {
  Counters& c = counters();
  ++c.checks;
  if (ok) return;
  ++c.failures;
  std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, what.c_str());
}

std::string show(double value) {
  char buffer[40];
  std::snprintf(buffer, sizeof buffer, "%.17g", value);
  return buffer;
}

}  // namespace tjtest
