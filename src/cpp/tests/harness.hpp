// Minimal assertion harness: counts checks and failures, reports failures on stderr.
#ifndef TONJIE_TESTS_HARNESS_HPP
#define TONJIE_TESTS_HARNESS_HPP

#include <string>

namespace tjtest {

struct Counters {
  long checks = 0;
  long failures = 0;
};

Counters& counters();

/// Records one check; prints `file:line: what` when it failed.
void record(bool ok, const char* file, int line, const std::string& what);

/// Formats a double with full precision for failure messages.
std::string show(double value);

}  // namespace tjtest

#define TJT_CHECK(cond) ::tjtest::record(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

#define TJT_CHECK_MSG(cond, msg) \
  ::tjtest::record(static_cast<bool>(cond), __FILE__, __LINE__, std::string(#cond) + ": " + (msg))

#define TJT_CHECK_EQ(actual, expected)                                                     \
  ::tjtest::record((actual) == (expected), __FILE__, __LINE__,                             \
                   std::string(#actual " == " #expected ", got ") + std::to_string(actual) + \
                       " vs " + std::to_string(expected))

#endif  // TONJIE_TESTS_HARNESS_HPP
