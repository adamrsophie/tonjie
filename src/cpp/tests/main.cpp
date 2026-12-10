// Test driver: runs the named groups (all when none is given) and exits nonzero on failure.
#include <cstdio>
#include <cstring>
#include <exception>

#include "harness.hpp"
#include "suites.hpp"

namespace {

struct Group {
  const char* name;
  void (*run)();
};

constexpr Group kGroups[] = {{"unit", tjtest::run_unit_tests},
                             {"validation", tjtest::run_validation_tests},
                             {"conformance", tjtest::run_conformance_tests},
                             {"sampler", tjtest::run_sampler_tests}};

void run_group(const Group& group) {
  const tjtest::Counters before = tjtest::counters();
  try {
    group.run();
  } catch (const std::exception& e) {
    tjtest::record(false, __FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
  }
  const tjtest::Counters& after = tjtest::counters();
  std::printf("[%s] %ld checks, %ld failures\n", group.name, after.checks - before.checks,
              after.failures - before.failures);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) {
    for (const Group& group : kGroups) run_group(group);
  }
  for (int i = 1; i < argc; ++i) {
    bool found = false;
    for (const Group& group : kGroups) {
      if (std::strcmp(argv[i], group.name) == 0) {
        run_group(group);
        found = true;
      }
    }
    if (!found) {
      std::fprintf(stderr, "unknown test group '%s'\n", argv[i]);
      return 2;
    }
  }
  return tjtest::counters().failures == 0 ? 0 : 1;
}
