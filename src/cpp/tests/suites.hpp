// Test groups run by the driver.
#ifndef TONJIE_TESTS_SUITES_HPP
#define TONJIE_TESTS_SUITES_HPP

namespace tjtest {

void run_unit_tests();         // internal pieces: Philox, linear algebra, target, Newton, scan
void run_validation_tests();   // status codes of every ABI entry point
void run_conformance_tests();  // fixtures through the C ABI (spec section 14)
void run_sampler_tests();      // determinism across threads and scans, posterior accuracy

}  // namespace tjtest

#endif  // TONJIE_TESTS_SUITES_HPP
