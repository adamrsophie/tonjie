# tonjie (development version)

* Initial version. Samples the posterior of the coefficients of Gaussian, Bernoulli and Poisson spline models with fixed smoothing parameters (and a fixed residual standard deviation for the Gaussian family).
* `tj_model()` describes a model from a design matrix, a response, a family, an optional offset and a table of penalized column ranges with their smoothing parameters.
* `tj_sample()` finds the posterior mode by Newton iteration and draws candidates from a defensive mixture of two multivariate Student t distributions centered at the mode. The same candidates feed independence Metropolis-Hastings and self normalized importance sampling.
* The IMH accept decisions can be resolved serially or with an exact chunked parallel prefix scan; both give bit identical results.
* All randomness comes from counter based Philox4x32-10 streams, so results do not depend on the number of threads or the scan method.
* `summary()` reports IMH and importance sampling estimates side by side; `as.matrix()` stacks the IMH draws of all chains.
* `tj_log_target()` evaluates the log posterior at one or more points.
* Two independent compute engines, `tonjie-rs` (Rust) and `tonjie-cpp` (C++17), implement spec v1 (`spec/spec-v1.md`) behind one C ABI. `tj_engines()` lists them, and every sampling function takes an `engine` argument.
* Shared conformance fixtures in `inst/conformance/fixtures` check each engine against the spec, and the test suite checks the engines against each other.
