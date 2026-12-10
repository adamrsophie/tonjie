#' tonjie: Bayesian splines with independent Rust and C++ engines
#'
#' tonjie samples the coefficient posterior of Gaussian, Bernoulli and Poisson
#' spline models with fixed smoothing parameters. A defensive Student t
#' mixture centered at the posterior mode proposes candidates, which feed both
#' independence Metropolis Hastings and self normalized importance sampling.
#'
#' Two engines implement the same specification: `"rust"` (tonjie-rs) and
#' `"cpp"` (tonjie-cpp). Every compute function takes an `engine` argument,
#' and the test suite checks the engines against shared fixtures and against
#' each other.
#'
#' Start with [tj_model()] to describe a model, then call [tj_sample()].
#' [tj_engines()] lists the engines compiled into the package.
#'
#' @keywords internal
#' @useDynLib tonjie, .registration = TRUE
#' @importFrom stats quantile sd
"_PACKAGE"
