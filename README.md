# tonjie

Posterior sampling for penalized spline models, with two independent compute engines (Rust and C++) that implement one specification.

<!-- badges: start -->
[![R-CMD-check](https://github.com/adamrsophie/tonjie/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/adamrsophie/tonjie/actions/workflows/R-CMD-check.yaml)
[![Rust](https://github.com/adamrsophie/tonjie/actions/workflows/rust.yaml/badge.svg)](https://github.com/adamrsophie/tonjie/actions/workflows/rust.yaml)
[![C++](https://github.com/adamrsophie/tonjie/actions/workflows/cpp.yaml/badge.svg)](https://github.com/adamrsophie/tonjie/actions/workflows/cpp.yaml)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![License: GPL (>= 3)](https://img.shields.io/badge/license-GPL%20(%3E%3D%203)-blue.svg)](LICENSE.md)
<!-- badges: end -->

## Overview

tonjie draws from the posterior distribution of the coefficients of Gaussian, Bernoulli and Poisson spline models (penalized regression in the P-spline style). It finds the posterior mode by Newton iteration, proposes candidates from a heavy tailed mixture centered at the mode, and uses the same candidates for two estimators: independence Metropolis-Hastings (IMH) and self normalized importance sampling. The numerical work is done by two compute engines written independently in Rust and in C++17 from a single normative specification, [`spec/spec-v1.md`](spec/spec-v1.md). The package tests each engine against shared conformance fixtures and the two engines against each other.

## Status

tonjie is experimental. The interface may change.

What works now:

* Gaussian (identity link), Bernoulli (logit link) and Poisson (log link) families, with an optional offset.
* Sampling of the coefficients `beta` given **fixed** smoothing parameters `lambda` (and a fixed residual standard deviation `sigma` for the Gaussian family).
* The Rust and C++ engines, both selectable from R, with multithreaded candidate generation and an exact parallel scan for the IMH accept decisions.

What is not there yet:

* **Smoothing parameter uncertainty.** The posterior is a plug-in posterior given `lambda` (and `sigma`); it does not account for uncertainty in those values. Full inference over them is planned.
* **A formula interface.** You build the design matrix yourself and reparameterize each smooth so that its penalty is the identity on its penalized columns (see the example).
* **Multiple penalties per smooth.** Each smooth has a single penalty with one smoothing parameter.
* **GPU computation.** Both engines run on the CPU.

## Installation

Install the development version from GitHub:

```r
# install.packages("remotes")
remotes::install_github("adamrsophie/tonjie")

# or, with pak
# install.packages("pak")
pak::pak("adamrsophie/tonjie")
```

tonjie compiles both engines from source, so you need:

* a C++17 compiler;
* Cargo and rustc (>= 1.63), for example from [rustup](https://rustup.rs).

On Windows, R builds packages with [Rtools](https://cran.r-project.org/bin/windows/Rtools/), and the Rust engine needs the matching GNU target:

```sh
rustup target add x86_64-pc-windows-gnu
```

The Rust crate has no dependencies and the C++ engine uses only the standard library, so nothing else is downloaded during installation.

## Example

A Poisson model with one smooth of a covariate `z`. The smooth is a cubic P-spline in the style of Eilers and Marx: twelve B-splines on evenly spaced knots that extend beyond the data range, with a second order difference penalty, reparameterized so that the penalty is the identity on its ten penalized columns; the penalty's null space (constant and linear functions of `z`) becomes the unpenalized columns `intercept` and `z`.

```r
library(tonjie)
library(splines)

tj_engines()
#>   engine   version abi_version
#> 1   rust 0.1.0-dev           1
#> 2    cpp 0.1.0-dev           1

set.seed(2026)
n <- 300
z <- sort(runif(n))
y <- rpois(n, exp(1 + sin(2 * pi * z)))

# Cubic P-spline basis (Eilers and Marx): 12 B-splines on evenly spaced
# knots that extend beyond [0, 1], with a second order difference penalty S.
h <- 1 / 9
B <- splineDesign(seq(-3 * h, 1 + 3 * h, by = h), z, ord = 4)
S <- crossprod(diff(diag(ncol(B)), differences = 2))

# Reparameterize so that the penalty is the identity on the penalized
# columns; the null space of S (constant and linear) becomes cbind(1, z).
e <- eigen(S, symmetric = TRUE)
r <- sum(e$values > 1e-8 * e$values[1])
x_pen <- B %*% e$vectors[, 1:r] %*% diag(1 / sqrt(e$values[1:r]))
x <- cbind(intercept = 1, z = z, x_pen)
colnames(x)[-(1:2)] <- paste0("s", 1:r)

model <- tj_model(
  x, y,
  family = "poisson",
  smooths = data.frame(start = 3, rank = r, lambda = 10)
)
model
#> <tj_model> poisson family, 300 observations, 12 coefficients
#> Penalized ranges:
#>  columns lambda
#>  3 to 12     10

fit <- tj_sample(model, chains = 4, draws = 2000, seed = 1)
fit
#> <tj_samples> rust engine, 4 chains of 2000 draws, 12 coefficients
#> IMH acceptance rate: 0.557
#> Importance sampling ESS: 4972.9 of 8000 candidates
#> Newton iterations: 5
#> Timing (seconds): reference 0.000304, proposal 0.0405, target 0.0413, accept 0.000407

# IMH and importance sampling estimates side by side.
round(head(summary(fit), 4), 3)
#>           imh_mean imh_sd imh_q2.5 imh_q97.5 is_mean is_sd
#> intercept    1.268  0.126    1.011     1.512   1.266 0.127
#> z           -0.517  0.246   -1.002    -0.026  -0.515 0.249
#> s1           0.065  0.308   -0.543     0.657   0.068 0.307
#> s2           0.102  0.309   -0.488     0.706   0.100 0.308

# All IMH draws, chains stacked.
dim(as.matrix(fit))
#> [1] 8000   12

# The C++ engine implements the same spec: with the same seed it produces
# the same candidates up to floating point rounding.
fit_cpp <- tj_sample(model, engine = "cpp", chains = 4, draws = 2000, seed = 1)
max(abs(fit$candidates - fit_cpp$candidates))
#> [1] 1.24345e-14

# Within one engine, the thread count and scan method never change the result.
fit_par <- tj_sample(model, chains = 4, draws = 2000, seed = 1, threads = 4, scan = "parallel")
identical(fit$draws, fit_par$draws)
#> [1] TRUE
```

Timings depend on the machine. `tj_log_target()` evaluates the log posterior (up to a constant) at any set of points with either engine.

## How it works

1. **Mode.** Newton iteration with step halving finds the posterior mode of `beta` under the prior `beta ~ N(0, P^-1)`, where `P` is diagonal: `lambda` on the penalized columns of each smooth, `1 / fixed_prior_sd^2` elsewhere.
2. **Proposal.** With `Q` the negative Hessian of the log posterior at the mode, the proposal is the defensive mixture `(1 - w) t_nu(mode, Q^-1) + w t_nu(mode, s^2 Q^-1)` of two multivariate Student t distributions, where `w` is `defensive_weight` (default 0.1), `s` is `defensive_scale` (default 2) and `nu` defaults to 5.
3. **Candidates.** Each chain draws `draws` candidates from the proposal and evaluates their log posterior and log proposal density in parallel.
4. **Two estimators from one set of candidates.** IMH runs in every chain from the mode; self normalized importance sampling weights the same candidates.
5. **Accept decisions.** The IMH accept and reject decisions are resolved either by a serial loop or by an exact chunked parallel prefix scan over the accept decisions. Both give bit identical states.
6. **Random numbers.** All randomness comes from counter based Philox4x32-10 streams indexed by seed, chain, candidate and purpose, so no draw depends on which thread computed it.

```mermaid
flowchart TD
    R["R API<br/>tj_model(), tj_sample(), tj_log_target()"] --> C["C glue<br/>src/init.c"]
    C --> ABI["tj_engine C ABI<br/>src/tonjie_abi.h"]
    ABI --> RS["Rust engine<br/>tonjie-rs (src/rust)"]
    ABI --> CPP["C++17 engine<br/>tonjie-cpp (src/cpp)"]
    SPEC["spec v1<br/>spec/spec-v1.md"] -.-> RS
    SPEC -.-> CPP
    FIX["Conformance fixtures<br/>inst/conformance/fixtures"] -.-> RS
    FIX -.-> CPP
```

The engines never share or call each other's code. Each is written from the specification and checked against it independently.

## Reproducibility

Within one engine build on one machine:

* every output of `tj_sample()` except `timing` is bit identical for any `threads` and for either `scan` method;
* the same `seed` always gives the same draws.

Across the two engines (spec v1, sections 11 and 14):

* Philox outputs and uniforms are bit identical;
* normals agree to `1e-12`;
* the log target agrees to a relative tolerance of `1e-10` (an expected `-Inf` must be exactly `-Inf`);
* the mode agrees to `0.5 (m - m*)^T Q (m - m*) <= 1e-9`;
* the IMH scan (`imh_indices`) gives exactly the same states on the same inputs;
* candidates, `log_target` and `log_q` from `tj_sample()` agree to rounding.

IMH states and acceptance counts from a full `tj_sample()` run are compared only within one engine, because a log weight within rounding of an accept threshold can legitimately flip one decision.

## Repository layout

| Path | Contents |
| --- | --- |
| `R/` | R interface: `tj_engines()`, `tj_model()`, `tj_log_target()`, `tj_sample()` and methods |
| `src/init.c` | C glue between R and the engines |
| `src/tonjie_abi.h` | The C ABI shared by both engines |
| `src/rust/` | Rust engine, crate `tonjie-rs` (no dependencies, MSRV 1.63) |
| `src/cpp/` | C++17 engine, `tonjie-cpp` (standard library only), with standalone CMake tests |
| `spec/` | Normative specification, `spec-v1.md` |
| `inst/conformance/` | Conformance fixtures and the R script that generates them |
| `tests/testthat/` | R tests: API, conformance, cross engine and statistical checks |
| `.github/` | Continuous integration workflows, issue and pull request templates |

## Development

Run all commands from the repository root. Continuous integration runs the same commands.

R package:

```sh
R CMD build .
R CMD check tonjie_*.tar.gz
```

Rust engine:

```sh
cd src/rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

C++ engine:

```sh
cmake -S src/cpp -B build/cpp -DTONJIE_WERROR=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --parallel
ctest --test-dir build/cpp --output-on-failure
```

Conformance fixtures (needs mgcv; regenerate only when the spec or the fixture definitions change):

```sh
Rscript inst/conformance/make-fixtures.R
```

A behavior change starts in the spec and lands in both engines, with tests, in the same pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, and note that this project follows a [Code of Conduct](CODE_OF_CONDUCT.md).

## Planned work

* A formula interface built on mgcv smooth constructors.
* Inference over the smoothing parameters (and `sigma`), not only the coefficients.
* Benchmarks against existing samplers.
* An optional GPU engine.
* Learned proposals.

## License

tonjie is licensed under the GNU General Public License, version 3 or later (GPL (>= 3)). See [LICENSE.md](LICENSE.md).
