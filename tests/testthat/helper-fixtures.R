# Shared helpers for the conformance suite (spec v1 section 14).

engines <- c("rust", "cpp")
model_fixtures <- c("gaussian_ps", "bernoulli_ps", "poisson_offset")

fixture <- function(name) {
  path <- system.file("conformance", "fixtures", paste0(name, ".txt"), package = "tonjie")
  read_fixture(path)
}

fixture_model <- function(fx) {
  family <- c("gaussian", "bernoulli", "poisson")[fx$family + 1]
  tj_model(
    x = matrix(fx$x, fx$n_obs, fx$n_coef),
    y = fx$y,
    family = family,
    offset = if (length(fx$offset) > 0) fx$offset,
    smooths = data.frame(start = fx$smooth_start + 1, rank = fx$smooth_rank, lambda = fx$lambda),
    fixed_prior_sd = fx$fixed_prior_sd,
    sigma = if (family == "gaussian") fx$sigma
  )
}

fixture_points <- function(fx) {
  matrix(fx$theta, ncol = fx$n_coef, byrow = TRUE)
}

# Spec 14.5: |L - L*| <= 1e-10 * max(1, |L*|), and an expected -Inf requires
# exactly -Inf.
expect_log_target <- function(actual, expected) {
  inf <- expected == -Inf
  expect_identical(actual[inf], expected[inf])
  expect_true(all(is.finite(actual[!inf])))
  expect_lte(max(abs(actual[!inf] - expected[!inf]) / pmax(1, abs(expected[!inf]))), 1e-10)
}

# Spec 14.5: 0.5 * (m - m*)^T Q* (m - m*), with Q* the fixture neg_hessian.
mode_distance <- function(mode, reference, fx) {
  d <- unname(mode) - reference
  0.5 * sum(d * (matrix(fx$neg_hessian, fx$n_coef) %*% d))
}

# Slices of a record that the fixture concatenates per case or per stream.
slices <- function(values, lengths) {
  split(values, rep(seq_along(lengths), lengths))
}
