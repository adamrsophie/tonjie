# The two engines against each other on inputs beyond the fixtures.

test_that("uniforms are bit identical and normals agree across engines", {
  set.seed(101)
  for (i in 1:200) {
    stream <- list(
      n = sample(1:40, 1), seed_lo = floor(runif(1, 0, 2^32)),
      seed_hi = floor(runif(1, 0, 2^32)), chain = sample(0:1000, 1),
      candidate = floor(runif(1, 0, 2^32)), purpose = sample(0:5, 1)
    )
    expect_identical(
      do.call(uniforms, c(stream, engine = "rust")),
      do.call(uniforms, c(stream, engine = "cpp"))
    )
    rust <- do.call(normals, c(stream, engine = "rust"))
    cpp <- do.call(normals, c(stream, engine = "cpp"))
    expect_lte(max(abs(rust - cpp)), 1e-12)
  }
})

test_that("log targets agree across engines at random points", {
  set.seed(102)
  for (name in model_fixtures) {
    fx <- fixture(name)
    model <- fixture_model(fx)
    scale <- 1 / sqrt(diag(matrix(fx$neg_hessian, fx$n_coef)))
    points <- t(fx$mode + scale * matrix(rnorm(50 * fx$n_coef, sd = 3), fx$n_coef))
    rust <- tj_log_target(model, points, "rust")
    cpp <- tj_log_target(model, points, "cpp")
    expect_lte(max(abs(rust - cpp) / pmax(1, abs(rust))), 1e-10)
  }
})

test_that("imh_indices agree across engines on random inputs with ties", {
  set.seed(103)
  grid <- c(-Inf, -2:2)
  for (i in 1:50) {
    m <- sample(1:300, 1)
    a <- sample(grid, m, replace = TRUE)
    b <- ifelse(is.finite(a), a + sample(0:2, m, replace = TRUE), sample(grid, m, TRUE))
    a0 <- sample(grid[-1], 1)
    reference <- imh_indices(a, b, a0, "rust", "serial")
    for (engine in engines) {
      expect_identical(imh_indices(a, b, a0, engine, "parallel", 3), reference)
    }
    expect_identical(imh_indices(a, b, a0, "cpp", "serial"), reference)
  }
})

test_that("tj_sample agrees across engines for the same seed", {
  for (name in model_fixtures) {
    fx <- fixture(name)
    model <- fixture_model(fx)
    rust <- tj_sample(model, "rust", chains = 2, draws = 500, seed = 11)
    cpp <- tj_sample(model, "cpp", chains = 2, draws = 500, seed = 11)
    expect_lte(mode_distance(rust$mode, unname(cpp$mode), fx), 1e-9)
    relative <- function(x, y) max(abs(x - y) / pmax(1, abs(x)))
    expect_lte(relative(rust$candidates, cpp$candidates), 1e-9)
    finite <- is.finite(rust$log_weights)
    expect_identical(finite, is.finite(cpp$log_weights))
    expect_lte(relative(rust$log_weights[finite], cpp$log_weights[finite]), 1e-9)
    # Spec section 11 allows a decision within rounding of its threshold to
    # flip across engines; on the fixtures none does.
    expect_identical(rust$state, cpp$state)
  }
})
