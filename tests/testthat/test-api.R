# The R interface: engines, input checks, error messages and methods.

small_model <- function(family = "gaussian") {
  z <- seq(0, 1, length.out = 40)
  x <- cbind(1, z, outer(z, 1:4, function(z, k) sin(k * pi * z)))
  y <- switch(family,
    gaussian = sin(2 * pi * z),
    bernoulli = rep(0:1, 20),
    poisson = rep(0:3, 10)
  )
  tj_model(
    x, y,
    family = family,
    smooths = data.frame(start = 3, rank = 4, lambda = 2),
    sigma = if (family == "gaussian") 0.5
  )
}

test_that("tj_engines lists both engines", {
  info <- tj_engines()
  expect_identical(info$engine, c("rust", "cpp"))
  expect_identical(info$abi_version, c(1L, 1L))
  expect_true(all(nzchar(info$version)))
})

test_that("tj_model rejects invalid input with informative errors", {
  x <- cbind(1, 1:4)
  expect_error(tj_model(1:4, 1:4, sigma = 1), "`x` must be a numeric matrix")
  expect_error(tj_model(cbind(1, c(1, NA, 3, 4)), 1:4, sigma = 1), "only finite")
  expect_error(tj_model(x, 1:3, sigma = 1), "one value per row")
  expect_error(tj_model(x, c(0, 1, 2, 1), "bernoulli"), "`y\\[3\\]` must be 0 or 1")
  expect_error(tj_model(x, c(0, 1.5, 2, 1), "poisson"), "`y\\[2\\]` must be a nonnegative")
  expect_error(tj_model(x, 1:4, sigma = 1, offset = 1:3), "`offset`")
  expect_error(tj_model(x, 1:4), "`sigma` is required")
  expect_error(tj_model(x, 1:4, sigma = -1), "`sigma` must be positive")
  expect_error(tj_model(x, c(0, 1, 2, 1), "poisson", sigma = 1), "`sigma` must be NULL")
  expect_error(tj_model(x, 1:4, sigma = 1, fixed_prior_sd = 0), "`fixed_prior_sd\\[1\\]`")
  expect_error(tj_model(x, 1:4, sigma = 1, fixed_prior_sd = 1:3), "length 1 or 2")
  expect_error(
    tj_model(x, 1:4, sigma = 1, smooths = list(start = 1)),
    "`smooths` must be NULL or a data frame"
  )
  expect_error(
    tj_model(x, 1:4, sigma = 1, smooths = data.frame(start = 3, rank = 1, lambda = 1)),
    "`smooths\\$start\\[1\\]`"
  )
  expect_error(
    tj_model(x, 1:4, sigma = 1, smooths = data.frame(start = 2, rank = 2, lambda = 1)),
    "`smooths\\$rank\\[1\\]`"
  )
  expect_error(
    tj_model(x, 1:4, sigma = 1, smooths = data.frame(start = 1, rank = 1, lambda = 0)),
    "`smooths\\$lambda\\[1\\]`"
  )
  expect_error(
    tj_model(x, 1:4, sigma = 1, smooths = data.frame(start = 1:2, rank = 2:1, lambda = 1)),
    "must not overlap"
  )
})

test_that("fixed_prior_sd is not checked in penalized columns", {
  x <- cbind(1, 1:4)
  smooths <- data.frame(start = 2, rank = 1, lambda = 1)
  model <- tj_model(x, 1:4, sigma = 1, smooths = smooths, fixed_prior_sd = c(10, NaN))
  expect_s3_class(model, "tj_model")
})

test_that("tj_sample and tj_log_target reject invalid settings", {
  model <- small_model()
  expect_error(tj_sample(list()), "`model` must be a tj_model")
  expect_error(tj_sample(model, engine = "julia"), "should be one of")
  expect_error(tj_sample(model, chains = 0), "`chains`")
  expect_error(tj_sample(model, draws = 1.5), "`draws`")
  expect_error(tj_sample(model, seed = -1), "`seed`")
  expect_error(tj_sample(model, seed = 2^53), "`seed`")
  expect_error(tj_sample(model, nu = 0), "`nu`")
  expect_error(tj_sample(model, defensive_weight = 1), "`defensive_weight`")
  expect_error(tj_sample(model, defensive_scale = 0.5), "`defensive_scale`")
  expect_error(tj_sample(model, newton_tol = 0), "`newton_tol`")
  expect_error(tj_sample(model, scan = "tree"), "should be one of")
  expect_error(tj_log_target(model, 1:3), "`theta` must be a numeric vector of length 6")
})

test_that("engine failures become R errors naming engine, status and message", {
  model <- small_model("bernoulli")
  for (engine in engines) {
    expect_error(
      tj_sample(model, engine, max_newton_iter = 1),
      sprintf("%s engine failed with TJ_E_NUMERICAL: newton", engine)
    )
    expect_error(
      imh_indices(a = 1, b = 0, a0 = 0, engine = engine),
      sprintf("%s engine failed with TJ_E_INVALID", engine)
    )
  }
})

test_that("threads and scan method do not change the result", {
  model <- small_model("poisson")
  for (engine in engines) {
    serial <- tj_sample(model, engine, chains = 3, draws = 200, seed = 5)
    parallel <- tj_sample(model, engine, chains = 3, draws = 200, seed = 5, threads = 2,
                          scan = "parallel")
    serial$timing <- parallel$timing <- NULL
    serial$settings <- parallel$settings <- NULL
    expect_identical(serial, parallel, info = engine)
  }
})

test_that("draws follow the state indices", {
  fit <- tj_sample(small_model(), chains = 2, draws = 100, seed = 3)
  expect_identical(dim(fit$draws), c(100L, 2L, 6L))
  expect_identical(dim(fit$candidates), c(101L, 2L, 6L))
  expect_identical(fit$draws[, 2, 4], unname(fit$candidates[fit$state[, 2] + 1, 2, 4]))
  expect_identical(names(fit$timing), c("reference", "proposal", "target", "accept"))
})

test_that("print, summary and as.matrix work", {
  model <- small_model("poisson")
  expect_output(print(model), "poisson family, 40 observations, 6 coefficients")
  fit <- tj_sample(model, "cpp", chains = 2, draws = 100)
  expect_output(print(fit), "cpp engine, 2 chains of 100 draws")
  expect_output(print(fit), "Importance sampling ESS")
  s <- summary(fit)
  expect_identical(dim(s), c(6L, 6L))
  expect_identical(
    names(s), c("imh_mean", "imh_sd", "imh_q2.5", "imh_q97.5", "is_mean", "is_sd")
  )
  m <- as.matrix(fit)
  expect_identical(dim(m), c(200L, 6L))
  expect_identical(m[101:200, 1], fit$draws[, 2, 1])
})
