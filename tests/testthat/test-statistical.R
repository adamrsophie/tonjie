# Monte Carlo check against the analytic Gaussian posterior.

test_that("IMH and importance sampling recover the Gaussian posterior mean", {
  fx <- fixture("gaussian_ps")
  model <- fixture_model(fx)
  for (engine in engines) {
    fit <- tj_sample(model, engine, chains = 16, draws = 1000, seed = 2026)

    # IMH: standard error from batch means, 10 batches of 100 per chain.
    batches <- apply(fit$draws, 3, function(d) colMeans(matrix(d, 100)))
    imh_mean <- colMeans(batches)
    imh_se <- apply(batches, 2, sd) / sqrt(nrow(batches))
    expect_true(all(abs(imh_mean - fx$post_mean) <= 5 * imh_se), label = engine)

    # Self normalized importance sampling with its delta method standard error.
    s <- summary(fit)
    w <- as.vector(is_weights(fit))
    candidates <- matrix(fit$candidates[-1, , ], ncol = fx$n_coef)
    is_se <- sqrt(colSums(w^2 * sweep(candidates, 2, s$is_mean)^2))
    expect_true(all(abs(s$is_mean - fx$post_mean) <= 5 * is_se), label = engine)
  }
})
