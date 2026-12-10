# Each engine against the shared fixtures, with the tolerances of spec v1
# section 14.5.

test_that("fixture numbers are parsed exactly", {
  dir <- system.file("conformance", "fixtures", package = "tonjie")
  for (path in list.files(dir, full.names = TRUE)) {
    fx <- read_fixture(path)
    tokens <- attr(fx, "tokens")
    for (key in names(fx)) {
      expect_identical(sprintf("%.17g", fx[[key]]), tokens[[key]], label = key)
    }
  }
})

for (engine in engines) {
  for (name in model_fixtures) {
    test_that(sprintf("%s engine reproduces the %s log target", engine, name), {
      fx <- fixture(name)
      model <- fixture_model(fx)
      expect_log_target(tj_log_target(model, fixture_points(fx), engine), fx$log_target)
    })

    test_that(sprintf("%s engine finds the %s mode", engine, name), {
      fx <- fixture(name)
      draws <- 50
      fit <- tj_sample(fixture_model(fx), engine, chains = 2, draws = draws, seed = 7)
      expect_lte(mode_distance(fit$mode, fx$mode, fx), 1e-9)
      if (name == "gaussian_ps") {
        expect_identical(fit$newton_iterations, 1)
      }
      # Output layout: point 0 of every chain is the mode, and n_accepted
      # counts the steps that moved to their own candidate.
      for (ch in 1:2) {
        expect_identical(unname(fit$candidates[1, ch, ]), unname(fit$mode))
      }
      expect_identical(unname(fit$n_accepted), unname(colSums(fit$state == seq_len(draws)) + 0))
    })
  }

  test_that(sprintf("%s engine reproduces the Philox streams", engine), {
    fx <- fixture("philox_kat")
    expected_u <- slices(fx$stream_uniforms, fx$stream_n)
    expected_n <- slices(fx$stream_normals, fx$stream_n)
    for (s in seq_len(fx$n_streams)) {
      args <- list(
        n = fx$stream_n[s], seed_lo = fx$stream_seed_lo[s], seed_hi = fx$stream_seed_hi[s],
        chain = fx$stream_chain[s], candidate = fx$stream_candidate[s],
        purpose = fx$stream_purpose[s], engine = engine
      )
      expect_identical(do.call(uniforms, args), expected_u[[s]])
      expect_lte(max(abs(do.call(normals, args) - expected_n[[s]])), 1e-12)
    }
    # Stream 0 is the first Random123 known answer (zero counter and key).
    expect_identical(uniforms(2, 0, engine = engine), fx$kat_uniform[1:2])
  })

  for (name in c("scan_ties", "scan_random")) {
    test_that(sprintf("%s engine reproduces the %s states", engine, name), {
      fx <- fixture(name)
      a <- slices(fx$a, fx$m)
      b <- slices(fx$b, fx$m)
      expected <- slices(as.integer(fx$state), fx$m)
      for (case in seq_len(fx$n_cases)) {
        for (scan in c("serial", "parallel")) {
          for (threads in c(1, 2, 3, 8)) {
            states <- imh_indices(a[[case]], b[[case]], fx$a0[case], engine, scan, threads)
            expect_identical(states, expected[[case]])
          }
        }
      }
    })
  }
}
