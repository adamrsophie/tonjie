#' Log posterior density of a model
#'
#' Evaluates the log target of spec v1 (the log posterior of the coefficients
#' up to an additive constant) at one or more points. Points with a
#' non-finite coordinate give `-Inf`.
#'
#' @param model A [tj_model()].
#' @param theta A numeric vector of length `p`, or a matrix with `p` columns
#'   and one row per point.
#' @param engine `"rust"` or `"cpp"`.
#'
#' @return A numeric vector with one log target value per point.
#' @export
#' @examples
#' x <- cbind(1, seq(-1, 1, length.out = 20))
#' y <- rep(c(0, 1), 10)
#' model <- tj_model(x, y, family = "bernoulli")
#' tj_log_target(model, c(0, 0))
#' tj_log_target(model, rbind(c(0, 0), c(0.1, 1)), engine = "cpp")
tj_log_target <- function(model, theta, engine = c("rust", "cpp")) {
  check_model(model)
  engine <- match.arg(engine)
  p <- ncol(model$x)
  if (!is.matrix(theta)) {
    theta <- matrix(theta, nrow = 1)
  }
  if (!is.numeric(theta) || ncol(theta) != p) {
    abort("`theta` must be a numeric vector of length %d or a matrix with %d columns.", p, p)
  }
  storage.mode(theta) <- "double"
  .Call(C_log_target, engine, engine_model(model), as.vector(t(theta)))
}

#' Sample the coefficient posterior
#'
#' Finds the posterior mode by Newton iteration, draws `draws` candidates per
#' chain from a defensive mixture of two multivariate Student t distributions
#' centered at the mode, and runs independence Metropolis Hastings (IMH) from
#' the mode in every chain. The same candidates also give self normalized
#' importance sampling estimates.
#'
#' The proposal is
#' `(1 - defensive_weight) t_nu(mode, Q^-1) + defensive_weight t_nu(mode, defensive_scale^2 Q^-1)`,
#' where `Q` is the negative Hessian of the log target at the mode. All
#' randomness comes from counter based Philox streams keyed by `seed`, so the
#' result does not depend on `threads` or `scan`.
#'
#' @param model A [tj_model()].
#' @param engine `"rust"` or `"cpp"`.
#' @param chains Number of independent chains.
#' @param draws Number of candidates, and IMH draws, per chain.
#' @param seed Whole number in `[0, 2^53)`.
#' @param threads Number of worker threads.
#' @param scan How the IMH accept decisions are resolved: `"serial"` (a loop)
#'   or `"parallel"` (a chunked parallel prefix scan with identical results).
#' @param nu Degrees of freedom of the Student t proposal, a whole number of
#'   at least 1.
#' @param defensive_weight Weight of the wide component, in `[0, 1)`.
#' @param defensive_scale Scale factor of the wide component, at least 1.
#' @param max_newton_iter Maximum number of Newton iterations.
#' @param newton_tol Convergence tolerance on the Newton decrement.
#'
#' @return An object of class `tj_samples`, a list with elements
#'   * `draws`: IMH draws, an array of dimension `draws` by `chains` by `p`;
#'   * `candidates`: every proposal point, an array of dimension `draws + 1`
#'     by `chains` by `p` whose first row is the mode (the initial state);
#'   * `log_target`, `log_q`, `log_weights`: matrices of dimension
#'     `draws + 1` by `chains` with the log target, the log proposal density
#'     (up to a constant) and the log importance weights of every candidate;
#'   * `state`: integer matrix of dimension `draws` by `chains`, the index
#'     (0 to `draws`) of the candidate each IMH draw holds;
#'   * `mode`, `n_accepted` (per chain), `timing` (seconds for the phases
#'     `reference`, `proposal`, `target` and `accept`), `newton_iterations`,
#'     `engine` and `settings`.
#' @seealso [summary.tj_samples()], [as.matrix.tj_samples()].
#' @export
#' @examples
#' set.seed(1)
#' z <- seq(0, 1, length.out = 100)
#' x <- cbind(1, z, outer(z, 1:6, function(z, k) sin(k * pi * z)))
#' y <- rpois(100, exp(1 + sin(2 * pi * z)))
#' model <- tj_model(
#'   x, y,
#'   family = "poisson",
#'   smooths = data.frame(start = 3, rank = 6, lambda = 1)
#' )
#' fit <- tj_sample(model, chains = 2, draws = 500)
#' fit
#' summary(fit)
tj_sample <- function(model, engine = c("rust", "cpp"), chains = 4, draws = 1000, seed = 1,
                      threads = 1, scan = c("serial", "parallel"), nu = 5,
                      defensive_weight = 0.1, defensive_scale = 2, max_newton_iter = 100,
                      newton_tol = 1e-10) {
  check_model(model)
  engine <- match.arg(engine)
  scan <- match.arg(scan)
  p <- ncol(model$x)
  settings <- list(
    chains = check_whole(chains, "chains", 1, 2^32 - 1),
    draws = check_whole(draws, "draws", 1, 2^31 - 2),
    seed = check_whole(seed, "seed"),
    threads = check_whole(threads, "threads", 1),
    scan = scan,
    nu = check_whole(nu, "nu", 1, 2^32 - p),
    defensive_weight = check_number(defensive_weight, "defensive_weight"),
    defensive_scale = check_number(defensive_scale, "defensive_scale"),
    max_newton_iter = check_whole(max_newton_iter, "max_newton_iter", 1),
    newton_tol = check_number(newton_tol, "newton_tol")
  )
  if (settings$defensive_weight < 0 || settings$defensive_weight >= 1) {
    abort("`defensive_weight` must be in [0, 1).")
  }
  if (settings$defensive_scale < 1) {
    abort("`defensive_scale` must be at least 1.")
  }
  if (settings$newton_tol <= 0) {
    abort("`newton_tol` must be positive.")
  }

  config <- settings
  config$scan_method <- match(scan, c("serial", "parallel")) - 1L
  out <- .Call(C_fit, engine, engine_model(model), config)

  n_chains <- settings$chains
  n_draws <- settings$draws
  names <- coef_names(model)
  rows <- as.character(0:n_draws)
  chain_names <- paste0("chain", seq_len(n_chains))

  candidates <- aperm(array(out$candidates, c(p, n_draws + 1, n_chains)), c(2, 3, 1))
  dimnames(candidates) <- list(rows, chain_names, names)
  state <- matrix(out$state, n_draws, n_chains, dimnames = list(NULL, chain_names))
  draws_array <- array(0, c(n_draws, n_chains, p), list(NULL, chain_names, names))
  for (ch in seq_len(n_chains)) {
    draws_array[, ch, ] <- candidates[state[, ch] + 1, ch, ]
  }
  log_target <- matrix(out$log_target, n_draws + 1, n_chains, dimnames = list(rows, chain_names))
  log_q <- matrix(out$log_q, n_draws + 1, n_chains, dimnames = list(rows, chain_names))
  # Spec v1 section 8: a = L - log q, and -Inf when L is -Inf or the
  # difference is NaN.
  log_weights <- log_target - log_q
  log_weights[log_target == -Inf | is.nan(log_weights)] <- -Inf

  structure(
    list(
      draws = draws_array,
      candidates = candidates,
      log_target = log_target,
      log_q = log_q,
      log_weights = log_weights,
      state = state,
      mode = stats::setNames(out$mode, names),
      n_accepted = stats::setNames(out$n_accepted, chain_names),
      timing = stats::setNames(out$timing, c("reference", "proposal", "target", "accept")),
      newton_iterations = out$newton_iterations,
      engine = engine,
      settings = settings
    ),
    class = "tj_samples"
  )
}

check_model <- function(model) {
  if (!inherits(model, "tj_model")) {
    abort("`model` must be a tj_model object; create one with tj_model().")
  }
}

# Normalized importance weights of the candidates 1..M of every chain (the
# mode in row 0 is the IMH initial state, not a draw from the proposal).
is_weights <- function(object) {
  a <- object$log_weights[-1, , drop = FALSE]
  w <- exp(a - max(a))
  w / sum(w)
}

#' @export
print.tj_samples <- function(x, ...) {
  s <- x$settings
  w <- is_weights(x)
  cat(sprintf(
    "<tj_samples> %s engine, %g chains of %g draws, %d coefficients\n",
    x$engine, s$chains, s$draws, dim(x$draws)[3]
  ))
  cat(sprintf("IMH acceptance rate: %.3f\n", sum(x$n_accepted) / (s$chains * s$draws)))
  cat(sprintf(
    "Importance sampling ESS: %.1f of %g candidates\n", 1 / sum(w^2), s$chains * s$draws
  ))
  cat(sprintf("Newton iterations: %g\n", x$newton_iterations))
  cat("Timing (seconds):",
      paste(sprintf("%s %.3g", names(x$timing), x$timing), collapse = ", "), "\n")
  invisible(x)
}

#' Summarize posterior samples
#'
#' Reports, per coefficient, the IMH posterior mean, standard deviation and
#' 2.5% and 97.5% quantiles from the draws of all chains, next to the self
#' normalized importance sampling mean and standard deviation from all
#' candidates.
#'
#' @param object A `tj_samples` object from [tj_sample()].
#' @param ... Unused.
#'
#' @return A data frame with one row per coefficient and columns `imh_mean`,
#'   `imh_sd`, `imh_q2.5`, `imh_q97.5`, `is_mean` and `is_sd`.
#' @export
#' @examples
#' x <- cbind(1, seq(-1, 1, length.out = 50))
#' y <- rep(c(0, 1), 25)
#' fit <- tj_sample(tj_model(x, y, family = "bernoulli"), chains = 2, draws = 200)
#' summary(fit)
summary.tj_samples <- function(object, ...) {
  draws <- as.matrix(object)
  w <- as.vector(is_weights(object))
  p <- ncol(draws)
  candidates <- matrix(object$candidates[-1, , , drop = FALSE], ncol = p)
  is_mean <- colSums(w * candidates)
  is_sd <- sqrt(colSums(w * sweep(candidates, 2, is_mean)^2))
  quantiles <- apply(draws, 2, quantile, probs = c(0.025, 0.975), names = FALSE)
  data.frame(
    imh_mean = colMeans(draws),
    imh_sd = apply(draws, 2, sd),
    imh_q2.5 = quantiles[1, ],
    imh_q97.5 = quantiles[2, ],
    is_mean = is_mean,
    is_sd = is_sd,
    row.names = colnames(draws)
  )
}

#' IMH draws as a matrix
#'
#' Stacks the IMH draws of all chains, chain 1 first.
#'
#' @param x A `tj_samples` object from [tj_sample()].
#' @param ... Unused.
#'
#' @return A matrix with `chains * draws` rows and one column per coefficient.
#' @export
#' @examples
#' x <- cbind(1, seq(-1, 1, length.out = 50))
#' y <- rep(c(0, 1), 25)
#' fit <- tj_sample(tj_model(x, y, family = "bernoulli"), chains = 2, draws = 200)
#' dim(as.matrix(fit))
as.matrix.tj_samples <- function(x, ...) {
  dims <- dim(x$draws)
  matrix(x$draws, dims[1] * dims[2], dims[3], dimnames = list(NULL, dimnames(x$draws)[[3]]))
}
