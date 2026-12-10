#' Describe a spline model with fixed hyperparameters
#'
#' Collects the design matrix, response, family and prior of a model whose
#' coefficients `beta` have the prior `beta ~ N(0, P^-1)` with a diagonal
#' precision `P`. Columns inside a penalized range of `smooths` get the
#' precision `lambda` of their smooth; every other column `k` gets
#' `1 / fixed_prior_sd[k]^2`. The design is used as given: build it, and
#' reparameterize each smooth so that its penalty is the identity on its
#' penalized columns, before calling `tj_model()`.
#'
#' The inputs are checked here so that mistakes give informative errors; the
#' engines check every value again.
#'
#' @param x Numeric design matrix with `n` rows and `p` columns, all finite.
#' @param y Numeric response of length `n`. Gaussian: finite. Bernoulli: 0 or
#'   1. Poisson: nonnegative whole numbers.
#' @param family One of `"gaussian"` (identity link), `"bernoulli"` (logit
#'   link) or `"poisson"` (log link).
#' @param offset `NULL` or a finite numeric vector of length `n` added to the
#'   linear predictor.
#' @param smooths `NULL` or a data frame with one row per penalized range and
#'   columns `start` (1 based index of its first column in `x`), `rank`
#'   (number of penalized columns) and `lambda` (prior precision of those
#'   columns, finite and positive). Ranges must lie inside `x` and must not
#'   overlap.
#' @param fixed_prior_sd Prior standard deviation of the unpenalized columns,
#'   recycled to length `p`. Entries of penalized columns are ignored.
#' @param sigma Residual standard deviation of the Gaussian family, finite and
#'   positive. Must be `NULL` for the other families.
#'
#' @return An object of class `tj_model`: a list with elements `x`, `y`,
#'   `family`, `offset`, `smooths`, `fixed_prior_sd` and `sigma`.
#' @export
#' @examples
#' set.seed(1)
#' z <- seq(0, 1, length.out = 100)
#' x <- cbind(1, z, outer(z, 1:6, function(z, k) sin(k * pi * z)))
#' y <- rnorm(100, sin(2 * pi * z), 0.3)
#' model <- tj_model(
#'   x, y,
#'   smooths = data.frame(start = 3, rank = 6, lambda = 1),
#'   sigma = 0.3
#' )
#' model
tj_model <- function(x, y, family = c("gaussian", "bernoulli", "poisson"), offset = NULL,
                     smooths = NULL, fixed_prior_sd = 10, sigma = NULL) {
  family <- match.arg(family)

  if (!is.matrix(x) || !is.numeric(x) || nrow(x) < 1 || ncol(x) < 1) {
    abort("`x` must be a numeric matrix with at least one row and one column.")
  }
  if (!all(is.finite(x))) {
    abort("`x` must contain only finite values.")
  }
  n <- nrow(x)
  p <- ncol(x)
  storage.mode(x) <- "double"

  if (!is.numeric(y) || length(y) != n) {
    abort("`y` must be a numeric vector with one value per row of `x` (%d).", n)
  }
  y <- as.double(y)
  bad_y <- switch(family,
    gaussian = !is.finite(y),
    bernoulli = is.na(y) | !(y %in% c(0, 1)),
    poisson = !is.finite(y) | y < 0 | y != floor(y)
  )
  if (any(bad_y)) {
    rule <- switch(family,
      gaussian = "finite",
      bernoulli = "0 or 1",
      poisson = "a nonnegative whole number"
    )
    abort("`y[%d]` must be %s for the %s family.", which(bad_y)[1], rule, family)
  }

  if (!is.null(offset)) {
    if (!is.numeric(offset) || length(offset) != n || !all(is.finite(offset))) {
      abort("`offset` must be NULL or a finite numeric vector of length %d.", n)
    }
    offset <- as.double(offset)
  }

  smooths <- check_smooths(smooths, p)
  penalized <- penalized_columns(smooths, p)

  if (!is.numeric(fixed_prior_sd) || !(length(fixed_prior_sd) %in% c(1, p))) {
    abort("`fixed_prior_sd` must be a numeric vector of length 1 or %d.", p)
  }
  fixed_prior_sd <- rep_len(as.double(fixed_prior_sd), p)
  precision <- 1 / fixed_prior_sd^2
  valid_sd <- is.finite(fixed_prior_sd) & fixed_prior_sd > 0 & is.finite(precision) & precision > 0
  bad_sd <- !penalized & !valid_sd
  if (any(bad_sd)) {
    abort(
      "`fixed_prior_sd[%d]` must be finite and positive with a finite positive precision.",
      which(bad_sd)[1]
    )
  }

  if (family == "gaussian") {
    if (is.null(sigma)) {
      abort("`sigma` is required for the gaussian family.")
    }
    sigma <- check_number(sigma, "sigma")
    if (sigma <= 0) {
      abort("`sigma` must be positive.")
    }
  } else if (!is.null(sigma)) {
    abort("`sigma` must be NULL for the %s family.", family)
  }

  structure(
    list(
      x = x, y = y, family = family, offset = offset, smooths = smooths,
      fixed_prior_sd = fixed_prior_sd, sigma = sigma
    ),
    class = "tj_model"
  )
}

check_smooths <- function(smooths, p) {
  empty <- data.frame(start = double(), rank = double(), lambda = double())
  if (is.null(smooths)) {
    return(empty)
  }
  if (!is.data.frame(smooths) || !all(c("start", "rank", "lambda") %in% names(smooths))) {
    abort("`smooths` must be NULL or a data frame with columns `start`, `rank` and `lambda`.")
  }
  smooths <- data.frame(
    start = smooths$start, rank = smooths$rank, lambda = smooths$lambda
  )
  for (j in seq_len(nrow(smooths))) {
    start <- smooths$start[j]
    rank <- smooths$rank[j]
    if (!is_whole(start, 1, p)) {
      abort("`smooths$start[%d]` must be a whole number between 1 and %d.", j, p)
    }
    if (!is_whole(rank, 1, p - start + 1)) {
      abort("`smooths$rank[%d]` must be a whole number between 1 and %d.", j, p - start + 1)
    }
    lambda <- smooths$lambda[j]
    if (!is.numeric(lambda) || !is.finite(lambda) || lambda <= 0) {
      abort("`smooths$lambda[%d]` must be finite and positive.", j)
    }
  }
  smooths[] <- lapply(smooths, as.double)
  if (anyDuplicated(unlist(Map(seq, smooths$start, length.out = smooths$rank)))) {
    abort("The penalized ranges in `smooths` must not overlap.")
  }
  smooths
}

penalized_columns <- function(smooths, p) {
  seq_len(p) %in% unlist(Map(seq, smooths$start, length.out = smooths$rank))
}

# The list that the C glue (fill_model in src/init.c) reads; the one place
# where 1 based smooth starts become 0 based.
engine_model <- function(model) {
  list(
    family = match(model$family, c("gaussian", "bernoulli", "poisson")) - 1L,
    y = model$y,
    x = model$x,
    offset = model$offset,
    smooth_start = model$smooths$start - 1,
    smooth_rank = model$smooths$rank,
    lambda = model$smooths$lambda,
    fixed_prior_sd = model$fixed_prior_sd,
    sigma = if (is.null(model$sigma)) NaN else model$sigma
  )
}

coef_names <- function(model) {
  names <- colnames(model$x)
  if (is.null(names) || !all(nzchar(names)) || anyDuplicated(names)) {
    names <- paste0("beta[", seq_len(ncol(model$x)), "]")
  }
  names
}

#' @export
print.tj_model <- function(x, ...) {
  cat(sprintf(
    "<tj_model> %s family, %d observations, %d coefficients\n",
    x$family, nrow(x$x), ncol(x$x)
  ))
  if (nrow(x$smooths) > 0) {
    cat("Penalized ranges:\n")
    ranges <- data.frame(
      columns = sprintf("%g to %g", x$smooths$start, x$smooths$start + x$smooths$rank - 1),
      lambda = x$smooths$lambda
    )
    print(ranges, row.names = FALSE)
  } else {
    cat("No penalized ranges.\n")
  }
  if (!is.null(x$offset)) {
    cat("With an offset.\n")
  }
  if (!is.null(x$sigma)) {
    cat(sprintf("Residual sd: %g\n", x$sigma))
  }
  invisible(x)
}
