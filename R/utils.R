# Input checks shared by the exported functions. Each raises an error whose
# message names the offending argument.

abort <- function(...) {
  stop(sprintf(...), call. = FALSE)
}

is_whole <- function(x, min = 0, max = 2^53 - 1) {
  is.numeric(x) && length(x) == 1 && !is.na(x) && x == floor(x) && x >= min && x <= max
}

check_whole <- function(x, name, min = 0, max = 2^53 - 1) {
  if (!is_whole(x, min, max)) {
    abort("`%s` must be a single whole number between %s and %s.", name,
          format(min, scientific = FALSE), format(max, scientific = FALSE))
  }
  as.double(x)
}

check_number <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x)) {
    abort("`%s` must be a single finite number.", name)
  }
  as.double(x)
}
