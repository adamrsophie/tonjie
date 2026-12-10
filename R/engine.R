#' Engines compiled into tonjie
#'
#' Lists the two compute engines with their versions and the version of the
#' C interface each was built against.
#'
#' @return A data frame with columns `engine`, `version` and `abi_version`.
#' @export
#' @examples
#' tj_engines()
tj_engines <- function() {
  info <- lapply(c("rust", "cpp"), function(engine) .Call(C_engine_info, engine))
  data.frame(
    engine = vapply(info, `[[`, character(1), "name"),
    version = vapply(info, `[[`, character(1), "version"),
    abi_version = vapply(info, `[[`, integer(1), "abi_version")
  )
}
