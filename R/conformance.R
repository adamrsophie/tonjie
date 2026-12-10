# Internal wrappers around the engine functions that the conformance suite
# needs in isolation (spec v1 sections 9 and 10), and a reader for the fixture
# text format (spec v1 section 14.1).

# IMH state indices s_1..s_m from log weights `a`, thresholds `b` and the
# initial log weight `a0`.
imh_indices <- function(a, b, a0, engine = c("rust", "cpp"), scan = c("serial", "parallel"),
                        threads = 1) {
  engine <- match.arg(engine)
  method <- match(match.arg(scan), c("serial", "parallel")) - 1L
  .Call(C_imh_indices, engine, as.double(a), as.double(b), as.double(a0), method,
        as.double(threads))
}

# The first n uniforms or normals of the stream (seed, chain, candidate,
# purpose). The seed is given as two 32 bit words, seed = seed_hi * 2^32 +
# seed_lo, so that every 64 bit seed is reachable.
uniforms <- function(n, seed_lo, seed_hi = 0, chain = 0, candidate = 0, purpose = 0,
                     engine = c("rust", "cpp")) {
  engine <- match.arg(engine)
  .Call(C_uniforms, engine, as.double(seed_lo), as.double(seed_hi), as.double(chain),
        as.double(candidate), as.double(purpose), as.double(n))
}

normals <- function(n, seed_lo, seed_hi = 0, chain = 0, candidate = 0, purpose = 0,
                    engine = c("rust", "cpp")) {
  engine <- match.arg(engine)
  .Call(C_normals, engine, as.double(seed_lo), as.double(seed_hi), as.double(chain),
        as.double(candidate), as.double(purpose), as.double(n))
}

# Reads a fixture file into a named list of numeric vectors. Each record is
# `key count v1 ... vcount`; `#` lines are comments. Numbers are parsed with
# C strtod (see C_parse_doubles in src/init.c) because as.numeric() can be
# one ulp off. The raw tokens are kept in the attribute "tokens" so that
# callers can confirm the parse is exact.
read_fixture <- function(path) {
  lines <- readLines(path)
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  fields <- strsplit(lines, " ", fixed = TRUE)
  keys <- vapply(fields, `[[`, character(1), 1)
  tokens <- lapply(fields, function(f) f[-(1:2)])
  counts <- vapply(fields, function(f) as.numeric(f[2]), numeric(1))
  bad <- lengths(tokens) != counts
  if (any(bad)) {
    abort("Fixture record `%s` in %s has the wrong count.", keys[bad][1], basename(path))
  }
  names(tokens) <- keys
  out <- lapply(tokens, function(t) .Call(C_parse_doubles, t))
  attr(out, "tokens") <- tokens
  out
}
