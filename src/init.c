/*
 * init.c: the .Call glue between R and the tonjie engines.
 *
 * Every routine takes the engine name ("rust" or "cpp") as its first
 * argument, picks that engine's function table, converts R vectors into the
 * structs of tonjie_abi.h, allocates every buffer with R, calls the engine,
 * and turns a status other than TJ_OK into an R error. The engines validate
 * every value again (spec section 3); this file checks what they cannot see:
 * that each buffer has the length the struct claims. Engines never call back
 * into R, so no R API is used while an engine runs.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include "tonjie_abi.h"

#define ERROR_CAPACITY 1024
/* 2^53: integer valued doubles below it convert to uint64_t exactly. */
#define MAX_EXACT 9007199254740992.0
/* 2^32: limit for the 32 bit stream words. */
#define MAX_U32 4294967296.0

static const char *status_name(tj_status status)
{
    switch (status) {
    case TJ_OK:
        return "TJ_OK";
    case TJ_E_ABI:
        return "TJ_E_ABI";
    case TJ_E_INVALID:
        return "TJ_E_INVALID";
    case TJ_E_NUMERICAL:
        return "TJ_E_NUMERICAL";
    case TJ_E_UNSUPPORTED:
        return "TJ_E_UNSUPPORTED";
    case TJ_E_INTERNAL:
        return "TJ_E_INTERNAL";
    default:
        return "unknown status";
    }
}

static const tj_engine *get_engine(SEXP name)
{
    const tj_engine *engine = NULL;
    const char *s;

    if (!isString(name) || XLENGTH(name) != 1 || STRING_ELT(name, 0) == NA_STRING)
        error("engine must be a single string");
    s = CHAR(STRING_ELT(name, 0));
    if (strcmp(s, "rust") == 0)
        engine = tj_engine_rust();
    else if (strcmp(s, "cpp") == 0)
        engine = tj_engine_cpp();
    else
        error("unknown engine '%s'", s);
    if (engine == NULL || engine->abi_version != TJ_ABI_VERSION)
        error("the %s engine was built for a different ABI version (expected %u)", s,
              (unsigned) TJ_ABI_VERSION);
    return engine;
}

static void check_status(const tj_engine *engine, tj_status status, const char *message)
{
    if (status == TJ_OK)
        return;
    if (message != NULL && message[0] != '\0')
        error("%s engine failed with %s: %s", engine->name, status_name(status), message);
    error("%s engine failed with %s", engine->name, status_name(status));
}

/* A double that is integer valued and lies in [0, limit). */
static uint64_t as_count(SEXP x, const char *what, double limit)
{
    double v;

    if (!isReal(x) || XLENGTH(x) != 1)
        error("%s must be a single double", what);
    v = REAL(x)[0];
    if (!(v >= 0 && v < limit && v == floor(v)))
        error("%s must be an integer value in [0, %.0f)", what, limit);
    return (uint64_t) v;
}

static SEXP list_elt(SEXP list, const char *name)
{
    SEXP names = getAttrib(list, R_NamesSymbol);
    R_xlen_t i;

    if (TYPEOF(list) != VECSXP || names == R_NilValue)
        error("expected a named list");
    for (i = 0; i < XLENGTH(list); i++) {
        if (strcmp(CHAR(STRING_ELT(names, i)), name) == 0)
            return VECTOR_ELT(list, i);
    }
    error("missing list element '%s'", name);
    return R_NilValue; /* not reached */
}

static const double *real_vector(SEXP x, R_xlen_t length, const char *what)
{
    if (!isReal(x) || XLENGTH(x) != length)
        error("%s must be a double vector of length %.0f", what, (double) length);
    return REAL(x);
}

/* Converts a double vector of counts to a uint64_t buffer allocated by R. */
static const uint64_t *count_vector(SEXP x, R_xlen_t length, const char *what)
{
    const double *v = real_vector(x, length, what);
    uint64_t *out = (uint64_t *) R_alloc(length > 0 ? (size_t) length : 1, sizeof(uint64_t));
    R_xlen_t i;

    for (i = 0; i < length; i++) {
        if (!(v[i] >= 0 && v[i] < MAX_EXACT && v[i] == floor(v[i])))
            error("%s must hold integer values in [0, 2^53)", what);
        out[i] = (uint64_t) v[i];
    }
    return out;
}

/*
 * Fills a tj_model from the list built by the R function engine_model():
 * family (integer code), y, x (double matrix), offset (NULL or double),
 * smooth_start (0 based), smooth_rank, lambda, fixed_prior_sd, sigma.
 */
static void fill_model(SEXP m, tj_model *model)
{
    SEXP family = list_elt(m, "family");
    SEXP x = list_elt(m, "x");
    SEXP offset = list_elt(m, "offset");
    SEXP lambda = list_elt(m, "lambda");
    SEXP dim = getAttrib(x, R_DimSymbol);
    R_xlen_t n, p, n_smooth;

    if (!isInteger(family) || XLENGTH(family) != 1 || INTEGER(family)[0] < 0)
        error("family must be a nonnegative integer code");
    if (!isReal(x) || !isInteger(dim) || XLENGTH(dim) != 2)
        error("x must be a double matrix");
    n = INTEGER(dim)[0];
    p = INTEGER(dim)[1];
    if (!isReal(lambda))
        error("lambda must be a double vector");
    n_smooth = XLENGTH(lambda);

    memset(model, 0, sizeof(*model));
    model->abi_version = TJ_ABI_VERSION;
    model->spec_version = TJ_SPEC_VERSION;
    model->family = (uint32_t) INTEGER(family)[0];
    model->n_obs = (uint64_t) n;
    model->n_coef = (uint64_t) p;
    model->y = real_vector(list_elt(m, "y"), n, "y");
    model->x = REAL(x);
    model->offset = isNull(offset) ? NULL : real_vector(offset, n, "offset");
    model->n_smooth = (uint64_t) n_smooth;
    if (n_smooth > 0) {
        model->smooth_start = count_vector(list_elt(m, "smooth_start"), n_smooth, "smooth_start");
        model->smooth_rank = count_vector(list_elt(m, "smooth_rank"), n_smooth, "smooth_rank");
        model->lambda = REAL(lambda);
    }
    model->fixed_prior_sd = real_vector(list_elt(m, "fixed_prior_sd"), p, "fixed_prior_sd");
    model->sigma = real_vector(list_elt(m, "sigma"), 1, "sigma")[0];
}

static SEXP C_engine_info(SEXP engine_name)
{
    const tj_engine *engine = get_engine(engine_name);
    const char *names[] = {"name", "version", "abi_version", ""};
    SEXP out = PROTECT(mkNamed(VECSXP, names));

    SET_VECTOR_ELT(out, 0, mkString(engine->name));
    SET_VECTOR_ELT(out, 1, mkString(engine->version));
    SET_VECTOR_ELT(out, 2, ScalarInteger((int) engine->abi_version));
    UNPROTECT(1);
    return out;
}

static SEXP C_log_target(SEXP engine_name, SEXP model_list, SEXP theta)
{
    const tj_engine *engine = get_engine(engine_name);
    tj_model model;
    char message[ERROR_CAPACITY];
    R_xlen_t n_points;
    tj_status status;
    SEXP out;

    fill_model(model_list, &model);
    if (model.n_coef == 0)
        error("x must have at least one column");
    if (!isReal(theta) || XLENGTH(theta) % (R_xlen_t) model.n_coef != 0)
        error("theta must be a double vector whose length is a multiple of n_coef");
    n_points = XLENGTH(theta) / (R_xlen_t) model.n_coef;
    out = PROTECT(allocVector(REALSXP, n_points));
    message[0] = '\0';
    status = engine->log_target(&model, REAL(theta), (uint64_t) n_points, REAL(out), message,
                                sizeof(message));
    check_status(engine, status, message);
    UNPROTECT(1);
    return out;
}

static SEXP C_fit(SEXP engine_name, SEXP model_list, SEXP config_list)
{
    const tj_engine *engine = get_engine(engine_name);
    const char *names[] = {"candidates", "log_target", "log_q", "state", "mode", "n_accepted",
                           "timing", "newton_iterations", ""};
    tj_model model;
    tj_sampler_config config;
    tj_fit_output output;
    char message[ERROR_CAPACITY];
    double n_points;
    R_xlen_t n_chains, n_draws, p, i;
    tj_status status;
    SEXP out, scan_method;

    fill_model(model_list, &model);
    memset(&config, 0, sizeof(config));
    config.abi_version = TJ_ABI_VERSION;
    config.seed = as_count(list_elt(config_list, "seed"), "seed", MAX_EXACT);
    config.n_chains = as_count(list_elt(config_list, "chains"), "chains", MAX_EXACT);
    config.n_draws = as_count(list_elt(config_list, "draws"), "draws", MAX_EXACT);
    config.n_threads = as_count(list_elt(config_list, "threads"), "threads", MAX_EXACT);
    scan_method = list_elt(config_list, "scan_method");
    if (!isInteger(scan_method) || XLENGTH(scan_method) != 1 || INTEGER(scan_method)[0] < 0)
        error("scan_method must be a nonnegative integer code");
    config.scan_method = (uint32_t) INTEGER(scan_method)[0];
    config.nu = as_count(list_elt(config_list, "nu"), "nu", MAX_EXACT);
    config.defensive_weight =
        real_vector(list_elt(config_list, "defensive_weight"), 1, "defensive_weight")[0];
    config.defensive_scale =
        real_vector(list_elt(config_list, "defensive_scale"), 1, "defensive_scale")[0];
    config.max_newton_iter =
        as_count(list_elt(config_list, "max_newton_iter"), "max_newton_iter", MAX_EXACT);
    config.newton_tol = real_vector(list_elt(config_list, "newton_tol"), 1, "newton_tol")[0];

    /* Buffer sizes: refuse anything R cannot allocate before multiplying in R_xlen_t. */
    n_points = (double) config.n_chains * ((double) config.n_draws + 1.0);
    if (n_points * (double) model.n_coef > (double) R_XLEN_T_MAX)
        error("the output of %.0f chains of %.0f draws does not fit in an R vector",
              (double) config.n_chains, (double) config.n_draws);
    n_chains = (R_xlen_t) config.n_chains;
    n_draws = (R_xlen_t) config.n_draws;
    p = (R_xlen_t) model.n_coef;

    out = PROTECT(mkNamed(VECSXP, names));
    SET_VECTOR_ELT(out, 0, allocVector(REALSXP, n_chains * (n_draws + 1) * p));
    SET_VECTOR_ELT(out, 1, allocVector(REALSXP, n_chains * (n_draws + 1)));
    SET_VECTOR_ELT(out, 2, allocVector(REALSXP, n_chains * (n_draws + 1)));
    SET_VECTOR_ELT(out, 3, allocVector(INTSXP, n_chains * n_draws));
    SET_VECTOR_ELT(out, 4, allocVector(REALSXP, p));
    SET_VECTOR_ELT(out, 5, allocVector(REALSXP, n_chains));
    SET_VECTOR_ELT(out, 6, allocVector(REALSXP, TJ_N_TIMING));

    memset(&output, 0, sizeof(output));
    output.candidates = REAL(VECTOR_ELT(out, 0));
    output.log_target = REAL(VECTOR_ELT(out, 1));
    output.log_q = REAL(VECTOR_ELT(out, 2));
    output.state = INTEGER(VECTOR_ELT(out, 3));
    output.mode = REAL(VECTOR_ELT(out, 4));
    output.n_accepted = (uint64_t *) R_alloc((size_t) n_chains, sizeof(uint64_t));
    output.error_message = message;
    output.error_capacity = sizeof(message);
    message[0] = '\0';

    status = engine->fit(&model, &config, &output);
    check_status(engine, status, message);

    for (i = 0; i < n_chains; i++)
        REAL(VECTOR_ELT(out, 5))[i] = (double) output.n_accepted[i];
    for (i = 0; i < TJ_N_TIMING; i++)
        REAL(VECTOR_ELT(out, 6))[i] = output.timing[i];
    SET_VECTOR_ELT(out, 7, ScalarReal((double) output.newton_iterations));
    UNPROTECT(1);
    return out;
}

static SEXP C_imh_indices(SEXP engine_name, SEXP a, SEXP b, SEXP a0, SEXP method,
                          SEXP threads)
{
    const tj_engine *engine = get_engine(engine_name);
    R_xlen_t m;
    tj_status status;
    SEXP out;

    if (!isReal(a) || !isReal(b) || XLENGTH(a) != XLENGTH(b))
        error("a and b must be double vectors of the same length");
    if (!isInteger(method) || XLENGTH(method) != 1 || INTEGER(method)[0] < 0)
        error("method must be a nonnegative integer code");
    m = XLENGTH(a);
    out = PROTECT(allocVector(INTSXP, m));
    status = engine->imh_indices(REAL(a), REAL(b), real_vector(a0, 1, "a0")[0], (uint64_t) m,
                                 (uint32_t) INTEGER(method)[0],
                                 as_count(threads, "threads", MAX_EXACT), INTEGER(out));
    check_status(engine, status, NULL);
    UNPROTECT(1);
    return out;
}

/*
 * Shared body of C_uniforms and C_normals. The seed arrives as two 32 bit
 * words (seed = hi * 2^32 + lo) so that every 64 bit seed is reachable.
 */
static SEXP stream(SEXP engine_name, SEXP seed_lo, SEXP seed_hi, SEXP chain, SEXP candidate,
                   SEXP purpose, SEXP n, int normal)
{
    const tj_engine *engine = get_engine(engine_name);
    uint64_t seed = as_count(seed_lo, "seed_lo", MAX_U32) |
                    (as_count(seed_hi, "seed_hi", MAX_U32) << 32);
    uint32_t ch = (uint32_t) as_count(chain, "chain", MAX_U32);
    uint32_t cand = (uint32_t) as_count(candidate, "candidate", MAX_U32);
    uint32_t purp = (uint32_t) as_count(purpose, "purpose", MAX_U32);
    uint64_t count = as_count(n, "n", (double) R_XLEN_T_MAX);
    tj_status status;
    SEXP out = PROTECT(allocVector(REALSXP, (R_xlen_t) count));

    if (normal)
        status = engine->normals(seed, ch, cand, purp, count, REAL(out));
    else
        status = engine->uniforms(seed, ch, cand, purp, count, REAL(out));
    check_status(engine, status, NULL);
    UNPROTECT(1);
    return out;
}

static SEXP C_uniforms(SEXP engine_name, SEXP seed_lo, SEXP seed_hi, SEXP chain,
                       SEXP candidate, SEXP purpose, SEXP n)
{
    return stream(engine_name, seed_lo, seed_hi, chain, candidate, purpose, n, 0);
}

static SEXP C_normals(SEXP engine_name, SEXP seed_lo, SEXP seed_hi, SEXP chain,
                      SEXP candidate, SEXP purpose, SEXP n)
{
    return stream(engine_name, seed_lo, seed_hi, chain, candidate, purpose, n, 1);
}

/*
 * Parses decimal strings with the C library's strtod, which rounds correctly
 * on the supported platforms. R's own parser can be one ulp off where long
 * double has no extra precision (for example arm64 macOS), and the
 * conformance fixtures need every %.17g value back exactly.
 */
static SEXP C_parse_doubles(SEXP x)
{
    R_xlen_t i, n;
    SEXP out;

    if (!isString(x))
        error("x must be a character vector");
    n = XLENGTH(x);
    out = PROTECT(allocVector(REALSXP, n));
    for (i = 0; i < n; i++) {
        const char *s = CHAR(STRING_ELT(x, i));
        char *end;

        if (STRING_ELT(x, i) == NA_STRING || s[0] == '\0')
            error("element %.0f is not a number", (double) i + 1);
        REAL(out)[i] = strtod(s, &end);
        if (*end != '\0')
            error("element %.0f ('%s') is not a number", (double) i + 1, s);
    }
    UNPROTECT(1);
    return out;
}

/* Casting through void (*)(void) is the portable spelling of a cast between
 * unrelated function pointer types, which DL_FUNC requires. */
#define CALLDEF(name, n) {#name, (DL_FUNC) (void (*)(void)) &name, n}

static const R_CallMethodDef call_methods[] = {
    CALLDEF(C_engine_info, 1),
    CALLDEF(C_log_target, 3),
    CALLDEF(C_fit, 3),
    CALLDEF(C_imh_indices, 6),
    CALLDEF(C_uniforms, 7),
    CALLDEF(C_normals, 7),
    CALLDEF(C_parse_doubles, 1),
    {NULL, NULL, 0}};

void R_init_tonjie(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
