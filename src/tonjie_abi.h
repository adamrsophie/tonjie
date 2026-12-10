/*
 * tonjie_abi.h: the C ABI shared by the tonjie engines (tonjie-rs, tonjie-cpp)
 * and the R glue. Semantics are defined normatively by spec/spec-v1.md
 * ("tonjie spec v1"); this header only fixes names, types, and layouts.
 *
 * Conventions for every field below:
 *   all floating point values are IEEE 754 binary64 (double);
 *   indices are 0 based; matrices are column major unless stated otherwise;
 *   "length L" is the number of elements the pointer must address;
 *   the caller owns and allocates every buffer; engines never free memory
 *   they did not allocate and never retain pointers after a call returns.
 */
#ifndef TONJIE_ABI_H
#define TONJIE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TJ_ABI_VERSION 1u  /* binary layout of the structs and function table below */
#define TJ_SPEC_VERSION 1u /* model and algorithm semantics: tonjie spec v1 */

/* Status codes returned by every engine function (spec section 13). */
typedef uint32_t tj_status;
#define TJ_OK 0u            /* success */
#define TJ_E_ABI 1u         /* abi_version of a struct differs from TJ_ABI_VERSION */
#define TJ_E_INVALID 2u     /* an input violates a validation rule */
#define TJ_E_NUMERICAL 3u   /* Newton failure, Cholesky failure, or non-finite initial log weight */
#define TJ_E_UNSUPPORTED 4u /* unknown spec_version, family, or scan method */
#define TJ_E_INTERNAL 5u    /* allocation failure, thread failure, or a caught panic or exception */

/* Families (tj_model.family). */
#define TJ_FAMILY_GAUSSIAN 0u  /* identity link, known sigma */
#define TJ_FAMILY_BERNOULLI 1u /* logit link */
#define TJ_FAMILY_POISSON 2u   /* log link */

/* Scan methods (tj_sampler_config.scan_method and imh_indices). */
#define TJ_SCAN_SERIAL 0u   /* serial loop */
#define TJ_SCAN_PARALLEL 1u /* chunked parallel prefix scan */

/* Random stream purposes (counter word 3, spec section 10). */
#define TJ_PURPOSE_COMPONENT 0u /* uniform index 0: defensive component selection */
#define TJ_PURPOSE_PROPOSAL 1u  /* normals 0..p+nu-1: proposal draw */
#define TJ_PURPOSE_ACCEPT 2u    /* uniform index 0: Metropolis Hastings uniform */

/* Limits. */
#define TJ_MAX_DRAWS 2147483646u /* largest n_draws (M); state values fit int32_t */

/* Indices into tj_fit_output.timing. */
#define TJ_TIMING_REFERENCE 0 /* Newton iterations and Cholesky */
#define TJ_TIMING_PROPOSAL 1  /* candidate draws and log q */
#define TJ_TIMING_TARGET 2    /* log target of all candidates */
#define TJ_TIMING_ACCEPT 3    /* MH uniforms, thresholds, and scan */
#define TJ_N_TIMING 4

/* Model: data, design, and fixed hyperparameters (spec sections 2 to 4). */
typedef struct tj_model {
    uint32_t abi_version;          /* must equal TJ_ABI_VERSION */
    uint32_t spec_version;         /* must equal TJ_SPEC_VERSION */
    uint32_t family;               /* TJ_FAMILY_* */
    uint64_t n_obs;                /* n >= 1: number of observations */
    uint64_t n_coef;               /* p >= 1: number of coefficients */
    const double *y;               /* length n: responses */
    const double *x;               /* length n*p: design, column major, element (i, k) at x[i + n*k] */
    const double *offset;          /* length n, or NULL meaning all zero: added to the linear predictor */
    uint64_t n_smooth;             /* J >= 0: number of penalized ranges */
    const uint64_t *smooth_start;  /* length J (NULL if J == 0): first penalized column of smooth j */
    const uint64_t *smooth_rank;   /* length J (NULL if J == 0): number of penalized columns of smooth j, >= 1 */
    const double *lambda;          /* length J (NULL if J == 0): prior precision of smooth j, finite and > 0 */
    const double *fixed_prior_sd;  /* length p: prior sd of unpenalized columns; entries of penalized columns never read */
    double sigma;                  /* Gaussian residual sd, finite and > 0; ignored for other families */
} tj_model;

/* Sampler settings (spec sections 6 to 9). */
typedef struct tj_sampler_config {
    uint32_t abi_version;          /* must equal TJ_ABI_VERSION */
    uint64_t seed;                 /* Philox key: k0 = low 32 bits, k1 = high 32 bits */
    uint64_t n_chains;             /* C, 1 <= C <= 2^32 - 1: independent chains */
    uint64_t n_draws;              /* M, 1 <= M <= TJ_MAX_DRAWS: candidates per chain */
    uint64_t n_threads;            /* worker threads; 0 means 1; never changes results */
    uint32_t scan_method;          /* TJ_SCAN_* */
    uint64_t nu;                   /* Student t degrees of freedom, integer >= 1, p + nu <= 2^32 */
    double defensive_weight;       /* eps, finite, 0 <= eps < 1 */
    double defensive_scale;        /* c, finite, c >= 1 */
    uint64_t max_newton_iter;      /* >= 1; recommended 100 */
    double newton_tol;             /* Newton decrement tolerance, finite and > 0; recommended 1e-10 */
} tj_sampler_config;

/* Fit results; every pointer is caller allocated with the stated length (spec section 12). */
typedef struct tj_fit_output {
    double *candidates;            /* length C*(M+1)*p: point (ch, i) coefficient k at ((ch*(M+1)) + i)*p + k; i = 0 is the mode */
    double *log_target;            /* length C*(M+1): L at point (ch, i), offset ch*(M+1) + i */
    double *log_q;                 /* length C*(M+1): log q at point (ch, i), offset ch*(M+1) + i, spec constant convention */
    int32_t *state;                /* length C*M: s_t of chain ch at offset ch*M + (t - 1), values in 0..M */
    double *mode;                  /* length p: Newton mode beta_hat */
    uint64_t *n_accepted;          /* length C: per chain, number of t with s_t == t */
    double timing[TJ_N_TIMING];    /* written by the engine: wall clock seconds per phase, TJ_TIMING_* order */
    uint64_t newton_iterations;    /* written by the engine: Newton steps taken */
    char *error_message;           /* length error_capacity, or NULL if error_capacity == 0: NUL terminated message */
    size_t error_capacity;         /* bytes available in error_message, including the NUL */
} tj_fit_output;

/* Engine function table. Every function is reentrant and never lets a Rust
 * panic or C++ exception escape; such failures return TJ_E_INTERNAL. */
typedef struct tj_engine {
    uint32_t abi_version;          /* TJ_ABI_VERSION the engine was built against; check before use */
    const char *name;              /* static NUL terminated string: "rust" or "cpp" */
    const char *version;           /* static NUL terminated string: engine version, for example "0.1.0" */

    /* Log target L at n_points points; theta has length n_points*p, point j
     * coefficient k at theta[j*p + k]; out has length n_points. Single threaded. */
    tj_status (*log_target)(const tj_model *model, const double *theta, uint64_t n_points,
                            double *out, char *error_message, size_t error_capacity);

    /* Full fit: mode, proposal draws, log weights, and IMH states for every chain. */
    tj_status (*fit)(const tj_model *model, const tj_sampler_config *config, tj_fit_output *output);

    /* IMH state indices from precomputed weights: a[t-1], b[t-1] belong to
     * candidate t (length m each), a0 is the initial log weight, out has
     * length m and receives s_1..s_m. method is TJ_SCAN_*. */
    tj_status (*imh_indices)(const double *a, const double *b, double a0, uint64_t m,
                             uint32_t method, uint64_t n_threads, int32_t *out);

    /* First n uniforms of the stream (seed, chain, candidate, purpose); out has length n. */
    tj_status (*uniforms)(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose,
                          uint64_t n, double *out);

    /* First n standard normals (Box Muller) of the same stream; out has length n. */
    tj_status (*normals)(uint64_t seed, uint32_t chain, uint32_t candidate, uint32_t purpose,
                         uint64_t n, double *out);
} tj_engine;

/* Entry points. Each engine library defines exactly one; the returned table
 * has static lifetime. */
const tj_engine *tj_engine_rust(void);
const tj_engine *tj_engine_cpp(void);

#ifdef __cplusplus
}
#endif

#endif /* TONJIE_ABI_H */
