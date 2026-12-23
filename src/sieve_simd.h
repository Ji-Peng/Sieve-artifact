/*
 * Runtime and compile-time SIMD backend selection for Sieve kernels.
 */

#ifndef SIEVE_SIMD_H
#define SIEVE_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SIEVE_BACKEND_AUTO = 0,
    SIEVE_BACKEND_REF = 1,
    SIEVE_BACKEND_AVX2 = 2,
    SIEVE_BACKEND_AVX512 = 3,
    SIEVE_BACKEND_NEON = 4
} sieve_backend_t;

/*
 * Return 1 if the requested concrete backend is compiled into this binary
 * and supported by the current CPU, or 0 otherwise. SIEVE_BACKEND_AUTO and
 * SIEVE_BACKEND_REF are always available.
 */
int sieve_backend_available(sieve_backend_t backend);

/*
 * Return the concrete backend selected by SIEVE_BACKEND_AUTO on the host.
 */
sieve_backend_t sieve_best_backend(void);

/*
 * Set the active backend used by dispatched kernel entry points.
 * Passing SIEVE_BACKEND_AUTO selects sieve_best_backend().
 * Returns 0 on success, or -1 if the requested backend is unavailable.
 */
int sieve_set_backend(sieve_backend_t backend);

/*
 * Return the currently active concrete backend (never SIEVE_BACKEND_AUTO).
 */
sieve_backend_t sieve_get_backend(void);

/*
 * Return a short human-readable name ("ref", "avx2", "avx512", "neon").
 */
const char *sieve_backend_name(sieve_backend_t backend);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_SIMD_H */
