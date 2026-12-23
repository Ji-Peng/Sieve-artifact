/*
 * Runtime/compile-time dispatch wrappers for polynomial gate kernels.
 */

#include "gate.h"

void gate_eval_horner(uint32_t *out, const uint32_t *H, const uint32_t *u,
                      size_t D, size_t L)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            gate_eval_horner_avx512(out, H, u, D, L);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            gate_eval_horner_avx2(out, H, u, D, L);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            gate_eval_horner_neon(out, H, u, D, L);
            return;
#endif
        default:
            gate_eval_horner_ref(out, H, u, D, L);
            return;
    }
}

int gate_convert_powers(uint32_t *H, const uint32_t *P,
                        const uint32_t *xi_powers, size_t D, size_t L)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return gate_convert_powers_avx512(H, P, xi_powers, D, L);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return gate_convert_powers_avx2(H, P, xi_powers, D, L);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return gate_convert_powers_neon(H, P, xi_powers, D, L);
#endif
        default:
            return gate_convert_powers_ref(H, P, xi_powers, D, L);
    }
}
