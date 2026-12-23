/*
 * Runtime/compile-time dispatch wrapper for sparse challenge inner
 * products.
 */

#include "sparse.h"

void sparse_inner_product(uint32_t *out, const sparse_challenge_t *sc,
                          const uint32_t *G, size_t L)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            sparse_inner_product_avx512(out, sc, G, L);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            sparse_inner_product_avx2(out, sc, G, L);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            sparse_inner_product_neon(out, sc, G, L);
            return;
#endif
        default:
            sparse_inner_product_ref(out, sc, G, L);
            return;
    }
}
