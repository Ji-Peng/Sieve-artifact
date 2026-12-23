/*
 * x86-64 AVX-512 vectorized sparse challenge inner product.
 */

#include "sparse.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m512i sparse_avx512_reduce32(__m512i a, __m512i v_half,
                                             __m512i v_q)
{
    __m512i k = _mm512_srai_epi32(_mm512_add_epi32(a, v_half), 23);
    return _mm512_sub_epi32(a, _mm512_mullo_epi32(k, v_q));
}

static inline __m512i sparse_avx512_canon(__m512i a, __m512i v_half,
                                          __m512i v_q)
{
    __m512i r = sparse_avx512_reduce32(a, v_half, v_q);
    __m512i mask = _mm512_srai_epi32(r, 31);
    return _mm512_add_epi32(r, _mm512_and_si512(mask, v_q));
}

void sparse_inner_product_avx512(uint32_t *out,
                                 const sparse_challenge_t *sc,
                                 const uint32_t *G, size_t L)
{
    const __m512i v_half = _mm512_set1_epi32(1 << 22);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (sc == NULL || sc->tau == 0) {
        memset(out, 0, L * sizeof(uint32_t));
        return;
    }

    /* 64-slot register-blocked strips (up to 4 ZMM registers). */
    for (; j < L; j += 64) {
        size_t rem = (L - j > 64U) ? 64U : (L - j);
        size_t t;

        if (rem <= 48U && rem > 32U) {
            /* Fast path for L = 46, 47 (ML-DSA-87, ML-DSA-44) in 3 ZMMs.
             */
            __mmask16 k2 = (rem == 48U)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (rem - 32U)) - 1U);
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();

            for (t = 0; t < sc->tau; t++) {
                int8_t s = sc->sign[t];
                const uint32_t *row;
                __m512i v_neg, r0, r1, r2;
                if (s == 0) {
                    continue;
                }
                if (t == 255U) {
                    a0 = sparse_avx512_reduce32(a0, v_half, v_q);
                    a1 = sparse_avx512_reduce32(a1, v_half, v_q);
                    a2 = sparse_avx512_reduce32(a2, v_half, v_q);
                }
                row = G + (size_t)sc->pos[t] * L + j;
                v_neg = _mm512_set1_epi32((s < 0) ? -1 : 0);
                r0 = _mm512_loadu_si512((const void *)(row + 0));
                r1 = _mm512_loadu_si512((const void *)(row + 16));
                r2 = _mm512_maskz_loadu_epi32(k2, row + 32);
                a0 = _mm512_add_epi32(
                    a0,
                    _mm512_sub_epi32(_mm512_xor_si512(r0, v_neg), v_neg));
                a1 = _mm512_add_epi32(
                    a1,
                    _mm512_sub_epi32(_mm512_xor_si512(r1, v_neg), v_neg));
                a2 = _mm512_add_epi32(
                    a2,
                    _mm512_sub_epi32(_mm512_xor_si512(r2, v_neg), v_neg));
            }
            _mm512_storeu_si512((void *)(out + j + 0),
                                sparse_avx512_canon(a0, v_half, v_q));
            _mm512_storeu_si512((void *)(out + j + 16),
                                sparse_avx512_canon(a1, v_half, v_q));
            _mm512_mask_storeu_epi32(out + j + 32, k2,
                                     sparse_avx512_canon(a2, v_half, v_q));
        } else {
            size_t sub;
            for (sub = 0; sub < rem; sub += 16) {
                size_t chunk = (rem - sub > 16U) ? 16U : (rem - sub);
                __mmask16 km = (chunk == 16U)
                                   ? (__mmask16)0xFFFFU
                                   : (__mmask16)((1U << chunk) - 1U);
                __m512i a0 = _mm512_setzero_si512();

                for (t = 0; t < sc->tau; t++) {
                    int8_t s = sc->sign[t];
                    __m512i v_neg, r0;
                    if (s == 0) {
                        continue;
                    }
                    if (t == 255U) {
                        a0 = sparse_avx512_reduce32(a0, v_half, v_q);
                    }
                    v_neg = _mm512_set1_epi32((s < 0) ? -1 : 0);
                    r0 = _mm512_maskz_loadu_epi32(
                        km, G + (size_t)sc->pos[t] * L + j + sub);
                    a0 = _mm512_add_epi32(
                        a0, _mm512_sub_epi32(_mm512_xor_si512(r0, v_neg),
                                             v_neg));
                }
                _mm512_mask_storeu_epi32(
                    out + j + sub, km,
                    sparse_avx512_canon(a0, v_half, v_q));
            }
        }
    }
}

#endif /* __x86_64__ */
