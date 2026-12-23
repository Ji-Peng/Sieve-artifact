/*
 * x86-64 AVX2 vectorized sparse challenge inner product.
 *
 * Lazy 32-bit signed accumulation bound:
 * Each row entry lies in [0, q - 1] with q = 8380417. Summing up to 255
 * signed entries yields |acc| <= 255 * 8380416 = 2,137,006,080 <=
 * INT32_MAX - 2^22 = 2,143,289,343. Centered 2^23 reduction
 *   k = (acc + 2^22) >> 23,  r = acc - k * q
 * satisfies |r| <= 8191 * 255 + 2^22 = 6,283,009 < q, so one conditional
 * addition of q for negative r yields the canonical value in [0, q).
 * Sign application uses branchless two's-complement negation
 *   (row ^ neg_mask) - neg_mask
 * to avoid branch mispredictions on uniform random SampleInBall signs.
 */

#include "sparse.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m256i sparse_avx2_reduce32(__m256i a, __m256i v_half,
                                           __m256i v_q)
{
    __m256i k = _mm256_srai_epi32(_mm256_add_epi32(a, v_half), 23);
    return _mm256_sub_epi32(a, _mm256_mullo_epi32(k, v_q));
}

static inline __m256i sparse_avx2_canon(__m256i a, __m256i v_half,
                                        __m256i v_q)
{
    __m256i r = sparse_avx2_reduce32(a, v_half, v_q);
    __m256i mask = _mm256_srai_epi32(r, 31);
    return _mm256_add_epi32(r, _mm256_and_si256(mask, v_q));
}

void sparse_inner_product_avx2(uint32_t *out, const sparse_challenge_t *sc,
                               const uint32_t *G, size_t L)
{
    const __m256i v_half = _mm256_set1_epi32(1 << 22);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (sc == NULL || sc->tau == 0) {
        memset(out, 0, L * sizeof(uint32_t));
        return;
    }

    /* 32-slot strips (4 YMM accumulators). */
    for (; j + 32 <= L; j += 32) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        size_t t;

        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            const uint32_t *row;
            __m256i v_neg, r0, r1, r2, r3;

            if (s == 0) {
                continue;
            }
            if (t == 255U) {
                a0 = sparse_avx2_reduce32(a0, v_half, v_q);
                a1 = sparse_avx2_reduce32(a1, v_half, v_q);
                a2 = sparse_avx2_reduce32(a2, v_half, v_q);
                a3 = sparse_avx2_reduce32(a3, v_half, v_q);
            }
            row = G + (size_t)sc->pos[t] * L + j;
            v_neg = _mm256_set1_epi32((s < 0) ? -1 : 0);
            r0 = _mm256_loadu_si256((const __m256i *)(row + 0));
            r1 = _mm256_loadu_si256((const __m256i *)(row + 8));
            r2 = _mm256_loadu_si256((const __m256i *)(row + 16));
            r3 = _mm256_loadu_si256((const __m256i *)(row + 24));
            a0 = _mm256_add_epi32(
                a0, _mm256_sub_epi32(_mm256_xor_si256(r0, v_neg), v_neg));
            a1 = _mm256_add_epi32(
                a1, _mm256_sub_epi32(_mm256_xor_si256(r1, v_neg), v_neg));
            a2 = _mm256_add_epi32(
                a2, _mm256_sub_epi32(_mm256_xor_si256(r2, v_neg), v_neg));
            a3 = _mm256_add_epi32(
                a3, _mm256_sub_epi32(_mm256_xor_si256(r3, v_neg), v_neg));
        }

        _mm256_storeu_si256((__m256i *)(out + j + 0),
                            sparse_avx2_canon(a0, v_half, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 8),
                            sparse_avx2_canon(a1, v_half, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 16),
                            sparse_avx2_canon(a2, v_half, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 24),
                            sparse_avx2_canon(a3, v_half, v_q));
    }

    for (; j + 8 <= L; j += 8) {
        __m256i a0 = _mm256_setzero_si256();
        size_t t;

        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            __m256i v_neg, r0;

            if (s == 0) {
                continue;
            }
            if (t == 255U) {
                a0 = sparse_avx2_reduce32(a0, v_half, v_q);
            }
            v_neg = _mm256_set1_epi32((s < 0) ? -1 : 0);
            r0 = _mm256_loadu_si256(
                (const __m256i *)(G + (size_t)sc->pos[t] * L + j));
            a0 = _mm256_add_epi32(
                a0, _mm256_sub_epi32(_mm256_xor_si256(r0, v_neg), v_neg));
        }
        _mm256_storeu_si256((__m256i *)(out + j),
                            sparse_avx2_canon(a0, v_half, v_q));
    }

    if (j < L) {
        size_t tail = L - j;
        __m256i tmask =
            _mm256_cmpgt_epi32(_mm256_set1_epi32((int32_t)tail),
                               _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256i a0 = _mm256_setzero_si256();
        size_t t;

        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            __m256i v_neg, r0;

            if (s == 0) {
                continue;
            }
            if (t == 255U) {
                a0 = sparse_avx2_reduce32(a0, v_half, v_q);
            }
            v_neg = _mm256_set1_epi32((s < 0) ? -1 : 0);
            r0 = _mm256_maskload_epi32(
                (const int *)(G + (size_t)sc->pos[t] * L + j), tmask);
            a0 = _mm256_add_epi32(
                a0, _mm256_sub_epi32(_mm256_xor_si256(r0, v_neg), v_neg));
        }
        _mm256_maskstore_epi32((int *)(out + j), tmask,
                               sparse_avx2_canon(a0, v_half, v_q));
    }
}

#endif /* __x86_64__ */
