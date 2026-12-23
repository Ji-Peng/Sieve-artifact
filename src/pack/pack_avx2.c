/*
 * x86-64 AVX2 implementation of base-delta w1 share packing/unpacking and
 * 23-bit F_q byte serialization.
 */

#include "pack.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m256i pack_avx2_barrett64(__m256i p_even, __m256i p_odd,
                                          __m256i v_mu, __m256i v_q)
{
    __m256i qe_even = _mm256_srli_epi64(
        _mm256_mul_epu32(_mm256_srli_epi64(p_even, 21), v_mu), 25);
    __m256i qe_odd = _mm256_srli_epi64(
        _mm256_mul_epu32(_mm256_srli_epi64(p_odd, 21), v_mu), 25);
    __m256i r_even =
        _mm256_sub_epi64(p_even, _mm256_mul_epu32(qe_even, v_q));
    __m256i r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epu32(qe_odd, v_q));
    __m256i r =
        _mm256_blend_epi32(r_even, _mm256_slli_epi64(r_odd, 32), 0xAA);
    __m256i d = _mm256_sub_epi32(r, v_q);
    __m256i mask = _mm256_srai_epi32(d, 31);
    return _mm256_add_epi32(d, _mm256_and_si256(mask, v_q));
}

int pack_w1_shares_avx2(uint32_t *out, const uint32_t *w1_shares,
                        size_t n_coeffs, uint32_t delta)
{
    const __m256i v_mu = _mm256_set1_epi64x(8396807LL);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t idx = 0;
    size_t g = 0;

    if (delta != PACK_DELTA_44 && delta != PACK_DELTA_16) {
        return -1;
    }
    if (n_coeffs == 0) {
        return 0;
    }
    if (out == NULL || w1_shares == NULL) {
        return -1;
    }

    if (delta == PACK_DELTA_44) {
        /*
         * 32 input shares -> 8 packed elements per iteration.
         * Within each YMM = [w0..w7], even lanes multiply by (1, 1936) and
         * odd lanes multiply by (44, 85184); adding adjacent 64-bit lanes
         * forms the two 4-term sums per YMM without a 4x4 transpose.
         */
        const __m256i m_even =
            _mm256_setr_epi32(1, 0, 1936, 0, 1, 0, 1936, 0);
        const __m256i m_odd =
            _mm256_setr_epi32(44, 0, 85184, 0, 44, 0, 85184, 0);
        for (; idx + 32 <= n_coeffs; idx += 32, g += 8) {
            __m256i v0 =
                _mm256_loadu_si256((const __m256i *)(w1_shares + idx + 0));
            __m256i v1 =
                _mm256_loadu_si256((const __m256i *)(w1_shares + idx + 8));
            __m256i v2 = _mm256_loadu_si256(
                (const __m256i *)(w1_shares + idx + 16));
            __m256i v3 = _mm256_loadu_si256(
                (const __m256i *)(w1_shares + idx + 24));

            __m256i s0 = _mm256_add_epi64(
                _mm256_mul_epu32(v0, m_even),
                _mm256_mul_epu32(_mm256_srli_epi64(v0, 32), m_odd));
            __m256i s1 = _mm256_add_epi64(
                _mm256_mul_epu32(v1, m_even),
                _mm256_mul_epu32(_mm256_srli_epi64(v1, 32), m_odd));
            __m256i s2 = _mm256_add_epi64(
                _mm256_mul_epu32(v2, m_even),
                _mm256_mul_epu32(_mm256_srli_epi64(v2, 32), m_odd));
            __m256i s3 = _mm256_add_epi64(
                _mm256_mul_epu32(v3, m_even),
                _mm256_mul_epu32(_mm256_srli_epi64(v3, 32), m_odd));

            /* Sum lanes (0+1) into lane 0 of each 128-bit half: g0, g1
             * etc. */
            s0 = _mm256_add_epi64(s0, _mm256_bsrli_epi128(s0, 8));
            s1 = _mm256_add_epi64(s1, _mm256_bsrli_epi128(s1, 8));
            s2 = _mm256_add_epi64(s2, _mm256_bsrli_epi128(s2, 8));
            s3 = _mm256_add_epi64(s3, _mm256_bsrli_epi128(s3, 8));

            /*
             * Now s0 has [g0, *, g1, *], s1 has [g2, *, g3, *],
             * s2 has [g4, *, g5, *], s3 has [g6, *, g7, *].
             * Pack even outputs [g0, g2, g4, g6] and odd [g1, g3, g5, g7]:
             */
            __m256i p02_13 = _mm256_unpacklo_epi64(s0, s1);
            __m256i p46_57 = _mm256_unpacklo_epi64(s2, s3);
            __m256i p_even =
                _mm256_permute2x128_si256(p02_13, p46_57, 0x20);
            __m256i p_odd =
                _mm256_permute2x128_si256(p02_13, p46_57, 0x31);

            _mm256_storeu_si256(
                (__m256i *)(out + g),
                pack_avx2_barrett64(p_even, p_odd, v_mu, v_q));
        }
    } else {
        /* 40 input shares -> 8 packed elements per iteration. */
        uint64_t sums_even[4];
        uint64_t sums_odd[4];
        for (; idx + 40 <= n_coeffs; idx += 40, g += 8) {
            int k;
            __m256i p_even, p_odd;
            for (k = 0; k < 4; k++) {
                const uint32_t *p0 = w1_shares + idx + (size_t)(10 * k);
                const uint32_t *p1 = p0 + 5;
                sums_even[k] = (uint64_t)p0[0] + ((uint64_t)p0[1] << 4) +
                               ((uint64_t)p0[2] << 8) +
                               ((uint64_t)p0[3] << 12) +
                               ((uint64_t)p0[4] << 16);
                sums_odd[k] = (uint64_t)p1[0] + ((uint64_t)p1[1] << 4) +
                              ((uint64_t)p1[2] << 8) +
                              ((uint64_t)p1[3] << 12) +
                              ((uint64_t)p1[4] << 16);
            }
            p_even = _mm256_loadu_si256((const __m256i *)sums_even);
            p_odd = _mm256_loadu_si256((const __m256i *)sums_odd);
            _mm256_storeu_si256(
                (__m256i *)(out + g),
                pack_avx2_barrett64(p_even, p_odd, v_mu, v_q));
        }
    }

    if (idx < n_coeffs) {
        return pack_w1_shares_ref(out + g, w1_shares + idx, n_coeffs - idx,
                                  delta);
    }
    return 0;
}

int unpack_w1_avx2(uint32_t *w1_out, const uint32_t *packed,
                   size_t n_coeffs, uint32_t delta)
{
    size_t idx = 0;
    size_t g = 0;

    if (delta != PACK_DELTA_44 && delta != PACK_DELTA_16) {
        return -1;
    }
    if (n_coeffs == 0) {
        return 0;
    }
    if (w1_out == NULL || packed == NULL) {
        return -1;
    }

    if (delta == PACK_DELTA_44) {
        /*
         * Magic-multiplier radix split for p in [0, 44^4):
         *   hi = (p * 4436950) >> 33  == floor(p / 1936),
         *   lo = p - 1936 * hi        in [0, 1935],
         *   q44(x) = (x * 5958) >> 18 == floor(x / 44) for x in [0, 1935].
         */
        const uint32_t limit = 44U * 44U * 44U * 44U;
        const __m256i v_lim_bias =
            _mm256_set1_epi32((int32_t)(limit ^ 0x80000000U));
        const __m256i v_sign = _mm256_set1_epi32((int32_t)0x80000000U);
        const __m256i v_m1936 = _mm256_set1_epi32(4436950);
        const __m256i v_1936 = _mm256_set1_epi32(1936);
        const __m256i v_m44 = _mm256_set1_epi32(5958);
        const __m256i v_44 = _mm256_set1_epi32(44);

        for (; idx + 32 <= n_coeffs; idx += 32, g += 8) {
            __m256i vp = _mm256_loadu_si256((const __m256i *)(packed + g));
            __m256i bad = _mm256_cmpgt_epi32(
                _mm256_xor_si256(vp, v_sign),
                _mm256_sub_epi32(v_lim_bias, _mm256_set1_epi32(1)));
            __m256i hi_even, hi_odd, hi, lo, d0, d1, d2, d3;
            __m256i t0, t1, t2, t3, u0, u1, u2, u3;

            if (!_mm256_testz_si256(bad, bad)) {
                return -1;
            }

            hi_even = _mm256_srli_epi64(_mm256_mul_epu32(vp, v_m1936), 33);
            hi_odd = _mm256_srli_epi64(
                _mm256_mul_epu32(_mm256_srli_epi64(vp, 32), v_m1936), 33);
            hi = _mm256_blend_epi32(hi_even, _mm256_slli_epi64(hi_odd, 32),
                                    0xAA);
            lo = _mm256_sub_epi32(vp, _mm256_mullo_epi32(hi, v_1936));

            d1 = _mm256_srli_epi32(_mm256_mullo_epi32(lo, v_m44), 18);
            d0 = _mm256_sub_epi32(lo, _mm256_mullo_epi32(d1, v_44));
            d3 = _mm256_srli_epi32(_mm256_mullo_epi32(hi, v_m44), 18);
            d2 = _mm256_sub_epi32(hi, _mm256_mullo_epi32(d3, v_44));

            t0 = _mm256_unpacklo_epi32(d0, d1);
            t1 = _mm256_unpackhi_epi32(d0, d1);
            t2 = _mm256_unpacklo_epi32(d2, d3);
            t3 = _mm256_unpackhi_epi32(d2, d3);

            u0 = _mm256_unpacklo_epi64(t0, t2);
            u1 = _mm256_unpackhi_epi64(t0, t2);
            u2 = _mm256_unpacklo_epi64(t1, t3);
            u3 = _mm256_unpackhi_epi64(t1, t3);

            _mm256_storeu_si256((__m256i *)(w1_out + idx + 0),
                                _mm256_permute2x128_si256(u0, u1, 0x20));
            _mm256_storeu_si256((__m256i *)(w1_out + idx + 8),
                                _mm256_permute2x128_si256(u2, u3, 0x20));
            _mm256_storeu_si256((__m256i *)(w1_out + idx + 16),
                                _mm256_permute2x128_si256(u0, u1, 0x31));
            _mm256_storeu_si256((__m256i *)(w1_out + idx + 24),
                                _mm256_permute2x128_si256(u2, u3, 0x31));
        }
    } else {
        const __m256i v_mask4 = _mm256_set1_epi32(0xF);
        const __m256i v_hi_mask = _mm256_set1_epi32((int32_t)0xFFF00000U);
        const __m256i idx0 = _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 1, 1);
        const __m256i idx1 = _mm256_setr_epi32(1, 1, 2, 2, 2, 2, 2, 3);
        const __m256i idx2 = _mm256_setr_epi32(3, 3, 3, 3, 4, 4, 4, 4);
        const __m256i idx3 = _mm256_setr_epi32(4, 5, 5, 5, 5, 5, 6, 6);
        const __m256i idx4 = _mm256_setr_epi32(6, 6, 6, 7, 7, 7, 7, 7);
        const __m256i sh0 = _mm256_setr_epi32(0, 4, 8, 12, 16, 0, 4, 8);
        const __m256i sh1 = _mm256_setr_epi32(12, 16, 0, 4, 8, 12, 16, 0);
        const __m256i sh2 = _mm256_setr_epi32(4, 8, 12, 16, 0, 4, 8, 12);
        const __m256i sh3 = _mm256_setr_epi32(16, 0, 4, 8, 12, 16, 0, 4);
        const __m256i sh4 = _mm256_setr_epi32(8, 12, 16, 0, 4, 8, 12, 16);

        for (; idx + 40 <= n_coeffs; idx += 40, g += 8) {
            __m256i vp = _mm256_loadu_si256((const __m256i *)(packed + g));
            if (!_mm256_testz_si256(vp, v_hi_mask)) {
                return -1;
            }
            _mm256_storeu_si256(
                (__m256i *)(w1_out + idx + 0),
                _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_permutevar8x32_epi32(vp, idx0), sh0),
                    v_mask4));
            _mm256_storeu_si256(
                (__m256i *)(w1_out + idx + 8),
                _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_permutevar8x32_epi32(vp, idx1), sh1),
                    v_mask4));
            _mm256_storeu_si256(
                (__m256i *)(w1_out + idx + 16),
                _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_permutevar8x32_epi32(vp, idx2), sh2),
                    v_mask4));
            _mm256_storeu_si256(
                (__m256i *)(w1_out + idx + 24),
                _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_permutevar8x32_epi32(vp, idx3), sh3),
                    v_mask4));
            _mm256_storeu_si256(
                (__m256i *)(w1_out + idx + 32),
                _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_permutevar8x32_epi32(vp, idx4), sh4),
                    v_mask4));
        }
    }

    if (idx < n_coeffs) {
        return unpack_w1_ref(w1_out + idx, packed + g, n_coeffs - idx,
                             delta);
    }
    return 0;
}

void pack_fq_23_avx2(uint8_t *out, const uint32_t *in, size_t m)
{
    const __m256i v_mask23 = _mm256_set1_epi64x(0x7FFFFFLL);
    const __m256i v_rsh = _mm256_setr_epi64x(0, 18, 36, 0);
    const __m256i v_lsh = _mm256_setr_epi64x(46, 28, 10, 0);
    size_t i = 0;
    size_t pos = 0;

    for (; i + 8 <= m; i += 8, pos += 23) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(in + i));
        __m256i even = _mm256_and_si256(v, v_mask23);
        __m256i odd = _mm256_and_si256(_mm256_srli_epi64(v, 32), v_mask23);
        __m256i cur = _mm256_or_si256(even, _mm256_slli_epi64(odd, 23));
        __m256i nxt = _mm256_permute4x64_epi64(cur, 0x39);
        __m256i words = _mm256_or_si256(_mm256_srlv_epi64(cur, v_rsh),
                                        _mm256_sllv_epi64(nxt, v_lsh));
        __m128i lo = _mm256_castsi256_si128(words);
        uint64_t w2 = (uint64_t)_mm256_extract_epi64(words, 2);

        _mm_storeu_si128((__m128i *)(out + pos), lo);
        if (i + 16 <= m) {
            /* Safe 8-byte store: byte 23 is overwritten by the next block.
             */
            memcpy(out + pos + 16, &w2, 8);
        } else {
            uint32_t w2_lo = (uint32_t)(w2 & 0xFFFFFFFFULL);
            uint16_t w2_mid = (uint16_t)((w2 >> 32) & 0xFFFFULL);
            uint8_t w2_hi = (uint8_t)((w2 >> 48) & 0xFFULL);
            memcpy(out + pos + 16, &w2_lo, 4);
            memcpy(out + pos + 20, &w2_mid, 2);
            out[pos + 22] = w2_hi;
        }
    }

    if (i < m) {
        pack_fq_23_ref(out + pos, in + i, m - i);
    }
}

int unpack_fq_23_avx2(uint32_t *out, const uint8_t *in, size_t m)
{
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 2, (char)0x80, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 4, 5, 6,
        7, 7, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, (char)0x80);
    const __m256i shifts = _mm256_setr_epi32(0, 7, 6, 5, 4, 3, 2, 1);
    const __m256i mask23 = _mm256_set1_epi32(0x7FFFFF);
    const __m256i v_q_m1 = _mm256_set1_epi32((int32_t)(FQ_Q - 1U));
    __m256i bad_acc = _mm256_setzero_si256();
    size_t i = 0;
    size_t pos = 0;
    uint32_t mask;
    uint32_t bad;

    for (; i + 8 <= m; i += 8, pos += 23) {
        /* Exact 23-byte window: lo reads [0..15], hi reads [7..22]. */
        __m128i lo = _mm_loadu_si128((const __m128i *)(in + pos));
        __m128i hi = _mm_loadu_si128((const __m128i *)(in + pos + 7));
        __m256i raw = _mm256_set_m128i(hi, lo);
        __m256i w = _mm256_shuffle_epi8(raw, shuf);
        __m256i res =
            _mm256_and_si256(_mm256_srlv_epi32(w, shifts), mask23);
        bad_acc =
            _mm256_or_si256(bad_acc, _mm256_cmpgt_epi32(res, v_q_m1));
        _mm256_storeu_si256((__m256i *)(out + i), res);
    }

    mask = (uint32_t)_mm256_movemask_epi8(bad_acc);
    bad = ((0U - mask) | mask) >> 31;
    if (i < m) {
        bad |= (uint32_t)(-unpack_fq_23_ref(out + i, in + pos, m - i));
    }
    return -(int)bad;
}

#endif /* __x86_64__ */
