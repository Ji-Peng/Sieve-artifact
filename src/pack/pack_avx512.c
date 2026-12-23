/*
 * x86-64 AVX-512 implementation of base-delta w1 share packing/unpacking
 * and 23-bit F_q byte serialization.
 */

#include "pack.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m512i pack_avx512_barrett64(__m512i p_even, __m512i p_odd,
                                            __m512i v_mu, __m512i v_q)
{
    __m512i qe_even = _mm512_srli_epi64(
        _mm512_mul_epu32(_mm512_srli_epi64(p_even, 21), v_mu), 25);
    __m512i qe_odd = _mm512_srli_epi64(
        _mm512_mul_epu32(_mm512_srli_epi64(p_odd, 21), v_mu), 25);
    __m512i r_even =
        _mm512_sub_epi64(p_even, _mm512_mul_epu32(qe_even, v_q));
    __m512i r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epu32(qe_odd, v_q));
    __m512i r = _mm512_mask_blend_epi32((__mmask16)0xAAAAU, r_even,
                                        _mm512_slli_epi64(r_odd, 32));
    __m512i d = _mm512_sub_epi32(r, v_q);
    __m512i mask = _mm512_srai_epi32(d, 31);
    return _mm512_add_epi32(d, _mm512_and_si512(mask, v_q));
}

int pack_w1_shares_avx512(uint32_t *out, const uint32_t *w1_shares,
                          size_t n_coeffs, uint32_t delta)
{
    const __m512i v_mu = _mm512_set1_epi64(8396807LL);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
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
        /* 64 input shares -> 16 packed elements per iteration. */
        const __m512i m_even = _mm512_setr_epi32(
            1, 0, 1936, 0, 1, 0, 1936, 0, 1, 0, 1936, 0, 1, 0, 1936, 0);
        const __m512i m_odd =
            _mm512_setr_epi32(44, 0, 85184, 0, 44, 0, 85184, 0, 44, 0,
                              85184, 0, 44, 0, 85184, 0);
        const __m512i idx_even01 =
            _mm512_setr_epi64(0, 4, 8, 12, 2, 6, 10, 14);
        const __m512i idx_odd01 =
            _mm512_setr_epi64(2, 6, 10, 14, 0, 4, 8, 12);

        for (; idx + 64 <= n_coeffs; idx += 64, g += 16) {
            __m512i v0 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 0));
            __m512i v1 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 16));
            __m512i v2 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 32));
            __m512i v3 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 48));

            __m512i s0 = _mm512_add_epi64(
                _mm512_mul_epu32(v0, m_even),
                _mm512_mul_epu32(_mm512_srli_epi64(v0, 32), m_odd));
            __m512i s1 = _mm512_add_epi64(
                _mm512_mul_epu32(v1, m_even),
                _mm512_mul_epu32(_mm512_srli_epi64(v1, 32), m_odd));
            __m512i s2 = _mm512_add_epi64(
                _mm512_mul_epu32(v2, m_even),
                _mm512_mul_epu32(_mm512_srli_epi64(v2, 32), m_odd));
            __m512i s3 = _mm512_add_epi64(
                _mm512_mul_epu32(v3, m_even),
                _mm512_mul_epu32(_mm512_srli_epi64(v3, 32), m_odd));

            /* Sum adjacent 64-bit pairs: 64-bit lanes 0, 2, 4, 6 hold
             * sums. */
            s0 = _mm512_add_epi64(s0, _mm512_bsrli_epi128(s0, 8));
            s1 = _mm512_add_epi64(s1, _mm512_bsrli_epi128(s1, 8));
            s2 = _mm512_add_epi64(s2, _mm512_bsrli_epi128(s2, 8));
            s3 = _mm512_add_epi64(s3, _mm512_bsrli_epi128(s3, 8));

            /*
             * s0 64-bit lanes [0,2,4,6] = [g0,g1,g2,g3], s1 =
             * [g4,g5,g6,g7]. Gather even g's [g0,g2,g4,g6, g8,g10,g12,g14]
             * and odd g's:
             */
            __m512i ev01 = _mm512_permutex2var_epi64(s0, idx_even01, s1);
            __m512i ev23 = _mm512_permutex2var_epi64(s2, idx_even01, s3);
            __m512i p_even = _mm512_shuffle_i64x2(ev01, ev23, 0x44);

            __m512i od01 = _mm512_permutex2var_epi64(s0, idx_odd01, s1);
            __m512i od23 = _mm512_permutex2var_epi64(s2, idx_odd01, s3);
            __m512i p_odd = _mm512_shuffle_i64x2(od01, od23, 0x44);
            /*
             * Wait: idx_even01 low half is {0, 4, 8, 12}:
             * lane 0 of s0 = g0, lane 4 of s0 = g2,
             * lane 0 of s1 (8) = g4, lane 4 of s1 (12) = g6!
             * idx_odd01 low half is {2, 6, 10, 14}:
             * lane 2 of s0 = g1, lane 6 of s0 = g3,
             * lane 2 of s1 (10) = g5, lane 6 of s1 (14) = g7!
             */
            _mm512_storeu_si512(
                (void *)(out + g),
                pack_avx512_barrett64(p_even, p_odd, v_mu, v_q));
        }
    } else {
        /*
         * 80 input shares (5 ZMMs z0..z4) -> 16 packed elements per step.
         * Non-crossing 32-lane windows keep all 5 digits of each group
         * inside a single vpermt2d pair: groups  0..5  (0..29)  in z0 ||
         * z1, groups  6..8  (30..44) in z1 || z2 (offsets 14..28),
         *   groups  9..11 (45..59) in z2 || z3 (offsets 13..27),
         *   groups 12..15 (60..79) in z3 || z4 (offsets 12..31).
         */
        const __m512i b_01 = _mm512_setr_epi32(0, 5, 10, 15, 20, 25, 0, 0,
                                               0, 0, 0, 0, 0, 0, 0, 0);
        const __m512i b_12 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 14, 19,
                                               24, 0, 0, 0, 0, 0, 0, 0);
        const __m512i b_23 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0,
                                               13, 18, 23, 0, 0, 0, 0);
        const __m512i b_34 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0,
                                               0, 0, 0, 12, 17, 22, 27);
        const __m512i step1 = _mm512_set1_epi32(1);
        const __m512i lo32_mask = _mm512_set1_epi64(0xFFFFFFFFLL);

        for (; idx + 80 <= n_coeffs; idx += 80, g += 16) {
            __m512i z0 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 0));
            __m512i z1 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 16));
            __m512i z2 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 32));
            __m512i z3 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 48));
            __m512i z4 =
                _mm512_loadu_si512((const void *)(w1_shares + idx + 64));
            __m512i p_even = _mm512_setzero_si512();
            __m512i p_odd = _mm512_setzero_si512();
            __m512i i01 = b_01, i12 = b_12, i23 = b_23, i34 = b_34;
            unsigned int d_idx;

            for (d_idx = 0; d_idx < 5U; d_idx++) {
                __m512i t01 = _mm512_permutex2var_epi32(z0, i01, z1);
                __m512i t12 = _mm512_permutex2var_epi32(z1, i12, z2);
                __m512i t23 = _mm512_permutex2var_epi32(z2, i23, z3);
                __m512i t34 = _mm512_permutex2var_epi32(z3, i34, z4);
                __m512i dg =
                    _mm512_mask_blend_epi32((__mmask16)0x01C0U, t01, t12);
                dg = _mm512_mask_blend_epi32((__mmask16)0x0E00U, dg, t23);
                dg = _mm512_mask_blend_epi32((__mmask16)0xF000U, dg, t34);

                p_even = _mm512_add_epi64(
                    p_even,
                    _mm512_slli_epi64(_mm512_and_si512(dg, lo32_mask),
                                      4U * d_idx));
                p_odd = _mm512_add_epi64(
                    p_odd, _mm512_slli_epi64(_mm512_srli_epi64(dg, 32),
                                             4U * d_idx));

                i01 = _mm512_add_epi32(i01, step1);
                i12 = _mm512_add_epi32(i12, step1);
                i23 = _mm512_add_epi32(i23, step1);
                i34 = _mm512_add_epi32(i34, step1);
            }
            _mm512_storeu_si512(
                (void *)(out + g),
                pack_avx512_barrett64(p_even, p_odd, v_mu, v_q));
        }
    }

    if (idx < n_coeffs) {
        return pack_w1_shares_avx2(out + g, w1_shares + idx,
                                   n_coeffs - idx, delta);
    }
    return 0;
}

int unpack_w1_avx512(uint32_t *w1_out, const uint32_t *packed,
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
        const uint32_t limit = 44U * 44U * 44U * 44U;
        const __m512i v_lim = _mm512_set1_epi32((int32_t)limit);
        const __m512i v_m1936 = _mm512_set1_epi32(4436950);
        const __m512i v_1936 = _mm512_set1_epi32(1936);
        const __m512i v_m44 = _mm512_set1_epi32(5958);
        const __m512i v_44 = _mm512_set1_epi32(44);

        for (; idx + 64 <= n_coeffs; idx += 64, g += 16) {
            __m512i vp = _mm512_loadu_si512((const void *)(packed + g));
            __m512i hi_even, hi_odd, hi, lo, d0, d1, d2, d3;
            __m512i t0, t1, t2, t3, u0, u1, u2, u3;
            __m512i q0, q1, q2, q3;

            if (_mm512_cmpge_epu32_mask(vp, v_lim) != 0U) {
                return -1;
            }

            hi_even = _mm512_srli_epi64(_mm512_mul_epu32(vp, v_m1936), 33);
            hi_odd = _mm512_srli_epi64(
                _mm512_mul_epu32(_mm512_srli_epi64(vp, 32), v_m1936), 33);
            hi = _mm512_mask_blend_epi32((__mmask16)0xAAAAU, hi_even,
                                         _mm512_slli_epi64(hi_odd, 32));
            lo = _mm512_sub_epi32(vp, _mm512_mullo_epi32(hi, v_1936));

            d1 = _mm512_srli_epi32(_mm512_mullo_epi32(lo, v_m44), 18);
            d0 = _mm512_sub_epi32(lo, _mm512_mullo_epi32(d1, v_44));
            d3 = _mm512_srli_epi32(_mm512_mullo_epi32(hi, v_m44), 18);
            d2 = _mm512_sub_epi32(hi, _mm512_mullo_epi32(d3, v_44));

            /* In-lane 4x4 transpose produces 16 groups across 128-bit
             * lanes. */
            t0 = _mm512_unpacklo_epi32(d0, d1);
            t1 = _mm512_unpackhi_epi32(d0, d1);
            t2 = _mm512_unpacklo_epi32(d2, d3);
            t3 = _mm512_unpackhi_epi32(d2, d3);

            u0 = _mm512_unpacklo_epi64(t0, t2);
            u1 = _mm512_unpackhi_epi64(t0, t2);
            u2 = _mm512_unpacklo_epi64(t1, t3);
            u3 = _mm512_unpackhi_epi64(t1, t3);

            /*
             * Across 128-bit lanes l = 0..3:
             * group 4*l + 0 is in u0[l], group 4*l + 1 is in u1[l],
             * group 4*l + 2 is in u2[l], group 4*l + 3 is in u3[l].
             * Transpose 4x4 of 128-bit lanes via _mm512_shuffle_i32x4:
             */
            q0 = _mm512_shuffle_i32x4(u0, u1, 0x44);
            q1 = _mm512_shuffle_i32x4(u2, u3, 0x44);
            q2 = _mm512_shuffle_i32x4(u0, u1, 0xEE);
            q3 = _mm512_shuffle_i32x4(u2, u3, 0xEE);

            _mm512_storeu_si512((void *)(w1_out + idx + 0),
                                _mm512_shuffle_i32x4(q0, q1, 0x88));
            _mm512_storeu_si512((void *)(w1_out + idx + 16),
                                _mm512_shuffle_i32x4(q0, q1, 0xDD));
            _mm512_storeu_si512((void *)(w1_out + idx + 32),
                                _mm512_shuffle_i32x4(q2, q3, 0x88));
            _mm512_storeu_si512((void *)(w1_out + idx + 48),
                                _mm512_shuffle_i32x4(q2, q3, 0xDD));
        }
    } else {
        const __m512i v_lim = _mm512_set1_epi32(1 << 20);
        const __m512i v_mask4 = _mm512_set1_epi32(0xF);
        const __m512i idx0 = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 1, 1, 1,
                                               1, 2, 2, 2, 2, 2, 3);
        const __m512i idx1 = _mm512_setr_epi32(3, 3, 3, 3, 4, 4, 4, 4, 4,
                                               5, 5, 5, 5, 5, 6, 6);
        const __m512i idx2 = _mm512_setr_epi32(6, 6, 6, 7, 7, 7, 7, 7, 8,
                                               8, 8, 8, 8, 9, 9, 9);
        const __m512i idx3 = _mm512_setr_epi32(
            9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 12, 12, 12, 12);
        const __m512i idx4 =
            _mm512_setr_epi32(12, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14,
                              15, 15, 15, 15, 15);
        const __m512i sh0 = _mm512_setr_epi32(0, 4, 8, 12, 16, 0, 4, 8, 12,
                                              16, 0, 4, 8, 12, 16, 0);
        const __m512i sh1 = _mm512_setr_epi32(4, 8, 12, 16, 0, 4, 8, 12,
                                              16, 0, 4, 8, 12, 16, 0, 4);
        const __m512i sh2 = _mm512_setr_epi32(8, 12, 16, 0, 4, 8, 12, 16,
                                              0, 4, 8, 12, 16, 0, 4, 8);
        const __m512i sh3 = _mm512_setr_epi32(12, 16, 0, 4, 8, 12, 16, 0,
                                              4, 8, 12, 16, 0, 4, 8, 12);
        const __m512i sh4 = _mm512_setr_epi32(16, 0, 4, 8, 12, 16, 0, 4, 8,
                                              12, 16, 0, 4, 8, 12, 16);

        for (; idx + 80 <= n_coeffs; idx += 80, g += 16) {
            __m512i vp = _mm512_loadu_si512((const void *)(packed + g));
            if (_mm512_cmpge_epu32_mask(vp, v_lim) != 0U) {
                return -1;
            }
            _mm512_storeu_si512(
                (void *)(w1_out + idx + 0),
                _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx0, vp),
                                      sh0),
                    v_mask4));
            _mm512_storeu_si512(
                (void *)(w1_out + idx + 16),
                _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx1, vp),
                                      sh1),
                    v_mask4));
            _mm512_storeu_si512(
                (void *)(w1_out + idx + 32),
                _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx2, vp),
                                      sh2),
                    v_mask4));
            _mm512_storeu_si512(
                (void *)(w1_out + idx + 48),
                _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx3, vp),
                                      sh3),
                    v_mask4));
            _mm512_storeu_si512(
                (void *)(w1_out + idx + 64),
                _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx4, vp),
                                      sh4),
                    v_mask4));
        }
    }

    if (idx < n_coeffs) {
        return unpack_w1_avx2(w1_out + idx, packed + g, n_coeffs - idx,
                              delta);
    }
    return 0;
}

void pack_fq_23_avx512(uint8_t *out, const uint32_t *in, size_t m)
{
    const __m512i v_mask23 = _mm512_set1_epi64(0x7FFFFFLL);
    const __m512i v_perm = _mm512_setr_epi64(1, 2, 3, 0, 5, 6, 7, 4);
    const __m512i v_rsh = _mm512_setr_epi64(0, 18, 36, 0, 0, 18, 36, 0);
    const __m512i v_lsh = _mm512_setr_epi64(46, 28, 10, 0, 46, 28, 10, 0);
    size_t i = 0;
    size_t pos = 0;

    for (; i + 16 <= m; i += 16, pos += 46) {
        __m512i v = _mm512_loadu_si512((const void *)(in + i));
        __m512i even = _mm512_and_si512(v, v_mask23);
        __m512i odd = _mm512_and_si512(_mm512_srli_epi64(v, 32), v_mask23);
        __m512i cur = _mm512_or_si512(even, _mm512_slli_epi64(odd, 23));
        __m512i nxt = _mm512_permutexvar_epi64(v_perm, cur);
        __m512i words = _mm512_or_si512(_mm512_srlv_epi64(cur, v_rsh),
                                        _mm512_sllv_epi64(nxt, v_lsh));
        __m256i y0 = _mm512_castsi512_si256(words);
        __m256i y1 = _mm512_extracti64x4_epi64(words, 1);
        uint64_t w2_a = (uint64_t)_mm256_extract_epi64(y0, 2);
        uint64_t w2_b = (uint64_t)_mm256_extract_epi64(y1, 2);

        /* First 23-byte block: byte 23 is immediately overwritten by y1.
         */
        _mm_storeu_si128((__m128i *)(out + pos),
                         _mm256_castsi256_si128(y0));
        memcpy(out + pos + 16, &w2_a, 8);

        /* Second 23-byte block. */
        _mm_storeu_si128((__m128i *)(out + pos + 23),
                         _mm256_castsi256_si128(y1));
        if (i + 32 <= m) {
            memcpy(out + pos + 39, &w2_b, 8);
        } else {
            uint32_t b_lo = (uint32_t)(w2_b & 0xFFFFFFFFULL);
            uint16_t b_mid = (uint16_t)((w2_b >> 32) & 0xFFFFULL);
            uint8_t b_hi = (uint8_t)((w2_b >> 48) & 0xFFULL);
            memcpy(out + pos + 39, &b_lo, 4);
            memcpy(out + pos + 43, &b_mid, 2);
            out[pos + 45] = b_hi;
        }
    }

    if (i < m) {
        pack_fq_23_avx2(out + pos, in + i, m - i);
    }
}

int unpack_fq_23_avx512(uint32_t *out, const uint8_t *in, size_t m)
{
    const __m256i shuf256 = _mm256_setr_epi8(
        0, 1, 2, (char)0x80, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 4, 5, 6,
        7, 7, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, (char)0x80);
    const __m512i shuf = _mm512_broadcast_i64x4(shuf256);
    const __m512i shifts =
        _mm512_setr_epi32(0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1);
    const __m512i mask23 = _mm512_set1_epi32(0x7FFFFF);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __mmask16 bad_mask = 0U;
    size_t i = 0;
    size_t pos = 0;
    uint32_t bm;
    uint32_t bad;

    for (; i + 16 <= m; i += 16, pos += 46) {
        __m128i lo0 = _mm_loadu_si128((const __m128i *)(in + pos + 0));
        __m128i hi0 = _mm_loadu_si128((const __m128i *)(in + pos + 7));
        __m128i lo1 = _mm_loadu_si128((const __m128i *)(in + pos + 23));
        __m128i hi1 = _mm_loadu_si128((const __m128i *)(in + pos + 30));
        __m256i y0 = _mm256_set_m128i(hi0, lo0);
        __m256i y1 = _mm256_set_m128i(hi1, lo1);
        __m512i raw =
            _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
        __m512i w = _mm512_shuffle_epi8(raw, shuf);
        __m512i res =
            _mm512_and_si512(_mm512_srlv_epi32(w, shifts), mask23);
        bad_mask |= _mm512_cmpge_epu32_mask(res, v_q);
        _mm512_storeu_si512((void *)(out + i), res);
    }

    bm = (uint32_t)bad_mask;
    bad = ((0U - bm) | bm) >> 31;
    if (i < m) {
        bad |= (uint32_t)(-unpack_fq_23_avx2(out + i, in + pos, m - i));
    }
    return -(int)bad;
}

/* 16 elements from 46 packed bytes (same sequence as unpack_fq_23). */
static inline __m512i avx512_unpack16(const uint8_t *in, __m512i shuf,
                                      __m512i shifts, __m512i mask23)
{
    __m128i lo0 = _mm_loadu_si128((const __m128i *)(in + 0));
    __m128i hi0 = _mm_loadu_si128((const __m128i *)(in + 7));
    __m128i lo1 = _mm_loadu_si128((const __m128i *)(in + 23));
    __m128i hi1 = _mm_loadu_si128((const __m128i *)(in + 30));
    __m256i y0 = _mm256_set_m128i(hi0, lo0);
    __m256i y1 = _mm256_set_m128i(hi1, lo1);
    __m512i raw = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
    __m512i w = _mm512_shuffle_epi8(raw, shuf);
    return _mm512_and_si512(_mm512_srlv_epi32(w, shifts), mask23);
}

static inline __m512i avx512_lcp_reduce(__m512i e, __m512i o,
                                        __m512i v_qinv, __m512i v_q)
{
    __m512i te = _mm512_mul_epi32(e, v_qinv);
    __m512i to = _mm512_mul_epi32(o, v_qinv);
    __m512i re = _mm512_sub_epi64(e, _mm512_mul_epi32(te, v_q));
    __m512i ro = _mm512_sub_epi64(o, _mm512_mul_epi32(to, v_q));
    __m512i r = _mm512_mask_blend_epi32((__mmask16)0xAAAAU,
                                        _mm512_srli_epi64(re, 32), ro);
    __m512i m = _mm512_srai_epi32(r, 31);
    return _mm512_add_epi32(r, _mm512_and_si512(m, v_q));
}

/*
 * Fused unpack and linear combination: per block of 64 columns, every
 * vector's 184 packed bytes are unpacked in registers and multiplied into
 * 64-bit lazy accumulators (k <= 256 terms below 2^54), reduced once
 * with Montgomery reduction (coefficients pre-scaled by 2^32).
 */
int fq_vec_lincomb_packed23_avx512(uint32_t *out, const uint32_t *coeffs,
                                   const uint8_t *const *packed, size_t k,
                                   size_t m, uint8_t *bad)
{
    const __m256i shuf256 = _mm256_setr_epi8(
        0, 1, 2, (char)0x80, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 4, 5, 6,
        7, 7, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, (char)0x80);
    const __m512i shuf = _mm512_broadcast_i64x4(shuf256);
    const __m512i shifts =
        _mm512_setr_epi32(0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1);
    const __m512i mask23 = _mm512_set1_epi32(0x7FFFFF);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    uint32_t lam[256];
    __mmask16 badm[256];
    size_t i, j;
    uint32_t bad_any = 0U;

    if (k > 256U) {
        return -1;
    }
    if ((m % 64U) != 0U) {
        return fq_vec_lincomb_packed23_ref(out, coeffs, packed, k, m, bad);
    }
    for (i = 0U; i < k; i++) {
        lam[i] = fq_to_mont(coeffs[i]);
        badm[i] = 0U;
    }
    for (j = 0U; j < m; j += 64U) {
        __m512i e0 = _mm512_setzero_si512(), o0 = e0, e1 = e0, o1 = e0;
        __m512i e2 = e0, o2 = e0, e3 = e0, o3 = e0;
        size_t off = (j / 16U) * 46U;
        for (i = 0U; i < k; i++) {
            const uint8_t *p = packed[i] + off;
            __m512i vl = _mm512_set1_epi64((int64_t)lam[i]);
            __m512i s0 = avx512_unpack16(p, shuf, shifts, mask23);
            __m512i s1 = avx512_unpack16(p + 46, shuf, shifts, mask23);
            __m512i s2 = avx512_unpack16(p + 92, shuf, shifts, mask23);
            __m512i s3 = avx512_unpack16(p + 138, shuf, shifts, mask23);
            badm[i] |= (__mmask16)(_mm512_cmpge_epu32_mask(s0, v_q) |
                                   _mm512_cmpge_epu32_mask(s1, v_q) |
                                   _mm512_cmpge_epu32_mask(s2, v_q) |
                                   _mm512_cmpge_epu32_mask(s3, v_q));
            e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(s0, vl));
            o0 = _mm512_add_epi64(
                o0, _mm512_mul_epu32(_mm512_srli_epi64(s0, 32), vl));
            e1 = _mm512_add_epi64(e1, _mm512_mul_epu32(s1, vl));
            o1 = _mm512_add_epi64(
                o1, _mm512_mul_epu32(_mm512_srli_epi64(s1, 32), vl));
            e2 = _mm512_add_epi64(e2, _mm512_mul_epu32(s2, vl));
            o2 = _mm512_add_epi64(
                o2, _mm512_mul_epu32(_mm512_srli_epi64(s2, 32), vl));
            e3 = _mm512_add_epi64(e3, _mm512_mul_epu32(s3, vl));
            o3 = _mm512_add_epi64(
                o3, _mm512_mul_epu32(_mm512_srli_epi64(s3, 32), vl));
        }
        _mm512_storeu_si512((void *)(out + j),
                            avx512_lcp_reduce(e0, o0, v_qinv, v_q));
        _mm512_storeu_si512((void *)(out + j + 16),
                            avx512_lcp_reduce(e1, o1, v_qinv, v_q));
        _mm512_storeu_si512((void *)(out + j + 32),
                            avx512_lcp_reduce(e2, o2, v_qinv, v_q));
        _mm512_storeu_si512((void *)(out + j + 48),
                            avx512_lcp_reduce(e3, o3, v_qinv, v_q));
    }
    for (i = 0U; i < k; i++) {
        uint32_t bm = (uint32_t)badm[i];
        uint32_t b_i = ((0U - bm) | bm) >> 31;
        if (bad != NULL) {
            bad[i] = (uint8_t)b_i;
        }
        bad_any |= b_i;
    }
    return -(int)bad_any;
}

#endif /* __x86_64__ */
