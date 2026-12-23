/*
 * x86-64 AVX-512 implementation of F_q vector kernels (16 x 32-bit lanes).
 * Compiled with -mavx512f -mavx512dq -mavx512bw -mavx512vl.
 */

#include "fq.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <stdlib.h>
#    include <string.h>

static inline __m512i avx512_caddq(__m512i r, __m512i v_q)
{
    __m512i mask = _mm512_srai_epi32(r, 31);
    return _mm512_add_epi32(r, _mm512_and_si512(mask, v_q));
}

static inline __m512i avx512_mont_reduce64(__m512i acc_even,
                                           __m512i acc_odd, __m512i v_qinv,
                                           __m512i v_q)
{
    __m512i t_even = _mm512_mul_epi32(acc_even, v_qinv);
    __m512i t_odd = _mm512_mul_epi32(acc_odd, v_qinv);
    __m512i r_even =
        _mm512_sub_epi64(acc_even, _mm512_mul_epi32(t_even, v_q));
    __m512i r_odd =
        _mm512_sub_epi64(acc_odd, _mm512_mul_epi32(t_odd, v_q));
    __m512i r = _mm512_mask_blend_epi32(
        (__mmask16)0xAAAAU, _mm512_srli_epi64(r_even, 32), r_odd);
    return avx512_caddq(r, v_q);
}

void fq_vec_add_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 16 <= m; j += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + j));
        __m512i vb = _mm512_loadu_si512((const void *)(b + j));
        __m512i d = _mm512_sub_epi32(_mm512_add_epi32(va, vb), v_q);
        _mm512_storeu_si512((void *)(out + j), avx512_caddq(d, v_q));
    }
    if (j < m) {
        __mmask16 k = (__mmask16)((1U << (m - j)) - 1U);
        __m512i va = _mm512_maskz_loadu_epi32(k, a + j);
        __m512i vb = _mm512_maskz_loadu_epi32(k, b + j);
        __m512i d = _mm512_sub_epi32(_mm512_add_epi32(va, vb), v_q);
        _mm512_mask_storeu_epi32(out + j, k, avx512_caddq(d, v_q));
    }
}

void fq_vec_sub_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 16 <= m; j += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + j));
        __m512i vb = _mm512_loadu_si512((const void *)(b + j));
        __m512i d = _mm512_sub_epi32(va, vb);
        _mm512_storeu_si512((void *)(out + j), avx512_caddq(d, v_q));
    }
    if (j < m) {
        __mmask16 k = (__mmask16)((1U << (m - j)) - 1U);
        __m512i va = _mm512_maskz_loadu_epi32(k, a + j);
        __m512i vb = _mm512_maskz_loadu_epi32(k, b + j);
        __m512i d = _mm512_sub_epi32(va, vb);
        _mm512_mask_storeu_epi32(out + j, k, avx512_caddq(d, v_q));
    }
}

void fq_vec_mul_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m)
{
    const __m512i v_mu = _mm512_set1_epi64(8396807LL);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 16 <= m; j += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + j));
        __m512i vb = _mm512_loadu_si512((const void *)(b + j));
        __m512i va_odd = _mm512_srli_epi64(va, 32);
        __m512i vb_odd = _mm512_srli_epi64(vb, 32);
        __m512i p_even = _mm512_mul_epu32(va, vb);
        __m512i p_odd = _mm512_mul_epu32(va_odd, vb_odd);
        __m512i qe_even = _mm512_srli_epi64(
            _mm512_mul_epu32(_mm512_srli_epi64(p_even, 21), v_mu), 25);
        __m512i qe_odd = _mm512_srli_epi64(
            _mm512_mul_epu32(_mm512_srli_epi64(p_odd, 21), v_mu), 25);
        __m512i r_even =
            _mm512_sub_epi64(p_even, _mm512_mul_epu32(qe_even, v_q));
        __m512i r_odd =
            _mm512_sub_epi64(p_odd, _mm512_mul_epu32(qe_odd, v_q));
        __m512i r = _mm512_mask_blend_epi32((__mmask16)0xAAAAU, r_even,
                                            _mm512_slli_epi64(r_odd, 32));
        __m512i d = _mm512_sub_epi32(r, v_q);
        _mm512_storeu_si512((void *)(out + j), avx512_caddq(d, v_q));
    }
    if (j < m) {
        __mmask16 k = (__mmask16)((1U << (m - j)) - 1U);
        __m512i va = _mm512_maskz_loadu_epi32(k, a + j);
        __m512i vb = _mm512_maskz_loadu_epi32(k, b + j);
        __m512i va_odd = _mm512_srli_epi64(va, 32);
        __m512i vb_odd = _mm512_srli_epi64(vb, 32);
        __m512i p_even = _mm512_mul_epu32(va, vb);
        __m512i p_odd = _mm512_mul_epu32(va_odd, vb_odd);
        __m512i qe_even = _mm512_srli_epi64(
            _mm512_mul_epu32(_mm512_srli_epi64(p_even, 21), v_mu), 25);
        __m512i qe_odd = _mm512_srli_epi64(
            _mm512_mul_epu32(_mm512_srli_epi64(p_odd, 21), v_mu), 25);
        __m512i r_even =
            _mm512_sub_epi64(p_even, _mm512_mul_epu32(qe_even, v_q));
        __m512i r_odd =
            _mm512_sub_epi64(p_odd, _mm512_mul_epu32(qe_odd, v_q));
        __m512i r = _mm512_mask_blend_epi32((__mmask16)0xAAAAU, r_even,
                                            _mm512_slli_epi64(r_odd, 32));
        __m512i d = _mm512_sub_epi32(r, v_q);
        _mm512_mask_storeu_epi32(out + j, k, avx512_caddq(d, v_q));
    }
}

void fq_vec_axpy_avx512(uint32_t *y, uint32_t a, const uint32_t *x,
                        size_t m)
{
    uint32_t a_mont = fq_to_mont(a);
    const __m512i v_am = _mm512_set1_epi32((int32_t)a_mont);
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 16 <= m; j += 16) {
        __m512i vx = _mm512_loadu_si512((const void *)(x + j));
        __m512i vy = _mm512_loadu_si512((const void *)(y + j));
        __m512i p_even = _mm512_mul_epu32(vx, v_am);
        __m512i p_odd = _mm512_mul_epu32(_mm512_srli_epi64(vx, 32), v_am);
        __m512i prod = avx512_mont_reduce64(p_even, p_odd, v_qinv, v_q);
        __m512i d = _mm512_sub_epi32(_mm512_add_epi32(vy, prod), v_q);
        _mm512_storeu_si512((void *)(y + j), avx512_caddq(d, v_q));
    }
    if (j < m) {
        __mmask16 k = (__mmask16)((1U << (m - j)) - 1U);
        __m512i vx = _mm512_maskz_loadu_epi32(k, x + j);
        __m512i vy = _mm512_maskz_loadu_epi32(k, y + j);
        __m512i p_even = _mm512_mul_epu32(vx, v_am);
        __m512i p_odd = _mm512_mul_epu32(_mm512_srli_epi64(vx, 32), v_am);
        __m512i prod = avx512_mont_reduce64(p_even, p_odd, v_qinv, v_q);
        __m512i d = _mm512_sub_epi32(_mm512_add_epi32(vy, prod), v_q);
        _mm512_mask_storeu_epi32(y + j, k, avx512_caddq(d, v_q));
    }
}

void fq_vec_lincomb_avx512(uint32_t *out, const uint32_t *coeffs,
                           const uint32_t *const *vecs, size_t k, size_t m)
{
    uint32_t lam_mont[FQ_LAZY_MAX_TERMS];
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t base;

    if (m == 0) {
        return;
    }
    if (k == 0) {
        memset(out, 0, m * sizeof(uint32_t));
        return;
    }

    for (base = 0; base < k; base += FQ_LAZY_MAX_TERMS) {
        size_t blk = k - base;
        size_t i;
        size_t j = 0;
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            lam_mont[i] = fq_to_mont(coeffs[base + i]);
        }

        /*
         * Register-blocked 64-element tile (8 ZMM accumulators, 256
         * B/row).
         */
        for (; j + 64 <= m; j += 64) {
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();
            __m512i e1 = _mm512_setzero_si512();
            __m512i o1 = _mm512_setzero_si512();
            __m512i e2 = _mm512_setzero_si512();
            __m512i o2 = _mm512_setzero_si512();
            __m512i e3 = _mm512_setzero_si512();
            __m512i o3 = _mm512_setzero_si512();
            __m512i r0, r1, r2, r3;

            for (i = 0; i < blk; i++) {
                const uint32_t *row = vecs[base + i] + j;
                __m512i vl = _mm512_set1_epi64((int64_t)lam_mont[i]);
                __m512i s0 = _mm512_loadu_si512((const void *)(row + 0));
                __m512i s1 = _mm512_loadu_si512((const void *)(row + 16));
                __m512i s2 = _mm512_loadu_si512((const void *)(row + 32));
                __m512i s3 = _mm512_loadu_si512((const void *)(row + 48));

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

            r0 = avx512_mont_reduce64(e0, o0, v_qinv, v_q);
            r1 = avx512_mont_reduce64(e1, o1, v_qinv, v_q);
            r2 = avx512_mont_reduce64(e2, o2, v_qinv, v_q);
            r3 = avx512_mont_reduce64(e3, o3, v_qinv, v_q);

            if (base != 0) {
                r0 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 0)),
                                         r0),
                        v_q),
                    v_q);
                r1 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 16)),
                                         r1),
                        v_q),
                    v_q);
                r2 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 32)),
                                         r2),
                        v_q),
                    v_q);
                r3 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 48)),
                                         r3),
                        v_q),
                    v_q);
            }

            _mm512_storeu_si512((void *)(out + j + 0), r0);
            _mm512_storeu_si512((void *)(out + j + 16), r1);
            _mm512_storeu_si512((void *)(out + j + 32), r2);
            _mm512_storeu_si512((void *)(out + j + 48), r3);
        }

        /*
         * Register-blocked tail for 32 < m - j < 64 (covers L in {46, 47,
         * 49} in a single pass over `coeffs` with 4-way ZMM ILP).
         */
        if (m - j > 32U) {
            size_t rem = m - j;
            int has_s3 = (rem > 48U) ? 1 : 0;
            __mmask16 m2 = (rem >= 48U)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (rem - 32U)) - 1U);
            __mmask16 m3 =
                has_s3 ? (__mmask16)((1U << (rem - 48U)) - 1U) : 0U;
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();
            __m512i e1 = _mm512_setzero_si512();
            __m512i o1 = _mm512_setzero_si512();
            __m512i e2 = _mm512_setzero_si512();
            __m512i o2 = _mm512_setzero_si512();
            __m512i e3 = _mm512_setzero_si512();
            __m512i o3 = _mm512_setzero_si512();
            __m512i r0, r1, r2;

            for (i = 0; i < blk; i++) {
                const uint32_t *row = vecs[base + i] + j;
                __m512i vl = _mm512_set1_epi64((int64_t)lam_mont[i]);
                __m512i s0 = _mm512_loadu_si512((const void *)(row + 0));
                __m512i s1 = _mm512_loadu_si512((const void *)(row + 16));
                __m512i s2 = _mm512_maskz_loadu_epi32(m2, row + 32);

                e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(s0, vl));
                o0 = _mm512_add_epi64(
                    o0, _mm512_mul_epu32(_mm512_srli_epi64(s0, 32), vl));
                e1 = _mm512_add_epi64(e1, _mm512_mul_epu32(s1, vl));
                o1 = _mm512_add_epi64(
                    o1, _mm512_mul_epu32(_mm512_srli_epi64(s1, 32), vl));
                e2 = _mm512_add_epi64(e2, _mm512_mul_epu32(s2, vl));
                o2 = _mm512_add_epi64(
                    o2, _mm512_mul_epu32(_mm512_srli_epi64(s2, 32), vl));
                if (has_s3) {
                    __m512i s3 = _mm512_maskz_loadu_epi32(m3, row + 48);
                    e3 = _mm512_add_epi64(e3, _mm512_mul_epu32(s3, vl));
                    o3 = _mm512_add_epi64(
                        o3,
                        _mm512_mul_epu32(_mm512_srli_epi64(s3, 32), vl));
                }
            }
            r0 = avx512_mont_reduce64(e0, o0, v_qinv, v_q);
            r1 = avx512_mont_reduce64(e1, o1, v_qinv, v_q);
            r2 = avx512_mont_reduce64(e2, o2, v_qinv, v_q);
            if (base != 0) {
                r0 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 0)),
                                         r0),
                        v_q),
                    v_q);
                r1 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_loadu_si512(
                                             (const void *)(out + j + 16)),
                                         r1),
                        v_q),
                    v_q);
                r2 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(
                            _mm512_maskz_loadu_epi32(m2, out + j + 32),
                            r2),
                        v_q),
                    v_q);
            }
            _mm512_storeu_si512((void *)(out + j + 0), r0);
            _mm512_storeu_si512((void *)(out + j + 16), r1);
            _mm512_mask_storeu_epi32(out + j + 32, m2, r2);
            if (has_s3) {
                __m512i r3 = avx512_mont_reduce64(e3, o3, v_qinv, v_q);
                if (base != 0) {
                    __m512i prev3 =
                        _mm512_maskz_loadu_epi32(m3, out + j + 48);
                    r3 = avx512_caddq(
                        _mm512_sub_epi32(_mm512_add_epi32(prev3, r3), v_q),
                        v_q);
                }
                _mm512_mask_storeu_epi32(out + j + 48, m3, r3);
            }
            j = m;
        }

        for (; j + 16 <= m; j += 16) {
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();
            __m512i r0;

            for (i = 0; i < blk; i++) {
                __m512i vl = _mm512_set1_epi64((int64_t)lam_mont[i]);
                __m512i s0 =
                    _mm512_loadu_si512((const void *)(vecs[base + i] + j));
                e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(s0, vl));
                o0 = _mm512_add_epi64(
                    o0, _mm512_mul_epu32(_mm512_srli_epi64(s0, 32), vl));
            }
            r0 = avx512_mont_reduce64(e0, o0, v_qinv, v_q);
            if (base != 0) {
                r0 = avx512_caddq(
                    _mm512_sub_epi32(
                        _mm512_add_epi32(
                            _mm512_loadu_si512((const void *)(out + j)),
                            r0),
                        v_q),
                    v_q);
            }
            _mm512_storeu_si512((void *)(out + j), r0);
        }

        if (j < m) {
            __mmask16 mask = (__mmask16)((1U << (m - j)) - 1U);
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();
            __m512i r0;

            for (i = 0; i < blk; i++) {
                __m512i vl = _mm512_set1_epi64((int64_t)lam_mont[i]);
                __m512i s0 =
                    _mm512_maskz_loadu_epi32(mask, vecs[base + i] + j);
                e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(s0, vl));
                o0 = _mm512_add_epi64(
                    o0, _mm512_mul_epu32(_mm512_srli_epi64(s0, 32), vl));
            }
            r0 = avx512_mont_reduce64(e0, o0, v_qinv, v_q);
            if (base != 0) {
                __m512i prev = _mm512_maskz_loadu_epi32(mask, out + j);
                r0 = avx512_caddq(
                    _mm512_sub_epi32(_mm512_add_epi32(prev, r0), v_q),
                    v_q);
            }
            _mm512_mask_storeu_epi32(out + j, mask, r0);
        }
    }
}

uint32_t fq_vec_dot_avx512(const uint32_t *a, const uint32_t *b, size_t m)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    uint32_t total = 0U;
    size_t j = 0;

    while (j + 16 <= m) {
        size_t chunk_end = j + 16U * FQ_LAZY_MAX_TERMS;
        __m512i acc_even = _mm512_setzero_si512();
        __m512i acc_odd = _mm512_setzero_si512();
        __m512i red;

        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 15U);
        }
        for (; j < chunk_end; j += 16) {
            __m512i va = _mm512_loadu_si512((const void *)(a + j));
            __m512i vb = _mm512_loadu_si512((const void *)(b + j));
            acc_even =
                _mm512_add_epi64(acc_even, _mm512_mul_epu32(va, vb));
            acc_odd = _mm512_add_epi64(
                acc_odd, _mm512_mul_epu32(_mm512_srli_epi64(va, 32),
                                          _mm512_srli_epi64(vb, 32)));
        }
        red = avx512_mont_reduce64(acc_even, acc_odd, v_qinv, v_q);
        {
            uint32_t sum16 = (uint32_t)_mm512_reduce_add_epi32(red);
            sum16 = fq_montgomery_reduce_canon((int64_t)sum16 *
                                               (int64_t)FQ_R2_MOD_Q);
            total = fq_add(total, sum16);
        }
    }

    if (j < m) {
        total = fq_add(total, fq_vec_dot_ref(a + j, b + j, m - j));
    }
    return total;
}

static inline __m512i avx512_add_mod(__m512i va, __m512i vb, __m512i v_q)
{
    return avx512_caddq(_mm512_sub_epi32(_mm512_add_epi32(va, vb), v_q),
                        v_q);
}

static inline __m512i avx512_sub_mod(__m512i va, __m512i vb, __m512i v_q)
{
    return avx512_caddq(_mm512_sub_epi32(va, vb), v_q);
}

static inline __m512i avx512_mont_mul_const(__m512i va, __m512i v_bm64,
                                            __m512i v_qinv, __m512i v_q)
{
    __m512i pe = _mm512_mul_epu32(va, v_bm64);
    __m512i po = _mm512_mul_epu32(_mm512_srli_epi64(va, 32), v_bm64);
    return avx512_mont_reduce64(pe, po, v_qinv, v_q);
}

static inline __m512i avx512_mont_mul_vec(__m512i va, __m512i vb,
                                          __m512i v_qinv, __m512i v_q)
{
    __m512i pe = _mm512_mul_epu32(va, vb);
    __m512i po = _mm512_mul_epu32(_mm512_srli_epi64(va, 32),
                                  _mm512_srli_epi64(vb, 32));
    return avx512_mont_reduce64(pe, po, v_qinv, v_q);
}

static inline uint32_t avx512_hsum_mont(__m512i acc_even, __m512i acc_odd,
                                        __m512i v_qinv, __m512i v_q)
{
    __m512i red = avx512_mont_reduce64(acc_even, acc_odd, v_qinv, v_q);
    uint32_t s = (uint32_t)_mm512_reduce_add_epi32(red);
    return fq_montgomery_reduce_canon((int64_t)s * (int64_t)FQ_R2_MOD_Q);
}

static inline void fq4_scalar_mul_avx512(uint32_t out[4],
                                         const uint32_t a[4],
                                         const uint32_t b[4])
{
    uint32_t bm0 = fq_to_mont(b[0]);
    uint32_t bm1 = fq_to_mont(b[1]);
    uint32_t bm2 = fq_to_mont(b[2]);
    uint32_t bm3 = fq_to_mont(b[3]);
    uint32_t bm5_1 = fq_to_mont(fq_mul(b[1], 5U));
    uint32_t bm5_2 = fq_to_mont(fq_mul(b[2], 5U));
    uint32_t bm5_3 = fq_to_mont(fq_mul(b[3], 5U));
    int64_t a0 = (int64_t)a[0], a1 = (int64_t)a[1];
    int64_t a2 = (int64_t)a[2], a3 = (int64_t)a[3];
    out[0] = fq_montgomery_reduce_canon(
        a0 * (int64_t)bm0 + a1 * (int64_t)bm5_3 + a2 * (int64_t)bm5_2 +
        a3 * (int64_t)bm5_1);
    out[1] = fq_montgomery_reduce_canon(
        a0 * (int64_t)bm1 + a1 * (int64_t)bm0 + a2 * (int64_t)bm5_3 +
        a3 * (int64_t)bm5_2);
    out[2] = fq_montgomery_reduce_canon(
        a0 * (int64_t)bm2 + a1 * (int64_t)bm1 + a2 * (int64_t)bm0 +
        a3 * (int64_t)bm5_3);
    out[3] =
        fq_montgomery_reduce_canon(a0 * (int64_t)bm3 + a1 * (int64_t)bm2 +
                                   a2 * (int64_t)bm1 + a3 * (int64_t)bm0);
}

static inline void avx512_fq4_step16(__m512i *p0, __m512i *p1, __m512i *p2,
                                     __m512i *p3, const __m512i sm[7],
                                     __m512i v_qinv, __m512i v_q)
{
    __m512i x0 = *p0, x1 = *p1, x2 = *p2, x3 = *p3;
    __m512i o0 = _mm512_srli_epi64(x0, 32);
    __m512i o1 = _mm512_srli_epi64(x1, 32);
    __m512i o2 = _mm512_srli_epi64(x2, 32);
    __m512i o3 = _mm512_srli_epi64(x3, 32);
    __m512i e, o;

    e = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(x0, sm[0]),
                                          _mm512_mul_epu32(x1, sm[6])),
                         _mm512_add_epi64(_mm512_mul_epu32(x2, sm[5]),
                                          _mm512_mul_epu32(x3, sm[4])));
    o = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(o0, sm[0]),
                                          _mm512_mul_epu32(o1, sm[6])),
                         _mm512_add_epi64(_mm512_mul_epu32(o2, sm[5]),
                                          _mm512_mul_epu32(o3, sm[4])));
    *p0 = avx512_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(x0, sm[1]),
                                          _mm512_mul_epu32(x1, sm[0])),
                         _mm512_add_epi64(_mm512_mul_epu32(x2, sm[6]),
                                          _mm512_mul_epu32(x3, sm[5])));
    o = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(o0, sm[1]),
                                          _mm512_mul_epu32(o1, sm[0])),
                         _mm512_add_epi64(_mm512_mul_epu32(o2, sm[6]),
                                          _mm512_mul_epu32(o3, sm[5])));
    *p1 = avx512_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(x0, sm[2]),
                                          _mm512_mul_epu32(x1, sm[1])),
                         _mm512_add_epi64(_mm512_mul_epu32(x2, sm[0]),
                                          _mm512_mul_epu32(x3, sm[6])));
    o = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(o0, sm[2]),
                                          _mm512_mul_epu32(o1, sm[1])),
                         _mm512_add_epi64(_mm512_mul_epu32(o2, sm[0]),
                                          _mm512_mul_epu32(o3, sm[6])));
    *p2 = avx512_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(x0, sm[3]),
                                          _mm512_mul_epu32(x1, sm[2])),
                         _mm512_add_epi64(_mm512_mul_epu32(x2, sm[1]),
                                          _mm512_mul_epu32(x3, sm[0])));
    o = _mm512_add_epi64(_mm512_add_epi64(_mm512_mul_epu32(o0, sm[3]),
                                          _mm512_mul_epu32(o1, sm[2])),
                         _mm512_add_epi64(_mm512_mul_epu32(o2, sm[1]),
                                          _mm512_mul_epu32(o3, sm[0])));
    *p3 = avx512_mont_reduce64(e, o, v_qinv, v_q);
}

void fq_vec_dot4_avx512(uint32_t out[4], const uint32_t *const f_c[4],
                        const uint32_t *g_fq, size_t m)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    while (j + 16U <= m) {
        size_t chunk_end = j + 16U * FQ_LAZY_MAX_TERMS;
        __m512i e0 = _mm512_setzero_si512(), o0 = _mm512_setzero_si512();
        __m512i e1 = _mm512_setzero_si512(), o1 = _mm512_setzero_si512();
        __m512i e2 = _mm512_setzero_si512(), o2 = _mm512_setzero_si512();
        __m512i e3 = _mm512_setzero_si512(), o3 = _mm512_setzero_si512();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 15U);
        }
        for (; j < chunk_end; j += 16U) {
            __m512i vg = _mm512_loadu_si512((const void *)(g_fq + j));
            __m512i vgo = _mm512_srli_epi64(vg, 32);
            __m512i f0 = _mm512_loadu_si512((const void *)(f_c[0] + j));
            __m512i f1 = _mm512_loadu_si512((const void *)(f_c[1] + j));
            __m512i f2 = _mm512_loadu_si512((const void *)(f_c[2] + j));
            __m512i f3 = _mm512_loadu_si512((const void *)(f_c[3] + j));
            e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(f0, vg));
            o0 = _mm512_add_epi64(
                o0, _mm512_mul_epu32(_mm512_srli_epi64(f0, 32), vgo));
            e1 = _mm512_add_epi64(e1, _mm512_mul_epu32(f1, vg));
            o1 = _mm512_add_epi64(
                o1, _mm512_mul_epu32(_mm512_srli_epi64(f1, 32), vgo));
            e2 = _mm512_add_epi64(e2, _mm512_mul_epu32(f2, vg));
            o2 = _mm512_add_epi64(
                o2, _mm512_mul_epu32(_mm512_srli_epi64(f2, 32), vgo));
            e3 = _mm512_add_epi64(e3, _mm512_mul_epu32(f3, vg));
            o3 = _mm512_add_epi64(
                o3, _mm512_mul_epu32(_mm512_srli_epi64(f3, 32), vgo));
        }
        t0 = fq_add(t0, avx512_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx512_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx512_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx512_hsum_mont(e3, o3, v_qinv, v_q));
    }
    if (j < m) {
        const uint32_t *ft[4] = {f_c[0] + j, f_c[1] + j, f_c[2] + j,
                                 f_c[3] + j};
        uint32_t tail[4];
        fq_vec_dot4_ref(tail, ft, g_fq + j, m - j);
        t0 = fq_add(t0, tail[0]);
        t1 = fq_add(t1, tail[1]);
        t2 = fq_add(t2, tail[2]);
        t3 = fq_add(t3, tail[3]);
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

void fq4_vec_dot_soa_avx512(uint32_t out[4], const uint32_t *const f_c[4],
                            const uint32_t *const g_c[4], size_t m)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    /* 16 vector steps * 16*(q-1)^2 per step <= 256*(q-1)^2 < 2^31 * q. */
    while (j + 16U <= m) {
        size_t chunk_end = j + 16U * 16U;
        __m512i e0 = _mm512_setzero_si512(), o0 = _mm512_setzero_si512();
        __m512i e1 = _mm512_setzero_si512(), o1 = _mm512_setzero_si512();
        __m512i e2 = _mm512_setzero_si512(), o2 = _mm512_setzero_si512();
        __m512i e3 = _mm512_setzero_si512(), o3 = _mm512_setzero_si512();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 15U);
        }
        for (; j < chunk_end; j += 16U) {
            __m512i f0 = _mm512_loadu_si512((const void *)(f_c[0] + j));
            __m512i f1 = _mm512_loadu_si512((const void *)(f_c[1] + j));
            __m512i f2 = _mm512_loadu_si512((const void *)(f_c[2] + j));
            __m512i f3 = _mm512_loadu_si512((const void *)(f_c[3] + j));
            __m512i g0 = _mm512_loadu_si512((const void *)(g_c[0] + j));
            __m512i g1 = _mm512_loadu_si512((const void *)(g_c[1] + j));
            __m512i g2 = _mm512_loadu_si512((const void *)(g_c[2] + j));
            __m512i g3 = _mm512_loadu_si512((const void *)(g_c[3] + j));
            __m512i g1_5 = _mm512_add_epi32(g1, _mm512_slli_epi32(g1, 2));
            __m512i g2_5 = _mm512_add_epi32(g2, _mm512_slli_epi32(g2, 2));
            __m512i g3_5 = _mm512_add_epi32(g3, _mm512_slli_epi32(g3, 2));

            __m512i f0o = _mm512_srli_epi64(f0, 32);
            __m512i f1o = _mm512_srli_epi64(f1, 32);
            __m512i f2o = _mm512_srli_epi64(f2, 32);
            __m512i f3o = _mm512_srli_epi64(f3, 32);
            __m512i g0o = _mm512_srli_epi64(g0, 32);
            __m512i g1o = _mm512_srli_epi64(g1, 32);
            __m512i g2o = _mm512_srli_epi64(g2, 32);
            __m512i g3o = _mm512_srli_epi64(g3, 32);
            __m512i g1_5o = _mm512_srli_epi64(g1_5, 32);
            __m512i g2_5o = _mm512_srli_epi64(g2_5, 32);
            __m512i g3_5o = _mm512_srli_epi64(g3_5, 32);

            e0 = _mm512_add_epi64(
                e0, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0, g0),
                                         _mm512_mul_epu32(f1, g3_5)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2, g2_5),
                                         _mm512_mul_epu32(f3, g1_5))));
            o0 = _mm512_add_epi64(
                o0, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0o, g0o),
                                         _mm512_mul_epu32(f1o, g3_5o)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2o, g2_5o),
                                         _mm512_mul_epu32(f3o, g1_5o))));

            e1 = _mm512_add_epi64(
                e1, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0, g1),
                                         _mm512_mul_epu32(f1, g0)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2, g3_5),
                                         _mm512_mul_epu32(f3, g2_5))));
            o1 = _mm512_add_epi64(
                o1, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0o, g1o),
                                         _mm512_mul_epu32(f1o, g0o)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2o, g3_5o),
                                         _mm512_mul_epu32(f3o, g2_5o))));

            e2 = _mm512_add_epi64(
                e2, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0, g2),
                                         _mm512_mul_epu32(f1, g1)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2, g0),
                                         _mm512_mul_epu32(f3, g3_5))));
            o2 = _mm512_add_epi64(
                o2, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0o, g2o),
                                         _mm512_mul_epu32(f1o, g1o)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2o, g0o),
                                         _mm512_mul_epu32(f3o, g3_5o))));

            e3 = _mm512_add_epi64(
                e3, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0, g3),
                                         _mm512_mul_epu32(f1, g2)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2, g1),
                                         _mm512_mul_epu32(f3, g0))));
            o3 = _mm512_add_epi64(
                o3, _mm512_add_epi64(
                        _mm512_add_epi64(_mm512_mul_epu32(f0o, g3o),
                                         _mm512_mul_epu32(f1o, g2o)),
                        _mm512_add_epi64(_mm512_mul_epu32(f2o, g1o),
                                         _mm512_mul_epu32(f3o, g0o))));
        }
        t0 = fq_add(t0, avx512_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx512_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx512_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx512_hsum_mont(e3, o3, v_qinv, v_q));
    }
    if (j < m) {
        const uint32_t *ft[4] = {f_c[0] + j, f_c[1] + j, f_c[2] + j,
                                 f_c[3] + j};
        const uint32_t *gt[4] = {g_c[0] + j, g_c[1] + j, g_c[2] + j,
                                 g_c[3] + j};
        uint32_t tail[4];
        fq4_vec_dot_soa_ref(tail, ft, gt, m - j);
        t0 = fq_add(t0, tail[0]);
        t1 = fq_add(t1, tail[1]);
        t2 = fq_add(t2, tail[2]);
        t3 = fq_add(t3, tail[3]);
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

static void avx512_init_fq4_pow16(__m512i *p0, __m512i *p1, __m512i *p2,
                                  __m512i *p3, __m512i sm16[7],
                                  const uint32_t start_pow[4],
                                  const uint32_t step_coin[4])
{
    uint32_t init_c[4][16];
    uint32_t cur[4] = {start_pow[0], start_pow[1], start_pow[2],
                       start_pow[3]};
    uint32_t s2[4], s4[4], s8[4], s16[4];
    int k;

    for (k = 0; k < 16; k++) {
        init_c[0][k] = cur[0];
        init_c[1][k] = cur[1];
        init_c[2][k] = cur[2];
        init_c[3][k] = cur[3];
        if (k < 15) {
            fq4_scalar_mul_avx512(cur, cur, step_coin);
        }
    }
    *p0 = _mm512_loadu_si512((const void *)init_c[0]);
    *p1 = _mm512_loadu_si512((const void *)init_c[1]);
    *p2 = _mm512_loadu_si512((const void *)init_c[2]);
    *p3 = _mm512_loadu_si512((const void *)init_c[3]);

    fq4_scalar_mul_avx512(s2, step_coin, step_coin);
    fq4_scalar_mul_avx512(s4, s2, s2);
    fq4_scalar_mul_avx512(s8, s4, s4);
    fq4_scalar_mul_avx512(s16, s8, s8);

    sm16[0] = _mm512_set1_epi64((int64_t)fq_to_mont(s16[0]));
    sm16[1] = _mm512_set1_epi64((int64_t)fq_to_mont(s16[1]));
    sm16[2] = _mm512_set1_epi64((int64_t)fq_to_mont(s16[2]));
    sm16[3] = _mm512_set1_epi64((int64_t)fq_to_mont(s16[3]));
    sm16[4] = _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(s16[1], 5U)));
    sm16[5] = _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(s16[2], 5U)));
    sm16[6] = _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(s16[3], 5U)));
}

void fq4_pow_dot_fq_avx512(uint32_t out[4], const uint32_t start_pow[4],
                           const uint32_t step_coin[4],
                           const uint32_t *vec, size_t m,
                           uint32_t next_pow_out[4])
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __m512i p0, p1, p2, p3;
    __m512i sm16[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 16U) {
        fq4_pow_dot_fq_ref(out, start_pow, step_coin, vec, m,
                           next_pow_out);
        return;
    }

    avx512_init_fq4_pow16(&p0, &p1, &p2, &p3, sm16, start_pow, step_coin);

    while (j + 16U <= m) {
        size_t chunk_end = j + 16U * FQ_LAZY_MAX_TERMS;
        __m512i e0 = _mm512_setzero_si512(), o0 = _mm512_setzero_si512();
        __m512i e1 = _mm512_setzero_si512(), o1 = _mm512_setzero_si512();
        __m512i e2 = _mm512_setzero_si512(), o2 = _mm512_setzero_si512();
        __m512i e3 = _mm512_setzero_si512(), o3 = _mm512_setzero_si512();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 15U);
        }
        for (; j < chunk_end; j += 16U) {
            __m512i vv = _mm512_loadu_si512((const void *)(vec + j));
            __m512i vvo = _mm512_srli_epi64(vv, 32);
            e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(p0, vv));
            o0 = _mm512_add_epi64(
                o0, _mm512_mul_epu32(_mm512_srli_epi64(p0, 32), vvo));
            e1 = _mm512_add_epi64(e1, _mm512_mul_epu32(p1, vv));
            o1 = _mm512_add_epi64(
                o1, _mm512_mul_epu32(_mm512_srli_epi64(p1, 32), vvo));
            e2 = _mm512_add_epi64(e2, _mm512_mul_epu32(p2, vv));
            o2 = _mm512_add_epi64(
                o2, _mm512_mul_epu32(_mm512_srli_epi64(p2, 32), vvo));
            e3 = _mm512_add_epi64(e3, _mm512_mul_epu32(p3, vv));
            o3 = _mm512_add_epi64(
                o3, _mm512_mul_epu32(_mm512_srli_epi64(p3, 32), vvo));
            avx512_fq4_step16(&p0, &p1, &p2, &p3, sm16, v_qinv, v_q);
        }
        t0 = fq_add(t0, avx512_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx512_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx512_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx512_hsum_mont(e3, o3, v_qinv, v_q));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t lanes0[16];
        uint32_t cur_p[4];
        _mm512_storeu_si512((void *)lanes0, p0);
        cur_p[0] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p1);
        cur_p[1] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p2);
        cur_p[2] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p3);
        cur_p[3] = lanes0[0];
        if (j < m) {
            uint32_t tail[4];
            fq4_pow_dot_fq_ref(tail, cur_p, step_coin, vec + j, m - j,
                               next_pow_out);
            t0 = fq_add(t0, tail[0]);
            t1 = fq_add(t1, tail[1]);
            t2 = fq_add(t2, tail[2]);
            t3 = fq_add(t3, tail[3]);
        } else if (next_pow_out != NULL) {
            next_pow_out[0] = cur_p[0];
            next_pow_out[1] = cur_p[1];
            next_pow_out[2] = cur_p[2];
            next_pow_out[3] = cur_p[3];
        }
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

void fq4_delin_scalars_avx512(uint32_t *x_out[4], uint32_t z_out[4],
                              const uint32_t start_pow[4],
                              const uint32_t step_coin[4],
                              const uint32_t *x_in, const uint32_t *z_in,
                              size_t m, uint32_t next_pow_out[4])
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    __m512i p0, p1, p2, p3;
    __m512i sm16[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 16U) {
        fq4_delin_scalars_ref(x_out, z_out, start_pow, step_coin, x_in,
                              z_in, m, next_pow_out);
        return;
    }

    avx512_init_fq4_pow16(&p0, &p1, &p2, &p3, sm16, start_pow, step_coin);

    while (j + 16U <= m) {
        size_t chunk_end = j + 16U * FQ_LAZY_MAX_TERMS;
        __m512i e0 = _mm512_setzero_si512(), o0 = _mm512_setzero_si512();
        __m512i e1 = _mm512_setzero_si512(), o1 = _mm512_setzero_si512();
        __m512i e2 = _mm512_setzero_si512(), o2 = _mm512_setzero_si512();
        __m512i e3 = _mm512_setzero_si512(), o3 = _mm512_setzero_si512();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 15U);
        }
        for (; j < chunk_end; j += 16U) {
            __m512i vx = _mm512_loadu_si512((const void *)(x_in + j));
            __m512i vz = _mm512_loadu_si512((const void *)(z_in + j));
            __m512i vzo = _mm512_srli_epi64(vz, 32);
            __m512i vxm = avx512_mont_mul_const(vx, v_r2, v_qinv, v_q);
            __m512i vxmo = _mm512_srli_epi64(vxm, 32);
            __m512i p0o = _mm512_srli_epi64(p0, 32);
            __m512i p1o = _mm512_srli_epi64(p1, 32);
            __m512i p2o = _mm512_srli_epi64(p2, 32);
            __m512i p3o = _mm512_srli_epi64(p3, 32);

            _mm512_storeu_si512(
                (void *)(x_out[0] + j),
                avx512_mont_reduce64(_mm512_mul_epu32(p0, vxm),
                                     _mm512_mul_epu32(p0o, vxmo), v_qinv,
                                     v_q));
            _mm512_storeu_si512(
                (void *)(x_out[1] + j),
                avx512_mont_reduce64(_mm512_mul_epu32(p1, vxm),
                                     _mm512_mul_epu32(p1o, vxmo), v_qinv,
                                     v_q));
            _mm512_storeu_si512(
                (void *)(x_out[2] + j),
                avx512_mont_reduce64(_mm512_mul_epu32(p2, vxm),
                                     _mm512_mul_epu32(p2o, vxmo), v_qinv,
                                     v_q));
            _mm512_storeu_si512(
                (void *)(x_out[3] + j),
                avx512_mont_reduce64(_mm512_mul_epu32(p3, vxm),
                                     _mm512_mul_epu32(p3o, vxmo), v_qinv,
                                     v_q));

            e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(p0, vz));
            o0 = _mm512_add_epi64(o0, _mm512_mul_epu32(p0o, vzo));
            e1 = _mm512_add_epi64(e1, _mm512_mul_epu32(p1, vz));
            o1 = _mm512_add_epi64(o1, _mm512_mul_epu32(p1o, vzo));
            e2 = _mm512_add_epi64(e2, _mm512_mul_epu32(p2, vz));
            o2 = _mm512_add_epi64(o2, _mm512_mul_epu32(p2o, vzo));
            e3 = _mm512_add_epi64(e3, _mm512_mul_epu32(p3, vz));
            o3 = _mm512_add_epi64(o3, _mm512_mul_epu32(p3o, vzo));

            avx512_fq4_step16(&p0, &p1, &p2, &p3, sm16, v_qinv, v_q);
        }
        t0 = fq_add(t0, avx512_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx512_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx512_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx512_hsum_mont(e3, o3, v_qinv, v_q));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t lanes0[16];
        uint32_t cur_p[4];
        _mm512_storeu_si512((void *)lanes0, p0);
        cur_p[0] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p1);
        cur_p[1] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p2);
        cur_p[2] = lanes0[0];
        _mm512_storeu_si512((void *)lanes0, p3);
        cur_p[3] = lanes0[0];
        if (j < m) {
            uint32_t *xt[4] = {x_out[0] + j, x_out[1] + j, x_out[2] + j,
                               x_out[3] + j};
            uint32_t tail[4];
            fq4_delin_scalars_ref(xt, tail, cur_p, step_coin, x_in + j,
                                  z_in + j, m - j, next_pow_out);
            t0 = fq_add(t0, tail[0]);
            t1 = fq_add(t1, tail[1]);
            t2 = fq_add(t2, tail[2]);
            t3 = fq_add(t3, tail[3]);
        } else if (next_pow_out != NULL) {
            next_pow_out[0] = cur_p[0];
            next_pow_out[1] = cur_p[1];
            next_pow_out[2] = cur_p[2];
            next_pow_out[3] = cur_p[3];
        }
    }
    z_out[0] = t0;
    z_out[1] = t1;
    z_out[2] = t2;
    z_out[3] = t3;
}

static inline __m512i avx512_mont_mul_const_signed_lazy(__m512i va,
                                                        __m512i v_bm64,
                                                        __m512i v_qinv,
                                                        __m512i v_q)
{
    __m512i pe = _mm512_mul_epi32(va, v_bm64);
    __m512i po = _mm512_mul_epi32(_mm512_srli_epi64(va, 32), v_bm64);
    __m512i te = _mm512_mul_epi32(pe, v_qinv);
    __m512i to = _mm512_mul_epi32(po, v_qinv);
    __m512i re = _mm512_sub_epi64(pe, _mm512_mul_epi32(te, v_q));
    __m512i ro = _mm512_sub_epi64(po, _mm512_mul_epi32(to, v_q));
    return _mm512_mask_blend_epi32((__mmask16)0xAAAAU,
                                   _mm512_srli_epi64(re, 32), ro);
}

static inline __m512i avx512_mont_mul_const_signed_canon(__m512i va,
                                                         __m512i v_bm64,
                                                         __m512i v_qinv,
                                                         __m512i v_q)
{
    return avx512_caddq(
        avx512_mont_mul_const_signed_lazy(va, v_bm64, v_qinv, v_q), v_q);
}

/*
 * Montgomery product by a constant twiddle w with its companion
 * wq = w * q^{-1} mod 2^32 broadcast to all lanes. The quotient
 * m = a * wq mod 2^32 equals the one of avx512_mont_reduce64 applied to
 * a * w, so the lazy result in (-q, q) is the same, but a * w and m * q
 * no longer wait on each other's products; odd lanes are moved with
 * shuffles instead of shifts.
 */
typedef struct {
    __m512i w, wq;
} avx512_tw_t;

static inline avx512_tw_t avx512_tw(uint32_t w)
{
    avx512_tw_t t;
    t.w = _mm512_set1_epi32((int32_t)w);
    t.wq = _mm512_set1_epi32((int32_t)(w * (uint32_t)FQ_QINV));
    return t;
}

static inline __m512i avx512_mont_tw_lazy(__m512i a, avx512_tw_t t,
                                          __m512i v_q)
{
    __m512i m = _mm512_mullo_epi32(a, t.wq);
    __m512i a_o = _mm512_shuffle_epi32(a, (_MM_PERM_ENUM)0xF5);
    __m512i m_o = _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0xF5);
    __m512i r_e = _mm512_sub_epi64(_mm512_mul_epi32(a, t.w),
                                   _mm512_mul_epi32(m, v_q));
    __m512i r_o = _mm512_sub_epi64(_mm512_mul_epi32(a_o, t.w),
                                   _mm512_mul_epi32(m_o, v_q));
    return _mm512_mask_shuffle_epi32(r_o, (__mmask16)0x5555U, r_e,
                                     (_MM_PERM_ENUM)0xF5);
}

static inline __m512i avx512_mont_tw_canon(__m512i a, avx512_tw_t t,
                                           __m512i v_q)
{
    return avx512_caddq(avx512_mont_tw_lazy(a, t, v_q), v_q);
}

static void fq_ntt_16_stages_avx512_plain(uint32_t *tile, size_t n_slots,
                                          const uint32_t *twiddles_mont)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t len = 1U;
    size_t start, j;

    /*
     * Fused 3-stage radix-8 Cooley-Tukey butterflies:
     * Keeps all 8 16-lane vectors in ZMM registers across three stages,
     * cutting L1/L2 tile traffic by 33% and using unreduced signed sums
     * (|x| < 3*q) on every branch immediately followed by a twiddle
     * multiplication, with zero extra Montgomery multiplications.
     */
    for (; 8U * len <= n_slots; len <<= 3U) {
        size_t len2 = 2U * len;
        size_t len4 = 4U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        const uint32_t *tw4 = twiddles_mont + (len4 - 1U);
        __m512i vw2_1 = _mm512_set1_epi64((int64_t)tw2[len]);
        __m512i vw4_1 = _mm512_set1_epi64((int64_t)tw4[len]);
        __m512i vw4_2 = _mm512_set1_epi64((int64_t)tw4[2U * len]);
        __m512i vw4_3 = _mm512_set1_epi64((int64_t)tw4[3U * len]);

        for (start = 0U; start < n_slots; start += 8U * len) {
            {
                uint32_t *p0 = tile + (start + 0U * len) * 16U;
                uint32_t *p1 = tile + (start + 1U * len) * 16U;
                uint32_t *p2 = tile + (start + 2U * len) * 16U;
                uint32_t *p3 = tile + (start + 3U * len) * 16U;
                uint32_t *p4 = tile + (start + 4U * len) * 16U;
                uint32_t *p5 = tile + (start + 5U * len) * 16U;
                uint32_t *p6 = tile + (start + 6U * len) * 16U;
                uint32_t *p7 = tile + (start + 7U * len) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i s4 = _mm512_loadu_si512((const void *)p4);
                __m512i s5 = _mm512_loadu_si512((const void *)p5);
                __m512i s6 = _mm512_loadu_si512((const void *)p6);
                __m512i s7 = _mm512_loadu_si512((const void *)p7);

                __m512i a0 = avx512_add_mod(s0, s1, v_q);
                __m512i a1 = avx512_sub_mod(s0, s1, v_q);
                __m512i a2 = avx512_add_mod(s2, s3, v_q);
                __m512i a3 = _mm512_sub_epi32(s2, s3);
                __m512i a4 = avx512_add_mod(s4, s5, v_q);
                __m512i a5 = avx512_sub_mod(s4, s5, v_q);
                __m512i a6 = avx512_add_mod(s6, s7, v_q);
                __m512i a7 = _mm512_sub_epi32(s6, s7);

                __m512i u3 = avx512_mont_mul_const_signed_canon(
                    a3, vw2_1, v_qinv, v_q);
                __m512i u7 = avx512_mont_mul_const_signed_canon(
                    a7, vw2_1, v_qinv, v_q);

                __m512i b0 = avx512_add_mod(a0, a2, v_q);
                __m512i b2 = avx512_sub_mod(a0, a2, v_q);
                __m512i b1 = avx512_add_mod(a1, u3, v_q);
                __m512i b3 = avx512_sub_mod(a1, u3, v_q);
                __m512i b4 = avx512_add_mod(a4, a6, v_q);
                __m512i b6 = _mm512_sub_epi32(a4, a6);
                __m512i b5 = _mm512_add_epi32(a5, u7);
                __m512i b7 = _mm512_sub_epi32(a5, u7);

                __m512i v5 = avx512_mont_mul_const_signed_canon(
                    b5, vw4_1, v_qinv, v_q);
                __m512i v6 = avx512_mont_mul_const_signed_canon(
                    b6, vw4_2, v_qinv, v_q);
                __m512i v7 = avx512_mont_mul_const_signed_canon(
                    b7, vw4_3, v_qinv, v_q);

                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(b0, b4, v_q));
                _mm512_storeu_si512((void *)p4,
                                    avx512_sub_mod(b0, b4, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p5,
                                    avx512_sub_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_add_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p6,
                                    avx512_sub_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_add_mod(b3, v7, v_q));
                _mm512_storeu_si512((void *)p7,
                                    avx512_sub_mod(b3, v7, v_q));
            }

            for (j = 1U; j < len; j++) {
                __m512i vw1 = _mm512_set1_epi64((int64_t)tw1[j]);
                __m512i vw2a = _mm512_set1_epi64((int64_t)tw2[j]);
                __m512i vw2b = _mm512_set1_epi64((int64_t)tw2[len + j]);
                __m512i vw4a = _mm512_set1_epi64((int64_t)tw4[j]);
                __m512i vw4b = _mm512_set1_epi64((int64_t)tw4[len + j]);
                __m512i vw4c =
                    _mm512_set1_epi64((int64_t)tw4[2U * len + j]);
                __m512i vw4d =
                    _mm512_set1_epi64((int64_t)tw4[3U * len + j]);
                uint32_t *p0 = tile + (start + 0U * len + j) * 16U;
                uint32_t *p1 = tile + (start + 1U * len + j) * 16U;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U;
                uint32_t *p4 = tile + (start + 4U * len + j) * 16U;
                uint32_t *p5 = tile + (start + 5U * len + j) * 16U;
                uint32_t *p6 = tile + (start + 6U * len + j) * 16U;
                uint32_t *p7 = tile + (start + 7U * len + j) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i s4 = _mm512_loadu_si512((const void *)p4);
                __m512i s5 = _mm512_loadu_si512((const void *)p5);
                __m512i s6 = _mm512_loadu_si512((const void *)p6);
                __m512i s7 = _mm512_loadu_si512((const void *)p7);

                __m512i t1 = avx512_mont_mul_const(s1, vw1, v_qinv, v_q);
                __m512i t3 = avx512_mont_mul_const(s3, vw1, v_qinv, v_q);
                __m512i t5 = avx512_mont_mul_const(s5, vw1, v_qinv, v_q);
                __m512i t7 = avx512_mont_mul_const(s7, vw1, v_qinv, v_q);

                __m512i a0 = avx512_add_mod(s0, t1, v_q);
                __m512i a1 = avx512_sub_mod(s0, t1, v_q);
                __m512i a2 = _mm512_add_epi32(s2, t3);
                __m512i a3 = _mm512_sub_epi32(s2, t3);
                __m512i a4 = _mm512_add_epi32(s4, t5);
                __m512i a5 = _mm512_sub_epi32(s4, t5);
                __m512i a6 = _mm512_add_epi32(s6, t7);
                __m512i a7 = _mm512_sub_epi32(s6, t7);

                __m512i u2 = avx512_mont_mul_const_signed_canon(
                    a2, vw2a, v_qinv, v_q);
                __m512i u6 = avx512_mont_mul_const_signed_canon(
                    a6, vw2a, v_qinv, v_q);
                __m512i u3 = avx512_mont_mul_const_signed_canon(
                    a3, vw2b, v_qinv, v_q);
                __m512i u7 = avx512_mont_mul_const_signed_canon(
                    a7, vw2b, v_qinv, v_q);

                __m512i b0 = avx512_add_mod(a0, u2, v_q);
                __m512i b2 = avx512_sub_mod(a0, u2, v_q);
                __m512i b1 = avx512_add_mod(a1, u3, v_q);
                __m512i b3 = avx512_sub_mod(a1, u3, v_q);
                __m512i b4 = _mm512_add_epi32(a4, u6);
                __m512i b6 = _mm512_sub_epi32(a4, u6);
                __m512i b5 = _mm512_add_epi32(a5, u7);
                __m512i b7 = _mm512_sub_epi32(a5, u7);

                __m512i v4 = avx512_mont_mul_const_signed_canon(
                    b4, vw4a, v_qinv, v_q);
                __m512i v5 = avx512_mont_mul_const_signed_canon(
                    b5, vw4b, v_qinv, v_q);
                __m512i v6 = avx512_mont_mul_const_signed_canon(
                    b6, vw4c, v_qinv, v_q);
                __m512i v7 = avx512_mont_mul_const_signed_canon(
                    b7, vw4d, v_qinv, v_q);

                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(b0, v4, v_q));
                _mm512_storeu_si512((void *)p4,
                                    avx512_sub_mod(b0, v4, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p5,
                                    avx512_sub_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_add_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p6,
                                    avx512_sub_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_add_mod(b3, v7, v_q));
                _mm512_storeu_si512((void *)p7,
                                    avx512_sub_mod(b3, v7, v_q));
            }
        }
    }

    for (; 4U * len <= n_slots; len <<= 2U) {
        size_t len2 = 2U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        __m512i vw2b0 = _mm512_set1_epi64((int64_t)tw2[len]);

        for (start = 0U; start < n_slots; start += 4U * len) {
            {
                uint32_t *p0 = tile + (start + 0U) * 16U;
                uint32_t *p1 = tile + (start + len) * 16U;
                uint32_t *p2 = tile + (start + 2U * len) * 16U;
                uint32_t *p3 = tile + (start + 3U * len) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i u0 = avx512_add_mod(s0, s1, v_q);
                __m512i u1 = avx512_sub_mod(s0, s1, v_q);
                __m512i u2 = avx512_add_mod(s2, s3, v_q);
                __m512i u3 = _mm512_sub_epi32(s2, s3);
                __m512i t4 = avx512_mont_mul_const_signed_canon(
                    u3, vw2b0, v_qinv, v_q);
                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(u0, u2, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_sub_mod(u0, u2, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(u1, t4, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_sub_mod(u1, t4, v_q));
            }
            for (j = 1U; j < len; j++) {
                __m512i vw1 = _mm512_set1_epi64((int64_t)tw1[j]);
                __m512i vw2a = _mm512_set1_epi64((int64_t)tw2[j]);
                __m512i vw2b = _mm512_set1_epi64((int64_t)tw2[len + j]);
                uint32_t *p0 = tile + (start + j) * 16U;
                uint32_t *p1 = tile + (start + len + j) * 16U;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i t1 = avx512_mont_mul_const(s1, vw1, v_qinv, v_q);
                __m512i t2 = avx512_mont_mul_const(s3, vw1, v_qinv, v_q);
                __m512i u0 = avx512_add_mod(s0, t1, v_q);
                __m512i u1 = avx512_sub_mod(s0, t1, v_q);
                __m512i u2 = _mm512_add_epi32(s2, t2);
                __m512i u3 = _mm512_sub_epi32(s2, t2);
                __m512i t3 = avx512_mont_mul_const_signed_canon(
                    u2, vw2a, v_qinv, v_q);
                __m512i t4 = avx512_mont_mul_const_signed_canon(
                    u3, vw2b, v_qinv, v_q);
                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(u0, t3, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_sub_mod(u0, t3, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(u1, t4, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_sub_mod(u1, t4, v_q));
            }
        }
    }

    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            {
                uint32_t *p0 = tile + start * 16U;
                uint32_t *p1 = tile + (start + len) * 16U;
                __m512i u = _mm512_loadu_si512((const void *)p0);
                __m512i v = _mm512_loadu_si512((const void *)p1);
                _mm512_storeu_si512((void *)p0, avx512_add_mod(u, v, v_q));
                _mm512_storeu_si512((void *)p1, avx512_sub_mod(u, v, v_q));
            }
            for (j = 1U; j < len; j++) {
                __m512i vw = _mm512_set1_epi64((int64_t)tw[j]);
                uint32_t *p0 = tile + (start + j) * 16U;
                uint32_t *p1 = tile + (start + len + j) * 16U;
                __m512i u = _mm512_loadu_si512((const void *)p0);
                __m512i t = avx512_mont_mul_const(
                    _mm512_loadu_si512((const void *)p1), vw, v_qinv, v_q);
                _mm512_storeu_si512((void *)p0, avx512_add_mod(u, t, v_q));
                _mm512_storeu_si512((void *)p1, avx512_sub_mod(u, t, v_q));
            }
        }
    }
}

static void fq_ntt_16_stages_avx512_tw(uint32_t *tile, size_t n_slots,
                                       const uint32_t *twiddles_mont)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t len = 1U;
    size_t start, j;

    /*
     * Fused 3-stage radix-8 Cooley-Tukey butterflies:
     * Keeps all 8 16-lane vectors in ZMM registers across three stages,
     * cutting L1/L2 tile traffic by 33% and using unreduced signed sums
     * (|x| < 3*q) on every branch immediately followed by a twiddle
     * multiplication, with zero extra Montgomery multiplications.
     */
    for (; 8U * len <= n_slots; len <<= 3U) {
        size_t len2 = 2U * len;
        size_t len4 = 4U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        const uint32_t *tw4 = twiddles_mont + (len4 - 1U);
        const avx512_tw_t vw2_1 = avx512_tw(tw2[len]);
        const avx512_tw_t vw4_1 = avx512_tw(tw4[len]);
        const avx512_tw_t vw4_2 = avx512_tw(tw4[2U * len]);
        const avx512_tw_t vw4_3 = avx512_tw(tw4[3U * len]);

        for (start = 0U; start < n_slots; start += 8U * len) {
            {
                uint32_t *p0 = tile + (start + 0U * len) * 16U;
                uint32_t *p1 = tile + (start + 1U * len) * 16U;
                uint32_t *p2 = tile + (start + 2U * len) * 16U;
                uint32_t *p3 = tile + (start + 3U * len) * 16U;
                uint32_t *p4 = tile + (start + 4U * len) * 16U;
                uint32_t *p5 = tile + (start + 5U * len) * 16U;
                uint32_t *p6 = tile + (start + 6U * len) * 16U;
                uint32_t *p7 = tile + (start + 7U * len) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i s4 = _mm512_loadu_si512((const void *)p4);
                __m512i s5 = _mm512_loadu_si512((const void *)p5);
                __m512i s6 = _mm512_loadu_si512((const void *)p6);
                __m512i s7 = _mm512_loadu_si512((const void *)p7);

                __m512i a0 = avx512_add_mod(s0, s1, v_q);
                __m512i a1 = avx512_sub_mod(s0, s1, v_q);
                __m512i a2 = avx512_add_mod(s2, s3, v_q);
                __m512i a3 = _mm512_sub_epi32(s2, s3);
                __m512i a4 = avx512_add_mod(s4, s5, v_q);
                __m512i a5 = avx512_sub_mod(s4, s5, v_q);
                __m512i a6 = avx512_add_mod(s6, s7, v_q);
                __m512i a7 = _mm512_sub_epi32(s6, s7);

                __m512i u3 = avx512_mont_tw_canon(a3, vw2_1, v_q);
                __m512i u7 = avx512_mont_tw_canon(a7, vw2_1, v_q);

                __m512i b0 = avx512_add_mod(a0, a2, v_q);
                __m512i b2 = avx512_sub_mod(a0, a2, v_q);
                __m512i b1 = avx512_add_mod(a1, u3, v_q);
                __m512i b3 = avx512_sub_mod(a1, u3, v_q);
                __m512i b4 = avx512_add_mod(a4, a6, v_q);
                __m512i b6 = _mm512_sub_epi32(a4, a6);
                __m512i b5 = _mm512_add_epi32(a5, u7);
                __m512i b7 = _mm512_sub_epi32(a5, u7);

                __m512i v5 = avx512_mont_tw_canon(b5, vw4_1, v_q);
                __m512i v6 = avx512_mont_tw_canon(b6, vw4_2, v_q);
                __m512i v7 = avx512_mont_tw_canon(b7, vw4_3, v_q);

                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(b0, b4, v_q));
                _mm512_storeu_si512((void *)p4,
                                    avx512_sub_mod(b0, b4, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p5,
                                    avx512_sub_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_add_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p6,
                                    avx512_sub_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_add_mod(b3, v7, v_q));
                _mm512_storeu_si512((void *)p7,
                                    avx512_sub_mod(b3, v7, v_q));
            }

            for (j = 1U; j < len; j++) {
                const avx512_tw_t vw1 = avx512_tw(tw1[j]);
                const avx512_tw_t vw2a = avx512_tw(tw2[j]);
                const avx512_tw_t vw2b = avx512_tw(tw2[len + j]);
                const avx512_tw_t vw4a = avx512_tw(tw4[j]);
                const avx512_tw_t vw4b = avx512_tw(tw4[len + j]);
                const avx512_tw_t vw4c = avx512_tw(tw4[2U * len + j]);
                const avx512_tw_t vw4d = avx512_tw(tw4[3U * len + j]);
                uint32_t *p0 = tile + (start + 0U * len + j) * 16U;
                uint32_t *p1 = tile + (start + 1U * len + j) * 16U;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U;
                uint32_t *p4 = tile + (start + 4U * len + j) * 16U;
                uint32_t *p5 = tile + (start + 5U * len + j) * 16U;
                uint32_t *p6 = tile + (start + 6U * len + j) * 16U;
                uint32_t *p7 = tile + (start + 7U * len + j) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i s4 = _mm512_loadu_si512((const void *)p4);
                __m512i s5 = _mm512_loadu_si512((const void *)p5);
                __m512i s6 = _mm512_loadu_si512((const void *)p6);
                __m512i s7 = _mm512_loadu_si512((const void *)p7);

                __m512i t1 = avx512_mont_tw_canon(s1, vw1, v_q);
                __m512i t3 = avx512_mont_tw_canon(s3, vw1, v_q);
                __m512i t5 = avx512_mont_tw_canon(s5, vw1, v_q);
                __m512i t7 = avx512_mont_tw_canon(s7, vw1, v_q);

                __m512i a0 = avx512_add_mod(s0, t1, v_q);
                __m512i a1 = avx512_sub_mod(s0, t1, v_q);
                __m512i a2 = _mm512_add_epi32(s2, t3);
                __m512i a3 = _mm512_sub_epi32(s2, t3);
                __m512i a4 = _mm512_add_epi32(s4, t5);
                __m512i a5 = _mm512_sub_epi32(s4, t5);
                __m512i a6 = _mm512_add_epi32(s6, t7);
                __m512i a7 = _mm512_sub_epi32(s6, t7);

                __m512i u2 = avx512_mont_tw_canon(a2, vw2a, v_q);
                __m512i u6 = avx512_mont_tw_canon(a6, vw2a, v_q);
                __m512i u3 = avx512_mont_tw_canon(a3, vw2b, v_q);
                __m512i u7 = avx512_mont_tw_canon(a7, vw2b, v_q);

                __m512i b0 = avx512_add_mod(a0, u2, v_q);
                __m512i b2 = avx512_sub_mod(a0, u2, v_q);
                __m512i b1 = avx512_add_mod(a1, u3, v_q);
                __m512i b3 = avx512_sub_mod(a1, u3, v_q);
                __m512i b4 = _mm512_add_epi32(a4, u6);
                __m512i b6 = _mm512_sub_epi32(a4, u6);
                __m512i b5 = _mm512_add_epi32(a5, u7);
                __m512i b7 = _mm512_sub_epi32(a5, u7);

                __m512i v4 = avx512_mont_tw_canon(b4, vw4a, v_q);
                __m512i v5 = avx512_mont_tw_canon(b5, vw4b, v_q);
                __m512i v6 = avx512_mont_tw_canon(b6, vw4c, v_q);
                __m512i v7 = avx512_mont_tw_canon(b7, vw4d, v_q);

                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(b0, v4, v_q));
                _mm512_storeu_si512((void *)p4,
                                    avx512_sub_mod(b0, v4, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p5,
                                    avx512_sub_mod(b1, v5, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_add_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p6,
                                    avx512_sub_mod(b2, v6, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_add_mod(b3, v7, v_q));
                _mm512_storeu_si512((void *)p7,
                                    avx512_sub_mod(b3, v7, v_q));
            }
        }
    }

    for (; 4U * len <= n_slots; len <<= 2U) {
        size_t len2 = 2U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        const avx512_tw_t vw2b0 = avx512_tw(tw2[len]);

        for (start = 0U; start < n_slots; start += 4U * len) {
            {
                uint32_t *p0 = tile + (start + 0U) * 16U;
                uint32_t *p1 = tile + (start + len) * 16U;
                uint32_t *p2 = tile + (start + 2U * len) * 16U;
                uint32_t *p3 = tile + (start + 3U * len) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i u0 = avx512_add_mod(s0, s1, v_q);
                __m512i u1 = avx512_sub_mod(s0, s1, v_q);
                __m512i u2 = avx512_add_mod(s2, s3, v_q);
                __m512i u3 = _mm512_sub_epi32(s2, s3);
                __m512i t4 = avx512_mont_tw_canon(u3, vw2b0, v_q);
                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(u0, u2, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_sub_mod(u0, u2, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(u1, t4, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_sub_mod(u1, t4, v_q));
            }
            for (j = 1U; j < len; j++) {
                const avx512_tw_t vw1 = avx512_tw(tw1[j]);
                const avx512_tw_t vw2a = avx512_tw(tw2[j]);
                const avx512_tw_t vw2b = avx512_tw(tw2[len + j]);
                uint32_t *p0 = tile + (start + j) * 16U;
                uint32_t *p1 = tile + (start + len + j) * 16U;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U;
                __m512i s0 = _mm512_loadu_si512((const void *)p0);
                __m512i s1 = _mm512_loadu_si512((const void *)p1);
                __m512i s2 = _mm512_loadu_si512((const void *)p2);
                __m512i s3 = _mm512_loadu_si512((const void *)p3);
                __m512i t1 = avx512_mont_tw_canon(s1, vw1, v_q);
                __m512i t2 = avx512_mont_tw_canon(s3, vw1, v_q);
                __m512i u0 = avx512_add_mod(s0, t1, v_q);
                __m512i u1 = avx512_sub_mod(s0, t1, v_q);
                __m512i u2 = _mm512_add_epi32(s2, t2);
                __m512i u3 = _mm512_sub_epi32(s2, t2);
                __m512i t3 = avx512_mont_tw_canon(u2, vw2a, v_q);
                __m512i t4 = avx512_mont_tw_canon(u3, vw2b, v_q);
                _mm512_storeu_si512((void *)p0,
                                    avx512_add_mod(u0, t3, v_q));
                _mm512_storeu_si512((void *)p2,
                                    avx512_sub_mod(u0, t3, v_q));
                _mm512_storeu_si512((void *)p1,
                                    avx512_add_mod(u1, t4, v_q));
                _mm512_storeu_si512((void *)p3,
                                    avx512_sub_mod(u1, t4, v_q));
            }
        }
    }

    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            {
                uint32_t *p0 = tile + start * 16U;
                uint32_t *p1 = tile + (start + len) * 16U;
                __m512i u = _mm512_loadu_si512((const void *)p0);
                __m512i v = _mm512_loadu_si512((const void *)p1);
                _mm512_storeu_si512((void *)p0, avx512_add_mod(u, v, v_q));
                _mm512_storeu_si512((void *)p1, avx512_sub_mod(u, v, v_q));
            }
            for (j = 1U; j < len; j++) {
                const avx512_tw_t vw = avx512_tw(tw[j]);
                uint32_t *p0 = tile + (start + j) * 16U;
                uint32_t *p1 = tile + (start + len + j) * 16U;
                __m512i u = _mm512_loadu_si512((const void *)p0);
                __m512i t = avx512_mont_tw_canon(
                    _mm512_loadu_si512((const void *)p1), vw, v_q);
                _mm512_storeu_si512((void *)p0, avx512_add_mod(u, t, v_q));
                _mm512_storeu_si512((void *)p1, avx512_sub_mod(u, t, v_q));
            }
        }
    }
}

/*
 * Barrett-style reduction of |x| < 2^31 to (-q, q): t = round(x / 2^23),
 * x - t * q (q = 2^23 - 2^13 + 1).
 */
static inline __m512i avx512_reduce_lazy(__m512i x, __m512i v_q)
{
    __m512i t = _mm512_srai_epi32(
        _mm512_add_epi32(x, _mm512_set1_epi32(1 << 22)), 23);
    return _mm512_sub_epi32(x, _mm512_mullo_epi32(t, v_q));
}

/* Store of a lazy value: 0 keep, 1 reduce to (-q, q), 2 canonical. */
static inline __attribute__((always_inline)) void avx512_ntt_store(
    uint32_t *p, __m512i x, const int mode, __m512i v_q)
{
    if (mode == 1) {
        x = avx512_reduce_lazy(x, v_q);
    } else if (mode == 2) {
        x = avx512_reduce_lazy(x, v_q);
        x = _mm512_min_epu32(x, _mm512_add_epi32(x, v_q));
    }
    _mm512_storeu_si512((void *)p, x);
}

/*
 * One lazy radix-8 pass (three stages) at distance len. Non-final passes
 * reduce the outputs of the twiddle-free j = 0 blocks to (-q, q) and keep
 * the others lazy; a j >= 1 output grows by at most 3q per pass (three
 * Montgomery outputs in (-q, q)), so starting from |x| < q every value
 * stays below (3p + 1) q after p passes. last != 0: canonical outputs.
 */
static inline __attribute__((always_inline)) void avx512_ntt_r8_pass(
    uint32_t *tile, size_t n_slots, size_t len,
    const uint32_t *twiddles_mont, const int last)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const int mode0 = last ? 2 : 1;
    const int mode = last ? 2 : 0;
    size_t len2 = 2U * len, len4 = 4U * len, start, j;
    const uint32_t *tw1 = twiddles_mont + (len - 1U);
    const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
    const uint32_t *tw4 = twiddles_mont + (len4 - 1U);
    const avx512_tw_t vw2_1 = avx512_tw(tw2[len]);
    const avx512_tw_t vw4_1 = avx512_tw(tw4[len]);
    const avx512_tw_t vw4_2 = avx512_tw(tw4[2U * len]);
    const avx512_tw_t vw4_3 = avx512_tw(tw4[3U * len]);

    for (start = 0U; start < n_slots; start += 8U * len) {
        {
            uint32_t *p[8];
            __m512i x[8], a[8], b[8];
            int k;
            for (k = 0; k < 8; k++) {
                p[k] = tile + (start + (size_t)k * len) * 16U;
                x[k] = _mm512_loadu_si512((const void *)p[k]);
            }
            a[0] = _mm512_add_epi32(x[0], x[1]);
            a[1] = _mm512_sub_epi32(x[0], x[1]);
            a[2] = _mm512_add_epi32(x[2], x[3]);
            a[3] = avx512_mont_tw_lazy(_mm512_sub_epi32(x[2], x[3]), vw2_1,
                                       v_q);
            a[4] = _mm512_add_epi32(x[4], x[5]);
            a[5] = _mm512_sub_epi32(x[4], x[5]);
            a[6] = _mm512_add_epi32(x[6], x[7]);
            a[7] = avx512_mont_tw_lazy(_mm512_sub_epi32(x[6], x[7]), vw2_1,
                                       v_q);
            b[0] = _mm512_add_epi32(a[0], a[2]);
            b[2] = _mm512_sub_epi32(a[0], a[2]);
            b[1] = _mm512_add_epi32(a[1], a[3]);
            b[3] = _mm512_sub_epi32(a[1], a[3]);
            b[4] = _mm512_add_epi32(a[4], a[6]);
            b[6] = avx512_mont_tw_lazy(_mm512_sub_epi32(a[4], a[6]), vw4_2,
                                       v_q);
            b[5] = avx512_mont_tw_lazy(_mm512_add_epi32(a[5], a[7]), vw4_1,
                                       v_q);
            b[7] = avx512_mont_tw_lazy(_mm512_sub_epi32(a[5], a[7]), vw4_3,
                                       v_q);
            avx512_ntt_store(p[0], _mm512_add_epi32(b[0], b[4]), mode0,
                             v_q);
            avx512_ntt_store(p[4], _mm512_sub_epi32(b[0], b[4]), mode0,
                             v_q);
            avx512_ntt_store(p[1], _mm512_add_epi32(b[1], b[5]), mode0,
                             v_q);
            avx512_ntt_store(p[5], _mm512_sub_epi32(b[1], b[5]), mode0,
                             v_q);
            avx512_ntt_store(p[2], _mm512_add_epi32(b[2], b[6]), mode0,
                             v_q);
            avx512_ntt_store(p[6], _mm512_sub_epi32(b[2], b[6]), mode0,
                             v_q);
            avx512_ntt_store(p[3], _mm512_add_epi32(b[3], b[7]), mode0,
                             v_q);
            avx512_ntt_store(p[7], _mm512_sub_epi32(b[3], b[7]), mode0,
                             v_q);
        }
        for (j = 1U; j < len; j++) {
            const avx512_tw_t vw1 = avx512_tw(tw1[j]);
            const avx512_tw_t vw2a = avx512_tw(tw2[j]);
            const avx512_tw_t vw2b = avx512_tw(tw2[len + j]);
            const avx512_tw_t vw4a = avx512_tw(tw4[j]);
            const avx512_tw_t vw4b = avx512_tw(tw4[len + j]);
            const avx512_tw_t vw4c = avx512_tw(tw4[2U * len + j]);
            const avx512_tw_t vw4d = avx512_tw(tw4[3U * len + j]);
            uint32_t *p[8];
            __m512i x[8], a[8], b[8], t[8];
            int k;
            for (k = 0; k < 8; k++) {
                p[k] = tile + (start + (size_t)k * len + j) * 16U;
                x[k] = _mm512_loadu_si512((const void *)p[k]);
            }
            t[1] = avx512_mont_tw_lazy(x[1], vw1, v_q);
            t[3] = avx512_mont_tw_lazy(x[3], vw1, v_q);
            t[5] = avx512_mont_tw_lazy(x[5], vw1, v_q);
            t[7] = avx512_mont_tw_lazy(x[7], vw1, v_q);
            a[0] = _mm512_add_epi32(x[0], t[1]);
            a[1] = _mm512_sub_epi32(x[0], t[1]);
            a[2] = avx512_mont_tw_lazy(_mm512_add_epi32(x[2], t[3]), vw2a,
                                       v_q);
            a[3] = avx512_mont_tw_lazy(_mm512_sub_epi32(x[2], t[3]), vw2b,
                                       v_q);
            a[4] = _mm512_add_epi32(x[4], t[5]);
            a[5] = _mm512_sub_epi32(x[4], t[5]);
            a[6] = avx512_mont_tw_lazy(_mm512_add_epi32(x[6], t[7]), vw2a,
                                       v_q);
            a[7] = avx512_mont_tw_lazy(_mm512_sub_epi32(x[6], t[7]), vw2b,
                                       v_q);
            b[0] = _mm512_add_epi32(a[0], a[2]);
            b[2] = _mm512_sub_epi32(a[0], a[2]);
            b[1] = _mm512_add_epi32(a[1], a[3]);
            b[3] = _mm512_sub_epi32(a[1], a[3]);
            b[4] = avx512_mont_tw_lazy(_mm512_add_epi32(a[4], a[6]), vw4a,
                                       v_q);
            b[6] = avx512_mont_tw_lazy(_mm512_sub_epi32(a[4], a[6]), vw4c,
                                       v_q);
            b[5] = avx512_mont_tw_lazy(_mm512_add_epi32(a[5], a[7]), vw4b,
                                       v_q);
            b[7] = avx512_mont_tw_lazy(_mm512_sub_epi32(a[5], a[7]), vw4d,
                                       v_q);
            avx512_ntt_store(p[0], _mm512_add_epi32(b[0], b[4]), mode,
                             v_q);
            avx512_ntt_store(p[4], _mm512_sub_epi32(b[0], b[4]), mode,
                             v_q);
            avx512_ntt_store(p[1], _mm512_add_epi32(b[1], b[5]), mode,
                             v_q);
            avx512_ntt_store(p[5], _mm512_sub_epi32(b[1], b[5]), mode,
                             v_q);
            avx512_ntt_store(p[2], _mm512_add_epi32(b[2], b[6]), mode,
                             v_q);
            avx512_ntt_store(p[6], _mm512_sub_epi32(b[2], b[6]), mode,
                             v_q);
            avx512_ntt_store(p[3], _mm512_add_epi32(b[3], b[7]), mode,
                             v_q);
            avx512_ntt_store(p[7], _mm512_sub_epi32(b[3], b[7]), mode,
                             v_q);
        }
    }
}

/* Lazy radix-4 pass (two stages); same conventions as the radix-8 pass. */
/*
 * Store with mode 3: reduce, multiply by the row's twist constant and
 * write the canonical row (lanes >= valid_w zero) to its bit-reversed
 * position in the destination tile.
 */
static int fq_ntt_avx512_sel(void);

static inline __attribute__((always_inline)) void avx512_ntt_store_t(
    uint32_t *p, __m512i x, const int mode, __m512i v_q,
    const uint32_t *tile, const fq_ntt_twist_t *tx)
{
    if (mode == 3) {
        size_t row = (size_t)(p - tile) / 16U;
        __mmask16 km = (tx->valid_w >= 16U)
                           ? (__mmask16)0xFFFFU
                           : (__mmask16)((1U << tx->valid_w) - 1U);
        x = avx512_reduce_lazy(x, v_q);
        x = avx512_mont_tw_lazy(x, avx512_tw(tx->row_mont[row]), v_q);
        x = _mm512_min_epu32(x, _mm512_add_epi32(x, v_q));
        _mm512_storeu_si512((void *)(tx->dst_br + tx->bitrev[row] * 16U),
                            _mm512_maskz_mov_epi32(km, x));
        return;
    }
    avx512_ntt_store(p, x, mode, v_q);
}

static inline __attribute__((always_inline)) void avx512_ntt_r4_pass(
    uint32_t *tile, size_t n_slots, size_t len,
    const uint32_t *twiddles_mont, const int last,
    const fq_ntt_twist_t *tx)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const int mode0 = (last == 2) ? 3 : (last ? 2 : 1);
    const int mode = (last == 2) ? 3 : (last ? 2 : 0);
    size_t len2 = 2U * len, start, j;
    const uint32_t *tw1 = twiddles_mont + (len - 1U);
    const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
    const avx512_tw_t vw2b0 = avx512_tw(tw2[len]);

    for (start = 0U; start < n_slots; start += 4U * len) {
        {
            uint32_t *p0 = tile + start * 16U;
            uint32_t *p1 = tile + (start + len) * 16U;
            uint32_t *p2 = tile + (start + 2U * len) * 16U;
            uint32_t *p3 = tile + (start + 3U * len) * 16U;
            __m512i s0 = _mm512_loadu_si512((const void *)p0);
            __m512i s1 = _mm512_loadu_si512((const void *)p1);
            __m512i s2 = _mm512_loadu_si512((const void *)p2);
            __m512i s3 = _mm512_loadu_si512((const void *)p3);
            __m512i u0 = _mm512_add_epi32(s0, s1);
            __m512i u1 = _mm512_sub_epi32(s0, s1);
            __m512i u2 = _mm512_add_epi32(s2, s3);
            __m512i t4 =
                avx512_mont_tw_lazy(_mm512_sub_epi32(s2, s3), vw2b0, v_q);
            avx512_ntt_store_t(p0, _mm512_add_epi32(u0, u2), mode0, v_q,
                               tile, tx);
            avx512_ntt_store_t(p2, _mm512_sub_epi32(u0, u2), mode0, v_q,
                               tile, tx);
            avx512_ntt_store_t(p1, _mm512_add_epi32(u1, t4), mode0, v_q,
                               tile, tx);
            avx512_ntt_store_t(p3, _mm512_sub_epi32(u1, t4), mode0, v_q,
                               tile, tx);
        }
        for (j = 1U; j < len; j++) {
            const avx512_tw_t vw1 = avx512_tw(tw1[j]);
            const avx512_tw_t vw2a = avx512_tw(tw2[j]);
            const avx512_tw_t vw2b = avx512_tw(tw2[len + j]);
            uint32_t *p0 = tile + (start + j) * 16U;
            uint32_t *p1 = tile + (start + len + j) * 16U;
            uint32_t *p2 = tile + (start + 2U * len + j) * 16U;
            uint32_t *p3 = tile + (start + 3U * len + j) * 16U;
            __m512i s0 = _mm512_loadu_si512((const void *)p0);
            __m512i s1 = _mm512_loadu_si512((const void *)p1);
            __m512i s2 = _mm512_loadu_si512((const void *)p2);
            __m512i s3 = _mm512_loadu_si512((const void *)p3);
            __m512i t1 = avx512_mont_tw_lazy(s1, vw1, v_q);
            __m512i t2 = avx512_mont_tw_lazy(s3, vw1, v_q);
            __m512i u0 = _mm512_add_epi32(s0, t1);
            __m512i u1 = _mm512_sub_epi32(s0, t1);
            __m512i t3 =
                avx512_mont_tw_lazy(_mm512_add_epi32(s2, t2), vw2a, v_q);
            __m512i t4 =
                avx512_mont_tw_lazy(_mm512_sub_epi32(s2, t2), vw2b, v_q);
            avx512_ntt_store_t(p0, _mm512_add_epi32(u0, t3), mode, v_q,
                               tile, tx);
            avx512_ntt_store_t(p2, _mm512_sub_epi32(u0, t3), mode, v_q,
                               tile, tx);
            avx512_ntt_store_t(p1, _mm512_add_epi32(u1, t4), mode, v_q,
                               tile, tx);
            avx512_ntt_store_t(p3, _mm512_sub_epi32(u1, t4), mode, v_q,
                               tile, tx);
        }
    }
}

/*
 * Fully lazy AVX-512 NTT: radix-8 and radix-4 passes as above and a final
 * radix-2 stage, all values signed and unreduced except the j = 0 blocks;
 * after p passes |x| < (3p + 1) q < 2^28 for up to 2048 slots, inside the
 * Montgomery input range. The last pass returns canonical values, so the
 * output equals the reference exactly.
 */
static void fq_ntt_16_stages_avx512_lazy(uint32_t *tile, size_t n_slots,
                                         const uint32_t *twiddles_mont)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    size_t len = 1U;
    size_t start, j;

    for (; 8U * len <= n_slots; len <<= 3U) {
        if (8U * len == n_slots) {
            avx512_ntt_r8_pass(tile, n_slots, len, twiddles_mont, 1);
        } else {
            avx512_ntt_r8_pass(tile, n_slots, len, twiddles_mont, 0);
        }
    }
    for (; 4U * len <= n_slots; len <<= 2U) {
        if (4U * len == n_slots) {
            avx512_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 1, NULL);
        } else {
            avx512_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 0, NULL);
        }
    }
    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            uint32_t *p0 = tile + start * 16U;
            uint32_t *p1 = tile + (start + len) * 16U;
            __m512i u = _mm512_loadu_si512((const void *)p0);
            __m512i v = _mm512_loadu_si512((const void *)p1);
            avx512_ntt_store(p0, _mm512_add_epi32(u, v), 2, v_q);
            avx512_ntt_store(p1, _mm512_sub_epi32(u, v), 2, v_q);
            for (j = 1U; j < len; j++) {
                const avx512_tw_t vw = avx512_tw(tw[j]);
                p0 = tile + (start + j) * 16U;
                p1 = tile + (start + len + j) * 16U;
                u = _mm512_loadu_si512((const void *)p0);
                v = avx512_mont_tw_lazy(
                    _mm512_loadu_si512((const void *)p1), vw, v_q);
                avx512_ntt_store(p0, _mm512_add_epi32(u, v), 2, v_q);
                avx512_ntt_store(p1, _mm512_sub_epi32(u, v), 2, v_q);
            }
        }
    } else if (n_slots == 1U) {
        avx512_ntt_store(tile, _mm512_loadu_si512((const void *)tile), 2,
                         v_q);
    }
}

int fq_ntt_16_stages_twist_avx512(uint32_t *tile, size_t n_slots,
                                  const uint32_t *twiddles_mont,
                                  const fq_ntt_twist_t *tx)
{
    size_t len = 1U;
    if (fq_ntt_avx512_sel() != 2) {
        return -1;
    }
    for (; 8U * len <= n_slots; len <<= 3U) {
        if (8U * len == n_slots) {
            return -1;
        }
    }
    if (4U * len != n_slots && !(16U * len == n_slots)) {
        return -1;
    }
    len = 1U;
    for (; 8U * len <= n_slots; len <<= 3U) {
        avx512_ntt_r8_pass(tile, n_slots, len, twiddles_mont, 0);
    }
    for (; 4U * len <= n_slots; len <<= 2U) {
        if (4U * len == n_slots) {
            avx512_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 2, tx);
        } else {
            avx512_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 0, NULL);
        }
    }
    return 0;
}

static int fq_ntt_avx512_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /*
         * SIEVE_NTT_PLAIN=1 restores the shift-based Montgomery NTT with
         * per-stage reduction, SIEVE_NTT_PLAIN=2 the companion form with
         * per-stage reduction; the default is the lazy companion form.
         */
        const char *env = getenv("SIEVE_NTT_PLAIN");
        sel = 2;
        if (env != NULL && env[0] == '1') {
            sel = 0;
        } else if (env != NULL && env[0] == '2') {
            sel = 1;
        }
    }
    return sel;
}

void fq_ntt_16_stages_avx512(uint32_t *tile, size_t n_slots,
                             const uint32_t *twiddles_mont)
{
    int sel = fq_ntt_avx512_sel();
    if (sel == 0) {
        fq_ntt_16_stages_avx512_plain(tile, n_slots, twiddles_mont);
    } else if (sel == 1) {
        fq_ntt_16_stages_avx512_tw(tile, n_slots, twiddles_mont);
    } else {
        fq_ntt_16_stages_avx512_lazy(tile, n_slots, twiddles_mont);
    }
}

void fq_vec_pow_512_1023_avx512(uint32_t *r0_out, uint32_t *t0_out,
                                const uint32_t *v_in, size_t m)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    size_t j = 0;

    for (; j + 16U <= m; j += 16U) {
        __m512i vv = _mm512_loadu_si512((const void *)(v_in + j));
        __m512i x1 = avx512_mont_mul_const(vv, v_r2, v_qinv, v_q);
        __m512i x2 = avx512_mont_mul_vec(x1, x1, v_qinv, v_q);
        __m512i x3 = avx512_mont_mul_vec(x2, x1, v_qinv, v_q);
        __m512i x6 = avx512_mont_mul_vec(x3, x3, v_qinv, v_q);
        __m512i x12 = avx512_mont_mul_vec(x6, x6, v_qinv, v_q);
        __m512i x15 = avx512_mont_mul_vec(x12, x3, v_qinv, v_q);
        __m512i x30 = avx512_mont_mul_vec(x15, x15, v_qinv, v_q);
        __m512i x60 = avx512_mont_mul_vec(x30, x30, v_qinv, v_q);
        __m512i x120 = avx512_mont_mul_vec(x60, x60, v_qinv, v_q);
        __m512i x240 = avx512_mont_mul_vec(x120, x120, v_qinv, v_q);
        __m512i x255 = avx512_mont_mul_vec(x240, x15, v_qinv, v_q);
        __m512i x510 = avx512_mont_mul_vec(x255, x255, v_qinv, v_q);
        __m512i x511 = avx512_mont_mul_vec(x510, x1, v_qinv, v_q);
        __m512i r0 = avx512_mont_mul_vec(x511, vv, v_qinv, v_q);
        __m512i t0 = avx512_mont_mul_vec(x511, r0, v_qinv, v_q);
        _mm512_storeu_si512((void *)(r0_out + j), r0);
        _mm512_storeu_si512((void *)(t0_out + j), t0);
    }
    if (j < m) {
        fq_vec_pow_512_1023_ref(r0_out + j, t0_out + j, v_in + j, m - j);
    }
}

void fq_ntt_16_scale_twist_avx512(uint32_t *coeffs_dst, size_t dst_stride,
                                  uint32_t *twisted_br_out,
                                  const uint32_t *intt_tile, size_t kappa,
                                  size_t valid_w, uint32_t inv_kappa_mont,
                                  const uint32_t *twist_mont,
                                  const size_t *bitrev)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_invk = _mm512_set1_epi64((int64_t)inv_kappa_mont);
    size_t u;

    if (coeffs_dst == NULL) {
        if (valid_w == 16U) {
            for (u = 0U; u < kappa; u++) {
                uint32_t comb_m = fq_montgomery_reduce_canon(
                    (int64_t)inv_kappa_mont * (int64_t)twist_mont[u]);
                __m512i v_cm = _mm512_set1_epi64((int64_t)comb_m);
                __m512i s = _mm512_loadu_si512(
                    (const void *)(intt_tile + u * 16U));
                __m512i tv = avx512_mont_mul_const(s, v_cm, v_qinv, v_q);
                _mm512_storeu_si512(
                    (void *)(twisted_br_out + bitrev[u] * 16U), tv);
            }
        } else {
            __mmask16 km = (__mmask16)((1U << valid_w) - 1U);
            for (u = 0U; u < kappa; u++) {
                uint32_t comb_m = fq_montgomery_reduce_canon(
                    (int64_t)inv_kappa_mont * (int64_t)twist_mont[u]);
                __m512i v_cm = _mm512_set1_epi64((int64_t)comb_m);
                __m512i s =
                    _mm512_maskz_loadu_epi32(km, intt_tile + u * 16U);
                __m512i tv = _mm512_maskz_mov_epi32(
                    km, avx512_mont_mul_const(s, v_cm, v_qinv, v_q));
                _mm512_storeu_si512(
                    (void *)(twisted_br_out + bitrev[u] * 16U), tv);
            }
        }
        return;
    }

    if (valid_w == 16U) {
        for (u = 0U; u < kappa; u++) {
            __m512i s =
                _mm512_loadu_si512((const void *)(intt_tile + u * 16U));
            __m512i cv = avx512_mont_mul_const(s, v_invk, v_qinv, v_q);
            __m512i v_tm = _mm512_set1_epi64((int64_t)twist_mont[u]);
            __m512i tv = avx512_mont_mul_const(cv, v_tm, v_qinv, v_q);
            _mm512_storeu_si512((void *)(coeffs_dst + u * dst_stride), cv);
            _mm512_storeu_si512((void *)(twisted_br_out + bitrev[u] * 16U),
                                tv);
        }
    } else {
        __mmask16 km = (__mmask16)((1U << valid_w) - 1U);
        for (u = 0U; u < kappa; u++) {
            __m512i s = _mm512_maskz_loadu_epi32(km, intt_tile + u * 16U);
            __m512i cv = avx512_mont_mul_const(s, v_invk, v_qinv, v_q);
            __m512i v_tm = _mm512_set1_epi64((int64_t)twist_mont[u]);
            __m512i tv = _mm512_maskz_mov_epi32(
                km, avx512_mont_mul_const(cv, v_tm, v_qinv, v_q));
            _mm512_mask_storeu_epi32(coeffs_dst + u * dst_stride, km, cv);
            _mm512_storeu_si512((void *)(twisted_br_out + bitrev[u] * 16U),
                                tv);
        }
    }
}

void fq4_tile16_acc_fq_avx512(uint64_t *acc_buf,
                              const uint32_t *const tx[4],
                              const uint32_t *ty, size_t num_u,
                              size_t valid_w)
{
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t u;

    for (u = 0U; u < num_u; u++) {
        __m512i vy = _mm512_maskz_loadu_epi32(km, ty + u * 16U);
        __m512i vyo = _mm512_srli_epi64(vy, 32);
        __m512i x0 = _mm512_loadu_si512((const void *)(tx[0] + u * 16U));
        __m512i x1 = _mm512_loadu_si512((const void *)(tx[1] + u * 16U));
        __m512i x2 = _mm512_loadu_si512((const void *)(tx[2] + u * 16U));
        __m512i x3 = _mm512_loadu_si512((const void *)(tx[3] + u * 16U));
        uint64_t *a0 = acc_buf + (u * 4U + 0U) * 16U;
        uint64_t *a1 = acc_buf + (u * 4U + 1U) * 16U;
        uint64_t *a2 = acc_buf + (u * 4U + 2U) * 16U;
        uint64_t *a3 = acc_buf + (u * 4U + 3U) * 16U;

        _mm512_storeu_si512(
            (void *)(a0 + 0),
            _mm512_add_epi64(_mm512_loadu_si512((const void *)(a0 + 0)),
                             _mm512_mul_epu32(x0, vy)));
        _mm512_storeu_si512(
            (void *)(a0 + 8),
            _mm512_add_epi64(
                _mm512_loadu_si512((const void *)(a0 + 8)),
                _mm512_mul_epu32(_mm512_srli_epi64(x0, 32), vyo)));

        _mm512_storeu_si512(
            (void *)(a1 + 0),
            _mm512_add_epi64(_mm512_loadu_si512((const void *)(a1 + 0)),
                             _mm512_mul_epu32(x1, vy)));
        _mm512_storeu_si512(
            (void *)(a1 + 8),
            _mm512_add_epi64(
                _mm512_loadu_si512((const void *)(a1 + 8)),
                _mm512_mul_epu32(_mm512_srli_epi64(x1, 32), vyo)));

        _mm512_storeu_si512(
            (void *)(a2 + 0),
            _mm512_add_epi64(_mm512_loadu_si512((const void *)(a2 + 0)),
                             _mm512_mul_epu32(x2, vy)));
        _mm512_storeu_si512(
            (void *)(a2 + 8),
            _mm512_add_epi64(
                _mm512_loadu_si512((const void *)(a2 + 8)),
                _mm512_mul_epu32(_mm512_srli_epi64(x2, 32), vyo)));

        _mm512_storeu_si512(
            (void *)(a3 + 0),
            _mm512_add_epi64(_mm512_loadu_si512((const void *)(a3 + 0)),
                             _mm512_mul_epu32(x3, vy)));
        _mm512_storeu_si512(
            (void *)(a3 + 8),
            _mm512_add_epi64(
                _mm512_loadu_si512((const void *)(a3 + 8)),
                _mm512_mul_epu32(_mm512_srli_epi64(x3, 32), vyo)));
    }
}

void fq4_tile16_flush_avx512(uint32_t *local_c_flat, uint64_t *acc_buf,
                             size_t num_u)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i z0 = _mm512_setzero_si512();
    size_t idx;

    for (idx = 0U; idx < num_u * 4U; idx++) {
        uint64_t *ac = acc_buf + idx * 16U;
        __m512i ae = _mm512_loadu_si512((const void *)(ac + 0));
        __m512i ao = _mm512_loadu_si512((const void *)(ac + 8));
        uint32_t red = avx512_hsum_mont(ae, ao, v_qinv, v_q);
        local_c_flat[idx] = fq_add(local_c_flat[idx], red);
        _mm512_storeu_si512((void *)(ac + 0), z0);
        _mm512_storeu_si512((void *)(ac + 8), z0);
    }
}

static inline __m256i avx512_hsum4_u64(__m512i s0, __m512i s1, __m512i s2,
                                       __m512i s3)
{
    __m256i t0 = _mm256_add_epi64(_mm512_castsi512_si256(s0),
                                  _mm512_extracti64x4_epi64(s0, 1));
    __m256i t1 = _mm256_add_epi64(_mm512_castsi512_si256(s1),
                                  _mm512_extracti64x4_epi64(s1, 1));
    __m256i t2 = _mm256_add_epi64(_mm512_castsi512_si256(s2),
                                  _mm512_extracti64x4_epi64(s2, 1));
    __m256i t3 = _mm256_add_epi64(_mm512_castsi512_si256(s3),
                                  _mm512_extracti64x4_epi64(s3, 1));
    __m256i u01 = _mm256_add_epi64(_mm256_unpacklo_epi64(t0, t1),
                                   _mm256_unpackhi_epi64(t0, t1));
    __m256i u23 = _mm256_add_epi64(_mm256_unpacklo_epi64(t2, t3),
                                   _mm256_unpackhi_epi64(t2, t3));
    return _mm256_add_epi64(_mm256_permute2x128_si256(u01, u23, 0x20),
                            _mm256_permute2x128_si256(u01, u23, 0x31));
}

void fq4_tile16_coset_acc_avx512(uint64_t *acc4,
                                 const uint32_t *const tx[4],
                                 const uint32_t *ty, size_t num_u,
                                 size_t valid_w)
{
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t u;

    for (u = 0U; u < num_u; u++) {
        __m512i vy = _mm512_maskz_loadu_epi32(km, ty + u * 16U);
        __m512i vyo = _mm512_srli_epi64(vy, 32);
        __m512i x0 = _mm512_loadu_si512((const void *)(tx[0] + u * 16U));
        __m512i x1 = _mm512_loadu_si512((const void *)(tx[1] + u * 16U));
        __m512i x2 = _mm512_loadu_si512((const void *)(tx[2] + u * 16U));
        __m512i x3 = _mm512_loadu_si512((const void *)(tx[3] + u * 16U));
        __m512i s0 = _mm512_add_epi64(
            _mm512_mul_epu32(x0, vy),
            _mm512_mul_epu32(_mm512_srli_epi64(x0, 32), vyo));
        __m512i s1 = _mm512_add_epi64(
            _mm512_mul_epu32(x1, vy),
            _mm512_mul_epu32(_mm512_srli_epi64(x1, 32), vyo));
        __m512i s2 = _mm512_add_epi64(
            _mm512_mul_epu32(x2, vy),
            _mm512_mul_epu32(_mm512_srli_epi64(x2, 32), vyo));
        __m512i s3 = _mm512_add_epi64(
            _mm512_mul_epu32(x3, vy),
            _mm512_mul_epu32(_mm512_srli_epi64(x3, 32), vyo));
        __m256i sum4 = avx512_hsum4_u64(s0, s1, s2, s3);
        uint64_t *ac = acc4 + 4U * u;
        _mm256_storeu_si256(
            (__m256i *)ac,
            _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac),
                             sum4));
    }
}

void fq4_tile16_acc4_flush_avx512(uint32_t *dst_flat, uint64_t *acc4,
                                  size_t num_u)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    const __m512i z0 = _mm512_setzero_si512();
    const __m512i idx_e = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_o = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    size_t total = num_u * 4U;
    size_t i = 0U;

    for (; i + 16U <= total; i += 16U) {
        __m512i v0 = _mm512_loadu_si512((const void *)(acc4 + i + 0U));
        __m512i v1 = _mm512_loadu_si512((const void *)(acc4 + i + 8U));
        __m512i ae = _mm512_permutex2var_epi64(v0, idx_e, v1);
        __m512i ao = _mm512_permutex2var_epi64(v0, idx_o, v1);
        __m512i red = avx512_mont_reduce64(ae, ao, v_qinv, v_q);
        __m512i canon = avx512_mont_mul_const(red, v_r2, v_qinv, v_q);
        __m512i cur = _mm512_loadu_si512((const void *)(dst_flat + i));
        __m512i sum = avx512_caddq(
            _mm512_sub_epi32(_mm512_add_epi32(cur, canon), v_q), v_q);
        _mm512_storeu_si512((void *)(dst_flat + i), sum);
        _mm512_storeu_si512((void *)(acc4 + i + 0U), z0);
        _mm512_storeu_si512((void *)(acc4 + i + 8U), z0);
    }
    for (; i < total; i++) {
        uint32_t red = fq_montgomery_reduce_canon((int64_t)acc4[i]);
        acc4[i] = 0ULL;
        red = fq_montgomery_reduce_canon((int64_t)red *
                                         (int64_t)FQ_R2_MOD_Q);
        dst_flat[i] = fq_add(dst_flat[i], red);
    }
}

void fq4_tile16_sub_scalar_acc_avx512(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t u, rep;

    if (num_u == 0U || valid_w == 0U || num_reps == 0U) {
        return;
    }

    if (num_reps == 2U) {
        __m512i r00 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[0] + 0U));
        __m512i r01 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[0] + 16U));
        __m512i r02 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[0] + 32U));
        __m512i r03 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[0] + 48U));
        __m512i r10 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[1] + 0U));
        __m512i r11 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[1] + 16U));
        __m512i r12 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[1] + 32U));
        __m512i r13 =
            _mm512_loadu_si512((const void *)(r_lanes_reps[1] + 48U));
        __m512i r00o = _mm512_srli_epi64(r00, 32);
        __m512i r01o = _mm512_srli_epi64(r01, 32);
        __m512i r02o = _mm512_srli_epi64(r02, 32);
        __m512i r03o = _mm512_srli_epi64(r03, 32);
        __m512i r10o = _mm512_srli_epi64(r10, 32);
        __m512i r11o = _mm512_srli_epi64(r11, 32);
        __m512i r12o = _mm512_srli_epi64(r12, 32);
        __m512i r13o = _mm512_srli_epi64(r13, 32);

        for (u = 0U; u < num_u; u++) {
            __m512i vx =
                _mm512_maskz_loadu_epi32(km, x_tile + u * x_stride);
            __m512i vy =
                _mm512_maskz_loadu_epi32(km, y_tile + u * y_stride);
            __m512i vym = avx512_mont_mul_const(vy, v_r2, v_qinv, v_q);
            __m512i vp = avx512_mont_reduce64(
                _mm512_mul_epu32(vx, vym),
                _mm512_mul_epu32(_mm512_srli_epi64(vx, 32),
                                 _mm512_srli_epi64(vym, 32)),
                v_qinv, v_q);
            __m512i vpo = _mm512_srli_epi64(vp, 32);
            __m256i sum0 = avx512_hsum4_u64(
                _mm512_add_epi64(_mm512_mul_epu32(r00, vp),
                                 _mm512_mul_epu32(r00o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r01, vp),
                                 _mm512_mul_epu32(r01o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r02, vp),
                                 _mm512_mul_epu32(r02o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r03, vp),
                                 _mm512_mul_epu32(r03o, vpo)));
            __m256i sum1 = avx512_hsum4_u64(
                _mm512_add_epi64(_mm512_mul_epu32(r10, vp),
                                 _mm512_mul_epu32(r10o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r11, vp),
                                 _mm512_mul_epu32(r11o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r12, vp),
                                 _mm512_mul_epu32(r12o, vpo)),
                _mm512_add_epi64(_mm512_mul_epu32(r13, vp),
                                 _mm512_mul_epu32(r13o, vpo)));
            uint64_t *ac0 = acc4_reps[0] + 4U * u;
            uint64_t *ac1 = acc4_reps[1] + 4U * u;
            _mm256_storeu_si256(
                (__m256i *)ac0,
                _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac0),
                                 sum0));
            _mm256_storeu_si256(
                (__m256i *)ac1,
                _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac1),
                                 sum1));
        }
        return;
    }

    for (u = 0U; u < num_u; u++) {
        __m512i vx = _mm512_maskz_loadu_epi32(km, x_tile + u * x_stride);
        __m512i vy = _mm512_maskz_loadu_epi32(km, y_tile + u * y_stride);
        __m512i vym = avx512_mont_mul_const(vy, v_r2, v_qinv, v_q);
        __m512i vp = avx512_mont_reduce64(
            _mm512_mul_epu32(vx, vym),
            _mm512_mul_epu32(_mm512_srli_epi64(vx, 32),
                             _mm512_srli_epi64(vym, 32)),
            v_qinv, v_q);
        __m512i vpo = _mm512_srli_epi64(vp, 32);
        for (rep = 0U; rep < num_reps; rep++) {
            const uint32_t *rl = r_lanes_reps[rep];
            __m512i r0 = _mm512_loadu_si512((const void *)(rl + 0U));
            __m512i r1 = _mm512_loadu_si512((const void *)(rl + 16U));
            __m512i r2 = _mm512_loadu_si512((const void *)(rl + 32U));
            __m512i r3 = _mm512_loadu_si512((const void *)(rl + 48U));
            __m256i sum4 = avx512_hsum4_u64(
                _mm512_add_epi64(
                    _mm512_mul_epu32(r0, vp),
                    _mm512_mul_epu32(_mm512_srli_epi64(r0, 32), vpo)),
                _mm512_add_epi64(
                    _mm512_mul_epu32(r1, vp),
                    _mm512_mul_epu32(_mm512_srli_epi64(r1, 32), vpo)),
                _mm512_add_epi64(
                    _mm512_mul_epu32(r2, vp),
                    _mm512_mul_epu32(_mm512_srli_epi64(r2, 32), vpo)),
                _mm512_add_epi64(
                    _mm512_mul_epu32(r3, vp),
                    _mm512_mul_epu32(_mm512_srli_epi64(r3, 32), vpo)));
            uint64_t *ac = acc4_reps[rep] + 4U * u;
            _mm256_storeu_si256(
                (__m256i *)ac,
                _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac),
                                 sum4));
        }
    }
}

void fq4_tile16_delin_br_avx512(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t full_rows, size_t valid_w,
                                const uint32_t r_lane_in[64],
                                const uint32_t step_rho[4],
                                const size_t *bitrev)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    __m512i pm0, pm1, pm2, pm3;
    __m512i sm[7];
    size_t u;

    if (full_rows == 0U || valid_w == 0U) {
        return;
    }

    pm0 = avx512_mont_mul_const(
        _mm512_maskz_loadu_epi32(km, r_lane_in + 0U), v_r2, v_qinv, v_q);
    pm1 = avx512_mont_mul_const(
        _mm512_maskz_loadu_epi32(km, r_lane_in + 16U), v_r2, v_qinv, v_q);
    pm2 = avx512_mont_mul_const(
        _mm512_maskz_loadu_epi32(km, r_lane_in + 32U), v_r2, v_qinv, v_q);
    pm3 = avx512_mont_mul_const(
        _mm512_maskz_loadu_epi32(km, r_lane_in + 48U), v_r2, v_qinv, v_q);

    sm[0] = _mm512_set1_epi64((int64_t)fq_to_mont(step_rho[0]));
    sm[1] = _mm512_set1_epi64((int64_t)fq_to_mont(step_rho[1]));
    sm[2] = _mm512_set1_epi64((int64_t)fq_to_mont(step_rho[2]));
    sm[3] = _mm512_set1_epi64((int64_t)fq_to_mont(step_rho[3]));
    sm[4] =
        _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(step_rho[1], 5U)));
    sm[5] =
        _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(step_rho[2], 5U)));
    sm[6] =
        _mm512_set1_epi64((int64_t)fq_to_mont(fq_mul(step_rho[3], 5U)));

    for (u = 0U; u < full_rows; u++) {
        __m512i vx = _mm512_maskz_loadu_epi32(km, x_tile + u * x_stride);
        __m512i vxo = _mm512_srli_epi64(vx, 32);
        size_t dst_off = bitrev[u] * 16U;

        _mm512_storeu_si512(
            (void *)(twork_br[0] + dst_off),
            avx512_mont_reduce64(
                _mm512_mul_epu32(pm0, vx),
                _mm512_mul_epu32(_mm512_srli_epi64(pm0, 32), vxo), v_qinv,
                v_q));
        _mm512_storeu_si512(
            (void *)(twork_br[1] + dst_off),
            avx512_mont_reduce64(
                _mm512_mul_epu32(pm1, vx),
                _mm512_mul_epu32(_mm512_srli_epi64(pm1, 32), vxo), v_qinv,
                v_q));
        _mm512_storeu_si512(
            (void *)(twork_br[2] + dst_off),
            avx512_mont_reduce64(
                _mm512_mul_epu32(pm2, vx),
                _mm512_mul_epu32(_mm512_srli_epi64(pm2, 32), vxo), v_qinv,
                v_q));
        _mm512_storeu_si512(
            (void *)(twork_br[3] + dst_off),
            avx512_mont_reduce64(
                _mm512_mul_epu32(pm3, vx),
                _mm512_mul_epu32(_mm512_srli_epi64(pm3, 32), vxo), v_qinv,
                v_q));

        if (u + 1U < full_rows) {
            avx512_fq4_step16(&pm0, &pm1, &pm2, &pm3, sm, v_qinv, v_q);
        }
    }
}

void fq4_tile16_rowscale_br_avx512(uint32_t *twork_br[4],
                                   const uint32_t *x_tile, size_t x_stride,
                                   size_t num_rows, size_t valid_w,
                                   const uint8_t *row_uniform,
                                   const uint32_t *row_rpow4,
                                   const size_t *bitrev)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t u;

    if (num_rows == 0U || valid_w == 0U) {
        return;
    }

    for (u = 0U; u < num_rows; u++) {
        __m512i vx, rm0, rm1, rm2, rm3;
        size_t dst_off;
        if (!row_uniform[u]) {
            continue;
        }
        vx = _mm512_maskz_loadu_epi32(km, x_tile + u * x_stride);
        rm0 =
            _mm512_set1_epi64((int64_t)fq_to_mont(row_rpow4[4U * u + 0U]));
        rm1 =
            _mm512_set1_epi64((int64_t)fq_to_mont(row_rpow4[4U * u + 1U]));
        rm2 =
            _mm512_set1_epi64((int64_t)fq_to_mont(row_rpow4[4U * u + 2U]));
        rm3 =
            _mm512_set1_epi64((int64_t)fq_to_mont(row_rpow4[4U * u + 3U]));
        dst_off = bitrev[u] * 16U;
        _mm512_storeu_si512((void *)(twork_br[0] + dst_off),
                            avx512_mont_mul_const(vx, rm0, v_qinv, v_q));
        _mm512_storeu_si512((void *)(twork_br[1] + dst_off),
                            avx512_mont_mul_const(vx, rm1, v_qinv, v_q));
        _mm512_storeu_si512((void *)(twork_br[2] + dst_off),
                            avx512_mont_mul_const(vx, rm2, v_qinv, v_q));
        _mm512_storeu_si512((void *)(twork_br[3] + dst_off),
                            avx512_mont_mul_const(vx, rm3, v_qinv, v_q));
    }
}

void fq_tile16_fold_multi_avx512(uint32_t *const *outs, size_t out_offset,
                                 const uint32_t *weights,
                                 size_t weight_stride, size_t num_outs,
                                 const uint32_t *tile, size_t tile_stride,
                                 size_t num_rows, size_t valid_w)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    const __m512i v_r2 = _mm512_set1_epi64((int64_t)FQ_R2_MOD_Q);
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t k0, c, u0, u;

    if (valid_w == 0U || num_outs == 0U) {
        return;
    }
    if (num_rows == 0U) {
        __m512i z0 = _mm512_setzero_si512();
        for (c = 0U; c < num_outs; c++) {
            _mm512_mask_storeu_epi32(outs[c] + out_offset, km, z0);
        }
        return;
    }

    for (k0 = 0U; k0 < num_outs; k0 += 8U) {
        size_t g = (num_outs - k0 < 8U) ? (num_outs - k0) : 8U;
        __m512i acc[8];
        for (c = 0U; c < g; c++) {
            acc[c] = _mm512_setzero_si512();
        }
        for (u0 = 0U; u0 < num_rows; u0 += FQ_LAZY_MAX_TERMS) {
            size_t u_end = u0 + FQ_LAZY_MAX_TERMS;
            __m512i e[8], o[8];
            if (u_end > num_rows) {
                u_end = num_rows;
            }
            for (c = 0U; c < g; c++) {
                e[c] = _mm512_setzero_si512();
                o[c] = _mm512_setzero_si512();
            }
            if (g == 8U) {
                const uint32_t *w0 = weights + (k0 + 0U) * weight_stride;
                const uint32_t *w1 = weights + (k0 + 1U) * weight_stride;
                const uint32_t *w2 = weights + (k0 + 2U) * weight_stride;
                const uint32_t *w3 = weights + (k0 + 3U) * weight_stride;
                const uint32_t *w4 = weights + (k0 + 4U) * weight_stride;
                const uint32_t *w5 = weights + (k0 + 5U) * weight_stride;
                const uint32_t *w6 = weights + (k0 + 6U) * weight_stride;
                const uint32_t *w7 = weights + (k0 + 7U) * weight_stride;
                for (u = u0; u < u_end; u++) {
                    __m512i vt = _mm512_maskz_loadu_epi32(
                        km, tile + u * tile_stride);
                    __m512i vto = _mm512_srli_epi64(vt, 32);
                    __m512i vw;
                    vw = _mm512_set1_epi64((int64_t)w0[u]);
                    e[0] =
                        _mm512_add_epi64(e[0], _mm512_mul_epu32(vt, vw));
                    o[0] =
                        _mm512_add_epi64(o[0], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w1[u]);
                    e[1] =
                        _mm512_add_epi64(e[1], _mm512_mul_epu32(vt, vw));
                    o[1] =
                        _mm512_add_epi64(o[1], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w2[u]);
                    e[2] =
                        _mm512_add_epi64(e[2], _mm512_mul_epu32(vt, vw));
                    o[2] =
                        _mm512_add_epi64(o[2], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w3[u]);
                    e[3] =
                        _mm512_add_epi64(e[3], _mm512_mul_epu32(vt, vw));
                    o[3] =
                        _mm512_add_epi64(o[3], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w4[u]);
                    e[4] =
                        _mm512_add_epi64(e[4], _mm512_mul_epu32(vt, vw));
                    o[4] =
                        _mm512_add_epi64(o[4], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w5[u]);
                    e[5] =
                        _mm512_add_epi64(e[5], _mm512_mul_epu32(vt, vw));
                    o[5] =
                        _mm512_add_epi64(o[5], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w6[u]);
                    e[6] =
                        _mm512_add_epi64(e[6], _mm512_mul_epu32(vt, vw));
                    o[6] =
                        _mm512_add_epi64(o[6], _mm512_mul_epu32(vto, vw));
                    vw = _mm512_set1_epi64((int64_t)w7[u]);
                    e[7] =
                        _mm512_add_epi64(e[7], _mm512_mul_epu32(vt, vw));
                    o[7] =
                        _mm512_add_epi64(o[7], _mm512_mul_epu32(vto, vw));
                }
            } else {
                for (u = u0; u < u_end; u++) {
                    __m512i vt = _mm512_maskz_loadu_epi32(
                        km, tile + u * tile_stride);
                    __m512i vto = _mm512_srli_epi64(vt, 32);
                    for (c = 0U; c < g; c++) {
                        __m512i vw = _mm512_set1_epi64((
                            int64_t)weights[(k0 + c) * weight_stride + u]);
                        e[c] = _mm512_add_epi64(e[c],
                                                _mm512_mul_epu32(vt, vw));
                        o[c] = _mm512_add_epi64(o[c],
                                                _mm512_mul_epu32(vto, vw));
                    }
                }
            }
            for (c = 0U; c < g; c++) {
                __m512i red =
                    avx512_mont_reduce64(e[c], o[c], v_qinv, v_q);
                __m512i canon =
                    avx512_mont_mul_const(red, v_r2, v_qinv, v_q);
                acc[c] = avx512_caddq(
                    _mm512_sub_epi32(_mm512_add_epi32(acc[c], canon), v_q),
                    v_q);
            }
        }
        for (c = 0U; c < g; c++) {
            _mm512_mask_storeu_epi32(outs[k0 + c] + out_offset, km,
                                     acc[c]);
        }
    }
}

void fq4_tile16_tabscale_br_avx512(uint32_t *twork_br[4],
                                   const uint32_t *x_tile, size_t x_stride,
                                   size_t num_rows, size_t valid_w,
                                   const uint32_t *wtab,
                                   const size_t *bitrev)
{
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __mmask16 km = (valid_w >= 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << valid_w) - 1U);
    size_t u, b;

    for (u = 0U; u < num_rows; u++) {
        const uint32_t *wr = wtab + 8U * u * 16U;
        __m512i vx = _mm512_maskz_loadu_epi32(km, x_tile + u * x_stride);
        __m512i vxo = _mm512_shuffle_epi32(vx, (_MM_PERM_ENUM)0xF5);
        size_t dst_off = bitrev[u] * 16U;
        for (b = 0U; b < 4U; b++) {
            __m512i w = _mm512_loadu_si512((const void *)(wr + 16U * b));
            __m512i wq =
                _mm512_loadu_si512((const void *)(wr + 16U * (4U + b)));
            __m512i m = _mm512_mullo_epi32(vx, wq);
            __m512i r_e = _mm512_sub_epi64(_mm512_mul_epi32(vx, w),
                                           _mm512_mul_epi32(m, v_q));
            __m512i r_o = _mm512_sub_epi64(
                _mm512_mul_epi32(
                    vxo, _mm512_shuffle_epi32(w, (_MM_PERM_ENUM)0xF5)),
                _mm512_mul_epi32(
                    _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0xF5), v_q));
            __m512i r = _mm512_mask_shuffle_epi32(
                r_o, (__mmask16)0x5555U, r_e, (_MM_PERM_ENUM)0xF5);
            _mm512_storeu_si512((void *)(twork_br[b] + dst_off),
                                avx512_caddq(r, v_q));
        }
    }
}

void fq4_vec_mulc_add_avx512(uint32_t *dst, const uint32_t *src, size_t m,
                             const uint32_t cmat[16])
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __m512i ce[4], co[4];
    size_t i, k;

    for (i = 0U; i < 4U; i++) {
        uint32_t col[4] = {cmat[i], cmat[4U + i], cmat[8U + i],
                           cmat[12U + i]};
        ce[i] =
            _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)col));
        co[i] = _mm512_srli_epi64(ce[i], 32);
    }
    for (k = 0U; k < m; k += 4U) {
        size_t cnt = (m - k >= 4U) ? 16U : 4U * (m - k);
        __mmask16 km = (cnt == 16U) ? (__mmask16)0xFFFFU
                                    : (__mmask16)((1U << cnt) - 1U);
        __m512i x = _mm512_maskz_loadu_epi32(km, src + 4U * k);
        __m512i d = _mm512_maskz_loadu_epi32(km, dst + 4U * k);
        __m512i b0 = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0x00);
        __m512i b1 = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0x55);
        __m512i b2 = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0xAA);
        __m512i b3 = _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0xFF);
        __m512i e = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epu32(b0, ce[0]),
                             _mm512_mul_epu32(b1, ce[1])),
            _mm512_add_epi64(_mm512_mul_epu32(b2, ce[2]),
                             _mm512_mul_epu32(b3, ce[3])));
        __m512i o = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epu32(b0, co[0]),
                             _mm512_mul_epu32(b1, co[1])),
            _mm512_add_epi64(_mm512_mul_epu32(b2, co[2]),
                             _mm512_mul_epu32(b3, co[3])));
        __m512i r = avx512_mont_reduce64(e, o, v_qinv, v_q);
        _mm512_mask_storeu_epi32(dst + 4U * k, km,
                                 avx512_add_mod(d, r, v_q));
    }
}

#endif /* __x86_64__ */
