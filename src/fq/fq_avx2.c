/*
 * x86-64 AVX2 implementation of F_q vector kernels (8 x 32-bit lanes).
 * Compiled exclusively with -mavx2 so no AVX-512 instructions can leak in.
 */

#include "fq.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <stdlib.h>
#    include <string.h>

static inline __m256i avx2_caddq(__m256i r, __m256i v_q)
{
    __m256i mask = _mm256_srai_epi32(r, 31);
    return _mm256_add_epi32(r, _mm256_and_si256(mask, v_q));
}

/*
 * Signed Montgomery reduction of 8 x 64-bit sums split across even lanes
 * (0, 2, 4, 6 in acc_even) and odd lanes (1, 3, 5, 7 in bits
 * [31:0]..[63:0] of acc_odd). Valid for |acc| < 2^31 * q (in particular 0
 * <= acc <= 256 * (q - 1)^2). Returns canonical representatives in [0, q).
 */
static inline __m256i avx2_mont_reduce64(__m256i acc_even, __m256i acc_odd,
                                         __m256i v_qinv, __m256i v_q)
{
    __m256i t_even = _mm256_mul_epi32(acc_even, v_qinv);
    __m256i t_odd = _mm256_mul_epi32(acc_odd, v_qinv);
    __m256i r_even =
        _mm256_sub_epi64(acc_even, _mm256_mul_epi32(t_even, v_q));
    __m256i r_odd =
        _mm256_sub_epi64(acc_odd, _mm256_mul_epi32(t_odd, v_q));
    __m256i r =
        _mm256_blend_epi32(_mm256_srli_epi64(r_even, 32), r_odd, 0xAA);
    return avx2_caddq(r, v_q);
}

void fq_vec_add_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 8 <= m; j += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        __m256i d = _mm256_sub_epi32(_mm256_add_epi32(va, vb), v_q);
        __m256i res = avx2_caddq(d, v_q);
        _mm256_storeu_si256((__m256i *)(out + j), res);
    }
    for (; j < m; j++) {
        out[j] = fq_add(a[j], b[j]);
    }
}

void fq_vec_sub_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 8 <= m; j += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        __m256i d = _mm256_sub_epi32(va, vb);
        __m256i res = avx2_caddq(d, v_q);
        _mm256_storeu_si256((__m256i *)(out + j), res);
    }
    for (; j < m; j++) {
        out[j] = fq_sub(a[j], b[j]);
    }
}

void fq_vec_mul_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const __m256i v_mu = _mm256_set1_epi64x(8396807LL);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 8 <= m; j += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        __m256i va_odd = _mm256_srli_epi64(va, 32);
        __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        __m256i p_even = _mm256_mul_epu32(va, vb);
        __m256i p_odd = _mm256_mul_epu32(va_odd, vb_odd);
        __m256i qe_even = _mm256_srli_epi64(
            _mm256_mul_epu32(_mm256_srli_epi64(p_even, 21), v_mu), 25);
        __m256i qe_odd = _mm256_srli_epi64(
            _mm256_mul_epu32(_mm256_srli_epi64(p_odd, 21), v_mu), 25);
        __m256i r_even =
            _mm256_sub_epi64(p_even, _mm256_mul_epu32(qe_even, v_q));
        __m256i r_odd =
            _mm256_sub_epi64(p_odd, _mm256_mul_epu32(qe_odd, v_q));
        __m256i r =
            _mm256_blend_epi32(r_even, _mm256_slli_epi64(r_odd, 32), 0xAA);
        __m256i d = _mm256_sub_epi32(r, v_q);
        __m256i res = avx2_caddq(d, v_q);
        _mm256_storeu_si256((__m256i *)(out + j), res);
    }
    for (; j < m; j++) {
        out[j] = fq_mul(a[j], b[j]);
    }
}

void fq_vec_axpy_avx2(uint32_t *y, uint32_t a, const uint32_t *x, size_t m)
{
    uint32_t a_mont = fq_to_mont(a);
    const __m256i v_am = _mm256_set1_epi32((int32_t)a_mont);
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t j = 0;

    for (; j + 8 <= m; j += 8) {
        __m256i vx = _mm256_loadu_si256((const __m256i *)(x + j));
        __m256i vy = _mm256_loadu_si256((const __m256i *)(y + j));
        __m256i p_even = _mm256_mul_epu32(vx, v_am);
        __m256i p_odd = _mm256_mul_epu32(_mm256_srli_epi64(vx, 32), v_am);
        __m256i prod = avx2_mont_reduce64(p_even, p_odd, v_qinv, v_q);
        __m256i d = _mm256_sub_epi32(_mm256_add_epi32(vy, prod), v_q);
        __m256i res = avx2_caddq(d, v_q);
        _mm256_storeu_si256((__m256i *)(y + j), res);
    }
    for (; j < m; j++) {
        uint32_t prod =
            fq_montgomery_reduce_canon((int64_t)a_mont * (int64_t)x[j]);
        y[j] = fq_add(y[j], prod);
    }
}

void fq_vec_lincomb_avx2(uint32_t *out, const uint32_t *coeffs,
                         const uint32_t *const *vecs, size_t k, size_t m)
{
    uint32_t lam_mont[FQ_LAZY_MAX_TERMS];
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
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
         * Register-blocked 32-element tile (8 YMM accumulators): keeps
         * partial 64-bit sums in registers across all blk share rows and
         * exposes 4-way vector ILP.
         */
        for (; j + 32 <= m; j += 32) {
            __m256i e0 = _mm256_setzero_si256();
            __m256i o0 = _mm256_setzero_si256();
            __m256i e1 = _mm256_setzero_si256();
            __m256i o1 = _mm256_setzero_si256();
            __m256i e2 = _mm256_setzero_si256();
            __m256i o2 = _mm256_setzero_si256();
            __m256i e3 = _mm256_setzero_si256();
            __m256i o3 = _mm256_setzero_si256();
            __m256i r0, r1, r2, r3;

            for (i = 0; i < blk; i++) {
                const uint32_t *row = vecs[base + i] + j;
                __m256i vl = _mm256_set1_epi64x((int64_t)lam_mont[i]);
                __m256i s0 =
                    _mm256_loadu_si256((const __m256i *)(row + 0));
                __m256i s1 =
                    _mm256_loadu_si256((const __m256i *)(row + 8));
                __m256i s2 =
                    _mm256_loadu_si256((const __m256i *)(row + 16));
                __m256i s3 =
                    _mm256_loadu_si256((const __m256i *)(row + 24));

                e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(s0, vl));
                o0 = _mm256_add_epi64(
                    o0, _mm256_mul_epu32(_mm256_srli_epi64(s0, 32), vl));
                e1 = _mm256_add_epi64(e1, _mm256_mul_epu32(s1, vl));
                o1 = _mm256_add_epi64(
                    o1, _mm256_mul_epu32(_mm256_srli_epi64(s1, 32), vl));
                e2 = _mm256_add_epi64(e2, _mm256_mul_epu32(s2, vl));
                o2 = _mm256_add_epi64(
                    o2, _mm256_mul_epu32(_mm256_srli_epi64(s2, 32), vl));
                e3 = _mm256_add_epi64(e3, _mm256_mul_epu32(s3, vl));
                o3 = _mm256_add_epi64(
                    o3, _mm256_mul_epu32(_mm256_srli_epi64(s3, 32), vl));
            }

            r0 = avx2_mont_reduce64(e0, o0, v_qinv, v_q);
            r1 = avx2_mont_reduce64(e1, o1, v_qinv, v_q);
            r2 = avx2_mont_reduce64(e2, o2, v_qinv, v_q);
            r3 = avx2_mont_reduce64(e3, o3, v_qinv, v_q);

            if (base != 0) {
                r0 = avx2_caddq(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm256_loadu_si256((const __m256i *)(out + j)),
                            r0),
                        v_q),
                    v_q);
                r1 = avx2_caddq(_mm256_sub_epi32(
                                    _mm256_add_epi32(
                                        _mm256_loadu_si256((
                                            const __m256i *)(out + j + 8)),
                                        r1),
                                    v_q),
                                v_q);
                r2 = avx2_caddq(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm256_loadu_si256(
                                (const __m256i *)(out + j + 16)),
                            r2),
                        v_q),
                    v_q);
                r3 = avx2_caddq(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm256_loadu_si256(
                                (const __m256i *)(out + j + 24)),
                            r3),
                        v_q),
                    v_q);
            }

            _mm256_storeu_si256((__m256i *)(out + j + 0), r0);
            _mm256_storeu_si256((__m256i *)(out + j + 8), r1);
            _mm256_storeu_si256((__m256i *)(out + j + 16), r2);
            _mm256_storeu_si256((__m256i *)(out + j + 24), r3);
        }

        for (; j + 8 <= m; j += 8) {
            __m256i e0 = _mm256_setzero_si256();
            __m256i o0 = _mm256_setzero_si256();
            __m256i r0;

            for (i = 0; i < blk; i++) {
                __m256i vl = _mm256_set1_epi64x((int64_t)lam_mont[i]);
                __m256i s0 = _mm256_loadu_si256(
                    (const __m256i *)(vecs[base + i] + j));
                e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(s0, vl));
                o0 = _mm256_add_epi64(
                    o0, _mm256_mul_epu32(_mm256_srli_epi64(s0, 32), vl));
            }
            r0 = avx2_mont_reduce64(e0, o0, v_qinv, v_q);
            if (base != 0) {
                r0 = avx2_caddq(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm256_loadu_si256((const __m256i *)(out + j)),
                            r0),
                        v_q),
                    v_q);
            }
            _mm256_storeu_si256((__m256i *)(out + j), r0);
        }

        for (; j < m; j++) {
            int64_t acc = 0;
            uint32_t red;
            for (i = 0; i < blk; i++) {
                acc += (int64_t)lam_mont[i] * (int64_t)vecs[base + i][j];
            }
            red = fq_montgomery_reduce_canon(acc);
            if (base == 0) {
                out[j] = red;
            } else {
                out[j] = fq_add(out[j], red);
            }
        }
    }
}

uint32_t fq_vec_dot_avx2(const uint32_t *a, const uint32_t *b, size_t m)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t total = 0U;
    size_t j = 0;

    /* Each of the 8 lanes sums at most 256 products per 2048-element
     * block. */
    while (j + 8 <= m) {
        size_t chunk_end = j + 8U * FQ_LAZY_MAX_TERMS;
        __m256i acc_even = _mm256_setzero_si256();
        __m256i acc_odd = _mm256_setzero_si256();
        __m256i red;
        uint32_t lanes[8];
        uint32_t sum8 = 0U;
        int lane;

        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 7U);
        }
        for (; j < chunk_end; j += 8) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
            acc_even =
                _mm256_add_epi64(acc_even, _mm256_mul_epu32(va, vb));
            acc_odd = _mm256_add_epi64(
                acc_odd, _mm256_mul_epu32(_mm256_srli_epi64(va, 32),
                                          _mm256_srli_epi64(vb, 32)));
        }
        red = avx2_mont_reduce64(acc_even, acc_odd, v_qinv, v_q);
        _mm256_storeu_si256((__m256i *)lanes, red);
        for (lane = 0; lane < 8; lane++) {
            sum8 = fq_add(sum8, lanes[lane]);
        }
        sum8 = fq_montgomery_reduce_canon((int64_t)sum8 *
                                          (int64_t)FQ_R2_MOD_Q);
        total = fq_add(total, sum8);
    }

    if (j < m) {
        total = fq_add(total, fq_vec_dot_ref(a + j, b + j, m - j));
    }
    return total;
}

static inline __m256i avx2_add_mod(__m256i va, __m256i vb, __m256i v_q)
{
    return avx2_caddq(_mm256_sub_epi32(_mm256_add_epi32(va, vb), v_q),
                      v_q);
}

static inline __m256i avx2_sub_mod(__m256i va, __m256i vb, __m256i v_q)
{
    return avx2_caddq(_mm256_sub_epi32(va, vb), v_q);
}

static inline __m256i avx2_mont_mul_const(__m256i va, __m256i v_bm64,
                                          __m256i v_qinv, __m256i v_q)
{
    __m256i pe = _mm256_mul_epu32(va, v_bm64);
    __m256i po = _mm256_mul_epu32(_mm256_srli_epi64(va, 32), v_bm64);
    return avx2_mont_reduce64(pe, po, v_qinv, v_q);
}

static inline __m256i avx2_mont_mul_vec(__m256i va, __m256i vb,
                                        __m256i v_qinv, __m256i v_q)
{
    __m256i pe = _mm256_mul_epu32(va, vb);
    __m256i po = _mm256_mul_epu32(_mm256_srli_epi64(va, 32),
                                  _mm256_srli_epi64(vb, 32));
    return avx2_mont_reduce64(pe, po, v_qinv, v_q);
}

static inline uint32_t avx2_hsum_mont(__m256i acc_even, __m256i acc_odd,
                                      __m256i v_qinv, __m256i v_q)
{
    __m256i red = avx2_mont_reduce64(acc_even, acc_odd, v_qinv, v_q);
    __m128i lo = _mm256_castsi256_si128(red);
    __m128i hi = _mm256_extracti128_si256(red, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    uint32_t s = (uint32_t)_mm_cvtsi128_si32(s1);
    return fq_montgomery_reduce_canon((int64_t)s * (int64_t)FQ_R2_MOD_Q);
}

static inline void fq4_scalar_mul_avx2(uint32_t out[4],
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

static inline void avx2_fq4_step8(__m256i *p0, __m256i *p1, __m256i *p2,
                                  __m256i *p3, const __m256i sm[7],
                                  __m256i v_qinv, __m256i v_q)
{
    __m256i x0 = *p0, x1 = *p1, x2 = *p2, x3 = *p3;
    __m256i o0 = _mm256_srli_epi64(x0, 32);
    __m256i o1 = _mm256_srli_epi64(x1, 32);
    __m256i o2 = _mm256_srli_epi64(x2, 32);
    __m256i o3 = _mm256_srli_epi64(x3, 32);
    __m256i e, o;

    e = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(x0, sm[0]),
                                          _mm256_mul_epu32(x1, sm[6])),
                         _mm256_add_epi64(_mm256_mul_epu32(x2, sm[5]),
                                          _mm256_mul_epu32(x3, sm[4])));
    o = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(o0, sm[0]),
                                          _mm256_mul_epu32(o1, sm[6])),
                         _mm256_add_epi64(_mm256_mul_epu32(o2, sm[5]),
                                          _mm256_mul_epu32(o3, sm[4])));
    *p0 = avx2_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(x0, sm[1]),
                                          _mm256_mul_epu32(x1, sm[0])),
                         _mm256_add_epi64(_mm256_mul_epu32(x2, sm[6]),
                                          _mm256_mul_epu32(x3, sm[5])));
    o = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(o0, sm[1]),
                                          _mm256_mul_epu32(o1, sm[0])),
                         _mm256_add_epi64(_mm256_mul_epu32(o2, sm[6]),
                                          _mm256_mul_epu32(o3, sm[5])));
    *p1 = avx2_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(x0, sm[2]),
                                          _mm256_mul_epu32(x1, sm[1])),
                         _mm256_add_epi64(_mm256_mul_epu32(x2, sm[0]),
                                          _mm256_mul_epu32(x3, sm[6])));
    o = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(o0, sm[2]),
                                          _mm256_mul_epu32(o1, sm[1])),
                         _mm256_add_epi64(_mm256_mul_epu32(o2, sm[0]),
                                          _mm256_mul_epu32(o3, sm[6])));
    *p2 = avx2_mont_reduce64(e, o, v_qinv, v_q);

    e = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(x0, sm[3]),
                                          _mm256_mul_epu32(x1, sm[2])),
                         _mm256_add_epi64(_mm256_mul_epu32(x2, sm[1]),
                                          _mm256_mul_epu32(x3, sm[0])));
    o = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epu32(o0, sm[3]),
                                          _mm256_mul_epu32(o1, sm[2])),
                         _mm256_add_epi64(_mm256_mul_epu32(o2, sm[1]),
                                          _mm256_mul_epu32(o3, sm[0])));
    *p3 = avx2_mont_reduce64(e, o, v_qinv, v_q);
}

void fq_vec_dot4_avx2(uint32_t out[4], const uint32_t *const f_c[4],
                      const uint32_t *g_fq, size_t m)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    while (j + 8U <= m) {
        size_t chunk_end = j + 8U * FQ_LAZY_MAX_TERMS;
        __m256i e0 = _mm256_setzero_si256(), o0 = _mm256_setzero_si256();
        __m256i e1 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
        __m256i e2 = _mm256_setzero_si256(), o2 = _mm256_setzero_si256();
        __m256i e3 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 7U);
        }
        for (; j < chunk_end; j += 8U) {
            __m256i vg = _mm256_loadu_si256((const __m256i *)(g_fq + j));
            __m256i vgo = _mm256_srli_epi64(vg, 32);
            __m256i f0 = _mm256_loadu_si256((const __m256i *)(f_c[0] + j));
            __m256i f1 = _mm256_loadu_si256((const __m256i *)(f_c[1] + j));
            __m256i f2 = _mm256_loadu_si256((const __m256i *)(f_c[2] + j));
            __m256i f3 = _mm256_loadu_si256((const __m256i *)(f_c[3] + j));
            e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(f0, vg));
            o0 = _mm256_add_epi64(
                o0, _mm256_mul_epu32(_mm256_srli_epi64(f0, 32), vgo));
            e1 = _mm256_add_epi64(e1, _mm256_mul_epu32(f1, vg));
            o1 = _mm256_add_epi64(
                o1, _mm256_mul_epu32(_mm256_srli_epi64(f1, 32), vgo));
            e2 = _mm256_add_epi64(e2, _mm256_mul_epu32(f2, vg));
            o2 = _mm256_add_epi64(
                o2, _mm256_mul_epu32(_mm256_srli_epi64(f2, 32), vgo));
            e3 = _mm256_add_epi64(e3, _mm256_mul_epu32(f3, vg));
            o3 = _mm256_add_epi64(
                o3, _mm256_mul_epu32(_mm256_srli_epi64(f3, 32), vgo));
        }
        t0 = fq_add(t0, avx2_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx2_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx2_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx2_hsum_mont(e3, o3, v_qinv, v_q));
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

void fq4_vec_dot_soa_avx2(uint32_t out[4], const uint32_t *const f_c[4],
                          const uint32_t *const g_c[4], size_t m)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    while (j + 8U <= m) {
        size_t chunk_end = j + 8U * 16U;
        __m256i e0 = _mm256_setzero_si256(), o0 = _mm256_setzero_si256();
        __m256i e1 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
        __m256i e2 = _mm256_setzero_si256(), o2 = _mm256_setzero_si256();
        __m256i e3 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 7U);
        }
        for (; j < chunk_end; j += 8U) {
            __m256i f0 = _mm256_loadu_si256((const __m256i *)(f_c[0] + j));
            __m256i f1 = _mm256_loadu_si256((const __m256i *)(f_c[1] + j));
            __m256i f2 = _mm256_loadu_si256((const __m256i *)(f_c[2] + j));
            __m256i f3 = _mm256_loadu_si256((const __m256i *)(f_c[3] + j));
            __m256i g0 = _mm256_loadu_si256((const __m256i *)(g_c[0] + j));
            __m256i g1 = _mm256_loadu_si256((const __m256i *)(g_c[1] + j));
            __m256i g2 = _mm256_loadu_si256((const __m256i *)(g_c[2] + j));
            __m256i g3 = _mm256_loadu_si256((const __m256i *)(g_c[3] + j));
            __m256i g1_5 = _mm256_add_epi32(g1, _mm256_slli_epi32(g1, 2));
            __m256i g2_5 = _mm256_add_epi32(g2, _mm256_slli_epi32(g2, 2));
            __m256i g3_5 = _mm256_add_epi32(g3, _mm256_slli_epi32(g3, 2));

            __m256i f0o = _mm256_srli_epi64(f0, 32);
            __m256i f1o = _mm256_srli_epi64(f1, 32);
            __m256i f2o = _mm256_srli_epi64(f2, 32);
            __m256i f3o = _mm256_srli_epi64(f3, 32);
            __m256i g0o = _mm256_srli_epi64(g0, 32);
            __m256i g1o = _mm256_srli_epi64(g1, 32);
            __m256i g2o = _mm256_srli_epi64(g2, 32);
            __m256i g3o = _mm256_srli_epi64(g3, 32);
            __m256i g1_5o = _mm256_srli_epi64(g1_5, 32);
            __m256i g2_5o = _mm256_srli_epi64(g2_5, 32);
            __m256i g3_5o = _mm256_srli_epi64(g3_5, 32);

            e0 = _mm256_add_epi64(
                e0, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0, g0),
                                         _mm256_mul_epu32(f1, g3_5)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2, g2_5),
                                         _mm256_mul_epu32(f3, g1_5))));
            o0 = _mm256_add_epi64(
                o0, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0o, g0o),
                                         _mm256_mul_epu32(f1o, g3_5o)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2o, g2_5o),
                                         _mm256_mul_epu32(f3o, g1_5o))));

            e1 = _mm256_add_epi64(
                e1, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0, g1),
                                         _mm256_mul_epu32(f1, g0)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2, g3_5),
                                         _mm256_mul_epu32(f3, g2_5))));
            o1 = _mm256_add_epi64(
                o1, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0o, g1o),
                                         _mm256_mul_epu32(f1o, g0o)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2o, g3_5o),
                                         _mm256_mul_epu32(f3o, g2_5o))));

            e2 = _mm256_add_epi64(
                e2, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0, g2),
                                         _mm256_mul_epu32(f1, g1)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2, g0),
                                         _mm256_mul_epu32(f3, g3_5))));
            o2 = _mm256_add_epi64(
                o2, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0o, g2o),
                                         _mm256_mul_epu32(f1o, g1o)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2o, g0o),
                                         _mm256_mul_epu32(f3o, g3_5o))));

            e3 = _mm256_add_epi64(
                e3, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0, g3),
                                         _mm256_mul_epu32(f1, g2)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2, g1),
                                         _mm256_mul_epu32(f3, g0))));
            o3 = _mm256_add_epi64(
                o3, _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(f0o, g3o),
                                         _mm256_mul_epu32(f1o, g2o)),
                        _mm256_add_epi64(_mm256_mul_epu32(f2o, g1o),
                                         _mm256_mul_epu32(f3o, g0o))));
        }
        t0 = fq_add(t0, avx2_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx2_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx2_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx2_hsum_mont(e3, o3, v_qinv, v_q));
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

static void avx2_init_fq4_pow8(__m256i *p0, __m256i *p1, __m256i *p2,
                               __m256i *p3, __m256i sm8[7],
                               const uint32_t start_pow[4],
                               const uint32_t step_coin[4])
{
    uint32_t init_c[4][8];
    uint32_t cur[4] = {start_pow[0], start_pow[1], start_pow[2],
                       start_pow[3]};
    uint32_t s2[4], s4[4], s8[4];
    int k;

    for (k = 0; k < 8; k++) {
        init_c[0][k] = cur[0];
        init_c[1][k] = cur[1];
        init_c[2][k] = cur[2];
        init_c[3][k] = cur[3];
        if (k < 7) {
            fq4_scalar_mul_avx2(cur, cur, step_coin);
        }
    }
    *p0 = _mm256_loadu_si256((const __m256i *)init_c[0]);
    *p1 = _mm256_loadu_si256((const __m256i *)init_c[1]);
    *p2 = _mm256_loadu_si256((const __m256i *)init_c[2]);
    *p3 = _mm256_loadu_si256((const __m256i *)init_c[3]);

    fq4_scalar_mul_avx2(s2, step_coin, step_coin);
    fq4_scalar_mul_avx2(s4, s2, s2);
    fq4_scalar_mul_avx2(s8, s4, s4);

    sm8[0] = _mm256_set1_epi64x((int64_t)fq_to_mont(s8[0]));
    sm8[1] = _mm256_set1_epi64x((int64_t)fq_to_mont(s8[1]));
    sm8[2] = _mm256_set1_epi64x((int64_t)fq_to_mont(s8[2]));
    sm8[3] = _mm256_set1_epi64x((int64_t)fq_to_mont(s8[3]));
    sm8[4] = _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(s8[1], 5U)));
    sm8[5] = _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(s8[2], 5U)));
    sm8[6] = _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(s8[3], 5U)));
}

void fq4_pow_dot_fq_avx2(uint32_t out[4], const uint32_t start_pow[4],
                         const uint32_t step_coin[4], const uint32_t *vec,
                         size_t m, uint32_t next_pow_out[4])
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    __m256i p0, p1, p2, p3;
    __m256i sm8[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 8U) {
        fq4_pow_dot_fq_ref(out, start_pow, step_coin, vec, m,
                           next_pow_out);
        return;
    }

    avx2_init_fq4_pow8(&p0, &p1, &p2, &p3, sm8, start_pow, step_coin);

    while (j + 8U <= m) {
        size_t chunk_end = j + 8U * FQ_LAZY_MAX_TERMS;
        __m256i e0 = _mm256_setzero_si256(), o0 = _mm256_setzero_si256();
        __m256i e1 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
        __m256i e2 = _mm256_setzero_si256(), o2 = _mm256_setzero_si256();
        __m256i e3 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 7U);
        }
        for (; j < chunk_end; j += 8U) {
            __m256i vv = _mm256_loadu_si256((const __m256i *)(vec + j));
            __m256i vvo = _mm256_srli_epi64(vv, 32);
            e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(p0, vv));
            o0 = _mm256_add_epi64(
                o0, _mm256_mul_epu32(_mm256_srli_epi64(p0, 32), vvo));
            e1 = _mm256_add_epi64(e1, _mm256_mul_epu32(p1, vv));
            o1 = _mm256_add_epi64(
                o1, _mm256_mul_epu32(_mm256_srli_epi64(p1, 32), vvo));
            e2 = _mm256_add_epi64(e2, _mm256_mul_epu32(p2, vv));
            o2 = _mm256_add_epi64(
                o2, _mm256_mul_epu32(_mm256_srli_epi64(p2, 32), vvo));
            e3 = _mm256_add_epi64(e3, _mm256_mul_epu32(p3, vv));
            o3 = _mm256_add_epi64(
                o3, _mm256_mul_epu32(_mm256_srli_epi64(p3, 32), vvo));
            avx2_fq4_step8(&p0, &p1, &p2, &p3, sm8, v_qinv, v_q);
        }
        t0 = fq_add(t0, avx2_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx2_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx2_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx2_hsum_mont(e3, o3, v_qinv, v_q));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t lanes0[8];
        uint32_t cur_p[4];
        _mm256_storeu_si256((__m256i *)lanes0, p0);
        cur_p[0] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p1);
        cur_p[1] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p2);
        cur_p[2] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p3);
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

void fq4_delin_scalars_avx2(uint32_t *x_out[4], uint32_t z_out[4],
                            const uint32_t start_pow[4],
                            const uint32_t step_coin[4],
                            const uint32_t *x_in, const uint32_t *z_in,
                            size_t m, uint32_t next_pow_out[4])
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_r2 = _mm256_set1_epi64x((int64_t)FQ_R2_MOD_Q);
    __m256i p0, p1, p2, p3;
    __m256i sm8[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 8U) {
        fq4_delin_scalars_ref(x_out, z_out, start_pow, step_coin, x_in,
                              z_in, m, next_pow_out);
        return;
    }

    avx2_init_fq4_pow8(&p0, &p1, &p2, &p3, sm8, start_pow, step_coin);

    while (j + 8U <= m) {
        size_t chunk_end = j + 8U * FQ_LAZY_MAX_TERMS;
        __m256i e0 = _mm256_setzero_si256(), o0 = _mm256_setzero_si256();
        __m256i e1 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
        __m256i e2 = _mm256_setzero_si256(), o2 = _mm256_setzero_si256();
        __m256i e3 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 7U);
        }
        for (; j < chunk_end; j += 8U) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(x_in + j));
            __m256i vz = _mm256_loadu_si256((const __m256i *)(z_in + j));
            __m256i vzo = _mm256_srli_epi64(vz, 32);
            __m256i vxm = avx2_mont_mul_const(vx, v_r2, v_qinv, v_q);
            __m256i vxmo = _mm256_srli_epi64(vxm, 32);
            __m256i p0o = _mm256_srli_epi64(p0, 32);
            __m256i p1o = _mm256_srli_epi64(p1, 32);
            __m256i p2o = _mm256_srli_epi64(p2, 32);
            __m256i p3o = _mm256_srli_epi64(p3, 32);

            _mm256_storeu_si256(
                (__m256i *)(x_out[0] + j),
                avx2_mont_reduce64(_mm256_mul_epu32(p0, vxm),
                                   _mm256_mul_epu32(p0o, vxmo), v_qinv,
                                   v_q));
            _mm256_storeu_si256(
                (__m256i *)(x_out[1] + j),
                avx2_mont_reduce64(_mm256_mul_epu32(p1, vxm),
                                   _mm256_mul_epu32(p1o, vxmo), v_qinv,
                                   v_q));
            _mm256_storeu_si256(
                (__m256i *)(x_out[2] + j),
                avx2_mont_reduce64(_mm256_mul_epu32(p2, vxm),
                                   _mm256_mul_epu32(p2o, vxmo), v_qinv,
                                   v_q));
            _mm256_storeu_si256(
                (__m256i *)(x_out[3] + j),
                avx2_mont_reduce64(_mm256_mul_epu32(p3, vxm),
                                   _mm256_mul_epu32(p3o, vxmo), v_qinv,
                                   v_q));

            e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(p0, vz));
            o0 = _mm256_add_epi64(o0, _mm256_mul_epu32(p0o, vzo));
            e1 = _mm256_add_epi64(e1, _mm256_mul_epu32(p1, vz));
            o1 = _mm256_add_epi64(o1, _mm256_mul_epu32(p1o, vzo));
            e2 = _mm256_add_epi64(e2, _mm256_mul_epu32(p2, vz));
            o2 = _mm256_add_epi64(o2, _mm256_mul_epu32(p2o, vzo));
            e3 = _mm256_add_epi64(e3, _mm256_mul_epu32(p3, vz));
            o3 = _mm256_add_epi64(o3, _mm256_mul_epu32(p3o, vzo));

            avx2_fq4_step8(&p0, &p1, &p2, &p3, sm8, v_qinv, v_q);
        }
        t0 = fq_add(t0, avx2_hsum_mont(e0, o0, v_qinv, v_q));
        t1 = fq_add(t1, avx2_hsum_mont(e1, o1, v_qinv, v_q));
        t2 = fq_add(t2, avx2_hsum_mont(e2, o2, v_qinv, v_q));
        t3 = fq_add(t3, avx2_hsum_mont(e3, o3, v_qinv, v_q));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t lanes0[8];
        uint32_t cur_p[4];
        _mm256_storeu_si256((__m256i *)lanes0, p0);
        cur_p[0] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p1);
        cur_p[1] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p2);
        cur_p[2] = lanes0[0];
        _mm256_storeu_si256((__m256i *)lanes0, p3);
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

static inline __m256i avx2_mont_mul_const_signed_lazy(__m256i va,
                                                      __m256i v_bm64,
                                                      __m256i v_qinv,
                                                      __m256i v_q)
{
    __m256i pe = _mm256_mul_epi32(va, v_bm64);
    __m256i po = _mm256_mul_epi32(_mm256_srli_epi64(va, 32), v_bm64);
    __m256i te = _mm256_mul_epi32(pe, v_qinv);
    __m256i to = _mm256_mul_epi32(po, v_qinv);
    __m256i re = _mm256_sub_epi64(pe, _mm256_mul_epi32(te, v_q));
    __m256i ro = _mm256_sub_epi64(po, _mm256_mul_epi32(to, v_q));
    return _mm256_blend_epi32(_mm256_srli_epi64(re, 32), ro, 0xAA);
}

static inline __m256i avx2_mont_mul_const_signed_canon(__m256i va,
                                                       __m256i v_bm64,
                                                       __m256i v_qinv,
                                                       __m256i v_q)
{
    return avx2_caddq(
        avx2_mont_mul_const_signed_lazy(va, v_bm64, v_qinv, v_q), v_q);
}

static void fq_ntt_16_stages_avx2_plain(uint32_t *tile, size_t n_slots,
                                        const uint32_t *twiddles_mont)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_rmodq = _mm256_set1_epi64x((int64_t)FQ_R_MOD_Q);
    size_t len = 1U;
    size_t start, j, half;

    for (; 4U * len <= n_slots; len <<= 2U) {
        int is_last = (4U * len == n_slots) ? 1 : 0;
        size_t len2 = 2U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        __m256i vw2b0 = _mm256_set1_epi64x((int64_t)tw2[len]);

        if (!is_last) {
            for (start = 0U; start < n_slots; start += 4U * len) {
                for (half = 0U; half < 16U; half += 8U) {
                    uint32_t *p0 = tile + (start + 0U) * 16U + half;
                    uint32_t *p1 = tile + (start + len) * 16U + half;
                    uint32_t *p2 = tile + (start + 2U * len) * 16U + half;
                    uint32_t *p3 = tile + (start + 3U * len) * 16U + half;
                    __m256i s0 = _mm256_loadu_si256((const __m256i *)p0);
                    __m256i s1 = _mm256_loadu_si256((const __m256i *)p1);
                    __m256i s2 = _mm256_loadu_si256((const __m256i *)p2);
                    __m256i s3 = _mm256_loadu_si256((const __m256i *)p3);
                    __m256i u0 = _mm256_add_epi32(s0, s1);
                    __m256i u1 = _mm256_sub_epi32(s0, s1);
                    __m256i u2 = _mm256_add_epi32(s2, s3);
                    __m256i u3 = _mm256_sub_epi32(s2, s3);
                    __m256i t4 = avx2_mont_mul_const_signed_lazy(
                        u3, vw2b0, v_qinv, v_q);
                    _mm256_storeu_si256((__m256i *)p0,
                                        avx2_mont_mul_const_signed_lazy(
                                            _mm256_add_epi32(u0, u2),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p2,
                                        avx2_mont_mul_const_signed_lazy(
                                            _mm256_sub_epi32(u0, u2),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p1,
                                        avx2_mont_mul_const_signed_lazy(
                                            _mm256_add_epi32(u1, t4),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p3,
                                        avx2_mont_mul_const_signed_lazy(
                                            _mm256_sub_epi32(u1, t4),
                                            v_rmodq, v_qinv, v_q));
                }
                for (j = 1U; j < len; j++) {
                    __m256i vw1 = _mm256_set1_epi64x((int64_t)tw1[j]);
                    __m256i vw2a = _mm256_set1_epi64x((int64_t)tw2[j]);
                    __m256i vw2b =
                        _mm256_set1_epi64x((int64_t)tw2[len + j]);
                    for (half = 0U; half < 16U; half += 8U) {
                        uint32_t *p0 = tile + (start + j) * 16U + half;
                        uint32_t *p1 =
                            tile + (start + len + j) * 16U + half;
                        uint32_t *p2 =
                            tile + (start + 2U * len + j) * 16U + half;
                        uint32_t *p3 =
                            tile + (start + 3U * len + j) * 16U + half;
                        __m256i s0 =
                            _mm256_loadu_si256((const __m256i *)p0);
                        __m256i s1 =
                            _mm256_loadu_si256((const __m256i *)p1);
                        __m256i s2 =
                            _mm256_loadu_si256((const __m256i *)p2);
                        __m256i s3 =
                            _mm256_loadu_si256((const __m256i *)p3);
                        __m256i t1 = avx2_mont_mul_const_signed_lazy(
                            s1, vw1, v_qinv, v_q);
                        __m256i t2 = avx2_mont_mul_const_signed_lazy(
                            s3, vw1, v_qinv, v_q);
                        __m256i u0 = _mm256_add_epi32(s0, t1);
                        __m256i u1 = _mm256_sub_epi32(s0, t1);
                        __m256i u2 = _mm256_add_epi32(s2, t2);
                        __m256i u3 = _mm256_sub_epi32(s2, t2);
                        __m256i t3 = avx2_mont_mul_const_signed_lazy(
                            u2, vw2a, v_qinv, v_q);
                        __m256i t4 = avx2_mont_mul_const_signed_lazy(
                            u3, vw2b, v_qinv, v_q);
                        _mm256_storeu_si256((__m256i *)p0,
                                            _mm256_add_epi32(u0, t3));
                        _mm256_storeu_si256((__m256i *)p2,
                                            _mm256_sub_epi32(u0, t3));
                        _mm256_storeu_si256((__m256i *)p1,
                                            _mm256_add_epi32(u1, t4));
                        _mm256_storeu_si256((__m256i *)p3,
                                            _mm256_sub_epi32(u1, t4));
                    }
                }
            }
        } else {
            for (start = 0U; start < n_slots; start += 4U * len) {
                for (half = 0U; half < 16U; half += 8U) {
                    uint32_t *p0 = tile + (start + 0U) * 16U + half;
                    uint32_t *p1 = tile + (start + len) * 16U + half;
                    uint32_t *p2 = tile + (start + 2U * len) * 16U + half;
                    uint32_t *p3 = tile + (start + 3U * len) * 16U + half;
                    __m256i s0 = _mm256_loadu_si256((const __m256i *)p0);
                    __m256i s1 = _mm256_loadu_si256((const __m256i *)p1);
                    __m256i s2 = _mm256_loadu_si256((const __m256i *)p2);
                    __m256i s3 = _mm256_loadu_si256((const __m256i *)p3);
                    __m256i u0 = _mm256_add_epi32(s0, s1);
                    __m256i u1 = _mm256_sub_epi32(s0, s1);
                    __m256i u2 = _mm256_add_epi32(s2, s3);
                    __m256i u3 = _mm256_sub_epi32(s2, s3);
                    __m256i t4 = avx2_mont_mul_const_signed_lazy(
                        u3, vw2b0, v_qinv, v_q);
                    _mm256_storeu_si256((__m256i *)p0,
                                        avx2_mont_mul_const_signed_canon(
                                            _mm256_add_epi32(u0, u2),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p2,
                                        avx2_mont_mul_const_signed_canon(
                                            _mm256_sub_epi32(u0, u2),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p1,
                                        avx2_mont_mul_const_signed_canon(
                                            _mm256_add_epi32(u1, t4),
                                            v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256((__m256i *)p3,
                                        avx2_mont_mul_const_signed_canon(
                                            _mm256_sub_epi32(u1, t4),
                                            v_rmodq, v_qinv, v_q));
                }
                for (j = 1U; j < len; j++) {
                    __m256i vw1 = _mm256_set1_epi64x((int64_t)tw1[j]);
                    __m256i vw2a = _mm256_set1_epi64x((int64_t)tw2[j]);
                    __m256i vw2b =
                        _mm256_set1_epi64x((int64_t)tw2[len + j]);
                    for (half = 0U; half < 16U; half += 8U) {
                        uint32_t *p0 = tile + (start + j) * 16U + half;
                        uint32_t *p1 =
                            tile + (start + len + j) * 16U + half;
                        uint32_t *p2 =
                            tile + (start + 2U * len + j) * 16U + half;
                        uint32_t *p3 =
                            tile + (start + 3U * len + j) * 16U + half;
                        __m256i s0 =
                            _mm256_loadu_si256((const __m256i *)p0);
                        __m256i s1 =
                            _mm256_loadu_si256((const __m256i *)p1);
                        __m256i s2 =
                            _mm256_loadu_si256((const __m256i *)p2);
                        __m256i s3 =
                            _mm256_loadu_si256((const __m256i *)p3);
                        __m256i t1 = avx2_mont_mul_const_signed_lazy(
                            s1, vw1, v_qinv, v_q);
                        __m256i t2 = avx2_mont_mul_const_signed_lazy(
                            s3, vw1, v_qinv, v_q);
                        __m256i u0 = _mm256_add_epi32(s0, t1);
                        __m256i u1 = _mm256_sub_epi32(s0, t1);
                        __m256i u2 = _mm256_add_epi32(s2, t2);
                        __m256i u3 = _mm256_sub_epi32(s2, t2);
                        __m256i t3 = avx2_mont_mul_const_signed_lazy(
                            u2, vw2a, v_qinv, v_q);
                        __m256i t4 = avx2_mont_mul_const_signed_lazy(
                            u3, vw2b, v_qinv, v_q);
                        _mm256_storeu_si256(
                            (__m256i *)p0,
                            avx2_mont_mul_const_signed_canon(
                                _mm256_add_epi32(u0, t3), v_rmodq, v_qinv,
                                v_q));
                        _mm256_storeu_si256(
                            (__m256i *)p2,
                            avx2_mont_mul_const_signed_canon(
                                _mm256_sub_epi32(u0, t3), v_rmodq, v_qinv,
                                v_q));
                        _mm256_storeu_si256(
                            (__m256i *)p1,
                            avx2_mont_mul_const_signed_canon(
                                _mm256_add_epi32(u1, t4), v_rmodq, v_qinv,
                                v_q));
                        _mm256_storeu_si256(
                            (__m256i *)p3,
                            avx2_mont_mul_const_signed_canon(
                                _mm256_sub_epi32(u1, t4), v_rmodq, v_qinv,
                                v_q));
                    }
                }
            }
        }
    }

    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            for (half = 0U; half < 16U; half += 8U) {
                uint32_t *p0 = tile + start * 16U + half;
                uint32_t *p1 = tile + (start + len) * 16U + half;
                __m256i u = _mm256_loadu_si256((const __m256i *)p0);
                __m256i v = _mm256_loadu_si256((const __m256i *)p1);
                _mm256_storeu_si256(
                    (__m256i *)p0,
                    avx2_mont_mul_const_signed_canon(
                        _mm256_add_epi32(u, v), v_rmodq, v_qinv, v_q));
                _mm256_storeu_si256(
                    (__m256i *)p1,
                    avx2_mont_mul_const_signed_canon(
                        _mm256_sub_epi32(u, v), v_rmodq, v_qinv, v_q));
            }
            for (j = 1U; j < len; j++) {
                __m256i vw = _mm256_set1_epi64x((int64_t)tw[j]);
                for (half = 0U; half < 16U; half += 8U) {
                    uint32_t *p0 = tile + (start + j) * 16U + half;
                    uint32_t *p1 = tile + (start + len + j) * 16U + half;
                    __m256i u = _mm256_loadu_si256((const __m256i *)p0);
                    __m256i t = avx2_mont_mul_const_signed_lazy(
                        _mm256_loadu_si256((const __m256i *)p1), vw,
                        v_qinv, v_q);
                    _mm256_storeu_si256(
                        (__m256i *)p0,
                        avx2_mont_mul_const_signed_canon(
                            _mm256_add_epi32(u, t), v_rmodq, v_qinv, v_q));
                    _mm256_storeu_si256(
                        (__m256i *)p1,
                        avx2_mont_mul_const_signed_canon(
                            _mm256_sub_epi32(u, t), v_rmodq, v_qinv, v_q));
                }
            }
        }
    }
}

/* Twiddle w and its companion w * q^{-1} mod 2^32, broadcast. */
typedef struct {
    __m256i w, wq;
} avx2_tw_t;

static inline avx2_tw_t avx2_tw(uint32_t w)
{
    avx2_tw_t t;
    t.w = _mm256_set1_epi32((int32_t)w);
    t.wq = _mm256_set1_epi32((int32_t)(w * (uint32_t)FQ_QINV));
    return t;
}

/*
 * Lazy signed Montgomery product by a twiddle with its companion: the
 * quotient m = a * wq mod 2^32 equals the one of the shift-based form,
 * so the result in (-q, q) is the same; the products a * w and m * q are
 * independent and odd lanes are moved with shuffles.
 */
static inline __m256i avx2_mont_tw_lazy(__m256i a, avx2_tw_t t,
                                        __m256i v_q)
{
    __m256i m = _mm256_mullo_epi32(a, t.wq);
    __m256i r_e = _mm256_sub_epi64(_mm256_mul_epi32(a, t.w),
                                   _mm256_mul_epi32(m, v_q));
    __m256i r_o = _mm256_sub_epi64(
        _mm256_mul_epi32(_mm256_shuffle_epi32(a, 0xF5), t.w),
        _mm256_mul_epi32(_mm256_shuffle_epi32(m, 0xF5), v_q));
    return _mm256_blend_epi32(_mm256_shuffle_epi32(r_e, 0xF5), r_o, 0xAA);
}

/* Barrett-style reduction of |x| < 2^31 to (-q, q). */
static inline __m256i avx2_reduce_lazy(__m256i x, __m256i v_q)
{
    __m256i t = _mm256_srai_epi32(
        _mm256_add_epi32(x, _mm256_set1_epi32(1 << 22)), 23);
    return _mm256_sub_epi32(x, _mm256_mullo_epi32(t, v_q));
}

/* Store: 0 lazy, 1 reduced to (-q, q), 2 canonical. */
static inline __attribute__((always_inline)) void avx2_ntt_store(
    uint32_t *p, __m256i x, const int mode, __m256i v_q)
{
    if (mode >= 1) {
        x = avx2_reduce_lazy(x, v_q);
    }
    if (mode == 2) {
        x = _mm256_min_epu32(x, _mm256_add_epi32(x, v_q));
    }
    _mm256_storeu_si256((__m256i *)p, x);
}

/*
 * Lazy radix-4 pass; outputs of the twiddle-free j = 0 blocks are reduced
 * in non-final passes, the others grow by at most 2q per pass, so after p
 * passes every value is below (2p + 1) q; last != 0: canonical outputs.
 */
/* Store with mode 3: twist the row and write it bit-reversed. */
static inline __attribute__((always_inline)) void avx2_ntt_store_t(
    uint32_t *p, __m256i x, const int mode, __m256i v_q,
    const uint32_t *tile, const fq_ntt_twist_t *tx)
{
    if (mode == 3) {
        size_t off = (size_t)(p - tile);
        size_t row = off / 16U, half = off % 16U;
        __m256i lane =
            _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                             _mm256_set1_epi32((int32_t)half));
        __m256i keep = _mm256_cmpgt_epi32(
            _mm256_set1_epi32((int32_t)tx->valid_w), lane);
        x = avx2_reduce_lazy(x, v_q);
        x = avx2_mont_tw_lazy(x, avx2_tw(tx->row_mont[row]), v_q);
        x = _mm256_min_epu32(x, _mm256_add_epi32(x, v_q));
        _mm256_storeu_si256(
            (__m256i *)(tx->dst_br + tx->bitrev[row] * 16U + half),
            _mm256_and_si256(x, keep));
        return;
    }
    avx2_ntt_store(p, x, mode, v_q);
}

static inline __attribute__((always_inline)) void avx2_ntt_r4_pass(
    uint32_t *tile, size_t n_slots, size_t len,
    const uint32_t *twiddles_mont, const int last,
    const fq_ntt_twist_t *tx)
{
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const int mode0 = (last == 2) ? 3 : (last ? 2 : 1);
    const int mode = (last == 2) ? 3 : (last ? 2 : 0);
    const uint32_t *tw1 = twiddles_mont + (len - 1U);
    const uint32_t *tw2 = twiddles_mont + (2U * len - 1U);
    const avx2_tw_t vw2b0 = avx2_tw(tw2[len]);
    size_t start, j, half;

    for (start = 0U; start < n_slots; start += 4U * len) {
        for (half = 0U; half < 16U; half += 8U) {
            uint32_t *p0 = tile + start * 16U + half;
            uint32_t *p1 = tile + (start + len) * 16U + half;
            uint32_t *p2 = tile + (start + 2U * len) * 16U + half;
            uint32_t *p3 = tile + (start + 3U * len) * 16U + half;
            __m256i s0 = _mm256_loadu_si256((const __m256i *)p0);
            __m256i s1 = _mm256_loadu_si256((const __m256i *)p1);
            __m256i s2 = _mm256_loadu_si256((const __m256i *)p2);
            __m256i s3 = _mm256_loadu_si256((const __m256i *)p3);
            __m256i u0 = _mm256_add_epi32(s0, s1);
            __m256i u1 = _mm256_sub_epi32(s0, s1);
            __m256i u2 = _mm256_add_epi32(s2, s3);
            __m256i t4 =
                avx2_mont_tw_lazy(_mm256_sub_epi32(s2, s3), vw2b0, v_q);
            avx2_ntt_store_t(p0, _mm256_add_epi32(u0, u2), mode0, v_q,
                             tile, tx);
            avx2_ntt_store_t(p2, _mm256_sub_epi32(u0, u2), mode0, v_q,
                             tile, tx);
            avx2_ntt_store_t(p1, _mm256_add_epi32(u1, t4), mode0, v_q,
                             tile, tx);
            avx2_ntt_store_t(p3, _mm256_sub_epi32(u1, t4), mode0, v_q,
                             tile, tx);
        }
        for (j = 1U; j < len; j++) {
            const avx2_tw_t vw1 = avx2_tw(tw1[j]);
            const avx2_tw_t vw2a = avx2_tw(tw2[j]);
            const avx2_tw_t vw2b = avx2_tw(tw2[len + j]);
            for (half = 0U; half < 16U; half += 8U) {
                uint32_t *p0 = tile + (start + j) * 16U + half;
                uint32_t *p1 = tile + (start + len + j) * 16U + half;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U + half;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U + half;
                __m256i s0 = _mm256_loadu_si256((const __m256i *)p0);
                __m256i s1 = _mm256_loadu_si256((const __m256i *)p1);
                __m256i s2 = _mm256_loadu_si256((const __m256i *)p2);
                __m256i s3 = _mm256_loadu_si256((const __m256i *)p3);
                __m256i t1 = avx2_mont_tw_lazy(s1, vw1, v_q);
                __m256i t2 = avx2_mont_tw_lazy(s3, vw1, v_q);
                __m256i u0 = _mm256_add_epi32(s0, t1);
                __m256i u1 = _mm256_sub_epi32(s0, t1);
                __m256i t3 =
                    avx2_mont_tw_lazy(_mm256_add_epi32(s2, t2), vw2a, v_q);
                __m256i t4 =
                    avx2_mont_tw_lazy(_mm256_sub_epi32(s2, t2), vw2b, v_q);
                avx2_ntt_store_t(p0, _mm256_add_epi32(u0, t3), mode, v_q,
                                 tile, tx);
                avx2_ntt_store_t(p2, _mm256_sub_epi32(u0, t3), mode, v_q,
                                 tile, tx);
                avx2_ntt_store_t(p1, _mm256_add_epi32(u1, t4), mode, v_q,
                                 tile, tx);
                avx2_ntt_store_t(p3, _mm256_sub_epi32(u1, t4), mode, v_q,
                                 tile, tx);
            }
        }
    }
}

/*
 * Lazy AVX2 NTT (radix-4 passes and a final radix-2 stage) with twiddle
 * companions and Barrett reductions; canonical output equal to the
 * reference. For up to 2048 slots every value stays below 12q.
 */
static void fq_ntt_16_stages_avx2_lazy(uint32_t *tile, size_t n_slots,
                                       const uint32_t *twiddles_mont)
{
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    size_t len = 1U;
    size_t start, j, half;

    for (; 4U * len <= n_slots; len <<= 2U) {
        if (4U * len == n_slots) {
            avx2_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 1, NULL);
        } else {
            avx2_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 0, NULL);
        }
    }
    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            for (j = 0U; j < len; j++) {
                const avx2_tw_t vw = avx2_tw(tw[j]);
                for (half = 0U; half < 16U; half += 8U) {
                    uint32_t *p0 = tile + (start + j) * 16U + half;
                    uint32_t *p1 = tile + (start + len + j) * 16U + half;
                    __m256i u = _mm256_loadu_si256((const __m256i *)p0);
                    __m256i v = _mm256_loadu_si256((const __m256i *)p1);
                    if (j != 0U) {
                        v = avx2_mont_tw_lazy(v, vw, v_q);
                    }
                    avx2_ntt_store(p0, _mm256_add_epi32(u, v), 2, v_q);
                    avx2_ntt_store(p1, _mm256_sub_epi32(u, v), 2, v_q);
                }
            }
        }
    } else if (n_slots == 1U) {
        for (half = 0U; half < 16U; half += 8U) {
            avx2_ntt_store(
                tile + half,
                _mm256_loadu_si256((const __m256i *)(tile + half)), 2,
                v_q);
        }
    }
}

static int fq_ntt_avx2_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /* SIEVE_NTT_PLAIN=1 restores the shift-based Montgomery NTT. */
        const char *env = getenv("SIEVE_NTT_PLAIN");
        sel = (env != NULL && env[0] == '1') ? 0 : 1;
    }
    return sel;
}

int fq_ntt_16_stages_twist_avx2(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tx)
{
    size_t len = 1U;
    while (4U * len < n_slots) {
        len <<= 2U;
    }
    /*
     * Measured on Zen 5: the fused form is slower than the separate
     * passes on 8-lane vectors (per-row constants and lane masks in every
     * store), so it is used only with SIEVE_TWIST_FUSE_AVX2=1.
     */
    {
        static int fuse = -1;
        if (fuse < 0) {
            const char *env = getenv("SIEVE_TWIST_FUSE_AVX2");
            fuse = (env != NULL && env[0] == '1') ? 1 : 0;
        }
        if (!fuse) {
            return -1;
        }
    }
    if (fq_ntt_avx2_sel() == 0 || 4U * len != n_slots) {
        return -1;
    }
    for (len = 1U; 4U * len <= n_slots; len <<= 2U) {
        if (4U * len == n_slots) {
            avx2_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 2, tx);
        } else {
            avx2_ntt_r4_pass(tile, n_slots, len, twiddles_mont, 0, NULL);
        }
    }
    return 0;
}

void fq_ntt_16_stages_avx2(uint32_t *tile, size_t n_slots,
                           const uint32_t *twiddles_mont)
{
    int sel = fq_ntt_avx2_sel();
    if (sel == 0) {
        fq_ntt_16_stages_avx2_plain(tile, n_slots, twiddles_mont);
    } else {
        fq_ntt_16_stages_avx2_lazy(tile, n_slots, twiddles_mont);
    }
}

void fq_vec_pow_512_1023_avx2(uint32_t *r0_out, uint32_t *t0_out,
                              const uint32_t *v_in, size_t m)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_r2 = _mm256_set1_epi64x((int64_t)FQ_R2_MOD_Q);
    size_t j = 0;

    for (; j + 8U <= m; j += 8U) {
        __m256i vv = _mm256_loadu_si256((const __m256i *)(v_in + j));
        __m256i x1 = avx2_mont_mul_const(vv, v_r2, v_qinv, v_q);
        __m256i x2 = avx2_mont_mul_vec(x1, x1, v_qinv, v_q);
        __m256i x3 = avx2_mont_mul_vec(x2, x1, v_qinv, v_q);
        __m256i x6 = avx2_mont_mul_vec(x3, x3, v_qinv, v_q);
        __m256i x12 = avx2_mont_mul_vec(x6, x6, v_qinv, v_q);
        __m256i x15 = avx2_mont_mul_vec(x12, x3, v_qinv, v_q);
        __m256i x30 = avx2_mont_mul_vec(x15, x15, v_qinv, v_q);
        __m256i x60 = avx2_mont_mul_vec(x30, x30, v_qinv, v_q);
        __m256i x120 = avx2_mont_mul_vec(x60, x60, v_qinv, v_q);
        __m256i x240 = avx2_mont_mul_vec(x120, x120, v_qinv, v_q);
        __m256i x255 = avx2_mont_mul_vec(x240, x15, v_qinv, v_q);
        __m256i x510 = avx2_mont_mul_vec(x255, x255, v_qinv, v_q);
        __m256i x511 = avx2_mont_mul_vec(x510, x1, v_qinv, v_q);
        __m256i r0 = avx2_mont_mul_vec(x511, vv, v_qinv, v_q);
        __m256i t0 = avx2_mont_mul_vec(x511, r0, v_qinv, v_q);
        _mm256_storeu_si256((__m256i *)(r0_out + j), r0);
        _mm256_storeu_si256((__m256i *)(t0_out + j), t0);
    }
    if (j < m) {
        fq_vec_pow_512_1023_ref(r0_out + j, t0_out + j, v_in + j, m - j);
    }
}

void fq_ntt_16_scale_twist_avx2(uint32_t *coeffs_dst, size_t dst_stride,
                                uint32_t *twisted_br_out,
                                const uint32_t *intt_tile, size_t kappa,
                                size_t valid_w, uint32_t inv_kappa_mont,
                                const uint32_t *twist_mont,
                                const size_t *bitrev)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_invk = _mm256_set1_epi64x((int64_t)inv_kappa_mont);
    size_t u;

    if (coeffs_dst == NULL && valid_w == 16U) {
        for (u = 0U; u < kappa; u++) {
            const uint32_t *src = intt_tile + u * 16U;
            uint32_t *tdst = twisted_br_out + bitrev[u] * 16U;
            uint32_t comb_m = fq_montgomery_reduce_canon(
                (int64_t)inv_kappa_mont * (int64_t)twist_mont[u]);
            __m256i v_cm = _mm256_set1_epi64x((int64_t)comb_m);
            __m256i s0 = _mm256_loadu_si256((const __m256i *)(src + 0));
            __m256i s1 = _mm256_loadu_si256((const __m256i *)(src + 8));
            _mm256_storeu_si256(
                (__m256i *)(tdst + 0),
                avx2_mont_mul_const(s0, v_cm, v_qinv, v_q));
            _mm256_storeu_si256(
                (__m256i *)(tdst + 8),
                avx2_mont_mul_const(s1, v_cm, v_qinv, v_q));
        }
        return;
    }
    if (coeffs_dst != NULL && valid_w == 16U) {
        for (u = 0U; u < kappa; u++) {
            const uint32_t *src = intt_tile + u * 16U;
            uint32_t *cdst = coeffs_dst + u * dst_stride;
            uint32_t *tdst = twisted_br_out + bitrev[u] * 16U;
            __m256i v_tm = _mm256_set1_epi64x((int64_t)twist_mont[u]);
            __m256i s0 = _mm256_loadu_si256((const __m256i *)(src + 0));
            __m256i s1 = _mm256_loadu_si256((const __m256i *)(src + 8));
            __m256i c0 = avx2_mont_mul_const(s0, v_invk, v_qinv, v_q);
            __m256i c1 = avx2_mont_mul_const(s1, v_invk, v_qinv, v_q);
            _mm256_storeu_si256((__m256i *)(cdst + 0), c0);
            _mm256_storeu_si256((__m256i *)(cdst + 8), c1);
            _mm256_storeu_si256(
                (__m256i *)(tdst + 0),
                avx2_mont_mul_const(c0, v_tm, v_qinv, v_q));
            _mm256_storeu_si256(
                (__m256i *)(tdst + 8),
                avx2_mont_mul_const(c1, v_tm, v_qinv, v_q));
        }
    } else {
        fq_ntt_16_scale_twist_ref(coeffs_dst, dst_stride, twisted_br_out,
                                  intt_tile, kappa, valid_w,
                                  inv_kappa_mont, twist_mont, bitrev);
    }
}

void fq4_tile16_acc_fq_avx2(uint64_t *acc_buf, const uint32_t *const tx[4],
                            const uint32_t *ty, size_t num_u,
                            size_t valid_w)
{
    uint32_t mask_arr[16];
    __m256i m0, m1;
    size_t u, lane;

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    m0 = _mm256_loadu_si256((const __m256i *)(mask_arr + 0));
    m1 = _mm256_loadu_si256((const __m256i *)(mask_arr + 8));

    for (u = 0U; u < num_u; u++) {
        __m256i y0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(ty + u * 16U + 0)), m0);
        __m256i y1 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(ty + u * 16U + 8)), m1);
        __m256i y0o = _mm256_srli_epi64(y0, 32);
        __m256i y1o = _mm256_srli_epi64(y1, 32);
        size_t b;
        for (b = 0U; b < 4U; b++) {
            const uint32_t *xp = tx[b] + u * 16U;
            uint64_t *ac = acc_buf + (u * 4U + b) * 16U;
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xp + 0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 8));
            _mm256_storeu_si256(
                (__m256i *)(ac + 0),
                _mm256_add_epi64(
                    _mm256_loadu_si256((const __m256i *)(ac + 0)),
                    _mm256_mul_epu32(x0, y0)));
            _mm256_storeu_si256(
                (__m256i *)(ac + 4),
                _mm256_add_epi64(
                    _mm256_loadu_si256((const __m256i *)(ac + 4)),
                    _mm256_mul_epu32(_mm256_srli_epi64(x0, 32), y0o)));
            _mm256_storeu_si256(
                (__m256i *)(ac + 8),
                _mm256_add_epi64(
                    _mm256_loadu_si256((const __m256i *)(ac + 8)),
                    _mm256_mul_epu32(x1, y1)));
            _mm256_storeu_si256(
                (__m256i *)(ac + 12),
                _mm256_add_epi64(
                    _mm256_loadu_si256((const __m256i *)(ac + 12)),
                    _mm256_mul_epu32(_mm256_srli_epi64(x1, 32), y1o)));
        }
    }
}

void fq4_tile16_flush_avx2(uint32_t *local_c_flat, uint64_t *acc_buf,
                           size_t num_u)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i z0 = _mm256_setzero_si256();
    size_t idx;

    for (idx = 0U; idx < num_u * 4U; idx++) {
        uint64_t *ac = acc_buf + idx * 16U;
        uint32_t r0 = avx2_hsum_mont(
            _mm256_loadu_si256((const __m256i *)(ac + 0)),
            _mm256_loadu_si256((const __m256i *)(ac + 4)), v_qinv, v_q);
        uint32_t r1 = avx2_hsum_mont(
            _mm256_loadu_si256((const __m256i *)(ac + 8)),
            _mm256_loadu_si256((const __m256i *)(ac + 12)), v_qinv, v_q);
        local_c_flat[idx] = fq_add(local_c_flat[idx], fq_add(r0, r1));
        _mm256_storeu_si256((__m256i *)(ac + 0), z0);
        _mm256_storeu_si256((__m256i *)(ac + 4), z0);
        _mm256_storeu_si256((__m256i *)(ac + 8), z0);
        _mm256_storeu_si256((__m256i *)(ac + 12), z0);
    }
}

static inline __m256i avx2_hsum4_u64(__m256i t0, __m256i t1, __m256i t2,
                                     __m256i t3)
{
    __m256i u01 = _mm256_add_epi64(_mm256_unpacklo_epi64(t0, t1),
                                   _mm256_unpackhi_epi64(t0, t1));
    __m256i u23 = _mm256_add_epi64(_mm256_unpacklo_epi64(t2, t3),
                                   _mm256_unpackhi_epi64(t2, t3));
    return _mm256_add_epi64(_mm256_permute2x128_si256(u01, u23, 0x20),
                            _mm256_permute2x128_si256(u01, u23, 0x31));
}

void fq4_tile16_coset_acc_avx2(uint64_t *acc4, const uint32_t *const tx[4],
                               const uint32_t *ty, size_t num_u,
                               size_t valid_w)
{
    uint32_t mask_arr[16];
    __m256i m0, m1;
    size_t u, lane;

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    m0 = _mm256_loadu_si256((const __m256i *)(mask_arr + 0));
    m1 = _mm256_loadu_si256((const __m256i *)(mask_arr + 8));

    for (u = 0U; u < num_u; u++) {
        __m256i y0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(ty + u * 16U + 0)), m0);
        __m256i y1 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(ty + u * 16U + 8)), m1);
        __m256i y0o = _mm256_srli_epi64(y0, 32);
        __m256i y1o = _mm256_srli_epi64(y1, 32);
        __m256i t[4];
        size_t b;
        for (b = 0U; b < 4U; b++) {
            const uint32_t *xp = tx[b] + u * 16U;
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xp + 0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 8));
            __m256i s0 = _mm256_add_epi64(
                _mm256_mul_epu32(x0, y0),
                _mm256_mul_epu32(_mm256_srli_epi64(x0, 32), y0o));
            __m256i s1 = _mm256_add_epi64(
                _mm256_mul_epu32(x1, y1),
                _mm256_mul_epu32(_mm256_srli_epi64(x1, 32), y1o));
            t[b] = _mm256_add_epi64(s0, s1);
        }
        {
            uint64_t *ac = acc4 + 4U * u;
            __m256i sum4 = avx2_hsum4_u64(t[0], t[1], t[2], t[3]);
            _mm256_storeu_si256(
                (__m256i *)ac,
                _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac),
                                 sum4));
        }
    }
}

void fq4_tile16_acc4_flush_avx2(uint32_t *dst_flat, uint64_t *acc4,
                                size_t num_u)
{
    fq4_tile16_acc4_flush_ref(dst_flat, acc4, num_u);
}

void fq4_tile16_sub_scalar_acc_avx2(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_r2 = _mm256_set1_epi64x((int64_t)FQ_R2_MOD_Q);
    uint32_t mask_arr[16];
    __m256i m0, m1;
    size_t u, lane, rep, b;

    if (num_u == 0U || valid_w == 0U || num_reps == 0U) {
        return;
    }

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    m0 = _mm256_loadu_si256((const __m256i *)(mask_arr + 0));
    m1 = _mm256_loadu_si256((const __m256i *)(mask_arr + 8));

    for (u = 0U; u < num_u; u++) {
        const uint32_t *xp = x_tile + u * x_stride;
        const uint32_t *yp = y_tile + u * y_stride;
        __m256i x0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(xp + 0)), m0);
        __m256i y0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(yp + 0)), m0);
        __m256i ym0 = avx2_mont_mul_const(y0, v_r2, v_qinv, v_q);
        __m256i p0 = avx2_mont_reduce64(
            _mm256_mul_epu32(x0, ym0),
            _mm256_mul_epu32(_mm256_srli_epi64(x0, 32),
                             _mm256_srli_epi64(ym0, 32)),
            v_qinv, v_q);
        __m256i p0o = _mm256_srli_epi64(p0, 32);
        __m256i p1 = _mm256_setzero_si256(), p1o = _mm256_setzero_si256();

        if (valid_w > 8U) {
            __m256i x1 = _mm256_and_si256(
                _mm256_loadu_si256((const __m256i *)(xp + 8)), m1);
            __m256i y1 = _mm256_and_si256(
                _mm256_loadu_si256((const __m256i *)(yp + 8)), m1);
            __m256i ym1 = avx2_mont_mul_const(y1, v_r2, v_qinv, v_q);
            p1 = avx2_mont_reduce64(
                _mm256_mul_epu32(x1, ym1),
                _mm256_mul_epu32(_mm256_srli_epi64(x1, 32),
                                 _mm256_srli_epi64(ym1, 32)),
                v_qinv, v_q);
            p1o = _mm256_srli_epi64(p1, 32);
        }

        for (rep = 0U; rep < num_reps; rep++) {
            const uint32_t *rl = r_lanes_reps[rep];
            __m256i t[4];
            uint64_t *ac = acc4_reps[rep] + 4U * u;
            for (b = 0U; b < 4U; b++) {
                __m256i r0 = _mm256_loadu_si256(
                    (const __m256i *)(rl + b * 16U + 0));
                __m256i r1 = _mm256_loadu_si256(
                    (const __m256i *)(rl + b * 16U + 8));
                __m256i s0 = _mm256_add_epi64(
                    _mm256_mul_epu32(r0, p0),
                    _mm256_mul_epu32(_mm256_srli_epi64(r0, 32), p0o));
                __m256i s1 = _mm256_add_epi64(
                    _mm256_mul_epu32(r1, p1),
                    _mm256_mul_epu32(_mm256_srli_epi64(r1, 32), p1o));
                t[b] = _mm256_add_epi64(s0, s1);
            }
            _mm256_storeu_si256(
                (__m256i *)ac,
                _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)ac),
                                 avx2_hsum4_u64(t[0], t[1], t[2], t[3])));
        }
    }
}

void fq4_tile16_delin_br_avx2(uint32_t *twork_br[4],
                              const uint32_t *x_tile, size_t x_stride,
                              size_t full_rows, size_t valid_w,
                              const uint32_t r_lane_in[64],
                              const uint32_t step_rho[4],
                              const size_t *bitrev)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_r2 = _mm256_set1_epi64x((int64_t)FQ_R2_MOD_Q);
    uint32_t mask_arr[16];
    __m256i m0, m1;
    __m256i pm_lo[4], pm_hi[4];
    __m256i sm[7];
    size_t u, lane, b;

    if (full_rows == 0U || valid_w == 0U) {
        return;
    }

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    m0 = _mm256_loadu_si256((const __m256i *)(mask_arr + 0));
    m1 = _mm256_loadu_si256((const __m256i *)(mask_arr + 8));

    for (b = 0U; b < 4U; b++) {
        pm_lo[b] = avx2_mont_mul_const(
            _mm256_and_si256(
                _mm256_loadu_si256(
                    (const __m256i *)(r_lane_in + b * 16U + 0)),
                m0),
            v_r2, v_qinv, v_q);
        pm_hi[b] = avx2_mont_mul_const(
            _mm256_and_si256(
                _mm256_loadu_si256(
                    (const __m256i *)(r_lane_in + b * 16U + 8)),
                m1),
            v_r2, v_qinv, v_q);
    }

    sm[0] = _mm256_set1_epi64x((int64_t)fq_to_mont(step_rho[0]));
    sm[1] = _mm256_set1_epi64x((int64_t)fq_to_mont(step_rho[1]));
    sm[2] = _mm256_set1_epi64x((int64_t)fq_to_mont(step_rho[2]));
    sm[3] = _mm256_set1_epi64x((int64_t)fq_to_mont(step_rho[3]));
    sm[4] =
        _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(step_rho[1], 5U)));
    sm[5] =
        _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(step_rho[2], 5U)));
    sm[6] =
        _mm256_set1_epi64x((int64_t)fq_to_mont(fq_mul(step_rho[3], 5U)));

    for (u = 0U; u < full_rows; u++) {
        const uint32_t *xp = x_tile + u * x_stride;
        size_t dst_off = bitrev[u] * 16U;
        __m256i x0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(xp + 0)), m0);
        __m256i x0o = _mm256_srli_epi64(x0, 32);
        __m256i x1 =
            (valid_w > 8U)
                ? _mm256_and_si256(
                      _mm256_loadu_si256((const __m256i *)(xp + 8)), m1)
                : _mm256_setzero_si256();
        __m256i x1o = _mm256_srli_epi64(x1, 32);

        for (b = 0U; b < 4U; b++) {
            _mm256_storeu_si256(
                (__m256i *)(twork_br[b] + dst_off + 0),
                avx2_mont_reduce64(
                    _mm256_mul_epu32(pm_lo[b], x0),
                    _mm256_mul_epu32(_mm256_srli_epi64(pm_lo[b], 32), x0o),
                    v_qinv, v_q));
            _mm256_storeu_si256(
                (__m256i *)(twork_br[b] + dst_off + 8),
                avx2_mont_reduce64(
                    _mm256_mul_epu32(pm_hi[b], x1),
                    _mm256_mul_epu32(_mm256_srli_epi64(pm_hi[b], 32), x1o),
                    v_qinv, v_q));
        }

        if (u + 1U < full_rows) {
            avx2_fq4_step8(&pm_lo[0], &pm_lo[1], &pm_lo[2], &pm_lo[3], sm,
                           v_qinv, v_q);
            if (valid_w > 8U) {
                avx2_fq4_step8(&pm_hi[0], &pm_hi[1], &pm_hi[2], &pm_hi[3],
                               sm, v_qinv, v_q);
            }
        }
    }
}

void fq4_tile16_rowscale_br_avx2(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint8_t *row_uniform,
                                 const uint32_t *row_rpow4,
                                 const size_t *bitrev)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t mask_arr[16];
    __m256i m0, m1;
    size_t u, lane, b;

    if (num_rows == 0U || valid_w == 0U) {
        return;
    }

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    m0 = _mm256_loadu_si256((const __m256i *)(mask_arr + 0));
    m1 = _mm256_loadu_si256((const __m256i *)(mask_arr + 8));

    for (u = 0U; u < num_rows; u++) {
        const uint32_t *xp;
        size_t dst_off;
        __m256i x0, x1;
        if (!row_uniform[u]) {
            continue;
        }
        xp = x_tile + u * x_stride;
        dst_off = bitrev[u] * 16U;
        x0 = _mm256_and_si256(
            _mm256_loadu_si256((const __m256i *)(xp + 0)), m0);
        x1 = (valid_w > 8U)
                 ? _mm256_and_si256(
                       _mm256_loadu_si256((const __m256i *)(xp + 8)), m1)
                 : _mm256_setzero_si256();
        for (b = 0U; b < 4U; b++) {
            __m256i rmb = _mm256_set1_epi64x(
                (int64_t)fq_to_mont(row_rpow4[4U * u + b]));
            _mm256_storeu_si256((__m256i *)(twork_br[b] + dst_off + 0),
                                avx2_mont_mul_const(x0, rmb, v_qinv, v_q));
            _mm256_storeu_si256((__m256i *)(twork_br[b] + dst_off + 8),
                                avx2_mont_mul_const(x1, rmb, v_qinv, v_q));
        }
    }
}

void fq_tile16_fold_multi_avx2(uint32_t *const *outs, size_t out_offset,
                               const uint32_t *weights,
                               size_t weight_stride, size_t num_outs,
                               const uint32_t *tile, size_t tile_stride,
                               size_t num_rows, size_t valid_w)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    const __m256i v_r2 = _mm256_set1_epi64x((int64_t)FQ_R2_MOD_Q);
    size_t k0, c, u0, u, half;

    if (valid_w < 16U || num_rows == 0U || num_outs == 0U) {
        fq_tile16_fold_multi_ref(outs, out_offset, weights, weight_stride,
                                 num_outs, tile, tile_stride, num_rows,
                                 valid_w);
        return;
    }

    for (half = 0U; half < 16U; half += 8U) {
        for (k0 = 0U; k0 < num_outs; k0 += 4U) {
            size_t g = (num_outs - k0 < 4U) ? (num_outs - k0) : 4U;
            __m256i acc[4];
            for (c = 0U; c < g; c++) {
                acc[c] = _mm256_setzero_si256();
            }
            for (u0 = 0U; u0 < num_rows; u0 += FQ_LAZY_MAX_TERMS) {
                size_t u_end = u0 + FQ_LAZY_MAX_TERMS;
                __m256i e[4], o[4];
                if (u_end > num_rows) {
                    u_end = num_rows;
                }
                for (c = 0U; c < g; c++) {
                    e[c] = _mm256_setzero_si256();
                    o[c] = _mm256_setzero_si256();
                }
                for (u = u0; u < u_end; u++) {
                    __m256i vt = _mm256_loadu_si256(
                        (const __m256i *)(tile + u * tile_stride + half));
                    __m256i vto = _mm256_srli_epi64(vt, 32);
                    for (c = 0U; c < g; c++) {
                        __m256i vw = _mm256_set1_epi64x((
                            int64_t)weights[(k0 + c) * weight_stride + u]);
                        e[c] = _mm256_add_epi64(e[c],
                                                _mm256_mul_epu32(vt, vw));
                        o[c] = _mm256_add_epi64(o[c],
                                                _mm256_mul_epu32(vto, vw));
                    }
                }
                for (c = 0U; c < g; c++) {
                    __m256i red =
                        avx2_mont_reduce64(e[c], o[c], v_qinv, v_q);
                    __m256i canon =
                        avx2_mont_mul_const(red, v_r2, v_qinv, v_q);
                    acc[c] = avx2_caddq(
                        _mm256_sub_epi32(_mm256_add_epi32(acc[c], canon),
                                         v_q),
                        v_q);
                }
            }
            for (c = 0U; c < g; c++) {
                _mm256_storeu_si256(
                    (__m256i *)(outs[k0 + c] + out_offset + half), acc[c]);
            }
        }
    }
}

void fq4_tile16_tabscale_br_avx2(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint32_t *wtab,
                                 const size_t *bitrev)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t xbuf[16];
    size_t u, b, h;

    for (u = 0U; u < num_rows; u++) {
        const uint32_t *wr = wtab + 8U * u * 16U;
        const uint32_t *xp = x_tile + u * x_stride;
        size_t dst_off = bitrev[u] * 16U;
        if (valid_w < 16U) {
            memset(xbuf, 0, sizeof(xbuf));
            memcpy(xbuf, xp, valid_w * sizeof(uint32_t));
            xp = xbuf;
        }
        for (h = 0U; h < 16U; h += 8U) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(xp + h));
            for (b = 0U; b < 4U; b++) {
                __m256i w = _mm256_loadu_si256(
                    (const __m256i *)(wr + 16U * b + h));
                _mm256_storeu_si256((__m256i *)(twork_br[b] + dst_off + h),
                                    avx2_mont_mul_vec(vx, w, v_qinv, v_q));
            }
        }
    }
}

void fq4_vec_mulc_add_avx2(uint32_t *dst, const uint32_t *src, size_t m,
                           const uint32_t cmat[16])
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    __m256i ce[4], co[4];
    size_t i, k;

    for (i = 0U; i < 4U; i++) {
        uint32_t col[4] = {cmat[i], cmat[4U + i], cmat[8U + i],
                           cmat[12U + i]};
        ce[i] = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *)col));
        co[i] = _mm256_srli_epi64(ce[i], 32);
    }
    for (k = 0U; k + 2U <= m; k += 2U) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + 4U * k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + 4U * k));
        __m256i b0 = _mm256_shuffle_epi32(x, 0x00);
        __m256i b1 = _mm256_shuffle_epi32(x, 0x55);
        __m256i b2 = _mm256_shuffle_epi32(x, 0xAA);
        __m256i b3 = _mm256_shuffle_epi32(x, 0xFF);
        __m256i e = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epu32(b0, ce[0]),
                             _mm256_mul_epu32(b1, ce[1])),
            _mm256_add_epi64(_mm256_mul_epu32(b2, ce[2]),
                             _mm256_mul_epu32(b3, ce[3])));
        __m256i o = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epu32(b0, co[0]),
                             _mm256_mul_epu32(b1, co[1])),
            _mm256_add_epi64(_mm256_mul_epu32(b2, co[2]),
                             _mm256_mul_epu32(b3, co[3])));
        __m256i r = avx2_mont_reduce64(e, o, v_qinv, v_q);
        _mm256_storeu_si256((__m256i *)(dst + 4U * k),
                            avx2_add_mod(d, r, v_q));
    }
    if (k < m) {
        fq4_vec_mulc_add_ref(dst + 4U * k, src + 4U * k, m - k, cmat);
    }
}

#endif /* __x86_64__ */
