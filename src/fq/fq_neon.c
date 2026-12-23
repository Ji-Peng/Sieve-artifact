/*
 * AArch64 NEON implementation of F_q vector kernels (4 x 32-bit lanes).
 */

#include "fq.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#    include <arm_neon.h>
#    include <stdlib.h>
#    include <string.h>

static inline uint32x4_t neon_caddq(int32x4_t r, uint32x4_t v_q_u32)
{
    uint32x4_t mask = vcltzq_s32(r);
    return vaddq_u32(vreinterpretq_u32_s32(r), vandq_u32(mask, v_q_u32));
}

static inline uint32x4_t neon_mont_reduce64(uint64x2_t acc_lo,
                                            uint64x2_t acc_hi,
                                            int32x4_t v_qinv,
                                            int32x4_t v_q_s32,
                                            uint32x4_t v_q_u32)
{
    int64x2_t slo = vreinterpretq_s64_u64(acc_lo);
    int64x2_t shi = vreinterpretq_s64_u64(acc_hi);
    int32x4_t lo32 =
        vuzp1q_s32(vreinterpretq_s32_s64(slo), vreinterpretq_s32_s64(shi));
    int32x4_t t = vmulq_s32(lo32, v_qinv);
    int64x2_t r_lo =
        vmlsl_s32(slo, vget_low_s32(t), vget_low_s32(v_q_s32));
    int64x2_t r_hi = vmlsl_high_s32(shi, t, v_q_s32);
    int32x4_t r = vuzp2q_s32(vreinterpretq_s32_s64(r_lo),
                             vreinterpretq_s32_s64(r_hi));
    return neon_caddq(r, v_q_u32);
}

void fq_vec_add_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const uint32x4_t v_q = vdupq_n_u32(FQ_Q);
    size_t j = 0;

    for (; j + 4 <= m; j += 4) {
        uint32x4_t va = vld1q_u32(a + j);
        uint32x4_t vb = vld1q_u32(b + j);
        int32x4_t d =
            vreinterpretq_s32_u32(vsubq_u32(vaddq_u32(va, vb), v_q));
        vst1q_u32(out + j, neon_caddq(d, v_q));
    }
    for (; j < m; j++) {
        out[j] = fq_add(a[j], b[j]);
    }
}

void fq_vec_sub_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const uint32x4_t v_q = vdupq_n_u32(FQ_Q);
    size_t j = 0;

    for (; j + 4 <= m; j += 4) {
        uint32x4_t va = vld1q_u32(a + j);
        uint32x4_t vb = vld1q_u32(b + j);
        int32x4_t d = vreinterpretq_s32_u32(vsubq_u32(va, vb));
        vst1q_u32(out + j, neon_caddq(d, v_q));
    }
    for (; j < m; j++) {
        out[j] = fq_sub(a[j], b[j]);
    }
}

void fq_vec_mul_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m)
{
    const uint32x2_t v_mu2 = vdup_n_u32(8396807U);
    const uint32x2_t v_q2 = vdup_n_u32(FQ_Q);
    const uint32x4_t v_q = vdupq_n_u32(FQ_Q);
    size_t j = 0;

    for (; j + 4 <= m; j += 4) {
        uint32x4_t va = vld1q_u32(a + j);
        uint32x4_t vb = vld1q_u32(b + j);
        uint64x2_t p_lo = vmull_u32(vget_low_u32(va), vget_low_u32(vb));
        uint64x2_t p_hi = vmull_high_u32(va, vb);
        uint32x2_t xs_lo = vmovn_u64(vshrq_n_u64(p_lo, 21));
        uint32x2_t xs_hi = vmovn_u64(vshrq_n_u64(p_hi, 21));
        uint32x2_t qe_lo =
            vmovn_u64(vshrq_n_u64(vmull_u32(xs_lo, v_mu2), 25));
        uint32x2_t qe_hi =
            vmovn_u64(vshrq_n_u64(vmull_u32(xs_hi, v_mu2), 25));
        uint64x2_t r_lo = vmlsl_u32(p_lo, qe_lo, v_q2);
        uint64x2_t r_hi = vmlsl_u32(p_hi, qe_hi, v_q2);
        uint32x4_t r = vuzp1q_u32(vreinterpretq_u32_u64(r_lo),
                                  vreinterpretq_u32_u64(r_hi));
        int32x4_t d = vreinterpretq_s32_u32(vsubq_u32(r, v_q));
        vst1q_u32(out + j, neon_caddq(d, v_q));
    }
    for (; j < m; j++) {
        out[j] = fq_mul(a[j], b[j]);
    }
}

void fq_vec_axpy_neon(uint32_t *y, uint32_t a, const uint32_t *x, size_t m)
{
    uint32_t a_mont = fq_to_mont(a);
    const uint32x4_t v_am = vdupq_n_u32(a_mont);
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    size_t j = 0;

    for (; j + 4 <= m; j += 4) {
        uint32x4_t vx = vld1q_u32(x + j);
        uint32x4_t vy = vld1q_u32(y + j);
        uint64x2_t p_lo = vmull_u32(vget_low_u32(vx), vget_low_u32(v_am));
        uint64x2_t p_hi = vmull_high_u32(vx, v_am);
        uint32x4_t prod =
            neon_mont_reduce64(p_lo, p_hi, v_qinv, v_qs, v_qu);
        int32x4_t d =
            vreinterpretq_s32_u32(vsubq_u32(vaddq_u32(vy, prod), v_qu));
        vst1q_u32(y + j, neon_caddq(d, v_qu));
    }
    for (; j < m; j++) {
        uint32_t prod =
            fq_montgomery_reduce_canon((int64_t)a_mont * (int64_t)x[j]);
        y[j] = fq_add(y[j], prod);
    }
}

void fq_vec_lincomb_neon(uint32_t *out, const uint32_t *coeffs,
                         const uint32_t *const *vecs, size_t k, size_t m)
{
    uint32_t lam_mont[FQ_LAZY_MAX_TERMS];
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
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

        /* Register-blocked 16-element tile (8 uint64x2_t accumulators). */
        for (; j + 16 <= m; j += 16) {
            uint64x2_t lo0 = vdupq_n_u64(0);
            uint64x2_t hi0 = vdupq_n_u64(0);
            uint64x2_t lo1 = vdupq_n_u64(0);
            uint64x2_t hi1 = vdupq_n_u64(0);
            uint64x2_t lo2 = vdupq_n_u64(0);
            uint64x2_t hi2 = vdupq_n_u64(0);
            uint64x2_t lo3 = vdupq_n_u64(0);
            uint64x2_t hi3 = vdupq_n_u64(0);
            uint32x4_t r0, r1, r2, r3;

            for (i = 0; i < blk; i++) {
                const uint32_t *row = vecs[base + i] + j;
                uint32x4_t vl = vdupq_n_u32(lam_mont[i]);
                uint32x2_t vl_lo = vget_low_u32(vl);
                uint32x4_t s0 = vld1q_u32(row + 0);
                uint32x4_t s1 = vld1q_u32(row + 4);
                uint32x4_t s2 = vld1q_u32(row + 8);
                uint32x4_t s3 = vld1q_u32(row + 12);

                lo0 = vmlal_u32(lo0, vget_low_u32(s0), vl_lo);
                hi0 = vmlal_high_u32(hi0, s0, vl);
                lo1 = vmlal_u32(lo1, vget_low_u32(s1), vl_lo);
                hi1 = vmlal_high_u32(hi1, s1, vl);
                lo2 = vmlal_u32(lo2, vget_low_u32(s2), vl_lo);
                hi2 = vmlal_high_u32(hi2, s2, vl);
                lo3 = vmlal_u32(lo3, vget_low_u32(s3), vl_lo);
                hi3 = vmlal_high_u32(hi3, s3, vl);
            }

            r0 = neon_mont_reduce64(lo0, hi0, v_qinv, v_qs, v_qu);
            r1 = neon_mont_reduce64(lo1, hi1, v_qinv, v_qs, v_qu);
            r2 = neon_mont_reduce64(lo2, hi2, v_qinv, v_qs, v_qu);
            r3 = neon_mont_reduce64(lo3, hi3, v_qinv, v_qs, v_qu);

            if (base != 0) {
                r0 = neon_caddq(
                    vreinterpretq_s32_u32(vsubq_u32(
                        vaddq_u32(vld1q_u32(out + j + 0), r0), v_qu)),
                    v_qu);
                r1 = neon_caddq(
                    vreinterpretq_s32_u32(vsubq_u32(
                        vaddq_u32(vld1q_u32(out + j + 4), r1), v_qu)),
                    v_qu);
                r2 = neon_caddq(
                    vreinterpretq_s32_u32(vsubq_u32(
                        vaddq_u32(vld1q_u32(out + j + 8), r2), v_qu)),
                    v_qu);
                r3 = neon_caddq(
                    vreinterpretq_s32_u32(vsubq_u32(
                        vaddq_u32(vld1q_u32(out + j + 12), r3), v_qu)),
                    v_qu);
            }

            vst1q_u32(out + j + 0, r0);
            vst1q_u32(out + j + 4, r1);
            vst1q_u32(out + j + 8, r2);
            vst1q_u32(out + j + 12, r3);
        }

        for (; j + 4 <= m; j += 4) {
            uint64x2_t lo0 = vdupq_n_u64(0);
            uint64x2_t hi0 = vdupq_n_u64(0);
            uint32x4_t r0;

            for (i = 0; i < blk; i++) {
                uint32x4_t vl = vdupq_n_u32(lam_mont[i]);
                uint32x4_t s0 = vld1q_u32(vecs[base + i] + j);
                lo0 = vmlal_u32(lo0, vget_low_u32(s0), vget_low_u32(vl));
                hi0 = vmlal_high_u32(hi0, s0, vl);
            }
            r0 = neon_mont_reduce64(lo0, hi0, v_qinv, v_qs, v_qu);
            if (base != 0) {
                r0 = neon_caddq(
                    vreinterpretq_s32_u32(vsubq_u32(
                        vaddq_u32(vld1q_u32(out + j), r0), v_qu)),
                    v_qu);
            }
            vst1q_u32(out + j, r0);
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

uint32_t fq_vec_dot_neon(const uint32_t *a, const uint32_t *b, size_t m)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t total = 0U;
    size_t j = 0;

    while (j + 4 <= m) {
        size_t chunk_end = j + 4U * FQ_LAZY_MAX_TERMS;
        uint64x2_t acc_lo = vdupq_n_u64(0);
        uint64x2_t acc_hi = vdupq_n_u64(0);
        uint32x4_t red;
        uint32_t lanes[4];
        uint32_t sum4 = 0U;
        int lane;

        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 3U);
        }
        for (; j < chunk_end; j += 4) {
            uint32x4_t va = vld1q_u32(a + j);
            uint32x4_t vb = vld1q_u32(b + j);
            acc_lo = vmlal_u32(acc_lo, vget_low_u32(va), vget_low_u32(vb));
            acc_hi = vmlal_high_u32(acc_hi, va, vb);
        }
        red = neon_mont_reduce64(acc_lo, acc_hi, v_qinv, v_qs, v_qu);
        vst1q_u32(lanes, red);
        for (lane = 0; lane < 4; lane++) {
            sum4 = fq_add(sum4, lanes[lane]);
        }
        sum4 = fq_montgomery_reduce_canon((int64_t)sum4 *
                                          (int64_t)FQ_R2_MOD_Q);
        total = fq_add(total, sum4);
    }

    if (j < m) {
        total = fq_add(total, fq_vec_dot_ref(a + j, b + j, m - j));
    }
    return total;
}

/*
 * Modular addition and subtraction of a, b in [0, q) with an unsigned
 * minimum: of the two candidates x and x -/+ q (mod 2^32), exactly one
 * lies in [0, q) and the other is at least q, so the minimum is canonical.
 */
static inline uint32x4_t neon_add_mod(uint32x4_t va, uint32x4_t vb,
                                      uint32x4_t v_qu)
{
    uint32x4_t t = vaddq_u32(va, vb);
    return vminq_u32(t, vsubq_u32(t, v_qu));
}

static inline uint32x4_t neon_sub_mod(uint32x4_t va, uint32x4_t vb,
                                      uint32x4_t v_qu)
{
    uint32x4_t t = vsubq_u32(va, vb);
    return vminq_u32(t, vaddq_u32(t, v_qu));
}

static inline uint32x4_t neon_mont_mul_const(uint32x4_t va,
                                             uint32x4_t v_bm,
                                             int32x4_t v_qinv,
                                             int32x4_t v_qs,
                                             uint32x4_t v_qu)
{
    uint64x2_t lo = vmull_u32(vget_low_u32(va), vget_low_u32(v_bm));
    uint64x2_t hi = vmull_high_u32(va, v_bm);
    return neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);
}

/*
 * Montgomery product a * b * 2^{-32} mod q in [0, q) for a, b in [0, 2^31)
 * with a precomputed b' = b * q^{-1} mod 2^32 (signed doubling high-half
 * multiplies, four lanes per instruction). With t = a * b' mod 2^32,
 * a * b - t * q is divisible by 2^32, and the halving subtraction of the
 * doubled high halves returns (a * b - t * q) / 2^32 in (-q / 2, q)
 * exactly; the unsigned minimum of r and r + q maps it to [0, q).
 */
static inline uint32x4_t neon_mont_mul_pre(uint32x4_t va, int32x4_t v_b,
                                           int32x4_t v_bqinv,
                                           int32x4_t v_qs, uint32x4_t v_qu)
{
    int32x4_t sa = vreinterpretq_s32_u32(va);
    int32x4_t hi = vqdmulhq_s32(sa, v_b);
    int32x4_t lo = vqdmulhq_s32(vmulq_s32(sa, v_bqinv), v_qs);
    uint32x4_t r = vreinterpretq_u32_s32(vhsubq_s32(hi, lo));
    return vminq_u32(r, vaddq_u32(r, v_qu));
}

/* Broadcast a twiddle b in [0, q) together with b * q^{-1} mod 2^32. */
static inline void neon_tw_pre(uint32_t b, int32x4_t *v_b,
                               int32x4_t *v_bqinv)
{
    *v_b = vdupq_n_s32((int32_t)b);
    *v_bqinv = vdupq_n_s32((int32_t)(uint32_t)(b * (uint32_t)FQ_QINV));
}

static inline uint32x4_t neon_mont_mul_vec(uint32x4_t va, uint32x4_t vb,
                                           int32x4_t v_qinv,
                                           int32x4_t v_qs, uint32x4_t v_qu)
{
    uint64x2_t lo = vmull_u32(vget_low_u32(va), vget_low_u32(vb));
    uint64x2_t hi = vmull_high_u32(va, vb);
    return neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);
}

static inline uint32_t neon_hsum_mont(uint64x2_t lo, uint64x2_t hi,
                                      int32x4_t v_qinv, int32x4_t v_qs,
                                      uint32x4_t v_qu)
{
    uint32x4_t red = neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);
    uint32_t s = vaddvq_u32(red);
    return fq_montgomery_reduce_canon((int64_t)s * (int64_t)FQ_R2_MOD_Q);
}

static inline void fq4_scalar_mul_neon(uint32_t out[4],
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

static inline void neon_fq4_step4(uint32x4_t *p0, uint32x4_t *p1,
                                  uint32x4_t *p2, uint32x4_t *p3,
                                  const uint32x4_t sm[7], int32x4_t v_qinv,
                                  int32x4_t v_qs, uint32x4_t v_qu)
{
    uint32x4_t x0 = *p0, x1 = *p1, x2 = *p2, x3 = *p3;
    uint32x2_t x0l = vget_low_u32(x0), x1l = vget_low_u32(x1);
    uint32x2_t x2l = vget_low_u32(x2), x3l = vget_low_u32(x3);
    uint64x2_t lo, hi;

    lo = vmlal_u32(vmlal_u32(vmull_u32(x0l, vget_low_u32(sm[0])), x1l,
                             vget_low_u32(sm[6])),
                   x2l, vget_low_u32(sm[5]));
    lo = vmlal_u32(lo, x3l, vget_low_u32(sm[4]));
    hi = vmlal_high_u32(
        vmlal_high_u32(vmull_high_u32(x0, sm[0]), x1, sm[6]), x2, sm[5]);
    hi = vmlal_high_u32(hi, x3, sm[4]);
    *p0 = neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);

    lo = vmlal_u32(vmlal_u32(vmull_u32(x0l, vget_low_u32(sm[1])), x1l,
                             vget_low_u32(sm[0])),
                   x2l, vget_low_u32(sm[6]));
    lo = vmlal_u32(lo, x3l, vget_low_u32(sm[5]));
    hi = vmlal_high_u32(
        vmlal_high_u32(vmull_high_u32(x0, sm[1]), x1, sm[0]), x2, sm[6]);
    hi = vmlal_high_u32(hi, x3, sm[5]);
    *p1 = neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);

    lo = vmlal_u32(vmlal_u32(vmull_u32(x0l, vget_low_u32(sm[2])), x1l,
                             vget_low_u32(sm[1])),
                   x2l, vget_low_u32(sm[0]));
    lo = vmlal_u32(lo, x3l, vget_low_u32(sm[6]));
    hi = vmlal_high_u32(
        vmlal_high_u32(vmull_high_u32(x0, sm[2]), x1, sm[1]), x2, sm[0]);
    hi = vmlal_high_u32(hi, x3, sm[6]);
    *p2 = neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);

    lo = vmlal_u32(vmlal_u32(vmull_u32(x0l, vget_low_u32(sm[3])), x1l,
                             vget_low_u32(sm[2])),
                   x2l, vget_low_u32(sm[1]));
    lo = vmlal_u32(lo, x3l, vget_low_u32(sm[0]));
    hi = vmlal_high_u32(
        vmlal_high_u32(vmull_high_u32(x0, sm[3]), x1, sm[2]), x2, sm[1]);
    hi = vmlal_high_u32(hi, x3, sm[0]);
    *p3 = neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu);
}

void fq_vec_dot4_neon(uint32_t out[4], const uint32_t *const f_c[4],
                      const uint32_t *g_fq, size_t m)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    while (j + 4U <= m) {
        size_t chunk_end = j + 4U * FQ_LAZY_MAX_TERMS;
        uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
        uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
        uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
        uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 3U);
        }
        for (; j < chunk_end; j += 4U) {
            uint32x4_t vg = vld1q_u32(g_fq + j);
            uint32x2_t vgl = vget_low_u32(vg);
            uint32x4_t f0 = vld1q_u32(f_c[0] + j);
            uint32x4_t f1 = vld1q_u32(f_c[1] + j);
            uint32x4_t f2 = vld1q_u32(f_c[2] + j);
            uint32x4_t f3 = vld1q_u32(f_c[3] + j);
            l0 = vmlal_u32(l0, vget_low_u32(f0), vgl);
            h0 = vmlal_high_u32(h0, f0, vg);
            l1 = vmlal_u32(l1, vget_low_u32(f1), vgl);
            h1 = vmlal_high_u32(h1, f1, vg);
            l2 = vmlal_u32(l2, vget_low_u32(f2), vgl);
            h2 = vmlal_high_u32(h2, f2, vg);
            l3 = vmlal_u32(l3, vget_low_u32(f3), vgl);
            h3 = vmlal_high_u32(h3, f3, vg);
        }
        t0 = fq_add(t0, neon_hsum_mont(l0, h0, v_qinv, v_qs, v_qu));
        t1 = fq_add(t1, neon_hsum_mont(l1, h1, v_qinv, v_qs, v_qu));
        t2 = fq_add(t2, neon_hsum_mont(l2, h2, v_qinv, v_qs, v_qu));
        t3 = fq_add(t3, neon_hsum_mont(l3, h3, v_qinv, v_qs, v_qu));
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

void fq4_vec_dot_soa_neon(uint32_t out[4], const uint32_t *const f_c[4],
                          const uint32_t *const g_c[4], size_t m)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    while (j + 4U <= m) {
        size_t chunk_end = j + 4U * 16U;
        uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
        uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
        uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
        uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 3U);
        }
        for (; j < chunk_end; j += 4U) {
            uint32x4_t f0 = vld1q_u32(f_c[0] + j);
            uint32x4_t f1 = vld1q_u32(f_c[1] + j);
            uint32x4_t f2 = vld1q_u32(f_c[2] + j);
            uint32x4_t f3 = vld1q_u32(f_c[3] + j);
            uint32x4_t g0 = vld1q_u32(g_c[0] + j);
            uint32x4_t g1 = vld1q_u32(g_c[1] + j);
            uint32x4_t g2 = vld1q_u32(g_c[2] + j);
            uint32x4_t g3 = vld1q_u32(g_c[3] + j);
            uint32x4_t g1_5 = vaddq_u32(g1, vshlq_n_u32(g1, 2));
            uint32x4_t g2_5 = vaddq_u32(g2, vshlq_n_u32(g2, 2));
            uint32x4_t g3_5 = vaddq_u32(g3, vshlq_n_u32(g3, 2));

            uint32x2_t f0l = vget_low_u32(f0), f1l = vget_low_u32(f1);
            uint32x2_t f2l = vget_low_u32(f2), f3l = vget_low_u32(f3);
            uint32x2_t g0l = vget_low_u32(g0), g1l = vget_low_u32(g1);
            uint32x2_t g2l = vget_low_u32(g2), g3l = vget_low_u32(g3);
            uint32x2_t g1_5l = vget_low_u32(g1_5);
            uint32x2_t g2_5l = vget_low_u32(g2_5);
            uint32x2_t g3_5l = vget_low_u32(g3_5);

            l0 = vmlal_u32(
                vmlal_u32(vmlal_u32(vmlal_u32(l0, f0l, g0l), f1l, g3_5l),
                          f2l, g2_5l),
                f3l, g1_5l);
            h0 = vmlal_high_u32(
                vmlal_high_u32(
                    vmlal_high_u32(vmlal_high_u32(h0, f0, g0), f1, g3_5),
                    f2, g2_5),
                f3, g1_5);

            l1 = vmlal_u32(
                vmlal_u32(vmlal_u32(vmlal_u32(l1, f0l, g1l), f1l, g0l),
                          f2l, g3_5l),
                f3l, g2_5l);
            h1 = vmlal_high_u32(
                vmlal_high_u32(
                    vmlal_high_u32(vmlal_high_u32(h1, f0, g1), f1, g0), f2,
                    g3_5),
                f3, g2_5);

            l2 = vmlal_u32(
                vmlal_u32(vmlal_u32(vmlal_u32(l2, f0l, g2l), f1l, g1l),
                          f2l, g0l),
                f3l, g3_5l);
            h2 = vmlal_high_u32(
                vmlal_high_u32(
                    vmlal_high_u32(vmlal_high_u32(h2, f0, g2), f1, g1), f2,
                    g0),
                f3, g3_5);

            l3 = vmlal_u32(
                vmlal_u32(vmlal_u32(vmlal_u32(l3, f0l, g3l), f1l, g2l),
                          f2l, g1l),
                f3l, g0l);
            h3 = vmlal_high_u32(
                vmlal_high_u32(
                    vmlal_high_u32(vmlal_high_u32(h3, f0, g3), f1, g2), f2,
                    g1),
                f3, g0);
        }
        t0 = fq_add(t0, neon_hsum_mont(l0, h0, v_qinv, v_qs, v_qu));
        t1 = fq_add(t1, neon_hsum_mont(l1, h1, v_qinv, v_qs, v_qu));
        t2 = fq_add(t2, neon_hsum_mont(l2, h2, v_qinv, v_qs, v_qu));
        t3 = fq_add(t3, neon_hsum_mont(l3, h3, v_qinv, v_qs, v_qu));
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

static void neon_init_fq4_pow4(uint32x4_t *p0, uint32x4_t *p1,
                               uint32x4_t *p2, uint32x4_t *p3,
                               uint32x4_t sm4[7],
                               const uint32_t start_pow[4],
                               const uint32_t step_coin[4])
{
    uint32_t init_c[4][4];
    uint32_t cur[4] = {start_pow[0], start_pow[1], start_pow[2],
                       start_pow[3]};
    uint32_t s2[4], s4[4];
    int k;

    for (k = 0; k < 4; k++) {
        init_c[0][k] = cur[0];
        init_c[1][k] = cur[1];
        init_c[2][k] = cur[2];
        init_c[3][k] = cur[3];
        if (k < 3) {
            fq4_scalar_mul_neon(cur, cur, step_coin);
        }
    }
    *p0 = vld1q_u32(init_c[0]);
    *p1 = vld1q_u32(init_c[1]);
    *p2 = vld1q_u32(init_c[2]);
    *p3 = vld1q_u32(init_c[3]);

    fq4_scalar_mul_neon(s2, step_coin, step_coin);
    fq4_scalar_mul_neon(s4, s2, s2);

    sm4[0] = vdupq_n_u32(fq_to_mont(s4[0]));
    sm4[1] = vdupq_n_u32(fq_to_mont(s4[1]));
    sm4[2] = vdupq_n_u32(fq_to_mont(s4[2]));
    sm4[3] = vdupq_n_u32(fq_to_mont(s4[3]));
    sm4[4] = vdupq_n_u32(fq_to_mont(fq_mul(s4[1], 5U)));
    sm4[5] = vdupq_n_u32(fq_to_mont(fq_mul(s4[2], 5U)));
    sm4[6] = vdupq_n_u32(fq_to_mont(fq_mul(s4[3], 5U)));
}

void fq4_pow_dot_fq_neon(uint32_t out[4], const uint32_t start_pow[4],
                         const uint32_t step_coin[4], const uint32_t *vec,
                         size_t m, uint32_t next_pow_out[4])
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32x4_t p0, p1, p2, p3;
    uint32x4_t sm4[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 4U) {
        fq4_pow_dot_fq_ref(out, start_pow, step_coin, vec, m,
                           next_pow_out);
        return;
    }

    neon_init_fq4_pow4(&p0, &p1, &p2, &p3, sm4, start_pow, step_coin);

    while (j + 4U <= m) {
        size_t chunk_end = j + 4U * FQ_LAZY_MAX_TERMS;
        uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
        uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
        uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
        uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 3U);
        }
        for (; j < chunk_end; j += 4U) {
            uint32x4_t vv = vld1q_u32(vec + j);
            uint32x2_t vvl = vget_low_u32(vv);
            l0 = vmlal_u32(l0, vget_low_u32(p0), vvl);
            h0 = vmlal_high_u32(h0, p0, vv);
            l1 = vmlal_u32(l1, vget_low_u32(p1), vvl);
            h1 = vmlal_high_u32(h1, p1, vv);
            l2 = vmlal_u32(l2, vget_low_u32(p2), vvl);
            h2 = vmlal_high_u32(h2, p2, vv);
            l3 = vmlal_u32(l3, vget_low_u32(p3), vvl);
            h3 = vmlal_high_u32(h3, p3, vv);
            neon_fq4_step4(&p0, &p1, &p2, &p3, sm4, v_qinv, v_qs, v_qu);
        }
        t0 = fq_add(t0, neon_hsum_mont(l0, h0, v_qinv, v_qs, v_qu));
        t1 = fq_add(t1, neon_hsum_mont(l1, h1, v_qinv, v_qs, v_qu));
        t2 = fq_add(t2, neon_hsum_mont(l2, h2, v_qinv, v_qs, v_qu));
        t3 = fq_add(t3, neon_hsum_mont(l3, h3, v_qinv, v_qs, v_qu));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t cur_p[4] = {vgetq_lane_u32(p0, 0), vgetq_lane_u32(p1, 0),
                             vgetq_lane_u32(p2, 0), vgetq_lane_u32(p3, 0)};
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

void fq4_delin_scalars_neon(uint32_t *x_out[4], uint32_t z_out[4],
                            const uint32_t start_pow[4],
                            const uint32_t step_coin[4],
                            const uint32_t *x_in, const uint32_t *z_in,
                            size_t m, uint32_t next_pow_out[4])
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    const uint32x4_t v_r2 = vdupq_n_u32(FQ_R2_MOD_Q);
    uint32x4_t p0, p1, p2, p3;
    uint32x4_t sm4[7];
    uint32_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
    size_t j = 0;

    if (m < 4U) {
        fq4_delin_scalars_ref(x_out, z_out, start_pow, step_coin, x_in,
                              z_in, m, next_pow_out);
        return;
    }

    neon_init_fq4_pow4(&p0, &p1, &p2, &p3, sm4, start_pow, step_coin);

    while (j + 4U <= m) {
        size_t chunk_end = j + 4U * FQ_LAZY_MAX_TERMS;
        uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
        uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
        uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
        uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
        if (chunk_end > m) {
            chunk_end = m - ((m - j) & 3U);
        }
        for (; j < chunk_end; j += 4U) {
            uint32x4_t vx = vld1q_u32(x_in + j);
            uint32x4_t vz = vld1q_u32(z_in + j);
            uint32x2_t vzl = vget_low_u32(vz);
            uint32x4_t vxm =
                neon_mont_mul_const(vx, v_r2, v_qinv, v_qs, v_qu);

            vst1q_u32(x_out[0] + j,
                      neon_mont_mul_vec(p0, vxm, v_qinv, v_qs, v_qu));
            vst1q_u32(x_out[1] + j,
                      neon_mont_mul_vec(p1, vxm, v_qinv, v_qs, v_qu));
            vst1q_u32(x_out[2] + j,
                      neon_mont_mul_vec(p2, vxm, v_qinv, v_qs, v_qu));
            vst1q_u32(x_out[3] + j,
                      neon_mont_mul_vec(p3, vxm, v_qinv, v_qs, v_qu));

            l0 = vmlal_u32(l0, vget_low_u32(p0), vzl);
            h0 = vmlal_high_u32(h0, p0, vz);
            l1 = vmlal_u32(l1, vget_low_u32(p1), vzl);
            h1 = vmlal_high_u32(h1, p1, vz);
            l2 = vmlal_u32(l2, vget_low_u32(p2), vzl);
            h2 = vmlal_high_u32(h2, p2, vz);
            l3 = vmlal_u32(l3, vget_low_u32(p3), vzl);
            h3 = vmlal_high_u32(h3, p3, vz);

            neon_fq4_step4(&p0, &p1, &p2, &p3, sm4, v_qinv, v_qs, v_qu);
        }
        t0 = fq_add(t0, neon_hsum_mont(l0, h0, v_qinv, v_qs, v_qu));
        t1 = fq_add(t1, neon_hsum_mont(l1, h1, v_qinv, v_qs, v_qu));
        t2 = fq_add(t2, neon_hsum_mont(l2, h2, v_qinv, v_qs, v_qu));
        t3 = fq_add(t3, neon_hsum_mont(l3, h3, v_qinv, v_qs, v_qu));
    }

    if (j < m || next_pow_out != NULL) {
        uint32_t cur_p[4] = {vgetq_lane_u32(p0, 0), vgetq_lane_u32(p1, 0),
                             vgetq_lane_u32(p2, 0), vgetq_lane_u32(p3, 0)};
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

static void fq_ntt_16_stages_neon_plain(uint32_t *tile, size_t n_slots,
                                        const uint32_t *twiddles_mont)
{
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    size_t len = 1U;
    size_t start, j, qtr;

    for (; 4U * len <= n_slots; len <<= 2U) {
        size_t len2 = 2U * len;
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (len2 - 1U);
        int32x4_t vw2b0, vw2b0q;
        neon_tw_pre(tw2[len], &vw2b0, &vw2b0q);

        for (start = 0U; start < n_slots; start += 4U * len) {
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                uint32_t *p0 = tile + (start + 0U) * 16U + qtr;
                uint32_t *p1 = tile + (start + len) * 16U + qtr;
                uint32_t *p2 = tile + (start + 2U * len) * 16U + qtr;
                uint32_t *p3 = tile + (start + 3U * len) * 16U + qtr;
                uint32x4_t s0 = vld1q_u32(p0);
                uint32x4_t s1 = vld1q_u32(p1);
                uint32x4_t s2 = vld1q_u32(p2);
                uint32x4_t s3 = vld1q_u32(p3);
                uint32x4_t u0 = neon_add_mod(s0, s1, v_qu);
                uint32x4_t u1 = neon_sub_mod(s0, s1, v_qu);
                uint32x4_t u2 = neon_add_mod(s2, s3, v_qu);
                uint32x4_t u3 = neon_sub_mod(s2, s3, v_qu);
                uint32x4_t t4 =
                    neon_mont_mul_pre(u3, vw2b0, vw2b0q, v_qs, v_qu);
                vst1q_u32(p0, neon_add_mod(u0, u2, v_qu));
                vst1q_u32(p2, neon_sub_mod(u0, u2, v_qu));
                vst1q_u32(p1, neon_add_mod(u1, t4, v_qu));
                vst1q_u32(p3, neon_sub_mod(u1, t4, v_qu));
            }
            for (j = 1U; j < len; j++) {
                int32x4_t vw1, vw1q, vw2a, vw2aq, vw2b, vw2bq;
                neon_tw_pre(tw1[j], &vw1, &vw1q);
                neon_tw_pre(tw2[j], &vw2a, &vw2aq);
                neon_tw_pre(tw2[len + j], &vw2b, &vw2bq);
                for (qtr = 0U; qtr < 16U; qtr += 4U) {
                    uint32_t *p0 = tile + (start + j) * 16U + qtr;
                    uint32_t *p1 = tile + (start + len + j) * 16U + qtr;
                    uint32_t *p2 =
                        tile + (start + 2U * len + j) * 16U + qtr;
                    uint32_t *p3 =
                        tile + (start + 3U * len + j) * 16U + qtr;
                    uint32x4_t s0 = vld1q_u32(p0);
                    uint32x4_t s1 = vld1q_u32(p1);
                    uint32x4_t s2 = vld1q_u32(p2);
                    uint32x4_t s3 = vld1q_u32(p3);
                    uint32x4_t t1 =
                        neon_mont_mul_pre(s1, vw1, vw1q, v_qs, v_qu);
                    uint32x4_t t2 =
                        neon_mont_mul_pre(s3, vw1, vw1q, v_qs, v_qu);
                    uint32x4_t u0 = neon_add_mod(s0, t1, v_qu);
                    uint32x4_t u1 = neon_sub_mod(s0, t1, v_qu);
                    uint32x4_t u2 = neon_add_mod(s2, t2, v_qu);
                    uint32x4_t u3 = neon_sub_mod(s2, t2, v_qu);
                    uint32x4_t t3 =
                        neon_mont_mul_pre(u2, vw2a, vw2aq, v_qs, v_qu);
                    uint32x4_t t4 =
                        neon_mont_mul_pre(u3, vw2b, vw2bq, v_qs, v_qu);
                    vst1q_u32(p0, neon_add_mod(u0, t3, v_qu));
                    vst1q_u32(p2, neon_sub_mod(u0, t3, v_qu));
                    vst1q_u32(p1, neon_add_mod(u1, t4, v_qu));
                    vst1q_u32(p3, neon_sub_mod(u1, t4, v_qu));
                }
            }
        }
    }

    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                uint32_t *p0 = tile + start * 16U + qtr;
                uint32_t *p1 = tile + (start + len) * 16U + qtr;
                uint32x4_t u = vld1q_u32(p0);
                uint32x4_t v = vld1q_u32(p1);
                vst1q_u32(p0, neon_add_mod(u, v, v_qu));
                vst1q_u32(p1, neon_sub_mod(u, v, v_qu));
            }
            for (j = 1U; j < len; j++) {
                int32x4_t vw, vwq;
                neon_tw_pre(tw[j], &vw, &vwq);
                for (qtr = 0U; qtr < 16U; qtr += 4U) {
                    uint32_t *p0 = tile + (start + j) * 16U + qtr;
                    uint32_t *p1 = tile + (start + len + j) * 16U + qtr;
                    uint32x4_t u = vld1q_u32(p0);
                    uint32x4_t t = neon_mont_mul_pre(vld1q_u32(p1), vw,
                                                     vwq, v_qs, v_qu);
                    vst1q_u32(p0, neon_add_mod(u, t, v_qu));
                    vst1q_u32(p1, neon_sub_mod(u, t, v_qu));
                }
            }
        }
    }
}

/*
 * Lazy signed Montgomery product a * b * 2^{-32} for |a| < 2^30 and a
 * twiddle b in [0, q) with companion bq = b * q^{-1} mod 2^32: the same
 * exact halving-subtraction argument as neon_mont_mul_pre, without the
 * final correction; the result lies in (-q, q).
 */
static inline int32x4_t neon_mont_lazy(int32x4_t a, int32x4_t v_b,
                                       int32x4_t v_bq, int32x4_t v_qs)
{
    int32x4_t hi = vqdmulhq_s32(a, v_b);
    int32x4_t lo = vqdmulhq_s32(vmulq_s32(a, v_bq), v_qs);
    return vhsubq_s32(hi, lo);
}

/*
 * Barrett-style reduction of |x| < 2^31 to (-q, q) with shifts and adds
 * only (q = 2^23 - 2^13 + 1): t = round(x / 2^23), x - t * q.
 */
static inline int32x4_t neon_reduce_lazy(int32x4_t x)
{
    int32x4_t t = vrshrq_n_s32(x, 23);
    int32x4_t r = vsubq_s32(x, vshlq_n_s32(t, 23));
    return vsubq_s32(vaddq_s32(r, vshlq_n_s32(t, 13)), t);
}

/* Canonical [0, q) from (-q, q). */
static inline uint32x4_t neon_canon_lazy(int32x4_t r, uint32x4_t v_qu)
{
    uint32x4_t u = vreinterpretq_u32_s32(r);
    return vminq_u32(u, vaddq_u32(u, v_qu));
}

/*
 * Store of one butterfly output: kept lazy, reduced to (-q, q), or made
 * canonical, depending on the pass.
 */
static inline __attribute__((always_inline)) void neon_ntt_store(
    uint32_t *p, int32x4_t x, int mode, uint32x4_t v_qu)
{
    if (mode == 0) {
        vst1q_u32(p, vreinterpretq_u32_s32(x));
    } else if (mode == 1) {
        vst1q_u32(p, vreinterpretq_u32_s32(neon_reduce_lazy(x)));
    } else {
        vst1q_u32(p, neon_canon_lazy(neon_reduce_lazy(x), v_qu));
    }
}

/*
 * One lazy radix-4 pass (two stages) at distance len. last != 0: all
 * outputs canonical. Otherwise the j = 0 butterflies (the only ones that
 * add four unreduced inputs) are reduced to (-q, q) and the others stay
 * lazy, so a value grows by at most 2q per pass.
 */
/* Store with mode 3: twist the row and write it bit-reversed. */
static inline __attribute__((always_inline)) void neon_ntt_store_t(
    uint32_t *p, int32x4_t x, const int mode, uint32x4_t v_qu,
    const uint32_t *tile, const fq_ntt_twist_t *tx)
{
    if (mode == 3) {
        const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
        static const uint32_t iota[4] = {0U, 1U, 2U, 3U};
        size_t off = (size_t)(p - tile);
        size_t row = off / 16U, qtr = off % 16U;
        uint32x4_t keep = vcltq_u32(
            vaddq_u32(vld1q_u32(iota), vdupq_n_u32((uint32_t)qtr)),
            vdupq_n_u32((uint32_t)tx->valid_w));
        int32x4_t vb, vbq;
        uint32x4_t r;
        neon_tw_pre(tx->row_mont[row], &vb, &vbq);
        r = neon_canon_lazy(
            neon_mont_lazy(neon_reduce_lazy(x), vb, vbq, v_qs), v_qu);
        vst1q_u32(tx->dst_br + tx->bitrev[row] * 16U + qtr,
                  vandq_u32(r, keep));
        return;
    }
    neon_ntt_store(p, x, mode, v_qu);
}

static inline __attribute__((always_inline)) void neon_ntt_r4_pass(
    uint32_t *tile, size_t n_slots, size_t len, const uint32_t *tw1,
    const uint32_t *tw2, const int last, const fq_ntt_twist_t *tx)
{
    const int mode0 = (last == 2) ? 3 : (last ? 2 : 1);
    const int mode = (last == 2) ? 3 : (last ? 2 : 0);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    size_t start, j, qtr;
    int32x4_t vw2b0, vw2b0q;
    neon_tw_pre(tw2[len], &vw2b0, &vw2b0q);

    for (start = 0U; start < n_slots; start += 4U * len) {
        for (qtr = 0U; qtr < 16U; qtr += 4U) {
            uint32_t *p0 = tile + (start + 0U) * 16U + qtr;
            uint32_t *p1 = tile + (start + len) * 16U + qtr;
            uint32_t *p2 = tile + (start + 2U * len) * 16U + qtr;
            uint32_t *p3 = tile + (start + 3U * len) * 16U + qtr;
            int32x4_t s0 = vreinterpretq_s32_u32(vld1q_u32(p0));
            int32x4_t s1 = vreinterpretq_s32_u32(vld1q_u32(p1));
            int32x4_t s2 = vreinterpretq_s32_u32(vld1q_u32(p2));
            int32x4_t s3 = vreinterpretq_s32_u32(vld1q_u32(p3));
            int32x4_t u0 = vaddq_s32(s0, s1);
            int32x4_t u1 = vsubq_s32(s0, s1);
            int32x4_t u2 = vaddq_s32(s2, s3);
            int32x4_t t4 =
                neon_mont_lazy(vsubq_s32(s2, s3), vw2b0, vw2b0q, v_qs);
            neon_ntt_store_t(p0, vaddq_s32(u0, u2), mode0, v_qu, tile, tx);
            neon_ntt_store_t(p2, vsubq_s32(u0, u2), mode0, v_qu, tile, tx);
            neon_ntt_store_t(p1, vaddq_s32(u1, t4), mode0, v_qu, tile, tx);
            neon_ntt_store_t(p3, vsubq_s32(u1, t4), mode0, v_qu, tile, tx);
        }
        for (j = 1U; j < len; j++) {
            int32x4_t vw1, vw1q, vw2a, vw2aq, vw2b, vw2bq;
            neon_tw_pre(tw1[j], &vw1, &vw1q);
            neon_tw_pre(tw2[j], &vw2a, &vw2aq);
            neon_tw_pre(tw2[len + j], &vw2b, &vw2bq);
#    pragma GCC unroll 4
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                uint32_t *p0 = tile + (start + j) * 16U + qtr;
                uint32_t *p1 = tile + (start + len + j) * 16U + qtr;
                uint32_t *p2 = tile + (start + 2U * len + j) * 16U + qtr;
                uint32_t *p3 = tile + (start + 3U * len + j) * 16U + qtr;
                int32x4_t s0 = vreinterpretq_s32_u32(vld1q_u32(p0));
                int32x4_t s1 = vreinterpretq_s32_u32(vld1q_u32(p1));
                int32x4_t s2 = vreinterpretq_s32_u32(vld1q_u32(p2));
                int32x4_t s3 = vreinterpretq_s32_u32(vld1q_u32(p3));
                int32x4_t t1 = neon_mont_lazy(s1, vw1, vw1q, v_qs);
                int32x4_t t2 = neon_mont_lazy(s3, vw1, vw1q, v_qs);
                int32x4_t u0 = vaddq_s32(s0, t1);
                int32x4_t u1 = vsubq_s32(s0, t1);
                int32x4_t t3 =
                    neon_mont_lazy(vaddq_s32(s2, t2), vw2a, vw2aq, v_qs);
                int32x4_t t4 =
                    neon_mont_lazy(vsubq_s32(s2, t2), vw2b, vw2bq, v_qs);
                neon_ntt_store_t(p0, vaddq_s32(u0, t3), mode, v_qu, tile,
                                 tx);
                neon_ntt_store_t(p2, vsubq_s32(u0, t3), mode, v_qu, tile,
                                 tx);
                neon_ntt_store_t(p1, vaddq_s32(u1, t4), mode, v_qu, tile,
                                 tx);
                neon_ntt_store_t(p3, vsubq_s32(u1, t4), mode, v_qu, tile,
                                 tx);
            }
        }
    }
}

/*
 * Lazy radix-4 decimation-in-time NTT on 16-lane tiles. Values are signed
 * and unreduced between stages. Starting from |x| < q, a j >= 1 butterfly
 * output is s0 + t1 +/- t3 with |t1|, |t3| < q, and the j = 0 outputs are
 * reduced to (-q, q), so after p passes |x| < (2p + 1) q; for up to 2048
 * slots (5 radix-4 passes and one radix-2 stage) that is below 12q, far
 * inside the input range |a| < 2^30 of neon_mont_lazy. The last pass makes
 * every value canonical, so the output equals
 * fq_ntt_16_stages_neon_plain exactly.
 */
static void fq_ntt_16_stages_neon_lazy(uint32_t *tile, size_t n_slots,
                                       const uint32_t *twiddles_mont)
{
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    size_t len = 1U;
    size_t start, j, qtr;

    for (; 4U * len <= n_slots; len <<= 2U) {
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (2U * len - 1U);
        if (4U * len == n_slots) {
            neon_ntt_r4_pass(tile, n_slots, len, tw1, tw2, 1, NULL);
        } else {
            neon_ntt_r4_pass(tile, n_slots, len, tw1, tw2, 0, NULL);
        }
    }

    if (len < n_slots) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                uint32_t *p0 = tile + start * 16U + qtr;
                uint32_t *p1 = tile + (start + len) * 16U + qtr;
                int32x4_t u = vreinterpretq_s32_u32(vld1q_u32(p0));
                int32x4_t v = vreinterpretq_s32_u32(vld1q_u32(p1));
                neon_ntt_store(p0, vaddq_s32(u, v), 2, v_qu);
                neon_ntt_store(p1, vsubq_s32(u, v), 2, v_qu);
            }
            for (j = 1U; j < len; j++) {
                int32x4_t vw, vwq;
                neon_tw_pre(tw[j], &vw, &vwq);
                for (qtr = 0U; qtr < 16U; qtr += 4U) {
                    uint32_t *p0 = tile + (start + j) * 16U + qtr;
                    uint32_t *p1 = tile + (start + len + j) * 16U + qtr;
                    int32x4_t u = vreinterpretq_s32_u32(vld1q_u32(p0));
                    int32x4_t t = neon_mont_lazy(
                        vreinterpretq_s32_u32(vld1q_u32(p1)), vw, vwq,
                        v_qs);
                    neon_ntt_store(p0, vaddq_s32(u, t), 2, v_qu);
                    neon_ntt_store(p1, vsubq_s32(u, t), 2, v_qu);
                }
            }
        }
    }
}

static int fq_ntt_neon_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /* SIEVE_NTT_PLAIN=1 restores the per-stage reduced NTT. */
        const char *env = getenv("SIEVE_NTT_PLAIN");
        sel = (env != NULL && env[0] == '1') ? 0 : 1;
    }
    return sel;
}

int fq_ntt_16_stages_twist_neon(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tx)
{
    size_t len = 1U;
    while (4U * len < n_slots) {
        len <<= 2U;
    }
    if (fq_ntt_neon_sel() == 0 || 4U * len != n_slots) {
        return -1;
    }
    for (len = 1U; 4U * len <= n_slots; len <<= 2U) {
        const uint32_t *tw1 = twiddles_mont + (len - 1U);
        const uint32_t *tw2 = twiddles_mont + (2U * len - 1U);
        if (4U * len == n_slots) {
            neon_ntt_r4_pass(tile, n_slots, len, tw1, tw2, 2, tx);
        } else {
            neon_ntt_r4_pass(tile, n_slots, len, tw1, tw2, 0, NULL);
        }
    }
    return 0;
}

void fq_ntt_16_stages_neon(uint32_t *tile, size_t n_slots,
                           const uint32_t *twiddles_mont)
{
    int sel = fq_ntt_neon_sel();
    if (sel == 0) {
        fq_ntt_16_stages_neon_plain(tile, n_slots, twiddles_mont);
    } else {
        fq_ntt_16_stages_neon_lazy(tile, n_slots, twiddles_mont);
    }
}

void fq_vec_pow_512_1023_neon(uint32_t *r0_out, uint32_t *t0_out,
                              const uint32_t *v_in, size_t m)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    const uint32x4_t v_r2 = vdupq_n_u32(FQ_R2_MOD_Q);
    size_t j = 0;

    for (; j + 4U <= m; j += 4U) {
        uint32x4_t vv = vld1q_u32(v_in + j);
        uint32x4_t x1 = neon_mont_mul_const(vv, v_r2, v_qinv, v_qs, v_qu);
        uint32x4_t x2 = neon_mont_mul_vec(x1, x1, v_qinv, v_qs, v_qu);
        uint32x4_t x3 = neon_mont_mul_vec(x2, x1, v_qinv, v_qs, v_qu);
        uint32x4_t x6 = neon_mont_mul_vec(x3, x3, v_qinv, v_qs, v_qu);
        uint32x4_t x12 = neon_mont_mul_vec(x6, x6, v_qinv, v_qs, v_qu);
        uint32x4_t x15 = neon_mont_mul_vec(x12, x3, v_qinv, v_qs, v_qu);
        uint32x4_t x30 = neon_mont_mul_vec(x15, x15, v_qinv, v_qs, v_qu);
        uint32x4_t x60 = neon_mont_mul_vec(x30, x30, v_qinv, v_qs, v_qu);
        uint32x4_t x120 = neon_mont_mul_vec(x60, x60, v_qinv, v_qs, v_qu);
        uint32x4_t x240 =
            neon_mont_mul_vec(x120, x120, v_qinv, v_qs, v_qu);
        uint32x4_t x255 = neon_mont_mul_vec(x240, x15, v_qinv, v_qs, v_qu);
        uint32x4_t x510 =
            neon_mont_mul_vec(x255, x255, v_qinv, v_qs, v_qu);
        uint32x4_t x511 = neon_mont_mul_vec(x510, x1, v_qinv, v_qs, v_qu);
        uint32x4_t r0 = neon_mont_mul_vec(x511, vv, v_qinv, v_qs, v_qu);
        uint32x4_t t0 = neon_mont_mul_vec(x511, r0, v_qinv, v_qs, v_qu);
        vst1q_u32(r0_out + j, r0);
        vst1q_u32(t0_out + j, t0);
    }
    if (j < m) {
        fq_vec_pow_512_1023_ref(r0_out + j, t0_out + j, v_in + j, m - j);
    }
}

void fq_ntt_16_scale_twist_neon(uint32_t *coeffs_dst, size_t dst_stride,
                                uint32_t *twisted_br_out,
                                const uint32_t *intt_tile, size_t kappa,
                                size_t valid_w, uint32_t inv_kappa_mont,
                                const uint32_t *twist_mont,
                                const size_t *bitrev)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    const uint32x4_t v_invk = vdupq_n_u32(inv_kappa_mont);
    size_t u, qtr;

    if (coeffs_dst == NULL && valid_w == 16U) {
        for (u = 0U; u < kappa; u++) {
            const uint32_t *src = intt_tile + u * 16U;
            uint32_t *tdst = twisted_br_out + bitrev[u] * 16U;
            uint32_t comb_m = fq_montgomery_reduce_canon(
                (int64_t)inv_kappa_mont * (int64_t)twist_mont[u]);
            uint32x4_t v_cm = vdupq_n_u32(comb_m);
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                vst1q_u32(tdst + qtr,
                          neon_mont_mul_const(vld1q_u32(src + qtr), v_cm,
                                              v_qinv, v_qs, v_qu));
            }
        }
        return;
    }
    if (coeffs_dst != NULL && valid_w == 16U) {
        for (u = 0U; u < kappa; u++) {
            const uint32_t *src = intt_tile + u * 16U;
            uint32_t *cdst = coeffs_dst + u * dst_stride;
            uint32_t *tdst = twisted_br_out + bitrev[u] * 16U;
            uint32x4_t v_tm = vdupq_n_u32(twist_mont[u]);
            for (qtr = 0U; qtr < 16U; qtr += 4U) {
                uint32x4_t cv = neon_mont_mul_const(
                    vld1q_u32(src + qtr), v_invk, v_qinv, v_qs, v_qu);
                vst1q_u32(cdst + qtr, cv);
                vst1q_u32(tdst + qtr, neon_mont_mul_const(cv, v_tm, v_qinv,
                                                          v_qs, v_qu));
            }
        }
    } else {
        fq_ntt_16_scale_twist_ref(coeffs_dst, dst_stride, twisted_br_out,
                                  intt_tile, kappa, valid_w,
                                  inv_kappa_mont, twist_mont, bitrev);
    }
}

void fq4_tile16_acc_fq_neon(uint64_t *acc_buf, const uint32_t *const tx[4],
                            const uint32_t *ty, size_t num_u,
                            size_t valid_w)
{
    uint32_t mask_arr[16];
    uint32x4_t mq[4];
    size_t u, b, qtr, lane;

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    for (qtr = 0U; qtr < 4U; qtr++) {
        mq[qtr] = vld1q_u32(mask_arr + 4U * qtr);
    }

    for (u = 0U; u < num_u; u++) {
        uint32x4_t vy[4];
        for (qtr = 0U; qtr < 4U; qtr++) {
            vy[qtr] =
                vandq_u32(vld1q_u32(ty + u * 16U + 4U * qtr), mq[qtr]);
        }
        for (b = 0U; b < 4U; b++) {
            const uint32_t *xp = tx[b] + u * 16U;
            uint64_t *ac = acc_buf + (u * 4U + b) * 16U;
            for (qtr = 0U; qtr < 4U; qtr++) {
                uint32x4_t vx = vld1q_u32(xp + 4U * qtr);
                uint64x2_t lo = vld1q_u64(ac + 4U * qtr + 0U);
                uint64x2_t hi = vld1q_u64(ac + 4U * qtr + 2U);
                lo =
                    vmlal_u32(lo, vget_low_u32(vx), vget_low_u32(vy[qtr]));
                hi = vmlal_high_u32(hi, vx, vy[qtr]);
                vst1q_u64(ac + 4U * qtr + 0U, lo);
                vst1q_u64(ac + 4U * qtr + 2U, hi);
            }
        }
    }
}

void fq4_tile16_flush_neon(uint32_t *local_c_flat, uint64_t *acc_buf,
                           size_t num_u)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    const uint64x2_t z0 = vdupq_n_u64(0);
    size_t idx, qtr;

    for (idx = 0U; idx < num_u * 4U; idx++) {
        uint64_t *ac = acc_buf + idx * 16U;
        uint32_t s = 0U;
        for (qtr = 0U; qtr < 4U; qtr++) {
            uint64x2_t lo = vld1q_u64(ac + 4U * qtr + 0U);
            uint64x2_t hi = vld1q_u64(ac + 4U * qtr + 2U);
            s +=
                vaddvq_u32(neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu));
            vst1q_u64(ac + 4U * qtr + 0U, z0);
            vst1q_u64(ac + 4U * qtr + 2U, z0);
        }
        s = fq_montgomery_reduce_canon((int64_t)s * (int64_t)FQ_R2_MOD_Q);
        local_c_flat[idx] = fq_add(local_c_flat[idx], s);
    }
}

void fq4_tile16_coset_acc_neon(uint64_t *acc4, const uint32_t *const tx[4],
                               const uint32_t *ty, size_t num_u,
                               size_t valid_w)
{
    uint32_t mask_arr[16];
    uint32x4_t mq[4];
    size_t u, b, qtr, lane;

    for (lane = 0U; lane < 16U; lane++) {
        mask_arr[lane] = (lane < valid_w) ? 0xFFFFFFFFU : 0U;
    }
    for (qtr = 0U; qtr < 4U; qtr++) {
        mq[qtr] = vld1q_u32(mask_arr + 4U * qtr);
    }

    for (u = 0U; u < num_u; u++) {
        uint32x4_t vy[4];
        for (qtr = 0U; qtr < 4U; qtr++) {
            vy[qtr] =
                vandq_u32(vld1q_u32(ty + u * 16U + 4U * qtr), mq[qtr]);
        }
        for (b = 0U; b < 4U; b++) {
            const uint32_t *xp = tx[b] + u * 16U;
            uint64x2_t sum2 = vdupq_n_u64(0);
            for (qtr = 0U; qtr < 4U; qtr++) {
                uint32x4_t vx = vld1q_u32(xp + 4U * qtr);
                sum2 = vmlal_u32(sum2, vget_low_u32(vx),
                                 vget_low_u32(vy[qtr]));
                sum2 = vmlal_high_u32(sum2, vx, vy[qtr]);
            }
            acc4[4U * u + b] += vaddvq_u64(sum2);
        }
    }
}

void fq4_tile16_acc4_flush_neon(uint32_t *dst_flat, uint64_t *acc4,
                                size_t num_u)
{
    fq4_tile16_acc4_flush_ref(dst_flat, acc4, num_u);
}

void fq4_tile16_sub_scalar_acc_neon(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w)
{
    fq4_tile16_sub_scalar_acc_ref(acc4_reps, r_lanes_reps, num_reps,
                                  x_tile, x_stride, y_tile, y_stride,
                                  num_u, valid_w);
}

void fq4_tile16_delin_br_neon(uint32_t *twork_br[4],
                              const uint32_t *x_tile, size_t x_stride,
                              size_t full_rows, size_t valid_w,
                              const uint32_t r_lane_in[64],
                              const uint32_t step_rho[4],
                              const size_t *bitrev)
{
    fq4_tile16_delin_br_ref(twork_br, x_tile, x_stride, full_rows, valid_w,
                            r_lane_in, step_rho, bitrev);
}

void fq4_tile16_rowscale_br_neon(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint8_t *row_uniform,
                                 const uint32_t *row_rpow4,
                                 const size_t *bitrev)
{
    fq4_tile16_rowscale_br_ref(twork_br, x_tile, x_stride, num_rows,
                               valid_w, row_uniform, row_rpow4, bitrev);
}

void fq_tile16_fold_multi_neon(uint32_t *const *outs, size_t out_offset,
                               const uint32_t *weights,
                               size_t weight_stride, size_t num_outs,
                               const uint32_t *tile, size_t tile_stride,
                               size_t num_rows, size_t valid_w)
{
    fq_tile16_fold_multi_ref(outs, out_offset, weights, weight_stride,
                             num_outs, tile, tile_stride, num_rows,
                             valid_w);
}

void fq4_tile16_tabscale_br_neon(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint32_t *wtab,
                                 const size_t *bitrev)
{
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t xbuf[16];
    size_t u, b, qtr;

    for (u = 0U; u < num_rows; u++) {
        const uint32_t *wr = wtab + 8U * u * 16U;
        const uint32_t *xp = x_tile + u * x_stride;
        size_t dst_off = bitrev[u] * 16U;
        if (valid_w < 16U) {
            memset(xbuf, 0, sizeof(xbuf));
            memcpy(xbuf, xp, valid_w * sizeof(uint32_t));
            xp = xbuf;
        }
        for (qtr = 0U; qtr < 16U; qtr += 4U) {
            uint32x4_t vx = vld1q_u32(xp + qtr);
            for (b = 0U; b < 4U; b++) {
                int32x4_t w =
                    vreinterpretq_s32_u32(vld1q_u32(wr + 16U * b + qtr));
                int32x4_t wq = vreinterpretq_s32_u32(
                    vld1q_u32(wr + 16U * (4U + b) + qtr));
                vst1q_u32(twork_br[b] + dst_off + qtr,
                          neon_mont_mul_pre(vx, w, wq, v_qs, v_qu));
            }
        }
    }
}

void fq4_vec_mulc_add_neon(uint32_t *dst, const uint32_t *src, size_t m,
                           const uint32_t cmat[16])
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32x4_t col[4];
    size_t i, k;

    for (i = 0U; i < 4U; i++) {
        uint32_t c4[4] = {cmat[i], cmat[4U + i], cmat[8U + i],
                          cmat[12U + i]};
        col[i] = vld1q_u32(c4);
    }
    for (k = 0U; k < m; k++) {
        uint32x4_t x = vld1q_u32(src + 4U * k);
        uint64x2_t lo = vmull_laneq_u32(vget_low_u32(col[0]), x, 0);
        uint64x2_t hi = vmull_high_laneq_u32(col[0], x, 0);
        lo = vmlal_laneq_u32(lo, vget_low_u32(col[1]), x, 1);
        hi = vmlal_high_laneq_u32(hi, col[1], x, 1);
        lo = vmlal_laneq_u32(lo, vget_low_u32(col[2]), x, 2);
        hi = vmlal_high_laneq_u32(hi, col[2], x, 2);
        lo = vmlal_laneq_u32(lo, vget_low_u32(col[3]), x, 3);
        hi = vmlal_high_laneq_u32(hi, col[3], x, 3);
        vst1q_u32(
            dst + 4U * k,
            neon_add_mod(vld1q_u32(dst + 4U * k),
                         neon_mont_reduce64(lo, hi, v_qinv, v_qs, v_qu),
                         v_qu));
    }
}

#endif /* __aarch64__ */
