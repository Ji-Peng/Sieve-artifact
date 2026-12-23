/*
 * AArch64 NEON implementation of base-delta w1 share packing/unpacking and
 * 23-bit F_q byte serialization.
 */

#include "pack.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#    include <arm_neon.h>
#    include <string.h>

static inline uint32x4_t pack_neon_barrett64(uint64x2_t p_lo,
                                             uint64x2_t p_hi,
                                             uint32x2_t v_mu2,
                                             uint32x2_t v_q2,
                                             uint32x4_t v_q)
{
    uint32x2_t xs_lo = vmovn_u64(vshrq_n_u64(p_lo, 21));
    uint32x2_t xs_hi = vmovn_u64(vshrq_n_u64(p_hi, 21));
    uint32x2_t qe_lo = vmovn_u64(vshrq_n_u64(vmull_u32(xs_lo, v_mu2), 25));
    uint32x2_t qe_hi = vmovn_u64(vshrq_n_u64(vmull_u32(xs_hi, v_mu2), 25));
    uint64x2_t r_lo = vmlsl_u32(p_lo, qe_lo, v_q2);
    uint64x2_t r_hi = vmlsl_u32(p_hi, qe_hi, v_q2);
    uint32x4_t r = vuzp1q_u32(vreinterpretq_u32_u64(r_lo),
                              vreinterpretq_u32_u64(r_hi));
    int32x4_t d = vreinterpretq_s32_u32(vsubq_u32(r, v_q));
    uint32x4_t mask = vcltzq_s32(d);
    return vaddq_u32(vreinterpretq_u32_s32(d), vandq_u32(mask, v_q));
}

int pack_w1_shares_neon(uint32_t *out, const uint32_t *w1_shares,
                        size_t n_coeffs, uint32_t delta)
{
    const uint32x2_t v_mu2 = vdup_n_u32(8396807U);
    const uint32x2_t v_q2 = vdup_n_u32(FQ_Q);
    const uint32x4_t v_q = vdupq_n_u32(FQ_Q);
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
        /* Deinterleave 16 shares via vld4q_u32 into 4 digit lanes
         * directly. */
        const uint32x2_t c44 = vdup_n_u32(44U);
        const uint32x2_t c1936 = vdup_n_u32(1936U);
        const uint32x2_t c85184 = vdup_n_u32(85184U);
        const uint32x4_t c44q = vdupq_n_u32(44U);
        const uint32x4_t c1936q = vdupq_n_u32(1936U);
        const uint32x4_t c85184q = vdupq_n_u32(85184U);

        for (; idx + 16 <= n_coeffs; idx += 16, g += 4) {
            uint32x4x4_t d = vld4q_u32(w1_shares + idx);
            uint64x2_t p_lo = vmovl_u32(vget_low_u32(d.val[0]));
            uint64x2_t p_hi = vmovl_high_u32(d.val[0]);
            p_lo = vmlal_u32(p_lo, vget_low_u32(d.val[1]), c44);
            p_hi = vmlal_high_u32(p_hi, d.val[1], c44q);
            p_lo = vmlal_u32(p_lo, vget_low_u32(d.val[2]), c1936);
            p_hi = vmlal_high_u32(p_hi, d.val[2], c1936q);
            p_lo = vmlal_u32(p_lo, vget_low_u32(d.val[3]), c85184);
            p_hi = vmlal_high_u32(p_hi, d.val[3], c85184q);
            vst1q_u32(out + g,
                      pack_neon_barrett64(p_lo, p_hi, v_mu2, v_q2, v_q));
        }
    } else {
        uint64_t sums[4];
        for (; idx + 20 <= n_coeffs; idx += 20, g += 4) {
            int k;
            uint64x2_t p_lo, p_hi;
            for (k = 0; k < 4; k++) {
                const uint32_t *p = w1_shares + idx + (size_t)(5 * k);
                sums[k] = (uint64_t)p[0] + ((uint64_t)p[1] << 4) +
                          ((uint64_t)p[2] << 8) + ((uint64_t)p[3] << 12) +
                          ((uint64_t)p[4] << 16);
            }
            p_lo = vld1q_u64(sums + 0);
            p_hi = vld1q_u64(sums + 2);
            vst1q_u32(out + g,
                      pack_neon_barrett64(p_lo, p_hi, v_mu2, v_q2, v_q));
        }
    }

    if (idx < n_coeffs) {
        return pack_w1_shares_ref(out + g, w1_shares + idx, n_coeffs - idx,
                                  delta);
    }
    return 0;
}

int unpack_w1_neon(uint32_t *w1_out, const uint32_t *packed,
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
        const uint32x4_t v_lim = vdupq_n_u32(44U * 44U * 44U * 44U);
        const uint32x2_t v_m1936_lo = vdup_n_u32(4436950U);
        const uint32x4_t v_m1936 = vdupq_n_u32(4436950U);
        const uint32x4_t v_1936 = vdupq_n_u32(1936U);
        const uint32x4_t v_m44 = vdupq_n_u32(5958U);
        const uint32x4_t v_44 = vdupq_n_u32(44U);

        for (; idx + 16 <= n_coeffs; idx += 16, g += 4) {
            uint32x4_t vp = vld1q_u32(packed + g);
            uint64x2_t hi_lo, hi_hi;
            uint32x4_t hi, lo;
            uint32x4x4_t d;

            if (vmaxvq_u32(vcgeq_u32(vp, v_lim)) != 0U) {
                return -1;
            }
            hi_lo =
                vshrq_n_u64(vmull_u32(vget_low_u32(vp), v_m1936_lo), 33);
            hi_hi = vshrq_n_u64(vmull_high_u32(vp, v_m1936), 33);
            hi = vcombine_u32(vmovn_u64(hi_lo), vmovn_u64(hi_hi));
            lo = vmlsq_u32(vp, hi, v_1936);

            d.val[1] = vshrq_n_u32(vmulq_u32(lo, v_m44), 18);
            d.val[0] = vmlsq_u32(lo, d.val[1], v_44);
            d.val[3] = vshrq_n_u32(vmulq_u32(hi, v_m44), 18);
            d.val[2] = vmlsq_u32(hi, d.val[3], v_44);
            vst4q_u32(w1_out + idx, d);
        }
    } else {
        static const uint8_t t0_b[16] = {0, 1, 2, 3, 0, 1, 2, 3,
                                         0, 1, 2, 3, 0, 1, 2, 3};
        static const uint8_t t1_b[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                         4, 5, 6, 7, 4, 5, 6, 7};
        static const uint8_t t2_b[16] = {4, 5, 6,  7,  4, 5, 6,  7,
                                         8, 9, 10, 11, 8, 9, 10, 11};
        static const uint8_t t3_b[16] = {8, 9, 10, 11, 8,  9,  10, 11,
                                         8, 9, 10, 11, 12, 13, 14, 15};
        static const uint8_t t4_b[16] = {12, 13, 14, 15, 12, 13, 14, 15,
                                         12, 13, 14, 15, 12, 13, 14, 15};
        static const int32_t s0_b[4] = {0, -4, -8, -12};
        static const int32_t s1_b[4] = {-16, 0, -4, -8};
        static const int32_t s2_b[4] = {-12, -16, 0, -4};
        static const int32_t s3_b[4] = {-8, -12, -16, 0};
        static const int32_t s4_b[4] = {-4, -8, -12, -16};

        const uint32x4_t v_lim = vdupq_n_u32(1U << 20);
        const uint32x4_t v_mask4 = vdupq_n_u32(0xFU);
        const uint8x16_t t0 = vld1q_u8(t0_b), t1 = vld1q_u8(t1_b);
        const uint8x16_t t2 = vld1q_u8(t2_b), t3 = vld1q_u8(t3_b);
        const uint8x16_t t4 = vld1q_u8(t4_b);
        const int32x4_t s0 = vld1q_s32(s0_b), s1 = vld1q_s32(s1_b);
        const int32x4_t s2 = vld1q_s32(s2_b), s3 = vld1q_s32(s3_b);
        const int32x4_t s4 = vld1q_s32(s4_b);

        for (; idx + 20 <= n_coeffs; idx += 20, g += 4) {
            uint32x4_t vp = vld1q_u32(packed + g);
            uint8x16_t vb = vreinterpretq_u8_u32(vp);
            if (vmaxvq_u32(vcgeq_u32(vp, v_lim)) != 0U) {
                return -1;
            }
            vst1q_u32(
                w1_out + idx + 0,
                vandq_u32(
                    vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vb, t0)),
                              s0),
                    v_mask4));
            vst1q_u32(
                w1_out + idx + 4,
                vandq_u32(
                    vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vb, t1)),
                              s1),
                    v_mask4));
            vst1q_u32(
                w1_out + idx + 8,
                vandq_u32(
                    vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vb, t2)),
                              s2),
                    v_mask4));
            vst1q_u32(
                w1_out + idx + 12,
                vandq_u32(
                    vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vb, t3)),
                              s3),
                    v_mask4));
            vst1q_u32(
                w1_out + idx + 16,
                vandq_u32(
                    vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vb, t4)),
                              s4),
                    v_mask4));
        }
    }

    if (idx < n_coeffs) {
        return unpack_w1_ref(w1_out + idx, packed + g, n_coeffs - idx,
                             delta);
    }
    return 0;
}

void pack_fq_23_neon(uint8_t *out, const uint32_t *in, size_t m)
{
    const uint32x4_t v_mask23 = vdupq_n_u32(0x7FFFFFU);
    const int64x2_t rsh01 = {0, -18};
    const int64x2_t lsh12 = {46, 28};
    size_t i = 0;
    size_t pos = 0;

    for (; i + 8 <= m; i += 8, pos += 23) {
        uint32x4_t v_lo = vandq_u32(vld1q_u32(in + i + 0), v_mask23);
        uint32x4_t v_hi = vandq_u32(vld1q_u32(in + i + 4), v_mask23);
        uint32x4_t ev = vuzp1q_u32(v_lo, v_hi);
        uint32x4_t od = vuzp2q_u32(v_lo, v_hi);
        uint64x2_t p01 =
            vorrq_u64(vmovl_u32(vget_low_u32(ev)),
                      vshlq_n_u64(vmovl_u32(vget_low_u32(od)), 23));
        uint64x2_t p23 = vorrq_u64(vmovl_high_u32(ev),
                                   vshlq_n_u64(vmovl_high_u32(od), 23));
        uint64x2_t p12 = vextq_u64(p01, p23, 1);
        uint64x2_t w01 =
            vorrq_u64(vshlq_u64(p01, rsh01), vshlq_u64(p12, lsh12));
        uint64_t w2 = (vgetq_lane_u64(p23, 0) >> 36) |
                      (vgetq_lane_u64(p23, 1) << 10);

        vst1q_u8(out + pos, vreinterpretq_u8_u64(w01));
        if (i + 16 <= m) {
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

int unpack_fq_23_neon(uint32_t *out, const uint8_t *in, size_t m)
{
    static const uint8_t tbl_lo_bytes[16] = {0, 1, 2, 0x80, 2, 3, 4,  5,
                                             5, 6, 7, 8,    8, 9, 10, 11};
    static const uint8_t tbl_hi_bytes[16] = {
        4, 5, 6, 7, 7, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, 0x80};
    static const int32_t neg_sh_lo[4] = {0, -7, -6, -5};
    static const int32_t neg_sh_hi[4] = {-4, -3, -2, -1};

    const uint8x16_t tbl_lo = vld1q_u8(tbl_lo_bytes);
    const uint8x16_t tbl_hi = vld1q_u8(tbl_hi_bytes);
    const int32x4_t sh_lo = vld1q_s32(neg_sh_lo);
    const int32x4_t sh_hi = vld1q_s32(neg_sh_hi);
    const uint32x4_t mask23 = vdupq_n_u32(0x7FFFFFU);
    const uint32x4_t v_q = vdupq_n_u32(FQ_Q);
    uint32x4_t bad_acc = vdupq_n_u32(0U);
    size_t i = 0;
    size_t pos = 0;
    int rc = 0;

    for (; i + 8 <= m; i += 8, pos += 23) {
        uint8x16_t lo = vld1q_u8(in + pos + 0);
        uint8x16_t hi = vld1q_u8(in + pos + 7);
        uint32x4_t w0 = vreinterpretq_u32_u8(vqtbl1q_u8(lo, tbl_lo));
        uint32x4_t w1 = vreinterpretq_u32_u8(vqtbl1q_u8(hi, tbl_hi));
        uint32x4_t r0 = vandq_u32(vshlq_u32(w0, sh_lo), mask23);
        uint32x4_t r1 = vandq_u32(vshlq_u32(w1, sh_hi), mask23);
        bad_acc = vorrq_u32(bad_acc, vcgeq_u32(r0, v_q));
        bad_acc = vorrq_u32(bad_acc, vcgeq_u32(r1, v_q));
        vst1q_u32(out + i + 0, r0);
        vst1q_u32(out + i + 4, r1);
    }

    if (vmaxvq_u32(bad_acc) != 0U) {
        rc = -1;
    }
    if (i < m) {
        if (unpack_fq_23_ref(out + i, in + pos, m - i) != 0) {
            rc = -1;
        }
    }
    return rc;
}

#endif /* __aarch64__ */
