/*
 * AArch64 NEON vectorized dual-code parity-check kernel (4-row register
 * blocking with umlal/umlal2 lazy 64-bit Montgomery accumulation).
 */

#include "shamir.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#    include <arm_neon.h>
#    include <string.h>

static inline uint32x4_t shamir_neon_reduce64(uint64x2_t acc_lo,
                                              uint64x2_t acc_hi,
                                              int32x4_t v_qinv,
                                              int32x4_t v_qs,
                                              uint32x4_t v_qu)
{
    int64x2_t slo = vreinterpretq_s64_u64(acc_lo);
    int64x2_t shi = vreinterpretq_s64_u64(acc_hi);
    int32x4_t lo32 =
        vuzp1q_s32(vreinterpretq_s32_s64(slo), vreinterpretq_s32_s64(shi));
    int32x4_t t = vmulq_s32(lo32, v_qinv);
    int64x2_t r_lo = vmlsl_s32(slo, vget_low_s32(t), vget_low_s32(v_qs));
    int64x2_t r_hi = vmlsl_high_s32(shi, t, v_qs);
    int32x4_t r = vuzp2q_s32(vreinterpretq_s32_s64(r_lo),
                             vreinterpretq_s32_s64(r_hi));
    uint32x4_t mask = vcltzq_s32(r);
    return vaddq_u32(vreinterpretq_u32_s32(r), vandq_u32(mask, v_qu));
}

int shamir_check_consistent_neon(const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32x4_t v_bad = vdupq_n_u32(0U);
    uint32_t bad_or;
    size_t n, num_rows, r, j, col;

    if (ctx == NULL || shares == NULL) {
        return 0;
    }
    if (ctx->num_rows == 0 || m == 0) {
        return 1;
    }

    n = ctx->n;
    num_rows = ctx->num_rows;

    for (j = 0; j + 4 <= m; j += 4) {
        for (r = 0; r + 4 <= num_rows; r += 4) {
            const uint32_t *hm0 = ctx->H_mont + (r + 0U) * n;
            const uint32_t *hm1 = ctx->H_mont + (r + 1U) * n;
            const uint32_t *hm2 = ctx->H_mont + (r + 2U) * n;
            const uint32_t *hm3 = ctx->H_mont + (r + 3U) * n;
            uint64x2_t lo0 = vdupq_n_u64(0), hi0 = vdupq_n_u64(0);
            uint64x2_t lo1 = vdupq_n_u64(0), hi1 = vdupq_n_u64(0);
            uint64x2_t lo2 = vdupq_n_u64(0), hi2 = vdupq_n_u64(0);
            uint64x2_t lo3 = vdupq_n_u64(0), hi3 = vdupq_n_u64(0);

            for (col = 0; col < n; col++) {
                uint32_t c0 = hm0[col];
                uint32_t c1 = hm1[col];
                uint32_t c2 = hm2[col];
                uint32_t c3 = hm3[col];
                uint32x4_t s;
                uint32x2_t s_lo;

                if ((c0 | c1 | c2 | c3) == 0U) {
                    continue;
                }
                s = vld1q_u32(shares[col] + j);
                s_lo = vget_low_u32(s);

                if (c0 != 0U) {
                    uint32x4_t vc = vdupq_n_u32(c0);
                    lo0 = vmlal_u32(lo0, s_lo, vget_low_u32(vc));
                    hi0 = vmlal_high_u32(hi0, s, vc);
                }
                if (c1 != 0U) {
                    uint32x4_t vc = vdupq_n_u32(c1);
                    lo1 = vmlal_u32(lo1, s_lo, vget_low_u32(vc));
                    hi1 = vmlal_high_u32(hi1, s, vc);
                }
                if (c2 != 0U) {
                    uint32x4_t vc = vdupq_n_u32(c2);
                    lo2 = vmlal_u32(lo2, s_lo, vget_low_u32(vc));
                    hi2 = vmlal_high_u32(hi2, s, vc);
                }
                if (c3 != 0U) {
                    uint32x4_t vc = vdupq_n_u32(c3);
                    lo3 = vmlal_u32(lo3, s_lo, vget_low_u32(vc));
                    hi3 = vmlal_high_u32(hi3, s, vc);
                }
            }

            v_bad = vorrq_u32(
                v_bad, shamir_neon_reduce64(lo0, hi0, v_qinv, v_qs, v_qu));
            v_bad = vorrq_u32(
                v_bad, shamir_neon_reduce64(lo1, hi1, v_qinv, v_qs, v_qu));
            v_bad = vorrq_u32(
                v_bad, shamir_neon_reduce64(lo2, hi2, v_qinv, v_qs, v_qu));
            v_bad = vorrq_u32(
                v_bad, shamir_neon_reduce64(lo3, hi3, v_qinv, v_qs, v_qu));
        }

        for (; r < num_rows; r++) {
            const uint32_t *hm = ctx->H_mont + r * n;
            uint64x2_t lo0 = vdupq_n_u64(0), hi0 = vdupq_n_u64(0);

            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                uint32x4_t s, vc;
                if (c == 0U) {
                    continue;
                }
                s = vld1q_u32(shares[col] + j);
                vc = vdupq_n_u32(c);
                lo0 = vmlal_u32(lo0, vget_low_u32(s), vget_low_u32(vc));
                hi0 = vmlal_high_u32(hi0, s, vc);
            }
            v_bad = vorrq_u32(
                v_bad, shamir_neon_reduce64(lo0, hi0, v_qinv, v_qs, v_qu));
        }
    }

    bad_or = vmaxvq_u32(v_bad);

    for (; j < m; j++) {
        for (r = 0; r < num_rows; r++) {
            const uint32_t *hm = ctx->H_mont + r * n;
            int64_t acc = 0;
            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                if (c != 0U) {
                    acc += (int64_t)c * (int64_t)shares[col][j];
                }
            }
            bad_or |= fq_montgomery_reduce_canon(acc);
        }
    }

    return (bad_or == 0U) ? 1 : 0;
}

int shamir_ntt_check_interp_neon(uint32_t *out, const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m)
{
    _Alignas(64) uint32_t tile[256U * FQ_NTT_TILE_W];
    uint32_t y0_chunk[256];
    const uint32_t *sub_ptrs[SHAMIR_MAX_PARTIES];
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32x4_t v_inv_n;
    uint32x4_t v_bad = vdupq_n_u32(0U);
    uint32_t bad_or;
    size_t n, d, ntt_n, base, off, i, u, lane, g;

    if (ctx == NULL || shares == NULL || !ctx->is_full_ntt ||
        ctx->ntt_inv_tw_mont == NULL) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }
    if (ctx->num_rows == 0U) {
        if (out != NULL) {
            fq_vec_lincomb_neon(out, ctx->lambda_zero, shares, ctx->d + 1U,
                                m);
        }
        return 0;
    }

    n = ctx->n;
    d = ctx->d;
    ntt_n = ctx->ntt_n;
    v_inv_n = vdupq_n_u32(ctx->ntt_inv_n_mont);

    for (base = 0U; base < m; base += 256U) {
        size_t chunk = (m - base < 256U) ? (m - base) : 256U;

        for (i = 0U; i < n; i++) {
            sub_ptrs[i] = shares[i] + base;
        }
        fq_vec_lincomb_neon(y0_chunk, ctx->ntt_y0_weights, sub_ptrs, n,
                            chunk);

        for (off = 0U; off < chunk; off += FQ_NTT_TILE_W) {
            size_t blk = (chunk - off < FQ_NTT_TILE_W) ? (chunk - off)
                                                       : FQ_NTT_TILE_W;

            if (blk == FQ_NTT_TILE_W) {
                for (g = 0U; g < 16U; g += 4U) {
                    vst1q_u32(tile + g, vld1q_u32(y0_chunk + off + g));
                }
                for (i = 0U; i < n; i++) {
                    uint32_t *dst_row =
                        tile +
                        (size_t)ctx->ntt_party_bitrev[i] * FQ_NTT_TILE_W;
                    const uint32_t *src_row = sub_ptrs[i] + off;
                    vst1q_u32(dst_row + 0U, vld1q_u32(src_row + 0U));
                    vst1q_u32(dst_row + 4U, vld1q_u32(src_row + 4U));
                    vst1q_u32(dst_row + 8U, vld1q_u32(src_row + 8U));
                    vst1q_u32(dst_row + 12U, vld1q_u32(src_row + 12U));
                }
            } else {
                memset(tile, 0, ntt_n * FQ_NTT_TILE_W * sizeof(uint32_t));
                memcpy(tile, y0_chunk + off, blk * sizeof(uint32_t));
                for (i = 0U; i < n; i++) {
                    memcpy(tile + (size_t)ctx->ntt_party_bitrev[i] *
                                      FQ_NTT_TILE_W,
                           sub_ptrs[i] + off, blk * sizeof(uint32_t));
                }
            }

            fq_ntt_16_stages_neon(tile, ntt_n, ctx->ntt_inv_tw_mont);

            for (u = d + 1U; u < ntt_n; u++) {
                const uint32_t *row = tile + u * FQ_NTT_TILE_W;
                v_bad = vorrq_u32(v_bad, vld1q_u32(row + 0U));
                v_bad = vorrq_u32(v_bad, vld1q_u32(row + 4U));
                v_bad = vorrq_u32(v_bad, vld1q_u32(row + 8U));
                v_bad = vorrq_u32(v_bad, vld1q_u32(row + 12U));
            }

            if (out != NULL) {
                uint32_t sc_tmp[16];
                for (g = 0U; g < 16U; g += 4U) {
                    uint32x4_t c0 = vld1q_u32(tile + g);
                    uint64x2_t lo =
                        vmull_u32(vget_low_u32(c0), vget_low_u32(v_inv_n));
                    uint64x2_t hi = vmull_high_u32(c0, v_inv_n);
                    uint32x4_t sc =
                        shamir_neon_reduce64(lo, hi, v_qinv, v_qs, v_qu);
                    vst1q_u32(sc_tmp + g, sc);
                }
                if (blk == FQ_NTT_TILE_W) {
                    memcpy(out + base + off, sc_tmp,
                           16U * sizeof(uint32_t));
                } else {
                    for (lane = 0U; lane < blk; lane++) {
                        out[base + off + lane] = sc_tmp[lane];
                    }
                }
            }
        }
    }

    bad_or = vmaxvq_u32(v_bad);
    if (bad_or != 0U) {
        if (out != NULL) {
            memset(out, 0, m * sizeof(uint32_t));
        }
        return -1;
    }
    return 0;
}

#endif /* __aarch64__ */
