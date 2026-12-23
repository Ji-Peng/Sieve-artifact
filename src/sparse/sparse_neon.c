/*
 * AArch64 NEON vectorized sparse challenge inner product.
 */

#include "sparse.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#    include <arm_neon.h>
#    include <string.h>

static inline int32x4_t sparse_neon_reduce32(int32x4_t a, int32x4_t v_half,
                                             int32x4_t v_qs)
{
    int32x4_t k = vshrq_n_s32(vaddq_s32(a, v_half), 23);
    return vmlsq_s32(a, k, v_qs);
}

static inline uint32x4_t sparse_neon_canon(int32x4_t a, int32x4_t v_half,
                                           int32x4_t v_qs, uint32x4_t v_qu)
{
    int32x4_t r = sparse_neon_reduce32(a, v_half, v_qs);
    uint32x4_t mask = vcltzq_s32(r);
    return vaddq_u32(vreinterpretq_u32_s32(r), vandq_u32(mask, v_qu));
}

void sparse_inner_product_neon(uint32_t *out, const sparse_challenge_t *sc,
                               const uint32_t *G, size_t L)
{
    const int32x4_t v_half = vdupq_n_s32(1 << 22);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (sc == NULL || sc->tau == 0) {
        memset(out, 0, L * sizeof(uint32_t));
        return;
    }

    for (; j + 16 <= L; j += 16) {
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        size_t t;

        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            const uint32_t *row;
            int32x4_t v_neg, r0, r1, r2, r3;

            if (s == 0) {
                continue;
            }
            if (t == 255U) {
                a0 = sparse_neon_reduce32(a0, v_half, v_qs);
                a1 = sparse_neon_reduce32(a1, v_half, v_qs);
                a2 = sparse_neon_reduce32(a2, v_half, v_qs);
                a3 = sparse_neon_reduce32(a3, v_half, v_qs);
            }
            row = G + (size_t)sc->pos[t] * L + j;
            v_neg = vdupq_n_s32((s < 0) ? -1 : 0);
            r0 = vreinterpretq_s32_u32(vld1q_u32(row + 0));
            r1 = vreinterpretq_s32_u32(vld1q_u32(row + 4));
            r2 = vreinterpretq_s32_u32(vld1q_u32(row + 8));
            r3 = vreinterpretq_s32_u32(vld1q_u32(row + 12));
            a0 = vaddq_s32(a0, vsubq_s32(veorq_s32(r0, v_neg), v_neg));
            a1 = vaddq_s32(a1, vsubq_s32(veorq_s32(r1, v_neg), v_neg));
            a2 = vaddq_s32(a2, vsubq_s32(veorq_s32(r2, v_neg), v_neg));
            a3 = vaddq_s32(a3, vsubq_s32(veorq_s32(r3, v_neg), v_neg));
        }

        vst1q_u32(out + j + 0, sparse_neon_canon(a0, v_half, v_qs, v_qu));
        vst1q_u32(out + j + 4, sparse_neon_canon(a1, v_half, v_qs, v_qu));
        vst1q_u32(out + j + 8, sparse_neon_canon(a2, v_half, v_qs, v_qu));
        vst1q_u32(out + j + 12, sparse_neon_canon(a3, v_half, v_qs, v_qu));
    }

    for (; j + 4 <= L; j += 4) {
        int32x4_t a0 = vdupq_n_s32(0);
        size_t t;

        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            int32x4_t v_neg, r0;

            if (s == 0) {
                continue;
            }
            if (t == 255U) {
                a0 = sparse_neon_reduce32(a0, v_half, v_qs);
            }
            v_neg = vdupq_n_s32((s < 0) ? -1 : 0);
            r0 = vreinterpretq_s32_u32(
                vld1q_u32(G + (size_t)sc->pos[t] * L + j));
            a0 = vaddq_s32(a0, vsubq_s32(veorq_s32(r0, v_neg), v_neg));
        }
        vst1q_u32(out + j, sparse_neon_canon(a0, v_half, v_qs, v_qu));
    }

    for (; j < L; j++) {
        uint32_t acc = 0U;
        size_t t;
        for (t = 0; t < sc->tau; t++) {
            int8_t s = sc->sign[t];
            uint32_t val = G[(size_t)sc->pos[t] * L + j];
            if (s > 0) {
                acc = fq_add(acc, val);
            } else if (s < 0) {
                acc = fq_sub(acc, val);
            }
        }
        out[j] = acc;
    }
}

#endif /* __aarch64__ */
