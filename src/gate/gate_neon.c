/*
 * AArch64 NEON slot-parallel Horner evaluation over F_q.
 */

#include "gate.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#    include <arm_neon.h>
#    include <stdlib.h>
#    include <string.h>

/* Prefetch distance of the split Horner loop, in blocks of K rows. */
#    define GATE_PF_BLOCKS 8U

static inline int32x4_t gate_neon_step(int32x4_t acc, int32x4_t u_mont,
                                       int32x4_t coeff, int32x4_t v_qinv,
                                       int32x4_t v_qs)
{
    int64x2_t p_lo = vmull_s32(vget_low_s32(acc), vget_low_s32(u_mont));
    int64x2_t p_hi = vmull_high_s32(acc, u_mont);
    int32x4_t lo32 = vuzp1q_s32(vreinterpretq_s32_s64(p_lo),
                                vreinterpretq_s32_s64(p_hi));
    int32x4_t t = vmulq_s32(lo32, v_qinv);
    int64x2_t r_lo = vmlsl_s32(p_lo, vget_low_s32(t), vget_low_s32(v_qs));
    int64x2_t r_hi = vmlsl_high_s32(p_hi, t, v_qs);
    int32x4_t r = vuzp2q_s32(vreinterpretq_s32_s64(r_lo),
                             vreinterpretq_s32_s64(r_hi));
    return vaddq_s32(r, coeff);
}

static inline uint32x4_t gate_neon_canon(int32x4_t acc, uint32x4_t v_qu)
{
    uint32x4_t m1 = vcltzq_s32(acc);
    uint32x4_t pos =
        vaddq_u32(vreinterpretq_u32_s32(acc), vandq_u32(m1, v_qu));
    int32x4_t d = vreinterpretq_s32_u32(vsubq_u32(pos, v_qu));
    uint32x4_t m2 = vcltzq_s32(d);
    return vaddq_u32(vreinterpretq_u32_s32(d), vandq_u32(m2, v_qu));
}

/*
 * Shoup multiplication by a public multiplier b in [0, q) with companion
 * bs = floor(b * 2^31 / q) < 2^31: for a in [0, 2^31) the signed doubling
 * high product t = floor(a * bs / 2^31) satisfies a * b / q - 2 < t
 * <= a * b / q, so r = a * b - t * q (computed modulo 2^32) lies in
 * [0, 2q) and equals a * b mod q.
 */
static inline int32x4_t gate_neon_shoup(int32x4_t a, int32x4_t b,
                                        int32x4_t bs, int32x4_t v_qs)
{
    int32x4_t t = vqdmulhq_s32(a, bs);
    return vmlsq_s32(vmulq_s32(a, b), t, v_qs);
}

static inline int32x4_t gate_neon_csubq(int32x4_t x, uint32x4_t v_qu)
{
    uint32x4_t ux = vreinterpretq_u32_s32(x);
    return vreinterpretq_s32_u32(vminq_u32(ux, vsubq_u32(ux, v_qu)));
}

/*
 * K-way split Horner evaluation of NV vectors of 4 slots starting at slot
 * j0 (rem valid slots):
 *   P(u) = sum_{r < K} u^r * C_r(u^K),  C_r(Y) = sum_i H[i K + r] Y^i.
 * Chain values stay in [0, 3q); the result is reduced once and equals the
 * reference exactly. Rows below the top one may be read up to 3 elements
 * past the strip (the next row's data, never past the table end); the top
 * row and the output go through padded buffers.
 */
static inline __attribute__((always_inline)) void gate_neon_split(
    uint32_t *out, const uint32_t *H, const uint32_t *u, size_t D,
    size_t L, size_t j0, size_t rem, const int nv, const int K)
{
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t pw[3][28], pws[3][28], top[3][28], res_buf[28];
    int32x4_t acc[3][7], vb[7], vbs[7];
    size_t s, n_top, i;
    int v, r;

    memset(top, 0, sizeof(top));
    for (s = 0; s < 28U; s++) {
        uint32_t x = (s < rem) ? u[j0 + s] : 0U;
        uint32_t cur = x;
        int e;
        for (e = 0; e < K; e++) {
            pw[e][s] = cur;
            pws[e][s] =
                (uint32_t)(((uint64_t)cur << 31U) / (uint64_t)FQ_Q);
            cur = fq_mul(cur, x);
        }
    }
    n_top = D / (size_t)K;
    for (r = 0; r < K; r++) {
        size_t idx = n_top * (size_t)K + (size_t)r;
        if (idx <= D) {
            memcpy(top[r], H + idx * L + j0, rem * sizeof(uint32_t));
        }
    }
#    pragma GCC unroll 7
    for (v = 0; v < nv; v++) {
        vb[v] = vreinterpretq_s32_u32(vld1q_u32(pw[K - 1] + 4 * v));
        vbs[v] = vreinterpretq_s32_u32(vld1q_u32(pws[K - 1] + 4 * v));
#    pragma GCC unroll 3
        for (r = 0; r < K; r++) {
            acc[r][v] = vreinterpretq_s32_u32(vld1q_u32(top[r] + 4 * v));
        }
    }
    for (i = n_top; i-- > 0;) {
        const uint32_t *row = H + i * (size_t)K * L + j0;
        /*
         * The table is read once, from the top row down, in blocks of K
         * rows that are themselves read upwards. The hardware prefetchers
         * do not follow this pattern, and in the signing path the table is
         * cold (a presignature is used once), so every block would wait
         * for memory. Prefetch the block GATE_PF_BLOCKS ahead instead.
         */
        if (i >= GATE_PF_BLOCKS) {
            const char *pf =
                (const char *)(H + (i - GATE_PF_BLOCKS) * (size_t)K * L +
                               j0);
            size_t off;
            for (off = 0; off < (size_t)K * L * sizeof(uint32_t);
                 off += 64U) {
                __builtin_prefetch(pf + off, 0, 3);
            }
        }
#    pragma GCC unroll 3
        for (r = 0; r < K; r++) {
#    pragma GCC unroll 7
            for (v = 0; v < nv; v++) {
                int32x4_t c = vreinterpretq_s32_u32(
                    vld1q_u32(row + (size_t)r * L + 4U * (size_t)v));
                acc[r][v] = vaddq_s32(
                    gate_neon_shoup(acc[r][v], vb[v], vbs[v], v_qs), c);
            }
        }
    }
#    pragma GCC unroll 7
    for (v = 0; v < nv; v++) {
        int32x4_t b1 = vreinterpretq_s32_u32(vld1q_u32(pw[0] + 4 * v));
        int32x4_t bs1 = vreinterpretq_s32_u32(vld1q_u32(pws[0] + 4 * v));
        int32x4_t res = acc[K - 1][v];
        for (r = K - 2; r >= 0; r--) {
            int32x4_t c =
                gate_neon_csubq(gate_neon_csubq(acc[r][v], v_qu), v_qu);
            res =
                gate_neon_csubq(gate_neon_shoup(res, b1, bs1, v_qs), v_qu);
            res = gate_neon_csubq(vaddq_s32(res, c), v_qu);
        }
        if (K == 1) {
            res = gate_neon_csubq(gate_neon_csubq(res, v_qu), v_qu);
        }
        vst1q_u32(res_buf + 4 * v, vreinterpretq_u32_s32(res));
    }
    memcpy(out + j0, res_buf, rem * sizeof(uint32_t));
}

static int gate_neon_kernel_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /* SIEVE_GATE_KERNEL: 0 = plain Horner, 1 = split (default),
           2 or 3 = split factor forced (1 chain per vector otherwise). */
        const char *env = getenv("SIEVE_GATE_KERNEL");
        sel = 1;
        if (env != NULL && env[0] >= '0' && env[0] <= '3') {
            sel = env[0] - '0';
        }
    }
    return sel;
}

static void gate_eval_horner_neon_plain(uint32_t *out, const uint32_t *H,
                                        const uint32_t *u, size_t D,
                                        size_t L);

void gate_eval_horner_neon(uint32_t *out, const uint32_t *H,
                           const uint32_t *u, size_t D, size_t L)
{
    size_t j;
    int sel = gate_neon_kernel_sel();

    if (L == 0) {
        return;
    }
    if (D < 4U || sel == 0) {
        gate_eval_horner_neon_plain(out, H, u, D, L);
        return;
    }
    {
        /*
         * Balanced strips of at most 7 vectors (28 slots): one chain per
         * vector already saturates the multiplier for 3 or more vectors;
         * narrower strips use 3 chains per vector to hide the latency.
         */
        size_t nvec_all = (L + 3U) / 4U;
        size_t nstrip = (nvec_all + 6U) / 7U;
        size_t done = 0U;
        j = 0U;
        while (j < L) {
            size_t nvec = (nvec_all - done + nstrip - 1U) / nstrip;
            size_t rem = (4U * nvec < L - j) ? 4U * nvec : (L - j);
            int k =
                (sel >= 2 && nvec <= 4U) ? sel : ((nvec <= 2U) ? 3 : 1);
            switch (nvec * 4U + (size_t)k) {
#    define GATE_NEON_CASE(NVC, KC)                                \
        case (NVC)*4U + (KC):                                      \
            gate_neon_split(out, H, u, D, L, j, rem, (NVC), (KC)); \
            break;
                GATE_NEON_CASE(1, 3)
                GATE_NEON_CASE(2, 3)
                GATE_NEON_CASE(3, 1)
                GATE_NEON_CASE(4, 1)
                GATE_NEON_CASE(5, 1)
                GATE_NEON_CASE(6, 1)
                GATE_NEON_CASE(7, 1)
                GATE_NEON_CASE(1, 2)
                GATE_NEON_CASE(2, 2)
                GATE_NEON_CASE(3, 2)
                GATE_NEON_CASE(4, 2)
                GATE_NEON_CASE(3, 3)
                GATE_NEON_CASE(4, 3)
#    undef GATE_NEON_CASE
                default:
                    gate_eval_horner_neon_plain(out, H, u, D, L);
                    return;
            }
            done += nvec;
            nstrip--;
            j += rem;
        }
    }
}

static void gate_eval_horner_neon_plain(uint32_t *out, const uint32_t *H,
                                        const uint32_t *u, size_t D,
                                        size_t L)
{
    const int32x4_t v_qinv = vdupq_n_s32((int32_t)FQ_QINV);
    const int32x4_t v_qs = vdupq_n_s32((int32_t)FQ_Q);
    const uint32x4_t v_qu = vdupq_n_u32(FQ_Q);
    uint32_t u_mont_buf[16];
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (D == 0) {
        memcpy(out, H, L * sizeof(uint32_t));
        return;
    }

    /* 16-slot register-blocked strips (4 NEON accumulators). */
    for (; j + 16 <= L; j += 16) {
        size_t s, step;
        int32x4_t u0, u1, u2, u3;
        int32x4_t a0, a1, a2, a3;
        const uint32_t *top = H + D * L + j;

        for (s = 0; s < 16; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf + 0));
        u1 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf + 4));
        u2 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf + 8));
        u3 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf + 12));

        a0 = vreinterpretq_s32_u32(vld1q_u32(top + 0));
        a1 = vreinterpretq_s32_u32(vld1q_u32(top + 4));
        a2 = vreinterpretq_s32_u32(vld1q_u32(top + 8));
        a3 = vreinterpretq_s32_u32(vld1q_u32(top + 12));

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_neon_step(a0, u0,
                                vreinterpretq_s32_u32(vld1q_u32(row + 0)),
                                v_qinv, v_qs);
            a1 = gate_neon_step(a1, u1,
                                vreinterpretq_s32_u32(vld1q_u32(row + 4)),
                                v_qinv, v_qs);
            a2 = gate_neon_step(a2, u2,
                                vreinterpretq_s32_u32(vld1q_u32(row + 8)),
                                v_qinv, v_qs);
            a3 = gate_neon_step(a3, u3,
                                vreinterpretq_s32_u32(vld1q_u32(row + 12)),
                                v_qinv, v_qs);
        }

        vst1q_u32(out + j + 0, gate_neon_canon(a0, v_qu));
        vst1q_u32(out + j + 4, gate_neon_canon(a1, v_qu));
        vst1q_u32(out + j + 8, gate_neon_canon(a2, v_qu));
        vst1q_u32(out + j + 12, gate_neon_canon(a3, v_qu));
    }

    for (; j + 4 <= L; j += 4) {
        size_t s, step;
        int32x4_t u0, a0;

        for (s = 0; s < 4; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf));
        a0 = vreinterpretq_s32_u32(vld1q_u32(H + D * L + j));

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_neon_step(a0, u0,
                                vreinterpretq_s32_u32(vld1q_u32(row)),
                                v_qinv, v_qs);
        }
        vst1q_u32(out + j, gate_neon_canon(a0, v_qu));
    }

    if (j < L) {
        size_t tail = L - j;
        size_t s, step;
        uint32_t tmp[4] = {0, 0, 0, 0};
        int32x4_t u0, a0;
        uint32x4_t res;

        for (s = 0; s < tail; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
            tmp[s] = H[D * L + j + s];
        }
        for (; s < 4; s++) {
            u_mont_buf[s] = 0U;
        }
        u0 = vreinterpretq_s32_u32(vld1q_u32(u_mont_buf));
        a0 = vreinterpretq_s32_u32(vld1q_u32(tmp));

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            for (s = 0; s < tail; s++) {
                tmp[s] = row[s];
            }
            a0 = gate_neon_step(a0, u0,
                                vreinterpretq_s32_u32(vld1q_u32(tmp)),
                                v_qinv, v_qs);
        }
        res = gate_neon_canon(a0, v_qu);
        vst1q_u32(tmp, res);
        for (s = 0; s < tail; s++) {
            out[j + s] = tmp[s];
        }
    }
}

#endif /* __aarch64__ */
