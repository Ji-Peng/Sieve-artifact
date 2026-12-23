/*
 * x86-64 AVX2 slot-parallel Horner evaluation over F_q.
 *
 * Self-stabilizing lazy-addition invariant:
 * Pre-scaling u_mont[j] = (u[j] * 2^32) mod q in [0, q) and maintaining
 * acc[j] in (-q, 2*q) across Horner steps gives |acc[j] * u_mont[j]| <
 * 2 * q^2 << 2^31 * q. Signed Montgomery reduction produces r in
 * [-4190209, 4222931] subset (-q, q) congruent to acc[j] * u[j] (mod q).
 * Adding canonical H[h * L + j] in [0, q) yields the next acc[j] in
 * (-q, 2*q) without per-step modular addition reduction; canonicalization
 * to [0, q) is performed once after the degree-D loop finishes.
 */

#include "gate.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <stdlib.h>
#    include <string.h>

/* Prefetch distance of the split Horner loop, in blocks of K rows. */
#    define GATE_PF_BLOCKS 8U

static inline __m256i gate_avx2_step(__m256i acc, __m256i u_mont,
                                     __m256i coeff, __m256i v_qinv,
                                     __m256i v_q)
{
    __m256i acc_odd = _mm256_srli_epi64(acc, 32);
    __m256i u_odd = _mm256_srli_epi64(u_mont, 32);
    __m256i p_even = _mm256_mul_epi32(acc, u_mont);
    __m256i p_odd = _mm256_mul_epi32(acc_odd, u_odd);
    __m256i t_even = _mm256_mul_epi32(p_even, v_qinv);
    __m256i t_odd = _mm256_mul_epi32(p_odd, v_qinv);
    __m256i r_even =
        _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, v_q));
    __m256i r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, v_q));
    __m256i r =
        _mm256_blend_epi32(_mm256_srli_epi64(r_even, 32), r_odd, 0xAA);
    return _mm256_add_epi32(r, coeff);
}

static inline __m256i gate_avx2_canon(__m256i acc, __m256i v_q)
{
    __m256i m1 = _mm256_srai_epi32(acc, 31);
    __m256i pos = _mm256_add_epi32(acc, _mm256_and_si256(m1, v_q));
    __m256i d = _mm256_sub_epi32(pos, v_q);
    __m256i m2 = _mm256_srai_epi32(d, 31);
    return _mm256_add_epi32(d, _mm256_and_si256(m2, v_q));
}

/*
 * Shoup multiplication by a public multiplier b in [0, q) with companion
 * bs = floor(b * 2^32 / q): for any a in [0, 2^32) the result
 * a * b - floor(a * bs / 2^32) * q lies in [0, 2q) and equals a * b mod q.
 * The companion is passed in even (bs_e) and odd (bs_o) lane positions.
 */
static inline __m256i gate_avx2_shoup(__m256i a, __m256i b, __m256i bs_e,
                                      __m256i bs_o, __m256i v_q)
{
    __m256i a_o = _mm256_shuffle_epi32(a, 0xF5);
    __m256i p_e = _mm256_mul_epu32(a, bs_e);
    __m256i p_o = _mm256_mul_epu32(a_o, bs_o);
    __m256i t =
        _mm256_blend_epi32(_mm256_shuffle_epi32(p_e, 0xF5), p_o, 0xAA);
    return _mm256_sub_epi32(_mm256_mullo_epi32(a, b),
                            _mm256_mullo_epi32(t, v_q));
}

/* x - q if x >= q, for x in [0, 2^31). */
static inline __m256i gate_avx2_csubq(__m256i x, __m256i v_q)
{
    return _mm256_min_epu32(x, _mm256_sub_epi32(x, v_q));
}

static inline __m256i gate_avx2_load(const uint32_t *p, __m256i mask,
                                     int full)
{
    return full ? _mm256_loadu_si256((const __m256i *)p)
                : _mm256_maskload_epi32((const int *)p, mask);
}

/*
 * K-way split Horner evaluation of NV vectors of 8 slots,
 *   P(u) = sum_{r < K} u^r * C_r(u^K),  C_r(Y) = sum_i H[i K + r] Y^i,
 * with independent chains C_r and Shoup multiplications by the public u^K
 * (see gate_avx512.c for the invariants). Chain values stay in [0, 3q)
 * and the result is reduced once, so the output equals the reference.
 */
static inline __attribute__((always_inline)) void gate_avx2_split(
    uint32_t *out, const uint32_t *H, const uint32_t *u, size_t D,
    size_t L, size_t j0, size_t rem, const int nv, const int K)
{
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t pw[4][32], pws[4][32], pwso[4][32];
    __m256i acc[3][4];
    __m256i km[4];
    int full[4];
    size_t s, n_top, i;
    int v, r;

    for (s = 0; s < 32U; s++) {
        uint32_t x = (s < rem) ? u[j0 + s] : 0U;
        uint32_t cur = x;
        int e;
        for (e = 0; e < K; e++) {
            pw[e][s] = cur;
            pws[e][s] =
                (uint32_t)(((uint64_t)cur << 32U) / (uint64_t)FQ_Q);
            cur = fq_mul(cur, x);
        }
    }
    for (s = 0; s < 32U; s++) {
        int e;
        for (e = 0; e < K; e++) {
            pwso[e][s] = pws[e][s | 1U];
        }
    }
#    pragma GCC unroll 4
    for (v = 0; v < nv; v++) {
        size_t lo = (size_t)v * 8U;
        size_t cnt = (rem > lo) ? (rem - lo) : 0U;
        int32_t mk[8];
        int l;
        for (l = 0; l < 8; l++) {
            mk[l] = ((size_t)l < cnt) ? -1 : 0;
        }
        km[v] = _mm256_loadu_si256((const __m256i *)mk);
        full[v] = (cnt >= 8U);
    }

    n_top = D / (size_t)K;
#    pragma GCC unroll 4
    for (r = 0; r < K; r++) {
        size_t idx = n_top * (size_t)K + (size_t)r;
#    pragma GCC unroll 4
        for (v = 0; v < nv; v++) {
            acc[r][v] = (idx <= D) ? gate_avx2_load(
                                         H + idx * L + j0 + 8U * (size_t)v,
                                         km[v], full[v])
                                   : _mm256_setzero_si256();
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
#    pragma GCC unroll 4
        for (r = 0; r < K; r++) {
#    pragma GCC unroll 4
            for (v = 0; v < nv; v++) {
                const uint32_t *pb = pw[K - 1] + 8 * v;
                __m256i c = gate_avx2_load(
                    row + (size_t)r * L + 8U * (size_t)v, km[v], full[v]);
                acc[r][v] = _mm256_add_epi32(
                    gate_avx2_shoup(
                        acc[r][v], _mm256_loadu_si256((const __m256i *)pb),
                        _mm256_loadu_si256(
                            (const __m256i *)(pws[K - 1] + 8 * v)),
                        _mm256_loadu_si256(
                            (const __m256i *)(pwso[K - 1] + 8 * v)),
                        v_q),
                    c);
            }
        }
    }
#    pragma GCC unroll 4
    for (v = 0; v < nv; v++) {
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(pw[0] + 8 * v));
        __m256i bs_e =
            _mm256_loadu_si256((const __m256i *)(pws[0] + 8 * v));
        __m256i bs_o =
            _mm256_loadu_si256((const __m256i *)(pwso[0] + 8 * v));
        __m256i res = acc[K - 1][v];
        for (r = K - 2; r >= 0; r--) {
            __m256i c =
                gate_avx2_csubq(gate_avx2_csubq(acc[r][v], v_q), v_q);
            res = gate_avx2_csubq(
                gate_avx2_shoup(res, b1, bs_e, bs_o, v_q), v_q);
            res = gate_avx2_csubq(_mm256_add_epi32(res, c), v_q);
        }
        _mm256_maskstore_epi32((int *)(out + j0 + 8U * (size_t)v), km[v],
                               res);
    }
}

static int gate_avx2_kernel_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /* SIEVE_GATE_KERNEL: 0 = plain Horner, 1 = split (default),
           2 or 3 = split factor forced. */
        const char *env = getenv("SIEVE_GATE_KERNEL");
        sel = 1;
        if (env != NULL && env[0] >= '0' && env[0] <= '3') {
            sel = env[0] - '0';
        }
    }
    return sel;
}

static void gate_eval_horner_avx2_plain(uint32_t *out, const uint32_t *H,
                                        const uint32_t *u, size_t D,
                                        size_t L);

void gate_eval_horner_avx2(uint32_t *out, const uint32_t *H,
                           const uint32_t *u, size_t D, size_t L)
{
    size_t j;
    int sel = gate_avx2_kernel_sel();

    if (L == 0) {
        return;
    }
    if (D < 4U || sel == 0) {
        gate_eval_horner_avx2_plain(out, H, u, D, L);
        return;
    }
    for (j = 0; j < L; j += 32U) {
        size_t rem = (L - j > 32U) ? 32U : (L - j);
        size_t nvec = (rem + 7U) / 8U;
        int k = (sel >= 2) ? sel : ((nvec >= 3U) ? 2 : 3);
        switch (nvec * 8U + (size_t)k) {
            case 8U + 2U:
                gate_avx2_split(out, H, u, D, L, j, rem, 1, 2);
                break;
            case 8U + 3U:
                gate_avx2_split(out, H, u, D, L, j, rem, 1, 3);
                break;
            case 16U + 2U:
                gate_avx2_split(out, H, u, D, L, j, rem, 2, 2);
                break;
            case 16U + 3U:
                gate_avx2_split(out, H, u, D, L, j, rem, 2, 3);
                break;
            case 24U + 2U:
                gate_avx2_split(out, H, u, D, L, j, rem, 3, 2);
                break;
            case 24U + 3U:
                gate_avx2_split(out, H, u, D, L, j, rem, 3, 3);
                break;
            case 32U + 2U:
                gate_avx2_split(out, H, u, D, L, j, rem, 4, 2);
                break;
            default:
                gate_avx2_split(out, H, u, D, L, j, rem, 4, 3);
                break;
        }
    }
}

static void gate_eval_horner_avx2_plain(uint32_t *out, const uint32_t *H,
                                        const uint32_t *u, size_t D,
                                        size_t L)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    uint32_t u_mont_buf[32];
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (D == 0) {
        memcpy(out, H, L * sizeof(uint32_t));
        return;
    }

    /* 32-slot register-blocked strips (4 YMM accumulators + 4 YMM u_mont).
     */
    for (; j + 32 <= L; j += 32) {
        size_t s, step;
        __m256i u0, u1, u2, u3;
        __m256i a0, a1, a2, a3;
        const uint32_t *top = H + D * L + j;

        for (s = 0; s < 32; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 0));
        u1 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 8));
        u2 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 16));
        u3 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 24));

        a0 = _mm256_loadu_si256((const __m256i *)(top + 0));
        a1 = _mm256_loadu_si256((const __m256i *)(top + 8));
        a2 = _mm256_loadu_si256((const __m256i *)(top + 16));
        a3 = _mm256_loadu_si256((const __m256i *)(top + 24));

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_avx2_step(
                a0, u0, _mm256_loadu_si256((const __m256i *)(row + 0)),
                v_qinv, v_q);
            a1 = gate_avx2_step(
                a1, u1, _mm256_loadu_si256((const __m256i *)(row + 8)),
                v_qinv, v_q);
            a2 = gate_avx2_step(
                a2, u2, _mm256_loadu_si256((const __m256i *)(row + 16)),
                v_qinv, v_q);
            a3 = gate_avx2_step(
                a3, u3, _mm256_loadu_si256((const __m256i *)(row + 24)),
                v_qinv, v_q);
        }

        _mm256_storeu_si256((__m256i *)(out + j + 0),
                            gate_avx2_canon(a0, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 8),
                            gate_avx2_canon(a1, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 16),
                            gate_avx2_canon(a2, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 24),
                            gate_avx2_canon(a3, v_q));
    }

    /* 16-slot strip for mid-sized remainders (e.g., L = 47 leaves 15 ->
     * 8+7). */
    for (; j + 16 <= L; j += 16) {
        size_t s, step;
        __m256i u0, u1, a0, a1;
        const uint32_t *top = H + D * L + j;

        for (s = 0; s < 16; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 0));
        u1 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 8));
        a0 = _mm256_loadu_si256((const __m256i *)(top + 0));
        a1 = _mm256_loadu_si256((const __m256i *)(top + 8));

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_avx2_step(
                a0, u0, _mm256_loadu_si256((const __m256i *)(row + 0)),
                v_qinv, v_q);
            a1 = gate_avx2_step(
                a1, u1, _mm256_loadu_si256((const __m256i *)(row + 8)),
                v_qinv, v_q);
        }

        _mm256_storeu_si256((__m256i *)(out + j + 0),
                            gate_avx2_canon(a0, v_q));
        _mm256_storeu_si256((__m256i *)(out + j + 8),
                            gate_avx2_canon(a1, v_q));
    }

    /* Final 9..15 slots paired into two YMM vectors (8 full + 1..7
     * masked). */
    if (j + 8 < L) {
        size_t tail = L - (j + 8U);
        size_t s, step;
        __m256i tmask =
            _mm256_cmpgt_epi32(_mm256_set1_epi32((int32_t)tail),
                               _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256i u0, u1, a0, a1;
        const uint32_t *top = H + D * L + j;

        memset(u_mont_buf, 0, sizeof(u_mont_buf));
        for (s = 0; s < 8U + tail; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 0));
        u1 = _mm256_loadu_si256((const __m256i *)(u_mont_buf + 8));
        a0 = _mm256_loadu_si256((const __m256i *)(top + 0));
        a1 = _mm256_maskload_epi32((const int *)(top + 8), tmask);

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_avx2_step(
                a0, u0, _mm256_loadu_si256((const __m256i *)(row + 0)),
                v_qinv, v_q);
            a1 = gate_avx2_step(
                a1, u1,
                _mm256_maskload_epi32((const int *)(row + 8), tmask),
                v_qinv, v_q);
        }

        _mm256_storeu_si256((__m256i *)(out + j + 0),
                            gate_avx2_canon(a0, v_q));
        _mm256_maskstore_epi32((int *)(out + j + 8), tmask,
                               gate_avx2_canon(a1, v_q));
        return;
    }

    /* Final 1..8 slots in a single masked YMM vector. */
    if (j < L) {
        size_t tail = L - j;
        size_t s, step;
        __m256i tmask =
            _mm256_cmpgt_epi32(_mm256_set1_epi32((int32_t)tail),
                               _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256i u0, a0;

        memset(u_mont_buf, 0, sizeof(u_mont_buf));
        for (s = 0; s < tail; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }
        u0 = _mm256_loadu_si256((const __m256i *)u_mont_buf);
        a0 = _mm256_maskload_epi32((const int *)(H + D * L + j), tmask);

        for (step = D; step > 0; step--) {
            const uint32_t *row = H + (step - 1U) * L + j;
            a0 = gate_avx2_step(
                a0, u0, _mm256_maskload_epi32((const int *)row, tmask),
                v_qinv, v_q);
        }
        _mm256_maskstore_epi32((int *)(out + j), tmask,
                               gate_avx2_canon(a0, v_q));
    }
}

#endif /* __x86_64__ */
