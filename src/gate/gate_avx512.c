/*
 * x86-64 AVX-512 slot-parallel Horner evaluation over F_q.
 * Holds up to 64 slots simultaneously in 4 ZMM registers across all D
 * steps, using hardware mask registers for non-multiple-of-16 slot counts
 * (e.g. L=47).
 */

#include "gate.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <stdlib.h>
#    include <string.h>

/* Prefetch distance of the split Horner loop, in blocks of K rows. */
#    define GATE_PF_BLOCKS 8U

static inline __m512i gate_avx512_step(__m512i acc, __m512i u_mont,
                                       __m512i coeff, __m512i v_qinv,
                                       __m512i v_q)
{
    __m512i acc_odd = _mm512_srli_epi64(acc, 32);
    __m512i u_odd = _mm512_srli_epi64(u_mont, 32);
    __m512i p_even = _mm512_mul_epi32(acc, u_mont);
    __m512i p_odd = _mm512_mul_epi32(acc_odd, u_odd);
    __m512i t_even = _mm512_mul_epi32(p_even, v_qinv);
    __m512i t_odd = _mm512_mul_epi32(p_odd, v_qinv);
    __m512i r_even =
        _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, v_q));
    __m512i r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, v_q));
    __m512i r = _mm512_mask_blend_epi32(
        (__mmask16)0xAAAAU, _mm512_srli_epi64(r_even, 32), r_odd);
    return _mm512_add_epi32(r, coeff);
}

static inline __m512i gate_avx512_canon(__m512i acc, __m512i v_q)
{
    __m512i m1 = _mm512_srai_epi32(acc, 31);
    __m512i pos = _mm512_add_epi32(acc, _mm512_and_si512(m1, v_q));
    __m512i d = _mm512_sub_epi32(pos, v_q);
    __m512i m2 = _mm512_srai_epi32(d, 31);
    return _mm512_add_epi32(d, _mm512_and_si512(m2, v_q));
}

/*
 * Shoup multiplication by a public multiplier b in [0, q) with companion
 * bs = floor(b * 2^32 / q): for any a in [0, 2^32),
 *   r = a * b - floor(a * bs / 2^32) * q  lies in [0, 2q)
 * and r = a * b (mod q). Only the high half of a * bs needs a widening
 * product; a * b and the quotient times q are low 32-bit products.
 * Odd lanes are moved into even position with shuffles, which run on
 * more ports than shifts.
 */
static inline __m512i gate_avx512_shoup(__m512i a, __m512i b, __m512i bs_e,
                                        __m512i bs_o, __m512i v_q)
{
    __m512i a_o = _mm512_shuffle_epi32(a, (_MM_PERM_ENUM)0xF5);
    __m512i p_e = _mm512_mul_epu32(a, bs_e);
    __m512i p_o = _mm512_mul_epu32(a_o, bs_o);
    __m512i t = _mm512_mask_shuffle_epi32(p_o, (__mmask16)0x5555U, p_e,
                                          (_MM_PERM_ENUM)0xF5);
    return _mm512_sub_epi32(_mm512_mullo_epi32(a, b),
                            _mm512_mullo_epi32(t, v_q));
}

/* x - q if x >= q, for x in [0, 2^31) (unsigned minimum trick). */
static inline __m512i gate_avx512_csubq(__m512i x, __m512i v_q)
{
    return _mm512_min_epu32(x, _mm512_sub_epi32(x, v_q));
}

/* Public multiplier b, its Shoup companion in even and odd lanes. */
typedef struct {
    __m512i b, bs_e, bs_o;
} gate_avx512_pub_t;

static inline gate_avx512_pub_t gate_avx512_pub_load(const uint32_t *b,
                                                     const uint32_t *bs)
{
    gate_avx512_pub_t r;
    __m512i vbs = _mm512_loadu_si512((const void *)bs);
    r.b = _mm512_loadu_si512((const void *)b);
    r.bs_e = vbs;
    r.bs_o = _mm512_shuffle_epi32(vbs, (_MM_PERM_ENUM)0xF5);
    return r;
}

static inline uint32_t gate_shoup_companion(uint32_t b)
{
    return (uint32_t)(((uint64_t)b << 32U) / (uint64_t)FQ_Q);
}

/*
 * K-way split Horner evaluation of NV slot vectors (16 slots each):
 *   P(u) = sum_{r < K} u^r * C_r(u^K),  C_r(Y) = sum_i H[i K + r] Y^i.
 * The K chains C_r are independent, which multiplies the parallelism of
 * the plain recurrence by K. Every chain value stays in [0, 3q) (Shoup
 * output in [0, 2q) plus a canonical coefficient), and the result is
 * reduced to [0, q) once, so the output equals gate_eval_horner_ref
 * exactly.
 */
/* Scalar Shoup product (same bounds as gate_avx512_shoup). */
static inline uint32_t gate_shoup_scalar(uint32_t a, uint32_t b,
                                         uint32_t bs)
{
    uint32_t t = (uint32_t)(((uint64_t)a * (uint64_t)bs) >> 32U);
    return a * b - t * (uint32_t)FQ_Q;
}

static inline uint32_t gate_csubq_scalar(uint32_t x)
{
    return (x >= FQ_Q) ? x - FQ_Q : x;
}

/*
 * The first nv * 16 slots run in vectors; the last ts (0 to 3) slots run
 * as scalar chains in the same loop, on the integer pipes, instead of a
 * mostly empty vector.
 */
static inline __attribute__((always_inline)) void gate_avx512_split(
    uint32_t *out, const uint32_t *H, const uint32_t *u, size_t D,
    size_t L, size_t j0, size_t rem, const int nv, const int K,
    const int ts)
{
    uint32_t sacc[4][3];
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    uint32_t pw[4][64], pws[4][64];
    __m512i acc[4][4];
    __mmask16 km[4];
    gate_avx512_pub_t uk[4];
    size_t s, n_top, i;
    int v, r;

    /* pw[e] = u^(e+1) for e < K - 1 and pw[K - 1] = u^K, per slot. */
    for (s = 0; s < 64U; s++) {
        uint32_t x = (s < rem) ? u[j0 + s] : 0U;
        uint32_t cur = x;
        int e;
        for (e = 0; e < K; e++) {
            pw[e][s] = cur;
            pws[e][s] = gate_shoup_companion(cur);
            cur = fq_mul(cur, x);
        }
    }
#    pragma GCC unroll 4
    for (v = 0; v < nv; v++) {
        size_t lo = (size_t)v * 16U;
        size_t cnt = (rem > lo) ? (rem - lo) : 0U;
        km[v] = (cnt >= 16U) ? (__mmask16)0xFFFFU
                             : (__mmask16)((1U << cnt) - 1U);
        uk[v] = gate_avx512_pub_load(pw[K - 1] + lo, pws[K - 1] + lo);
    }

    n_top = D / (size_t)K;
#    pragma GCC unroll 4
    for (r = 0; r < K; r++) {
        size_t idx = n_top * (size_t)K + (size_t)r;
        int e;
#    pragma GCC unroll 4
        for (v = 0; v < nv; v++) {
            acc[r][v] =
                (idx <= D) ? _mm512_maskz_loadu_epi32(
                                 km[v], H + idx * L + j0 + 16U * (size_t)v)
                           : _mm512_setzero_si512();
        }
#    pragma GCC unroll 3
        for (e = 0; e < ts; e++) {
            sacc[r][e] =
                (idx <= D) ? H[idx * L + j0 + 16U * (size_t)nv + (size_t)e]
                           : 0U;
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
                __m512i c = _mm512_maskz_loadu_epi32(
                    km[v], row + (size_t)r * L + 16U * (size_t)v);
                acc[r][v] = _mm512_add_epi32(
                    gate_avx512_shoup(acc[r][v], uk[v].b, uk[v].bs_e,
                                      uk[v].bs_o, v_q),
                    c);
            }
            {
                int e;
#    pragma GCC unroll 3
                for (e = 0; e < ts; e++) {
                    size_t sl = 16U * (size_t)nv + (size_t)e;
                    sacc[r][e] =
                        gate_shoup_scalar(sacc[r][e], pw[K - 1][sl],
                                          pws[K - 1][sl]) +
                        row[(size_t)r * L + sl];
                }
            }
        }
    }
    {
        int e;
        for (e = 0; e < ts; e++) {
            size_t sl = 16U * (size_t)nv + (size_t)e;
            uint32_t res = sacc[K - 1][e];
            for (r = K - 2; r >= 0; r--) {
                uint32_t c =
                    gate_csubq_scalar(gate_csubq_scalar(sacc[r][e]));
                res = gate_csubq_scalar(
                    gate_shoup_scalar(res, pw[0][sl], pws[0][sl]));
                res = gate_csubq_scalar(res + c);
            }
            if (K == 1) {
                res = gate_csubq_scalar(gate_csubq_scalar(res));
            }
            out[j0 + sl] = res;
        }
    }

    /* res = C_{K-1}; res = res * u + C_r for r = K-2 .. 0. */
#    pragma GCC unroll 4
    for (v = 0; v < nv; v++) {
        size_t lo = (size_t)v * 16U;
        gate_avx512_pub_t u1 =
            gate_avx512_pub_load(pw[0] + lo, pws[0] + lo);
        __m512i res = acc[K - 1][v];
        for (r = K - 2; r >= 0; r--) {
            __m512i c =
                gate_avx512_csubq(gate_avx512_csubq(acc[r][v], v_q), v_q);
            res = gate_avx512_csubq(
                gate_avx512_shoup(res, u1.b, u1.bs_e, u1.bs_o, v_q), v_q);
            res = gate_avx512_csubq(_mm512_add_epi32(res, c), v_q);
        }
        if (K == 1) {
            res = gate_avx512_csubq(gate_avx512_csubq(res, v_q), v_q);
        }
        _mm512_mask_storeu_epi32(out + j0 + lo, km[v], res);
    }
}

static int gate_avx512_kernel_sel(void)
{
    static int sel = -1;
    if (sel < 0) {
        /*
         * SIEVE_GATE_KERNEL: 0 = plain Horner, 1 = split Horner with the
         * default split factor, 2 to 4 = split factor forced.
         */
        const char *env = getenv("SIEVE_GATE_KERNEL");
        sel = 1;
        if (env != NULL && env[0] >= '0' && env[0] <= '4') {
            sel = env[0] - '0';
        }
    }
    return sel;
}

static void gate_eval_horner_avx512_plain(uint32_t *out, const uint32_t *H,
                                          const uint32_t *u, size_t D,
                                          size_t L);

void gate_eval_horner_avx512(uint32_t *out, const uint32_t *H,
                             const uint32_t *u, size_t D, size_t L)
{
    size_t j;
    int sel = gate_avx512_kernel_sel();

    if (L == 0) {
        return;
    }
    if (D < 4U || sel == 0) {
        gate_eval_horner_avx512_plain(out, H, u, D, L);
        return;
    }
    for (j = 0; j < L; j += 64U) {
        size_t rem = (L - j > 64U) ? 64U : (L - j);
        size_t full = rem / 16U, tail = rem % 16U;
        size_t nvec;
        int ts = 0, k;
        /* 1-3 leftover slots after full vectors run as scalar chains. */
        if (full >= 2U && full <= 3U && tail >= 1U && tail <= 3U) {
            nvec = full;
            ts = (int)tail;
        } else {
            nvec = (rem + 15U) / 16U;
        }
        k = (sel >= 2) ? sel : ((nvec >= 4U) ? 2 : 3);
#    define GATE_SPLIT_CASE(NV, KK, TS)                                   \
        if (nvec == (NV) && k == (KK) && ts == (TS)) {                    \
            gate_avx512_split(out, H, u, D, L, j, rem, (NV), (KK), (TS)); \
            continue;                                                     \
        }
        GATE_SPLIT_CASE(1, 2, 0)
        GATE_SPLIT_CASE(1, 3, 0)
        GATE_SPLIT_CASE(1, 4, 0)
        GATE_SPLIT_CASE(2, 2, 0)
        GATE_SPLIT_CASE(2, 3, 0)
        GATE_SPLIT_CASE(2, 4, 0)
        GATE_SPLIT_CASE(3, 2, 0)
        GATE_SPLIT_CASE(3, 3, 0)
        GATE_SPLIT_CASE(3, 4, 0)
        GATE_SPLIT_CASE(4, 2, 0)
        GATE_SPLIT_CASE(4, 3, 0)
        GATE_SPLIT_CASE(4, 4, 0)
        GATE_SPLIT_CASE(2, 2, 1)
        GATE_SPLIT_CASE(2, 3, 1)
        GATE_SPLIT_CASE(2, 4, 1)
        GATE_SPLIT_CASE(2, 2, 2)
        GATE_SPLIT_CASE(2, 3, 2)
        GATE_SPLIT_CASE(2, 4, 2)
        GATE_SPLIT_CASE(2, 2, 3)
        GATE_SPLIT_CASE(2, 3, 3)
        GATE_SPLIT_CASE(2, 4, 3)
        GATE_SPLIT_CASE(3, 2, 1)
        GATE_SPLIT_CASE(3, 3, 1)
        GATE_SPLIT_CASE(3, 4, 1)
        GATE_SPLIT_CASE(3, 2, 2)
        GATE_SPLIT_CASE(3, 3, 2)
        GATE_SPLIT_CASE(3, 4, 2)
        GATE_SPLIT_CASE(3, 2, 3)
        GATE_SPLIT_CASE(3, 3, 3)
        GATE_SPLIT_CASE(3, 4, 3)
#    undef GATE_SPLIT_CASE
    }
}

static void gate_eval_horner_avx512_plain(uint32_t *out, const uint32_t *H,
                                          const uint32_t *u, size_t D,
                                          size_t L)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    uint32_t u_mont_buf[64];
    size_t j = 0;

    if (L == 0) {
        return;
    }
    if (D == 0) {
        memcpy(out, H, L * sizeof(uint32_t));
        return;
    }

    for (; j < L; j += 64) {
        size_t rem = (L - j > 64U) ? 64U : (L - j);
        size_t s, step;
        const uint32_t *top = H + D * L + j;

        memset(u_mont_buf, 0, sizeof(u_mont_buf));
        for (s = 0; s < rem; s++) {
            u_mont_buf[s] = fq_to_mont(u[j + s]);
        }

        if (rem <= 16U) {
            __mmask16 k0 = (rem == 16U) ? (__mmask16)0xFFFFU
                                        : (__mmask16)((1U << rem) - 1U);
            __m512i u0 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 0));
            __m512i a0 = _mm512_maskz_loadu_epi32(k0, top + 0);

            for (step = D; step > 0; step--) {
                const uint32_t *row = H + (step - 1U) * L + j;
                a0 = gate_avx512_step(
                    a0, u0, _mm512_maskz_loadu_epi32(k0, row + 0), v_qinv,
                    v_q);
            }
            _mm512_mask_storeu_epi32(out + j + 0, k0,
                                     gate_avx512_canon(a0, v_q));
        } else if (rem <= 32U) {
            __mmask16 k1 = (rem == 32U)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (rem - 16U)) - 1U);
            __m512i u0 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 0));
            __m512i u1 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 16));
            __m512i a0 = _mm512_loadu_si512((const void *)(top + 0));
            __m512i a1 = _mm512_maskz_loadu_epi32(k1, top + 16);

            for (step = D; step > 0; step--) {
                const uint32_t *row = H + (step - 1U) * L + j;
                a0 = gate_avx512_step(
                    a0, u0, _mm512_loadu_si512((const void *)(row + 0)),
                    v_qinv, v_q);
                a1 = gate_avx512_step(
                    a1, u1, _mm512_maskz_loadu_epi32(k1, row + 16), v_qinv,
                    v_q);
            }
            _mm512_storeu_si512((void *)(out + j + 0),
                                gate_avx512_canon(a0, v_q));
            _mm512_mask_storeu_epi32(out + j + 16, k1,
                                     gate_avx512_canon(a1, v_q));
        } else if (rem <= 48U) {
            /* Covers ML-DSA-44 (L=47) and ML-DSA-87 (L=46) in 3 ZMM regs.
             */
            __mmask16 k2 = (rem == 48U)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (rem - 32U)) - 1U);
            __m512i u0 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 0));
            __m512i u1 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 16));
            __m512i u2 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 32));
            __m512i a0 = _mm512_loadu_si512((const void *)(top + 0));
            __m512i a1 = _mm512_loadu_si512((const void *)(top + 16));
            __m512i a2 = _mm512_maskz_loadu_epi32(k2, top + 32);

            for (step = D; step > 0; step--) {
                const uint32_t *row = H + (step - 1U) * L + j;
                a0 = gate_avx512_step(
                    a0, u0, _mm512_loadu_si512((const void *)(row + 0)),
                    v_qinv, v_q);
                a1 = gate_avx512_step(
                    a1, u1, _mm512_loadu_si512((const void *)(row + 16)),
                    v_qinv, v_q);
                a2 = gate_avx512_step(
                    a2, u2, _mm512_maskz_loadu_epi32(k2, row + 32), v_qinv,
                    v_q);
            }
            _mm512_storeu_si512((void *)(out + j + 0),
                                gate_avx512_canon(a0, v_q));
            _mm512_storeu_si512((void *)(out + j + 16),
                                gate_avx512_canon(a1, v_q));
            _mm512_mask_storeu_epi32(out + j + 32, k2,
                                     gate_avx512_canon(a2, v_q));
        } else {
            /* Covers ML-DSA-65 (L=49) up to L=64 in 4 ZMM regs. */
            __mmask16 k3 = (rem == 64U)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (rem - 48U)) - 1U);
            __m512i u0 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 0));
            __m512i u1 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 16));
            __m512i u2 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 32));
            __m512i u3 =
                _mm512_loadu_si512((const void *)(u_mont_buf + 48));
            __m512i a0 = _mm512_loadu_si512((const void *)(top + 0));
            __m512i a1 = _mm512_loadu_si512((const void *)(top + 16));
            __m512i a2 = _mm512_loadu_si512((const void *)(top + 32));
            __m512i a3 = _mm512_maskz_loadu_epi32(k3, top + 48);

            for (step = D; step > 0; step--) {
                const uint32_t *row = H + (step - 1U) * L + j;
                a0 = gate_avx512_step(
                    a0, u0, _mm512_loadu_si512((const void *)(row + 0)),
                    v_qinv, v_q);
                a1 = gate_avx512_step(
                    a1, u1, _mm512_loadu_si512((const void *)(row + 16)),
                    v_qinv, v_q);
                a2 = gate_avx512_step(
                    a2, u2, _mm512_loadu_si512((const void *)(row + 32)),
                    v_qinv, v_q);
                a3 = gate_avx512_step(
                    a3, u3, _mm512_maskz_loadu_epi32(k3, row + 48), v_qinv,
                    v_q);
            }
            _mm512_storeu_si512((void *)(out + j + 0),
                                gate_avx512_canon(a0, v_q));
            _mm512_storeu_si512((void *)(out + j + 16),
                                gate_avx512_canon(a1, v_q));
            _mm512_storeu_si512((void *)(out + j + 32),
                                gate_avx512_canon(a2, v_q));
            _mm512_mask_storeu_epi32(out + j + 48, k3,
                                     gate_avx512_canon(a3, v_q));
        }
    }
}

#endif /* __x86_64__ */
