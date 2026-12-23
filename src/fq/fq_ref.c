/*
 * Portable C11 reference implementation of F_q scalar and vector kernels.
 *
 * Lazy 64-bit accumulation bound proof (used across ref, AVX2, AVX-512,
 * NEON): Let q = 8380417 = 2^23 - 2^13 + 1 and R = 2^32. Pre-scaling each
 * scalar coefficient lambda_i in [0, q) into Montgomery form lam_mont[i] =
 * (lambda_i * R) mod q in [0, q - 1] ensures every product lam_mont[i] *
 * vecs[i][j] with vecs[i][j] in [0, q - 1] satisfies: 0 <= lam_mont[i] *
 * vecs[i][j] <= (q - 1)^2 = 70,231,372,333,056 < 2^46. Summing up to B =
 * 256 terms (which covers all Shamir reconstructions with k <= 255 in a
 * single unreduced pass) yields an accumulator S satisfying: 0 <= S <= 256
 * * (q - 1)^2 = 17,979,231,317,262,336 < 2^31 * q       =
 * 17,996,808,470,921,216 < 2^54           < INT64_MAX. Applying signed
 * Montgomery reduction with QINV = 58728449 (q * QINV == 1 mod 2^32) sets
 * t = (int32_t)((uint32_t)S * QINV) in [-2^31, 2^31 - 1] and r = (S - t *
 * q) / 2^32, which satisfies: r <= (256 * (q - 1)^2 + 2^31 * q) / 2^32 =
 * 8,376,324 < q, r >= -(2^31 - 1) * q / 2^32              = -4,190,209 >
 * -q. Thus r lies strictly in (-q, q) and r == S * R^{-1} == sum_i
 * lambda_i * vecs[i][j] (mod q). One conditional addition of q when r < 0
 * produces the unique canonical representative in [0, q). For arbitrary k
 * > 256, we fold chunks of 256 terms into the running canonical output.
 */

#include <stdlib.h>
#include <string.h>

#include "fq.h"

static inline uint32_t mont_mul_internal(uint32_t a, uint32_t b)
{
    int64_t prod = (int64_t)a * (int64_t)b;
    return fq_montgomery_reduce_canon(prod);
}

static inline uint32_t mont_sq_n(uint32_t x, unsigned int n)
{
    unsigned int i;
    for (i = 0; i < n; i++) {
        x = mont_mul_internal(x, x);
    }
    return x;
}

/*
 * Constant-time Fermat inversion a^{q - 2} mod q.
 * Since q - 2 = 8380415 = (2^9 - 1) * 2^14 + (2^13 - 1),
 * we build a^{2^k - 1} in the Montgomery domain for k = 1, 2, 4, 8, 9, 13
 * in 26 squarings and 6 multiplications. When a == 0, 0^{q - 2} = 0.
 */
uint32_t fq_inv(uint32_t a)
{
    uint32_t x1 = fq_to_mont(a);
    uint32_t x2 = mont_mul_internal(mont_sq_n(x1, 1), x1);
    uint32_t x4 = mont_mul_internal(mont_sq_n(x2, 2), x2);
    uint32_t x8 = mont_mul_internal(mont_sq_n(x4, 4), x4);
    uint32_t x9 = mont_mul_internal(mont_sq_n(x8, 1), x1);
    uint32_t x13 = mont_mul_internal(mont_sq_n(x9, 4), x4);
    uint32_t res_mont = mont_mul_internal(mont_sq_n(x9, 14), x13);
    return fq_montgomery_reduce_canon((int64_t)res_mont);
}

void fq_batch_inv(uint32_t *out, const uint32_t *in, size_t n)
{
    uint32_t stack_buf[256];
    uint32_t *prefix = stack_buf;
    uint32_t *saved_in = NULL;
    const uint32_t *src = in;
    size_t i;
    uint32_t acc;

    if (n == 0) {
        return;
    }

    if (n > 256) {
        prefix = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (prefix == NULL) {
            for (i = 0; i < n; i++) {
                out[i] = fq_inv(in[i]);
            }
            return;
        }
    }

    if (out == in) {
        saved_in = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (saved_in == NULL) {
            if (prefix != stack_buf) {
                free(prefix);
            }
            for (i = 0; i < n; i++) {
                out[i] = fq_inv(out[i]);
            }
            return;
        }
        memcpy(saved_in, in, n * sizeof(uint32_t));
        src = saved_in;
    }

    if (n >= 64U) {
        size_t chunk = n / 8U;
        uint32_t acc8[8] = {1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U};
        uint32_t inv8[8];
        size_t s, k;

        for (k = 0; k < chunk; k++) {
            for (s = 0; s < 8U; s++) {
                size_t pos = s * chunk + k;
                uint32_t v = src[pos];
                uint32_t is_z = (uint32_t)((v | (0U - v)) >> 31) ^ 1U;
                prefix[pos] = acc8[s];
                acc8[s] = fq_mul(acc8[s], v + is_z);
            }
        }
        acc = acc8[7];
        for (i = 8U * chunk; i < n; i++) {
            uint32_t v = src[i];
            uint32_t is_z = (uint32_t)((v | (0U - v)) >> 31) ^ 1U;
            prefix[i] = acc;
            acc = fq_mul(acc, v + is_z);
        }
        acc8[7] = acc;
        fq_batch_inv(inv8, acc8, 8U);
        acc = inv8[7];
        for (i = n; i > 8U * chunk; i--) {
            size_t idx = i - 1U;
            uint32_t v = src[idx];
            uint32_t nz_m = 0U - ((v | (0U - v)) >> 31);
            out[idx] = fq_mul(acc, prefix[idx]) & nz_m;
            acc = fq_mul(acc, v + (1U & ~nz_m));
        }
        inv8[7] = acc;
        for (k = chunk; k > 0U; k--) {
            size_t off = k - 1U;
            for (s = 0; s < 8U; s++) {
                size_t idx = s * chunk + off;
                uint32_t v = src[idx];
                uint32_t nz_m = 0U - ((v | (0U - v)) >> 31);
                out[idx] = fq_mul(inv8[s], prefix[idx]) & nz_m;
                inv8[s] = fq_mul(inv8[s], v + (1U & ~nz_m));
            }
        }
    } else {
        acc = 1U;
        for (i = 0; i < n; i++) {
            uint32_t v = src[i];
            uint32_t is_zero = (uint32_t)((v | (0U - v)) >> 31) ^ 1U;
            uint32_t nz_val = v + is_zero;
            prefix[i] = acc;
            acc = fq_mul(acc, nz_val);
        }

        acc = fq_inv(acc);

        for (i = n; i > 0; i--) {
            size_t idx = i - 1;
            uint32_t v = src[idx];
            uint32_t nz_mask = 0U - ((v | (0U - v)) >> 31);
            uint32_t inv_i = fq_mul(acc, prefix[idx]) & nz_mask;
            uint32_t nz_val = v + (1U & ~nz_mask);
            out[idx] = inv_i;
            acc = fq_mul(acc, nz_val);
        }
    }

    if (saved_in != NULL) {
        free(saved_in);
    }
    if (prefix != stack_buf) {
        free(prefix);
    }
}

void fq_vec_add_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m)
{
    size_t j;
    for (j = 0; j < m; j++) {
        out[j] = fq_add(a[j], b[j]);
    }
}

void fq_vec_sub_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m)
{
    size_t j;
    for (j = 0; j < m; j++) {
        out[j] = fq_sub(a[j], b[j]);
    }
}

void fq_vec_mul_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m)
{
    size_t j;
    for (j = 0; j < m; j++) {
        out[j] = fq_mul(a[j], b[j]);
    }
}

void fq_vec_axpy_ref(uint32_t *y, uint32_t a, const uint32_t *x, size_t m)
{
    uint32_t a_mont = fq_to_mont(a);
    size_t j;
    for (j = 0; j < m; j++) {
        uint32_t prod =
            fq_montgomery_reduce_canon((int64_t)a_mont * (int64_t)x[j]);
        y[j] = fq_add(y[j], prod);
    }
}

void fq_vec_lincomb_ref(uint32_t *out, const uint32_t *coeffs,
                        const uint32_t *const *vecs, size_t k, size_t m)
{
    uint32_t lam_mont[FQ_LAZY_MAX_TERMS];
    size_t base;
    size_t j;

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
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            lam_mont[i] = fq_to_mont(coeffs[base + i]);
        }
        for (j = 0; j < m; j++) {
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

uint32_t fq_vec_dot_ref(const uint32_t *a, const uint32_t *b, size_t m)
{
    uint32_t total = 0U;
    size_t base;

    for (base = 0; base < m; base += FQ_LAZY_MAX_TERMS) {
        size_t blk = m - base;
        int64_t acc = 0;
        size_t i;
        uint32_t part;
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            acc += (int64_t)a[base + i] * (int64_t)b[base + i];
        }
        /*
         * Here a[i], b[i] are NOT pre-scaled by R, so Montgomery reduction
         * multiplies by R^{-1}; scaling once by R^2 mod q recovers the
         * exact canonical sum modulo q.
         */
        part = fq_montgomery_reduce_canon(acc);
        part = fq_montgomery_reduce_canon((int64_t)part *
                                          (int64_t)FQ_R2_MOD_Q);
        total = fq_add(total, part);
    }
    return total;
}

static inline void fq4_precomp_step_ref(uint32_t sm[7],
                                        const uint32_t s[4])
{
    sm[0] = fq_to_mont(s[0]);
    sm[1] = fq_to_mont(s[1]);
    sm[2] = fq_to_mont(s[2]);
    sm[3] = fq_to_mont(s[3]);
    sm[4] = fq_to_mont(fq_mul(s[1], 5U));
    sm[5] = fq_to_mont(fq_mul(s[2], 5U));
    sm[6] = fq_to_mont(fq_mul(s[3], 5U));
}

static inline void fq4_mul_step_ref(uint32_t out[4], const uint32_t a[4],
                                    const uint32_t sm[7])
{
    int64_t a0 = (int64_t)a[0];
    int64_t a1 = (int64_t)a[1];
    int64_t a2 = (int64_t)a[2];
    int64_t a3 = (int64_t)a[3];

    int64_t c0 = a0 * (int64_t)sm[0] + a1 * (int64_t)sm[6] +
                 a2 * (int64_t)sm[5] + a3 * (int64_t)sm[4];
    int64_t c1 = a0 * (int64_t)sm[1] + a1 * (int64_t)sm[0] +
                 a2 * (int64_t)sm[6] + a3 * (int64_t)sm[5];
    int64_t c2 = a0 * (int64_t)sm[2] + a1 * (int64_t)sm[1] +
                 a2 * (int64_t)sm[0] + a3 * (int64_t)sm[6];
    int64_t c3 = a0 * (int64_t)sm[3] + a1 * (int64_t)sm[2] +
                 a2 * (int64_t)sm[1] + a3 * (int64_t)sm[0];

    out[0] = fq_montgomery_reduce_canon(c0);
    out[1] = fq_montgomery_reduce_canon(c1);
    out[2] = fq_montgomery_reduce_canon(c2);
    out[3] = fq_montgomery_reduce_canon(c3);
}

void fq_vec_dot4_ref(uint32_t out[4], const uint32_t *const f_c[4],
                     const uint32_t *g_fq, size_t m)
{
    uint32_t tot0 = 0U, tot1 = 0U, tot2 = 0U, tot3 = 0U;
    size_t base;

    for (base = 0; base < m; base += FQ_LAZY_MAX_TERMS) {
        size_t blk = m - base;
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i;
        uint32_t p0, p1, p2, p3;
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            int64_t gv = (int64_t)g_fq[base + i];
            a0 += (int64_t)f_c[0][base + i] * gv;
            a1 += (int64_t)f_c[1][base + i] * gv;
            a2 += (int64_t)f_c[2][base + i] * gv;
            a3 += (int64_t)f_c[3][base + i] * gv;
        }
        p0 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a0) *
            (int64_t)FQ_R2_MOD_Q);
        p1 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a1) *
            (int64_t)FQ_R2_MOD_Q);
        p2 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a2) *
            (int64_t)FQ_R2_MOD_Q);
        p3 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a3) *
            (int64_t)FQ_R2_MOD_Q);
        tot0 = fq_add(tot0, p0);
        tot1 = fq_add(tot1, p1);
        tot2 = fq_add(tot2, p2);
        tot3 = fq_add(tot3, p3);
    }
    out[0] = tot0;
    out[1] = tot1;
    out[2] = tot2;
    out[3] = tot3;
}

void fq4_vec_dot_soa_ref(uint32_t out[4], const uint32_t *const f_c[4],
                         const uint32_t *const g_c[4], size_t m)
{
    uint32_t tot0 = 0U, tot1 = 0U, tot2 = 0U, tot3 = 0U;
    size_t base;

    /* 16 elements * 16*(q-1)^2 <= 256*(q-1)^2 < 2^31 * q. */
    for (base = 0; base < m; base += 16U) {
        size_t blk = m - base;
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i;
        uint32_t p0, p1, p2, p3;
        if (blk > 16U) {
            blk = 16U;
        }
        for (i = 0; i < blk; i++) {
            int64_t f0 = (int64_t)f_c[0][base + i];
            int64_t f1 = (int64_t)f_c[1][base + i];
            int64_t f2 = (int64_t)f_c[2][base + i];
            int64_t f3 = (int64_t)f_c[3][base + i];
            int64_t g0 = (int64_t)g_c[0][base + i];
            int64_t g1 = (int64_t)g_c[1][base + i];
            int64_t g2 = (int64_t)g_c[2][base + i];
            int64_t g3 = (int64_t)g_c[3][base + i];
            a0 += f0 * g0 + 5LL * (f1 * g3 + f2 * g2 + f3 * g1);
            a1 += f0 * g1 + f1 * g0 + 5LL * (f2 * g3 + f3 * g2);
            a2 += f0 * g2 + f1 * g1 + f2 * g0 + 5LL * (f3 * g3);
            a3 += f0 * g3 + f1 * g2 + f2 * g1 + f3 * g0;
        }
        p0 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a0) *
            (int64_t)FQ_R2_MOD_Q);
        p1 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a1) *
            (int64_t)FQ_R2_MOD_Q);
        p2 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a2) *
            (int64_t)FQ_R2_MOD_Q);
        p3 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a3) *
            (int64_t)FQ_R2_MOD_Q);
        tot0 = fq_add(tot0, p0);
        tot1 = fq_add(tot1, p1);
        tot2 = fq_add(tot2, p2);
        tot3 = fq_add(tot3, p3);
    }
    out[0] = tot0;
    out[1] = tot1;
    out[2] = tot2;
    out[3] = tot3;
}

void fq4_pow_dot_fq_ref(uint32_t out[4], const uint32_t start_pow[4],
                        const uint32_t step_coin[4], const uint32_t *vec,
                        size_t m, uint32_t next_pow_out[4])
{
    uint32_t cur[4] = {start_pow[0], start_pow[1], start_pow[2],
                       start_pow[3]};
    uint32_t sm[7];
    uint32_t tot0 = 0U, tot1 = 0U, tot2 = 0U, tot3 = 0U;
    size_t base;

    fq4_precomp_step_ref(sm, step_coin);

    for (base = 0; base < m; base += FQ_LAZY_MAX_TERMS) {
        size_t blk = m - base;
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i;
        uint32_t p0, p1, p2, p3;
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            int64_t v = (int64_t)vec[base + i];
            a0 += (int64_t)cur[0] * v;
            a1 += (int64_t)cur[1] * v;
            a2 += (int64_t)cur[2] * v;
            a3 += (int64_t)cur[3] * v;
            fq4_mul_step_ref(cur, cur, sm);
        }
        p0 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a0) *
            (int64_t)FQ_R2_MOD_Q);
        p1 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a1) *
            (int64_t)FQ_R2_MOD_Q);
        p2 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a2) *
            (int64_t)FQ_R2_MOD_Q);
        p3 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a3) *
            (int64_t)FQ_R2_MOD_Q);
        tot0 = fq_add(tot0, p0);
        tot1 = fq_add(tot1, p1);
        tot2 = fq_add(tot2, p2);
        tot3 = fq_add(tot3, p3);
    }
    out[0] = tot0;
    out[1] = tot1;
    out[2] = tot2;
    out[3] = tot3;
    if (next_pow_out != NULL) {
        next_pow_out[0] = cur[0];
        next_pow_out[1] = cur[1];
        next_pow_out[2] = cur[2];
        next_pow_out[3] = cur[3];
    }
}

void fq4_delin_scalars_ref(uint32_t *x_out[4], uint32_t z_out[4],
                           const uint32_t start_pow[4],
                           const uint32_t step_coin[4],
                           const uint32_t *x_in, const uint32_t *z_in,
                           size_t m, uint32_t next_pow_out[4])
{
    uint32_t cur[4] = {start_pow[0], start_pow[1], start_pow[2],
                       start_pow[3]};
    uint32_t sm[7];
    uint32_t tot0 = 0U, tot1 = 0U, tot2 = 0U, tot3 = 0U;
    size_t base;

    fq4_precomp_step_ref(sm, step_coin);

    for (base = 0; base < m; base += FQ_LAZY_MAX_TERMS) {
        size_t blk = m - base;
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i;
        uint32_t p0, p1, p2, p3;
        if (blk > FQ_LAZY_MAX_TERMS) {
            blk = FQ_LAZY_MAX_TERMS;
        }
        for (i = 0; i < blk; i++) {
            size_t idx = base + i;
            uint32_t xm = fq_to_mont(x_in[idx]);
            int64_t zv = (int64_t)z_in[idx];
            x_out[0][idx] = mont_mul_internal(cur[0], xm);
            x_out[1][idx] = mont_mul_internal(cur[1], xm);
            x_out[2][idx] = mont_mul_internal(cur[2], xm);
            x_out[3][idx] = mont_mul_internal(cur[3], xm);
            a0 += (int64_t)cur[0] * zv;
            a1 += (int64_t)cur[1] * zv;
            a2 += (int64_t)cur[2] * zv;
            a3 += (int64_t)cur[3] * zv;
            fq4_mul_step_ref(cur, cur, sm);
        }
        p0 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a0) *
            (int64_t)FQ_R2_MOD_Q);
        p1 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a1) *
            (int64_t)FQ_R2_MOD_Q);
        p2 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a2) *
            (int64_t)FQ_R2_MOD_Q);
        p3 = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon(a3) *
            (int64_t)FQ_R2_MOD_Q);
        tot0 = fq_add(tot0, p0);
        tot1 = fq_add(tot1, p1);
        tot2 = fq_add(tot2, p2);
        tot3 = fq_add(tot3, p3);
    }
    z_out[0] = tot0;
    z_out[1] = tot1;
    z_out[2] = tot2;
    z_out[3] = tot3;
    if (next_pow_out != NULL) {
        next_pow_out[0] = cur[0];
        next_pow_out[1] = cur[1];
        next_pow_out[2] = cur[2];
        next_pow_out[3] = cur[3];
    }
}

void fq_ntt_16_stages_ref(uint32_t *tile, size_t n_slots,
                          const uint32_t *twiddles_mont)
{
    size_t len, start, j, lane;

    for (len = 1U; len < n_slots; len <<= 1U) {
        const uint32_t *tw = twiddles_mont + (len - 1U);
        for (start = 0U; start < n_slots; start += 2U * len) {
            uint32_t *u0 = tile + start * FQ_NTT_TILE_W;
            uint32_t *v0 = tile + (start + len) * FQ_NTT_TILE_W;
            for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                uint32_t u = u0[lane];
                uint32_t v = v0[lane];
                u0[lane] = fq_add(u, v);
                v0[lane] = fq_sub(u, v);
            }
            for (j = 1U; j < len; j++) {
                uint32_t wm = tw[j];
                uint32_t *up = tile + (start + j) * FQ_NTT_TILE_W;
                uint32_t *vp = tile + (start + len + j) * FQ_NTT_TILE_W;
                for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                    uint32_t u = up[lane];
                    uint32_t t = mont_mul_internal(vp[lane], wm);
                    up[lane] = fq_add(u, t);
                    vp[lane] = fq_sub(u, t);
                }
            }
        }
    }
}

void fq_vec_pow_512_1023_ref(uint32_t *r0_out, uint32_t *t0_out,
                             const uint32_t *v_in, size_t m)
{
    size_t i;
    for (i = 0; i < m; i++) {
        uint32_t v = v_in[i];
        uint32_t x1 = fq_to_mont(v);
        uint32_t x2 = mont_mul_internal(x1, x1);
        uint32_t x3 = mont_mul_internal(x2, x1);
        uint32_t x6 = mont_sq_n(x3, 1U);
        uint32_t x12 = mont_sq_n(x6, 1U);
        uint32_t x15 = mont_mul_internal(x12, x3);
        uint32_t x240 = mont_sq_n(x15, 4U);
        uint32_t x255 = mont_mul_internal(x240, x15);
        uint32_t x510 = mont_mul_internal(x255, x255);
        uint32_t x511 = mont_mul_internal(x510, x1);
        uint32_t r0 = mont_mul_internal(x511, v);
        uint32_t t0 = mont_mul_internal(x511, r0);
        r0_out[i] = r0;
        t0_out[i] = t0;
    }
}

void fq_ntt_16_scale_twist_ref(uint32_t *coeffs_dst, size_t dst_stride,
                               uint32_t *twisted_br_out,
                               const uint32_t *intt_tile, size_t kappa,
                               size_t valid_w, uint32_t inv_kappa_mont,
                               const uint32_t *twist_mont,
                               const size_t *bitrev)
{
    size_t u, lane;
    if (coeffs_dst == NULL) {
        for (u = 0U; u < kappa; u++) {
            const uint32_t *src = intt_tile + u * FQ_NTT_TILE_W;
            uint32_t *tdst = twisted_br_out + bitrev[u] * FQ_NTT_TILE_W;
            uint32_t comb_m =
                mont_mul_internal(inv_kappa_mont, twist_mont[u]);
            for (lane = 0U; lane < valid_w; lane++) {
                tdst[lane] = mont_mul_internal(src[lane], comb_m);
            }
            for (; lane < FQ_NTT_TILE_W; lane++) {
                tdst[lane] = 0U;
            }
        }
        return;
    }
    for (u = 0U; u < kappa; u++) {
        const uint32_t *src = intt_tile + u * FQ_NTT_TILE_W;
        uint32_t *cdst = coeffs_dst + u * dst_stride;
        uint32_t *tdst = twisted_br_out + bitrev[u] * FQ_NTT_TILE_W;
        uint32_t tm = twist_mont[u];
        for (lane = 0U; lane < valid_w; lane++) {
            uint32_t cv = mont_mul_internal(src[lane], inv_kappa_mont);
            cdst[lane] = cv;
            tdst[lane] = mont_mul_internal(cv, tm);
        }
        for (; lane < FQ_NTT_TILE_W; lane++) {
            tdst[lane] = 0U;
        }
    }
}

void fq4_tile16_acc_fq_ref(uint64_t *acc_buf, const uint32_t *const tx[4],
                           const uint32_t *ty, size_t num_u,
                           size_t valid_w)
{
    size_t u, lane;
    for (u = 0U; u < num_u; u++) {
        const uint32_t *yp = ty + u * FQ_NTT_TILE_W;
        const uint32_t *x0 = tx[0] + u * FQ_NTT_TILE_W;
        const uint32_t *x1 = tx[1] + u * FQ_NTT_TILE_W;
        const uint32_t *x2 = tx[2] + u * FQ_NTT_TILE_W;
        const uint32_t *x3 = tx[3] + u * FQ_NTT_TILE_W;
        uint64_t *a0 = acc_buf + (u * 4U + 0U) * FQ_NTT_TILE_W;
        uint64_t *a1 = acc_buf + (u * 4U + 1U) * FQ_NTT_TILE_W;
        uint64_t *a2 = acc_buf + (u * 4U + 2U) * FQ_NTT_TILE_W;
        uint64_t *a3 = acc_buf + (u * 4U + 3U) * FQ_NTT_TILE_W;
        for (lane = 0U; lane < valid_w; lane++) {
            uint64_t yv = (uint64_t)yp[lane];
            a0[lane] += (uint64_t)x0[lane] * yv;
            a1[lane] += (uint64_t)x1[lane] * yv;
            a2[lane] += (uint64_t)x2[lane] * yv;
            a3[lane] += (uint64_t)x3[lane] * yv;
        }
    }
}

void fq4_tile16_flush_ref(uint32_t *local_c_flat, uint64_t *acc_buf,
                          size_t num_u)
{
    size_t idx, lane;
    for (idx = 0U; idx < num_u * 4U; idx++) {
        uint64_t *ac = acc_buf + idx * FQ_NTT_TILE_W;
        uint32_t sum_m = 0U;
        for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
            sum_m += fq_montgomery_reduce_canon((int64_t)ac[lane]);
            ac[lane] = 0ULL;
        }
        sum_m = fq_montgomery_reduce_canon((int64_t)sum_m *
                                           (int64_t)FQ_R2_MOD_Q);
        local_c_flat[idx] = fq_add(local_c_flat[idx], sum_m);
    }
}

void fq4_tile16_coset_acc_ref(uint64_t *acc4, const uint32_t *const tx[4],
                              const uint32_t *ty, size_t num_u,
                              size_t valid_w)
{
    size_t u, lane;
    for (u = 0U; u < num_u; u++) {
        const uint32_t *yp = ty + u * FQ_NTT_TILE_W;
        const uint32_t *x0 = tx[0] + u * FQ_NTT_TILE_W;
        const uint32_t *x1 = tx[1] + u * FQ_NTT_TILE_W;
        const uint32_t *x2 = tx[2] + u * FQ_NTT_TILE_W;
        const uint32_t *x3 = tx[3] + u * FQ_NTT_TILE_W;
        uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
        for (lane = 0U; lane < valid_w; lane++) {
            uint64_t yv = (uint64_t)yp[lane];
            s0 += (uint64_t)x0[lane] * yv;
            s1 += (uint64_t)x1[lane] * yv;
            s2 += (uint64_t)x2[lane] * yv;
            s3 += (uint64_t)x3[lane] * yv;
        }
        acc4[4U * u + 0U] += s0;
        acc4[4U * u + 1U] += s1;
        acc4[4U * u + 2U] += s2;
        acc4[4U * u + 3U] += s3;
    }
}

void fq4_tile16_acc4_flush_ref(uint32_t *dst_flat, uint64_t *acc4,
                               size_t num_u)
{
    size_t idx;
    for (idx = 0U; idx < num_u * 4U; idx++) {
        uint32_t red = fq_montgomery_reduce_canon((int64_t)acc4[idx]);
        acc4[idx] = 0ULL;
        red = fq_montgomery_reduce_canon((int64_t)red *
                                         (int64_t)FQ_R2_MOD_Q);
        dst_flat[idx] = fq_add(dst_flat[idx], red);
    }
}

void fq4_tile16_sub_scalar_acc_ref(uint64_t *const *acc4_reps,
                                   const uint32_t *const *r_lanes_reps,
                                   size_t num_reps, const uint32_t *x_tile,
                                   size_t x_stride, const uint32_t *y_tile,
                                   size_t y_stride, size_t num_u,
                                   size_t valid_w)
{
    size_t u, lane, rep;
    for (u = 0U; u < num_u; u++) {
        const uint32_t *xp = x_tile + u * x_stride;
        const uint32_t *yp = y_tile + u * y_stride;
        uint32_t prod[FQ_NTT_TILE_W];
        for (lane = 0U; lane < valid_w; lane++) {
            prod[lane] = fq_mul(xp[lane], yp[lane]);
        }
        for (rep = 0U; rep < num_reps; rep++) {
            const uint32_t *rl = r_lanes_reps[rep];
            uint64_t *ac = acc4_reps[rep] + 4U * u;
            uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
            for (lane = 0U; lane < valid_w; lane++) {
                uint64_t pv = (uint64_t)prod[lane];
                s0 += (uint64_t)rl[0U * FQ_NTT_TILE_W + lane] * pv;
                s1 += (uint64_t)rl[1U * FQ_NTT_TILE_W + lane] * pv;
                s2 += (uint64_t)rl[2U * FQ_NTT_TILE_W + lane] * pv;
                s3 += (uint64_t)rl[3U * FQ_NTT_TILE_W + lane] * pv;
            }
            ac[0] += s0;
            ac[1] += s1;
            ac[2] += s2;
            ac[3] += s3;
        }
    }
}

void fq4_tile16_delin_br_ref(uint32_t *twork_br[4], const uint32_t *x_tile,
                             size_t x_stride, size_t full_rows,
                             size_t valid_w, const uint32_t r_lane_in[64],
                             const uint32_t step_rho[4],
                             const size_t *bitrev)
{
    uint32_t pm[4][FQ_NTT_TILE_W];
    int64_t sm[7];
    size_t u, lane, b;

    if (full_rows == 0U || valid_w == 0U) {
        return;
    }

    for (b = 0U; b < 4U; b++) {
        for (lane = 0U; lane < valid_w; lane++) {
            pm[b][lane] = fq_to_mont(r_lane_in[b * FQ_NTT_TILE_W + lane]);
        }
    }
    sm[0] = (int64_t)fq_to_mont(step_rho[0]);
    sm[1] = (int64_t)fq_to_mont(step_rho[1]);
    sm[2] = (int64_t)fq_to_mont(step_rho[2]);
    sm[3] = (int64_t)fq_to_mont(step_rho[3]);
    sm[4] = (int64_t)fq_to_mont(fq_mul(step_rho[1], 5U));
    sm[5] = (int64_t)fq_to_mont(fq_mul(step_rho[2], 5U));
    sm[6] = (int64_t)fq_to_mont(fq_mul(step_rho[3], 5U));

    for (u = 0U; u < full_rows; u++) {
        const uint32_t *xp = x_tile + u * x_stride;
        size_t dst_off = bitrev[u] * FQ_NTT_TILE_W;
        for (lane = 0U; lane < valid_w; lane++) {
            int64_t xv = (int64_t)xp[lane];
            int64_t a0 = (int64_t)pm[0][lane];
            int64_t a1 = (int64_t)pm[1][lane];
            int64_t a2 = (int64_t)pm[2][lane];
            int64_t a3 = (int64_t)pm[3][lane];
            twork_br[0][dst_off + lane] =
                fq_montgomery_reduce_canon(a0 * xv);
            twork_br[1][dst_off + lane] =
                fq_montgomery_reduce_canon(a1 * xv);
            twork_br[2][dst_off + lane] =
                fq_montgomery_reduce_canon(a2 * xv);
            twork_br[3][dst_off + lane] =
                fq_montgomery_reduce_canon(a3 * xv);
            if (u + 1U < full_rows) {
                pm[0][lane] = fq_montgomery_reduce_canon(
                    a0 * sm[0] + a1 * sm[6] + a2 * sm[5] + a3 * sm[4]);
                pm[1][lane] = fq_montgomery_reduce_canon(
                    a0 * sm[1] + a1 * sm[0] + a2 * sm[6] + a3 * sm[5]);
                pm[2][lane] = fq_montgomery_reduce_canon(
                    a0 * sm[2] + a1 * sm[1] + a2 * sm[0] + a3 * sm[6]);
                pm[3][lane] = fq_montgomery_reduce_canon(
                    a0 * sm[3] + a1 * sm[2] + a2 * sm[1] + a3 * sm[0]);
            }
        }
    }
}

void fq4_tile16_rowscale_br_ref(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t num_rows, size_t valid_w,
                                const uint8_t *row_uniform,
                                const uint32_t *row_rpow4,
                                const size_t *bitrev)
{
    size_t u, lane;
    for (u = 0U; u < num_rows; u++) {
        int64_t rm0, rm1, rm2, rm3;
        const uint32_t *xp;
        size_t dst_off;
        if (!row_uniform[u]) {
            continue;
        }
        rm0 = (int64_t)fq_to_mont(row_rpow4[4U * u + 0U]);
        rm1 = (int64_t)fq_to_mont(row_rpow4[4U * u + 1U]);
        rm2 = (int64_t)fq_to_mont(row_rpow4[4U * u + 2U]);
        rm3 = (int64_t)fq_to_mont(row_rpow4[4U * u + 3U]);
        xp = x_tile + u * x_stride;
        dst_off = bitrev[u] * FQ_NTT_TILE_W;
        for (lane = 0U; lane < valid_w; lane++) {
            int64_t xv = (int64_t)xp[lane];
            twork_br[0][dst_off + lane] =
                fq_montgomery_reduce_canon(xv * rm0);
            twork_br[1][dst_off + lane] =
                fq_montgomery_reduce_canon(xv * rm1);
            twork_br[2][dst_off + lane] =
                fq_montgomery_reduce_canon(xv * rm2);
            twork_br[3][dst_off + lane] =
                fq_montgomery_reduce_canon(xv * rm3);
        }
    }
}

void fq_tile16_fold_multi_ref(uint32_t *const *outs, size_t out_offset,
                              const uint32_t *weights,
                              size_t weight_stride, size_t num_outs,
                              const uint32_t *tile, size_t tile_stride,
                              size_t num_rows, size_t valid_w)
{
    size_t k, lane, u0, u;

    for (k = 0U; k < num_outs; k++) {
        uint32_t *dst = outs[k] + out_offset;
        for (lane = 0U; lane < valid_w; lane++) {
            dst[lane] = 0U;
        }
    }
    if (num_rows == 0U || valid_w == 0U || num_outs == 0U) {
        return;
    }

    for (u0 = 0U; u0 < num_rows; u0 += FQ_LAZY_MAX_TERMS) {
        size_t u_end = u0 + FQ_LAZY_MAX_TERMS;
        if (u_end > num_rows) {
            u_end = num_rows;
        }
        for (k = 0U; k < num_outs; k++) {
            uint64_t acc[FQ_NTT_TILE_W] = {0};
            const uint32_t *wk = weights + k * weight_stride;
            uint32_t *dst = outs[k] + out_offset;
            for (u = u0; u < u_end; u++) {
                uint64_t wv = (uint64_t)wk[u];
                const uint32_t *tp = tile + u * tile_stride;
                for (lane = 0U; lane < valid_w; lane++) {
                    acc[lane] += wv * (uint64_t)tp[lane];
                }
            }
            for (lane = 0U; lane < valid_w; lane++) {
                uint32_t red =
                    fq_montgomery_reduce_canon((int64_t)acc[lane]);
                red = fq_montgomery_reduce_canon((int64_t)red *
                                                 (int64_t)FQ_R2_MOD_Q);
                dst[lane] = fq_add(dst[lane], red);
            }
        }
    }
}

void fq4_tile16_tabscale_br_ref(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t num_rows, size_t valid_w,
                                const uint32_t *wtab, const size_t *bitrev)
{
    size_t u, lane, b;
    for (u = 0U; u < num_rows; u++) {
        const uint32_t *xp = x_tile + u * x_stride;
        const uint32_t *wr = wtab + 8U * u * FQ_NTT_TILE_W;
        size_t dst_off = bitrev[u] * FQ_NTT_TILE_W;
        for (b = 0U; b < 4U; b++) {
            for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                twork_br[b][dst_off + lane] =
                    (lane < valid_w)
                        ? fq_montgomery_reduce_canon(
                              (int64_t)xp[lane] *
                              (int64_t)wr[b * FQ_NTT_TILE_W + lane])
                        : 0U;
            }
        }
    }
}

void fq4_mulc_matrix(uint32_t cmat[16], const uint32_t c[4])
{
    /*
     * Column i of the matrix is X^i * c reduced with X^4 = 5:
     * cmat[4 * b + i] = coefficient of s_i in limb b of s * c.
     */
    uint32_t col[4];
    size_t i, b;
    for (b = 0U; b < 4U; b++) {
        col[b] = c[b];
    }
    for (i = 0U; i < 4U; i++) {
        uint32_t top;
        for (b = 0U; b < 4U; b++) {
            cmat[4U * b + i] = fq_to_mont(col[b]);
        }
        top = col[3];
        col[3] = col[2];
        col[2] = col[1];
        col[1] = col[0];
        col[0] = fq_mul(top, 5U);
    }
}

void fq4_vec_mulc_add_ref(uint32_t *dst, const uint32_t *src, size_t m,
                          const uint32_t cmat[16])
{
    size_t k, b, i;
    for (k = 0U; k < m; k++) {
        uint32_t out[4];
        for (b = 0U; b < 4U; b++) {
            uint64_t acc = 0ULL;
            for (i = 0U; i < 4U; i++) {
                acc +=
                    (uint64_t)src[4U * k + i] * (uint64_t)cmat[4U * b + i];
            }
            out[b] = fq_add(dst[4U * k + b],
                            fq_montgomery_reduce_canon((int64_t)acc));
        }
        for (b = 0U; b < 4U; b++) {
            dst[4U * k + b] = out[b];
        }
    }
}

void fq_ntt_16_stages_twist_ref(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tw)
{
    size_t u, lane;
    fq_ntt_16_stages_ref(tile, n_slots, twiddles_mont);
    for (u = 0U; u < n_slots; u++) {
        uint32_t *dst = tw->dst_br + tw->bitrev[u] * FQ_NTT_TILE_W;
        for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
            dst[lane] =
                (lane < tw->valid_w)
                    ? mont_mul_internal(tile[u * FQ_NTT_TILE_W + lane],
                                        tw->row_mont[u])
                    : 0U;
        }
    }
}
