#include <pthread.h>
/*
 * Extension-field arithmetic over K = F_{q^4} = F_q[X] / (X^4 - 5),
 * runtime irreducibility verification, SIMD-accelerated SoA inner
 * products, L1/L2-tiled radix-2/4 coset NTT / INTT interpolation, and
 * Toeplitz-NTT / barycentric Lagrange helpers.
 */

#include <stdlib.h>
#include <string.h>

#include "mpc/mpc_internal.h"
#include "sieve_profile.h"

static uint32_t fq_pow_u64_local(uint32_t base, uint64_t exp)
{
    uint32_t res = 1U;
    uint32_t cur = base;

    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            res = fq_mul(res, cur);
        }
        cur = fq_mul(cur, cur);
        exp >>= 1U;
    }
    return res;
}

typedef struct {
    uint32_t bm[4];
    uint32_t bm5[3];
} fq4_mul_precomp_t;

static inline void fq4_precomp_init(fq4_mul_precomp_t *p, fq4_t b)
{
    p->bm[0] = fq_to_mont(b.c[0]);
    p->bm[1] = fq_to_mont(b.c[1]);
    p->bm[2] = fq_to_mont(b.c[2]);
    p->bm[3] = fq_to_mont(b.c[3]);
    p->bm5[0] = fq_to_mont(fq_mul(b.c[1], MPC_EXT_BETA));
    p->bm5[1] = fq_to_mont(fq_mul(b.c[2], MPC_EXT_BETA));
    p->bm5[2] = fq_to_mont(fq_mul(b.c[3], MPC_EXT_BETA));
}

static inline fq4_t fq4_mul_precomp(fq4_t a, const fq4_mul_precomp_t *p)
{
    int64_t a0 = (int64_t)a.c[0];
    int64_t a1 = (int64_t)a.c[1];
    int64_t a2 = (int64_t)a.c[2];
    int64_t a3 = (int64_t)a.c[3];
    fq4_t r;

    r.c[0] = fq_montgomery_reduce_canon(
        a0 * (int64_t)p->bm[0] + a1 * (int64_t)p->bm5[2] +
        a2 * (int64_t)p->bm5[1] + a3 * (int64_t)p->bm5[0]);
    r.c[1] = fq_montgomery_reduce_canon(
        a0 * (int64_t)p->bm[1] + a1 * (int64_t)p->bm[0] +
        a2 * (int64_t)p->bm5[2] + a3 * (int64_t)p->bm5[1]);
    r.c[2] = fq_montgomery_reduce_canon(
        a0 * (int64_t)p->bm[2] + a1 * (int64_t)p->bm[1] +
        a2 * (int64_t)p->bm[0] + a3 * (int64_t)p->bm5[2]);
    r.c[3] = fq_montgomery_reduce_canon(
        a0 * (int64_t)p->bm[3] + a1 * (int64_t)p->bm[2] +
        a2 * (int64_t)p->bm[1] + a3 * (int64_t)p->bm[0]);
    return r;
}

fq4_t fq4_mul(fq4_t a, fq4_t b)
{
    fq4_mul_precomp_t pb;
    fq4_precomp_init(&pb, b);
    return fq4_mul_precomp(a, &pb);
}

/*
 * Tower inversion in F_{q^4} = F_{q^2}[X] / (X^2 - Y) with Y = X^2 and
 * F_{q^2} = F_q[Y] / (Y^2 - 5):
 *   Write a = u + v * X with u = a_0 + a_2 * Y and v = a_1 + a_3 * Y.
 *   Compute Delta = u^2 - Y * v^2 = d_0 + d_1 * Y in F_{q^2}, invert Delta
 *   via a single F_q inversion of N(Delta) = d_0^2 - 5 * d_1^2, and return
 *   (u - v * X) * Delta^{-1}. Returns 0 when a == 0.
 */
fq4_t fq4_inv(fq4_t a)
{
    uint32_t u0 = a.c[0];
    uint32_t u1 = a.c[2];
    uint32_t v0 = a.c[1];
    uint32_t v1 = a.c[3];

    uint32_t u_sq0 =
        fq_add(fq_mul(u0, u0), fq_mul(MPC_EXT_BETA, fq_mul(u1, u1)));
    uint32_t u_sq1 = fq_add(fq_mul(u0, u1), fq_mul(u0, u1));

    uint32_t v_sq0 =
        fq_add(fq_mul(v0, v0), fq_mul(MPC_EXT_BETA, fq_mul(v1, v1)));
    uint32_t v_sq1 = fq_add(fq_mul(v0, v1), fq_mul(v0, v1));

    uint32_t d0 = fq_sub(u_sq0, fq_mul(MPC_EXT_BETA, v_sq1));
    uint32_t d1 = fq_sub(u_sq1, v_sq0);

    uint32_t norm =
        fq_sub(fq_mul(d0, d0), fq_mul(MPC_EXT_BETA, fq_mul(d1, d1)));
    uint32_t inv_norm = fq_inv(norm);

    uint32_t e0 = fq_mul(d0, inv_norm);
    uint32_t e1 = fq_mul(fq_neg(d1), inv_norm);

    uint32_t nv0 = fq_neg(v0);
    uint32_t nv1 = fq_neg(v1);

    fq4_t r;
    r.c[0] = fq_add(fq_mul(u0, e0), fq_mul(MPC_EXT_BETA, fq_mul(u1, e1)));
    r.c[2] = fq_add(fq_mul(u0, e1), fq_mul(u1, e0));
    r.c[1] =
        fq_add(fq_mul(nv0, e0), fq_mul(MPC_EXT_BETA, fq_mul(nv1, e1)));
    r.c[3] = fq_add(fq_mul(nv0, e1), fq_mul(nv1, e0));
    return r;
}

static void fq4_batch_inv_nonzero(fq4_t *out, const fq4_t *in, size_t n)
{
    fq4_t *prefix;
    fq4_t acc = fq4_one();
    size_t i;

    if (n == 0U) {
        return;
    }
    prefix = (fq4_t *)malloc(n * sizeof(fq4_t));
    if (prefix == NULL) {
        for (i = 0U; i < n; i++) {
            out[i] = fq4_inv(in[i]);
        }
        return;
    }
    for (i = 0U; i < n; i++) {
        prefix[i] = acc;
        acc = fq4_mul(acc, in[i]);
    }
    acc = fq4_inv(acc);
    for (i = n; i > 0U; i--) {
        size_t idx = i - 1U;
        fq4_t v = in[idx];
        out[idx] = fq4_mul(acc, prefix[idx]);
        acc = fq4_mul(acc, v);
    }
    free(prefix);
}

fq4_t fq4_pow_u64(fq4_t a, uint64_t exp)
{
    fq4_t res = fq4_one();
    fq4_t cur = a;

    while (exp > 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            res = fq4_mul(res, cur);
        }
        cur = fq4_mul(cur, cur);
        exp >>= 1U;
    }
    return res;
}

int fq4_verify_irreducible(void)
{
    uint32_t euler = fq_pow_u64_local(MPC_EXT_BETA, (FQ_Q - 1U) / 2U);
    fq4_t x_gen = {{0U, 1U, 0U, 0U}};
    fq4_t x_q;
    fq4_t x_q2;
    fq4_t x_q4;
    fq4_t diff1;
    fq4_t diff2;
    fq4_t one = fq4_one();

    if (euler != FQ_Q - 1U) {
        return 0;
    }

    x_q = fq4_pow_u64(x_gen, (uint64_t)FQ_Q);
    diff1 = fq4_sub(x_q, x_gen);
    if (fq4_is_zero(diff1) ||
        !fq4_eq(fq4_mul(diff1, fq4_inv(diff1)), one)) {
        return 0;
    }

    x_q2 = fq4_pow_u64(x_q, (uint64_t)FQ_Q);
    diff2 = fq4_sub(x_q2, x_gen);
    if (fq4_is_zero(diff2) ||
        !fq4_eq(fq4_mul(diff2, fq4_inv(diff2)), one)) {
        return 0;
    }

    x_q4 = fq4_pow_u64(x_q2, (uint64_t)FQ_Q * (uint64_t)FQ_Q);
    if (!fq4_eq(x_q4, x_gen)) {
        return 0;
    }
    return 1;
}

fq4_t fq4_soa_dot_fq(const uint32_t *const f_c[4], const uint32_t *g_fq,
                     size_t m)
{
    fq4_t r;
    if (m == 0U) {
        return fq4_zero();
    }
    fq_vec_dot4(r.c, f_c, g_fq, m);
    return r;
}

fq4_t fq4_soa_dot_fq4(const uint32_t *const f_c[4],
                      const uint32_t *const g_c[4], size_t m)
{
    fq4_t r;
    if (m == 0U) {
        return fq4_zero();
    }
    fq4_vec_dot_soa(r.c, f_c, g_c, m);
    return r;
}

void fq_coset_nodes(uint32_t *nodes_out, uint32_t *eta_miss_out,
                    size_t kappa)
{
    uint32_t omega =
        fq_pow_u64_local(MPC_OMEGA_8192, 8192ULL / (uint64_t)(2U * kappa));
    uint32_t zeta = fq_mul(omega, omega);
    uint32_t zp = 1U;
    size_t j;

    for (j = 0U; j < kappa; j++) {
        nodes_out[j] = zp;
        if (j + 1U < kappa) {
            nodes_out[kappa + j] = fq_mul(omega, zp);
        } else if (eta_miss_out != NULL) {
            *eta_miss_out = fq_mul(omega, zp);
        }
        zp = fq_mul(zp, zeta);
    }
}

/*
 * Precompute bit-reversal indices and stage-by-stage Montgomery twiddle
 * tables for a power-of-two radix-2 NTT of length `n_slots <= 8192`.
 */
static void ntt_precomp_tables(size_t *bitrev, uint32_t *tw_mont,
                               size_t n_slots, uint32_t root)
{
    size_t i, j = 0U, len;

    bitrev[0] = 0U;
    for (i = 1U; i < n_slots; i++) {
        size_t bit = n_slots >> 1U;
        while ((j & bit) != 0U) {
            j ^= bit;
            bit >>= 1U;
        }
        j ^= bit;
        bitrev[i] = j;
    }

    for (len = 1U; len < n_slots; len <<= 1U) {
        uint32_t *dst = tw_mont + (len - 1U);
        uint32_t step =
            fq_pow_u64_local(root, (uint64_t)(n_slots / (2U * len)));
        uint32_t w = 1U;
        for (i = 0U; i < len; i++) {
            dst[i] = fq_to_mont(w);
            w = fq_mul(w, step);
        }
    }
}

int fq_coset_interp_extrap(uint32_t *ext_out, uint32_t *coeffs_out,
                           const uint32_t *evals_in, size_t kappa,
                           size_t vec_len)
{
    uint32_t omega, zeta, inv_zeta, inv_kappa, inv_kappa_m;
    size_t *bitrev = NULL;
    uint32_t *tw_inv = NULL;
    uint32_t *tw_fwd = NULL;
    uint32_t *twist_m = NULL;
    uint32_t *tbuf1 = NULL;
    uint32_t *tbuf2 = NULL;
    uint32_t omega_pow;
    size_t u, c0;

    if (!mpc_is_ntt_kappa(kappa) || vec_len == 0U) {
        return -1;
    }

    bitrev = (size_t *)malloc(kappa * sizeof(size_t));
    tw_inv = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    tw_fwd = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    twist_m = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    tbuf1 = (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    tbuf2 = (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    if (!bitrev || !tw_inv || !tw_fwd || !twist_m || !tbuf1 || !tbuf2) {
        free(bitrev);
        free(tw_inv);
        free(tw_fwd);
        free(twist_m);
        free(tbuf1);
        free(tbuf2);
        return -1;
    }

    omega =
        fq_pow_u64_local(MPC_OMEGA_8192, 8192ULL / (uint64_t)(2U * kappa));
    zeta = fq_mul(omega, omega);
    inv_zeta = fq_inv(zeta);
    inv_kappa = fq_inv((uint32_t)kappa);
    inv_kappa_m = fq_to_mont(inv_kappa);

    ntt_precomp_tables(bitrev, tw_inv, kappa, inv_zeta);
    ntt_precomp_tables(bitrev, tw_fwd, kappa, zeta);

    omega_pow = 1U;
    for (u = 0U; u < kappa; u++) {
        twist_m[u] = fq_to_mont(omega_pow);
        omega_pow = fq_mul(omega_pow, omega);
    }

    for (c0 = 0U; c0 < vec_len; c0 += FQ_NTT_TILE_W) {
        size_t w = (vec_len - c0 < FQ_NTT_TILE_W) ? (vec_len - c0)
                                                  : FQ_NTT_TILE_W;
        if (w == FQ_NTT_TILE_W) {
            for (u = 0U; u < kappa; u++) {
                memcpy(tbuf1 + bitrev[u] * FQ_NTT_TILE_W,
                       evals_in + u * vec_len + c0,
                       FQ_NTT_TILE_W * sizeof(uint32_t));
            }
        } else {
            memset(tbuf1, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (u = 0U; u < kappa; u++) {
                memcpy(tbuf1 + bitrev[u] * FQ_NTT_TILE_W,
                       evals_in + u * vec_len + c0, w * sizeof(uint32_t));
            }
        }

        fq_ntt_16_stages(tbuf1, kappa, tw_inv);
        fq_ntt_16_scale_twist(coeffs_out + c0, vec_len, tbuf2, tbuf1,
                              kappa, w, inv_kappa_m, twist_m, bitrev);
        fq_ntt_16_stages(tbuf2, kappa, tw_fwd);

        for (u = 0U; u + 1U < kappa; u++) {
            memcpy(ext_out + u * vec_len + c0, tbuf2 + u * FQ_NTT_TILE_W,
                   w * sizeof(uint32_t));
        }
    }

    free(bitrev);
    free(tw_inv);
    free(tw_fwd);
    free(twist_m);
    free(tbuf1);
    free(tbuf2);
    return 0;
}

int mpc_coset_reduce_ip(fq4_t *local_c, uint32_t *x_io[4], int y_is_fq,
                        const uint32_t *y_fq_in, size_t m_cur,
                        uint32_t *y_cfs_fq_out, uint32_t *y_io4[4],
                        size_t kappa, size_t m_next)
{
    uint32_t omega, zeta, inv_zeta, inv_kappa_m;
    size_t km1 = kappa - 1U;
    size_t num_j = 2U * km1;
    size_t *bitrev = NULL;
    uint32_t *tw_inv = NULL;
    uint32_t *tw_fwd = NULL;
    uint32_t *twist_m = NULL;
    uint32_t *twork = NULL;
    uint32_t *tx_all = NULL;
    uint32_t *ty_all = NULL;
    uint64_t *acc_hi_fq = NULL;
    uint32_t *hi_flat = NULL;
    uint32_t *tx[4];
    uint32_t *ty[4];
    size_t y_comps = y_is_fq ? 1U : 4U;
    uint32_t omega_pow;
    size_t u, b, c0, tile_in_grp = 0U;

    if (!mpc_is_ntt_kappa(kappa) || m_next == 0U) {
        return -1;
    }

    for (u = 0U; u < num_j; u++) {
        local_c[u] = fq4_zero();
    }

    /* 1. Compute original-node inner products local_c[0 .. km1 - 1]
     *    directly on contiguous m_next rows via SIMD dot4 / dot_soa. */
    if (y_is_fq) {
        for (u = 0U; u < km1; u++) {
            size_t row_off = u * m_next;
            if (row_off >= m_cur) {
                break;
            }
            {
                size_t wy = (m_cur - row_off < m_next) ? (m_cur - row_off)
                                                       : m_next;
                const uint32_t *fx[4] = {
                    x_io[0] + row_off, x_io[1] + row_off,
                    x_io[2] + row_off, x_io[3] + row_off};
                local_c[u] = fq4_soa_dot_fq(fx, y_fq_in + row_off, wy);
            }
        }
    } else {
        for (u = 0U; u < km1; u++) {
            size_t row_off = u * m_next;
            const uint32_t *fx[4] = {x_io[0] + row_off, x_io[1] + row_off,
                                     x_io[2] + row_off, x_io[3] + row_off};
            const uint32_t *gy[4] = {
                y_io4[0] + row_off, y_io4[1] + row_off, y_io4[2] + row_off,
                y_io4[3] + row_off};
            local_c[u] = fq4_soa_dot_fq4(fx, gy, m_next);
        }
    }

    bitrev = (size_t *)malloc(kappa * sizeof(size_t));
    tw_inv = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    tw_fwd = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    twist_m = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    twork = (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    tx_all =
        (uint32_t *)malloc(4U * kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    ty_all = (uint32_t *)malloc(y_comps * kappa * FQ_NTT_TILE_W *
                                sizeof(uint32_t));
    if (y_is_fq) {
        acc_hi_fq =
            (uint64_t *)calloc(km1 * 4U * FQ_NTT_TILE_W, sizeof(uint64_t));
        hi_flat = (uint32_t *)calloc(km1 * 4U, sizeof(uint32_t));
    }

    if (!bitrev || !tw_inv || !tw_fwd || !twist_m || !twork || !tx_all ||
        !ty_all || (y_is_fq && (!acc_hi_fq || !hi_flat))) {
        free(bitrev);
        free(tw_inv);
        free(tw_fwd);
        free(twist_m);
        free(twork);
        free(tx_all);
        free(ty_all);
        free(acc_hi_fq);
        free(hi_flat);
        return -1;
    }

    for (b = 0U; b < 4U; b++) {
        tx[b] = tx_all + b * kappa * FQ_NTT_TILE_W;
        ty[b] = y_is_fq ? ty_all : (ty_all + b * kappa * FQ_NTT_TILE_W);
    }

    omega =
        fq_pow_u64_local(MPC_OMEGA_8192, 8192ULL / (uint64_t)(2U * kappa));
    zeta = fq_mul(omega, omega);
    inv_zeta = fq_inv(zeta);
    inv_kappa_m = fq_to_mont(fq_inv((uint32_t)kappa));

    ntt_precomp_tables(bitrev, tw_inv, kappa, inv_zeta);
    ntt_precomp_tables(bitrev, tw_fwd, kappa, zeta);

    omega_pow = 1U;
    for (u = 0U; u < kappa; u++) {
        twist_m[u] = fq_to_mont(omega_pow);
        omega_pow = fq_mul(omega_pow, omega);
    }

    for (c0 = 0U; c0 < m_next; c0 += FQ_NTT_TILE_W) {
        size_t w =
            (m_next - c0 < FQ_NTT_TILE_W) ? (m_next - c0) : FQ_NTT_TILE_W;

        for (b = 0U; b < 4U; b++) {
            uint32_t *xb = x_io[b];
            if (w == FQ_NTT_TILE_W) {
                for (u = 0U; u < kappa; u++) {
                    memcpy(twork + bitrev[u] * FQ_NTT_TILE_W,
                           xb + u * m_next + c0,
                           FQ_NTT_TILE_W * sizeof(uint32_t));
                }
            } else {
                memset(twork, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
                for (u = 0U; u < kappa; u++) {
                    memcpy(twork + bitrev[u] * FQ_NTT_TILE_W,
                           xb + u * m_next + c0, w * sizeof(uint32_t));
                }
            }

            fq_ntt_16_stages(twork, kappa, tw_inv);
            fq_ntt_16_scale_twist(xb + c0, m_next, tx[b], twork, kappa, w,
                                  inv_kappa_m, twist_m, bitrev);
            fq_ntt_16_stages(tx[b], kappa, tw_fwd);
        }

        if (y_is_fq) {
            const uint32_t *tx_c[4] = {tx[0], tx[1], tx[2], tx[3]};
            memset(twork, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (u = 0U; u < kappa; u++) {
                size_t row_off = u * m_next + c0;
                if (row_off >= m_cur) {
                    break;
                }
                {
                    size_t wy =
                        (m_cur - row_off < w) ? (m_cur - row_off) : w;
                    memcpy(twork + bitrev[u] * FQ_NTT_TILE_W,
                           y_fq_in + row_off, wy * sizeof(uint32_t));
                }
            }

            fq_ntt_16_stages(twork, kappa, tw_inv);
            fq_ntt_16_scale_twist(y_cfs_fq_out + c0, m_next, ty[0], twork,
                                  kappa, w, inv_kappa_m, twist_m, bitrev);
            fq_ntt_16_stages(ty[0], kappa, tw_fwd);

            fq4_tile16_acc_fq(acc_hi_fq, tx_c, ty[0], km1, w);
            tile_in_grp++;
            if (tile_in_grp == FQ_LAZY_MAX_TERMS ||
                c0 + FQ_NTT_TILE_W >= m_next) {
                fq4_tile16_flush(hi_flat, acc_hi_fq, km1);
                tile_in_grp = 0U;
            }
        } else {
            for (b = 0U; b < 4U; b++) {
                uint32_t *yb = y_io4[b];
                if (w == FQ_NTT_TILE_W) {
                    for (u = 0U; u < kappa; u++) {
                        memcpy(twork + bitrev[u] * FQ_NTT_TILE_W,
                               yb + u * m_next + c0,
                               FQ_NTT_TILE_W * sizeof(uint32_t));
                    }
                } else {
                    memset(twork, 0,
                           kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
                    for (u = 0U; u < kappa; u++) {
                        memcpy(twork + bitrev[u] * FQ_NTT_TILE_W,
                               yb + u * m_next + c0, w * sizeof(uint32_t));
                    }
                }

                fq_ntt_16_stages(twork, kappa, tw_inv);
                fq_ntt_16_scale_twist(yb + c0, m_next, ty[b], twork, kappa,
                                      w, inv_kappa_m, twist_m, bitrev);
                fq_ntt_16_stages(ty[b], kappa, tw_fwd);
            }

            for (u = 0U; u < km1; u++) {
                const uint32_t *fx_u[4] = {
                    tx[0] + u * FQ_NTT_TILE_W, tx[1] + u * FQ_NTT_TILE_W,
                    tx[2] + u * FQ_NTT_TILE_W, tx[3] + u * FQ_NTT_TILE_W};
                const uint32_t *gy_u[4] = {
                    ty[0] + u * FQ_NTT_TILE_W, ty[1] + u * FQ_NTT_TILE_W,
                    ty[2] + u * FQ_NTT_TILE_W, ty[3] + u * FQ_NTT_TILE_W};
                fq4_t prod = fq4_soa_dot_fq4(fx_u, gy_u, w);
                local_c[km1 + u] = fq4_add(local_c[km1 + u], prod);
            }
        }
    }

    if (y_is_fq) {
        for (u = 0U; u < km1; u++) {
            local_c[km1 + u].c[0] = hi_flat[4U * u + 0U];
            local_c[km1 + u].c[1] = hi_flat[4U * u + 1U];
            local_c[km1 + u].c[2] = hi_flat[4U * u + 2U];
            local_c[km1 + u].c[3] = hi_flat[4U * u + 3U];
        }
    }

    free(bitrev);
    free(tw_inv);
    free(tw_fwd);
    free(twist_m);
    free(twork);
    free(tx_all);
    free(ty_all);
    free(acc_hi_fq);
    free(hi_flat);
    return 0;
}

static size_t find_gate_for_offset(const size_t *gate_offsets,
                                   size_t num_gates, size_t idx)
{
    size_t lo = 0U;
    size_t hi = num_gates;
    while (lo + 1U < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (gate_offsets[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void tile_row_bounds(size_t *full_rows_out, int *has_part_out,
                            size_t *u_part_out, size_t *part_w_out,
                            size_t m_cur, size_t kappa, size_t m_next,
                            size_t c0, size_t w)
{
    size_t full_end_u = m_cur / m_next;
    size_t rem_c = m_cur % m_next;

    *has_part_out = 0;
    *u_part_out = 0U;
    *part_w_out = 0U;
    if (rem_c == 0U || c0 >= rem_c || full_end_u >= kappa) {
        *full_rows_out = (full_end_u < kappa) ? full_end_u : kappa;
    } else if (c0 + w <= rem_c) {
        *full_rows_out = full_end_u + 1U;
    } else {
        *full_rows_out = full_end_u;
        *has_part_out = 1;
        *u_part_out = full_end_u;
        *part_w_out = rem_c - c0;
    }
}

/*
 * SIEVE_DELIN_PLAIN=1 restores the per-slot weight progression in the
 * level-0 scalar verifier instead of the weight table.
 */
static int mpc_delin_table_enabled(void)
{
    static int sel = -1;
    if (sel < 0) {
        const char *env = getenv("SIEVE_DELIN_PLAIN");
        sel = (env != NULL && env[0] == '1') ? 0 : 1;
    }
    return sel;
}

/*
 * Level-0 coset reduction over the tiles [t_begin, t_end): writes the
 * contribution of these tiles to local_c (the full reduction is the sum
 * over a partition of the tiles, since every output is linear in the
 * per-tile sums).
 */
static int lvl0_range(fq4_t *local_c, const fq4_t *r_coins,
                      size_t num_reps, const mpc_transcript_t *tr,
                      int is_tiled, size_t kappa, size_t m_cur,
                      size_t m_next, size_t t_begin, size_t t_end)
{
    uint32_t omega, zeta, inv_zeta, inv_kappa_m, omega_pow;
    size_t km1 = kappa - 1U;
    size_t num_j = 2U * km1;
    size_t num_tiles = (m_next + FQ_NTT_TILE_W - 1U) / FQ_NTT_TILE_W;
    int is_scalar =
        (tr->num_gates == m_cur || tr->gate_offsets == NULL) ? 1 : 0;
    size_t *bitrev = NULL;
    uint32_t *tw_inv = NULL;
    uint32_t *tw_fwd = NULL;
    uint32_t *twist_m = NULL;
    uint32_t *twork_y = NULL;
    uint32_t *ty = NULL;
    uint32_t *twork_x_all = NULL;
    uint32_t *tx_all = NULL;
    uint32_t *tstage_x = NULL;
    uint32_t *tstage_y = NULL;
    uint64_t *acc_sub_all = NULL;
    uint64_t *acc_cos_all = NULL;
    uint32_t *sub_flat_all = NULL;
    uint32_t *cos_flat_all = NULL;
    uint64_t **acc_sub_ptrs = NULL;
    const uint32_t **rl_ptrs = NULL;
    uint32_t *r_lanes_all = NULL;
    fq4_t *rho = NULL;
    fq4_mul_precomp_t *pr_step16 = NULL;
    fq4_mul_precomp_t *pr_coin = NULL;
    size_t *row_g = NULL;
    size_t *row_g_tile = NULL;
    fq4_t *row_rpow = NULL;
    fq4_t *row_rpow_tile = NULL;
    uint32_t *row_rpow4 = NULL;
    uint8_t *row_uniform = NULL;
    uint32_t *wtab_all = NULL;
    uint32_t *s_flat = NULL;
    fq4_t *rc0 = NULL;
    uint32_t *twork_x[4];
    uint32_t *tx[4];
    size_t rep, u, b, t_idx, lane;
    int use_tab;
    int rc = -1;

    if (!mpc_is_ntt_kappa(kappa) || m_next == 0U || num_reps == 0U) {
        return -1;
    }
    use_tab = mpc_delin_table_enabled();

    for (u = 0U; u < num_reps * num_j; u++) {
        local_c[u] = fq4_zero();
    }

    bitrev = (size_t *)malloc(kappa * sizeof(size_t));
    tw_inv = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    tw_fwd = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    twist_m = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    twork_y = (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    ty = (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    twork_x_all =
        (uint32_t *)malloc(4U * kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    tx_all =
        (uint32_t *)malloc(4U * kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    acc_cos_all =
        (uint64_t *)calloc(num_reps * km1 * 4U, sizeof(uint64_t));
    cos_flat_all =
        (uint32_t *)calloc(num_reps * km1 * 4U, sizeof(uint32_t));
    if (!is_tiled) {
        tstage_x =
            (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
        tstage_y =
            (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    }
    if (!bitrev || !tw_inv || !tw_fwd || !twist_m || !twork_y || !ty ||
        !twork_x_all || !tx_all || !acc_cos_all || !cos_flat_all ||
        (!is_tiled && (!tstage_x || !tstage_y))) {
        goto cleanup;
    }

    for (b = 0U; b < 4U; b++) {
        twork_x[b] = twork_x_all + b * kappa * FQ_NTT_TILE_W;
        tx[b] = tx_all + b * kappa * FQ_NTT_TILE_W;
    }

    omega =
        fq_pow_u64_local(MPC_OMEGA_8192, 8192ULL / (uint64_t)(2U * kappa));
    zeta = fq_mul(omega, omega);
    inv_zeta = fq_inv(zeta);
    inv_kappa_m = fq_to_mont(fq_inv((uint32_t)kappa));

    ntt_precomp_tables(bitrev, tw_inv, kappa, inv_zeta);
    ntt_precomp_tables(bitrev, tw_fwd, kappa, zeta);

    omega_pow = 1U;
    for (u = 0U; u < kappa; u++) {
        /* Row constant of the coset twist: kappa^{-1} omega^u
         * (Montgomery). */
        twist_m[u] = fq_montgomery_reduce_canon(
            (int64_t)inv_kappa_m * (int64_t)fq_to_mont(omega_pow));
        omega_pow = fq_mul(omega_pow, omega);
    }

    if (is_scalar) {
        acc_sub_all =
            (uint64_t *)calloc(num_reps * km1 * 4U, sizeof(uint64_t));
        sub_flat_all =
            (uint32_t *)calloc(num_reps * km1 * 4U, sizeof(uint32_t));
        acc_sub_ptrs = (uint64_t **)malloc(num_reps * sizeof(uint64_t *));
        rl_ptrs =
            (const uint32_t **)malloc(num_reps * sizeof(const uint32_t *));
        r_lanes_all = (uint32_t *)calloc(num_reps * 64U, sizeof(uint32_t));
        rho = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        pr_step16 = (fq4_mul_precomp_t *)malloc(num_reps *
                                                sizeof(fq4_mul_precomp_t));
        if (!acc_sub_all || !sub_flat_all || !acc_sub_ptrs || !rl_ptrs ||
            !r_lanes_all || !rho || !pr_step16) {
            goto cleanup;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            fq4_t cur = fq4_pow_u64(r_coins[rep],
                                    (uint64_t)FQ_NTT_TILE_W * t_begin);
            fq4_mul_precomp_t pr_c;
            uint32_t *rl = r_lanes_all + rep * 64U;
            fq4_precomp_init(&pr_c, r_coins[rep]);
            for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                rl[0U * FQ_NTT_TILE_W + lane] = cur.c[0];
                rl[1U * FQ_NTT_TILE_W + lane] = cur.c[1];
                rl[2U * FQ_NTT_TILE_W + lane] = cur.c[2];
                rl[3U * FQ_NTT_TILE_W + lane] = cur.c[3];
                cur = fq4_mul_precomp(cur, &pr_c);
            }
            fq4_precomp_init(
                &pr_step16[rep],
                fq4_pow_u64(r_coins[rep], (uint64_t)FQ_NTT_TILE_W));
            rho[rep] = fq4_pow_u64(r_coins[rep], (uint64_t)m_next);
            acc_sub_ptrs[rep] = acc_sub_all + rep * km1 * 4U;
            rl_ptrs[rep] = rl;
        }
        if (use_tab) {
            /*
             * Weight table W[u][lane] = rho^u * r^lane per repetition, so
             * that the weight of slot (u, c0 + lane) is r^c0 * W[u][lane];
             * the factor r^c0 is applied once per tile to the coset sums
             * instead of to every slot.
             */
            wtab_all = (uint32_t *)malloc(
                num_reps * kappa * 8U * FQ_NTT_TILE_W * sizeof(uint32_t));
            s_flat = (uint32_t *)malloc(km1 * 4U * sizeof(uint32_t));
            rc0 = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
            if (!wtab_all || !s_flat || !rc0) {
                goto cleanup;
            }
            for (rep = 0U; rep < num_reps; rep++) {
                uint32_t *wt = wtab_all + rep * kappa * 8U * FQ_NTT_TILE_W;
                fq4_mul_precomp_t pr_rho, pr_r;
                fq4_t wl[FQ_NTT_TILE_W];
                fq4_precomp_init(&pr_rho, rho[rep]);
                fq4_precomp_init(&pr_r, r_coins[rep]);
                wl[0] = fq4_one();
                for (lane = 1U; lane < FQ_NTT_TILE_W; lane++) {
                    wl[lane] = fq4_mul_precomp(wl[lane - 1U], &pr_r);
                }
                for (u = 0U; u < kappa; u++) {
                    for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                        for (b = 0U; b < 4U; b++) {
                            uint32_t wm = fq_to_mont(wl[lane].c[b]);
                            wt[(8U * u + b) * FQ_NTT_TILE_W + lane] = wm;
                            wt[(8U * u + 4U + b) * FQ_NTT_TILE_W + lane] =
                                wm * (uint32_t)FQ_QINV;
                        }
                        wl[lane] = fq4_mul_precomp(wl[lane], &pr_rho);
                    }
                }
                rc0[rep] = fq4_pow_u64(r_coins[rep],
                                       (uint64_t)FQ_NTT_TILE_W * t_begin);
            }
        }
    } else {
        row_g = (size_t *)calloc(kappa, sizeof(size_t));
        row_g_tile = (size_t *)calloc(kappa, sizeof(size_t));
        row_rpow = (fq4_t *)calloc(num_reps * kappa, sizeof(fq4_t));
        row_rpow_tile = (fq4_t *)calloc(num_reps * kappa, sizeof(fq4_t));
        row_rpow4 = (uint32_t *)calloc(kappa * 4U, sizeof(uint32_t));
        row_uniform = (uint8_t *)calloc(kappa, sizeof(uint8_t));
        pr_coin = (fq4_mul_precomp_t *)malloc(num_reps *
                                              sizeof(fq4_mul_precomp_t));
        if (!row_g || !row_g_tile || !row_rpow || !row_rpow_tile ||
            !row_rpow4 || !row_uniform || !pr_coin) {
            goto cleanup;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            fq4_precomp_init(&pr_coin[rep], r_coins[rep]);
        }
        for (u = 0U; u < kappa; u++) {
            size_t idx0 = u * m_next + t_begin * FQ_NTT_TILE_W;
            if (idx0 >= m_cur) {
                break;
            }
            row_g[u] = find_gate_for_offset(tr->gate_offsets,
                                            tr->num_gates, idx0);
            for (rep = 0U; rep < num_reps; rep++) {
                row_rpow[rep * kappa + u] =
                    fq4_pow_u64(r_coins[rep], (uint64_t)row_g[u]);
            }
        }
    }

    (void)num_tiles;
    for (t_idx = t_begin; t_idx < t_end; t_idx++) {
        size_t c0 = t_idx * FQ_NTT_TILE_W;
        size_t w =
            (m_next - c0 < FQ_NTT_TILE_W) ? (m_next - c0) : FQ_NTT_TILE_W;
        size_t full_rows, u_part, part_w;
        int has_part;
        const uint32_t *xp_tile;
        const uint32_t *yp_tile;
        size_t stride;
        const uint32_t *tx_c[4] = {tx[0], tx[1], tx[2], tx[3]};
        SPROF_DECL(pt_l0);

        tile_row_bounds(&full_rows, &has_part, &u_part, &part_w, m_cur,
                        kappa, m_next, c0, w);

        if (is_tiled) {
            xp_tile = tr->x_vec + t_idx * kappa * FQ_NTT_TILE_W;
            yp_tile = tr->y_vec + t_idx * kappa * FQ_NTT_TILE_W;
            stride = FQ_NTT_TILE_W;
        } else if (w == FQ_NTT_TILE_W) {
            xp_tile = tr->x_vec + c0;
            yp_tile = tr->y_vec + c0;
            stride = m_next;
        } else {
            memset(tstage_x, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            memset(tstage_y, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (u = 0U; u < full_rows; u++) {
                memcpy(tstage_x + u * FQ_NTT_TILE_W,
                       tr->x_vec + u * m_next + c0, w * sizeof(uint32_t));
                memcpy(tstage_y + u * FQ_NTT_TILE_W,
                       tr->y_vec + u * m_next + c0, w * sizeof(uint32_t));
            }
            if (has_part) {
                memcpy(tstage_x + u_part * FQ_NTT_TILE_W,
                       tr->x_vec + u_part * m_next + c0,
                       part_w * sizeof(uint32_t));
                memcpy(tstage_y + u_part * FQ_NTT_TILE_W,
                       tr->y_vec + u_part * m_next + c0,
                       part_w * sizeof(uint32_t));
            }
            xp_tile = tstage_x;
            yp_tile = tstage_y;
            stride = FQ_NTT_TILE_W;
        }

        /* 1. Base-field coset transform on y once per tile. */
        if (w == FQ_NTT_TILE_W && full_rows == kappa) {
            for (u = 0U; u < kappa; u++) {
                memcpy(twork_y + bitrev[u] * FQ_NTT_TILE_W,
                       yp_tile + u * stride,
                       FQ_NTT_TILE_W * sizeof(uint32_t));
            }
        } else {
            memset(twork_y, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (u = 0U; u < full_rows; u++) {
                memcpy(twork_y + bitrev[u] * FQ_NTT_TILE_W,
                       yp_tile + u * stride, w * sizeof(uint32_t));
            }
            if (has_part) {
                memcpy(twork_y + bitrev[u_part] * FQ_NTT_TILE_W,
                       yp_tile + u_part * stride,
                       part_w * sizeof(uint32_t));
            }
        }
        {
            fq_ntt_twist_t tws = {ty, twist_m, bitrev, w};
            fq_ntt_16_stages_twist(twork_y, kappa, tw_inv, &tws);
        }
        fq_ntt_16_stages(ty, kappa, tw_fwd);
        SPROF_ACC(SPROF_VL0_Y, pt_l0);

        if (is_scalar) {
            size_t sub_full = (full_rows < km1) ? full_rows : km1;
            fq4_tile16_sub_scalar_acc(acc_sub_ptrs, rl_ptrs, num_reps,
                                      xp_tile, stride, yp_tile, stride,
                                      sub_full, w);
            SPROF_ACC(SPROF_VL0_ACC, pt_l0);
            if (has_part && u_part < km1) {
                const uint32_t *xrow = xp_tile + u_part * stride;
                const uint32_t *yrow = yp_tile + u_part * stride;
                for (lane = 0U; lane < part_w; lane++) {
                    uint64_t pv = (uint64_t)fq_mul(xrow[lane], yrow[lane]);
                    for (rep = 0U; rep < num_reps; rep++) {
                        const uint32_t *rl = r_lanes_all + rep * 64U;
                        uint64_t *ac =
                            acc_sub_all + (rep * km1 + u_part) * 4U;
                        ac[0] +=
                            (uint64_t)rl[0U * FQ_NTT_TILE_W + lane] * pv;
                        ac[1] +=
                            (uint64_t)rl[1U * FQ_NTT_TILE_W + lane] * pv;
                        ac[2] +=
                            (uint64_t)rl[2U * FQ_NTT_TILE_W + lane] * pv;
                        ac[3] +=
                            (uint64_t)rl[3U * FQ_NTT_TILE_W + lane] * pv;
                    }
                }
            }

            for (rep = 0U; rep < num_reps; rep++) {
                uint32_t *rl = r_lanes_all + rep * 64U;
                if (w < FQ_NTT_TILE_W || full_rows < kappa) {
                    memset(twork_x_all, 0,
                           4U * kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
                }
                if (use_tab) {
                    const uint32_t *wt =
                        wtab_all + rep * kappa * 8U * FQ_NTT_TILE_W;
                    fq4_tile16_tabscale_br(twork_x, xp_tile, stride,
                                           full_rows, w, wt, bitrev);
                    if (has_part) {
                        fq4_tile16_tabscale_br(
                            twork_x, xp_tile + u_part * stride, stride, 1U,
                            part_w, wt + 8U * u_part * FQ_NTT_TILE_W,
                            bitrev + u_part);
                    }
                } else {
                    fq4_tile16_delin_br(twork_x, xp_tile, stride,
                                        full_rows, w, rl, rho[rep].c,
                                        bitrev);
                }
                if (has_part && !use_tab) {
                    fq4_t rho_p = fq4_pow_u64(rho[rep], (uint64_t)u_part);
                    const uint32_t *xrow = xp_tile + u_part * stride;
                    size_t dst_off = bitrev[u_part] * FQ_NTT_TILE_W;
                    for (lane = 0U; lane < part_w; lane++) {
                        fq4_t rc_l = {{rl[0U * FQ_NTT_TILE_W + lane],
                                       rl[1U * FQ_NTT_TILE_W + lane],
                                       rl[2U * FQ_NTT_TILE_W + lane],
                                       rl[3U * FQ_NTT_TILE_W + lane]}};
                        fq4_t val =
                            fq4_mul_fq(fq4_mul(rho_p, rc_l), xrow[lane]);
                        twork_x[0][dst_off + lane] = val.c[0];
                        twork_x[1][dst_off + lane] = val.c[1];
                        twork_x[2][dst_off + lane] = val.c[2];
                        twork_x[3][dst_off + lane] = val.c[3];
                    }
                }
                SPROF_ACC(SPROF_VL0_XPREP, pt_l0);
                for (b = 0U; b < 4U; b++) {
                    fq_ntt_twist_t tws = {tx[b], twist_m, bitrev, w};
                    fq_ntt_16_stages_twist(twork_x[b], kappa, tw_inv,
                                           &tws);
                    fq_ntt_16_stages(tx[b], kappa, tw_fwd);
                }
                SPROF_ACC(SPROF_VL0_XNTT, pt_l0);
                fq4_tile16_coset_acc(acc_cos_all + rep * km1 * 4U, tx_c,
                                     ty, km1, w);
                if (use_tab) {
                    uint32_t cmat[16];
                    memset(s_flat, 0, km1 * 4U * sizeof(uint32_t));
                    fq4_tile16_acc4_flush(
                        s_flat, acc_cos_all + rep * km1 * 4U, km1);
                    fq4_mulc_matrix(cmat, rc0[rep].c);
                    fq4_vec_mulc_add(cos_flat_all + rep * km1 * 4U, s_flat,
                                     km1, cmat);
                    rc0[rep] = fq4_mul_precomp(rc0[rep], &pr_step16[rep]);
                }
                SPROF_ACC(SPROF_VL0_ACC, pt_l0);
            }

            if (((t_idx + 1U) & 15U) == 0U || t_idx + 1U == t_end) {
                for (rep = 0U; rep < num_reps; rep++) {
                    fq4_tile16_acc4_flush(sub_flat_all + rep * km1 * 4U,
                                          acc_sub_all + rep * km1 * 4U,
                                          km1);
                    if (!use_tab) {
                        fq4_tile16_acc4_flush(
                            cos_flat_all + rep * km1 * 4U,
                            acc_cos_all + rep * km1 * 4U, km1);
                    }
                }
            }

            if (t_idx + 1U < t_end) {
                for (rep = 0U; rep < num_reps; rep++) {
                    uint32_t *rl = r_lanes_all + rep * 64U;
                    for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                        fq4_t cur = {{rl[0U * FQ_NTT_TILE_W + lane],
                                      rl[1U * FQ_NTT_TILE_W + lane],
                                      rl[2U * FQ_NTT_TILE_W + lane],
                                      rl[3U * FQ_NTT_TILE_W + lane]}};
                        cur = fq4_mul_precomp(cur, &pr_step16[rep]);
                        rl[0U * FQ_NTT_TILE_W + lane] = cur.c[0];
                        rl[1U * FQ_NTT_TILE_W + lane] = cur.c[1];
                        rl[2U * FQ_NTT_TILE_W + lane] = cur.c[2];
                        rl[3U * FQ_NTT_TILE_W + lane] = cur.c[3];
                    }
                }
            }
        } else {
            size_t active_rows = full_rows + (has_part ? 1U : 0U);
            int all_unif = (w == FQ_NTT_TILE_W && active_rows == kappa);

            for (u = 0U; u < active_rows; u++) {
                size_t idx0 = u * m_next + c0;
                size_t wy = (u < full_rows) ? w : part_w;
                size_t g = row_g[u];
                const uint32_t *xrow = xp_tile + u * stride;
                const uint32_t *yrow = yp_tile + u * stride;

                row_g_tile[u] = g;
                for (rep = 0U; rep < num_reps; rep++) {
                    row_rpow_tile[rep * kappa + u] =
                        row_rpow[rep * kappa + u];
                }

                if (wy == w && idx0 + wy <= tr->gate_offsets[g + 1U]) {
                    row_uniform[u] = 1U;
                    if (u < km1) {
                        uint32_t dot_u = fq_vec_dot(xrow, yrow, w);
                        for (rep = 0U; rep < num_reps; rep++) {
                            local_c[rep * num_j + u] = fq4_add(
                                local_c[rep * num_j + u],
                                fq4_mul_fq(row_rpow[rep * kappa + u],
                                           dot_u));
                        }
                    }
                    if (idx0 + w < m_cur &&
                        idx0 + w >= tr->gate_offsets[g + 1U]) {
                        row_g[u] = g + 1U;
                        for (rep = 0U; rep < num_reps; rep++) {
                            row_rpow[rep * kappa + u] = fq4_mul_precomp(
                                row_rpow[rep * kappa + u], &pr_coin[rep]);
                        }
                    }
                } else {
                    size_t seg0 = 0U;
                    row_uniform[u] = 0U;
                    all_unif = 0;
                    while (seg0 < wy) {
                        size_t rem_g =
                            tr->gate_offsets[g + 1U] - (idx0 + seg0);
                        size_t seg_end =
                            (seg0 + rem_g < wy) ? (seg0 + rem_g) : wy;
                        if (u < km1) {
                            uint64_t s64 = 0ULL;
                            uint32_t seg_dot;
                            for (lane = seg0; lane < seg_end; lane++) {
                                s64 += (uint64_t)xrow[lane] *
                                       (uint64_t)yrow[lane];
                            }
                            seg_dot =
                                fq_montgomery_reduce_canon((int64_t)s64);
                            seg_dot = fq_montgomery_reduce_canon(
                                (int64_t)seg_dot * (int64_t)FQ_R2_MOD_Q);
                            for (rep = 0U; rep < num_reps; rep++) {
                                local_c[rep * num_j + u] = fq4_add(
                                    local_c[rep * num_j + u],
                                    fq4_mul_fq(row_rpow[rep * kappa + u],
                                               seg_dot));
                            }
                        }
                        seg0 = seg_end;
                        if (idx0 + seg0 < m_cur &&
                            idx0 + seg0 >= tr->gate_offsets[g + 1U]) {
                            g++;
                            for (rep = 0U; rep < num_reps; rep++) {
                                row_rpow[rep * kappa + u] =
                                    fq4_mul_precomp(
                                        row_rpow[rep * kappa + u],
                                        &pr_coin[rep]);
                            }
                        }
                    }
                    row_g[u] = g;
                }
            }

            for (rep = 0U; rep < num_reps; rep++) {
                const fq4_t *rp_rep = row_rpow_tile + rep * kappa;
                if (!all_unif) {
                    memset(twork_x_all, 0,
                           4U * kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
                }
                for (u = 0U; u < active_rows; u++) {
                    if (row_uniform[u]) {
                        row_rpow4[4U * u + 0U] = rp_rep[u].c[0];
                        row_rpow4[4U * u + 1U] = rp_rep[u].c[1];
                        row_rpow4[4U * u + 2U] = rp_rep[u].c[2];
                        row_rpow4[4U * u + 3U] = rp_rep[u].c[3];
                    }
                }
                fq4_tile16_rowscale_br(twork_x, xp_tile, stride,
                                       active_rows, w, row_uniform,
                                       row_rpow4, bitrev);
                for (u = 0U; u < active_rows; u++) {
                    size_t idx0, wy, g, dst_off, seg0 = 0U;
                    fq4_t cur_rp;
                    const uint32_t *xrow;
                    if (row_uniform[u]) {
                        continue;
                    }
                    idx0 = u * m_next + c0;
                    wy = (u < full_rows) ? w : part_w;
                    g = row_g_tile[u];
                    cur_rp = rp_rep[u];
                    xrow = xp_tile + u * stride;
                    dst_off = bitrev[u] * FQ_NTT_TILE_W;
                    if (use_tab) {
                        /*
                         * Rows crossing gate boundaries: per-lane weights
                         * (the gate power of each lane, in Montgomery form
                         * with companion) and one vector scaling, the
                         * same values as the per-lane loop below.
                         */
                        uint32_t wrow[8U * FQ_NTT_TILE_W];
                        memset(wrow, 0, sizeof(wrow));
                        while (seg0 < wy) {
                            size_t rem_g =
                                tr->gate_offsets[g + 1U] - (idx0 + seg0);
                            size_t seg_end =
                                (seg0 + rem_g < wy) ? (seg0 + rem_g) : wy;
                            for (b = 0U; b < 4U; b++) {
                                uint32_t wm = fq_to_mont(cur_rp.c[b]);
                                uint32_t wq = wm * (uint32_t)FQ_QINV;
                                for (lane = seg0; lane < seg_end; lane++) {
                                    wrow[b * FQ_NTT_TILE_W + lane] = wm;
                                    wrow[(4U + b) * FQ_NTT_TILE_W + lane] =
                                        wq;
                                }
                            }
                            seg0 = seg_end;
                            if (seg0 < wy &&
                                idx0 + seg0 >= tr->gate_offsets[g + 1U]) {
                                g++;
                                cur_rp =
                                    fq4_mul_precomp(cur_rp, &pr_coin[rep]);
                            }
                        }
                        fq4_tile16_tabscale_br(twork_x, xrow, stride, 1U,
                                               wy, wrow, bitrev + u);
                        continue;
                    }
                    while (seg0 < wy) {
                        size_t rem_g =
                            tr->gate_offsets[g + 1U] - (idx0 + seg0);
                        size_t seg_end =
                            (seg0 + rem_g < wy) ? (seg0 + rem_g) : wy;
                        int64_t rm0 = (int64_t)fq_to_mont(cur_rp.c[0]);
                        int64_t rm1 = (int64_t)fq_to_mont(cur_rp.c[1]);
                        int64_t rm2 = (int64_t)fq_to_mont(cur_rp.c[2]);
                        int64_t rm3 = (int64_t)fq_to_mont(cur_rp.c[3]);
                        for (lane = seg0; lane < seg_end; lane++) {
                            int64_t xv = (int64_t)xrow[lane];
                            twork_x[0][dst_off + lane] =
                                fq_montgomery_reduce_canon(xv * rm0);
                            twork_x[1][dst_off + lane] =
                                fq_montgomery_reduce_canon(xv * rm1);
                            twork_x[2][dst_off + lane] =
                                fq_montgomery_reduce_canon(xv * rm2);
                            twork_x[3][dst_off + lane] =
                                fq_montgomery_reduce_canon(xv * rm3);
                        }
                        seg0 = seg_end;
                        if (seg0 < wy &&
                            idx0 + seg0 >= tr->gate_offsets[g + 1U]) {
                            g++;
                            cur_rp =
                                fq4_mul_precomp(cur_rp, &pr_coin[rep]);
                        }
                    }
                }
                SPROF_ACC(SPROF_VL0_XPREP, pt_l0);
                for (b = 0U; b < 4U; b++) {
                    fq_ntt_twist_t tws = {tx[b], twist_m, bitrev, w};
                    fq_ntt_16_stages_twist(twork_x[b], kappa, tw_inv,
                                           &tws);
                    fq_ntt_16_stages(tx[b], kappa, tw_fwd);
                }
                SPROF_ACC(SPROF_VL0_XNTT, pt_l0);
                fq4_tile16_coset_acc(acc_cos_all + rep * km1 * 4U, tx_c,
                                     ty, km1, w);
                SPROF_ACC(SPROF_VL0_ACC, pt_l0);
            }

            if (((t_idx + 1U) & 15U) == 0U || t_idx + 1U == t_end) {
                for (rep = 0U; rep < num_reps; rep++) {
                    fq4_tile16_acc4_flush(cos_flat_all + rep * km1 * 4U,
                                          acc_cos_all + rep * km1 * 4U,
                                          km1);
                }
            }
        }
    }

    for (rep = 0U; rep < num_reps; rep++) {
        const uint32_t *cf = cos_flat_all + rep * km1 * 4U;
        if (is_scalar) {
            const uint32_t *sf = sub_flat_all + rep * km1 * 4U;
            fq4_t rho_u = fq4_one();
            fq4_mul_precomp_t pr_rho;
            fq4_precomp_init(&pr_rho, rho[rep]);
            for (u = 0U; u < km1; u++) {
                fq4_t s_u = {{sf[4U * u + 0U], sf[4U * u + 1U],
                              sf[4U * u + 2U], sf[4U * u + 3U]}};
                local_c[rep * num_j + u] = fq4_mul(s_u, rho_u);
                rho_u = fq4_mul_precomp(rho_u, &pr_rho);
            }
        }
        for (u = 0U; u < km1; u++) {
            local_c[rep * num_j + km1 + u].c[0] = cf[4U * u + 0U];
            local_c[rep * num_j + km1 + u].c[1] = cf[4U * u + 1U];
            local_c[rep * num_j + km1 + u].c[2] = cf[4U * u + 2U];
            local_c[rep * num_j + km1 + u].c[3] = cf[4U * u + 3U];
        }
    }
    rc = 0;

cleanup:
    free(bitrev);
    free(tw_inv);
    free(tw_fwd);
    free(twist_m);
    free(twork_y);
    free(ty);
    free(twork_x_all);
    free(tx_all);
    free(tstage_x);
    free(tstage_y);
    free(acc_sub_all);
    free(acc_cos_all);
    free(sub_flat_all);
    free(cos_flat_all);
    free(acc_sub_ptrs);
    free((void *)rl_ptrs);
    free(r_lanes_all);
    free(rho);
    free(pr_step16);
    free(pr_coin);
    free(row_g);
    free(row_g_tile);
    free(row_rpow);
    free(row_rpow_tile);
    free(row_rpow4);
    free(row_uniform);
    free(wtab_all);
    free(s_flat);
    free(rc0);
    return rc;
}

typedef struct {
    fq4_t *local_c;
    const fq4_t *r_coins;
    size_t num_reps;
    const mpc_transcript_t *tr;
    int is_tiled;
    size_t kappa, m_cur, m_next, t_begin, t_end;
    int rc;
} lvl0_job_t;

static void *lvl0_job_main(void *arg)
{
    lvl0_job_t *jb = (lvl0_job_t *)arg;
    jb->rc = lvl0_range(jb->local_c, jb->r_coins, jb->num_reps, jb->tr,
                        jb->is_tiled, jb->kappa, jb->m_cur, jb->m_next,
                        jb->t_begin, jb->t_end);
    return NULL;
}

/*
 * Level-0 coset reduction. With SIEVE_PREP_THREADS = W > 1 the tiles are
 * split into W contiguous ranges handled by W threads with private
 * scratch, and the partial results are added in a fixed order; the
 * result is the same field values as with one thread.
 */
int mpc_coset_reduce_lvl0(fq4_t *local_c, const fq4_t *r_coins,
                          size_t num_reps, const mpc_transcript_t *tr,
                          int is_tiled, size_t kappa, size_t m_cur,
                          size_t m_next)
{
    size_t num_tiles = (m_next + FQ_NTT_TILE_W - 1U) / FQ_NTT_TILE_W;
    size_t nw = mpc_prep_threads();
    size_t num_j = 2U * (kappa - 1U);
    lvl0_job_t jobs[MPC_MAX_PREP_THREADS];
    pthread_t th[MPC_MAX_PREP_THREADS];
    int started[MPC_MAX_PREP_THREADS];
    fq4_t *parts;
    size_t w, k;
    int rc = 0;

    (void)mpc_delin_table_enabled();
    if (nw > num_tiles / 2U) {
        nw = num_tiles / 2U;
    }
    if (nw <= 1U) {
        return lvl0_range(local_c, r_coins, num_reps, tr, is_tiled, kappa,
                          m_cur, m_next, 0U, num_tiles);
    }
    parts = (fq4_t *)malloc(nw * num_reps * num_j * sizeof(fq4_t));
    if (parts == NULL) {
        return -1;
    }
    for (w = 0U; w < nw; w++) {
        jobs[w].local_c = parts + w * num_reps * num_j;
        jobs[w].r_coins = r_coins;
        jobs[w].num_reps = num_reps;
        jobs[w].tr = tr;
        jobs[w].is_tiled = is_tiled;
        jobs[w].kappa = kappa;
        jobs[w].m_cur = m_cur;
        jobs[w].m_next = m_next;
        jobs[w].t_begin = num_tiles * w / nw;
        jobs[w].t_end = num_tiles * (w + 1U) / nw;
        jobs[w].rc = -1;
        started[w] = 0;
    }
    for (w = 1U; w < nw; w++) {
        started[w] =
            (pthread_create(&th[w], NULL, lvl0_job_main, &jobs[w]) == 0);
        if (!started[w]) {
            (void)lvl0_job_main(&jobs[w]);
        }
    }
    (void)lvl0_job_main(&jobs[0]);
    for (w = 1U; w < nw; w++) {
        if (started[w]) {
            (void)pthread_join(th[w], NULL);
        }
    }
    for (w = 0U; w < nw; w++) {
        if (jobs[w].rc != 0) {
            rc = -1;
        }
    }
    if (rc == 0) {
        for (k = 0U; k < num_reps * num_j; k++) {
            fq4_t acc = parts[k];
            for (w = 1U; w < nw; w++) {
                acc = fq4_add(acc, parts[w * num_reps * num_j + k]);
            }
            local_c[k] = acc;
        }
    }
    free(parts);
    return rc;
}

/*
 * Level-0 Lagrange fold of the tiles [t_begin, t_end): writes the folded
 * columns of these tiles (disjoint across ranges); the claimed value
 * z_cur is updated only when do_z is set.
 */
static int fold_range(uint32_t **x_next, uint32_t **y_next, fq4_t *z_cur,
                      const fq4_t *resh_c, const fq4_t *r_coins,
                      const fq4_t *s_coins, size_t num_reps,
                      const mpc_transcript_t *tr, int is_tiled,
                      size_t kappa, size_t m_cur, size_t m_next,
                      size_t t_begin, size_t t_end, int do_z)
{
    uint32_t omega, zeta, inv_kappa, zp;
    size_t km1 = kappa - 1U;
    size_t num_j = 2U * km1;
    size_t num_outs = 4U * num_reps;
    size_t num_tiles = (m_next + FQ_NTT_TILE_W - 1U) / FQ_NTT_TILE_W;
    int is_scalar =
        (tr->num_gates == m_cur || tr->gate_offsets == NULL) ? 1 : 0;
    uint32_t *zeta_pow = NULL;
    fq4_t *diffs = NULL;
    fq4_t *inv_d = NULL;
    fq4_t *all_c = NULL;
    fq4_t *ell_all = NULL;
    uint32_t *w_y = NULL;
    uint32_t *w_x = NULL;
    uint32_t *tmp_x_buf = NULL;
    uint32_t **tmp_x_ptrs = NULL;
    fq4_t *r_cur_c = NULL;
    fq4_mul_precomp_t *pr_coin = NULL;
    size_t *row_g = NULL;
    fq4_t *row_rpow = NULL;
    uint32_t *extra_x = NULL;
    uint64_t *extra_acc = NULL;
    uint32_t *tstage_x = NULL;
    uint32_t *tstage_y = NULL;
    size_t rep, u, b, t_idx, lane;
    int rc = -1;

    if (!mpc_is_ntt_kappa(kappa) || m_next == 0U || num_reps == 0U) {
        return -1;
    }

    zeta_pow = (uint32_t *)malloc(kappa * sizeof(uint32_t));
    diffs = (fq4_t *)malloc(kappa * sizeof(fq4_t));
    inv_d = (fq4_t *)malloc(kappa * sizeof(fq4_t));
    all_c = (fq4_t *)malloc((2U * kappa - 1U) * sizeof(fq4_t));
    ell_all = (fq4_t *)malloc(num_reps * kappa * sizeof(fq4_t));
    w_y = (uint32_t *)calloc(num_outs * kappa, sizeof(uint32_t));
    w_x = (uint32_t *)calloc(num_outs * kappa, sizeof(uint32_t));
    pr_coin =
        (fq4_mul_precomp_t *)malloc(num_reps * sizeof(fq4_mul_precomp_t));
    if (!is_tiled) {
        tstage_x =
            (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
        tstage_y =
            (uint32_t *)malloc(kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
    }
    if (!zeta_pow || !diffs || !inv_d || !all_c || !ell_all || !w_y ||
        !w_x || !pr_coin || (!is_tiled && (!tstage_x || !tstage_y))) {
        goto cleanup;
    }

    omega =
        fq_pow_u64_local(MPC_OMEGA_8192, 8192ULL / (uint64_t)(2U * kappa));
    zeta = fq_mul(omega, omega);
    inv_kappa = fq_inv((uint32_t)kappa);
    zp = 1U;
    for (u = 0U; u < kappa; u++) {
        zeta_pow[u] = zp;
        zp = fq_mul(zp, zeta);
    }

    for (rep = 0U; rep < num_reps; rep++) {
        const fq4_t *rc_r = resh_c + rep * num_j;
        fq4_t sum_lo = fq4_zero();
        fq4_t s = s_coins[rep];
        fq4_t scale;
        fq4_t rho_u = fq4_one();
        fq4_mul_precomp_t pr_rho;

        fq4_precomp_init(&pr_coin[rep], r_coins[rep]);
        if (do_z) {
            for (u = 0U; u < km1; u++) {
                all_c[u] = rc_r[u];
                all_c[kappa + u] = rc_r[km1 + u];
                sum_lo = fq4_add(sum_lo, rc_r[u]);
            }
            all_c[km1] = fq4_sub(z_cur[rep], sum_lo);
            z_cur[rep] = fq4_coset_bary_eval(all_c, kappa, s);
        }

        for (u = 0U; u < kappa; u++) {
            diffs[u] = fq4_sub(s, fq4_from_fq(zeta_pow[u]));
        }
        fq4_batch_inv_nonzero(inv_d, diffs, kappa);
        scale =
            fq4_mul_fq(fq4_sub(fq4_pow_u64(s, (uint64_t)kappa), fq4_one()),
                       inv_kappa);
        if (is_scalar) {
            fq4_t rho_r = fq4_pow_u64(r_coins[rep], (uint64_t)m_next);
            fq4_precomp_init(&pr_rho, rho_r);
        }
        for (u = 0U; u < kappa; u++) {
            fq4_t ell_u =
                fq4_mul(scale, fq4_mul_fq(inv_d[u], zeta_pow[u]));
            ell_all[rep * kappa + u] = ell_u;
            for (b = 0U; b < 4U; b++) {
                w_y[(4U * rep + b) * kappa + u] = ell_u.c[b];
            }
            if (is_scalar) {
                fq4_t alpha_u = fq4_mul(ell_u, rho_u);
                for (b = 0U; b < 4U; b++) {
                    w_x[(4U * rep + b) * kappa + u] = alpha_u.c[b];
                }
                rho_u = fq4_mul_precomp(rho_u, &pr_rho);
            }
        }
    }

    if (is_scalar) {
        tmp_x_buf =
            (uint32_t *)calloc(num_outs * FQ_NTT_TILE_W, sizeof(uint32_t));
        tmp_x_ptrs = (uint32_t **)malloc(num_outs * sizeof(uint32_t *));
        r_cur_c = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        if (!tmp_x_buf || !tmp_x_ptrs || !r_cur_c) {
            goto cleanup;
        }
        for (u = 0U; u < num_outs; u++) {
            tmp_x_ptrs[u] = tmp_x_buf + u * FQ_NTT_TILE_W;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            r_cur_c[rep] = fq4_pow_u64(r_coins[rep],
                                       (uint64_t)FQ_NTT_TILE_W * t_begin);
        }
    } else {
        row_g = (size_t *)calloc(kappa, sizeof(size_t));
        row_rpow = (fq4_t *)calloc(num_reps * kappa, sizeof(fq4_t));
        extra_x =
            (uint32_t *)calloc(num_outs * FQ_NTT_TILE_W, sizeof(uint32_t));
        extra_acc =
            (uint64_t *)calloc(num_outs * FQ_NTT_TILE_W, sizeof(uint64_t));
        if (!row_g || !row_rpow || !extra_x || !extra_acc) {
            goto cleanup;
        }
        for (u = 0U; u < kappa; u++) {
            size_t idx0 = u * m_next + t_begin * FQ_NTT_TILE_W;
            if (idx0 >= m_cur) {
                break;
            }
            row_g[u] = find_gate_for_offset(tr->gate_offsets,
                                            tr->num_gates, idx0);
            for (rep = 0U; rep < num_reps; rep++) {
                row_rpow[rep * kappa + u] =
                    fq4_pow_u64(r_coins[rep], (uint64_t)row_g[u]);
            }
        }
    }

    (void)num_tiles;
    for (t_idx = t_begin; t_idx < t_end; t_idx++) {
        size_t c0 = t_idx * FQ_NTT_TILE_W;
        size_t w =
            (m_next - c0 < FQ_NTT_TILE_W) ? (m_next - c0) : FQ_NTT_TILE_W;
        size_t full_rows, u_part, part_w;
        int has_part;
        const uint32_t *xp_tile;
        const uint32_t *yp_tile;
        size_t stride;

        tile_row_bounds(&full_rows, &has_part, &u_part, &part_w, m_cur,
                        kappa, m_next, c0, w);

        if (is_tiled) {
            xp_tile = tr->x_vec + t_idx * kappa * FQ_NTT_TILE_W;
            yp_tile = tr->y_vec + t_idx * kappa * FQ_NTT_TILE_W;
            stride = FQ_NTT_TILE_W;
        } else if (w == FQ_NTT_TILE_W) {
            xp_tile = tr->x_vec + c0;
            yp_tile = tr->y_vec + c0;
            stride = m_next;
        } else {
            memset(tstage_x, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            memset(tstage_y, 0, kappa * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (u = 0U; u < full_rows; u++) {
                memcpy(tstage_x + u * FQ_NTT_TILE_W,
                       tr->x_vec + u * m_next + c0, w * sizeof(uint32_t));
                memcpy(tstage_y + u * FQ_NTT_TILE_W,
                       tr->y_vec + u * m_next + c0, w * sizeof(uint32_t));
            }
            if (has_part) {
                memcpy(tstage_x + u_part * FQ_NTT_TILE_W,
                       tr->x_vec + u_part * m_next + c0,
                       part_w * sizeof(uint32_t));
                memcpy(tstage_y + u_part * FQ_NTT_TILE_W,
                       tr->y_vec + u_part * m_next + c0,
                       part_w * sizeof(uint32_t));
            }
            xp_tile = tstage_x;
            yp_tile = tstage_y;
            stride = FQ_NTT_TILE_W;
        }

        fq_tile16_fold_multi(y_next, c0, w_y, kappa, num_outs, yp_tile,
                             stride, full_rows, w);
        if (has_part) {
            const uint32_t *yrow = yp_tile + u_part * stride;
            for (rep = 0U; rep < num_reps; rep++) {
                fq4_t ell_p = ell_all[rep * kappa + u_part];
                for (lane = 0U; lane < part_w; lane++) {
                    uint32_t yv = yrow[lane];
                    for (b = 0U; b < 4U; b++) {
                        y_next[4U * rep + b][c0 + lane] =
                            fq_add(y_next[4U * rep + b][c0 + lane],
                                   fq_mul(ell_p.c[b], yv));
                    }
                }
            }
        }

        if (is_scalar) {
            fq_tile16_fold_multi(tmp_x_ptrs, 0U, w_x, kappa, num_outs,
                                 xp_tile, stride, full_rows, w);
            if (has_part) {
                const uint32_t *xrow = xp_tile + u_part * stride;
                for (rep = 0U; rep < num_reps; rep++) {
                    for (lane = 0U; lane < part_w; lane++) {
                        uint32_t xv = xrow[lane];
                        for (b = 0U; b < 4U; b++) {
                            uint32_t wv =
                                w_x[(4U * rep + b) * kappa + u_part];
                            tmp_x_ptrs[4U * rep + b][lane] =
                                fq_add(tmp_x_ptrs[4U * rep + b][lane],
                                       fq_mul(wv, xv));
                        }
                    }
                }
            }
            for (rep = 0U; rep < num_reps; rep++) {
                fq4_t rc_cur = r_cur_c[rep];
                for (lane = 0U; lane < w; lane++) {
                    fq4_t fx = {{tmp_x_ptrs[4U * rep + 0U][lane],
                                 tmp_x_ptrs[4U * rep + 1U][lane],
                                 tmp_x_ptrs[4U * rep + 2U][lane],
                                 tmp_x_ptrs[4U * rep + 3U][lane]}};
                    fx = fq4_mul(fx, rc_cur);
                    x_next[4U * rep + 0U][c0 + lane] = fx.c[0];
                    x_next[4U * rep + 1U][c0 + lane] = fx.c[1];
                    x_next[4U * rep + 2U][c0 + lane] = fx.c[2];
                    x_next[4U * rep + 3U][c0 + lane] = fx.c[3];
                    rc_cur = fq4_mul_precomp(rc_cur, &pr_coin[rep]);
                }
                r_cur_c[rep] = rc_cur;
            }
        } else {
            size_t active_rows = full_rows + (has_part ? 1U : 0U);
            size_t bound_cnt = 0U;
            int any_bound = 0;

            for (u = 0U; u < active_rows; u++) {
                size_t idx0 = u * m_next + c0;
                size_t wy = (u < full_rows) ? w : part_w;
                size_t g = row_g[u];

                if (wy == w && idx0 + wy <= tr->gate_offsets[g + 1U]) {
                    for (rep = 0U; rep < num_reps; rep++) {
                        fq4_t gm = fq4_mul(ell_all[rep * kappa + u],
                                           row_rpow[rep * kappa + u]);
                        for (b = 0U; b < 4U; b++) {
                            w_x[(4U * rep + b) * kappa + u] = gm.c[b];
                        }
                    }
                    if (idx0 + w < m_cur &&
                        idx0 + w >= tr->gate_offsets[g + 1U]) {
                        row_g[u] = g + 1U;
                        for (rep = 0U; rep < num_reps; rep++) {
                            row_rpow[rep * kappa + u] = fq4_mul_precomp(
                                row_rpow[rep * kappa + u], &pr_coin[rep]);
                        }
                    }
                } else {
                    const uint32_t *xrow = xp_tile + u * stride;
                    size_t seg0 = 0U;
                    if (!any_bound) {
                        memset(
                            extra_x, 0,
                            num_outs * FQ_NTT_TILE_W * sizeof(uint32_t));
                        memset(
                            extra_acc, 0,
                            num_outs * FQ_NTT_TILE_W * sizeof(uint64_t));
                        any_bound = 1;
                    }
                    for (rep = 0U; rep < num_reps; rep++) {
                        for (b = 0U; b < 4U; b++) {
                            w_x[(4U * rep + b) * kappa + u] = 0U;
                        }
                    }
                    while (seg0 < wy) {
                        size_t rem_g =
                            tr->gate_offsets[g + 1U] - (idx0 + seg0);
                        size_t seg_end =
                            (seg0 + rem_g < wy) ? (seg0 + rem_g) : wy;
                        for (rep = 0U; rep < num_reps; rep++) {
                            fq4_t gm = fq4_mul(ell_all[rep * kappa + u],
                                               row_rpow[rep * kappa + u]);
                            for (b = 0U; b < 4U; b++) {
                                uint64_t wv = (uint64_t)gm.c[b];
                                uint64_t *ea =
                                    extra_acc +
                                    (4U * rep + b) * FQ_NTT_TILE_W;
                                for (lane = seg0; lane < seg_end; lane++) {
                                    ea[lane] += wv * (uint64_t)xrow[lane];
                                }
                            }
                        }
                        seg0 = seg_end;
                        if (idx0 + seg0 < m_cur &&
                            idx0 + seg0 >= tr->gate_offsets[g + 1U]) {
                            g++;
                            for (rep = 0U; rep < num_reps; rep++) {
                                row_rpow[rep * kappa + u] =
                                    fq4_mul_precomp(
                                        row_rpow[rep * kappa + u],
                                        &pr_coin[rep]);
                            }
                        }
                    }
                    row_g[u] = g;
                    bound_cnt++;
                    if (bound_cnt == FQ_LAZY_MAX_TERMS) {
                        size_t idx_ea;
                        for (idx_ea = 0U;
                             idx_ea < num_outs * FQ_NTT_TILE_W; idx_ea++) {
                            uint32_t red = fq_montgomery_reduce_canon(
                                (int64_t)extra_acc[idx_ea]);
                            extra_acc[idx_ea] = 0ULL;
                            red = fq_montgomery_reduce_canon(
                                (int64_t)red * (int64_t)FQ_R2_MOD_Q);
                            extra_x[idx_ea] = fq_add(extra_x[idx_ea], red);
                        }
                        bound_cnt = 0U;
                    }
                }
            }

            if (bound_cnt > 0U) {
                size_t idx_ea;
                for (idx_ea = 0U; idx_ea < num_outs * FQ_NTT_TILE_W;
                     idx_ea++) {
                    uint32_t red = fq_montgomery_reduce_canon(
                        (int64_t)extra_acc[idx_ea]);
                    extra_acc[idx_ea] = 0ULL;
                    red = fq_montgomery_reduce_canon((int64_t)red *
                                                     (int64_t)FQ_R2_MOD_Q);
                    extra_x[idx_ea] = fq_add(extra_x[idx_ea], red);
                }
            }

            fq_tile16_fold_multi(x_next, c0, w_x, kappa, num_outs, xp_tile,
                                 stride, full_rows, w);
            if (any_bound) {
                for (u = 0U; u < num_outs; u++) {
                    const uint32_t *ex = extra_x + u * FQ_NTT_TILE_W;
                    uint32_t *dst = x_next[u] + c0;
                    for (lane = 0U; lane < w; lane++) {
                        dst[lane] = fq_add(dst[lane], ex[lane]);
                    }
                }
            }
        }
    }
    rc = 0;

cleanup:
    free(zeta_pow);
    free(diffs);
    free(inv_d);
    free(all_c);
    free(ell_all);
    free(w_y);
    free(w_x);
    free(tmp_x_buf);
    free(tmp_x_ptrs);
    free(r_cur_c);
    free(pr_coin);
    free(row_g);
    free(row_rpow);
    free(extra_x);
    free(extra_acc);
    free(tstage_x);
    free(tstage_y);
    return rc;
}

typedef struct {
    uint32_t **x_next, **y_next;
    fq4_t *z_cur;
    const fq4_t *resh_c, *r_coins, *s_coins;
    size_t num_reps;
    const mpc_transcript_t *tr;
    int is_tiled;
    size_t kappa, m_cur, m_next, t_begin, t_end;
    int do_z, rc;
} fold_job_t;

static void *fold_job_main(void *arg)
{
    fold_job_t *jb = (fold_job_t *)arg;
    jb->rc = fold_range(jb->x_next, jb->y_next, jb->z_cur, jb->resh_c,
                        jb->r_coins, jb->s_coins, jb->num_reps, jb->tr,
                        jb->is_tiled, jb->kappa, jb->m_cur, jb->m_next,
                        jb->t_begin, jb->t_end, jb->do_z);
    return NULL;
}

/* Level-0 fold; tile ranges run on SIEVE_PREP_THREADS threads. */
int mpc_fold_lvl0_lagrange(uint32_t **x_next, uint32_t **y_next,
                           fq4_t *z_cur, const fq4_t *resh_c,
                           const fq4_t *r_coins, const fq4_t *s_coins,
                           size_t num_reps, const mpc_transcript_t *tr,
                           int is_tiled, size_t kappa, size_t m_cur,
                           size_t m_next)
{
    size_t num_tiles = (m_next + FQ_NTT_TILE_W - 1U) / FQ_NTT_TILE_W;
    size_t nw = mpc_prep_threads();
    fold_job_t jobs[MPC_MAX_PREP_THREADS];
    pthread_t th[MPC_MAX_PREP_THREADS];
    int started[MPC_MAX_PREP_THREADS];
    size_t w;
    int rc = 0;

    if (nw > num_tiles / 2U) {
        nw = num_tiles / 2U;
    }
    if (nw <= 1U) {
        return fold_range(x_next, y_next, z_cur, resh_c, r_coins, s_coins,
                          num_reps, tr, is_tiled, kappa, m_cur, m_next, 0U,
                          num_tiles, 1);
    }
    for (w = 0U; w < nw; w++) {
        jobs[w].x_next = x_next;
        jobs[w].y_next = y_next;
        jobs[w].z_cur = z_cur;
        jobs[w].resh_c = resh_c;
        jobs[w].r_coins = r_coins;
        jobs[w].s_coins = s_coins;
        jobs[w].num_reps = num_reps;
        jobs[w].tr = tr;
        jobs[w].is_tiled = is_tiled;
        jobs[w].kappa = kappa;
        jobs[w].m_cur = m_cur;
        jobs[w].m_next = m_next;
        jobs[w].t_begin = num_tiles * w / nw;
        jobs[w].t_end = num_tiles * (w + 1U) / nw;
        jobs[w].do_z = (w == 0U);
        jobs[w].rc = -1;
        started[w] = 0;
    }
    for (w = 1U; w < nw; w++) {
        started[w] =
            (pthread_create(&th[w], NULL, fold_job_main, &jobs[w]) == 0);
        if (!started[w]) {
            (void)fold_job_main(&jobs[w]);
        }
    }
    (void)fold_job_main(&jobs[0]);
    for (w = 1U; w < nw; w++) {
        if (started[w]) {
            (void)pthread_join(th[w], NULL);
        }
    }
    for (w = 0U; w < nw; w++) {
        if (jobs[w].rc != 0) {
            rc = -1;
        }
    }
    return rc;
}

#define POLY_EVAL_TILE 256U

static void combine_fq4_prods(uint32_t *out_c[4], size_t c0,
                              const uint32_t *prod_buf, uint32_t *tmp_vec,
                              size_t w)
{
    uint32_t beta = MPC_EXT_BETA;
    const uint32_t *t_ptr = tmp_vec;

#define P_AB(ai, bi) (prod_buf + ((ai)*4U + (bi)) * POLY_EVAL_TILE)
    fq_vec_add(tmp_vec, P_AB(1U, 3U), P_AB(2U, 2U), w);
    fq_vec_add(tmp_vec, tmp_vec, P_AB(3U, 1U), w);
    fq_vec_lincomb(tmp_vec, &beta, &t_ptr, 1U, w);
    fq_vec_add(out_c[0] + c0, P_AB(0U, 0U), tmp_vec, w);

    fq_vec_add(tmp_vec, P_AB(2U, 3U), P_AB(3U, 2U), w);
    fq_vec_lincomb(tmp_vec, &beta, &t_ptr, 1U, w);
    fq_vec_add(out_c[1] + c0, P_AB(0U, 1U), P_AB(1U, 0U), w);
    fq_vec_add(out_c[1] + c0, out_c[1] + c0, tmp_vec, w);

    {
        const uint32_t *p33 = P_AB(3U, 3U);
        fq_vec_lincomb(tmp_vec, &beta, &p33, 1U, w);
    }
    fq_vec_add(out_c[2] + c0, P_AB(0U, 2U), P_AB(1U, 1U), w);
    fq_vec_add(out_c[2] + c0, out_c[2] + c0, P_AB(2U, 0U), w);
    fq_vec_add(out_c[2] + c0, out_c[2] + c0, tmp_vec, w);

    fq_vec_add(out_c[3] + c0, P_AB(0U, 3U), P_AB(1U, 2U), w);
    fq_vec_add(tmp_vec, P_AB(2U, 1U), P_AB(3U, 0U), w);
    fq_vec_add(out_c[3] + c0, out_c[3] + c0, tmp_vec, w);
#undef P_AB
}

int fq4_eval_poly_vec(uint32_t *out_c[4],
                      const uint32_t *const coeffs_c[4], size_t deg_plus_1,
                      size_t vec_len, fq4_t s)
{
    uint32_t *spow_all = NULL;
    uint32_t *spow[4];
    const uint32_t **ptrs = NULL;
    uint32_t prod_buf[16U * POLY_EVAL_TILE];
    uint32_t tmp_vec[POLY_EVAL_TILE];
    fq4_t cur = fq4_one();
    fq4_mul_precomp_t ps;
    size_t u, a, b, c0;

    if (deg_plus_1 == 0U || vec_len == 0U) {
        return -1;
    }

    spow_all = (uint32_t *)malloc(4U * deg_plus_1 * sizeof(uint32_t));
    ptrs =
        (const uint32_t **)malloc(deg_plus_1 * sizeof(const uint32_t *));
    if (!spow_all || !ptrs) {
        free(spow_all);
        free((void *)ptrs);
        return -1;
    }
    for (b = 0U; b < 4U; b++) {
        spow[b] = spow_all + b * deg_plus_1;
    }

    fq4_precomp_init(&ps, s);
    for (u = 0U; u < deg_plus_1; u++) {
        spow[0][u] = cur.c[0];
        spow[1][u] = cur.c[1];
        spow[2][u] = cur.c[2];
        spow[3][u] = cur.c[3];
        cur = fq4_mul_precomp(cur, &ps);
    }

    for (c0 = 0U; c0 < vec_len; c0 += POLY_EVAL_TILE) {
        size_t w = (vec_len - c0 < POLY_EVAL_TILE) ? (vec_len - c0)
                                                   : POLY_EVAL_TILE;
        for (a = 0U; a < 4U; a++) {
            for (u = 0U; u < deg_plus_1; u++) {
                ptrs[u] = coeffs_c[a] + u * vec_len + c0;
            }
            for (b = 0U; b < 4U; b++) {
                fq_vec_lincomb(prod_buf + (a * 4U + b) * POLY_EVAL_TILE,
                               spow[b], ptrs, deg_plus_1, w);
            }
        }
        combine_fq4_prods(out_c, c0, prod_buf, tmp_vec, w);
    }

    free(spow_all);
    free((void *)ptrs);
    return 0;
}

int fq_eval_poly_vec_at_fq4(uint32_t *out_c[4], const uint32_t *coeffs_fq,
                            size_t deg_plus_1, size_t vec_len, fq4_t s)
{
    uint32_t *spow_all = NULL;
    uint32_t *spow[4];
    const uint32_t **ptrs = NULL;
    fq4_t cur = fq4_one();
    fq4_mul_precomp_t ps;
    size_t u, b, c0;

    if (deg_plus_1 == 0U || vec_len == 0U) {
        return -1;
    }

    spow_all = (uint32_t *)malloc(4U * deg_plus_1 * sizeof(uint32_t));
    ptrs =
        (const uint32_t **)malloc(deg_plus_1 * sizeof(const uint32_t *));
    if (!spow_all || !ptrs) {
        free(spow_all);
        free((void *)ptrs);
        return -1;
    }
    for (b = 0U; b < 4U; b++) {
        spow[b] = spow_all + b * deg_plus_1;
    }

    fq4_precomp_init(&ps, s);
    for (u = 0U; u < deg_plus_1; u++) {
        spow[0][u] = cur.c[0];
        spow[1][u] = cur.c[1];
        spow[2][u] = cur.c[2];
        spow[3][u] = cur.c[3];
        cur = fq4_mul_precomp(cur, &ps);
    }

    for (c0 = 0U; c0 < vec_len; c0 += POLY_EVAL_TILE) {
        size_t w = (vec_len - c0 < POLY_EVAL_TILE) ? (vec_len - c0)
                                                   : POLY_EVAL_TILE;
        for (u = 0U; u < deg_plus_1; u++) {
            ptrs[u] = coeffs_fq + u * vec_len + c0;
        }
        for (b = 0U; b < 4U; b++) {
            fq_vec_lincomb(out_c[b] + c0, spow[b], ptrs, deg_plus_1, w);
        }
    }

    free(spow_all);
    free((void *)ptrs);
    return 0;
}

fq4_t fq4_coset_bary_eval(const fq4_t *c_vals, size_t kappa, fq4_t s)
{
    size_t num_nodes = 2U * kappa - 1U;
    uint32_t *nodes = (uint32_t *)malloc(num_nodes * sizeof(uint32_t));
    fq4_t *diffs = (fq4_t *)malloc(num_nodes * sizeof(fq4_t));
    fq4_t *inv_d = (fq4_t *)malloc(num_nodes * sizeof(fq4_t));
    uint32_t eta_miss = 0U;
    uint32_t inv_2k = fq_inv((uint32_t)(2U * kappa));
    fq4_t num_acc = fq4_zero();
    fq4_t den_acc = fq4_zero();
    size_t j;

    if (!nodes || !diffs || !inv_d) {
        free(nodes);
        free(diffs);
        free(inv_d);
        return fq4_zero();
    }

    fq_coset_nodes(nodes, &eta_miss, kappa);

    for (j = 0U; j < num_nodes; j++) {
        fq4_t eta_j = fq4_from_fq(nodes[j]);
        if (fq4_eq(s, eta_j)) {
            fq4_t exact = c_vals[j];
            free(nodes);
            free(diffs);
            free(inv_d);
            return exact;
        }
        diffs[j] = fq4_sub(s, eta_j);
    }

    fq4_batch_inv_nonzero(inv_d, diffs, num_nodes);

    for (j = 0U; j < num_nodes; j++) {
        uint32_t w_j =
            fq_mul(fq_mul(nodes[j], fq_sub(nodes[j], eta_miss)), inv_2k);
        fq4_t term = fq4_mul_fq(inv_d[j], w_j);
        num_acc = fq4_add(num_acc, fq4_mul(term, c_vals[j]));
        den_acc = fq4_add(den_acc, term);
    }

    free(nodes);
    free(diffs);
    free(inv_d);
    return fq4_mul(num_acc, fq4_inv(den_acc));
}

/*
 * Compute barycentric weights w[j] = (-1)^{R - j} / (j! * (R - j)!) mod q
 * for consecutive integer nodes 0, 1, ..., R in O(R) operations.
 */
static int seq_bary_weights(uint32_t *w_out, size_t max_deg)
{
    uint32_t *inv_fact =
        (uint32_t *)malloc((max_deg + 1U) * sizeof(uint32_t));
    uint32_t fact = 1U;
    size_t j;

    if (inv_fact == NULL) {
        return -1;
    }

    for (j = 1U; j <= max_deg; j++) {
        fact = fq_mul(fact, (uint32_t)j);
    }
    inv_fact[max_deg] = fq_inv(fact);
    for (j = max_deg; j > 0U; j--) {
        inv_fact[j - 1U] = fq_mul(inv_fact[j], (uint32_t)j);
    }

    for (j = 0U; j <= max_deg; j++) {
        uint32_t w = fq_mul(inv_fact[j], inv_fact[max_deg - j]);
        if (((max_deg - j) & 1U) != 0U) {
            w = fq_neg(w);
        }
        w_out[j] = w;
    }

    free(inv_fact);
    return 0;
}

int fq_seq_extrapolate_vec(uint32_t *ext_out, const uint32_t *evals_in,
                           size_t r, size_t vec_len)
{
    uint32_t *bary = NULL;
    uint32_t *coeffs = NULL;
    uint32_t *diffs = NULL;
    uint32_t *inv_diffs = NULL;
    const uint32_t **ptrs = NULL;
    size_t u, k;

    if (r < 2U || vec_len == 0U) {
        return -1;
    }

    bary = (uint32_t *)malloc(r * sizeof(uint32_t));
    coeffs = (uint32_t *)malloc(r * sizeof(uint32_t));
    diffs = (uint32_t *)malloc((2U * r) * sizeof(uint32_t));
    inv_diffs = (uint32_t *)malloc((2U * r) * sizeof(uint32_t));
    ptrs = (const uint32_t **)malloc(r * sizeof(const uint32_t *));
    if (!bary || !coeffs || !diffs || !inv_diffs || !ptrs ||
        seq_bary_weights(bary, r - 1U) != 0) {
        free(bary);
        free(coeffs);
        free(diffs);
        free(inv_diffs);
        free((void *)ptrs);
        return -1;
    }

    diffs[0] = 1U;
    for (u = 1U; u < 2U * r; u++) {
        diffs[u] = (uint32_t)u;
    }
    fq_batch_inv(inv_diffs, diffs, 2U * r);

    for (u = 0U; u < r; u++) {
        ptrs[u] = evals_in + u * vec_len;
    }

    for (k = 0U; k < r - 1U; k++) {
        size_t x = r + k;
        uint32_t den = 0U;
        uint32_t inv_den;
        for (u = 0U; u < r; u++) {
            uint32_t t = fq_mul(bary[u], inv_diffs[x - u]);
            coeffs[u] = t;
            den = fq_add(den, t);
        }
        inv_den = fq_inv(den);
        for (u = 0U; u < r; u++) {
            coeffs[u] = fq_mul(coeffs[u], inv_den);
        }
        fq_vec_lincomb(ext_out + k * vec_len, coeffs, ptrs, r, vec_len);
    }

    free(bary);
    free(coeffs);
    free(diffs);
    free(inv_diffs);
    free((void *)ptrs);
    return 0;
}

static int seq_lagrange_at_s(fq4_t *l_out, size_t max_deg, fq4_t s)
{
    uint32_t *bary = (uint32_t *)malloc((max_deg + 1U) * sizeof(uint32_t));
    fq4_t *diffs = (fq4_t *)malloc((max_deg + 1U) * sizeof(fq4_t));
    fq4_t *inv_d = (fq4_t *)malloc((max_deg + 1U) * sizeof(fq4_t));
    fq4_t den = fq4_zero();
    fq4_t inv_den;
    fq4_mul_precomp_t p_inv;
    size_t j;

    if (!bary || !diffs || !inv_d ||
        seq_bary_weights(bary, max_deg) != 0) {
        free(bary);
        free(diffs);
        free(inv_d);
        return -1;
    }

    for (j = 0U; j <= max_deg; j++) {
        fq4_t ej = fq4_from_fq((uint32_t)j);
        if (fq4_eq(s, ej)) {
            size_t u;
            for (u = 0U; u <= max_deg; u++) {
                l_out[u] = (u == j) ? fq4_one() : fq4_zero();
            }
            free(bary);
            free(diffs);
            free(inv_d);
            return 0;
        }
        diffs[j] = fq4_sub(s, ej);
    }

    fq4_batch_inv_nonzero(inv_d, diffs, max_deg + 1U);

    for (j = 0U; j <= max_deg; j++) {
        fq4_t term = fq4_mul_fq(inv_d[j], bary[j]);
        l_out[j] = term;
        den = fq4_add(den, term);
    }
    inv_den = fq4_inv(den);
    fq4_precomp_init(&p_inv, inv_den);
    for (j = 0U; j <= max_deg; j++) {
        l_out[j] = fq4_mul_precomp(l_out[j], &p_inv);
    }

    free(bary);
    free(diffs);
    free(inv_d);
    return 0;
}

int fq4_seq_eval_vec(uint32_t *out_c[4], const uint32_t *const evals_c[4],
                     size_t r, size_t vec_len, fq4_t s)
{
    fq4_t *lag = (fq4_t *)malloc(r * sizeof(fq4_t));
    uint32_t *lc_all = (uint32_t *)malloc(4U * r * sizeof(uint32_t));
    uint32_t *lc[4];
    const uint32_t **ptrs =
        (const uint32_t **)malloc(r * sizeof(const uint32_t *));
    uint32_t prod_buf[16U * POLY_EVAL_TILE];
    uint32_t tmp_vec[POLY_EVAL_TILE];
    size_t u, a, b, c0;

    if (!lag || !lc_all || !ptrs ||
        seq_lagrange_at_s(lag, r - 1U, s) != 0) {
        free(lag);
        free(lc_all);
        free((void *)ptrs);
        return -1;
    }
    for (b = 0U; b < 4U; b++) {
        lc[b] = lc_all + b * r;
    }

    for (u = 0U; u < r; u++) {
        lc[0][u] = lag[u].c[0];
        lc[1][u] = lag[u].c[1];
        lc[2][u] = lag[u].c[2];
        lc[3][u] = lag[u].c[3];
    }

    for (c0 = 0U; c0 < vec_len; c0 += POLY_EVAL_TILE) {
        size_t w = (vec_len - c0 < POLY_EVAL_TILE) ? (vec_len - c0)
                                                   : POLY_EVAL_TILE;
        for (a = 0U; a < 4U; a++) {
            for (u = 0U; u < r; u++) {
                ptrs[u] = evals_c[a] + u * vec_len + c0;
            }
            for (b = 0U; b < 4U; b++) {
                fq_vec_lincomb(prod_buf + (a * 4U + b) * POLY_EVAL_TILE,
                               lc[b], ptrs, r, w);
            }
        }
        combine_fq4_prods(out_c, c0, prod_buf, tmp_vec, w);
    }

    free(lag);
    free(lc_all);
    free((void *)ptrs);
    return 0;
}

int fq_seq_eval_vec_at_fq4(uint32_t *out_c[4], const uint32_t *evals_fq,
                           size_t r, size_t vec_len, fq4_t s)
{
    fq4_t *lag = (fq4_t *)malloc(r * sizeof(fq4_t));
    uint32_t *lc_all = (uint32_t *)malloc(4U * r * sizeof(uint32_t));
    uint32_t *lc[4];
    const uint32_t **ptrs =
        (const uint32_t **)malloc(r * sizeof(const uint32_t *));
    size_t u, b, c0;

    if (!lag || !lc_all || !ptrs ||
        seq_lagrange_at_s(lag, r - 1U, s) != 0) {
        free(lag);
        free(lc_all);
        free((void *)ptrs);
        return -1;
    }
    for (b = 0U; b < 4U; b++) {
        lc[b] = lc_all + b * r;
    }

    for (u = 0U; u < r; u++) {
        lc[0][u] = lag[u].c[0];
        lc[1][u] = lag[u].c[1];
        lc[2][u] = lag[u].c[2];
        lc[3][u] = lag[u].c[3];
    }

    for (c0 = 0U; c0 < vec_len; c0 += POLY_EVAL_TILE) {
        size_t w = (vec_len - c0 < POLY_EVAL_TILE) ? (vec_len - c0)
                                                   : POLY_EVAL_TILE;
        for (u = 0U; u < r; u++) {
            ptrs[u] = evals_fq + u * vec_len + c0;
        }
        for (b = 0U; b < 4U; b++) {
            fq_vec_lincomb(out_c[b] + c0, lc[b], ptrs, r, w);
        }
    }

    free(lag);
    free(lc_all);
    free((void *)ptrs);
    return 0;
}

static int seq_extrapolate_scalars_impl(fq4_t *a_ext, fq4_t *b_ext,
                                        const fq4_t *a_in,
                                        const fq4_t *b_in, size_t h)
{
    uint32_t *bary = NULL;
    uint32_t *inv_diffs = NULL;
    uint32_t *diffs = NULL;
    size_t k, u;

    if (h == 0U) {
        return 0;
    }

    bary = (uint32_t *)malloc((h + 1U) * sizeof(uint32_t));
    inv_diffs = (uint32_t *)malloc((2U * h + 1U) * sizeof(uint32_t));
    diffs = (uint32_t *)malloc((2U * h + 1U) * sizeof(uint32_t));
    if (!bary || !inv_diffs || !diffs || seq_bary_weights(bary, h) != 0) {
        free(bary);
        free(inv_diffs);
        free(diffs);
        return -1;
    }

    diffs[0] = 1U;
    for (u = 1U; u <= 2U * h; u++) {
        diffs[u] = (uint32_t)u;
    }
    fq_batch_inv(inv_diffs, diffs, 2U * h + 1U);

    if (h > 32U && h <= 4096U) {
        /*
         * Exact Toeplitz cyclic convolution of length N = 2^ceil(log2(2h))
         * <= 8192 via `fq_ntt_16_stages`, packing:
         *   lanes 0..3: P_a[0..3] = bary[u] * a_in[u].c[0..3],
         *   lanes 4..7: P_b[0..3] = bary[u] * b_in[u].c[0..3] (if b_in),
         *   lane 8:     P_den     = bary[u],
         *   lane 9:     Q         = inv_diffs[w + 1] (0 <= w < 2*h).
         * Because 0 <= k + v <= 2*h - 1 < N for 0 <= k < h and 0 <= v <=
         * h, cyclic indices never wrap around N.
         */
        size_t n_ntt = 64U;
        while (n_ntt < 2U * h) {
            n_ntt <<= 1U;
        }
        {
            size_t *bitrev = (size_t *)malloc(n_ntt * sizeof(size_t));
            uint32_t *tw_fwd =
                (uint32_t *)malloc(n_ntt * sizeof(uint32_t));
            uint32_t *tw_inv =
                (uint32_t *)malloc(n_ntt * sizeof(uint32_t));
            uint32_t *tile = (uint32_t *)calloc(n_ntt * FQ_NTT_TILE_W,
                                                sizeof(uint32_t));
            uint32_t *tile_out = (uint32_t *)malloc(n_ntt * FQ_NTT_TILE_W *
                                                    sizeof(uint32_t));
            uint32_t *den_arr = (uint32_t *)malloc(h * sizeof(uint32_t));
            uint32_t *inv_den = (uint32_t *)malloc(h * sizeof(uint32_t));

            if (bitrev && tw_fwd && tw_inv && tile && tile_out &&
                den_arr && inv_den) {
                uint32_t root = fq_pow_u64_local(
                    MPC_OMEGA_8192, 8192ULL / (uint64_t)n_ntt);
                uint32_t inv_root = fq_inv(root);
                uint32_t inv_n_m = fq_to_mont(fq_inv((uint32_t)n_ntt));
                size_t v, idx;

                ntt_precomp_tables(bitrev, tw_fwd, n_ntt, root);
                ntt_precomp_tables(bitrev, tw_inv, n_ntt, inv_root);

                for (v = 0U; v <= h; v++) {
                    size_t cyc = (v == 0U) ? 0U : (n_ntt - v);
                    uint32_t *sl = tile + bitrev[cyc] * FQ_NTT_TILE_W;
                    size_t src_u = h - v;
                    uint32_t bw = bary[src_u];
                    sl[0] = fq_mul(bw, a_in[src_u].c[0]);
                    sl[1] = fq_mul(bw, a_in[src_u].c[1]);
                    sl[2] = fq_mul(bw, a_in[src_u].c[2]);
                    sl[3] = fq_mul(bw, a_in[src_u].c[3]);
                    if (b_in != NULL) {
                        sl[4] = fq_mul(bw, b_in[src_u].c[0]);
                        sl[5] = fq_mul(bw, b_in[src_u].c[1]);
                        sl[6] = fq_mul(bw, b_in[src_u].c[2]);
                        sl[7] = fq_mul(bw, b_in[src_u].c[3]);
                    }
                    sl[8] = bw;
                }
                for (u = 0U; u < 2U * h; u++) {
                    tile[bitrev[u] * FQ_NTT_TILE_W + 9U] =
                        inv_diffs[u + 1U];
                }

                fq_ntt_16_stages(tile, n_ntt, tw_fwd);

                for (idx = 0U; idx < n_ntt; idx++) {
                    const uint32_t *src = tile + idx * FQ_NTT_TILE_W;
                    uint32_t *dst = tile_out + bitrev[idx] * FQ_NTT_TILE_W;
                    uint32_t qm = fq_to_mont(src[9]);
                    size_t c;
                    for (c = 0U; c < 9U; c++) {
                        dst[c] = fq_montgomery_reduce_canon(
                            (int64_t)src[c] * (int64_t)qm);
                    }
                    for (; c < FQ_NTT_TILE_W; c++) {
                        dst[c] = 0U;
                    }
                }

                fq_ntt_16_stages(tile_out, n_ntt, tw_inv);

                for (k = 0U; k < h; k++) {
                    const uint32_t *sl = tile_out + k * FQ_NTT_TILE_W;
                    den_arr[k] = fq_montgomery_reduce_canon(
                        (int64_t)sl[8] * (int64_t)inv_n_m);
                }
                fq_batch_inv(inv_den, den_arr, h);

                for (k = 0U; k < h; k++) {
                    const uint32_t *sl = tile_out + k * FQ_NTT_TILE_W;
                    uint32_t scale_m =
                        fq_to_mont(fq_montgomery_reduce_canon(
                            (int64_t)inv_den[k] * (int64_t)inv_n_m));
                    a_ext[k].c[0] = fq_montgomery_reduce_canon(
                        (int64_t)sl[0] * (int64_t)scale_m);
                    a_ext[k].c[1] = fq_montgomery_reduce_canon(
                        (int64_t)sl[1] * (int64_t)scale_m);
                    a_ext[k].c[2] = fq_montgomery_reduce_canon(
                        (int64_t)sl[2] * (int64_t)scale_m);
                    a_ext[k].c[3] = fq_montgomery_reduce_canon(
                        (int64_t)sl[3] * (int64_t)scale_m);
                    if (b_ext != NULL && b_in != NULL) {
                        b_ext[k].c[0] = fq_montgomery_reduce_canon(
                            (int64_t)sl[4] * (int64_t)scale_m);
                        b_ext[k].c[1] = fq_montgomery_reduce_canon(
                            (int64_t)sl[5] * (int64_t)scale_m);
                        b_ext[k].c[2] = fq_montgomery_reduce_canon(
                            (int64_t)sl[6] * (int64_t)scale_m);
                        b_ext[k].c[3] = fq_montgomery_reduce_canon(
                            (int64_t)sl[7] * (int64_t)scale_m);
                    }
                }

                free(bitrev);
                free(tw_fwd);
                free(tw_inv);
                free(tile);
                free(tile_out);
                free(den_arr);
                free(inv_den);
                free(bary);
                free(inv_diffs);
                free(diffs);
                return 0;
            }
            free(bitrev);
            free(tw_fwd);
            free(tw_inv);
            free(tile);
            free(tile_out);
            free(den_arr);
            free(inv_den);
        }
    }

    for (k = 0U; k < h; k++) {
        size_t x = h + 1U + k;
        uint32_t den = 0U;
        uint32_t inv_den;
        fq4_t na = fq4_zero();
        fq4_t nb = fq4_zero();
        for (u = 0U; u <= h; u++) {
            uint32_t t = fq_mul(bary[u], inv_diffs[x - u]);
            den = fq_add(den, t);
            na = fq4_add(na, fq4_mul_fq(a_in[u], t));
            if (b_ext != NULL && b_in != NULL) {
                nb = fq4_add(nb, fq4_mul_fq(b_in[u], t));
            }
        }
        inv_den = fq_inv(den);
        a_ext[k] = fq4_mul_fq(na, inv_den);
        if (b_ext != NULL && b_in != NULL) {
            b_ext[k] = fq4_mul_fq(nb, inv_den);
        }
    }

    free(bary);
    free(inv_diffs);
    free(diffs);
    return 0;
}

int fq4_seq_extrapolate_scalars(fq4_t *ext_out, const fq4_t *in_vals,
                                size_t h)
{
    return seq_extrapolate_scalars_impl(ext_out, NULL, in_vals, NULL, h);
}

int fq4_seq_extrapolate_scalars_pair(fq4_t *a_ext, fq4_t *b_ext,
                                     const fq4_t *a_in, const fq4_t *b_in,
                                     size_t h)
{
    return seq_extrapolate_scalars_impl(a_ext, b_ext, a_in, b_in, h);
}

int fq4_seq_eval_scalar(fq4_t *out, const fq4_t *vals, size_t max_deg,
                        fq4_t s)
{
    fq4_t *lag = (fq4_t *)malloc((max_deg + 1U) * sizeof(fq4_t));
    fq4_t acc = fq4_zero();
    size_t j;

    if (lag == NULL || seq_lagrange_at_s(lag, max_deg, s) != 0) {
        free(lag);
        return -1;
    }

    for (j = 0U; j <= max_deg; j++) {
        acc = fq4_add(acc, fq4_mul(lag[j], vals[j]));
    }
    *out = acc;
    free(lag);
    return 0;
}
