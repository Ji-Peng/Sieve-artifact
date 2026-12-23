/*
 * Baseline implementation of the Quorus 2.0 four-round threshold ML-DSA
 * online signing protocol (ePrint 2026/3044, Section 5, Protocol 4 and
 * Procedures 1-3) with trusted-dealer preprocessing bundles.
 */

#include "q2_online.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "gate/gate.h"

#define Q2_OMEGA_8192 1938117U
#define Q2_PRIM_ROOT 10U
#define Q2_DLOG_HASH_SIZE 128U
#define Q2_RECV_STRIDE (2U * Q2_D + 16U)

#define Q2_BZ ((uint32_t)(MLDSA_GAMMA1 - MLDSA_BETA))
#define Q2_BW ((uint32_t)(MLDSA_GAMMA2 - MLDSA_BETA))
#define Q2_CZ (2U * Q2_BZ - 1U)
#define Q2_CW (2U * Q2_BW - 1U)

typedef struct {
    uint32_t key;
    int8_t exp;
} q2_dlog_slot_t;

static pthread_once_t g_q2_once = PTHREAD_ONCE_INIT;
static uint32_t g_q2_gen = 0U;
static uint32_t g_q2_gen_pow[Q2_DELTA];
static q2_dlog_slot_t g_q2_dlog_tab[Q2_DLOG_HASH_SIZE];

/* Multilinear coefficients for Procedure 3 (LTBitsLocal) over 5-bit and
 * 4-bit blocks, indexed by [t_blk][subset_mask]. */
static uint32_t g_q2_lt5_L[32][32];
static uint32_t g_q2_lt5_E[32][32];
static uint32_t g_q2_lt4_L[16][16];
static uint32_t g_q2_lt4_E[16][16];

/* Offset of singleton bit `bit` (0..22) inside a 123-element mono slice.
 */
static uint8_t g_q2_bit_mono_idx[Q2_MASK_BITS];

/* Threshold polynomial Q_5(X) of degree <= 23 interpolating 1{s >= 16}
 * on s in {0, ..., 23}, and binomial shift table B[h][m] such that
 * Q_5(u - X) = sum_{h=0..23} (sum_{m=0..23-h} B[h][m] * u^m) * X^h. */
static uint32_t g_q2_poly_q5[Q2_SCORE_DEG + 1U];
static uint32_t g_q2_shift_B[Q2_SCORE_DEG + 1U][Q2_SCORE_DEG + 1U];

static void q2_store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void q2_store_le64(uint8_t out[8], uint64_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
    out[4] = (uint8_t)((v >> 32) & 0xFFU);
    out[5] = (uint8_t)((v >> 40) & 0xFFU);
    out[6] = (uint8_t)((v >> 48) & 0xFFU);
    out[7] = (uint8_t)((v >> 56) & 0xFFU);
}

static uint32_t q2_i32_to_fq(int32_t x)
{
    int64_t r = (int64_t)x % (int64_t)FQ_Q;
    if (r < 0) {
        r += (int64_t)FQ_Q;
    }
    return (uint32_t)r;
}

static uint32_t q2_pow_fq(uint32_t base, uint64_t exp)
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

static uint32_t q2_dlog_hash(uint32_t val)
{
    return ((val * 2654435761U) >> 25U) & (Q2_DLOG_HASH_SIZE - 1U);
}

/* Build multilinear coefficient tables directly from Procedure 3. */
static void q2_build_block_tables(size_t width, uint32_t *L_tab,
                                  uint32_t *E_tab, size_t stride)
{
    size_t n_vals = (size_t)1U << width;
    size_t t_val;

    for (t_val = 0U; t_val < n_vals; t_val++) {
        uint32_t P[6][32];
        uint32_t L_acc[32];
        size_t h, mask;

        memset(P, 0, sizeof(P));
        memset(L_acc, 0, sizeof(L_acc));
        P[0][0] = 1U;

        for (h = 1U; h <= width; h++) {
            size_t bit_k = width - h;
            uint32_t t_bit = (uint32_t)((t_val >> bit_k) & 1U);
            uint32_t c0 = (t_bit == 0U) ? 1U : 0U;
            uint32_t c1 = (t_bit == 0U) ? (FQ_Q - 1U) : 1U;

            for (mask = 0U; mask < n_vals; mask++) {
                if ((mask & ((size_t)1U << bit_k)) == 0U) {
                    uint32_t base_c = P[h - 1U][mask];
                    P[h][mask] = fq_mul(base_c, c0);
                    P[h][mask | ((size_t)1U << bit_k)] =
                        fq_mul(base_c, c1);
                }
            }

            if (t_bit == 0U) {
                for (mask = 0U; mask < n_vals; mask++) {
                    uint32_t diff = fq_sub(P[h - 1U][mask], P[h][mask]);
                    L_acc[mask] = fq_add(L_acc[mask], diff);
                }
            }
        }

        for (mask = 0U; mask < n_vals; mask++) {
            L_tab[t_val * stride + mask] = L_acc[mask];
            E_tab[t_val * stride + mask] = P[width][mask];
        }
    }
}

static void q2_init_tables_once(void)
{
    static const size_t blk_widths[Q2_NUM_BLOCKS] = {5U, 5U, 5U, 4U, 4U};
    static const size_t blk_shifts[Q2_NUM_BLOCKS] = {18U, 13U, 8U, 4U, 0U};
    uint32_t binom[Q2_SCORE_DEG + 1U][Q2_SCORE_DEG + 1U];
    size_t b_idx, mono_off, s, j, k, h, m;

    /* 1. Canonical generator g of multiplicative order delta in F_q^*. */
    g_q2_gen = q2_pow_fq(Q2_PRIM_ROOT,
                         (uint64_t)(FQ_Q - 1U) / (uint64_t)Q2_DELTA);
    for (s = 0U; s < Q2_DLOG_HASH_SIZE; s++) {
        g_q2_dlog_tab[s].key = 0xFFFFFFFFU;
        g_q2_dlog_tab[s].exp = -1;
    }
    g_q2_gen_pow[0] = 1U;
    for (s = 1U; s < Q2_DELTA; s++) {
        g_q2_gen_pow[s] = fq_mul(g_q2_gen_pow[s - 1U], g_q2_gen);
    }
    for (s = 0U; s < Q2_DELTA; s++) {
        uint32_t val = g_q2_gen_pow[s];
        uint32_t slot = q2_dlog_hash(val);
        while (g_q2_dlog_tab[slot].key != 0xFFFFFFFFU) {
            slot = (slot + 1U) & (Q2_DLOG_HASH_SIZE - 1U);
        }
        g_q2_dlog_tab[slot].key = val;
        g_q2_dlog_tab[slot].exp = (int8_t)s;
    }

    /* 2. Multilinear LTBitsLocal block tables for widths 5 and 4. */
    q2_build_block_tables(5U, &g_q2_lt5_L[0][0], &g_q2_lt5_E[0][0], 32U);
    q2_build_block_tables(4U, &g_q2_lt4_L[0][0], &g_q2_lt4_E[0][0], 16U);

    /* 3. Singleton bit offsets inside the 123-element mono slice. */
    mono_off = 0U;
    for (b_idx = 0U; b_idx < Q2_NUM_BLOCKS; b_idx++) {
        size_t w = blk_widths[b_idx];
        size_t sh = blk_shifts[b_idx];
        for (k = 0U; k < w; k++) {
            size_t mask = (size_t)1U << k;
            g_q2_bit_mono_idx[sh + k] = (uint8_t)(mono_off + mask - 1U);
        }
        mono_off += ((size_t)1U << w) - 1U;
    }

    /* 4. Lagrange interpolation of Q_5(s) = 1{s >= 16} on s = 0..23. */
    memset(g_q2_poly_q5, 0, sizeof(g_q2_poly_q5));
    for (s = Q2_SCORE_THRESHOLD; s <= Q2_SCORE_DEG; s++) {
        uint32_t basis[Q2_SCORE_DEG + 1U];
        uint32_t den = 1U;
        size_t deg = 0U;

        for (j = 0U; j <= Q2_SCORE_DEG; j++) {
            if (j != s) {
                uint32_t diff = (s > j) ? (uint32_t)(s - j)
                                        : (FQ_Q - (uint32_t)(j - s));
                den = fq_mul(den, diff);
            }
        }

        memset(basis, 0, sizeof(basis));
        basis[0] = fq_inv(den);

        for (j = 0U; j <= Q2_SCORE_DEG; j++) {
            uint32_t neg_j;
            if (j == s) {
                continue;
            }
            neg_j = (j == 0U) ? 0U : (FQ_Q - (uint32_t)j);
            for (k = deg + 1U; k > 0U; k--) {
                basis[k] = fq_add(basis[k - 1U], fq_mul(basis[k], neg_j));
            }
            basis[0] = fq_mul(basis[0], neg_j);
            deg++;
        }

        for (k = 0U; k <= Q2_SCORE_DEG; k++) {
            g_q2_poly_q5[k] = fq_add(g_q2_poly_q5[k], basis[k]);
        }
    }

    /* 5. Binomial expansion table for Q_5(u - X) = sum_h c_h(u) X^h. */
    memset(binom, 0, sizeof(binom));
    for (k = 0U; k <= Q2_SCORE_DEG; k++) {
        binom[k][0] = 1U;
        binom[k][k] = 1U;
        for (h = 1U; h < k; h++) {
            binom[k][h] = fq_add(binom[k - 1U][h - 1U], binom[k - 1U][h]);
        }
    }

    memset(g_q2_shift_B, 0, sizeof(g_q2_shift_B));
    for (h = 0U; h <= Q2_SCORE_DEG; h++) {
        for (m = 0U; m <= Q2_SCORE_DEG - h; m++) {
            uint32_t term = fq_mul(g_q2_poly_q5[h + m], binom[h + m][h]);
            if ((h & 1U) != 0U) {
                term = fq_neg(term);
            }
            g_q2_shift_B[h][m] = term;
        }
    }
}

void q2_init_tables(void)
{
    (void)pthread_once(&g_q2_once, q2_init_tables_once);
}

uint32_t q2_subgroup_generator(void)
{
    q2_init_tables();
    return g_q2_gen;
}

int q2_discrete_log(uint32_t G_elem)
{
    uint32_t slot;

    if (G_elem >= FQ_Q) {
        return -1;
    }
    q2_init_tables();
    slot = q2_dlog_hash(G_elem);
    while (g_q2_dlog_tab[slot].key != 0xFFFFFFFFU) {
        if (g_q2_dlog_tab[slot].key == G_elem) {
            return (int)g_q2_dlog_tab[slot].exp;
        }
        slot = (slot + 1U) & (Q2_DLOG_HASH_SIZE - 1U);
    }
    return -1;
}

void q2_ltbits_local(size_t width, uint32_t t_blk,
                     const uint32_t *r_blk_shares, uint32_t *L_share_out,
                     uint32_t *E_share_out)
{
    const uint32_t *cL;
    const uint32_t *cE;
    uint64_t acc_L;
    uint64_t acc_E;
    size_t n_sub, m;

    q2_init_tables();

    if (width == 5U) {
        t_blk &= 0x1FU;
        cL = g_q2_lt5_L[t_blk];
        cE = g_q2_lt5_E[t_blk];
        n_sub = 31U;
    } else {
        t_blk &= 0x0FU;
        cL = g_q2_lt4_L[t_blk];
        cE = g_q2_lt4_E[t_blk];
        n_sub = 15U;
    }

    acc_L = (uint64_t)cL[0];
    acc_E = (uint64_t)cE[0];
    for (m = 0U; m < n_sub; m++) {
        uint64_t sh = (uint64_t)r_blk_shares[m];
        acc_L += (uint64_t)cL[m + 1U] * sh;
        acc_E += (uint64_t)cE[m + 1U] * sh;
    }

    *L_share_out = (uint32_t)(acc_L % (uint64_t)FQ_Q);
    *E_share_out = (uint32_t)(acc_E % (uint64_t)FQ_Q);
}

void q2_ltbits_prepare(uint32_t T_val,
                       const uint32_t mono_123[Q2_MONO_PER_MASK],
                       uint32_t theta1_share, uint32_t *l1_share_out,
                       uint32_t *u_score_share_out)
{
    uint32_t L1, E1, L2, E2, L3, E3, L4, E4, L5, E5;
    uint64_t r2, r3, r4, score;

    q2_ltbits_local(5U, (T_val >> 18U) & 0x1FU, mono_123 + 0U, &L1, &E1);
    q2_ltbits_local(5U, (T_val >> 13U) & 0x1FU, mono_123 + 31U, &L2, &E2);
    q2_ltbits_local(5U, (T_val >> 8U) & 0x1FU, mono_123 + 62U, &L3, &E3);
    q2_ltbits_local(4U, (T_val >> 4U) & 0x0FU, mono_123 + 93U, &L4, &E4);
    q2_ltbits_local(4U, T_val & 0x0FU, mono_123 + 108U, &L5, &E5);
    (void)E5;

    r2 = 2ULL * (uint64_t)L2 + (uint64_t)E2;
    r3 = 2ULL * (uint64_t)L3 + (uint64_t)E3;
    r4 = 2ULL * (uint64_t)L4 + (uint64_t)E4;
    score = 8ULL * (uint64_t)E1 + 4ULL * r2 + 2ULL * r3 + r4 +
            (uint64_t)L5 + (uint64_t)theta1_share;

    *l1_share_out = L1;
    *u_score_share_out = (uint32_t)(score % (uint64_t)FQ_Q);
}

uint32_t q2_ltbits_eval(uint32_t u_open, uint32_t l1_share,
                        const uint32_t pow_shares[Q2_SCORE_DEG])
{
    uint32_t u_pow[Q2_SCORE_DEG + 1U];
    uint64_t total_acc;
    size_t h, m;

    q2_init_tables();

    u_pow[0] = 1U;
    u_pow[1] = u_open;
    for (m = 2U; m <= Q2_SCORE_DEG; m++) {
        u_pow[m] = fq_mul(u_pow[m - 1U], u_open);
    }

    /* h = 0: public constant c_0(u) * theta^0 = c_0(u). */
    {
        uint64_t c0_acc = 0ULL;
        for (m = 0U; m <= Q2_SCORE_DEG; m++) {
            c0_acc += (uint64_t)g_q2_shift_B[0][m] * (uint64_t)u_pow[m];
        }
        total_acc = (uint64_t)l1_share + (c0_acc % (uint64_t)FQ_Q);
    }

    for (h = 1U; h <= Q2_SCORE_DEG; h++) {
        uint64_t ch_acc = 0ULL;
        uint32_t ch;
        for (m = 0U; m <= Q2_SCORE_DEG - h; m++) {
            ch_acc += (uint64_t)g_q2_shift_B[h][m] * (uint64_t)u_pow[m];
        }
        ch = (uint32_t)(ch_acc % (uint64_t)FQ_Q);
        total_acc += (uint64_t)ch * (uint64_t)pow_shares[h - 1U];
    }

    return (uint32_t)(total_acc % (uint64_t)FQ_Q);
}

uint32_t q2_eval_q5_plain(uint32_t s)
{
    uint32_t acc = 0U;
    size_t k;

    q2_init_tables();
    for (k = Q2_SCORE_DEG + 1U; k > 0U; k--) {
        acc = fq_add(fq_mul(acc, s), g_q2_poly_q5[k - 1U]);
    }
    return acc;
}

void q2_key_ext_init(q2_key_ext_t *ext, const sieve_party_key_t *key)
{
    unsigned int k, j;

    if (ext == NULL || key == NULL) {
        return;
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t u = key->s2_share[(size_t)k * MLDSA_N + j];
            ext->s2hat_share.vec[k].coeffs[j] =
                (int32_t)u - ((u > (FQ_Q - 1U) / 2U) ? (int32_t)FQ_Q : 0);
        }
    }
    mld_polyveck_ntt(&ext->s2hat_share);
}

/* -------------------------------------------------------------------------
 */
/* Trusted-Dealer Correlation Bundle Generator */
/* -------------------------------------------------------------------------
 */

typedef struct {
    mld_shake256ctx ctx;
    uint8_t buf[544];
    size_t pos;
    size_t avail;
} q2_shake_rng_t;

static void q2_rng_init(q2_shake_rng_t *rng, const uint8_t seed[32],
                        uint64_t domain_hi, uint64_t domain_lo)
{
    uint8_t block[52];

    memcpy(block, seed, 32U);
    q2_store_le64(block + 32U, domain_hi);
    q2_store_le64(block + 40U, domain_lo);
    q2_store_le32(block + 48U, (uint32_t)MLD_CONFIG_PARAMETER_SET);

    mld_shake256_init(&rng->ctx);
    mld_shake256_absorb(&rng->ctx, block, sizeof(block));
    mld_shake256_finalize(&rng->ctx);
    rng->pos = 0U;
    rng->avail = 0U;
}

static void q2_rng_release(q2_shake_rng_t *rng)
{
    mld_shake256_release(&rng->ctx);
}

static void q2_rng_sample_vec(q2_shake_rng_t *rng, uint32_t *out, size_t m)
{
    size_t idx = 0U;

    while (idx < m) {
        uint32_t cand;
        if (rng->avail - rng->pos < 3U) {
            size_t rem = rng->avail - rng->pos;
            if (rem > 0U) {
                memmove(rng->buf, rng->buf + rng->pos, rem);
            }
            mld_shake256_squeeze(rng->buf + rem, sizeof(rng->buf) - rem,
                                 &rng->ctx);
            rng->pos = 0U;
            rng->avail = sizeof(rng->buf);
        }
        cand = ((uint32_t)rng->buf[rng->pos] |
                ((uint32_t)rng->buf[rng->pos + 1U] << 8) |
                ((uint32_t)rng->buf[rng->pos + 2U] << 16)) &
               0x7FFFFFU;
        rng->pos += 3U;
        if (cand < FQ_Q) {
            out[idx++] = cand;
        }
    }
}

static void q2_ntt_precomp_tables(uint16_t *bitrev, uint32_t *tw_mont,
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
        bitrev[i] = (uint16_t)j;
    }

    for (len = 1U; len < n_slots; len <<= 1U) {
        uint32_t *dst = tw_mont + (len - 1U);
        uint32_t step = q2_pow_fq(root, (uint64_t)(n_slots / (2U * len)));
        uint32_t w = 1U;
        for (i = 0U; i < len; i++) {
            dst[i] = fq_to_mont(w);
            w = fq_mul(w, step);
        }
    }
}

static void q2_dealer_eval_poly_rows(const q2_dealer_t *dealer,
                                     uint32_t *const *shares_out,
                                     const uint32_t *const *row_ptrs,
                                     size_t d, size_t m)
{
    size_t i, r, off;

    if (m == 0U) {
        return;
    }

    if (dealer->is_full_ntt && dealer->ntt_n >= 16U) {
        _Alignas(64) uint32_t tile[256U * FQ_NTT_TILE_W];
        size_t ntt_n = dealer->ntt_n;

        for (off = 0U; off < m; off += FQ_NTT_TILE_W) {
            size_t blk =
                (m - off < FQ_NTT_TILE_W) ? (m - off) : FQ_NTT_TILE_W;

            memset(tile, 0, ntt_n * FQ_NTT_TILE_W * sizeof(uint32_t));
            for (r = 0U; r <= d; r++) {
                memcpy(
                    tile + (size_t)dealer->ntt_bitrev[r] * FQ_NTT_TILE_W,
                    row_ptrs[r] + off, blk * sizeof(uint32_t));
            }
            fq_ntt_16_stages(tile, ntt_n, dealer->ntt_fwd_tw_mont);
            for (i = 0U; i < dealer->n; i++) {
                memcpy(shares_out[i] + off,
                       tile + (size_t)dealer->parties[i] * FQ_NTT_TILE_W,
                       blk * sizeof(uint32_t));
            }
        }
        return;
    }

    for (i = 0U; i < dealer->n; i++) {
        fq_vec_lincomb(shares_out[i], dealer->vdm[i], row_ptrs, d + 1U, m);
    }
}

static int q2_dealer_share_vec(q2_dealer_t *dealer, q2_shake_rng_t *rng,
                               uint32_t *const *shares_out,
                               const uint32_t *secret, size_t d, size_t m)
{
    const uint32_t *row_ptrs[SHAMIR_MAX_PARTIES];
    size_t r;

    if (d >= SHAMIR_MAX_PARTIES || d >= dealer->n ||
        (d + 1U) * m > dealer->poly_ws_elems) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }

    if (secret != NULL) {
        memcpy(dealer->poly_ws, secret, m * sizeof(uint32_t));
    } else {
        memset(dealer->poly_ws, 0, m * sizeof(uint32_t));
    }
    row_ptrs[0] = dealer->poly_ws;

    for (r = 1U; r <= d; r++) {
        uint32_t *row = dealer->poly_ws + r * m;
        q2_rng_sample_vec(rng, row, m);
        row_ptrs[r] = row;
    }

    q2_dealer_eval_poly_rows(dealer, shares_out, row_ptrs, d, m);
    return 0;
}

static void q2_mat_mul_y_share(uint32_t w_out[Q2_W],
                               const mld_polymat *mat,
                               const uint32_t y_in[Q2_Z])
{
    mld_polyvecl y_hat;
    mld_poly acc;
    unsigned int l, k, j;

    for (l = 0U; l < MLDSA_L; l++) {
        const uint32_t *src = y_in + (size_t)l * MLDSA_N;
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t u = src[j];
            y_hat.vec[l].coeffs[j] =
                (int32_t)u - ((u > (FQ_Q - 1U) / 2U) ? (int32_t)FQ_Q : 0);
        }
    }
    mld_polyvecl_ntt(&y_hat);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_polyvecl_pointwise_acc_montgomery(&acc, &mat->vec[k], &y_hat);
        mld_poly_reduce(&acc);
        mld_poly_invntt_tomont(&acc);
        mld_poly_caddq(&acc);
        for (j = 0U; j < MLDSA_N; j++) {
            w_out[(size_t)k * MLDSA_N + j] = (uint32_t)acc.coeffs[j];
        }
    }
}

static void q2_recompute_r_from_mono(uint32_t r_out[Q2_D],
                                     const uint32_t *mono_all)
{
    size_t d, bit;

    q2_init_tables();
    for (d = 0U; d < Q2_D; d++) {
        const uint32_t *mono_d = mono_all + d * Q2_MONO_PER_MASK;
        uint64_t acc = 0ULL;
        for (bit = 0U; bit < Q2_MASK_BITS; bit++) {
            acc += ((uint64_t)mono_d[g_q2_bit_mono_idx[bit]]) << bit;
        }
        r_out[d] = (uint32_t)(acc % (uint64_t)FQ_Q);
    }
}

int q2_dealer_init(q2_dealer_t *dealer, const uint8_t *parties, size_t n,
                   size_t t, shamir_point_mode_t point_mode,
                   const uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
                   const uint8_t master_seed[32])
{
    size_t ws_t, ws_2t;
    size_t i, r;

    if (dealer == NULL || parties == NULL || pk == NULL ||
        master_seed == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        2U * t + 1U > n) {
        return -1;
    }

    q2_init_tables();
    memset(dealer, 0, sizeof(*dealer));
    dealer->n = n;
    dealer->t = t;
    dealer->point_mode = point_mode;
    memcpy(dealer->parties, parties, n * sizeof(uint8_t));
    memcpy(dealer->master_seed, master_seed, 32U);

    if (shamir_eval_points(dealer->alpha, &dealer->ntt_n, parties, n,
                           point_mode, 0U) != 0) {
        return -1;
    }

    for (i = 0U; i < n; i++) {
        uint32_t ai = dealer->alpha[i];
        dealer->vdm[i][0] = 1U;
        for (r = 1U; r <= 2U * t; r++) {
            dealer->vdm[i][r] = fq_mul(dealer->vdm[i][r - 1U], ai);
        }
    }

    if (point_mode == SHAMIR_POINTS_NTT && n == dealer->ntt_n - 1U) {
        uint32_t omega_n =
            q2_pow_fq(Q2_OMEGA_8192, 8192ULL / (uint64_t)dealer->ntt_n);
        q2_ntt_precomp_tables(dealer->ntt_bitrev, dealer->ntt_fwd_tw_mont,
                              dealer->ntt_n, omega_n);
        dealer->is_full_ntt = 1;
    }

    /* pk begins with the 32-byte public matrix seed rho. */
    mld_polyvec_matrix_expand(&dealer->mat, pk);

    ws_t = (t + 1U) * (Q2_D * Q2_MONO_PER_MASK);
    ws_2t = (2U * t + 1U) * Q2_Z;
    dealer->poly_ws_elems = (ws_t > ws_2t) ? ws_t : ws_2t;
    dealer->poly_ws =
        (uint32_t *)malloc(dealer->poly_ws_elems * sizeof(uint32_t));
    dealer->plain_mono =
        (uint32_t *)malloc(Q2_D * Q2_MONO_PER_MASK * sizeof(uint32_t));
    dealer->plain_pow =
        (uint32_t *)malloc(Q2_D * Q2_SCORE_DEG * sizeof(uint32_t));
    if (dealer->poly_ws == NULL || dealer->plain_mono == NULL ||
        dealer->plain_pow == NULL) {
        q2_dealer_free(dealer);
        return -1;
    }

    return 0;
}

void q2_dealer_free(q2_dealer_t *dealer)
{
    if (dealer == NULL) {
        return;
    }
    free(dealer->poly_ws);
    free(dealer->plain_mono);
    free(dealer->plain_pow);
    memset(dealer, 0, sizeof(*dealer));
}

static void q2_expand_mask_monomials(uint32_t mono_out[Q2_MONO_PER_MASK],
                                     uint32_t r_val)
{
    static const size_t blk_widths[Q2_NUM_BLOCKS] = {5U, 5U, 5U, 4U, 4U};
    static const size_t blk_shifts[Q2_NUM_BLOCKS] = {18U, 13U, 8U, 4U, 0U};
    size_t b_idx;
    size_t pos = 0U;

    for (b_idx = 0U; b_idx < Q2_NUM_BLOCKS; b_idx++) {
        size_t w = blk_widths[b_idx];
        uint32_t blk_mask = ((uint32_t)1U << w) - 1U;
        uint32_t r_blk = (r_val >> blk_shifts[b_idx]) & blk_mask;
        uint32_t sub;

        /* Subset product prod_{k in sub} r_{blk,k} == 1 iff sub is a
         * bitwise subset of r_blk, i.e., (r_blk & sub) == sub. */
        for (sub = 1U; sub <= blk_mask; sub++) {
            mono_out[pos++] = ((r_blk & sub) == sub) ? 1U : 0U;
        }
    }
}

/* Derive coefficient shares locally without consuming fresh randomness. */
static void q2_prepare_coefficients(q2_attempt_bundle_t *bundle)
{
    uint32_t powers[(Q2_SCORE_DEG + 1U) * GATE_MAX_SLOTS];
    uint32_t coeff[(Q2_SCORE_DEG + 1U) * GATE_MAX_SLOTS];
    size_t off, endpoint, h, j;

    q2_init_tables();
    for (off = 0; off < Q2_D; off += GATE_MAX_SLOTS) {
        size_t lanes =
            Q2_D - off < GATE_MAX_SLOTS ? Q2_D - off : GATE_MAX_SLOTS;
        for (h = 0; h < Q2_MONO_PER_MASK; h++) {
            for (j = 0; j < lanes; j++) {
                bundle
                    ->mono_tiled[off * Q2_MONO_PER_MASK + h * lanes + j] =
                    bundle->mono_share[(off + j) * Q2_MONO_PER_MASK + h];
            }
        }
        for (endpoint = 0; endpoint < 2; endpoint++) {
            const uint32_t *src =
                endpoint ? bundle->pow2_share : bundle->pow1_share;
            uint32_t *dst =
                endpoint ? bundle->coeff2_share : bundle->coeff1_share;
            for (j = 0; j < lanes; j++) {
                powers[j] = 1U;
                for (h = 1; h <= Q2_SCORE_DEG; h++)
                    powers[h * lanes + j] =
                        src[(off + j) * Q2_SCORE_DEG + h - 1U];
            }
            (void)gate_convert_powers(coeff, g_q2_poly_q5, powers,
                                      Q2_SCORE_DEG, lanes);
            memcpy(dst + off * Q2_SCORE_DEG, coeff,
                   Q2_SCORE_DEG * lanes * sizeof(uint32_t));
        }
    }
}

static int q2_use_legacy(void)
{
    const char *value = getenv("Q2_LEGACY");
    return value != NULL && strcmp(value, "1") == 0;
}

int q2_dealer_presign(q2_dealer_t *dealer, q2_attempt_bundle_t *bundles,
                      sieve_dealer_attempt_debug_t *dbg_out)
{
    mld_yvec *y_vec = NULL;
    mld_yvec_scratch *y_scratch = NULL;
    mld_polyveck *w_vec = NULL;
    mld_polyveck *w1_vec = NULL;
    mld_polyveck *w0_vec = NULL;

    uint32_t y_fq[Q2_Z];
    uint32_t G_fq[Q2_W];
    uint32_t r_plain[Q2_D];
    uint32_t theta_base[Q2_D];
    uint32_t rho_fq[Q2_Z];
    uint8_t rhoprime[MLDSA_CRHBYTES];
    uint8_t mask_in[44];

    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    q2_shake_rng_t rng;
    uint64_t attempt_id;
    size_t i, d, p;
    unsigned int l, k, j;
    int rc = -1;

    if (dealer == NULL || bundles == NULL || dealer->n == 0U ||
        dealer->poly_ws == NULL) {
        return -1;
    }

    q2_init_tables();

    y_vec = (mld_yvec *)sieve_alloc_aligned(sizeof(*y_vec));
    y_scratch =
        (mld_yvec_scratch *)sieve_alloc_aligned(sizeof(*y_scratch));
    w_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w_vec));
    w1_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w1_vec));
    w0_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w0_vec));
    if (y_vec == NULL || y_scratch == NULL || w_vec == NULL ||
        w1_vec == NULL || w0_vec == NULL) {
        goto cleanup;
    }

    attempt_id = dealer->attempt_counter++;

    /* 1. Sample y uniform in [-gamma1 + 1, gamma1]^Z and decompose w =
     * A*y. */
    memcpy(mask_in, dealer->master_seed, 32U);
    q2_store_le64(mask_in + 32U, attempt_id);
    q2_store_le32(mask_in + 40U, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    mld_shake256(rhoprime, MLDSA_CRHBYTES, mask_in, sizeof(mask_in));

    mld_yvec_init(y_vec, rhoprime, 0U);
    mld_polyvec_matrix_pointwise_montgomery_yvec(w_vec, &dealer->mat,
                                                 y_vec, y_scratch);
    mld_polyveck_caddq(w_vec);

    for (k = 0U; k < MLDSA_K; k++) {
        w0_vec->vec[k] = w_vec->vec[k];
        mld_poly_decompose(&w1_vec->vec[k], &w0_vec->vec[k]);
    }

    if (dbg_out != NULL) {
        dbg_out->y = *y_vec;
        dbg_out->w = *w_vec;
        dbg_out->w1 = *w1_vec;
        dbg_out->w0 = *w0_vec;
        dbg_out->at_risk_count = 0U;
        dbg_out->discards_before_accept = 0ULL;
    }

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            y_fq[(size_t)l * MLDSA_N + j] =
                q2_i32_to_fq(y_vec->vec.vec[l].coeffs[j]);
        }
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t w1_v = (uint32_t)w1_vec->vec[k].coeffs[j];
            G_fq[(size_t)k * MLDSA_N + j] = g_q2_gen_pow[w1_v];
        }
    }

    q2_rng_init(&rng, dealer->master_seed, 0x5132505245503031ULL,
                attempt_id);

    for (i = 0U; i < dealer->n; i++) {
        bundles[i].consumed = 0;
    }

    /* 2. Share [[y]] at degree t, and derive [[w]] = A * [[y]] locally. */
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].y_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, y_fq, dealer->t,
                            Q2_Z) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }
    for (i = 0U; i < dealer->n; i++) {
        q2_mat_mul_y_share(bundles[i].w_share, &dealer->mat,
                           bundles[i].y_share);
    }

    /* 3. Share [[G]] at degree t. */
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].G_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, G_fq, dealer->t,
                            Q2_W) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }

    /* 4. Sample D uniform comparison masks r'_d in [0, q), expand their
     * 23 bits + 100 block monomials, share at degree t, and form [[r'_d]]
     * linearly from the singleton bit shares. */
    q2_rng_sample_vec(&rng, r_plain, Q2_D);
    for (d = 0U; d < Q2_D; d++) {
        q2_expand_mask_monomials(dealer->plain_mono + d * Q2_MONO_PER_MASK,
                                 r_plain[d]);
    }
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].mono_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, dealer->plain_mono,
                            dealer->t, Q2_D * Q2_MONO_PER_MASK) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }
    for (i = 0U; i < dealer->n; i++) {
        q2_recompute_r_from_mono(bundles[i].r_share,
                                 bundles[i].mono_share);
    }

    /* 5. Sample and share two independent degree-23 power tuples per d. */
    q2_rng_sample_vec(&rng, theta_base, Q2_D);
    for (d = 0U; d < Q2_D; d++) {
        uint32_t *dst = dealer->plain_pow + d * Q2_SCORE_DEG;
        uint32_t cur = theta_base[d];
        for (p = 0U; p < Q2_SCORE_DEG; p++) {
            dst[p] = cur;
            cur = fq_mul(cur, theta_base[d]);
        }
    }
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].pow1_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, dealer->plain_pow,
                            dealer->t, Q2_D * Q2_SCORE_DEG) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }

    q2_rng_sample_vec(&rng, theta_base, Q2_D);
    for (d = 0U; d < Q2_D; d++) {
        uint32_t *dst = dealer->plain_pow + d * Q2_SCORE_DEG;
        uint32_t cur = theta_base[d];
        for (p = 0U; p < Q2_SCORE_DEG; p++) {
            dst[p] = cur;
            cur = fq_mul(cur, theta_base[d]);
        }
    }
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].pow2_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, dealer->plain_pow,
                            dealer->t, Q2_D * Q2_SCORE_DEG) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }

    /* 6. Share release mask [[rho]] (deg t) and [[0]]_{2t} (deg 2t). */
    q2_rng_sample_vec(&rng, rho_fq, Q2_Z);
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].rho_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, rho_fq, dealer->t,
                            Q2_Z) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].zero_2t_share;
    }
    if (q2_dealer_share_vec(dealer, &rng, share_ptrs, NULL, 2U * dealer->t,
                            Q2_Z) != 0) {
        q2_rng_release(&rng);
        goto cleanup;
    }

    q2_rng_release(&rng);
    for (i = 0U; i < dealer->n; i++) {
        q2_prepare_coefficients(&bundles[i]);
    }
    rc = 0;

cleanup:
    free(w0_vec);
    free(w1_vec);
    free(w_vec);
    free(y_scratch);
    free(y_vec);
    return rc;
}

void q2_bundle_pack_wire(uint8_t out[Q2_BUNDLE_WIRE_BYTES],
                         const q2_attempt_bundle_t *bundle)
{
    uint32_t *flat =
        (uint32_t *)malloc(Q2_BUNDLE_WIRE_ELEMS * sizeof(uint32_t));
    size_t pos = 0U;

    if (flat == NULL) {
        memset(out, 0, Q2_BUNDLE_WIRE_BYTES);
        return;
    }

    memcpy(flat + pos, bundle->y_share, Q2_Z * sizeof(uint32_t));
    pos += Q2_Z;
    memcpy(flat + pos, bundle->G_share, Q2_W * sizeof(uint32_t));
    pos += Q2_W;
    memcpy(flat + pos, bundle->mono_share,
           Q2_D * Q2_MONO_PER_MASK * sizeof(uint32_t));
    pos += Q2_D * Q2_MONO_PER_MASK;
    memcpy(flat + pos, bundle->pow1_share,
           Q2_D * Q2_SCORE_DEG * sizeof(uint32_t));
    pos += Q2_D * Q2_SCORE_DEG;
    memcpy(flat + pos, bundle->pow2_share,
           Q2_D * Q2_SCORE_DEG * sizeof(uint32_t));
    pos += Q2_D * Q2_SCORE_DEG;
    memcpy(flat + pos, bundle->rho_share, Q2_Z * sizeof(uint32_t));
    pos += Q2_Z;
    memcpy(flat + pos, bundle->zero_2t_share, Q2_Z * sizeof(uint32_t));

    pack_fq_23(out, flat, Q2_BUNDLE_WIRE_ELEMS);
    free(flat);
}

int q2_bundle_unpack_wire(q2_attempt_bundle_t *bundle,
                          const sieve_party_key_t *key,
                          const uint8_t in[Q2_BUNDLE_WIRE_BYTES])
{
    uint32_t *flat;
    size_t pos = 0U;

    if (bundle == NULL || key == NULL || in == NULL) {
        return -1;
    }
    flat = (uint32_t *)malloc(Q2_BUNDLE_WIRE_ELEMS * sizeof(uint32_t));
    if (flat == NULL) {
        return -1;
    }
    if (unpack_fq_23(flat, in, Q2_BUNDLE_WIRE_ELEMS) != 0) {
        free(flat);
        return -1;
    }

    bundle->consumed = 0;
    memcpy(bundle->y_share, flat + pos, Q2_Z * sizeof(uint32_t));
    pos += Q2_Z;
    memcpy(bundle->G_share, flat + pos, Q2_W * sizeof(uint32_t));
    pos += Q2_W;
    memcpy(bundle->mono_share, flat + pos,
           Q2_D * Q2_MONO_PER_MASK * sizeof(uint32_t));
    pos += Q2_D * Q2_MONO_PER_MASK;
    memcpy(bundle->pow1_share, flat + pos,
           Q2_D * Q2_SCORE_DEG * sizeof(uint32_t));
    pos += Q2_D * Q2_SCORE_DEG;
    memcpy(bundle->pow2_share, flat + pos,
           Q2_D * Q2_SCORE_DEG * sizeof(uint32_t));
    pos += Q2_D * Q2_SCORE_DEG;
    memcpy(bundle->rho_share, flat + pos, Q2_Z * sizeof(uint32_t));
    pos += Q2_Z;
    memcpy(bundle->zero_2t_share, flat + pos, Q2_Z * sizeof(uint32_t));
    free(flat);

    q2_mat_mul_y_share(bundle->w_share, &key->mat, bundle->y_share);
    q2_recompute_r_from_mono(bundle->r_share, bundle->mono_share);
    q2_prepare_coefficients(bundle);
    return 0;
}

/* -------------------------------------------------------------------------
 */
/* Four-Round Quorus 2.0 Online Signing State Machine (Protocol 4) */
/* -------------------------------------------------------------------------
 */

int q2_online_state_init(q2_online_state_t *state, size_t n)
{
    size_t i;

    if (state == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return -1;
    }

    q2_init_tables();
    memset(state, 0, sizeof(*state));
    state->phase = Q2_PHASE_INIT;
    state->n = n;
    state->recv_buf =
        (uint32_t *)calloc(n * Q2_RECV_STRIDE, sizeof(uint32_t));
    if (state->recv_buf == NULL) {
        return -1;
    }
    for (i = 0U; i < n; i++) {
        state->recv_ptrs[i] = state->recv_buf + i * Q2_RECV_STRIDE;
    }
    return 0;
}

void q2_online_state_free(q2_online_state_t *state)
{
    if (state == NULL) {
        return;
    }
    free(state->recv_buf);
    memset(state, 0, sizeof(*state));
}

static void q2_form_tag(q2_online_state_t *state,
                        const uint8_t sid[SIEVE_SID_BYTES], uint64_t ssid,
                        const uint8_t mu[MLDSA_CRHBYTES])
{
    static const uint8_t dom[8] = {'Q', '2', '-', 'T', 'A', 'G', '0', '1'};
    mld_shake256ctx st;

    memcpy(state->mu, mu, MLDSA_CRHBYTES);

    mld_shake256_init(&st);
    mld_shake256_absorb(&st, dom, sizeof(dom));
    mld_shake256_absorb(&st, sid, SIEVE_SID_BYTES);
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(state->tag, Q2_SID_TAG_BYTES, &st);
    mld_shake256_release(&st);

    q2_store_le64(state->tag + Q2_SID_TAG_BYTES, ssid);
    memcpy(state->tag + Q2_SID_TAG_BYTES + Q2_SSID_BYTES, mu,
           MLDSA_CRHBYTES);
}

static int q2_post_process(q2_online_state_t *state,
                           const sieve_party_key_t *key,
                           const uint32_t z_prime_fq[Q2_Z],
                           uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint8_t sig_h[MLDSA_POLYVECH_PACKEDBYTES];
    mld_polyvecl z_vec;
    mld_polyvecl z_hat;
    mld_poly v_poly;
    mld_poly r1_poly;
    mld_poly r0_poly;
    mld_poly ct1d_poly;
    mld_poly ct0_poly;
    mld_poly h_poly;
    unsigned int hint_weight = 0U;
    unsigned int l, k, j;

    /* Post step 1: check ||z'||_inf < gamma1 - beta. */
    for (l = 0U; l < MLDSA_L; l++) {
        const uint32_t *zp = z_prime_fq + (size_t)l * MLDSA_N;
        int32_t *dst = z_vec.vec[l].coeffs;
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t u = zp[j];
            dst[j] =
                (int32_t)u - ((u > (FQ_Q - 1U) / 2U) ? (int32_t)FQ_Q : 0);
        }
        if (mld_poly_chknorm(&z_vec.vec[l], MLDSA_GAMMA1 - MLDSA_BETA)) {
            return SIEVE_SIGN_REJECT;
        }
    }

    /* Post steps 2-3: check LowBits(Az' - ct), ||ct0||_inf < gamma2,
     * MakeHint weight <= omega, and standard FIPS 204 verification. */
    memset(sig_h, 0, sizeof(sig_h));
    z_hat = z_vec;
    mld_polyvecl_ntt(&z_hat);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_sk_t0hat_get_poly(&ct0_poly, &key->t0hat, k);
        mld_poly_pointwise_montgomery(&ct0_poly, &state->chat);
        mld_poly_invntt_tomont(&ct0_poly);
        mld_poly_reduce(&ct0_poly);
        if (mld_poly_chknorm(&ct0_poly, MLDSA_GAMMA2)) {
            return SIEVE_SIGN_REJECT;
        }

        mld_polyvecl_pointwise_acc_montgomery(&v_poly, &key->mat.vec[k],
                                              &z_hat);
        ct1d_poly = key->t1_shifted_hat.vec[k];
        mld_poly_pointwise_montgomery(&ct1d_poly, &state->chat);
        mld_poly_sub(&v_poly, &ct1d_poly);
        mld_poly_reduce(&v_poly);
        mld_poly_invntt_tomont(&v_poly);
        mld_poly_caddq(&v_poly);

        r0_poly = v_poly;
        mld_poly_sub(&r0_poly, &ct0_poly);
        mld_poly_reduce(&r0_poly);
        mld_poly_caddq(&r0_poly);
        mld_poly_decompose(&r1_poly, &r0_poly);
        if (mld_poly_chknorm(&r0_poly, MLDSA_GAMMA2 - MLDSA_BETA) ||
            memcmp(r1_poly.coeffs, state->w1.vec[k].coeffs,
                   sizeof(r1_poly.coeffs)) != 0) {
            return SIEVE_SIGN_REJECT;
        }

        for (j = 0U; j < MLDSA_N; j++) {
            unsigned int hb =
                mld_make_hint(r0_poly.coeffs[j] + ct0_poly.coeffs[j],
                              state->w1.vec[k].coeffs[j]);
            h_poly.coeffs[j] = (int32_t)hb;
            if (hb != 0U) {
                if (hint_weight >= MLDSA_OMEGA) {
                    return SIEVE_SIGN_REJECT;
                }
                sig_h[hint_weight++] = (uint8_t)j;
            }
        }
        sig_h[MLDSA_OMEGA + k] = (uint8_t)hint_weight;

        mld_poly_use_hint(&v_poly, &h_poly);
        if (memcmp(v_poly.coeffs, state->w1.vec[k].coeffs,
                   sizeof(v_poly.coeffs)) != 0) {
            return SIEVE_SIGN_REJECT;
        }
    }

    mld_pack_sig_c(sig_out, state->c_tilde);
    for (l = 0U; l < MLDSA_L; l++) {
        mld_pack_sig_z(sig_out, &z_vec.vec[l], l);
    }
    memcpy(sig_out + MLDSA_SIG_H_OFFSET, sig_h,
           MLDSA_POLYVECH_PACKEDBYTES);
    return SIEVE_SIGN_ACCEPT;
}

int q2_online_round1_send(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          q2_attempt_bundle_t *bundle,
                          const uint8_t sid[SIEVE_SID_BYTES],
                          uint64_t ssid, const uint8_t mu[MLDSA_CRHBYTES],
                          uint8_t msg_out[Q2_R1_MSG_BYTES])
{
    if (state == NULL || key == NULL || bundle == NULL || sid == NULL ||
        mu == NULL || msg_out == NULL || state->recv_buf == NULL ||
        state->n != key->n) {
        return SIEVE_SIGN_ABORT;
    }
    if (bundle->consumed != 0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    bundle->consumed = 1;
    q2_form_tag(state, sid, ssid, mu);
    memcpy(msg_out, state->tag, Q2_TAG_BYTES);
    pack_fq_23(msg_out + Q2_TAG_BYTES, bundle->G_share, Q2_W);
    state->phase = Q2_PHASE_R1_SENT;
    return 0;
}

int q2_online_round1_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_key_ext_t *key_ext,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens)
{
    uint32_t G_open[Q2_W];
    uint32_t ce_share[Q2_W];
    mld_shake256ctx st;
    mld_poly prod;
    size_t i, d;
    unsigned int l, k, j;

    if (state == NULL || key == NULL || key_ext == NULL ||
        bundle == NULL || peer_msgs == NULL || peer_lens == NULL ||
        state->phase != Q2_PHASE_R1_SENT) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2_R1_MSG_BYTES) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        if (memcmp(peer_msgs[i], state->tag, Q2_TAG_BYTES) != 0) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        if (unpack_fq_23(dst, peer_msgs[i] + Q2_TAG_BYTES, Q2_W) != 0) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(G_open, &key->parity_t,
                                   state->recv_ptrs, Q2_W) != 0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    /* Decode w1 from G_v = g^{w1_v} by discrete logarithm in <g>. */
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            int exp = q2_discrete_log(G_open[(size_t)k * MLDSA_N + j]);
            if (exp < 0) {
                state->phase = Q2_PHASE_ABORTED;
                return SIEVE_SIGN_ABORT;
            }
            state->w1.vec[k].coeffs[j] = (int32_t)exp;
        }
        mld_polyw1_pack(
            state->w1_encoded + (size_t)k * MLDSA_POLYW1_PACKEDBYTES,
            &state->w1.vec[k]);
    }

    /* Derive challenge c = SampleInBall(H(mu || w1Encode(w1))). */
    mld_shake256_init(&st);
    mld_shake256_absorb(&st, state->mu, MLDSA_CRHBYTES);
    mld_shake256_absorb(&st, state->w1_encoded, sizeof(state->w1_encoded));
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(state->c_tilde, MLDSA_CTILDEBYTES, &st);
    mld_shake256_release(&st);

    mld_poly_challenge(&state->c_poly, state->c_tilde);
    if (sparse_challenge_from_ternary(&state->sc, state->c_poly.coeffs) !=
        0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    state->chat = state->c_poly;
    mld_poly_ntt(&state->chat);

    /* Compute [[z]] = c * [[s]] + [[y]]. */
    for (l = 0U; l < MLDSA_L; l++) {
        prod = key->s1hat_share.vec[l];
        mld_poly_pointwise_montgomery(&prod, &state->chat);
        mld_poly_invntt_tomont(&prod);
        mld_poly_caddq(&prod);
        memcpy(state->z_share + (size_t)l * MLDSA_N, prod.coeffs,
               MLDSA_N * sizeof(uint32_t));
    }
    fq_vec_add(state->z_share, state->z_share, bundle->y_share, Q2_Z);

    /* Compute c * [[e]], then form masked GTEC inputs [[v_d]] + B_d - 1 +
     * [[r'_d]]. */
    for (k = 0U; k < MLDSA_K; k++) {
        prod = key_ext->s2hat_share.vec[k];
        mld_poly_pointwise_montgomery(&prod, &state->chat);
        mld_poly_invntt_tomont(&prod);
        mld_poly_caddq(&prod);
        memcpy(ce_share + (size_t)k * MLDSA_N, prod.coeffs,
               MLDSA_N * sizeof(uint32_t));
    }

    for (d = 0U; d < Q2_Z; d++) {
        uint32_t x_sh = fq_add(state->z_share[d], Q2_BZ - 1U);
        state->xhat_share[d] = fq_add(x_sh, bundle->r_share[d]);
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t w_idx = (size_t)k * MLDSA_N + j;
            uint32_t two_g2_w1 = (uint32_t)(2 * MLDSA_GAMMA2) *
                                 (uint32_t)state->w1.vec[k].coeffs[j];
            uint32_t w0_sh = fq_sub(bundle->w_share[w_idx], two_g2_w1);
            uint32_t wb0_sh = fq_sub(w0_sh, ce_share[w_idx]);
            uint32_t x_sh = fq_add(wb0_sh, Q2_BW - 1U);
            state->xhat_share[Q2_Z + w_idx] =
                fq_add(x_sh, bundle->r_share[Q2_Z + w_idx]);
        }
    }

    state->phase = Q2_PHASE_R1_DONE;
    return 0;
}

int q2_online_round2_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R2_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != Q2_PHASE_R1_DONE) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    pack_fq_23(msg_out, state->xhat_share, Q2_D);
    state->phase = Q2_PHASE_R2_SENT;
    return 0;
}

/* Evaluate block combinations in comparison-parallel tiles. */
static void q2_prepare_tiled(q2_online_state_t *state,
                             const q2_attempt_bundle_t *bundle,
                             const uint32_t *xhat_open)
{
    static const size_t shifts[Q2_NUM_BLOCKS] = {18U, 13U, 8U, 4U, 0U};
    static const size_t widths[Q2_NUM_BLOCKS] = {5U, 5U, 5U, 4U, 4U};
    size_t off, j, b, endpoint, m;
    for (off = 0; off < Q2_D; off += GATE_MAX_SLOTS) {
        size_t lanes =
            Q2_D - off < GATE_MAX_SLOTS ? Q2_D - off : GATE_MAX_SLOTS;
        const uint32_t *mono = bundle->mono_tiled + off * Q2_MONO_PER_MASK;
        uint32_t inputs[2][GATE_MAX_SLOTS];
        uint32_t L[2][Q2_NUM_BLOCKS][GATE_MAX_SLOTS];
        uint32_t E[2][Q2_NUM_BLOCKS][GATE_MAX_SLOTS];
        size_t mono_off = 0;
        for (j = 0; j < lanes; j++) {
            size_t d = off + j;
            uint32_t c = d < Q2_Z ? Q2_CZ : Q2_CW;
            inputs[0][j] = xhat_open[d];
            inputs[1][j] = fq_sub(xhat_open[d], c);
            state->b3_pub[d] = inputs[1][j] < FQ_Q - c;
        }
        for (b = 0; b < Q2_NUM_BLOCKS; b++) {
            size_t count = ((size_t)1U << widths[b]) - 1U;
            for (endpoint = 0; endpoint < 2; endpoint++) {
                const uint32_t *cl[GATE_MAX_SLOTS], *ce[GATE_MAX_SLOTS];
                uint64_t al[GATE_MAX_SLOTS], ae[GATE_MAX_SLOTS];
                for (j = 0; j < lanes; j++) {
                    uint32_t t = (inputs[endpoint][j] >> shifts[b]) &
                                 (uint32_t)count;
                    cl[j] =
                        widths[b] == 5U ? g_q2_lt5_L[t] : g_q2_lt4_L[t];
                    ce[j] =
                        widths[b] == 5U ? g_q2_lt5_E[t] : g_q2_lt4_E[t];
                    al[j] = cl[j][0];
                    ae[j] = ce[j][0];
                }
                for (m = 0; m < count; m++) {
                    const uint32_t *row = mono + (mono_off + m) * lanes;
                    for (j = 0; j < lanes; j++) {
                        al[j] += (uint64_t)cl[j][m + 1U] * row[j];
                        ae[j] += (uint64_t)ce[j][m + 1U] * row[j];
                    }
                }
                for (j = 0; j < lanes; j++) {
                    L[endpoint][b][j] = (uint32_t)(al[j] % FQ_Q);
                    E[endpoint][b][j] = (uint32_t)(ae[j] % FQ_Q);
                }
            }
            mono_off += count;
        }
        for (j = 0; j < lanes; j++) {
            size_t d = off + j;
            for (endpoint = 0; endpoint < 2; endpoint++) {
                const uint32_t *pow =
                    endpoint ? bundle->pow2_share : bundle->pow1_share;
                uint64_t score =
                    8ULL * E[endpoint][0][j] +
                    4ULL * (2ULL * L[endpoint][1][j] + E[endpoint][1][j]) +
                    2ULL * (2ULL * L[endpoint][2][j] + E[endpoint][2][j]) +
                    2ULL * L[endpoint][3][j] + E[endpoint][3][j] +
                    L[endpoint][4][j] + pow[d * Q2_SCORE_DEG];
                state->u_score_share[2U * d + endpoint] =
                    (uint32_t)(score % FQ_Q);
                if (endpoint == 0)
                    state->l1_ep1_share[d] = L[endpoint][0][j];
                else
                    state->l1_ep2_share[d] = L[endpoint][0][j];
            }
        }
    }
}

int q2_online_round2_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens)
{
    uint32_t xhat_open[Q2_D];
    size_t i, d;

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != Q2_PHASE_R2_SENT) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2_R2_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], Q2_D) != 0) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(xhat_open, &key->parity_t,
                                   state->recv_ptrs, Q2_D) != 0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    /* Prepare both comparison endpoints. */
    if (!q2_use_legacy()) {
        q2_prepare_tiled(state, bundle, xhat_open);
    } else
        for (d = 0U; d < Q2_D; d++) {
            uint32_t C_thr = (d < Q2_Z) ? Q2_CZ : Q2_CW;
            uint32_t xhat = xhat_open[d];
            uint32_t xhat_p = fq_sub(xhat, C_thr);
            const uint32_t *mono_d =
                bundle->mono_share + d * Q2_MONO_PER_MASK;
            const uint32_t *pow1_d = bundle->pow1_share + d * Q2_SCORE_DEG;
            const uint32_t *pow2_d = bundle->pow2_share + d * Q2_SCORE_DEG;

            state->b3_pub[d] = (xhat_p < (FQ_Q - C_thr)) ? 1U : 0U;

            q2_ltbits_prepare(xhat, mono_d, pow1_d[0],
                              &state->l1_ep1_share[d],
                              &state->u_score_share[2U * d]);
            q2_ltbits_prepare(xhat_p, mono_d, pow2_d[0],
                              &state->l1_ep2_share[d],
                              &state->u_score_share[2U * d + 1U]);
        }

    state->phase = Q2_PHASE_R2_DONE;
    return 0;
}

int q2_online_round3_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R3_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != Q2_PHASE_R2_DONE) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    pack_fq_23(msg_out, state->u_score_share, 2U * Q2_D);
    state->phase = Q2_PHASE_R3_SENT;
    return 0;
}

int q2_online_round3_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens)
{
    uint32_t u_open[2U * Q2_D];
    uint32_t sigma_acc = 0U;
    size_t i, d;

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != Q2_PHASE_R3_SENT) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2_R3_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], 2U * Q2_D) != 0) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(u_open, &key->parity_t,
                                   state->recv_ptrs, 2U * Q2_D) != 0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    /* Complete the comparisons and accumulate the rejection share. */
    if (q2_use_legacy()) {
        for (d = 0U; d < Q2_D; d++) {
            uint32_t b1 =
                q2_ltbits_eval(u_open[2U * d], state->l1_ep1_share[d],
                               bundle->pow1_share + d * Q2_SCORE_DEG);
            uint32_t b2 =
                q2_ltbits_eval(u_open[2U * d + 1U], state->l1_ep2_share[d],
                               bundle->pow2_share + d * Q2_SCORE_DEG);
            sigma_acc = fq_add(sigma_acc,
                               fq_add(fq_sub(b1, b2), state->b3_pub[d]));
        }
    } else {
        uint32_t coeff[(Q2_SCORE_DEG + 1U) * GATE_MAX_SLOTS];
        uint32_t u[GATE_MAX_SLOTS], b1[GATE_MAX_SLOTS], b2[GATE_MAX_SLOTS];
        size_t off, j;
        for (off = 0; off < Q2_D; off += GATE_MAX_SLOTS) {
            size_t lanes =
                Q2_D - off < GATE_MAX_SLOTS ? Q2_D - off : GATE_MAX_SLOTS;
            memcpy(coeff, bundle->coeff1_share + off * Q2_SCORE_DEG,
                   Q2_SCORE_DEG * lanes * sizeof(uint32_t));
            for (j = 0; j < lanes; j++) {
                coeff[Q2_SCORE_DEG * lanes + j] =
                    g_q2_poly_q5[Q2_SCORE_DEG];
                u[j] = u_open[2U * (off + j)];
            }
            gate_eval_horner(b1, coeff, u, Q2_SCORE_DEG, lanes);
            memcpy(coeff, bundle->coeff2_share + off * Q2_SCORE_DEG,
                   Q2_SCORE_DEG * lanes * sizeof(uint32_t));
            for (j = 0; j < lanes; j++)
                u[j] = u_open[2U * (off + j) + 1U];
            gate_eval_horner(b2, coeff, u, Q2_SCORE_DEG, lanes);
            for (j = 0; j < lanes; j++) {
                d = off + j;
                uint32_t x = fq_add(b1[j], state->l1_ep1_share[d]);
                uint32_t y = fq_add(b2[j], state->l1_ep2_share[d]);
                sigma_acc = fq_add(sigma_acc,
                                   fq_add(fq_sub(x, y), state->b3_pub[d]));
            }
        }
    }
    state->sigma_share = sigma_acc;

    /* Form degree-2t conditional release [[z_tilde]]_{2t} = [[z]] +
     * [[sigma]]*[[rho]] + [[0]]_{2t}. */
    memcpy(state->release_share, state->z_share, Q2_Z * sizeof(uint32_t));
    fq_vec_axpy(state->release_share, sigma_acc, bundle->rho_share, Q2_Z);
    fq_vec_add(state->release_share, state->release_share,
               bundle->zero_2t_share, Q2_Z);

    state->phase = Q2_PHASE_R3_DONE;
    return 0;
}

int q2_online_round4_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R4_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != Q2_PHASE_R3_DONE) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    pack_fq_23(msg_out, state->release_share, Q2_Z);
    state->phase = Q2_PHASE_R4_SENT;
    return 0;
}

int q2_online_round4_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens,
                          uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint32_t z_prime[Q2_Z];
    size_t i;
    int rc;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || sig_out == NULL ||
        state->phase != Q2_PHASE_R4_SENT) {
        if (state != NULL) {
            state->phase = Q2_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2_R4_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], Q2_Z) != 0) {
            state->phase = Q2_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(z_prime, &key->parity_2t,
                                   state->recv_ptrs, Q2_Z) != 0) {
        state->phase = Q2_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    rc = q2_post_process(state, key, z_prime, sig_out);
    state->phase = Q2_PHASE_FINISHED;
    return rc;
}

int q2_online_run_sim(sim_net_t *net, q2_online_state_t *states,
                      const sieve_party_key_t *keys,
                      const q2_key_ext_t *key_exts,
                      q2_attempt_bundle_t *bundles, size_t n,
                      const uint8_t sid[SIEVE_SID_BYTES], uint64_t ssid,
                      const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                      uint8_t *sigs_out)
{
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t r1_buf[Q2_R1_MSG_BYTES];
    uint8_t r2_buf[Q2_R2_MSG_BYTES];
    uint8_t r3_buf[Q2_R3_MSG_BYTES];
    uint8_t r4_buf[Q2_R4_MSG_BYTES];
    size_t i, s;
    int any_abort = 0;

    if (net == NULL || states == NULL || keys == NULL ||
        key_exts == NULL || bundles == NULL || sid == NULL || mu == NULL ||
        outcomes == NULL || sigs_out == NULL || n == 0U || n != net->n) {
        return SIEVE_SIGN_ABORT;
    }

    sim_net_clear_messages(net);
    for (i = 0U; i < n; i++) {
        outcomes[i] = SIEVE_SIGN_ABORT;
    }

    /* Round 1: broadcast tag + [[G]] and decode w1. */
    for (i = 0U; i < n; i++) {
        if (q2_online_round1_send(&states[i], &keys[i], &bundles[i], sid,
                                  ssid, mu, r1_buf) != 0 ||
            sim_net_broadcast(net, 0U, i, r1_buf, Q2_R1_MSG_BYTES) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }
    for (i = 0U; i < n; i++) {
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 0U, s, i, &peer_lens[s]);
        }
        if (q2_online_round1_recv(&states[i], &keys[i], &key_exts[i],
                                  &bundles[i], peer_msgs,
                                  peer_lens) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 2: broadcast D masked GTEC inputs. */
    for (i = 0U; i < n; i++) {
        if (q2_online_round2_send(&states[i], r2_buf) != 0 ||
            sim_net_broadcast(net, 1U, i, r2_buf, Q2_R2_MSG_BYTES) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }
    for (i = 0U; i < n; i++) {
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 1U, s, i, &peer_lens[s]);
        }
        if (q2_online_round2_recv(&states[i], &keys[i], &bundles[i],
                                  peer_msgs, peer_lens) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 3: broadcast 2*D masked LTBits scores. */
    for (i = 0U; i < n; i++) {
        if (q2_online_round3_send(&states[i], r3_buf) != 0 ||
            sim_net_broadcast(net, 2U, i, r3_buf, Q2_R3_MSG_BYTES) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }
    for (i = 0U; i < n; i++) {
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 2U, s, i, &peer_lens[s]);
        }
        if (q2_online_round3_recv(&states[i], &keys[i], &bundles[i],
                                  peer_msgs, peer_lens) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 4: broadcast degree-2t conditional release and run Post. */
    for (i = 0U; i < n; i++) {
        if (q2_online_round4_send(&states[i], r4_buf) != 0 ||
            sim_net_broadcast(net, 3U, i, r4_buf, Q2_R4_MSG_BYTES) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }
    for (i = 0U; i < n; i++) {
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 3U, s, i, &peer_lens[s]);
        }
        outcomes[i] = q2_online_round4_recv(
            &states[i], &keys[i], peer_msgs, peer_lens,
            sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES);
        if (outcomes[i] == SIEVE_SIGN_ABORT) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    for (i = 1U; i < n; i++) {
        if (outcomes[i] != outcomes[0]) {
            return SIEVE_SIGN_ABORT;
        }
    }
    return outcomes[0];
}
