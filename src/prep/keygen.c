/*
 * Dealer-free distributed key generation and exact key import for
 * threshold ML-DSA over F_q (q = 8380417 = 2^23 - 2^13 + 1) with batched
 * extension-field verification over F_{q^4} = F_q[X] / (X^4 - 5).
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mpc/mpc_internal.h"
#include "prep/prep.h"
#include "sieve_wipe.h"

/* Multiplicative inverse of 2 modulo q = 8380417: (q + 1) / 2 = 4190209.
 */
#define KG_INV2_FQ 4190209U

/* Number of matrix-seed bits for rho (32 bytes = 256 bits). */
#define KG_SEED_BITS 256U

/* Bit-packing width per field element (2^22 < q = 8380417). */
#define KG_WORD_BITS 22U

#if MLDSA_ETA == 2
#    define KG_B_ETA 3U
#    define KG_G_ETA 2U
#    define KG_VANISH_DEG 5U
#elif MLDSA_ETA == 4
#    define KG_B_ETA 4U
#    define KG_G_ETA 3U
#    define KG_VANISH_DEG 9U
#else
#    error "MLDSA_ETA must be 2 or 4"
#endif

static void kg_store_u32_le(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8U) & 0xFFU);
    out[2] = (uint8_t)((v >> 16U) & 0xFFU);
    out[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static uint32_t kg_i32_to_fq(int32_t x)
{
    return fq_montgomery_reduce_canon((int64_t)x * (int64_t)FQ_R_MOD_Q);
}

static uint32_t kg_ct_mem_neq(const uint8_t *a, const uint8_t *b,
                              size_t len)
{
    uint32_t diff = 0U;
    size_t i;
    for (i = 0U; i < len; i++) {
        diff |= (uint32_t)(a[i] ^ b[i]);
    }
    return ((0U - diff) | diff) >> 31U;
}

static size_t kg_align_up_n(size_t x, size_t n)
{
    if (x == 0U) {
        return 0U;
    }
    return ((x + n - 1U) / n) * n;
}

/*
 * Select a power-of-two coset-NTT radix kappa in [16, 4096] so that a
 * single dimension-reduction stage suffices (total_vec_len <= kappa^2).
 */
static size_t kg_choose_verify_kappa(size_t total_vec_len)
{
    size_t k = 16U;
    while (k < 4096U && k * k < total_vec_len) {
        k <<= 1U;
    }
    return k;
}

static inline uint32_t kg_paired_assemble(uint32_t u, uint32_t a_sh,
                                          uint32_t v, uint32_t b_sh,
                                          uint32_t ab_sh)
{
    uint32_t uv = fq_mul(u, v);
    uint32_t ub = fq_mul(u, b_sh);
    uint32_t va = fq_mul(v, a_sh);
    return fq_add(fq_sub(fq_sub(uv, ub), va), ab_sh);
}

/* -------------------------------------------------------------------------
 */
/* Shared batch dealing, degree check, and paired multiplication engine */
/* -------------------------------------------------------------------------
 */

typedef struct {
    size_t kappa;
    size_t v_reps;
    size_t b_tf;
    size_t b_zero_t;
    size_t r1_stride;
    size_t off_rand_t;
    size_t off_zero_t;
    size_t off_mu_tf;
    size_t off_mu_tz;

    uint32_t *gamma_sh;
    uint32_t *rx_r1;
    uint32_t *rand_t_all;
    uint32_t *dn_r_pool;
    uint32_t *dn_o_pool;
    uint32_t *zero_t_pool;
    size_t dn_cur;

    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
} kg_batch_t;

static void kg_batch_free(kg_batch_t *b)
{
    if (b == NULL) {
        return;
    }
    if (b->zero_t_pool != NULL && b->b_zero_t > 0U) {
        sieve_wipe(b->zero_t_pool, b->b_zero_t * sizeof(uint32_t));
    }
    free(b->gamma_sh);
    free(b->rx_r1);
    free(b->rand_t_all);
    free(b->dn_o_pool);
    free(b->zero_t_pool);
    mpc_mask_pool_free(&b->pool);
    mpc_verify_pool_free(&b->vpool);
    mpc_transcript_free(&b->tr);
    sieve_wipe(b, sizeof(*b));
}

/*
 * Exchange admission tag `my_tag[0 .. tag_len - 1]` together with all
 * random, double, zero, verifier, and degree-check mask polynomials in a
 * single synchronous round, then extract and expand the randomness pools.
 */
static int kg_batch_deal_round(mpc_party_t *party, kg_batch_t *b,
                               const uint8_t *my_tag, size_t tag_len,
                               size_t r_t_user, size_t dn_aligned,
                               size_t pr_aligned, size_t z_t_total,
                               size_t tot_mc, int inject_deal_fault,
                               uint32_t deal_fault_delta)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t me = party->self_idx;
    size_t extract = n - t;
    size_t v_reps = mpc_party_get_verify_reps(party);
    size_t l_red, j_coins, ver_fq_cnt;
    size_t r_t_total;
    size_t groups_pr, d_seed_pr, groups_dn, z_seed_n1;
    size_t b_rand_t, b_dbl, b_zero_t, b_zero_n1;
    size_t off_gamma, off_rand_t, off_dbl_t, off_dbl_n1, off_king_m;
    size_t off_zero_t, off_zero_n1, off_mu_tf, off_mu_tz, r1_fq_elems;
    size_t fq_bytes, pkt_bytes;
    uint32_t *tx_r1 = NULL;
    uint8_t *tx_wire = NULL;
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    size_t i, k, a, rep;

    memset(b, 0, sizeof(*b));

    b->kappa = kg_choose_verify_kappa(tot_mc);
    b->v_reps = v_reps;
    l_red = mpc_verify_num_reductions(tot_mc, b->kappa);
    j_coins = l_red + 2U;
    ver_fq_cnt = 4U * v_reps * (j_coins + 2U);

    r_t_total = r_t_user + dn_aligned + ver_fq_cnt;
    groups_pr = (pr_aligned + n - 1U) / n;
    d_seed_pr = t * groups_pr;
    groups_dn = (dn_aligned + n - 1U) / n;
    z_seed_n1 = t * groups_dn;

    b_rand_t = (r_t_total + extract - 1U) / extract;
    b_dbl = (d_seed_pr + extract - 1U) / extract;
    b_zero_t = (z_t_total + extract - 1U) / extract;
    b_zero_n1 = (z_seed_n1 + extract - 1U) / extract;

    off_gamma = 0U;
    off_rand_t = off_gamma + 4U * v_reps;
    off_dbl_t = off_rand_t + b_rand_t;
    off_dbl_n1 = off_dbl_t + b_dbl;
    off_king_m = off_dbl_n1 + b_dbl;
    off_zero_t = off_king_m + 4U * v_reps;
    off_zero_n1 = off_zero_t + b_zero_t;
    off_mu_tf = off_zero_n1 + b_zero_n1;
    off_mu_tz = off_mu_tf + 4U * v_reps;
    r1_fq_elems = off_mu_tz + 4U * v_reps;

    b->b_tf = b_rand_t + b_dbl;
    b->b_zero_t = b_zero_t;
    b->r1_stride = r1_fq_elems;
    b->off_rand_t = off_rand_t;
    b->off_zero_t = off_zero_t;
    b->off_mu_tf = off_mu_tf;
    b->off_mu_tz = off_mu_tz;

    fq_bytes = pack_fq_23_bytes(r1_fq_elems);
    pkt_bytes = tag_len + fq_bytes;

    tx_r1 = (uint32_t *)malloc(n * r1_fq_elems * sizeof(uint32_t));
    b->rx_r1 = (uint32_t *)malloc(n * r1_fq_elems * sizeof(uint32_t));
    tx_wire = mpc_party_tx_buf(party, n * pkt_bytes + 1U);
    if (!tx_r1 || !b->rx_r1 || !tx_wire) {
        free(tx_r1);
        return MPC_ABORT;
    }

    /* 1. Sample and evaluate all degree-t free polynomials:
     *    4*v_reps (gamma) + b_rand_t + b_dbl + 4*v_reps (king_m) +
     *    4*v_reps (mu_tf). */
    {
        size_t tot_tf =
            4U * v_reps + b_rand_t + b_dbl + 4U * v_reps + 4U * v_reps;
        uint32_t *cfs =
            (uint32_t *)malloc((t + 1U) * tot_tf * sizeof(uint32_t));
        uint32_t *ev = (uint32_t *)malloc(n * tot_tf * sizeof(uint32_t));
        const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];

        if (!cfs || !ev) {
            free(cfs);
            free(ev);
            free(tx_r1);
            return MPC_ABORT;
        }
        mpc_rng_fq_vec(&party->rng, cfs, (t + 1U) * tot_tf);
        for (k = 0U; k <= t; k++) {
            c_ptrs[k] = cfs + k * tot_tf;
        }
        for (i = 0U; i < n; i++) {
            const uint32_t *src_i = ev + i * tot_tf;
            uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
            fq_vec_lincomb(ev + i * tot_tf, &party->alpha_pow[i * n],
                           c_ptrs, t + 1U, tot_tf);
            memcpy(dst_i + off_gamma, src_i,
                   4U * v_reps * sizeof(uint32_t));
            memcpy(dst_i + off_rand_t, src_i + 4U * v_reps,
                   (b_rand_t + b_dbl) * sizeof(uint32_t));
            memcpy(dst_i + off_king_m,
                   src_i + 4U * v_reps + b_rand_t + b_dbl,
                   4U * v_reps * sizeof(uint32_t));
            memcpy(dst_i + off_mu_tf,
                   src_i + 8U * v_reps + b_rand_t + b_dbl,
                   4U * v_reps * sizeof(uint32_t));
        }

        /* 2. Degree-(n - 1) half of double sharings matching cfs. */
        if (b_dbl > 0U) {
            uint32_t *hi_ev =
                (uint32_t *)malloc(n * b_dbl * sizeof(uint32_t));
            const uint32_t *rest_ptrs[SHAMIR_MAX_PARTIES];
            uint32_t inv_l0 = party->inv_lambda_all0;
            const uint32_t *row0_ptr;

            if (hi_ev == NULL) {
                free(cfs);
                free(ev);
                free(tx_r1);
                return MPC_ABORT;
            }
            mpc_rng_fq_vec(&party->rng, hi_ev + b_dbl, (n - 1U) * b_dbl);
            for (i = 1U; i < n; i++) {
                rest_ptrs[i - 1U] = hi_ev + i * b_dbl;
            }
            fq_vec_lincomb(hi_ev, &party->lambda_all[1], rest_ptrs, n - 1U,
                           b_dbl);
            fq_vec_sub(hi_ev, cfs + 4U * v_reps + b_rand_t, hi_ev, b_dbl);
            row0_ptr = hi_ev;
            fq_vec_lincomb(hi_ev, &inv_l0, &row0_ptr, 1U, b_dbl);
            for (i = 0U; i < n; i++) {
                memcpy(tx_r1 + i * r1_fq_elems + off_dbl_n1,
                       hi_ev + i * b_dbl, b_dbl * sizeof(uint32_t));
            }
            free(hi_ev);
        }

        free(cfs);
        free(ev);
    }

    /* 3. Degree-t zero polynomials: b_zero_t + 4*v_reps (mu_tz). */
    {
        size_t tot_tz = b_zero_t + 4U * v_reps;
        uint32_t *cfs = (uint32_t *)malloc(t * tot_tz * sizeof(uint32_t));
        uint32_t *ev = (uint32_t *)malloc(n * tot_tz * sizeof(uint32_t));
        const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES];

        if (!cfs || !ev) {
            free(cfs);
            free(ev);
            free(tx_r1);
            return MPC_ABORT;
        }
        mpc_rng_fq_vec(&party->rng, cfs, t * tot_tz);
        for (k = 0U; k < t; k++) {
            c_ptrs[k] = cfs + k * tot_tz;
        }
        for (i = 0U; i < n; i++) {
            const uint32_t *src_i = ev + i * tot_tz;
            uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
            fq_vec_lincomb(ev + i * tot_tz, &party->alpha_pow[i * n + 1U],
                           c_ptrs, t, tot_tz);
            if (b_zero_t > 0U) {
                memcpy(dst_i + off_zero_t, src_i,
                       b_zero_t * sizeof(uint32_t));
            }
            memcpy(dst_i + off_mu_tz, src_i + b_zero_t,
                   4U * v_reps * sizeof(uint32_t));
        }
        free(cfs);
        free(ev);
    }

    /* 4. Degree-(n - 1) zero seeds for public-scalar gates. */
    if (b_zero_n1 > 0U) {
        uint32_t *zv =
            (uint32_t *)malloc(n * b_zero_n1 * sizeof(uint32_t));
        uint32_t *zeros = (uint32_t *)calloc(b_zero_n1, sizeof(uint32_t));
        const uint32_t *rest_ptrs[SHAMIR_MAX_PARTIES];
        uint32_t inv_l0 = party->inv_lambda_all0;
        const uint32_t *row0_ptr;

        if (!zv || !zeros) {
            free(zv);
            free(zeros);
            free(tx_r1);
            return MPC_ABORT;
        }
        mpc_rng_fq_vec(&party->rng, zv + b_zero_n1, (n - 1U) * b_zero_n1);
        for (i = 1U; i < n; i++) {
            rest_ptrs[i - 1U] = zv + i * b_zero_n1;
        }
        fq_vec_lincomb(zv, &party->lambda_all[1], rest_ptrs, n - 1U,
                       b_zero_n1);
        fq_vec_sub(zv, zeros, zv, b_zero_n1);
        row0_ptr = zv;
        fq_vec_lincomb(zv, &inv_l0, &row0_ptr, 1U, b_zero_n1);
        for (i = 0U; i < n; i++) {
            memcpy(tx_r1 + i * r1_fq_elems + off_zero_n1,
                   zv + i * b_zero_n1, b_zero_n1 * sizeof(uint32_t));
        }
        free(zv);
        free(zeros);
    }

    if (inject_deal_fault && me == 0U && deal_fault_delta != 0U &&
        b_rand_t > 0U) {
        size_t peer_idx = 1U % n;
        tx_r1[peer_idx * r1_fq_elems + off_rand_t] =
            fq_add(tx_r1[peer_idx * r1_fq_elems + off_rand_t],
                   deal_fault_delta % FQ_Q);
    }

    /* 5. Exchange admission tag and dealt shares in one synchronous round.
     */
    for (i = 0U; i < n; i++) {
        uint8_t *dst = tx_wire + i * pkt_bytes;
        if (i != me) {
            memcpy(dst, my_tag, tag_len);
            pack_fq_23(dst + tag_len, tx_r1 + i * r1_fq_elems,
                       r1_fq_elems);
        }
        send_bufs[i] = dst;
        send_lens[i] = pkt_bytes;
    }

    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs, recv_lens) != MPC_OK) {
        free(tx_r1);
        return MPC_ABORT;
    }

    memcpy(b->rx_r1 + me * r1_fq_elems, tx_r1 + me * r1_fq_elems,
           r1_fq_elems * sizeof(uint32_t));
    free(tx_r1);

    for (i = 0U; i < n; i++) {
        if (i != me) {
            if (recv_bufs[i] == NULL || recv_lens[i] != pkt_bytes ||
                memcmp(recv_bufs[i], my_tag, tag_len) != 0 ||
                unpack_fq_23(b->rx_r1 + i * r1_fq_elems,
                             recv_bufs[i] + tag_len, r1_fq_elems) != 0) {
                return MPC_ABORT;
            }
        }
    }

    /* 6. Vandermonde extraction and coordinator expansion. */
    b->gamma_sh = (uint32_t *)calloc(4U * v_reps, sizeof(uint32_t));
    b->vpool.king_masks =
        (fq4_t *)calloc(v_reps * SHAMIR_MAX_PARTIES, sizeof(fq4_t));
    if (!b->gamma_sh || !b->vpool.king_masks) {
        return MPC_ABORT;
    }
    for (i = 0U; i < n; i++) {
        const uint32_t *ri = b->rx_r1 + i * r1_fq_elems;
        for (a = 0U; a < 4U * v_reps; a++) {
            b->gamma_sh[a] = fq_add(b->gamma_sh[a], ri[off_gamma + a]);
        }
        for (rep = 0U; rep < v_reps; rep++) {
            fq4_t *km = &b->vpool.king_masks[rep * SHAMIR_MAX_PARTIES + i];
            km->c[0] = ri[off_king_m + 4U * rep + 0U];
            km->c[1] = ri[off_king_m + 4U * rep + 1U];
            km->c[2] = ri[off_king_m + 4U * rep + 2U];
            km->c[3] = ri[off_king_m + 4U * rep + 3U];
        }
    }
    b->vpool.has_king_masks = 1;

    b->rand_t_all =
        (uint32_t *)malloc((extract * b_rand_t + 1U) * sizeof(uint32_t));
    if (b->rand_t_all == NULL) {
        return MPC_ABORT;
    }
    if (b_rand_t > 0U) {
        const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
        for (i = 0U; i < n; i++) {
            ptrs[i] = b->rx_r1 + i * r1_fq_elems + off_rand_t;
        }
        for (a = 0U; a < extract; a++) {
            fq_vec_lincomb(b->rand_t_all + a * b_rand_t,
                           &party->extract_V[a * n], ptrs, n, b_rand_t);
        }
    }

    b->dn_r_pool = b->rand_t_all + r_t_user;
    {
        size_t r_cur = r_t_user + dn_aligned;
        b->vpool.coin_shares =
            (fq4_t *)malloc(v_reps * j_coins * sizeof(fq4_t));
        b->vpool.mask_a0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
        b->vpool.mask_b0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
        if (!b->vpool.coin_shares || !b->vpool.mask_a0 ||
            !b->vpool.mask_b0) {
            return MPC_ABORT;
        }
        b->vpool.num_reps = v_reps;
        b->vpool.coins_per_rep = j_coins;
        for (rep = 0U; rep < v_reps; rep++) {
            for (a = 0U; a < j_coins; a++) {
                for (i = 0U; i < 4U; i++) {
                    b->vpool.coin_shares[a * v_reps + rep].c[i] =
                        b->rand_t_all[r_cur++];
                }
            }
            for (i = 0U; i < 4U; i++) {
                b->vpool.mask_a0[rep].c[i] = b->rand_t_all[r_cur++];
            }
            for (i = 0U; i < 4U; i++) {
                b->vpool.mask_b0[rep].c[i] = b->rand_t_all[r_cur++];
            }
        }
    }

    if (pr_aligned > 0U) {
        uint32_t *ext_r =
            (uint32_t *)malloc((extract * b_dbl + 1U) * sizeof(uint32_t));
        uint32_t *ext_R =
            (uint32_t *)malloc((extract * b_dbl + 1U) * sizeof(uint32_t));
        uint32_t *exp_r =
            (uint32_t *)malloc((n * groups_pr + 1U) * sizeof(uint32_t));
        uint32_t *exp_R =
            (uint32_t *)malloc((n * groups_pr + 1U) * sizeof(uint32_t));
        const uint32_t *pr_t[SHAMIR_MAX_PARTIES];
        const uint32_t *pr_hi[SHAMIR_MAX_PARTIES];
        const uint32_t *sr_p[SHAMIR_MAX_PARTIES];
        const uint32_t *sR_p[SHAMIR_MAX_PARTIES];
        size_t exp_off[SHAMIR_MAX_PARTIES];

        b->pool.r_t = (uint32_t *)malloc(pr_aligned * sizeof(uint32_t));
        b->pool.R_n1 = (uint32_t *)malloc(pr_aligned * sizeof(uint32_t));
        if (!ext_r || !ext_R || !exp_r || !exp_R || !b->pool.r_t ||
            !b->pool.R_n1) {
            free(ext_r);
            free(ext_R);
            free(exp_r);
            free(exp_R);
            return MPC_ABORT;
        }
        for (i = 0U; i < n; i++) {
            pr_t[i] = b->rx_r1 + i * r1_fq_elems + off_dbl_t;
            pr_hi[i] = b->rx_r1 + i * r1_fq_elems + off_dbl_n1;
        }
        for (a = 0U; a < extract; a++) {
            fq_vec_lincomb(ext_r + a * b_dbl, &party->extract_V[a * n],
                           pr_t, n, b_dbl);
            fq_vec_lincomb(ext_R + a * b_dbl, &party->extract_V[a * n],
                           pr_hi, n, b_dbl);
        }
        for (a = 0U; a < t; a++) {
            sr_p[a] = ext_r + a * groups_pr;
            sR_p[a] = ext_R + a * groups_pr;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(exp_r + i * groups_pr, &party->expand_C[i * t],
                           sr_p, t, groups_pr);
            fq_vec_lincomb(exp_R + i * groups_pr, &party->expand_C[i * t],
                           sR_p, t, groups_pr);
            exp_off[i] = i * groups_pr;
        }
        mpc_gather_by_king(b->pool.r_t, exp_r, exp_off, pr_aligned, n);
        mpc_gather_by_king(b->pool.R_n1, exp_R, exp_off, pr_aligned, n);
        b->pool.capacity = pr_aligned;
        b->pool.cursor = 0U;
        free(ext_r);
        free(ext_R);
        free(exp_r);
        free(exp_R);
    }

    b->zero_t_pool =
        (uint32_t *)malloc((extract * b_zero_t + 1U) * sizeof(uint32_t));
    if (b->zero_t_pool == NULL) {
        return MPC_ABORT;
    }
    if (b_zero_t > 0U) {
        const uint32_t *pt_z[SHAMIR_MAX_PARTIES];
        for (i = 0U; i < n; i++) {
            pt_z[i] = b->rx_r1 + i * r1_fq_elems + off_zero_t;
        }
        for (a = 0U; a < extract; a++) {
            fq_vec_lincomb(b->zero_t_pool + a * b_zero_t,
                           &party->extract_V[a * n], pt_z, n, b_zero_t);
        }
    }

    b->dn_o_pool = (uint32_t *)calloc(dn_aligned + 1U, sizeof(uint32_t));
    if (b->dn_o_pool == NULL) {
        return MPC_ABORT;
    }
    if (dn_aligned > 0U) {
        uint32_t *ext_o = (uint32_t *)malloc((extract * b_zero_n1 + 1U) *
                                             sizeof(uint32_t));
        uint32_t *exp_o =
            (uint32_t *)malloc((n * groups_dn + 1U) * sizeof(uint32_t));
        const uint32_t *pn1_z[SHAMIR_MAX_PARTIES];
        const uint32_t *so_p[SHAMIR_MAX_PARTIES];
        size_t exp_off[SHAMIR_MAX_PARTIES];

        if (!ext_o || !exp_o) {
            free(ext_o);
            free(exp_o);
            return MPC_ABORT;
        }
        for (i = 0U; i < n; i++) {
            pn1_z[i] = b->rx_r1 + i * r1_fq_elems + off_zero_n1;
        }
        for (a = 0U; a < extract; a++) {
            fq_vec_lincomb(ext_o + a * b_zero_n1, &party->extract_V[a * n],
                           pn1_z, n, b_zero_n1);
        }
        for (a = 0U; a < t; a++) {
            so_p[a] = ext_o + a * groups_dn;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(exp_o + i * groups_dn, &party->expand_C[i * t],
                           so_p, t, groups_dn);
            exp_off[i] = i * groups_dn;
        }
        mpc_gather_by_king(b->dn_o_pool, exp_o, exp_off, dn_aligned, n);
        free(ext_o);
        free(exp_o);
    }

    if (mpc_transcript_init_tiled(&b->tr, n, tot_mc, tot_mc, b->kappa) !=
        MPC_OK) {
        return MPC_ABORT;
    }

    return MPC_OK;
}

typedef struct kg_coalesce_io kg_coalesce_io_t;

typedef int (*kg_coalesce_mid_fn)(mpc_party_t *party,
                                  kg_coalesce_io_t *cio);

struct kg_coalesce_io {
    size_t r1_elems;
    const uint32_t *r1_tx;
    uint32_t *r1_rx;
    kg_coalesce_mid_fn mid_fn;
    void *ctx;
    size_t r2_elems;
    uint32_t *r2_tx;
    uint32_t *r2_rx;
};

/*
 * Execute `dn_count` public-scalar (Damgard-Nielsen) multiplications and
 * `priv_count` private multiplications concurrently in 2 synchronous
 * rounds, optionally coalescing `cio` elements across both rounds, and
 * recording all assertions, public scalars, and coordinator dealings into
 * `b->tr`.
 */
static int kg_exec_mul_stage_ex(mpc_party_t *party, kg_batch_t *b,
                                uint32_t *dn_z_out, uint32_t *dn_e_out,
                                const uint32_t *dn_x, const uint32_t *dn_y,
                                size_t dn_count, uint32_t *priv_z_out,
                                const uint32_t *priv_x,
                                const uint32_t *priv_y, size_t priv_count,
                                kg_coalesce_io_t *cio)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t me = party->self_idx;
    size_t c_r1 = (cio != NULL) ? cio->r1_elems : 0U;
    size_t c_r2 = (cio != NULL) ? cio->r2_elems : 0U;
    size_t tot = dn_count + priv_count;
    const uint32_t *dn_r_t = b->dn_r_pool + b->dn_cur;
    const uint32_t *dn_o_n1 = b->dn_o_pool + b->dn_cur;
    const uint32_t *priv_r_t = NULL;
    const uint32_t *priv_R_n1 = NULL;

    size_t dn_kcnt[SHAMIR_MAX_PARTIES];
    size_t dn_koff[SHAMIR_MAX_PARTIES];
    size_t pr_kcnt[SHAMIR_MAX_PARTIES];
    size_t pr_koff[SHAMIR_MAX_PARTIES];
    size_t r1_elems[SHAMIR_MAX_PARTIES];
    size_t r1_tot_elems[SHAMIR_MAX_PARTIES];
    size_t r1_bytes[SHAMIR_MAX_PARTIES];
    size_t r2_rx_elems[SHAMIR_MAX_PARTIES];
    size_t r2_rx_bytes[SHAMIR_MAX_PARTIES];
    size_t r1_part_off[SHAMIR_MAX_PARTIES];
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];

    uint32_t *dn_masked = NULL;
    uint32_t *pr_masked = NULL;
    uint32_t *r1_part = NULL;
    uint32_t *my_dn_rx = NULL;
    uint32_t *my_dn_clear = NULL;
    uint32_t *my_pr_rx = NULL;
    uint32_t *my_pr_tx = NULL;
    uint32_t *tmp_unpack = NULL;
    uint32_t *dn_clear_all = NULL;
    uint32_t *pr_shares_all = NULL;
    uint32_t *pr_reordered = NULL;

    size_t total_r1_bytes = 0U;
    size_t max_r2_peer_elems = 0U;
    size_t k;
    int rc = MPC_ABORT;

    if (tot == 0U && c_r1 == 0U && c_r2 == 0U) {
        return MPC_OK;
    }
    if (priv_count > 0U) {
        if (b->pool.cursor + priv_count > b->pool.capacity) {
            return MPC_ABORT;
        }
        priv_r_t = b->pool.r_t + b->pool.cursor;
        priv_R_n1 = b->pool.R_n1 + b->pool.cursor;
        b->pool.cursor = kg_align_up_n(b->pool.cursor + priv_count, n);
    }
    if (dn_count > 0U) {
        b->dn_cur += kg_align_up_n(dn_count, n);
    }

    for (k = 0U; k < n; k++) {
        dn_kcnt[k] = (k < dn_count) ? ((dn_count - 1U - k) / n + 1U) : 0U;
        dn_koff[k] = (k == 0U) ? 0U : (dn_koff[k - 1U] + dn_kcnt[k - 1U]);

        pr_kcnt[k] =
            (k < priv_count) ? ((priv_count - 1U - k) / n + 1U) : 0U;
        pr_koff[k] = (k == 0U) ? 0U : (pr_koff[k - 1U] + pr_kcnt[k - 1U]);

        r1_elems[k] = dn_kcnt[k] + pr_kcnt[k];
        r1_tot_elems[k] = r1_elems[k] + c_r1;
        r1_part_off[k] =
            (k == 0U) ? 0U : (r1_part_off[k - 1U] + r1_elems[k - 1U]);
        r1_bytes[k] = pack_fq_23_bytes(r1_tot_elems[k]);
        total_r1_bytes += r1_bytes[k];

        r2_rx_elems[k] = r1_elems[k] + c_r2;
        r2_rx_bytes[k] = pack_fq_23_bytes(r2_rx_elems[k]);
        if (r2_rx_elems[k] > max_r2_peer_elems) {
            max_r2_peer_elems = r2_rx_elems[k];
        }
    }

    r1_part = (uint32_t *)malloc((tot + 1U) * sizeof(uint32_t));
    if (r1_part == NULL) {
        goto cleanup;
    }

    if (dn_count > 0U) {
        dn_masked = (uint32_t *)malloc(dn_count * sizeof(uint32_t));
        dn_clear_all = (uint32_t *)malloc(dn_count * sizeof(uint32_t));
        if (!dn_masked || !dn_clear_all) {
            goto cleanup;
        }
        fq_vec_mul(dn_masked, dn_x, dn_y, dn_count);
        fq_vec_add(dn_masked, dn_masked, dn_r_t, dn_count);
        fq_vec_add(dn_masked, dn_masked, dn_o_n1, dn_count);
        mpc_scatter_by_king(r1_part, r1_part_off, dn_masked, dn_count, n);
    }

    if (priv_count > 0U) {
        size_t pr_r1_off[SHAMIR_MAX_PARTIES];
        pr_masked = (uint32_t *)malloc(priv_count * sizeof(uint32_t));
        pr_shares_all = (uint32_t *)malloc(priv_count * sizeof(uint32_t));
        pr_reordered = (uint32_t *)malloc(priv_count * sizeof(uint32_t));
        if (!pr_masked || !pr_shares_all || !pr_reordered) {
            goto cleanup;
        }
        fq_vec_mul(pr_masked, priv_x, priv_y, priv_count);
        fq_vec_add(pr_masked, pr_masked, priv_R_n1, priv_count);
        for (k = 0U; k < n; k++) {
            pr_r1_off[k] = r1_part_off[k] + dn_kcnt[k];
        }
        mpc_scatter_by_king(r1_part, pr_r1_off, pr_masked, priv_count, n);
    }

    /* Round 1 of stage: send masked evaluations (+ optional cio->r1_tx).
     */
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, total_r1_bytes + 1U);
        size_t off = 0U;
        size_t my_tot_el = r1_tot_elems[me];
        size_t max_r1_tx = 0U;
        uint32_t *comb_r1 = NULL;

        if (tx_wire == NULL) {
            goto cleanup;
        }
        if (c_r1 > 0U) {
            for (k = 0U; k < n; k++) {
                if (r1_tot_elems[k] > max_r1_tx) {
                    max_r1_tx = r1_tot_elems[k];
                }
            }
            comb_r1 =
                (uint32_t *)malloc((max_r1_tx + 1U) * sizeof(uint32_t));
            if (comb_r1 == NULL) {
                goto cleanup;
            }
        }
        for (k = 0U; k < n; k++) {
            send_mask[k] = (r1_tot_elems[k] > 0U && k != me) ? 1U : 0U;
            recv_mask[k] = (my_tot_el > 0U && k != me) ? 1U : 0U;
            send_bufs[k] = tx_wire + off;
            if (send_mask[k]) {
                if (c_r1 == 0U) {
                    pack_fq_23(tx_wire + off, r1_part + r1_part_off[k],
                               r1_elems[k]);
                } else {
                    if (r1_elems[k] > 0U) {
                        memcpy(comb_r1, r1_part + r1_part_off[k],
                               r1_elems[k] * sizeof(uint32_t));
                    }
                    memcpy(comb_r1 + r1_elems[k], cio->r1_tx + k * c_r1,
                           c_r1 * sizeof(uint32_t));
                    pack_fq_23(tx_wire + off, comb_r1, r1_tot_elems[k]);
                }
            }
            off += r1_bytes[k];
        }
        free(comb_r1);

        if (mpc_round_exchange(party, send_mask, send_bufs, r1_bytes,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    /* Coordinator reconstruction and resharing preparation. */
    {
        size_t my_dn = dn_kcnt[me];
        size_t my_pr = pr_kcnt[me];
        size_t my_el = r1_elems[me];
        size_t my_tot_el = r1_tot_elems[me];
        size_t my_b = r1_bytes[me];

        if (c_r1 > 0U) {
            memcpy(cio->r1_rx + me * c_r1, cio->r1_tx + me * c_r1,
                   c_r1 * sizeof(uint32_t));
        }

        if (my_tot_el > 0U) {
            uint32_t *rx_buf =
                (my_el > 0U)
                    ? (uint32_t *)malloc(n * my_el * sizeof(uint32_t))
                    : NULL;
            uint32_t *tmp_r1 =
                (uint32_t *)malloc((my_tot_el + 1U) * sizeof(uint32_t));
            if (tmp_r1 == NULL || (my_el > 0U && rx_buf == NULL)) {
                free(rx_buf);
                free(tmp_r1);
                goto cleanup;
            }
            if (my_el > 0U) {
                memcpy(rx_buf + me * my_el, r1_part + r1_part_off[me],
                       my_el * sizeof(uint32_t));
            }
            for (k = 0U; k < n; k++) {
                if (k != me) {
                    if (recv_bufs[k] == NULL || recv_lens[k] != my_b ||
                        unpack_fq_23(tmp_r1, recv_bufs[k], my_tot_el) !=
                            0) {
                        free(rx_buf);
                        free(tmp_r1);
                        goto cleanup;
                    }
                    if (my_el > 0U) {
                        memcpy(rx_buf + k * my_el, tmp_r1,
                               my_el * sizeof(uint32_t));
                    }
                    if (c_r1 > 0U) {
                        memcpy(cio->r1_rx + k * c_r1, tmp_r1 + my_el,
                               c_r1 * sizeof(uint32_t));
                    }
                }
            }
            free(tmp_r1);

            if (my_dn > 0U) {
                const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
                my_dn_rx =
                    (uint32_t *)malloc(n * my_dn * sizeof(uint32_t));
                my_dn_clear = (uint32_t *)malloc(my_dn * sizeof(uint32_t));
                if (!my_dn_rx || !my_dn_clear) {
                    free(rx_buf);
                    goto cleanup;
                }
                for (k = 0U; k < n; k++) {
                    memcpy(my_dn_rx + k * my_dn, rx_buf + k * my_el,
                           my_dn * sizeof(uint32_t));
                    ptrs[k] = my_dn_rx + k * my_dn;
                }
                fq_vec_lincomb(my_dn_clear, party->lambda_all, ptrs, n,
                               my_dn);
            }

            if (my_pr > 0U) {
                const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
                const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
                uint32_t *poly_c = (uint32_t *)malloc((t + 1U) * my_pr *
                                                      sizeof(uint32_t));
                size_t d_idx;
                my_pr_rx =
                    (uint32_t *)malloc(n * my_pr * sizeof(uint32_t));
                my_pr_tx =
                    (uint32_t *)malloc(n * my_pr * sizeof(uint32_t));
                if (!poly_c || !my_pr_rx || !my_pr_tx) {
                    free(poly_c);
                    free(rx_buf);
                    goto cleanup;
                }
                for (k = 0U; k < n; k++) {
                    memcpy(my_pr_rx + k * my_pr,
                           rx_buf + k * my_el + my_dn,
                           my_pr * sizeof(uint32_t));
                    ptrs[k] = my_pr_rx + k * my_pr;
                }
                fq_vec_lincomb(poly_c, party->lambda_all, ptrs, n, my_pr);
                mpc_rng_fq_vec(&party->rng, poly_c + my_pr, t * my_pr);
                for (d_idx = 0U; d_idx <= t; d_idx++) {
                    c_ptrs[d_idx] = poly_c + d_idx * my_pr;
                }
                for (k = 0U; k < n; k++) {
                    fq_vec_lincomb(my_pr_tx + k * my_pr,
                                   &party->alpha_pow[k * n], c_ptrs,
                                   t + 1U, my_pr);
                }
                free(poly_c);
            }
            free(rx_buf);
        }
    }

    if (cio != NULL && cio->mid_fn != NULL) {
        if (cio->mid_fn(party, cio) != MPC_OK) {
            goto cleanup;
        }
    }

    /* Round 2 of stage: coordinators send scalars and degree-t shares. */
    {
        size_t my_dn = dn_kcnt[me];
        size_t my_pr = pr_kcnt[me];
        size_t my_r2_el = r2_rx_elems[me];
        size_t my_b = r2_rx_bytes[me];
        size_t s_lens[SHAMIR_MAX_PARTIES];
        uint32_t *comb = NULL;
        uint8_t *tx_wire = mpc_party_tx_buf(party, n * my_b + 1U);

        if (tx_wire == NULL) {
            goto cleanup;
        }
        if (my_r2_el > 0U) {
            comb = (uint32_t *)malloc(my_r2_el * sizeof(uint32_t));
            if (comb == NULL) {
                goto cleanup;
            }
        }
        for (k = 0U; k < n; k++) {
            send_mask[k] = (my_r2_el > 0U && k != me) ? 1U : 0U;
            recv_mask[k] = (r2_rx_elems[k] > 0U && k != me) ? 1U : 0U;
            send_bufs[k] = tx_wire + k * my_b;
            s_lens[k] = my_b;
            if (send_mask[k]) {
                if (my_dn > 0U) {
                    memcpy(comb, my_dn_clear, my_dn * sizeof(uint32_t));
                }
                if (my_pr > 0U) {
                    memcpy(comb + my_dn, my_pr_tx + k * my_pr,
                           my_pr * sizeof(uint32_t));
                }
                if (c_r2 > 0U) {
                    memcpy(comb + my_dn + my_pr, cio->r2_tx + k * c_r2,
                           c_r2 * sizeof(uint32_t));
                }
                pack_fq_23(tx_wire + k * my_b, comb, my_r2_el);
            }
        }
        free(comb);

        if (mpc_round_exchange(party, send_mask, send_bufs, s_lens,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    if (c_r2 > 0U) {
        memcpy(cio->r2_rx + me * c_r2, cio->r2_tx + me * c_r2,
               c_r2 * sizeof(uint32_t));
    }

    tmp_unpack =
        (uint32_t *)malloc((max_r2_peer_elems + 1U) * sizeof(uint32_t));
    if (tmp_unpack == NULL) {
        goto cleanup;
    }

    for (k = 0U; k < n; k++) {
        size_t k_dn = dn_kcnt[k];
        size_t k_pr = pr_kcnt[k];
        size_t k_tot_r2 = r2_rx_elems[k];
        if (k_tot_r2 == 0U) {
            continue;
        }
        if (k == me) {
            if (k_dn > 0U) {
                memcpy(dn_clear_all + dn_koff[k], my_dn_clear,
                       k_dn * sizeof(uint32_t));
            }
            if (k_pr > 0U) {
                memcpy(pr_shares_all + pr_koff[k], my_pr_tx + k * k_pr,
                       k_pr * sizeof(uint32_t));
            }
        } else {
            if (recv_bufs[k] == NULL || recv_lens[k] != r2_rx_bytes[k] ||
                unpack_fq_23(tmp_unpack, recv_bufs[k], k_tot_r2) != 0) {
                goto cleanup;
            }
            if (k_dn > 0U) {
                memcpy(dn_clear_all + dn_koff[k], tmp_unpack,
                       k_dn * sizeof(uint32_t));
            }
            if (k_pr > 0U) {
                memcpy(pr_shares_all + pr_koff[k], tmp_unpack + k_dn,
                       k_pr * sizeof(uint32_t));
            }
            if (c_r2 > 0U) {
                memcpy(cio->r2_rx + k * c_r2, tmp_unpack + k_dn + k_pr,
                       c_r2 * sizeof(uint32_t));
            }
        }
        if (k_pr > 0U) {
            if (mpc_transcript_record_king(&b->tr, k,
                                           pr_shares_all + pr_koff[k],
                                           k_pr) != MPC_OK) {
                goto cleanup;
            }
        }
    }

    if (dn_count > 0U) {
        mpc_gather_by_king(dn_e_out, dn_clear_all, dn_koff, dn_count, n);
        fq_vec_sub(dn_z_out, dn_e_out, dn_r_t, dn_count);
        if (mpc_transcript_record_scalars(&b->tr, dn_x, dn_y, dn_z_out,
                                          dn_count) != MPC_OK ||
            mpc_transcript_record_dn(&b->tr, dn_e_out, dn_count) !=
                MPC_OK) {
            goto cleanup;
        }
    }

    if (priv_count > 0U) {
        mpc_gather_by_king(pr_reordered, pr_shares_all, pr_koff,
                           priv_count, n);
        fq_vec_sub(priv_z_out, pr_reordered, priv_r_t, priv_count);
        if (mpc_transcript_record_scalars(&b->tr, priv_x, priv_y,
                                          priv_z_out,
                                          priv_count) != MPC_OK) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    free(dn_masked);
    free(pr_masked);
    free(r1_part);
    free(my_dn_rx);
    free(my_dn_clear);
    free(my_pr_rx);
    free(my_pr_tx);
    free(tmp_unpack);
    free(dn_clear_all);
    free(pr_shares_all);
    free(pr_reordered);
    return rc;
}

static int kg_degcheck_mid(mpc_party_t *party, kg_coalesce_io_t *cio)
{
    const kg_batch_t *b = (const kg_batch_t *)cio->ctx;
    size_t n = party->n;
    size_t v_reps = b->v_reps;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t *gamma_flat = NULL;
    size_t d, s, rep;

    gamma_flat = (uint32_t *)malloc(4U * v_reps * sizeof(uint32_t));
    if (gamma_flat == NULL) {
        return MPC_ABORT;
    }

    for (d = 0U; d < n; d++) {
        rx_ptrs[d] = cio->r1_rx + d * 4U * v_reps;
    }
    if (shamir_reconstruct_checked(gamma_flat, &party->parity_t, rx_ptrs,
                                   4U * v_reps) != 0) {
        free(gamma_flat);
        return MPC_ABORT;
    }

    for (rep = 0U; rep < v_reps; rep++) {
        fq4_t gamma, cur0, cur1;
        fq4_t c_cl[2];

        gamma.c[0] = gamma_flat[4U * rep + 0U];
        gamma.c[1] = gamma_flat[4U * rep + 1U];
        gamma.c[2] = gamma_flat[4U * rep + 2U];
        gamma.c[3] = gamma_flat[4U * rep + 3U];

        c_cl[0] = fq4_zero();
        c_cl[1] = fq4_zero();
        cur0 = gamma;
        cur1 = gamma;

        for (d = 0U; d < n; d++) {
            const uint32_t *rd = b->rx_r1 + d * b->r1_stride;
            fq4_t mu0, mu1, dot;

            mu0.c[0] = rd[b->off_mu_tf + 4U * rep + 0U];
            mu0.c[1] = rd[b->off_mu_tf + 4U * rep + 1U];
            mu0.c[2] = rd[b->off_mu_tf + 4U * rep + 2U];
            mu0.c[3] = rd[b->off_mu_tf + 4U * rep + 3U];
            c_cl[0] = fq4_add(c_cl[0], mu0);
            if (b->b_tf > 0U) {
                fq4_pow_dot_fq(dot.c, cur0.c, gamma.c, rd + b->off_rand_t,
                               b->b_tf, cur0.c);
                c_cl[0] = fq4_add(c_cl[0], dot);
            }

            mu1.c[0] = rd[b->off_mu_tz + 4U * rep + 0U];
            mu1.c[1] = rd[b->off_mu_tz + 4U * rep + 1U];
            mu1.c[2] = rd[b->off_mu_tz + 4U * rep + 2U];
            mu1.c[3] = rd[b->off_mu_tz + 4U * rep + 3U];
            c_cl[1] = fq4_add(c_cl[1], mu1);
            if (b->b_zero_t > 0U) {
                fq4_pow_dot_fq(dot.c, cur1.c, gamma.c, rd + b->off_zero_t,
                               b->b_zero_t, cur1.c);
                c_cl[1] = fq4_add(c_cl[1], dot);
            }
        }

        for (d = 0U; d < n; d++) {
            uint32_t *dst = cio->r2_tx + d * cio->r2_elems;
            for (s = 0U; s < 2U; s++) {
                size_t idx = (s * v_reps + rep) * 4U;
                dst[idx + 0U] = c_cl[s].c[0];
                dst[idx + 1U] = c_cl[s].c[1];
                dst[idx + 2U] = c_cl[s].c[2];
                dst[idx + 3U] = c_cl[s].c[3];
            }
        }
    }

    free(gamma_flat);
    return MPC_OK;
}

static int kg_exec_stage1_with_degcheck(
    mpc_party_t *party, kg_batch_t *b, uint32_t *dn_z_out,
    uint32_t *dn_e_out, const uint32_t *dn_x, const uint32_t *dn_y,
    size_t dn_count, uint32_t *priv_z_out, const uint32_t *priv_x,
    const uint32_t *priv_y, size_t priv_count)
{
    size_t n = party->n;
    size_t v_reps = b->v_reps;
    size_t r2_el = 8U * v_reps;
    uint32_t *c_r1_tx =
        (uint32_t *)malloc(n * 4U * v_reps * sizeof(uint32_t));
    uint32_t *c_r1_rx =
        (uint32_t *)malloc(n * 4U * v_reps * sizeof(uint32_t));
    uint32_t *c_r2_tx = (uint32_t *)malloc(n * r2_el * sizeof(uint32_t));
    uint32_t *c_r2_rx = (uint32_t *)malloc(n * r2_el * sizeof(uint32_t));
    kg_coalesce_io_t cio;
    uint64_t deg_fail = 0ULL;
    size_t idx, rep;
    int rc = MPC_ABORT;

    if (!c_r1_tx || !c_r1_rx || !c_r2_tx || !c_r2_rx) {
        goto done;
    }

    for (idx = 0U; idx < n; idx++) {
        memcpy(c_r1_tx + idx * 4U * v_reps, b->gamma_sh,
               4U * v_reps * sizeof(uint32_t));
    }

    cio.r1_elems = 4U * v_reps;
    cio.r1_tx = c_r1_tx;
    cio.r1_rx = c_r1_rx;
    cio.mid_fn = kg_degcheck_mid;
    cio.ctx = b;
    cio.r2_elems = r2_el;
    cio.r2_tx = c_r2_tx;
    cio.r2_rx = c_r2_rx;

    party->last_degcheck_fail_mask = 0ULL;
    if (kg_exec_mul_stage_ex(party, b, dn_z_out, dn_e_out, dn_x, dn_y,
                             dn_count, priv_z_out, priv_x, priv_y,
                             priv_count, &cio) != MPC_OK) {
        goto done;
    }

    for (rep = 0U; rep < v_reps; rep++) {
        const uint32_t *ptrs_c0[SHAMIR_MAX_PARTIES];
        const uint32_t *ptrs_c1[SHAMIR_MAX_PARTIES];
        uint32_t z_chk[4];

        for (idx = 0U; idx < n; idx++) {
            ptrs_c0[idx] = c_r2_rx + idx * r2_el + 4U * rep;
            ptrs_c1[idx] = c_r2_rx + idx * r2_el + 4U * (v_reps + rep);
        }
        if (!shamir_check_consistent(&party->parity_t, ptrs_c0, 4U) ||
            shamir_reconstruct_checked(z_chk, &party->parity_t, ptrs_c1,
                                       4U) != 0 ||
            (z_chk[0] | z_chk[1] | z_chk[2] | z_chk[3]) != 0U) {
            size_t bit = (rep < 63U) ? rep : 63U;
            deg_fail |= (1ULL << bit);
        }
    }
    party->last_degcheck_fail_mask = deg_fail;
    if (deg_fail != 0ULL) {
        goto done;
    }

    rc = MPC_OK;

done:
    free(c_r1_tx);
    free(c_r1_rx);
    free(c_r2_tx);
    free(c_r2_rx);
    free(b->rx_r1);
    b->rx_r1 = NULL;
    return rc;
}

/* -------------------------------------------------------------------------
 */
/* FIPS 204 matrix expansion, A * s1 + s2, Power2Round, and key packing */
/* -------------------------------------------------------------------------
 */

static void kg_expand_and_compute_t_share(
    uint32_t t_sh[SIEVE_W], sieve_party_key_t *key_out,
    const uint8_t rho[MLDSA_SEEDBYTES])
{
    unsigned int l, k, j;

    mld_polyvec_matrix_expand(&key_out->mat, rho);

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            key_out->s1hat_share.vec[l].coeffs[j] =
                (int32_t)key_out->s1_share[(size_t)l * MLDSA_N + j];
        }
    }
    mld_polyvecl_ntt(&key_out->s1hat_share);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_poly t_row;
        mld_polyvecl_pointwise_acc_montgomery(&t_row, &key_out->mat.vec[k],
                                              &key_out->s1hat_share);
        mld_poly_reduce(&t_row);
        mld_poly_invntt_tomont(&t_row);
        mld_poly_reduce(&t_row);
        mld_poly_caddq(&t_row);
        for (j = 0U; j < MLDSA_N; j++) {
            t_sh[(size_t)k * MLDSA_N + j] =
                fq_add((uint32_t)t_row.coeffs[j],
                       key_out->s2_share[(size_t)k * MLDSA_N + j]);
        }
    }
}

static void kg_pack_pk_and_t0_from_t(
    uint8_t pk_out[MLDSA_CRYPTO_PUBLICKEYBYTES],
    uint8_t t0_packed_out[MLDSA_SK_T0_BYTES],
    const uint8_t rho[MLDSA_SEEDBYTES], const uint32_t t_open[SIEVE_W])
{
    unsigned int k, j;

    memcpy(pk_out + MLDSA_PK_RHO_OFFSET, rho, MLDSA_SEEDBYTES);
    for (k = 0U; k < MLDSA_K; k++) {
        mld_poly t0k;
        mld_poly t1k;
        for (j = 0U; j < MLDSA_N; j++) {
            t0k.coeffs[j] = (int32_t)t_open[(size_t)k * MLDSA_N + j];
        }
        mld_poly_power2round(&t1k, &t0k, &t0k);
        mld_polyt1_pack(pk_out + MLDSA_PK_T1_OFFSET +
                            (size_t)k * MLDSA_POLYT1_PACKEDBYTES,
                        &t1k);
        mld_polyt0_pack(
            t0_packed_out + (size_t)k * MLDSA_POLYT0_PACKEDBYTES, &t0k);
    }
}

static int kg_finalize_party_key(
    const mpc_party_t *party, sieve_party_key_t *key_out,
    uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    const uint8_t pk_bytes[MLDSA_CRYPTO_PUBLICKEYBYTES],
    const uint8_t local_t0[MLDSA_SK_T0_BYTES])
{
    unsigned int k;

    key_out->party_idx = party->self_idx;
    key_out->party_id = party->self_id;
    key_out->n = party->n;
    key_out->t = party->t;
    key_out->point_mode = SHAMIR_POINTS_SEQ;
    memcpy(key_out->parties, party->parties, party->n);

    if (shamir_parity_init(&key_out->parity_t, key_out->parties,
                           key_out->n, key_out->t) != 0 ||
        shamir_parity_init(&key_out->parity_2t, key_out->parties,
                           key_out->n, 2U * key_out->t) != 0) {
        return MPC_ABORT;
    }

    memcpy(key_out->pk, pk_bytes, MLDSA_CRYPTO_PUBLICKEYBYTES);
    mld_shake256(key_out->tr, MLDSA_TRBYTES, key_out->pk,
                 MLDSA_CRYPTO_PUBLICKEYBYTES);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_unpack_pk_t1(&key_out->t1_shifted_hat.vec[k], key_out->pk, k);
        mld_poly_shiftl(&key_out->t1_shifted_hat.vec[k]);
        mld_poly_ntt(&key_out->t1_shifted_hat.vec[k]);
    }
    mld_unpack_sk_t0hat(&key_out->t0hat, local_t0);

    if (packed_t0_out != NULL) {
        memcpy(packed_t0_out, local_t0, MLDSA_SK_T0_BYTES);
    }
    return MPC_OK;
}

/* -------------------------------------------------------------------------
 */
/* Dealer-Free Distributed Key Generation (15 rounds) */
/* -------------------------------------------------------------------------
 */

static size_t build_keygen_tag(uint8_t *tag_out, size_t n, size_t t,
                               const uint8_t *parties,
                               const uint8_t sid[SIEVE_SID_BYTES])
{
    static const uint8_t k_magic[16] = {'S', 'I', 'E', 'V', 'E', '-',
                                        'K', 'E', 'Y', 'G', 'E', 'N',
                                        '-', 'V', '1', 0U};
    size_t pos = 0U;

    memcpy(tag_out + pos, k_magic, 16U);
    pos += 16U;
    kg_store_u32_le(tag_out + pos, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    pos += 4U;
    kg_store_u32_le(tag_out + pos, (uint32_t)n);
    pos += 4U;
    kg_store_u32_le(tag_out + pos, (uint32_t)t);
    pos += 4U;
    memcpy(tag_out + pos, sid, SIEVE_SID_BYTES);
    pos += SIEVE_SID_BYTES;
    memcpy(tag_out + pos, parties, n);
    pos += n;
    return pos;
}

int sieve_keygen_party_ex(mpc_party_t *party,
                          const uint8_t sid[SIEVE_SID_BYTES],
                          sieve_party_key_t *key_out,
                          uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
                          const sieve_keygen_fault_t *fault)
{
    size_t n, t;
    double p_kg, p_seed;
    size_t c_kg, n_rho, s_kg;
    size_t stg2_dn, dn_aligned, pr_aligned, tot_mc;
    size_t tot_flag_bits, num_flag_words, z_t_total;
    uint8_t my_tag[64U + SHAMIR_MAX_PARTIES];
    size_t tag_len;

    kg_batch_t batch;
    uint32_t *q_sh = NULL;
    uint32_t *q_open = NULL;
    uint32_t *nz_roots = NULL;
    uint32_t *nz_inv = NULL;
    uint32_t *b_sh = NULL;
    uint8_t *zero_grp = NULL;
    size_t seed_sel[KG_SEED_BITS];

    uint32_t *u_sh = NULL;
    uint32_t *f_sh = NULL;
    uint32_t *dx = NULL;
    uint32_t *dy = NULL;
    uint32_t *dz = NULL;
    uint32_t *de = NULL;
    uint32_t *px = NULL;
    uint32_t *py = NULL;
    uint32_t *pz = NULL;

    uint32_t *v_sh = NULL;
    uint32_t *v_open = NULL;
    uint8_t *unpacked_bits = NULL;
    uint32_t *t_sh = NULL;
    uint32_t *t_open = NULL;

    uint8_t rho[MLDSA_SEEDBYTES];
    uint8_t pk_local[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t t0_local[MLDSA_SK_T0_BYTES];
    int rc = SIEVE_PREP_ABORT;

    if (key_out != NULL) {
        sieve_party_key_free(key_out);
    }
    if (packed_t0_out != NULL) {
        memset(packed_t0_out, 0, MLDSA_SK_T0_BYTES);
    }
    if (party == NULL || sid == NULL || key_out == NULL) {
        return SIEVE_PREP_ABORT;
    }

    n = party->n;
    t = party->t;
    if (t == 0U || 2U * t + 1U > n || n > SHAMIR_MAX_PARTIES) {
        return SIEVE_PREP_ABORT;
    }

    p_seed = 1.0 - 1.0 / (double)FQ_Q;
    p_kg = ((double)(2U * MLDSA_ETA + 1U) / (double)(1U << KG_B_ETA)) *
           pow(p_seed, (double)KG_B_ETA);
    c_kg = sieve_prep_pool_size(SIEVE_PREP_D, p_kg, SIEVE_PREP_POOL_U);
    n_rho = sieve_prep_pool_size(KG_SEED_BITS, p_seed, SIEVE_PREP_POOL_U);
    s_kg = (size_t)KG_B_ETA * c_kg + n_rho;

    stg2_dn = (size_t)(KG_G_ETA - 1U) * c_kg;
    dn_aligned = kg_align_up_n(stg2_dn, n);
    pr_aligned = kg_align_up_n(s_kg, n) + kg_align_up_n(c_kg, n);
    tot_mc = s_kg + (size_t)KG_G_ETA * c_kg;

    tot_flag_bits = c_kg + KG_SEED_BITS;
    num_flag_words = (tot_flag_bits + KG_WORD_BITS - 1U) / KG_WORD_BITS;
    z_t_total = num_flag_words + SIEVE_W;

    memset(&batch, 0, sizeof(batch));
    tag_len = build_keygen_tag(my_tag, n, t, party->parties, sid);

    /* Round 1: exchange admission tag and all combined dealings. */
    if (kg_batch_deal_round(party, &batch, my_tag, tag_len, s_kg,
                            dn_aligned, pr_aligned, z_t_total, tot_mc,
                            (fault != NULL &&
                             fault->kind == SIEVE_KEYGEN_FAULT_DEAL_DEGREE)
                                ? 1
                                : 0,
                            (fault != NULL) ? fault->delta : 0U) !=
        MPC_OK) {
        goto cleanup;
    }

    /* Rounds 2-3: compute S_kg random squares coalesced with degree check.
     */
    q_sh = (uint32_t *)malloc(s_kg * sizeof(uint32_t));
    q_open = (uint32_t *)malloc(s_kg * sizeof(uint32_t));
    if (!q_sh || !q_open) {
        goto cleanup;
    }

    if (kg_exec_stage1_with_degcheck(party, &batch, NULL, NULL, NULL, NULL,
                                     0U, q_sh, batch.rand_t_all,
                                     batch.rand_t_all, s_kg) != MPC_OK) {
        goto cleanup;
    }

    /* Rounds 4-5: 2-round block-compressed checked opening of all squares.
     */
    if (mpc_open_batch(party, q_open, q_sh, s_kg, 0, NULL) != MPC_OK) {
        goto cleanup;
    }
    free(q_sh);
    q_sh = NULL;

    /* Check quadratic residuosity, select 256 nonzero seed bases, and
     * normalize random-square bit shares [b_j] = (1 - [a_j] / r_j) / 2. */
    nz_roots = (uint32_t *)malloc(s_kg * sizeof(uint32_t));
    nz_inv = (uint32_t *)malloc(s_kg * sizeof(uint32_t));
    b_sh = (uint32_t *)malloc(s_kg * sizeof(uint32_t));
    zero_grp = (uint8_t *)calloc(c_kg, sizeof(uint8_t));
    if (!nz_roots || !nz_inv || !b_sh || !zero_grp) {
        goto cleanup;
    }
    {
        size_t j, nz_cnt = 0U, seed_cnt = 0U;
        size_t cand_bases = (size_t)KG_B_ETA * c_kg;

        for (j = 0U; j < s_kg; j++) {
            int is_sq = 0;
            uint32_t rj = sieve_prep_sqrt_canon(q_open[j], &is_sq);
            if (!is_sq) {
                goto cleanup;
            }
            if (q_open[j] != 0U) {
                nz_roots[nz_cnt++] = rj;
                if (j >= cand_bases && seed_cnt < KG_SEED_BITS) {
                    seed_sel[seed_cnt++] = j;
                }
            } else if (j < cand_bases) {
                zero_grp[j / KG_B_ETA] = 1U;
            }
        }
        if (seed_cnt < KG_SEED_BITS) {
            goto cleanup;
        }
        if (nz_cnt > 0U) {
            fq_batch_inv(nz_inv, nz_roots, nz_cnt);
        }
        nz_cnt = 0U;
        for (j = 0U; j < s_kg; j++) {
            if (q_open[j] != 0U) {
                uint32_t inv_r = nz_inv[nz_cnt++];
                uint32_t quot = fq_mul(batch.rand_t_all[j], inv_r);
                b_sh[j] = fq_mul(fq_sub(1U, quot), KG_INV2_FQ);
            } else {
                b_sh[j] = 0U;
            }
        }
    }
    free(q_open);
    q_open = NULL;
    free(nz_roots);
    nz_roots = NULL;
    free(nz_inv);
    nz_inv = NULL;

    /* Rounds 6-7: evaluate the two-layer candidate rejection circuit via
     * paired layer multiplication:
     *   eta = 2: p = b0 * b1,  f = b2 * (b0 + b1 - p)
     *   eta = 4: p = (1 - b0)*(1 - b1),  h = (1 - b2)*b3,  f = b3 - p*h */
    u_sh = (uint32_t *)malloc(c_kg * sizeof(uint32_t));
    f_sh = (uint32_t *)malloc(c_kg * sizeof(uint32_t));
    dx = (uint32_t *)malloc(stg2_dn * sizeof(uint32_t));
    dy = (uint32_t *)malloc(stg2_dn * sizeof(uint32_t));
    dz = (uint32_t *)malloc(stg2_dn * sizeof(uint32_t));
    de = (uint32_t *)malloc(stg2_dn * sizeof(uint32_t));
    px = (uint32_t *)malloc(c_kg * sizeof(uint32_t));
    py = (uint32_t *)malloc(c_kg * sizeof(uint32_t));
    pz = (uint32_t *)malloc(c_kg * sizeof(uint32_t));
    if (!u_sh || !f_sh || !dx || !dy || !dz || !de || !px || !py || !pz) {
        goto cleanup;
    }

    {
        const uint32_t *r_sl = batch.dn_r_pool + batch.dn_cur;
        size_t g;

        for (g = 0U; g < c_kg; g++) {
            const uint32_t *bg = b_sh + g * KG_B_ETA;
#if MLDSA_ETA == 2
            uint32_t b0 = bg[0];
            uint32_t b1 = bg[1];
            uint32_t b2 = bg[2];
            uint32_t rg = r_sl[g];

            u_sh[g] = fq_add(b0, fq_add(fq_add(b1, b1), fq_mul(4U, b2)));
            dx[g] = b0;
            dy[g] = b1;
            px[g] = fq_neg(b2);
            py[g] = fq_neg(fq_add(fq_add(b0, b1), rg));
#else
            uint32_t b0 = bg[0];
            uint32_t b1 = bg[1];
            uint32_t b2 = bg[2];
            uint32_t b3 = bg[3];
            uint32_t r0 = r_sl[2U * g + 0U];
            uint32_t r1 = r_sl[2U * g + 1U];

            u_sh[g] = fq_add(fq_add(b0, fq_mul(2U, b1)),
                             fq_add(fq_mul(4U, b2), fq_mul(8U, b3)));
            dx[2U * g + 0U] = fq_sub(1U, b0);
            dy[2U * g + 0U] = fq_sub(1U, b1);
            dx[2U * g + 1U] = fq_sub(1U, b2);
            dy[2U * g + 1U] = b3;
            px[g] = r0;
            py[g] = r1;
#endif
        }

        if (kg_exec_mul_stage_ex(party, &batch, dz, de, dx, dy, stg2_dn,
                                 pz, px, py, c_kg, NULL) != MPC_OK) {
            goto cleanup;
        }

        for (g = 0U; g < c_kg; g++) {
            uint32_t f_raw;
#if MLDSA_ETA == 2
            uint32_t eg = de[g];
            f_raw =
                kg_paired_assemble(0U, px[g], fq_neg(eg), py[g], pz[g]);
#else
            const uint32_t *bg = b_sh + g * KG_B_ETA;
            uint32_t e0 = de[2U * g + 0U];
            uint32_t e1 = de[2U * g + 1U];
            uint32_t p_prime =
                kg_paired_assemble(e0, px[g], e1, py[g], pz[g]);
            f_raw = fq_sub(bg[3], p_prime);
#endif
            f_sh[g] = zero_grp[g] ? 1U : f_raw;
        }
    }

    free(dx);
    dx = NULL;
    free(dy);
    dy = NULL;
    free(dz);
    dz = NULL;
    free(de);
    de = NULL;
    free(px);
    px = NULL;
    free(py);
    py = NULL;
    free(pz);
    pz = NULL;

    /* Optional test-only additive multiplication error before
     * verification.
     */
    if (fault != NULL && fault->kind == SIEVE_KEYGEN_FAULT_MUL_GATE &&
        fault->delta != 0U && batch.tr.num_gates > 0U) {
        size_t g_idx = fault->gate_index % batch.tr.num_gates;
        batch.tr.z_vec[g_idx] =
            fq_add(batch.tr.z_vec[g_idx], fault->delta % FQ_Q);
    }

    /* Rounds 8-13: 6-round batched verification over F_{q^4}. */
    if (mpc_verify_consume(party, &batch.tr, batch.kappa, &batch.vpool) !=
        MPC_OK) {
        goto cleanup;
    }
    mpc_verify_pool_free(&batch.vpool);

    /* Round 14: pack candidate flags and 256 seed bits into 22-bit words
     * and open with degree-t zero re-randomization. */
    v_sh = (uint32_t *)malloc(num_flag_words * sizeof(uint32_t));
    v_open = (uint32_t *)malloc(num_flag_words * sizeof(uint32_t));
    unpacked_bits = (uint8_t *)malloc(tot_flag_bits * sizeof(uint8_t));
    if (!v_sh || !v_open || !unpacked_bits) {
        goto cleanup;
    }
    {
        size_t m, bit;
        for (m = 0U; m < num_flag_words; m++) {
            size_t base_idx = m * KG_WORD_BITS;
            size_t width = tot_flag_bits - base_idx;
            uint32_t acc = 0U;
            if (width > KG_WORD_BITS) {
                width = KG_WORD_BITS;
            }
            for (bit = width; bit > 0U; bit--) {
                size_t x_idx = base_idx + (bit - 1U);
                uint32_t x_sh = (x_idx < c_kg)
                                    ? f_sh[x_idx]
                                    : b_sh[seed_sel[x_idx - c_kg]];
                acc = fq_add(fq_add(acc, acc), x_sh);
            }
            v_sh[m] = acc;
        }

        if (mpc_open_rerand(party, v_open, v_sh, batch.zero_t_pool,
                            num_flag_words) != MPC_OK) {
            goto cleanup;
        }

        for (m = 0U; m < num_flag_words; m++) {
            size_t base_idx = m * KG_WORD_BITS;
            size_t width = tot_flag_bits - base_idx;
            uint32_t val = v_open[m];
            if (width > KG_WORD_BITS) {
                width = KG_WORD_BITS;
            }
            if (val >= (1U << width)) {
                goto cleanup;
            }
            for (bit = 0U; bit < width; bit++) {
                unpacked_bits[base_idx + bit] =
                    (uint8_t)((val >> bit) & 1U);
            }
        }
    }
    free(v_sh);
    v_sh = NULL;
    free(v_open);
    v_open = NULL;
    free(b_sh);
    b_sh = NULL;
    free(f_sh);
    f_sh = NULL;

    /* Select the first D = Z + W accepted candidates and assemble rho. */
    {
        size_t g, kept = 0U, byte_idx, bit;
        for (g = 0U; g < c_kg && kept < SIEVE_PREP_D; g++) {
            if (unpacked_bits[g] == 0U && !zero_grp[g]) {
                uint32_t kd_sh = fq_sub(u_sh[g], (uint32_t)MLDSA_ETA);
                if (kept < SIEVE_Z) {
                    key_out->s1_share[kept] = kd_sh;
                } else {
                    key_out->s2_share[kept - SIEVE_Z] = kd_sh;
                }
                kept++;
            }
        }
        if (kept < SIEVE_PREP_D) {
            goto cleanup;
        }

        for (byte_idx = 0U; byte_idx < MLDSA_SEEDBYTES; byte_idx++) {
            uint8_t bval = 0U;
            for (bit = 0U; bit < 8U; bit++) {
                bval = (uint8_t)(bval |
                                 (unpacked_bits[c_kg + 8U * byte_idx + bit]
                                  << bit));
            }
            rho[byte_idx] = bval;
        }
    }
    free(unpacked_bits);
    unpacked_bits = NULL;
    free(u_sh);
    u_sh = NULL;
    free(zero_grp);
    zero_grp = NULL;

    /* Round 15: compute [t] = A * [s1] + [s2], open t re-randomized, and
     * derive (pk, t0, tr) via FIPS 204 Power2Round. */
    t_sh = (uint32_t *)malloc(SIEVE_W * sizeof(uint32_t));
    t_open = (uint32_t *)malloc(SIEVE_W * sizeof(uint32_t));
    if (!t_sh || !t_open) {
        goto cleanup;
    }

    kg_expand_and_compute_t_share(t_sh, key_out, rho);
    if (mpc_open_rerand(party, t_open, t_sh,
                        batch.zero_t_pool + num_flag_words,
                        SIEVE_W) != MPC_OK) {
        goto cleanup;
    }

    kg_pack_pk_and_t0_from_t(pk_local, t0_local, rho, t_open);
    if (kg_finalize_party_key(party, key_out, packed_t0_out, pk_local,
                              t0_local) != MPC_OK) {
        goto cleanup;
    }

    rc = SIEVE_PREP_OK;

cleanup:
    if (rc != SIEVE_PREP_OK && key_out != NULL) {
        sieve_party_key_free(key_out);
    }
    free(q_sh);
    free(q_open);
    free(nz_roots);
    free(nz_inv);
    free(b_sh);
    free(zero_grp);
    free(u_sh);
    free(f_sh);
    free(dx);
    free(dy);
    free(dz);
    free(de);
    free(px);
    free(py);
    free(pz);
    free(v_sh);
    free(v_open);
    free(unpacked_bits);
    free(t_sh);
    free(t_open);
    kg_batch_free(&batch);
    return rc;
}

typedef struct {
    const uint8_t *sid;
    sieve_party_key_t *key_out;
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    const sieve_keygen_fault_t *fault;
} keygen_sim_arg_t;

static int keygen_sim_worker(mpc_party_t *party, void *varg)
{
    keygen_sim_arg_t *a = (keygen_sim_arg_t *)varg;
    return (sieve_keygen_party_ex(party, a->sid, a->key_out, a->packed_t0,
                                  a->fault) == SIEVE_PREP_OK)
               ? MPC_OK
               : MPC_ABORT;
}

int sieve_keygen_sim_ex(mpc_sim_shared_t *sim, mpc_party_t *parties,
                        size_t n, const uint8_t sid[SIEVE_SID_BYTES],
                        sieve_party_key_t *keys_out,
                        uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
                        const sieve_keygen_fault_t *fault)
{
    keygen_sim_arg_t *args = NULL;
    void **arg_ptrs = NULL;
    size_t i;
    int sim_rc;

    if (sim == NULL || parties == NULL || sid == NULL ||
        keys_out == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return SIEVE_PREP_ABORT;
    }

    args = (keygen_sim_arg_t *)calloc(n, sizeof(*args));
    arg_ptrs = (void **)calloc(n, sizeof(void *));
    if (!args || !arg_ptrs) {
        free(args);
        free(arg_ptrs);
        return SIEVE_PREP_ABORT;
    }

    for (i = 0U; i < n; i++) {
        args[i].sid = sid;
        args[i].key_out = &keys_out[i];
        args[i].fault = fault;
        arg_ptrs[i] = &args[i];
    }

    mpc_sim_reset(sim);
    sim_rc =
        mpc_sim_run(sim, parties, n, keygen_sim_worker, arg_ptrs, NULL);
    if (sim_rc != MPC_OK) {
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys_out[i]);
        }
        free(args);
        free(arg_ptrs);
        return SIEVE_PREP_ABORT;
    }

    for (i = 1U; i < n; i++) {
        if (memcmp(keys_out[i].pk, keys_out[0].pk,
                   MLDSA_CRYPTO_PUBLICKEYBYTES) != 0 ||
            memcmp(keys_out[i].tr, keys_out[0].tr, MLDSA_TRBYTES) != 0 ||
            memcmp(args[i].packed_t0, args[0].packed_t0,
                   MLDSA_SK_T0_BYTES) != 0) {
            for (i = 0U; i < n; i++) {
                sieve_party_key_free(&keys_out[i]);
            }
            free(args);
            free(arg_ptrs);
            return SIEVE_PREP_ABORT;
        }
    }

    if (packed_t0_out != NULL) {
        memcpy(packed_t0_out, args[0].packed_t0, MLDSA_SK_T0_BYTES);
    }

    free(args);
    free(arg_ptrs);
    return SIEVE_PREP_OK;
}

/* -------------------------------------------------------------------------
 */
/* Exact Distributed Key Import (14 rounds) */
/* -------------------------------------------------------------------------
 */

/*
 * Build shifted vanishing-polynomial table S[h][m] = (-1)^h * C(h+m, h) *
 * V_eta[h+m] mod q for V_eta(X) = prod_{v=-eta}^{eta} (X - v) of degree
 * d_V = 2 * eta + 1.
 */
static void build_vanishing_shift_table(
    uint32_t shift_tbl[KG_VANISH_DEG + 1U][KG_VANISH_DEG + 1U])
{
    uint32_t poly[KG_VANISH_DEG + 1U];
    uint32_t binom[KG_VANISH_DEG + 1U][KG_VANISH_DEG + 1U];
    int32_t v;
    size_t deg = 0U;
    size_t n_idx, k_idx, h, m;

    memset(poly, 0, sizeof(poly));
    poly[0] = 1U;
    for (v = -(int32_t)MLDSA_ETA; v <= (int32_t)MLDSA_ETA; v++) {
        uint32_t neg_v = kg_i32_to_fq(-v);
        size_t d;
        poly[deg + 1U] = poly[deg];
        for (d = deg; d >= 1U; d--) {
            poly[d] = fq_add(poly[d - 1U], fq_mul(neg_v, poly[d]));
        }
        poly[0] = fq_mul(neg_v, poly[0]);
        deg++;
    }

    memset(binom, 0, sizeof(binom));
    for (n_idx = 0U; n_idx <= KG_VANISH_DEG; n_idx++) {
        binom[n_idx][0] = 1U;
        for (k_idx = 1U; k_idx <= n_idx; k_idx++) {
            binom[n_idx][k_idx] = fq_add(binom[n_idx - 1U][k_idx - 1U],
                                         binom[n_idx - 1U][k_idx]);
        }
    }

    memset(shift_tbl, 0,
           (KG_VANISH_DEG + 1U) * (KG_VANISH_DEG + 1U) * sizeof(uint32_t));
    for (h = 0U; h <= KG_VANISH_DEG; h++) {
        for (m = 0U; m <= KG_VANISH_DEG - h; m++) {
            uint32_t term = fq_mul(binom[h + m][h], poly[h + m]);
            if ((h & 1U) != 0U) {
                term = fq_neg(term);
            }
            shift_tbl[h][m] = term;
        }
    }
}

static size_t build_import_tag(uint8_t *tag_out, size_t n, size_t t,
                               uint8_t importer_id, const uint8_t *parties,
                               const uint8_t sid[SIEVE_SID_BYTES],
                               const uint8_t rho[MLDSA_SEEDBYTES],
                               const uint8_t tr_claim[MLDSA_TRBYTES])
{
    static const uint8_t k_magic[16] = {'S', 'I', 'E', 'V', 'E', '-',
                                        'I', 'M', 'P', 'O', 'R', 'T',
                                        '-', 'V', '1', 0U};
    size_t pos = 0U;

    memcpy(tag_out + pos, k_magic, 16U);
    pos += 16U;
    kg_store_u32_le(tag_out + pos, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    pos += 4U;
    kg_store_u32_le(tag_out + pos, (uint32_t)n);
    pos += 4U;
    kg_store_u32_le(tag_out + pos, (uint32_t)t);
    pos += 4U;
    tag_out[pos++] = importer_id;
    memcpy(tag_out + pos, sid, SIEVE_SID_BYTES);
    pos += SIEVE_SID_BYTES;
    memcpy(tag_out + pos, parties, n);
    pos += n;
    memcpy(tag_out + pos, rho, MLDSA_SEEDBYTES);
    pos += MLDSA_SEEDBYTES;
    memcpy(tag_out + pos, tr_claim, MLDSA_TRBYTES);
    pos += MLDSA_TRBYTES;
    return pos;
}

static int importer_prepare_dealing(
    mpc_party_t *party, uint8_t pk_claim_out[MLDSA_CRYPTO_PUBLICKEYBYTES],
    uint32_t *all_shares_out,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const sieve_import_fault_t *fault)
{
    size_t n = party->n;
    size_t t = party->t;
    mld_polyvecl s1_plain;
    mld_polyveck s2_plain;
    uint32_t s_fq[SIEVE_PREP_D];
    uint8_t rho[MLDSA_SEEDBYTES];
    uint8_t t0_chk[MLDSA_SK_T0_BYTES];
    uint8_t tr_chk[MLDSA_TRBYTES];
    sieve_party_key_t *tmp_key = NULL;
    uint32_t *t_plain = NULL;
    uint32_t *poly_cfs = NULL;
    const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
    uint32_t bad_mask = 0U;
    unsigned int l, k, j;
    size_t i, d_idx;
    int rc = MPC_ABORT;

    if (importer_sk == NULL) {
        return MPC_ABORT;
    }

    memcpy(rho, importer_sk + MLDSA_SK_RHO_OFFSET, MLDSA_SEEDBYTES);
    mld_polyvecl_unpack_eta(&s1_plain, importer_sk + MLDSA_SK_S1_OFFSET);
    mld_polyveck_unpack_eta(&s2_plain, importer_sk + MLDSA_SK_S2_OFFSET);

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            int32_t c = s1_plain.vec[l].coeffs[j];
            uint32_t u32 = (uint32_t)((int64_t)c + (int64_t)MLDSA_ETA);
            bad_mask |= (uint32_t)(((uint64_t)(2U * (uint32_t)MLDSA_ETA) -
                                    (uint64_t)u32) >>
                                   63U);
            s_fq[(size_t)l * MLDSA_N + j] = kg_i32_to_fq(c);
        }
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            int32_t c = s2_plain.vec[k].coeffs[j];
            uint32_t u32 = (uint32_t)((int64_t)c + (int64_t)MLDSA_ETA);
            bad_mask |= (uint32_t)(((uint64_t)(2U * (uint32_t)MLDSA_ETA) -
                                    (uint64_t)u32) >>
                                   63U);
            s_fq[SIEVE_Z + (size_t)k * MLDSA_N + j] = kg_i32_to_fq(c);
        }
    }

    tmp_key = (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*tmp_key));
    t_plain = (uint32_t *)malloc(SIEVE_W * sizeof(uint32_t));
    poly_cfs =
        (uint32_t *)malloc((t + 1U) * SIEVE_PREP_D * sizeof(uint32_t));
    if (!tmp_key || !t_plain || !poly_cfs) {
        goto done;
    }
    memset(tmp_key, 0, sizeof(*tmp_key));

    /* Verify internal consistency of `importer_sk` unless injecting an
     * out-of-range fault (which recomputes pk_claim for the forged key so
     * only the vanishing-polynomial check catches it). */
    memcpy(tmp_key->s1_share, s_fq, SIEVE_Z * sizeof(uint32_t));
    memcpy(tmp_key->s2_share, s_fq + SIEVE_Z, SIEVE_W * sizeof(uint32_t));
    kg_expand_and_compute_t_share(t_plain, tmp_key, rho);
    kg_pack_pk_and_t0_from_t(pk_claim_out, t0_chk, rho, t_plain);
    mld_shake256(tr_chk, MLDSA_TRBYTES, pk_claim_out,
                 MLDSA_CRYPTO_PUBLICKEYBYTES);

    bad_mask |= kg_ct_mem_neq(tr_chk, importer_sk + MLDSA_SK_TR_OFFSET,
                              MLDSA_TRBYTES);
    bad_mask |= kg_ct_mem_neq(t0_chk, importer_sk + MLDSA_SK_T0_OFFSET,
                              MLDSA_SK_T0_BYTES);

    if (fault != NULL && fault->kind == SIEVE_IMPORT_FAULT_OUT_OF_RANGE) {
        size_t c_idx = fault->coord_index % SIEVE_PREP_D;
        s_fq[c_idx] = kg_i32_to_fq(fault->bad_coeff);
        memcpy(tmp_key->s1_share, s_fq, SIEVE_Z * sizeof(uint32_t));
        memcpy(tmp_key->s2_share, s_fq + SIEVE_Z,
               SIEVE_W * sizeof(uint32_t));
        kg_expand_and_compute_t_share(t_plain, tmp_key, rho);
        kg_pack_pk_and_t0_from_t(pk_claim_out, t0_chk, rho, t_plain);
    } else if (fault != NULL && fault->kind == SIEVE_IMPORT_FAULT_BAD_PK) {
        pk_claim_out[MLDSA_PK_T1_OFFSET] ^= 0x01U;
    }

    memcpy(poly_cfs, s_fq, SIEVE_PREP_D * sizeof(uint32_t));
    mpc_rng_fq_vec(&party->rng, poly_cfs + SIEVE_PREP_D, t * SIEVE_PREP_D);
    for (d_idx = 0U; d_idx <= t; d_idx++) {
        c_ptrs[d_idx] = poly_cfs + d_idx * SIEVE_PREP_D;
    }
    for (i = 0U; i < n; i++) {
        fq_vec_lincomb(all_shares_out + i * SIEVE_PREP_D,
                       &party->alpha_pow[i * n], c_ptrs, t + 1U,
                       SIEVE_PREP_D);
    }

    if (fault != NULL && fault->kind == SIEVE_IMPORT_FAULT_BAD_DEGREE) {
        size_t c_idx = fault->coord_index % SIEVE_PREP_D;
        uint32_t lead =
            (fault->delta % FQ_Q != 0U) ? (fault->delta % FQ_Q) : 1U;
        for (i = 0U; i < n; i++) {
            uint32_t a_i = (uint32_t)party->parties[i];
            uint32_t a_pow = 1U;
            size_t p_deg;
            for (p_deg = 0U; p_deg <= t; p_deg++) {
                a_pow = fq_mul(a_pow, a_i);
            }
            all_shares_out[i * SIEVE_PREP_D + c_idx] =
                fq_add(all_shares_out[i * SIEVE_PREP_D + c_idx],
                       fq_mul(lead, a_pow));
        }
    }

    rc = -(int)bad_mask;

done:
    sieve_wipe(t0_chk, sizeof(t0_chk));
    sieve_wipe(tr_chk, sizeof(tr_chk));
    sieve_wipe(&s1_plain, sizeof(s1_plain));
    sieve_wipe(&s2_plain, sizeof(s2_plain));
    sieve_wipe(s_fq, sizeof(s_fq));
    if (tmp_key != NULL) {
        sieve_wipe(tmp_key, sizeof(*tmp_key));
        free(tmp_key);
    }
    if (t_plain != NULL) {
        sieve_wipe(t_plain, SIEVE_W * sizeof(uint32_t));
        free(t_plain);
    }
    if (poly_cfs != NULL) {
        sieve_wipe(poly_cfs, (t + 1U) * SIEVE_PREP_D * sizeof(uint32_t));
        free(poly_cfs);
    }
    return rc;
}

int sieve_import_party_ex(
    mpc_party_t *party, const uint8_t sid[SIEVE_SID_BYTES],
    size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *key_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    const sieve_import_fault_t *fault)
{
    size_t n, t, me;
    size_t d_shares_bytes, deal_pkt_bytes;
    size_t stg1_dn, stg1_pr, stg2_dn, stg2_pr;
    size_t dn_aligned, pr_aligned, tot_mc, z_t_total;
    uint32_t shift_tbl[KG_VANISH_DEG + 1U][KG_VANISH_DEG + 1U];

    uint8_t pk_claim[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t tr_claim[MLDSA_TRBYTES];
    uint8_t rho[MLDSA_SEEDBYTES];
    uint8_t my_tag[160U + SHAMIR_MAX_PARTIES];
    size_t tag_len;

    kg_batch_t batch;
    uint32_t *s_share = NULL;
    uint32_t *pow_theta = NULL;
    uint32_t *dx = NULL;
    uint32_t *dy = NULL;
    uint32_t *dz = NULL;
    uint32_t *de = NULL;
    uint32_t *px = NULL;
    uint32_t *py = NULL;
    uint32_t *pz = NULL;
    uint32_t *u_in = NULL;
    uint32_t *u_open = NULL;
    uint32_t *fin_in = NULL;
    uint32_t *fin_open = NULL;

    uint8_t pk_derived[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t t0_local[MLDSA_SK_T0_BYTES];
    int rc = SIEVE_PREP_ABORT;

    if (key_out != NULL) {
        sieve_party_key_free(key_out);
    }
    if (packed_t0_out != NULL) {
        memset(packed_t0_out, 0, MLDSA_SK_T0_BYTES);
    }
    if (party == NULL || sid == NULL || key_out == NULL) {
        return SIEVE_PREP_ABORT;
    }

    n = party->n;
    t = party->t;
    me = party->self_idx;
    if (t == 0U || 2U * t + 1U > n || n > SHAMIR_MAX_PARTIES ||
        importer_idx >= n) {
        return SIEVE_PREP_ABORT;
    }
    if (me == importer_idx && importer_sk == NULL) {
        return SIEVE_PREP_ABORT;
    }

    memset(&batch, 0, sizeof(batch));
    build_vanishing_shift_table(shift_tbl);

    s_share = (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
    if (s_share == NULL) {
        goto cleanup;
    }

    /* Round 1: importer deals (pk_claim, s_share_i) to every party. */
    d_shares_bytes = pack_fq_23_bytes(SIEVE_PREP_D);
    deal_pkt_bytes = MLDSA_CRYPTO_PUBLICKEYBYTES + d_shares_bytes;
    {
        uint8_t send_mask[SHAMIR_MAX_PARTIES];
        uint8_t recv_mask[SHAMIR_MAX_PARTIES];
        const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
        size_t send_lens[SHAMIR_MAX_PARTIES];
        const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
        size_t recv_lens[SHAMIR_MAX_PARTIES];
        uint32_t *all_dealt = NULL;
        size_t i;

        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        memset(send_bufs, 0, sizeof(send_bufs));
        memset(send_lens, 0, sizeof(send_lens));

        if (me == importer_idx) {
            uint8_t *tx_wire =
                mpc_party_tx_buf(party, n * deal_pkt_bytes + 1U);
            all_dealt =
                (uint32_t *)malloc(n * SIEVE_PREP_D * sizeof(uint32_t));
            if (!tx_wire || !all_dealt) {
                free(all_dealt);
                goto cleanup;
            }
            if (importer_prepare_dealing(party, pk_claim, all_dealt,
                                         importer_sk, fault) != MPC_OK) {
                sieve_wipe(all_dealt, n * SIEVE_PREP_D * sizeof(uint32_t));
                free(all_dealt);
                goto cleanup;
            }
            memcpy(s_share, all_dealt + me * SIEVE_PREP_D,
                   SIEVE_PREP_D * sizeof(uint32_t));

            for (i = 0U; i < n; i++) {
                uint8_t *dst = tx_wire + i * deal_pkt_bytes;
                if (i != me) {
                    memcpy(dst, pk_claim, MLDSA_CRYPTO_PUBLICKEYBYTES);
                    if (fault != NULL &&
                        fault->kind ==
                            SIEVE_IMPORT_FAULT_INCONSISTENT_SEED &&
                        i == (importer_idx + 1U) % n) {
                        dst[0] ^= 0x01U;
                    }
                    pack_fq_23(dst + MLDSA_CRYPTO_PUBLICKEYBYTES,
                               all_dealt + i * SIEVE_PREP_D, SIEVE_PREP_D);
                    send_mask[i] = 1U;
                    send_bufs[i] = dst;
                    send_lens[i] = deal_pkt_bytes;
                }
            }
            sieve_wipe(all_dealt, n * SIEVE_PREP_D * sizeof(uint32_t));
            free(all_dealt);
            all_dealt = NULL;

            if (mpc_round_exchange(party, send_mask, send_bufs, send_lens,
                                   recv_mask, recv_bufs,
                                   recv_lens) != MPC_OK) {
                goto cleanup;
            }
        } else {
            recv_mask[importer_idx] = 1U;
            if (mpc_round_exchange(party, send_mask, send_bufs, send_lens,
                                   recv_mask, recv_bufs,
                                   recv_lens) != MPC_OK) {
                goto cleanup;
            }
            if (recv_bufs[importer_idx] == NULL ||
                recv_lens[importer_idx] != deal_pkt_bytes ||
                unpack_fq_23(
                    s_share,
                    recv_bufs[importer_idx] + MLDSA_CRYPTO_PUBLICKEYBYTES,
                    SIEVE_PREP_D) != 0) {
                goto cleanup;
            }
            memcpy(pk_claim, recv_bufs[importer_idx],
                   MLDSA_CRYPTO_PUBLICKEYBYTES);
        }
    }

    if (expected_pk != NULL &&
        memcmp(pk_claim, expected_pk, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
        goto cleanup;
    }

    memcpy(rho, pk_claim + MLDSA_PK_RHO_OFFSET, MLDSA_SEEDBYTES);
    mld_shake256(tr_claim, MLDSA_TRBYTES, pk_claim,
                 MLDSA_CRYPTO_PUBLICKEYBYTES);

    /* Round 2: admission tag binding (sid, importer, rho, H(pk)) + batch
     * dealing for D degree-(2*eta + 1) power tuples (2*eta * D products).
     */
    stg1_dn = SIEVE_PREP_D;
    stg1_pr = 2U * SIEVE_PREP_D;
#if MLDSA_ETA == 2
    stg2_dn = 0U;
    stg2_pr = SIEVE_PREP_D;
#else
    stg2_dn = SIEVE_PREP_D;
    stg2_pr = 4U * SIEVE_PREP_D;
#endif
    dn_aligned = kg_align_up_n(stg1_dn, n) + kg_align_up_n(stg2_dn, n);
    pr_aligned = kg_align_up_n(stg1_pr, n) + kg_align_up_n(stg2_pr, n);
    tot_mc = 2U * (size_t)MLDSA_ETA * SIEVE_PREP_D;
    z_t_total = 2U * SIEVE_PREP_D + SIEVE_W;

    tag_len = build_import_tag(my_tag, n, t, party->parties[importer_idx],
                               party->parties, sid, rho, tr_claim);

    if (kg_batch_deal_round(
            party, &batch, my_tag, tag_len, SIEVE_PREP_D, dn_aligned,
            pr_aligned, z_t_total, tot_mc,
            (fault != NULL &&
             fault->kind == SIEVE_IMPORT_FAULT_BATCH_DEGREE)
                ? 1
                : 0,
            (fault != NULL) ? fault->delta : 0U) != MPC_OK) {
        goto cleanup;
    }

    pow_theta = (uint32_t *)malloc(SIEVE_PREP_D * KG_VANISH_DEG *
                                   sizeof(uint32_t));
    if (pow_theta == NULL) {
        goto cleanup;
    }
    {
        size_t iota;
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            pow_theta[iota * KG_VANISH_DEG + 0U] = batch.rand_t_all[iota];
        }
    }

    /* Rounds 3-4: Stage 1 paired tuple powers (theta^2, theta^3, theta^4)
     * coalesced with gamma coin and batched degree check. */
    dx = (uint32_t *)malloc(stg1_dn * sizeof(uint32_t));
    dy = (uint32_t *)malloc(stg1_dn * sizeof(uint32_t));
    dz = (uint32_t *)malloc(stg1_dn * sizeof(uint32_t));
    de = (uint32_t *)malloc(stg1_dn * sizeof(uint32_t));
    px = (uint32_t *)malloc((stg2_pr > stg1_pr ? stg2_pr : stg1_pr) *
                            sizeof(uint32_t));
    py = (uint32_t *)malloc((stg2_pr > stg1_pr ? stg2_pr : stg1_pr) *
                            sizeof(uint32_t));
    pz = (uint32_t *)malloc((stg2_pr > stg1_pr ? stg2_pr : stg1_pr) *
                            sizeof(uint32_t));
    if (!dx || !dy || !dz || !de || !px || !py || !pz) {
        goto cleanup;
    }

    {
        const uint32_t *r_sl = batch.dn_r_pool + batch.dn_cur;
        size_t iota;

        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            uint32_t th1 = pow_theta[iota * KG_VANISH_DEG + 0U];
            uint32_t r2 = r_sl[iota];
            dx[iota] = th1;
            dy[iota] = th1;
            px[2U * iota + 0U] = r2;
            py[2U * iota + 0U] = fq_neg(th1);
            px[2U * iota + 1U] = r2;
            py[2U * iota + 1U] = r2;
        }

        if (kg_exec_stage1_with_degcheck(party, &batch, dz, de, dx, dy,
                                         stg1_dn, pz, px, py,
                                         stg1_pr) != MPC_OK) {
            goto cleanup;
        }

        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            uint32_t *tp = pow_theta + iota * KG_VANISH_DEG;
            uint32_t e2 = de[iota];
            uint32_t r2 = px[2U * iota + 0U];
            tp[1] = dz[iota];
            tp[2] = kg_paired_assemble(e2, r2, 0U, py[2U * iota + 0U],
                                       pz[2U * iota + 0U]);
            tp[3] = kg_paired_assemble(e2, r2, e2, r2, pz[2U * iota + 1U]);
        }
    }

    /* Rounds 5-6: Stage 2 tuple powers (theta^5 for eta = 2, or paired
     * theta^5 .. theta^9 for eta = 4). */
    {
        size_t iota;
#if MLDSA_ETA == 2
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            const uint32_t *tp = pow_theta + iota * KG_VANISH_DEG;
            px[iota] = tp[3];
            py[iota] = tp[0];
        }
        if (kg_exec_mul_stage_ex(party, &batch, NULL, NULL, NULL, NULL, 0U,
                                 pz, px, py, stg2_pr, NULL) != MPC_OK) {
            goto cleanup;
        }
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            pow_theta[iota * KG_VANISH_DEG + 4U] = pz[iota];
        }
#else
        const uint32_t *r_sl = batch.dn_r_pool + batch.dn_cur;
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            const uint32_t *tp = pow_theta + iota * KG_VANISH_DEG;
            uint32_t r8 = r_sl[iota];
            dx[iota] = tp[3];
            dy[iota] = tp[3];
            px[4U * iota + 0U] = tp[3];
            py[4U * iota + 0U] = tp[0];
            px[4U * iota + 1U] = tp[3];
            py[4U * iota + 1U] = tp[1];
            px[4U * iota + 2U] = tp[3];
            py[4U * iota + 2U] = tp[2];
            px[4U * iota + 3U] = r8;
            py[4U * iota + 3U] = fq_neg(tp[0]);
        }
        if (kg_exec_mul_stage_ex(party, &batch, dz, de, dx, dy, stg2_dn,
                                 pz, px, py, stg2_pr, NULL) != MPC_OK) {
            goto cleanup;
        }
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            uint32_t *tp = pow_theta + iota * KG_VANISH_DEG;
            uint32_t e8 = de[iota];
            uint32_t r8 = px[4U * iota + 3U];
            tp[4] = pz[4U * iota + 0U];
            tp[5] = pz[4U * iota + 1U];
            tp[6] = pz[4U * iota + 2U];
            tp[7] = dz[iota];
            tp[8] = kg_paired_assemble(e8, r8, 0U, py[4U * iota + 3U],
                                       pz[4U * iota + 3U]);
        }
#endif
    }

    free(dx);
    dx = NULL;
    free(dy);
    dy = NULL;
    free(dz);
    dz = NULL;
    free(de);
    de = NULL;
    free(px);
    px = NULL;
    free(py);
    py = NULL;
    free(pz);
    pz = NULL;

    if (fault != NULL && fault->kind == SIEVE_IMPORT_FAULT_MUL_GATE &&
        fault->delta != 0U && batch.tr.num_gates > 0U) {
        size_t g_idx = fault->coord_index % batch.tr.num_gates;
        batch.tr.z_vec[g_idx] =
            fq_add(batch.tr.z_vec[g_idx], fault->delta % FQ_Q);
    }

    /* Rounds 7-12: 6-round batched verification over F_{q^4}. */
    if (mpc_verify_consume(party, &batch.tr, batch.kappa, &batch.vpool) !=
        MPC_OK) {
        goto cleanup;
    }
    mpc_verify_pool_free(&batch.vpool);

    /* Round 13: re-randomized checked opening of u_iota = s_iota + theta^1
     * (Simultaneously verifies that all dealt key shares have degree <=
     * t).
     */
    u_in = (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
    u_open = (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
    if (!u_in || !u_open) {
        goto cleanup;
    }
    {
        size_t iota;
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            u_in[iota] = fq_add(s_share[iota],
                                pow_theta[iota * KG_VANISH_DEG + 0U]);
        }
    }
    if (mpc_open_rerand(party, u_open, u_in, batch.zero_t_pool,
                        SIEVE_PREP_D) != MPC_OK) {
        goto cleanup;
    }
    free(u_in);
    u_in = NULL;

    /* Round 14: evaluate vanishing polynomial [nu_iota] = V_eta(u -
     * theta), compute [t] = A * [s1] + [s2], open (nu, t) re-randomized in
     * one round, and check nu_iota == 0 for all iota and Power2Round(t) ==
     * t1.
     */
    fin_in =
        (uint32_t *)malloc((SIEVE_PREP_D + SIEVE_W) * sizeof(uint32_t));
    fin_open =
        (uint32_t *)malloc((SIEVE_PREP_D + SIEVE_W) * sizeof(uint32_t));
    if (!fin_in || !fin_open) {
        goto cleanup;
    }

    {
        size_t iota, h, m_rev;
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            uint32_t u = u_open[iota];
            const uint32_t *tp = pow_theta + iota * KG_VANISH_DEG;
            uint32_t nu_sh = 0U;

            for (h = 0U; h <= KG_VANISH_DEG; h++) {
                uint32_t ch = 0U;
                for (m_rev = KG_VANISH_DEG - h + 1U; m_rev > 0U; m_rev--) {
                    size_t m = m_rev - 1U;
                    ch = fq_add(fq_mul(ch, u), shift_tbl[h][m]);
                }
                if (h == 0U) {
                    nu_sh = ch;
                } else {
                    nu_sh = fq_add(nu_sh, fq_mul(ch, tp[h - 1U]));
                }
            }
            fin_in[iota] = nu_sh;
        }
    }
    free(u_open);
    u_open = NULL;
    free(pow_theta);
    pow_theta = NULL;

    memcpy(key_out->s1_share, s_share, SIEVE_Z * sizeof(uint32_t));
    memcpy(key_out->s2_share, s_share + SIEVE_Z,
           SIEVE_W * sizeof(uint32_t));
    if (s_share != NULL) {
        sieve_wipe(s_share, SIEVE_PREP_D * sizeof(uint32_t));
    }
    free(s_share);
    s_share = NULL;

    kg_expand_and_compute_t_share(fin_in + SIEVE_PREP_D, key_out, rho);

    if (mpc_open_rerand(party, fin_open, fin_in,
                        batch.zero_t_pool + SIEVE_PREP_D,
                        SIEVE_PREP_D + SIEVE_W) != MPC_OK) {
        goto cleanup;
    }

    {
        size_t iota;
        uint32_t any_nonzero = 0U;
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            any_nonzero |= fin_open[iota];
        }
        if (any_nonzero != 0U) {
            goto cleanup;
        }
    }

    kg_pack_pk_and_t0_from_t(pk_derived, t0_local, rho,
                             fin_open + SIEVE_PREP_D);
    if (memcmp(pk_derived, pk_claim, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
        goto cleanup;
    }

    if (kg_finalize_party_key(party, key_out, packed_t0_out, pk_derived,
                              t0_local) != MPC_OK) {
        goto cleanup;
    }

    rc = SIEVE_PREP_OK;

cleanup:
    if (rc != SIEVE_PREP_OK && key_out != NULL) {
        sieve_party_key_free(key_out);
    }
    if (s_share != NULL) {
        sieve_wipe(s_share, SIEVE_PREP_D * sizeof(uint32_t));
    }
    free(s_share);
    free(pow_theta);
    free(dx);
    free(dy);
    free(dz);
    free(de);
    free(px);
    free(py);
    free(pz);
    free(u_in);
    free(u_open);
    free(fin_in);
    free(fin_open);
    kg_batch_free(&batch);
    return rc;
}

typedef struct {
    const uint8_t *sid;
    size_t importer_idx;
    const uint8_t *importer_sk;
    const uint8_t *expected_pk;
    sieve_party_key_t *key_out;
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    const sieve_import_fault_t *fault;
} import_sim_arg_t;

static int import_sim_worker(mpc_party_t *party, void *varg)
{
    import_sim_arg_t *a = (import_sim_arg_t *)varg;
    return (sieve_import_party_ex(party, a->sid, a->importer_idx,
                                  a->importer_sk, a->expected_pk,
                                  a->key_out, a->packed_t0,
                                  a->fault) == SIEVE_PREP_OK)
               ? MPC_OK
               : MPC_ABORT;
}

int sieve_import_sim_ex(
    mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
    const uint8_t sid[SIEVE_SID_BYTES], size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *keys_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    const sieve_import_fault_t *fault)
{
    import_sim_arg_t *args = NULL;
    void **arg_ptrs = NULL;
    size_t i;
    int sim_rc;

    if (sim == NULL || parties == NULL || sid == NULL ||
        importer_sk == NULL || keys_out == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || importer_idx >= n) {
        return SIEVE_PREP_ABORT;
    }

    args = (import_sim_arg_t *)calloc(n, sizeof(*args));
    arg_ptrs = (void **)calloc(n, sizeof(void *));
    if (!args || !arg_ptrs) {
        free(args);
        free(arg_ptrs);
        return SIEVE_PREP_ABORT;
    }

    for (i = 0U; i < n; i++) {
        args[i].sid = sid;
        args[i].importer_idx = importer_idx;
        args[i].importer_sk = (i == importer_idx) ? importer_sk : NULL;
        args[i].expected_pk = expected_pk;
        args[i].key_out = &keys_out[i];
        args[i].fault = fault;
        arg_ptrs[i] = &args[i];
    }

    mpc_sim_reset(sim);
    sim_rc =
        mpc_sim_run(sim, parties, n, import_sim_worker, arg_ptrs, NULL);
    if (sim_rc != MPC_OK) {
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys_out[i]);
        }
        free(args);
        free(arg_ptrs);
        return SIEVE_PREP_ABORT;
    }

    for (i = 1U; i < n; i++) {
        if (memcmp(keys_out[i].pk, keys_out[0].pk,
                   MLDSA_CRYPTO_PUBLICKEYBYTES) != 0 ||
            memcmp(keys_out[i].tr, keys_out[0].tr, MLDSA_TRBYTES) != 0 ||
            memcmp(args[i].packed_t0, args[0].packed_t0,
                   MLDSA_SK_T0_BYTES) != 0) {
            for (i = 0U; i < n; i++) {
                sieve_party_key_free(&keys_out[i]);
            }
            free(args);
            free(arg_ptrs);
            return SIEVE_PREP_ABORT;
        }
    }

    if (packed_t0_out != NULL) {
        memcpy(packed_t0_out, args[0].packed_t0, MLDSA_SK_T0_BYTES);
    }

    free(args);
    free(arg_ptrs);
    return SIEVE_PREP_OK;
}

int sieve_kg_local_prepare_dealing(
    mpc_party_t *party, uint8_t pk_claim_out[MLDSA_CRYPTO_PUBLICKEYBYTES],
    uint32_t *all_shares_out,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES])
{
    if (party == NULL || pk_claim_out == NULL || all_shares_out == NULL ||
        importer_sk == NULL) {
        return MPC_ABORT;
    }
    return importer_prepare_dealing(party, pk_claim_out, all_shares_out,
                                    importer_sk, NULL);
}
