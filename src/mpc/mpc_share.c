/*
 * Random, zero, and double sharings via Vandermonde extraction,
 * coordinator mask-pool expansion, checked openings (direct, king,
 * batched, re-randomized), public coin tossing, and batched polynomial
 * degree/zero checks over F_{q^4}.
 */

#include <stdlib.h>
#include <string.h>

#include "mpc/mpc_internal.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

static int init_parity_for_deg(shamir_parity_t *tmp, int *owns_tmp,
                               const shamir_parity_t **par_out,
                               const mpc_party_t *party, size_t deg)
{
    *owns_tmp = 0;
    if (deg == party->t) {
        *par_out = &party->parity_t;
        return 0;
    }
    if (deg == 2U * party->t) {
        *par_out = &party->parity_2t;
        return 0;
    }
    if (shamir_parity_init(tmp, party->parties, party->n, deg) != 0) {
        return -1;
    }
    *owns_tmp = 1;
    *par_out = tmp;
    return 0;
}

int mpc_rand_sharings_deg(mpc_party_t *party, uint32_t *out, size_t count,
                          size_t deg)
{
    size_t n, extract, b_deal, packed_bytes;
    uint32_t *tx_evals = NULL;
    uint32_t *rx_evals = NULL;
    uint32_t *extracted = NULL;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint8_t *tx_wire;
    size_t i, a;
    int rc = MPC_ABORT;

    if (party == NULL || (count > 0U && out == NULL) || deg < party->t ||
        deg >= party->n) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    extract = n - party->t;
    b_deal = (count + extract - 1U) / extract;
    packed_bytes = pack_fq_23_bytes(b_deal);

    tx_evals = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    rx_evals = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    extracted = (uint32_t *)malloc(extract * b_deal * sizeof(uint32_t));
    tx_wire = mpc_party_tx_buf(party, n * packed_bytes);
    if (!tx_evals || !rx_evals || !extracted || !tx_wire) {
        goto cleanup;
    }

    if (deg == n - 1U) {
        mpc_rng_fq_vec(&party->rng, tx_evals, n * b_deal);
    } else {
        uint32_t *coeffs =
            (uint32_t *)malloc((deg + 1U) * b_deal * sizeof(uint32_t));
        const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
        size_t k;
        if (coeffs == NULL) {
            goto cleanup;
        }
        mpc_rng_fq_vec(&party->rng, coeffs, (deg + 1U) * b_deal);
        for (k = 0U; k <= deg; k++) {
            c_ptrs[k] = coeffs + k * b_deal;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(tx_evals + i * b_deal, &party->alpha_pow[i * n],
                           c_ptrs, deg + 1U, b_deal);
        }
        free(coeffs);
    }

    for (i = 0U; i < n; i++) {
        uint8_t *dst = tx_wire + i * packed_bytes;
        if (i != party->self_idx) {
            pack_fq_23(dst, tx_evals + i * b_deal, b_deal);
        }
        send_bufs[i] = dst;
        send_lens[i] = packed_bytes;
    }

    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs, recv_lens) != MPC_OK) {
        goto cleanup;
    }

    memcpy(rx_evals + party->self_idx * b_deal,
           tx_evals + party->self_idx * b_deal, b_deal * sizeof(uint32_t));
    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(rx_evals + i * b_deal, recv_bufs[i],
                             b_deal) != 0) {
                goto cleanup;
            }
        }
        rx_ptrs[i] = rx_evals + i * b_deal;
        if (deg < n - 1U) {
            if (mpc_record_dealing(party, deg, 0, i, rx_ptrs[i], b_deal) !=
                MPC_OK) {
                goto cleanup;
            }
        }
    }

    for (a = 0U; a < extract; a++) {
        fq_vec_lincomb(extracted + a * b_deal, &party->extract_V[a * n],
                       rx_ptrs, n, b_deal);
    }
    memcpy(out, extracted, count * sizeof(uint32_t));
    rc = MPC_OK;

cleanup:
    free(tx_evals);
    free(rx_evals);
    free(extracted);
    return rc;
}

int mpc_rand_sharings_fq4(mpc_party_t *party, fq4_t *out, size_t count)
{
    uint32_t *flat;
    size_t i;

    if (party == NULL || (count > 0U && out == NULL)) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    flat = (uint32_t *)malloc(4U * count * sizeof(uint32_t));
    if (flat == NULL) {
        return MPC_ABORT;
    }
    if (mpc_rand_sharings(party, flat, 4U * count) != MPC_OK) {
        free(flat);
        return MPC_ABORT;
    }
    for (i = 0U; i < count; i++) {
        out[i].c[0] = flat[4U * i + 0U];
        out[i].c[1] = flat[4U * i + 1U];
        out[i].c[2] = flat[4U * i + 2U];
        out[i].c[3] = flat[4U * i + 3U];
    }
    free(flat);
    return MPC_OK;
}

int mpc_zero_sharings_deg(mpc_party_t *party, uint32_t *out, size_t count,
                          size_t deg)
{
    size_t n, extract, b_deal, packed_bytes;
    uint32_t *tx_evals = NULL;
    uint32_t *rx_evals = NULL;
    uint32_t *extracted = NULL;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint8_t *tx_wire;
    size_t i, a;
    int rc = MPC_ABORT;

    if (party == NULL || (count > 0U && out == NULL) || deg < party->t ||
        deg >= party->n) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    extract = n - party->t;
    b_deal = (count + extract - 1U) / extract;
    packed_bytes = pack_fq_23_bytes(b_deal);

    tx_evals = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    rx_evals = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    extracted = (uint32_t *)malloc(extract * b_deal * sizeof(uint32_t));
    tx_wire = mpc_party_tx_buf(party, n * packed_bytes);
    if (!tx_evals || !rx_evals || !extracted || !tx_wire) {
        goto cleanup;
    }

    if (deg == n - 1U) {
        const uint32_t *rest_ptrs[SHAMIR_MAX_PARTIES];
        uint32_t *zeros = (uint32_t *)calloc(b_deal, sizeof(uint32_t));
        uint32_t inv_l0 = party->inv_lambda_all0;
        const uint32_t *row0_ptr;
        if (zeros == NULL) {
            goto cleanup;
        }
        mpc_rng_fq_vec(&party->rng, tx_evals + b_deal, (n - 1U) * b_deal);
        for (i = 1U; i < n; i++) {
            rest_ptrs[i - 1U] = tx_evals + i * b_deal;
        }
        fq_vec_lincomb(tx_evals, &party->lambda_all[1], rest_ptrs, n - 1U,
                       b_deal);
        fq_vec_sub(tx_evals, zeros, tx_evals, b_deal);
        row0_ptr = tx_evals;
        fq_vec_lincomb(tx_evals, &inv_l0, &row0_ptr, 1U, b_deal);
        free(zeros);
    } else {
        uint32_t *coeffs =
            (uint32_t *)malloc(deg * b_deal * sizeof(uint32_t));
        const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES];
        size_t k;
        if (coeffs == NULL) {
            goto cleanup;
        }
        mpc_rng_fq_vec(&party->rng, coeffs, deg * b_deal);
        for (k = 0U; k < deg; k++) {
            c_ptrs[k] = coeffs + k * b_deal;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(tx_evals + i * b_deal,
                           &party->alpha_pow[i * n + 1U], c_ptrs, deg,
                           b_deal);
        }
        free(coeffs);
    }

    for (i = 0U; i < n; i++) {
        uint8_t *dst = tx_wire + i * packed_bytes;
        if (i != party->self_idx) {
            pack_fq_23(dst, tx_evals + i * b_deal, b_deal);
        }
        send_bufs[i] = dst;
        send_lens[i] = packed_bytes;
    }

    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs, recv_lens) != MPC_OK) {
        goto cleanup;
    }

    memcpy(rx_evals + party->self_idx * b_deal,
           tx_evals + party->self_idx * b_deal, b_deal * sizeof(uint32_t));
    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(rx_evals + i * b_deal, recv_bufs[i],
                             b_deal) != 0) {
                goto cleanup;
            }
        }
        rx_ptrs[i] = rx_evals + i * b_deal;
        if (mpc_record_dealing(party, deg, 1, i, rx_ptrs[i], b_deal) !=
            MPC_OK) {
            goto cleanup;
        }
    }

    for (a = 0U; a < extract; a++) {
        fq_vec_lincomb(extracted + a * b_deal, &party->extract_V[a * n],
                       rx_ptrs, n, b_deal);
    }
    memcpy(out, extracted, count * sizeof(uint32_t));
    rc = MPC_OK;

cleanup:
    free(tx_evals);
    free(rx_evals);
    free(extracted);
    return rc;
}

static int deal_double_generic(mpc_party_t *party, uint32_t *out_t,
                               uint32_t *out_hi, size_t count,
                               size_t deg_hi)
{
    size_t n, t, extract, b_deal, pair_elems, packed_bytes;
    uint32_t *coeffs_t = NULL;
    uint32_t *tx_t = NULL;
    uint32_t *tx_hi = NULL;
    uint32_t *rx_t = NULL;
    uint32_t *rx_hi = NULL;
    uint32_t *ext_t = NULL;
    uint32_t *ext_hi = NULL;
    uint32_t *pair_buf = NULL;
    const uint32_t *ct_ptrs[SHAMIR_MAX_PARTIES + 1U];
    const uint32_t *rxt_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *rxhi_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint8_t *tx_wire;
    size_t i, k, a;
    int rc = MPC_ABORT;

    if (party == NULL ||
        (count > 0U && (out_t == NULL || out_hi == NULL)) ||
        deg_hi < party->t || deg_hi >= party->n) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    t = party->t;
    extract = n - t;
    b_deal = (count + extract - 1U) / extract;
    pair_elems = 2U * b_deal;
    packed_bytes = pack_fq_23_bytes(pair_elems);

    coeffs_t = (uint32_t *)malloc((t + 1U) * b_deal * sizeof(uint32_t));
    tx_t = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    tx_hi = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    rx_t = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    rx_hi = (uint32_t *)malloc(n * b_deal * sizeof(uint32_t));
    ext_t = (uint32_t *)malloc(extract * b_deal * sizeof(uint32_t));
    ext_hi = (uint32_t *)malloc(extract * b_deal * sizeof(uint32_t));
    pair_buf = (uint32_t *)malloc(pair_elems * sizeof(uint32_t));
    tx_wire = mpc_party_tx_buf(party, n * packed_bytes);
    if (!coeffs_t || !tx_t || !tx_hi || !rx_t || !rx_hi || !ext_t ||
        !ext_hi || !pair_buf || !tx_wire) {
        goto cleanup;
    }

    mpc_rng_fq_vec(&party->rng, coeffs_t, (t + 1U) * b_deal);
    for (k = 0U; k <= t; k++) {
        ct_ptrs[k] = coeffs_t + k * b_deal;
    }
    for (i = 0U; i < n; i++) {
        fq_vec_lincomb(tx_t + i * b_deal, &party->alpha_pow[i * n],
                       ct_ptrs, t + 1U, b_deal);
    }

    if (deg_hi == n - 1U) {
        const uint32_t *rest_ptrs[SHAMIR_MAX_PARTIES];
        uint32_t inv_l0 = party->inv_lambda_all0;
        const uint32_t *row0_ptr;
        mpc_rng_fq_vec(&party->rng, tx_hi + b_deal, (n - 1U) * b_deal);
        for (i = 1U; i < n; i++) {
            rest_ptrs[i - 1U] = tx_hi + i * b_deal;
        }
        fq_vec_lincomb(tx_hi, &party->lambda_all[1], rest_ptrs, n - 1U,
                       b_deal);
        /* coeffs_t[0 .. b_deal - 1] holds the secret s_b = p_b(0). */
        fq_vec_sub(tx_hi, coeffs_t, tx_hi, b_deal);
        row0_ptr = tx_hi;
        fq_vec_lincomb(tx_hi, &inv_l0, &row0_ptr, 1U, b_deal);
    } else {
        uint32_t *coeffs_hi =
            (uint32_t *)malloc((deg_hi + 1U) * b_deal * sizeof(uint32_t));
        const uint32_t *chi_ptrs[SHAMIR_MAX_PARTIES + 1U];
        if (coeffs_hi == NULL) {
            goto cleanup;
        }
        memcpy(coeffs_hi, coeffs_t, b_deal * sizeof(uint32_t));
        mpc_rng_fq_vec(&party->rng, coeffs_hi + b_deal, deg_hi * b_deal);
        for (k = 0U; k <= deg_hi; k++) {
            chi_ptrs[k] = coeffs_hi + k * b_deal;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(tx_hi + i * b_deal, &party->alpha_pow[i * n],
                           chi_ptrs, deg_hi + 1U, b_deal);
        }
        free(coeffs_hi);
    }

    for (i = 0U; i < n; i++) {
        uint8_t *dst = tx_wire + i * packed_bytes;
        if (i != party->self_idx) {
            memcpy(pair_buf, tx_t + i * b_deal, b_deal * sizeof(uint32_t));
            memcpy(pair_buf + b_deal, tx_hi + i * b_deal,
                   b_deal * sizeof(uint32_t));
            pack_fq_23(dst, pair_buf, pair_elems);
        }
        send_bufs[i] = dst;
        send_lens[i] = packed_bytes;
    }

    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs, recv_lens) != MPC_OK) {
        goto cleanup;
    }

    memcpy(rx_t + party->self_idx * b_deal,
           tx_t + party->self_idx * b_deal, b_deal * sizeof(uint32_t));
    memcpy(rx_hi + party->self_idx * b_deal,
           tx_hi + party->self_idx * b_deal, b_deal * sizeof(uint32_t));

    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(pair_buf, recv_bufs[i], pair_elems) != 0) {
                goto cleanup;
            }
            memcpy(rx_t + i * b_deal, pair_buf, b_deal * sizeof(uint32_t));
            memcpy(rx_hi + i * b_deal, pair_buf + b_deal,
                   b_deal * sizeof(uint32_t));
        }
        rxt_ptrs[i] = rx_t + i * b_deal;
        rxhi_ptrs[i] = rx_hi + i * b_deal;
        if (mpc_record_dealing(party, t, 0, i, rxt_ptrs[i], b_deal) !=
            MPC_OK) {
            goto cleanup;
        }
        if (deg_hi < n - 1U) {
            if (mpc_record_dealing(party, deg_hi, 0, i, rxhi_ptrs[i],
                                   b_deal) != MPC_OK) {
                goto cleanup;
            }
        }
    }

    for (a = 0U; a < extract; a++) {
        fq_vec_lincomb(ext_t + a * b_deal, &party->extract_V[a * n],
                       rxt_ptrs, n, b_deal);
        fq_vec_lincomb(ext_hi + a * b_deal, &party->extract_V[a * n],
                       rxhi_ptrs, n, b_deal);
    }
    memcpy(out_t, ext_t, count * sizeof(uint32_t));
    memcpy(out_hi, ext_hi, count * sizeof(uint32_t));
    rc = MPC_OK;

cleanup:
    free(coeffs_t);
    free(tx_t);
    free(tx_hi);
    free(rx_t);
    free(rx_hi);
    free(ext_t);
    free(ext_hi);
    free(pair_buf);
    return rc;
}

int mpc_double_sharings(mpc_party_t *party, uint32_t *out_t,
                        uint32_t *out_n1, size_t count)
{
    if (party == NULL) {
        return MPC_ABORT;
    }
    return deal_double_generic(party, out_t, out_n1, count, party->n - 1U);
}

int mpc_double_sharings_2t(mpc_party_t *party, uint32_t *out_t,
                           uint32_t *out_2t, size_t count)
{
    if (party == NULL) {
        return MPC_ABORT;
    }
    return deal_double_generic(party, out_t, out_2t, count, 2U * party->t);
}

int mpc_mask_pool_gen(mpc_party_t *party, mpc_mask_pool_t *pool,
                      size_t num_products)
{
    size_t n, t, groups, d_seed;
    uint32_t *seed_r = NULL;
    uint32_t *seed_R = NULL;
    uint32_t *exp_r = NULL;
    uint32_t *exp_R = NULL;
    const uint32_t *sr_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *sR_ptrs[SHAMIR_MAX_PARTIES];
    size_t b, k, g;

    if (party == NULL || pool == NULL) {
        return MPC_ABORT;
    }
    memset(pool, 0, sizeof(*pool));
    if (num_products == 0U) {
        return MPC_OK;
    }

    n = party->n;
    t = party->t;
    groups = (num_products + n - 1U) / n;
    d_seed = t * groups;

    seed_r = (uint32_t *)malloc(d_seed * sizeof(uint32_t));
    seed_R = (uint32_t *)malloc(d_seed * sizeof(uint32_t));
    exp_r = (uint32_t *)malloc(n * groups * sizeof(uint32_t));
    exp_R = (uint32_t *)malloc(n * groups * sizeof(uint32_t));
    pool->r_t = (uint32_t *)malloc(num_products * sizeof(uint32_t));
    pool->R_n1 = (uint32_t *)malloc(num_products * sizeof(uint32_t));

    if (!seed_r || !seed_R || !exp_r || !exp_R || !pool->r_t ||
        !pool->R_n1) {
        free(seed_r);
        free(seed_R);
        free(exp_r);
        free(exp_R);
        mpc_mask_pool_free(pool);
        return MPC_ABORT;
    }

    if (mpc_double_sharings(party, seed_r, seed_R, d_seed) != MPC_OK) {
        sieve_wipe(seed_r, d_seed * sizeof(uint32_t));
        sieve_wipe(seed_R, d_seed * sizeof(uint32_t));
        free(seed_r);
        free(seed_R);
        free(exp_r);
        free(exp_R);
        mpc_mask_pool_free(pool);
        return MPC_ABORT;
    }

    for (b = 0U; b < t; b++) {
        sr_ptrs[b] = seed_r + b * groups;
        sR_ptrs[b] = seed_R + b * groups;
    }
    for (k = 0U; k < n; k++) {
        fq_vec_lincomb(exp_r + k * groups, &party->expand_C[k * t],
                       sr_ptrs, t, groups);
        fq_vec_lincomb(exp_R + k * groups, &party->expand_C[k * t],
                       sR_ptrs, t, groups);
    }

    for (g = 0U; g < num_products; g++) {
        size_t king = g % n;
        size_t grp = g / n;
        pool->r_t[g] = exp_r[king * groups + grp];
        pool->R_n1[g] = exp_R[king * groups + grp];
    }

    pool->capacity = num_products;
    pool->cursor = 0U;

    sieve_wipe(seed_r, d_seed * sizeof(uint32_t));
    sieve_wipe(seed_R, d_seed * sizeof(uint32_t));
    sieve_wipe(exp_r, n * groups * sizeof(uint32_t));
    sieve_wipe(exp_R, n * groups * sizeof(uint32_t));
    free(seed_r);
    free(seed_R);
    free(exp_r);
    free(exp_R);
    return MPC_OK;
}

void mpc_mask_pool_free(mpc_mask_pool_t *pool)
{
    if (pool == NULL) {
        return;
    }
    if (pool->r_t != NULL && pool->capacity > 0U) {
        sieve_wipe(pool->r_t, pool->capacity * sizeof(uint32_t));
    }
    if (pool->R_n1 != NULL && pool->capacity > 0U) {
        sieve_wipe(pool->R_n1, pool->capacity * sizeof(uint32_t));
    }
    free(pool->r_t);
    free(pool->R_n1);
    sieve_wipe(pool, sizeof(*pool));
}

/* -------------------------------------------------------------------------
 */
/* Openings, Coins, and Batched Degree Check */
/* -------------------------------------------------------------------------
 */

static int mpc_open_direct_deg_body(mpc_party_t *party, uint32_t *out,
                                    const uint32_t *shares, size_t count,
                                    size_t deg)
{
    size_t n, packed_bytes;
    uint8_t *tx_buf;
    uint32_t *rx_all = NULL;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    shamir_parity_t tmp_par;
    const shamir_parity_t *par = NULL;
    int owns_tmp = 0;
    size_t i;
    int rc = MPC_ABORT;

    if (party == NULL || (count > 0U && (out == NULL || shares == NULL)) ||
        deg >= party->n) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    packed_bytes = pack_fq_23_bytes(count);
    tx_buf = mpc_party_tx_buf(party, packed_bytes);
    rx_all = (uint32_t *)malloc(n * count * sizeof(uint32_t));
    if (!tx_buf || !rx_all ||
        init_parity_for_deg(&tmp_par, &owns_tmp, &par, party, deg) != 0) {
        goto cleanup;
    }

    pack_fq_23(tx_buf, shares, count);
    if (mpc_round_broadcast(party, tx_buf, packed_bytes, recv_bufs,
                            recv_lens) != MPC_OK) {
        goto cleanup;
    }

    memcpy(rx_all + party->self_idx * count, shares,
           count * sizeof(uint32_t));
    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(rx_all + i * count, recv_bufs[i], count) !=
                    0) {
                goto cleanup;
            }
        }
        rx_ptrs[i] = rx_all + i * count;
    }

    if (shamir_reconstruct_checked(out, par, rx_ptrs, count) != 0) {
        goto cleanup;
    }
    rc = MPC_OK;

cleanup:
    if (owns_tmp) {
        shamir_parity_free(&tmp_par);
    }
    free(rx_all);
    return rc;
}

int mpc_open_direct_deg(mpc_party_t *party, uint32_t *out,
                        const uint32_t *shares, size_t count, size_t deg)
{
    SPROF_XBEGIN(SPROF_X_OPEN, sp_t0);
    int sp_rc = mpc_open_direct_deg_body(party, out, shares, count, deg);
    SPROF_XEND(SPROF_X_OPEN, sp_t0);
    return sp_rc;
}

static int mpc_open_direct_fq4_body(mpc_party_t *party, fq4_t *out,
                                    const fq4_t *shares, size_t count)
{
    uint32_t *in_flat;
    uint32_t *out_flat;
    size_t i;

    if (party == NULL || (count > 0U && (out == NULL || shares == NULL))) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    in_flat = (uint32_t *)malloc(4U * count * sizeof(uint32_t));
    out_flat = (uint32_t *)malloc(4U * count * sizeof(uint32_t));
    if (!in_flat || !out_flat) {
        free(in_flat);
        free(out_flat);
        return MPC_ABORT;
    }

    for (i = 0U; i < count; i++) {
        in_flat[4U * i + 0U] = shares[i].c[0];
        in_flat[4U * i + 1U] = shares[i].c[1];
        in_flat[4U * i + 2U] = shares[i].c[2];
        in_flat[4U * i + 3U] = shares[i].c[3];
    }

    if (mpc_open_direct(party, out_flat, in_flat, 4U * count) != MPC_OK) {
        free(in_flat);
        free(out_flat);
        return MPC_ABORT;
    }

    for (i = 0U; i < count; i++) {
        out[i].c[0] = out_flat[4U * i + 0U];
        out[i].c[1] = out_flat[4U * i + 1U];
        out[i].c[2] = out_flat[4U * i + 2U];
        out[i].c[3] = out_flat[4U * i + 3U];
    }

    free(in_flat);
    free(out_flat);
    return MPC_OK;
}

int mpc_open_direct_fq4(mpc_party_t *party, fq4_t *out,
                        const fq4_t *shares, size_t count)
{
    SPROF_XBEGIN(SPROF_X_OPEN, sp_t0);
    int sp_rc = mpc_open_direct_fq4_body(party, out, shares, count);
    SPROF_XEND(SPROF_X_OPEN, sp_t0);
    return sp_rc;
}

static int mpc_open_rerand_body(mpc_party_t *party, uint32_t *out,
                                const uint32_t *shares,
                                const uint32_t *zero_t_shares,
                                size_t count)
{
    uint32_t *gen_z = NULL;
    uint32_t *masked = NULL;
    const uint32_t *z_src = zero_t_shares;
    int rc;

    if (party == NULL || (count > 0U && (out == NULL || shares == NULL))) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    masked = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (masked == NULL) {
        return MPC_ABORT;
    }

    if (z_src == NULL) {
        gen_z = (uint32_t *)malloc(count * sizeof(uint32_t));
        if (gen_z == NULL ||
            mpc_zero_sharings_t(party, gen_z, count) != MPC_OK) {
            free(gen_z);
            free(masked);
            return MPC_ABORT;
        }
        z_src = gen_z;
    }

    fq_vec_add(masked, shares, z_src, count);
    rc = mpc_open_direct(party, out, masked, count);

    free(gen_z);
    free(masked);
    return rc;
}

int mpc_open_rerand(mpc_party_t *party, uint32_t *out,
                    const uint32_t *shares, const uint32_t *zero_t_shares,
                    size_t count)
{
    SPROF_XBEGIN(SPROF_X_OPEN, sp_t0);
    int sp_rc =
        mpc_open_rerand_body(party, out, shares, zero_t_shares, count);
    SPROF_XEND(SPROF_X_OPEN, sp_t0);
    return sp_rc;
}

static int mpc_open_king_deg_body(mpc_party_t *party, uint32_t *out,
                                  const uint32_t *shares, size_t count,
                                  size_t deg)
{
    size_t n;
    size_t king_cnt[SHAMIR_MAX_PARTIES];
    size_t king_off[SHAMIR_MAX_PARTIES];
    size_t tx_bytes[SHAMIR_MAX_PARTIES];
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint32_t *partitioned = NULL;
    uint32_t *my_king_rx = NULL;
    uint32_t *my_king_clear = NULL;
    uint32_t *king_clear_rx = NULL;
    shamir_parity_t tmp_par;
    const shamir_parity_t *par = NULL;
    int owns_tmp = 0;
    size_t total_tx_bytes = 0U;
    size_t k, idx;
    int rc = MPC_ABORT;

    if (party == NULL || (count > 0U && (out == NULL || shares == NULL)) ||
        deg >= party->n) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    if (init_parity_for_deg(&tmp_par, &owns_tmp, &par, party, deg) != 0) {
        return MPC_ABORT;
    }

    for (k = 0U; k < n; k++) {
        king_cnt[k] = (k < count) ? ((count - 1U - k) / n + 1U) : 0U;
        king_off[k] =
            (k == 0U) ? 0U : (king_off[k - 1U] + king_cnt[k - 1U]);
        tx_bytes[k] = pack_fq_23_bytes(king_cnt[k]);
        total_tx_bytes += tx_bytes[k];
    }

    partitioned = (uint32_t *)malloc(count * sizeof(uint32_t));
    for (idx = 0U; idx < count; idx++) {
        size_t king = idx % n;
        size_t pos = idx / n;
        if (partitioned != NULL) {
            partitioned[king_off[king] + pos] = shares[idx];
        }
    }
    if (partitioned == NULL) {
        goto cleanup;
    }

    /* Round 1: every party sends share subset to each active king. */
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, total_tx_bytes + 1U);
        size_t off = 0U;
        if (tx_wire == NULL) {
            goto cleanup;
        }
        for (k = 0U; k < n; k++) {
            send_mask[k] =
                (king_cnt[k] > 0U && k != party->self_idx) ? 1U : 0U;
            recv_mask[k] =
                (king_cnt[party->self_idx] > 0U && k != party->self_idx)
                    ? 1U
                    : 0U;
            send_bufs[k] = tx_wire + off;
            if (send_mask[k]) {
                pack_fq_23(tx_wire + off, partitioned + king_off[k],
                           king_cnt[k]);
            }
            off += tx_bytes[k];
        }
        if (mpc_round_exchange(party, send_mask, send_bufs, tx_bytes,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    /* King reconstruction with degree-`deg` consistency check. */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        if (my_cnt > 0U) {
            const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
            size_t my_bytes = tx_bytes[party->self_idx];
            my_king_rx = (uint32_t *)malloc(n * my_cnt * sizeof(uint32_t));
            my_king_clear = (uint32_t *)malloc(my_cnt * sizeof(uint32_t));
            if (!my_king_rx || !my_king_clear) {
                goto cleanup;
            }
            memcpy(my_king_rx + party->self_idx * my_cnt,
                   partitioned + king_off[party->self_idx],
                   my_cnt * sizeof(uint32_t));
            for (k = 0U; k < n; k++) {
                if (k != party->self_idx) {
                    if (recv_bufs[k] == NULL || recv_lens[k] != my_bytes ||
                        unpack_fq_23(my_king_rx + k * my_cnt, recv_bufs[k],
                                     my_cnt) != 0) {
                        goto cleanup;
                    }
                }
                ptrs[k] = my_king_rx + k * my_cnt;
            }
            if (shamir_reconstruct_checked(my_king_clear, par, ptrs,
                                           my_cnt) != 0) {
                goto cleanup;
            }
        }
    }

    /* Round 2: active kings broadcast reconstructed scalars to all peers.
     */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        size_t my_bytes = tx_bytes[party->self_idx];
        uint8_t *tx_wire = mpc_party_tx_buf(party, my_bytes + 1U);
        size_t s_lens[SHAMIR_MAX_PARTIES];
        if (tx_wire == NULL) {
            goto cleanup;
        }
        if (my_cnt > 0U) {
            pack_fq_23(tx_wire, my_king_clear, my_cnt);
        }
        for (k = 0U; k < n; k++) {
            send_mask[k] = (my_cnt > 0U && k != party->self_idx) ? 1U : 0U;
            recv_mask[k] =
                (king_cnt[k] > 0U && k != party->self_idx) ? 1U : 0U;
            send_bufs[k] = tx_wire;
            s_lens[k] = my_bytes;
        }
        if (mpc_round_exchange(party, send_mask, send_bufs, s_lens,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    king_clear_rx = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (king_clear_rx == NULL) {
        goto cleanup;
    }
    for (k = 0U; k < n; k++) {
        size_t kc = king_cnt[k];
        if (kc == 0U) {
            continue;
        }
        if (k == party->self_idx) {
            memcpy(king_clear_rx + king_off[k], my_king_clear,
                   kc * sizeof(uint32_t));
        } else {
            if (recv_bufs[k] == NULL || recv_lens[k] != tx_bytes[k] ||
                unpack_fq_23(king_clear_rx + king_off[k], recv_bufs[k],
                             kc) != 0) {
                goto cleanup;
            }
        }
    }

    for (idx = 0U; idx < count; idx++) {
        out[idx] = king_clear_rx[king_off[idx % n] + (idx / n)];
    }
    rc = MPC_OK;

cleanup:
    if (owns_tmp) {
        shamir_parity_free(&tmp_par);
    }
    free(partitioned);
    free(my_king_rx);
    free(my_king_clear);
    free(king_clear_rx);
    return rc;
}

int mpc_open_king_deg(mpc_party_t *party, uint32_t *out,
                      const uint32_t *shares, size_t count, size_t deg)
{
    SPROF_XBEGIN(SPROF_X_OPEN, sp_t0);
    int sp_rc = mpc_open_king_deg_body(party, out, shares, count, deg);
    SPROF_XEND(SPROF_X_OPEN, sp_t0);
    return sp_rc;
}

static int mpc_open_batch_body(mpc_party_t *party, uint32_t *out,
                               const uint32_t *shares, size_t count,
                               int rerand, const uint32_t *zero_t_shares)
{
    size_t n, t, k_t1, b_op, packed_bytes;
    uint32_t *gen_z = NULL;
    uint32_t *blocks = NULL;
    uint32_t *tx_r1 = NULL;
    uint32_t *rx_r1 = NULL;
    uint32_t *my_v = NULL;
    uint32_t *rx_r2 = NULL;
    uint32_t *coeffs_out = NULL;
    const uint32_t *blk_ptrs[SHAMIR_MAX_PARTIES + 1U];
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    size_t i, j, b;
    int rc = MPC_ABORT;

    if (party == NULL || (count > 0U && (out == NULL || shares == NULL))) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    t = party->t;
    k_t1 = t + 1U;
    b_op = (count + k_t1 - 1U) / k_t1;
    packed_bytes = pack_fq_23_bytes(b_op);

    blocks = (uint32_t *)calloc(k_t1 * b_op, sizeof(uint32_t));
    tx_r1 = (uint32_t *)malloc(n * b_op * sizeof(uint32_t));
    rx_r1 = (uint32_t *)malloc(n * b_op * sizeof(uint32_t));
    my_v = (uint32_t *)malloc(b_op * sizeof(uint32_t));
    rx_r2 = (uint32_t *)malloc(n * b_op * sizeof(uint32_t));
    coeffs_out = (uint32_t *)malloc(k_t1 * b_op * sizeof(uint32_t));
    if (!blocks || !tx_r1 || !rx_r1 || !my_v || !rx_r2 || !coeffs_out) {
        goto cleanup;
    }

    if (rerand && zero_t_shares == NULL) {
        gen_z = (uint32_t *)malloc(count * sizeof(uint32_t));
        if (gen_z == NULL ||
            mpc_zero_sharings_t(party, gen_z, count) != MPC_OK) {
            goto cleanup;
        }
        zero_t_shares = gen_z;
    }

    for (i = 0U; i < count; i++) {
        uint32_t val =
            rerand ? fq_add(shares[i], zero_t_shares[i]) : shares[i];
        size_t blk = i / k_t1;
        size_t slot = i % k_t1;
        blocks[slot * b_op + blk] = val;
    }
    for (j = 0U; j < k_t1; j++) {
        blk_ptrs[j] = blocks + j * b_op;
    }

    /* Round 1: send compressed evaluation sum_{j=0..t} alpha_k^j x_{b,j}.
     */
    for (i = 0U; i < n; i++) {
        fq_vec_lincomb(tx_r1 + i * b_op, &party->alpha_pow[i * n],
                       blk_ptrs, k_t1, b_op);
    }
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, n * packed_bytes);
        if (tx_wire == NULL) {
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            uint8_t *dst = tx_wire + i * packed_bytes;
            if (i != party->self_idx) {
                pack_fq_23(dst, tx_r1 + i * b_op, b_op);
            }
            send_bufs[i] = dst;
            send_lens[i] = packed_bytes;
        }
        if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                               recv_bufs, recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    memcpy(rx_r1 + party->self_idx * b_op, tx_r1 + party->self_idx * b_op,
           b_op * sizeof(uint32_t));
    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(rx_r1 + i * b_op, recv_bufs[i], b_op) != 0) {
                goto cleanup;
            }
        }
        rx_ptrs[i] = rx_r1 + i * b_op;
    }

    if (shamir_reconstruct_checked(my_v, &party->parity_t, rx_ptrs,
                                   b_op) != 0) {
        goto cleanup;
    }

    /* Round 2: broadcast reconstructed evaluations X_b(alpha_self). */
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, packed_bytes);
        if (tx_wire == NULL) {
            goto cleanup;
        }
        pack_fq_23(tx_wire, my_v, b_op);
        if (mpc_round_broadcast(party, tx_wire, packed_bytes, recv_bufs,
                                recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    memcpy(rx_r2 + party->self_idx * b_op, my_v, b_op * sizeof(uint32_t));
    for (i = 0U; i < n; i++) {
        if (i != party->self_idx) {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(rx_r2 + i * b_op, recv_bufs[i], b_op) != 0) {
                goto cleanup;
            }
        }
        rx_ptrs[i] = rx_r2 + i * b_op;
    }

    if (!shamir_check_consistent(&party->parity_t, rx_ptrs, b_op)) {
        goto cleanup;
    }

    for (j = 0U; j < k_t1; j++) {
        fq_vec_lincomb(coeffs_out + j * b_op,
                       &party->inv_vand_t1[j * k_t1], rx_ptrs, k_t1, b_op);
    }
    for (i = 0U; i < count; i++) {
        b = i / k_t1;
        j = i % k_t1;
        out[i] = coeffs_out[j * b_op + b];
    }
    rc = MPC_OK;

cleanup:
    free(gen_z);
    free(blocks);
    free(tx_r1);
    free(rx_r1);
    free(my_v);
    free(rx_r2);
    free(coeffs_out);
    return rc;
}

int mpc_open_batch(mpc_party_t *party, uint32_t *out,
                   const uint32_t *shares, size_t count, int rerand,
                   const uint32_t *zero_t_shares)
{
    SPROF_XBEGIN(SPROF_X_OPEN, sp_t0);
    int sp_rc = mpc_open_batch_body(party, out, shares, count, rerand,
                                    zero_t_shares);
    SPROF_XEND(SPROF_X_OPEN, sp_t0);
    return sp_rc;
}

int mpc_coin_fq(mpc_party_t *party, uint32_t *coins_out,
                const uint32_t *rand_shares, size_t count)
{
    uint32_t *gen = NULL;
    const uint32_t *src = rand_shares;
    int rc;

    if (party == NULL || (count > 0U && coins_out == NULL)) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    if (src == NULL) {
        int saved_rec = party->record_dealings;
        gen = (uint32_t *)malloc(count * sizeof(uint32_t));
        if (gen == NULL) {
            return MPC_ABORT;
        }
        party->record_dealings = 0;
        rc = mpc_rand_sharings(party, gen, count);
        party->record_dealings = saved_rec;
        if (rc != MPC_OK) {
            free(gen);
            return MPC_ABORT;
        }
        src = gen;
    }

    rc = mpc_open_direct(party, coins_out, src, count);
    free(gen);
    return rc;
}

int mpc_coin_fq4(mpc_party_t *party, fq4_t *coins_out,
                 const fq4_t *rand_shares, size_t count)
{
    fq4_t *gen = NULL;
    const fq4_t *src = rand_shares;
    int rc;

    if (party == NULL || (count > 0U && coins_out == NULL)) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    if (src == NULL) {
        int saved_rec = party->record_dealings;
        gen = (fq4_t *)malloc(count * sizeof(fq4_t));
        if (gen == NULL) {
            return MPC_ABORT;
        }
        party->record_dealings = 0;
        rc = mpc_rand_sharings_fq4(party, gen, count);
        party->record_dealings = saved_rec;
        if (rc != MPC_OK) {
            free(gen);
            return MPC_ABORT;
        }
        src = gen;
    }

    rc = mpc_open_direct_fq4(party, coins_out, src, count);
    free(gen);
    return rc;
}

/*
 * Deal `num_reps` independent mask polynomials mu_{self, u}(Y) in
 * K[Y]_{<= deg} (with mu_{self, u}(0) == 0 if `is_zero`, else uniform in
 * K) to all peers in 1 round, returning the `num_reps * n` evaluations
 * `masks_out[u * n + d] = mu_{d, u}(alpha_self)` received from each dealer
 * `d = 0..n-1` for `u = 0..num_reps-1`.
 */
static int deal_fq4_class_masks(mpc_party_t *party, fq4_t *masks_out,
                                size_t num_reps, size_t deg, int is_zero)
{
    size_t n = party->n;
    size_t elems_per_peer = 4U * num_reps;
    size_t packed_bytes = pack_fq_23_bytes(elems_per_peer);
    uint32_t *tx_evals = NULL;
    uint32_t *tmp_unpack = NULL;
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint8_t *tx_wire = mpc_party_tx_buf(party, n * packed_bytes + 1U);
    size_t rep, i, c, k;
    int rc = MPC_ABORT;

    tx_evals = (uint32_t *)malloc(n * elems_per_peer * sizeof(uint32_t));
    tmp_unpack =
        (uint32_t *)malloc((elems_per_peer + 1U) * sizeof(uint32_t));
    if (!tx_wire || !tx_evals || !tmp_unpack) {
        goto cleanup;
    }

    for (rep = 0U; rep < num_reps; rep++) {
        if (deg == n - 1U) {
            for (c = 0U; c < 4U; c++) {
                uint32_t vals[SHAMIR_MAX_PARTIES];
                if (is_zero) {
                    uint32_t acc = 0U;
                    mpc_rng_fq_vec(&party->rng, &vals[1], n - 1U);
                    for (i = 1U; i < n; i++) {
                        acc = fq_add(
                            acc, fq_mul(party->lambda_all[i], vals[i]));
                    }
                    vals[0] = fq_mul(fq_neg(acc), party->inv_lambda_all0);
                } else {
                    mpc_rng_fq_vec(&party->rng, vals, n);
                }
                for (i = 0U; i < n; i++) {
                    tx_evals[i * elems_per_peer + 4U * rep + c] = vals[i];
                }
            }
        } else {
            uint32_t poly[4][SHAMIR_MAX_PARTIES + 1U];
            for (c = 0U; c < 4U; c++) {
                poly[c][0] = is_zero ? 0U : mpc_rng_fq(&party->rng);
                mpc_rng_fq_vec(&party->rng, &poly[c][1], deg);
            }
            for (i = 0U; i < n; i++) {
                uint32_t x = (uint32_t)party->parties[i];
                for (c = 0U; c < 4U; c++) {
                    uint32_t acc = poly[c][deg];
                    for (k = deg; k > 0U; k--) {
                        acc = fq_add(fq_mul(acc, x), poly[c][k - 1U]);
                    }
                    tx_evals[i * elems_per_peer + 4U * rep + c] = acc;
                }
            }
        }
    }

    for (i = 0U; i < n; i++) {
        uint8_t *dst = tx_wire + i * packed_bytes;
        if (i != party->self_idx) {
            pack_fq_23(dst, tx_evals + i * elems_per_peer, elems_per_peer);
        }
        send_bufs[i] = dst;
        send_lens[i] = packed_bytes;
    }

    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs, recv_lens) != MPC_OK) {
        goto cleanup;
    }

    for (i = 0U; i < n; i++) {
        const uint32_t *src;
        if (i == party->self_idx) {
            src = tx_evals + i * elems_per_peer;
        } else {
            if (recv_bufs[i] == NULL || recv_lens[i] != packed_bytes ||
                unpack_fq_23(tmp_unpack, recv_bufs[i], elems_per_peer) !=
                    0) {
                goto cleanup;
            }
            src = tmp_unpack;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            masks_out[rep * n + i].c[0] = src[4U * rep + 0U];
            masks_out[rep * n + i].c[1] = src[4U * rep + 1U];
            masks_out[rep * n + i].c[2] = src[4U * rep + 2U];
            masks_out[rep * n + i].c[3] = src[4U * rep + 3U];
        }
    }
    rc = MPC_OK;

cleanup:
    free(tx_evals);
    free(tmp_unpack);
    return rc;
}

int mpc_degree_check_class(mpc_party_t *party,
                           const uint32_t *const *dealt_shares,
                           const size_t *counts, size_t deg, int is_zero)
{
    size_t n, num_reps;
    size_t max_cnt = 0U;
    fq4_t *masks = NULL;
    fq4_t *gammas = NULL;
    uint32_t *gpow[4] = {NULL, NULL, NULL, NULL};
    const uint32_t *gpow_const[4];
    uint32_t *my_flat = NULL;
    uint32_t *rx_all = NULL;
    uint32_t *const_terms = NULL;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    shamir_parity_t tmp_par;
    const shamir_parity_t *par = NULL;
    int owns_tmp = 0;
    size_t rep_elems, total_elems, packed_bytes;
    uint64_t fail_mask = 0ULL;
    size_t rep, d, s, b;
    int rc = MPC_ABORT;

    if (party == NULL || dealt_shares == NULL || counts == NULL ||
        deg >= party->n) {
        return MPC_ABORT;
    }
    party->last_degcheck_fail_mask = 0ULL;
    n = party->n;
    num_reps = mpc_party_get_verify_reps(party);
    for (d = 0U; d < n; d++) {
        if (counts[d] > max_cnt) {
            max_cnt = counts[d];
        }
    }
    if (max_cnt == 0U) {
        return MPC_OK;
    }

    masks = (fq4_t *)malloc(num_reps * n * sizeof(fq4_t));
    gammas = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
    if (!masks || !gammas) {
        goto cleanup;
    }

    if (deal_fq4_class_masks(party, masks, num_reps, deg, is_zero) !=
        MPC_OK) {
        goto cleanup;
    }
    if (mpc_coin_fq4(party, gammas, NULL, num_reps) != MPC_OK) {
        goto cleanup;
    }

    for (b = 0U; b < 4U; b++) {
        gpow[b] = (uint32_t *)malloc(max_cnt * sizeof(uint32_t));
    }
    rep_elems = 4U * n;
    total_elems = num_reps * rep_elems;
    packed_bytes = pack_fq_23_bytes(total_elems);
    my_flat = (uint32_t *)malloc(total_elems * sizeof(uint32_t));
    rx_all = (uint32_t *)malloc(n * total_elems * sizeof(uint32_t));

    if (!gpow[0] || !gpow[1] || !gpow[2] || !gpow[3] || !my_flat ||
        !rx_all) {
        goto cleanup;
    }

    gpow_const[0] = gpow[0];
    gpow_const[1] = gpow[1];
    gpow_const[2] = gpow[2];
    gpow_const[3] = gpow[3];

    for (rep = 0U; rep < num_reps; rep++) {
        fq4_t gamma = gammas[rep];
        fq4_t cur = gamma;
        uint32_t *rep_dst = my_flat + rep * rep_elems;

        for (s = 0U; s < max_cnt; s++) {
            gpow[0][s] = cur.c[0];
            gpow[1][s] = cur.c[1];
            gpow[2][s] = cur.c[2];
            gpow[3][s] = cur.c[3];
            cur = fq4_mul(cur, gamma);
        }

        for (d = 0U; d < n; d++) {
            fq4_t comb = masks[rep * n + d];
            if (counts[d] > 0U) {
                fq4_t dot =
                    fq4_soa_dot_fq(gpow_const, dealt_shares[d], counts[d]);
                comb = fq4_add(comb, dot);
            }
            rep_dst[4U * d + 0U] = comb.c[0];
            rep_dst[4U * d + 1U] = comb.c[1];
            rep_dst[4U * d + 2U] = comb.c[2];
            rep_dst[4U * d + 3U] = comb.c[3];
        }
    }

    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, packed_bytes);
        if (tx_wire == NULL) {
            goto cleanup;
        }
        pack_fq_23(tx_wire, my_flat, total_elems);
        if (mpc_round_broadcast(party, tx_wire, packed_bytes, recv_bufs,
                                recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    memcpy(rx_all + party->self_idx * total_elems, my_flat,
           total_elems * sizeof(uint32_t));
    for (d = 0U; d < n; d++) {
        if (d != party->self_idx) {
            if (recv_bufs[d] == NULL || recv_lens[d] != packed_bytes ||
                unpack_fq_23(rx_all + d * total_elems, recv_bufs[d],
                             total_elems) != 0) {
                goto cleanup;
            }
        }
    }

    if (deg < n - 1U) {
        if (init_parity_for_deg(&tmp_par, &owns_tmp, &par, party, deg) !=
            0) {
            goto cleanup;
        }
    }
    if (is_zero) {
        const_terms = (uint32_t *)malloc(rep_elems * sizeof(uint32_t));
        if (const_terms == NULL) {
            goto cleanup;
        }
    }

    for (rep = 0U; rep < num_reps; rep++) {
        int rep_bad = 0;
        for (d = 0U; d < n; d++) {
            rx_ptrs[d] = rx_all + d * total_elems + rep * rep_elems;
        }
        if (deg < n - 1U &&
            !shamir_check_consistent(par, rx_ptrs, rep_elems)) {
            rep_bad = 1;
        }
        if (is_zero) {
            uint32_t bad_or = 0U;
            if (deg < n - 1U) {
                fq_vec_lincomb(const_terms, par->lambda_zero, rx_ptrs,
                               deg + 1U, rep_elems);
            } else {
                fq_vec_lincomb(const_terms, party->lambda_all, rx_ptrs, n,
                               rep_elems);
            }
            for (s = 0U; s < rep_elems; s++) {
                bad_or |= const_terms[s];
            }
            if (bad_or != 0U) {
                rep_bad = 1;
            }
        }
        if (rep_bad) {
            size_t bit = (rep < 63U) ? rep : 63U;
            fail_mask |= (1ULL << bit);
        }
    }

    party->last_degcheck_fail_mask = fail_mask;
    if (fail_mask != 0ULL) {
        goto cleanup;
    }

    rc = MPC_OK;

cleanup:
    if (owns_tmp) {
        shamir_parity_free(&tmp_par);
    }
    for (b = 0U; b < 4U; b++) {
        free(gpow[b]);
    }
    free(const_terms);
    free(masks);
    free(gammas);
    free(my_flat);
    free(rx_all);
    return rc;
}

int mpc_degree_check_recorded(mpc_party_t *party)
{
    size_t c;
    if (party == NULL) {
        return MPC_ABORT;
    }
    party->last_degcheck_fail_mask = 0ULL;
    for (c = 0U; c < MPC_MAX_DEG_CLASSES; c++) {
        mpc_degcheck_buf_t *dc = &party->deg_classes[c];
        const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
        size_t d;
        if (!dc->active) {
            continue;
        }
        for (d = 0U; d < party->n; d++) {
            ptrs[d] = dc->shares[d];
        }
        if (mpc_degree_check_class(party, ptrs, dc->count_per_dealer,
                                   dc->degree,
                                   dc->is_zero_const) != MPC_OK) {
            mpc_party_clear_dealings(party);
            return MPC_ABORT;
        }
    }
    mpc_party_clear_dealings(party);
    return MPC_OK;
}
