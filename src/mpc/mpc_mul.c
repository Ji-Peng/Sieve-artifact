/*
 * King-coordinated ATLAS and Damgard-Nielsen multiplication,
 * arbitrary-length inner products, transcript recording, and Goyal-Song
 * batched verification with coset-NTT dimension reduction over F_{q^4} =
 * F_q[X] / (X^4 - 5).
 */

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "mpc/mpc_internal.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

/* -------------------------------------------------------------------------
 */
/* Transcript Management */
/* -------------------------------------------------------------------------
 */

#if defined(SIEVE_FORCE_VERIFY_LEGACY) && SIEVE_FORCE_VERIFY_LEGACY
#    define MPC_DEFAULT_VERIFY_LEGACY 1
#else
#    define MPC_DEFAULT_VERIFY_LEGACY 0
#endif

static int g_verify_legacy_override = -1;

int mpc_get_verify_legacy(void)
{
    int v = g_verify_legacy_override;
    if (v >= 0) {
        return v;
    }
    {
        const char *env = getenv("SIEVE_VERIFY_LEGACY");
        if (env != NULL && env[0] != '\0' && env[0] != '0') {
            return 1;
        }
    }
    return MPC_DEFAULT_VERIFY_LEGACY;
}

void mpc_set_verify_legacy(int enable)
{
    g_verify_legacy_override = (enable != 0) ? 1 : 0;
}

int mpc_transcript_init(mpc_transcript_t *tr, size_t n,
                        size_t reserve_gates, size_t reserve_vec_len)
{
    if (tr == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return MPC_ABORT;
    }
    memset(tr, 0, sizeof(*tr));
    tr->n = n;

    if (reserve_gates == 0U) {
        reserve_gates = 64U;
    }
    if (reserve_vec_len < reserve_gates) {
        reserve_vec_len = reserve_gates;
    }

    tr->gate_cap = reserve_gates;
    tr->vec_cap = reserve_vec_len;
    tr->gate_offsets = NULL;
    tr->x_vec = (uint32_t *)malloc(tr->vec_cap * sizeof(uint32_t));
    tr->y_vec = (uint32_t *)malloc(tr->vec_cap * sizeof(uint32_t));
    tr->z_vec = (uint32_t *)malloc(tr->gate_cap * sizeof(uint32_t));

    if (!tr->x_vec || !tr->y_vec || !tr->z_vec) {
        mpc_transcript_free(tr);
        return MPC_ABORT;
    }
    return MPC_OK;
}

int mpc_transcript_init_tiled(mpc_transcript_t *tr, size_t n,
                              size_t reserve_gates, size_t reserve_vec_len,
                              size_t kappa)
{
    size_t eff_k = (kappa == 0U) ? MPC_DEFAULT_KAPPA : kappa;
    size_t m_next, tile_cnt, tiled_cap;

    if (mpc_get_verify_legacy() || !mpc_is_ntt_kappa(eff_k) ||
        reserve_vec_len <= eff_k) {
        return mpc_transcript_init(tr, n, reserve_gates, reserve_vec_len);
    }
    if (tr == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return MPC_ABORT;
    }
    memset(tr, 0, sizeof(*tr));
    tr->n = n;
    if (reserve_gates == 0U) {
        reserve_gates = 64U;
    }
    m_next = (reserve_vec_len + eff_k - 1U) / eff_k;
    tile_cnt = (m_next + FQ_NTT_TILE_W - 1U) / FQ_NTT_TILE_W;
    tiled_cap = tile_cnt * eff_k * FQ_NTT_TILE_W;

    tr->gate_cap = reserve_gates;
    tr->vec_cap = tiled_cap;
    tr->tile_kappa = eff_k;
    tr->tile_m_next = m_next;
    tr->tile_count = tile_cnt;
    tr->tile_expected_len = eff_k * m_next;
    tr->gate_offsets = NULL;
    tr->x_vec = (uint32_t *)calloc(tiled_cap, sizeof(uint32_t));
    tr->y_vec = (uint32_t *)calloc(tiled_cap, sizeof(uint32_t));
    tr->z_vec = (uint32_t *)malloc(tr->gate_cap * sizeof(uint32_t));

    if (!tr->x_vec || !tr->y_vec || !tr->z_vec) {
        mpc_transcript_free(tr);
        return MPC_ABORT;
    }
    return MPC_OK;
}

static void tr_write_tiled_row(mpc_transcript_t *tr, size_t u,
                               size_t c_off, const uint32_t *x,
                               const uint32_t *y, size_t len)
{
    size_t tk = tr->tile_kappa;
    size_t pos = 0U;

    if (len == 0U) {
        return;
    }
    if ((c_off & (FQ_NTT_TILE_W - 1U)) != 0U) {
        size_t t_idx = c_off / FQ_NTT_TILE_W;
        size_t lane0 = c_off & (FQ_NTT_TILE_W - 1U);
        size_t head = FQ_NTT_TILE_W - lane0;
        size_t dst_off = (t_idx * tk + u) * FQ_NTT_TILE_W + lane0;
        if (head > len) {
            head = len;
        }
        memcpy(tr->x_vec + dst_off, x, head * sizeof(uint32_t));
        memcpy(tr->y_vec + dst_off, y, head * sizeof(uint32_t));
        c_off += head;
        pos += head;
    }
    while (pos + FQ_NTT_TILE_W <= len) {
        size_t t_idx = c_off / FQ_NTT_TILE_W;
        size_t dst_off = (t_idx * tk + u) * FQ_NTT_TILE_W;
        memcpy(tr->x_vec + dst_off, x + pos,
               FQ_NTT_TILE_W * sizeof(uint32_t));
        memcpy(tr->y_vec + dst_off, y + pos,
               FQ_NTT_TILE_W * sizeof(uint32_t));
        c_off += FQ_NTT_TILE_W;
        pos += FQ_NTT_TILE_W;
    }
    if (pos < len) {
        size_t rem = len - pos;
        size_t t_idx = c_off / FQ_NTT_TILE_W;
        size_t dst_off = (t_idx * tk + u) * FQ_NTT_TILE_W;
        memcpy(tr->x_vec + dst_off, x + pos, rem * sizeof(uint32_t));
        memcpy(tr->y_vec + dst_off, y + pos, rem * sizeof(uint32_t));
    }
}

static void tr_write_tiled(mpc_transcript_t *tr, size_t start_idx,
                           const uint32_t *x, const uint32_t *y,
                           size_t count)
{
    size_t mn = tr->tile_m_next;
    size_t tk = tr->tile_kappa;

    if (count == 0U) {
        return;
    }
    if ((start_idx % mn) != 0U) {
        size_t u = start_idx / mn;
        size_t c = start_idx % mn;
        size_t chunk = (mn - c < count) ? (mn - c) : count;
        tr_write_tiled_row(tr, u, c, x, y, chunk);
        start_idx += chunk;
        x += chunk;
        y += chunk;
        count -= chunk;
    }
    if (count >= mn) {
        size_t u0 = start_idx / mn;
        size_t full_rows = count / mn;
        size_t t0, t_idx, r_idx;
        for (t0 = 0U; t0 < tr->tile_count; t0 += 128U) {
            size_t t_end = t0 + 128U;
            if (t_end > tr->tile_count) {
                t_end = tr->tile_count;
            }
            for (r_idx = 0U; r_idx < full_rows; r_idx++) {
                size_t u = u0 + r_idx;
                const uint32_t *xr = x + r_idx * mn;
                const uint32_t *yr = y + r_idx * mn;
                for (t_idx = t0; t_idx < t_end; t_idx++) {
                    size_t c0 = t_idx * FQ_NTT_TILE_W;
                    size_t w = (mn - c0 < FQ_NTT_TILE_W) ? (mn - c0)
                                                         : FQ_NTT_TILE_W;
                    size_t dst_off = (t_idx * tk + u) * FQ_NTT_TILE_W;
                    memcpy(tr->x_vec + dst_off, xr + c0,
                           w * sizeof(uint32_t));
                    memcpy(tr->y_vec + dst_off, yr + c0,
                           w * sizeof(uint32_t));
                }
            }
        }
        start_idx += full_rows * mn;
        x += full_rows * mn;
        y += full_rows * mn;
        count -= full_rows * mn;
    }
    if (count > 0U) {
        tr_write_tiled_row(tr, start_idx / mn, 0U, x, y, count);
    }
}

static void tr_untile_copy(uint32_t *dst_x, uint32_t *dst_y,
                           const mpc_transcript_t *tr)
{
    size_t tk = tr->tile_kappa;
    size_t mn = tr->tile_m_next;
    size_t total = tr->total_vec_len;
    size_t t_idx, u;

    if (total == 0U) {
        return;
    }
    for (t_idx = 0U; t_idx < tr->tile_count; t_idx++) {
        size_t c0 = t_idx * FQ_NTT_TILE_W;
        size_t w = (mn - c0 < FQ_NTT_TILE_W) ? (mn - c0) : FQ_NTT_TILE_W;
        for (u = 0U; u < tk; u++) {
            size_t idx0 = u * mn + c0;
            size_t wy;
            size_t src_off;
            if (idx0 >= total) {
                break;
            }
            wy = (total - idx0 < w) ? (total - idx0) : w;
            src_off = (t_idx * tk + u) * FQ_NTT_TILE_W;
            memcpy(dst_x + idx0, tr->x_vec + src_off,
                   wy * sizeof(uint32_t));
            memcpy(dst_y + idx0, tr->y_vec + src_off,
                   wy * sizeof(uint32_t));
        }
    }
}

static int tr_untile_in_place(mpc_transcript_t *tr)
{
    size_t ncap = (tr->total_vec_len < 64U) ? 64U : tr->total_vec_len;
    uint32_t *nx;
    uint32_t *ny;

    if (tr->tile_kappa == 0U) {
        return MPC_OK;
    }
    nx = (uint32_t *)malloc(ncap * sizeof(uint32_t));
    ny = (uint32_t *)malloc(ncap * sizeof(uint32_t));
    if (!nx || !ny) {
        free(nx);
        free(ny);
        return MPC_ABORT;
    }
    tr_untile_copy(nx, ny, tr);
    free(tr->x_vec);
    free(tr->y_vec);
    tr->x_vec = nx;
    tr->y_vec = ny;
    tr->vec_cap = ncap;
    tr->tile_kappa = 0U;
    tr->tile_m_next = 0U;
    tr->tile_count = 0U;
    tr->tile_expected_len = 0U;
    return MPC_OK;
}

static void wipe_free_u32(uint32_t **ptr, size_t elems)
{
    if (*ptr != NULL) {
        if (elems > 0U) {
            sieve_wipe(*ptr, elems * sizeof(uint32_t));
        }
        free(*ptr);
        *ptr = NULL;
    }
}

void mpc_transcript_free(mpc_transcript_t *tr)
{
    size_t k;
    if (tr == NULL) {
        return;
    }
    free(tr->gate_offsets);
    wipe_free_u32(&tr->x_vec, tr->vec_cap);
    wipe_free_u32(&tr->y_vec, tr->vec_cap);
    wipe_free_u32(&tr->z_vec, tr->gate_cap);
    free(tr->dn_scalars);
    for (k = 0U; k < SHAMIR_MAX_PARTIES; k++) {
        wipe_free_u32(&tr->king_shares[k], tr->king_caps[k]);
    }
    sieve_wipe(tr, sizeof(*tr));
}

void mpc_transcript_reset(mpc_transcript_t *tr)
{
    size_t k;
    if (tr == NULL) {
        return;
    }
    if (tr->tile_kappa != 0U && tr->total_vec_len > 0U) {
        memset(tr->x_vec, 0, tr->vec_cap * sizeof(uint32_t));
        memset(tr->y_vec, 0, tr->vec_cap * sizeof(uint32_t));
    }
    tr->num_gates = 0U;
    tr->total_vec_len = 0U;
    free(tr->gate_offsets);
    tr->gate_offsets = NULL;
    tr->num_dn_scalars = 0U;
    for (k = 0U; k < SHAMIR_MAX_PARTIES; k++) {
        tr->king_counts[k] = 0U;
    }
}

static int tr_ensure_offsets(mpc_transcript_t *tr)
{
    size_t i;
    if (tr->gate_offsets != NULL) {
        return MPC_OK;
    }
    tr->gate_offsets =
        (size_t *)malloc((tr->gate_cap + 1U) * sizeof(size_t));
    if (tr->gate_offsets == NULL) {
        return MPC_ABORT;
    }
    for (i = 0U; i <= tr->num_gates; i++) {
        tr->gate_offsets[i] = i;
    }
    return MPC_OK;
}

static int tr_ensure_gates(mpc_transcript_t *tr, size_t add_gates,
                           size_t add_vec)
{
    if (tr->num_gates + add_gates > tr->gate_cap) {
        size_t nc = (tr->gate_cap == 0U) ? 64U : tr->gate_cap * 2U;
        uint32_t *nz;
        if (nc < tr->num_gates + add_gates) {
            nc = tr->num_gates + add_gates;
        }
        if (tr->gate_offsets != NULL) {
            size_t *no = (size_t *)realloc(tr->gate_offsets,
                                           (nc + 1U) * sizeof(size_t));
            if (no == NULL) {
                return MPC_ABORT;
            }
            tr->gate_offsets = no;
        }
        nz = (uint32_t *)realloc(tr->z_vec, nc * sizeof(uint32_t));
        if (nz == NULL) {
            return MPC_ABORT;
        }
        tr->z_vec = nz;
        tr->gate_cap = nc;
    }

    if (tr->tile_kappa != 0U &&
        tr->total_vec_len + add_vec > tr->tile_expected_len) {
        if (tr_untile_in_place(tr) != MPC_OK) {
            return MPC_ABORT;
        }
    }

    if (tr->tile_kappa == 0U &&
        tr->total_vec_len + add_vec > tr->vec_cap) {
        size_t nc = (tr->vec_cap == 0U) ? 64U : tr->vec_cap * 2U;
        uint32_t *nx;
        uint32_t *ny;
        if (nc < tr->total_vec_len + add_vec) {
            nc = tr->total_vec_len + add_vec;
        }
        nx = (uint32_t *)realloc(tr->x_vec, nc * sizeof(uint32_t));
        if (nx == NULL) {
            return MPC_ABORT;
        }
        tr->x_vec = nx;
        ny = (uint32_t *)realloc(tr->y_vec, nc * sizeof(uint32_t));
        if (ny == NULL) {
            return MPC_ABORT;
        }
        tr->y_vec = ny;
        tr->vec_cap = nc;
    }
    return MPC_OK;
}

int mpc_transcript_record_ip(mpc_transcript_t *tr, const uint32_t *x_share,
                             const uint32_t *y_share, uint32_t z_share,
                             size_t m)
{
    if (tr == NULL || m == 0U || x_share == NULL || y_share == NULL) {
        return MPC_ABORT;
    }
    if (tr_ensure_gates(tr, 1U, m) != MPC_OK) {
        return MPC_ABORT;
    }
    if (m > 1U && tr_ensure_offsets(tr) != MPC_OK) {
        return MPC_ABORT;
    }
    if (tr->tile_kappa != 0U) {
        tr_write_tiled(tr, tr->total_vec_len, x_share, y_share, m);
    } else {
        memcpy(tr->x_vec + tr->total_vec_len, x_share,
               m * sizeof(uint32_t));
        memcpy(tr->y_vec + tr->total_vec_len, y_share,
               m * sizeof(uint32_t));
    }
    tr->total_vec_len += m;
    tr->z_vec[tr->num_gates] = z_share;
    tr->num_gates++;
    if (tr->gate_offsets != NULL) {
        tr->gate_offsets[tr->num_gates] = tr->total_vec_len;
    }
    return MPC_OK;
}

static int tr_record_scalars(mpc_transcript_t *tr, const uint32_t *x,
                             const uint32_t *y, const uint32_t *z,
                             size_t count)
{
    size_t g;
    if (count == 0U) {
        return MPC_OK;
    }
    if (tr_ensure_gates(tr, count, count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (tr->tile_kappa != 0U) {
        tr_write_tiled(tr, tr->total_vec_len, x, y, count);
    } else {
        memcpy(tr->x_vec + tr->total_vec_len, x, count * sizeof(uint32_t));
        memcpy(tr->y_vec + tr->total_vec_len, y, count * sizeof(uint32_t));
    }
    memcpy(tr->z_vec + tr->num_gates, z, count * sizeof(uint32_t));
    if (tr->gate_offsets != NULL) {
        for (g = 0U; g < count; g++) {
            tr->total_vec_len++;
            tr->num_gates++;
            tr->gate_offsets[tr->num_gates] = tr->total_vec_len;
        }
    } else {
        tr->total_vec_len += count;
        tr->num_gates += count;
    }
    return MPC_OK;
}

int mpc_transcript_record_scalars(mpc_transcript_t *tr,
                                  const uint32_t *x_shares,
                                  const uint32_t *y_shares,
                                  const uint32_t *z_shares, size_t count)
{
    if (tr == NULL ||
        (count > 0U &&
         (x_shares == NULL || y_shares == NULL || z_shares == NULL))) {
        return MPC_ABORT;
    }
    return tr_record_scalars(tr, x_shares, y_shares, z_shares, count);
}

static int tr_record_dn_scalars(mpc_transcript_t *tr,
                                const uint32_t *scalars, size_t count)
{
    if (count == 0U) {
        return MPC_OK;
    }
    if (tr->num_dn_scalars + count > tr->dn_cap) {
        size_t nc = (tr->dn_cap == 0U) ? 64U : tr->dn_cap * 2U;
        uint32_t *nb;
        if (nc < tr->num_dn_scalars + count) {
            nc = tr->num_dn_scalars + count;
        }
        nb = (uint32_t *)realloc(tr->dn_scalars, nc * sizeof(uint32_t));
        if (nb == NULL) {
            return MPC_ABORT;
        }
        tr->dn_scalars = nb;
        tr->dn_cap = nc;
    }
    memcpy(tr->dn_scalars + tr->num_dn_scalars, scalars,
           count * sizeof(uint32_t));
    tr->num_dn_scalars += count;
    return MPC_OK;
}

static int tr_record_king_shares(mpc_transcript_t *tr, size_t king_idx,
                                 const uint32_t *shares, size_t count)
{
    if (count == 0U) {
        return MPC_OK;
    }
    if (king_idx >= tr->n) {
        return MPC_ABORT;
    }
    if (tr->king_counts[king_idx] + count > tr->king_caps[king_idx]) {
        size_t nc = (tr->king_caps[king_idx] == 0U)
                        ? 256U
                        : tr->king_caps[king_idx] * 2U;
        uint32_t *nb;
        if (nc < tr->king_counts[king_idx] + count) {
            nc = tr->king_counts[king_idx] + count;
        }
        nb = (uint32_t *)realloc(tr->king_shares[king_idx],
                                 nc * sizeof(uint32_t));
        if (nb == NULL) {
            return MPC_ABORT;
        }
        tr->king_shares[king_idx] = nb;
        tr->king_caps[king_idx] = nc;
    }
    memcpy(tr->king_shares[king_idx] + tr->king_counts[king_idx], shares,
           count * sizeof(uint32_t));
    tr->king_counts[king_idx] += count;
    return MPC_OK;
}

int mpc_transcript_record_dn(mpc_transcript_t *tr, const uint32_t *scalars,
                             size_t count)
{
    if (tr == NULL || (count > 0U && scalars == NULL)) {
        return MPC_ABORT;
    }
    return tr_record_dn_scalars(tr, scalars, count);
}

int mpc_transcript_record_king(mpc_transcript_t *tr, size_t king_idx,
                               const uint32_t *shares, size_t count)
{
    if (tr == NULL || (count > 0U && shares == NULL)) {
        return MPC_ABORT;
    }
    return tr_record_king_shares(tr, king_idx, shares, count);
}

/* -------------------------------------------------------------------------
 */
/* King-Coordinated Multiplication and Inner Products */
/* -------------------------------------------------------------------------
 */

static int king_mul_reshare(mpc_party_t *party, uint32_t *z_shares_out,
                            const uint32_t *local_prod, size_t count,
                            mpc_mask_pool_t *pool, mpc_transcript_t *tr)
{
    size_t n = party->n;
    size_t t = party->t;
    mpc_mask_pool_t auto_pool;
    int owns_pool = 0;
    const uint32_t *r_t;
    const uint32_t *R_n1;
    size_t king_cnt[SHAMIR_MAX_PARTIES];
    size_t king_off[SHAMIR_MAX_PARTIES];
    size_t tx_bytes[SHAMIR_MAX_PARTIES];
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    uint32_t *masked = NULL;
    uint32_t *part_masked = NULL;
    uint32_t *my_king_rx = NULL;
    uint32_t *my_king_tx = NULL;
    uint32_t *king_shares_all = NULL;
    uint32_t *e_reordered = NULL;
    size_t total_r1_bytes = 0U;
    size_t k;
    int rc = MPC_ABORT;

    memset(&auto_pool, 0, sizeof(auto_pool));
    if (pool == NULL) {
        if (mpc_mask_pool_gen(party, &auto_pool, count) != MPC_OK) {
            return MPC_ABORT;
        }
        owns_pool = 1;
        r_t = auto_pool.r_t;
        R_n1 = auto_pool.R_n1;
    } else {
        if (pool->cursor + count > pool->capacity) {
            return MPC_ABORT;
        }
        r_t = pool->r_t + pool->cursor;
        R_n1 = pool->R_n1 + pool->cursor;
        pool->cursor += count;
    }

    for (k = 0U; k < n; k++) {
        king_cnt[k] = (k < count) ? ((count - 1U - k) / n + 1U) : 0U;
        king_off[k] =
            (k == 0U) ? 0U : (king_off[k - 1U] + king_cnt[k - 1U]);
        tx_bytes[k] = pack_fq_23_bytes(king_cnt[k]);
        total_r1_bytes += tx_bytes[k];
    }

    masked = (uint32_t *)malloc(count * sizeof(uint32_t));
    part_masked = (uint32_t *)malloc(count * sizeof(uint32_t));
    king_shares_all = (uint32_t *)malloc(count * sizeof(uint32_t));
    e_reordered = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!masked || !part_masked || !king_shares_all || !e_reordered) {
        goto cleanup;
    }

    fq_vec_add(masked, local_prod, R_n1, count);
    mpc_scatter_by_king(part_masked, king_off, masked, count, n);

    /* Round 1: every party sends its masked degree-(n-1) evaluations to
     * each king. */
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, total_r1_bytes + 1U);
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
                pack_fq_23(tx_wire + off, part_masked + king_off[k],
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

    /* King reconstruction via lambda_all and degree-t random resharing. */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        if (my_cnt > 0U) {
            const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
            const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
            uint32_t *poly_coeffs =
                (uint32_t *)malloc((t + 1U) * my_cnt * sizeof(uint32_t));
            size_t my_bytes = tx_bytes[party->self_idx];
            size_t deg_idx;

            my_king_rx = (uint32_t *)malloc(n * my_cnt * sizeof(uint32_t));
            my_king_tx = (uint32_t *)malloc(n * my_cnt * sizeof(uint32_t));
            if (!poly_coeffs || !my_king_rx || !my_king_tx) {
                free(poly_coeffs);
                goto cleanup;
            }

            memcpy(my_king_rx + party->self_idx * my_cnt,
                   part_masked + king_off[party->self_idx],
                   my_cnt * sizeof(uint32_t));
            for (k = 0U; k < n; k++) {
                if (k != party->self_idx) {
                    if (recv_bufs[k] == NULL || recv_lens[k] != my_bytes ||
                        unpack_fq_23(my_king_rx + k * my_cnt, recv_bufs[k],
                                     my_cnt) != 0) {
                        free(poly_coeffs);
                        goto cleanup;
                    }
                }
                rx_ptrs[k] = my_king_rx + k * my_cnt;
            }

            fq_vec_lincomb(poly_coeffs, party->lambda_all, rx_ptrs, n,
                           my_cnt);
            mpc_rng_fq_vec(&party->rng, poly_coeffs + my_cnt, t * my_cnt);
            for (deg_idx = 0U; deg_idx <= t; deg_idx++) {
                c_ptrs[deg_idx] = poly_coeffs + deg_idx * my_cnt;
            }
            for (k = 0U; k < n; k++) {
                fq_vec_lincomb(my_king_tx + k * my_cnt,
                               &party->alpha_pow[k * n], c_ptrs, t + 1U,
                               my_cnt);
            }
            free(poly_coeffs);
        }
    }

    /* Round 2: active kings distribute degree-t resharing evaluations. */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        size_t my_bytes = tx_bytes[party->self_idx];
        size_t s_lens[SHAMIR_MAX_PARTIES];
        uint8_t *tx_wire = mpc_party_tx_buf(party, n * my_bytes + 1U);
        if (tx_wire == NULL) {
            goto cleanup;
        }
        for (k = 0U; k < n; k++) {
            send_mask[k] = (my_cnt > 0U && k != party->self_idx) ? 1U : 0U;
            recv_mask[k] =
                (king_cnt[k] > 0U && k != party->self_idx) ? 1U : 0U;
            send_bufs[k] = tx_wire + k * my_bytes;
            s_lens[k] = my_bytes;
            if (send_mask[k]) {
                pack_fq_23(tx_wire + k * my_bytes, my_king_tx + k * my_cnt,
                           my_cnt);
            }
        }
        if (mpc_round_exchange(party, send_mask, send_bufs, s_lens,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    for (k = 0U; k < n; k++) {
        size_t kc = king_cnt[k];
        uint32_t *dst_slice = king_shares_all + king_off[k];
        if (kc == 0U) {
            continue;
        }
        if (k == party->self_idx) {
            memcpy(dst_slice, my_king_tx + party->self_idx * kc,
                   kc * sizeof(uint32_t));
        } else {
            if (recv_bufs[k] == NULL || recv_lens[k] != tx_bytes[k] ||
                unpack_fq_23(dst_slice, recv_bufs[k], kc) != 0) {
                goto cleanup;
            }
        }
        if (tr != NULL) {
            if (tr_record_king_shares(tr, k, dst_slice, kc) != MPC_OK) {
                goto cleanup;
            }
        }
    }

    mpc_gather_by_king(e_reordered, king_shares_all, king_off, count, n);
    fq_vec_sub(z_shares_out, e_reordered, r_t, count);
    rc = MPC_OK;

cleanup:
    if (owns_pool) {
        mpc_mask_pool_free(&auto_pool);
    }
    free(masked);
    free(part_masked);
    free(my_king_rx);
    free(my_king_tx);
    free(king_shares_all);
    free(e_reordered);
    return rc;
}

static int mpc_mul_batch_body(mpc_party_t *party, uint32_t *z_shares_out,
                              const uint32_t *x_shares,
                              const uint32_t *y_shares, size_t count,
                              mpc_mask_pool_t *pool, mpc_transcript_t *tr)
{
    uint32_t *local_prod;
    int rc;

    if (party == NULL ||
        (count > 0U &&
         (z_shares_out == NULL || x_shares == NULL || y_shares == NULL))) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    local_prod = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (local_prod == NULL) {
        return MPC_ABORT;
    }

    fq_vec_mul(local_prod, x_shares, y_shares, count);
    rc =
        king_mul_reshare(party, z_shares_out, local_prod, count, pool, tr);
    free(local_prod);
    if (rc != MPC_OK) {
        return MPC_ABORT;
    }

    if (tr != NULL) {
        if (tr_record_scalars(tr, x_shares, y_shares, z_shares_out,
                              count) != MPC_OK) {
            return MPC_ABORT;
        }
    }
    return MPC_OK;
}

int mpc_mul_batch(mpc_party_t *party, uint32_t *z_shares_out,
                  const uint32_t *x_shares, const uint32_t *y_shares,
                  size_t count, mpc_mask_pool_t *pool,
                  mpc_transcript_t *tr)
{
    SPROF_XBEGIN(SPROF_X_MUL, sp_t0);
    int sp_rc = mpc_mul_batch_body(party, z_shares_out, x_shares, y_shares,
                                   count, pool, tr);
    SPROF_XEND(SPROF_X_MUL, sp_t0);
    return sp_rc;
}

static int mpc_inner_product_batch_body(
    mpc_party_t *party, uint32_t *z_shares_out, const uint32_t *x_concat,
    const uint32_t *y_concat, const size_t *lengths, size_t num_ips,
    mpc_mask_pool_t *pool, mpc_transcript_t *tr)
{
    uint32_t *local_prod;
    size_t off = 0U;
    size_t g;
    int rc;

    if (party == NULL ||
        (num_ips > 0U && (z_shares_out == NULL || x_concat == NULL ||
                          y_concat == NULL || lengths == NULL))) {
        return MPC_ABORT;
    }
    if (num_ips == 0U) {
        return MPC_OK;
    }

    local_prod = (uint32_t *)malloc(num_ips * sizeof(uint32_t));
    if (local_prod == NULL) {
        return MPC_ABORT;
    }

    for (g = 0U; g < num_ips; g++) {
        if (lengths[g] == 0U) {
            free(local_prod);
            return MPC_ABORT;
        }
        local_prod[g] =
            fq_vec_dot(x_concat + off, y_concat + off, lengths[g]);
        off += lengths[g];
    }

    rc = king_mul_reshare(party, z_shares_out, local_prod, num_ips, pool,
                          tr);
    free(local_prod);
    if (rc != MPC_OK) {
        return MPC_ABORT;
    }

    if (tr != NULL) {
        off = 0U;
        if (tr_ensure_gates(tr, num_ips, off) != MPC_OK) {
            return MPC_ABORT;
        }
        for (g = 0U; g < num_ips; g++) {
            if (mpc_transcript_record_ip(tr, x_concat + off,
                                         y_concat + off, z_shares_out[g],
                                         lengths[g]) != MPC_OK) {
                return MPC_ABORT;
            }
            off += lengths[g];
        }
    }
    return MPC_OK;
}

int mpc_inner_product_batch(mpc_party_t *party, uint32_t *z_shares_out,
                            const uint32_t *x_concat,
                            const uint32_t *y_concat,
                            const size_t *lengths, size_t num_ips,
                            mpc_mask_pool_t *pool, mpc_transcript_t *tr)
{
    SPROF_XBEGIN(SPROF_X_MUL, sp_t0);
    int sp_rc =
        mpc_inner_product_batch_body(party, z_shares_out, x_concat,
                                     y_concat, lengths, num_ips, pool, tr);
    SPROF_XEND(SPROF_X_MUL, sp_t0);
    return sp_rc;
}

static int mpc_mul_dn_batch_body(
    mpc_party_t *party, uint32_t *z_shares_out, uint32_t *scalars_out,
    const uint32_t *x_shares, const uint32_t *y_shares, size_t count,
    const uint32_t *r_t, const uint32_t *o_n1, mpc_transcript_t *tr)
{
    size_t n;
    uint32_t *gen_r = NULL;
    uint32_t *gen_o = NULL;
    uint32_t *masked = NULL;
    uint32_t *part_masked = NULL;
    uint32_t *my_king_rx = NULL;
    uint32_t *my_king_clear = NULL;
    uint32_t *king_clear_rx = NULL;
    uint32_t *e_all = NULL;
    size_t king_cnt[SHAMIR_MAX_PARTIES];
    size_t king_off[SHAMIR_MAX_PARTIES];
    size_t tx_bytes[SHAMIR_MAX_PARTIES];
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    size_t total_r1_bytes = 0U;
    size_t k;
    int rc = MPC_ABORT;

    if (party == NULL ||
        (count > 0U &&
         (z_shares_out == NULL || x_shares == NULL || y_shares == NULL))) {
        return MPC_ABORT;
    }
    if (count == 0U) {
        return MPC_OK;
    }

    n = party->n;
    if (r_t == NULL) {
        gen_r = (uint32_t *)malloc(count * sizeof(uint32_t));
        if (gen_r == NULL ||
            mpc_rand_sharings(party, gen_r, count) != MPC_OK) {
            goto cleanup;
        }
        r_t = gen_r;
    }
    if (o_n1 == NULL) {
        gen_o = (uint32_t *)malloc(count * sizeof(uint32_t));
        if (gen_o == NULL ||
            mpc_zero_sharings_n1(party, gen_o, count) != MPC_OK) {
            goto cleanup;
        }
        o_n1 = gen_o;
    }

    for (k = 0U; k < n; k++) {
        king_cnt[k] = (k < count) ? ((count - 1U - k) / n + 1U) : 0U;
        king_off[k] =
            (k == 0U) ? 0U : (king_off[k - 1U] + king_cnt[k - 1U]);
        tx_bytes[k] = pack_fq_23_bytes(king_cnt[k]);
        total_r1_bytes += tx_bytes[k];
    }

    masked = (uint32_t *)malloc(count * sizeof(uint32_t));
    part_masked = (uint32_t *)malloc(count * sizeof(uint32_t));
    king_clear_rx = (uint32_t *)malloc(count * sizeof(uint32_t));
    e_all = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!masked || !part_masked || !king_clear_rx || !e_all) {
        goto cleanup;
    }

    fq_vec_mul(masked, x_shares, y_shares, count);
    fq_vec_add(masked, masked, r_t, count);
    fq_vec_add(masked, masked, o_n1, count);

    mpc_scatter_by_king(part_masked, king_off, masked, count, n);

    /* Round 1: send masked values to assigned kings. */
    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, total_r1_bytes + 1U);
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
                pack_fq_23(tx_wire + off, part_masked + king_off[k],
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

    /* King reconstructs clear public masked scalar via lambda_all. */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        if (my_cnt > 0U) {
            const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
            size_t my_bytes = tx_bytes[party->self_idx];
            my_king_rx = (uint32_t *)malloc(n * my_cnt * sizeof(uint32_t));
            my_king_clear = (uint32_t *)malloc(my_cnt * sizeof(uint32_t));
            if (!my_king_rx || !my_king_clear) {
                goto cleanup;
            }
            memcpy(my_king_rx + party->self_idx * my_cnt,
                   part_masked + king_off[party->self_idx],
                   my_cnt * sizeof(uint32_t));
            for (k = 0U; k < n; k++) {
                if (k != party->self_idx) {
                    if (recv_bufs[k] == NULL || recv_lens[k] != my_bytes ||
                        unpack_fq_23(my_king_rx + k * my_cnt, recv_bufs[k],
                                     my_cnt) != 0) {
                        goto cleanup;
                    }
                }
                rx_ptrs[k] = my_king_rx + k * my_cnt;
            }
            fq_vec_lincomb(my_king_clear, party->lambda_all, rx_ptrs, n,
                           my_cnt);
        }
    }

    /* Round 2: active kings broadcast public masked scalars to all peers.
     */
    {
        size_t my_cnt = king_cnt[party->self_idx];
        size_t my_bytes = tx_bytes[party->self_idx];
        size_t s_lens[SHAMIR_MAX_PARTIES];
        uint8_t *tx_wire = mpc_party_tx_buf(party, my_bytes + 1U);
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

    mpc_gather_by_king(e_all, king_clear_rx, king_off, count, n);
    fq_vec_sub(z_shares_out, e_all, r_t, count);

    if (scalars_out != NULL) {
        memcpy(scalars_out, e_all, count * sizeof(uint32_t));
    }
    if (tr != NULL) {
        if (tr_record_scalars(tr, x_shares, y_shares, z_shares_out,
                              count) != MPC_OK ||
            tr_record_dn_scalars(tr, e_all, count) != MPC_OK) {
            goto cleanup;
        }
    }
    rc = MPC_OK;

cleanup:
    free(gen_r);
    free(gen_o);
    free(masked);
    free(part_masked);
    free(my_king_rx);
    free(my_king_clear);
    free(king_clear_rx);
    free(e_all);
    return rc;
}

int mpc_mul_dn_batch(mpc_party_t *party, uint32_t *z_shares_out,
                     uint32_t *scalars_out, const uint32_t *x_shares,
                     const uint32_t *y_shares, size_t count,
                     const uint32_t *r_t, const uint32_t *o_n1,
                     mpc_transcript_t *tr)
{
    SPROF_XBEGIN(SPROF_X_MUL, sp_t0);
    int sp_rc =
        mpc_mul_dn_batch_body(party, z_shares_out, scalars_out, x_shares,
                              y_shares, count, r_t, o_n1, tr);
    SPROF_XEND(SPROF_X_MUL, sp_t0);
    return sp_rc;
}

/* -------------------------------------------------------------------------
 */
/* Goyal-Song Batched Verification over F_{q^4} */
/* -------------------------------------------------------------------------
 */

size_t mpc_verify_num_reductions(size_t total_vec_len, size_t kappa)
{
    size_t eff_k = (kappa == 0U) ? MPC_DEFAULT_KAPPA : kappa;
    size_t m = total_vec_len;
    size_t l_red = 0U;

    if (eff_k < 2U) {
        eff_k = 2U;
    }
    while (m > eff_k) {
        m = (m + eff_k - 1U) / eff_k;
        l_red++;
    }
    return l_red;
}

static int deal_king_masks_fq4(mpc_party_t *party, fq4_t *king_masks_out,
                               size_t num_reps)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t elems_per_peer = 4U * num_reps;
    size_t packed_bytes = pack_fq_23_bytes(elems_per_peer);
    uint32_t poly[4][SHAMIR_MAX_PARTIES + 1U];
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
        for (c = 0U; c < 4U; c++) {
            mpc_rng_fq_vec(&party->rng, poly[c], t + 1U);
        }
        for (i = 0U; i < n; i++) {
            uint32_t x = (uint32_t)party->parties[i];
            for (c = 0U; c < 4U; c++) {
                uint32_t acc = poly[c][t];
                for (k = t; k > 0U; k--) {
                    acc = fq_add(fq_mul(acc, x), poly[c][k - 1U]);
                }
                tx_evals[i * elems_per_peer + 4U * rep + c] = acc;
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
            fq4_t *dst_m = &king_masks_out[rep * SHAMIR_MAX_PARTIES + i];
            dst_m->c[0] = src[4U * rep + 0U];
            dst_m->c[1] = src[4U * rep + 1U];
            dst_m->c[2] = src[4U * rep + 2U];
            dst_m->c[3] = src[4U * rep + 3U];
        }
    }
    rc = MPC_OK;

cleanup:
    free(tx_evals);
    free(tmp_unpack);
    return rc;
}

int mpc_verify_pool_gen(mpc_party_t *party, mpc_verify_pool_t *vpool,
                        size_t total_vec_len, size_t kappa,
                        int with_king_masks)
{
    size_t num_reps;
    size_t l_red;
    size_t j_coins;
    size_t per_rep_fq4;
    size_t total_fq4;
    fq4_t *all_rand = NULL;
    size_t rep, a;

    if (party == NULL || vpool == NULL) {
        return MPC_ABORT;
    }
    memset(vpool, 0, sizeof(*vpool));
    if (total_vec_len == 0U) {
        return MPC_OK;
    }

    num_reps = mpc_party_get_verify_reps(party);
    l_red = mpc_verify_num_reductions(total_vec_len, kappa);
    j_coins = l_red + 2U;
    per_rep_fq4 = j_coins + 2U;
    total_fq4 = num_reps * per_rep_fq4;

    all_rand = (fq4_t *)malloc(total_fq4 * sizeof(fq4_t));
    vpool->coin_shares =
        (fq4_t *)malloc(num_reps * j_coins * sizeof(fq4_t));
    vpool->mask_a0 = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
    vpool->mask_b0 = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
    if (!all_rand || !vpool->coin_shares || !vpool->mask_a0 ||
        !vpool->mask_b0) {
        free(all_rand);
        mpc_verify_pool_free(vpool);
        return MPC_ABORT;
    }

    if (mpc_rand_sharings_fq4(party, all_rand, total_fq4) != MPC_OK) {
        sieve_wipe(all_rand, total_fq4 * sizeof(fq4_t));
        free(all_rand);
        mpc_verify_pool_free(vpool);
        return MPC_ABORT;
    }

    vpool->num_reps = num_reps;
    vpool->coins_per_rep = j_coins;
    for (rep = 0U; rep < num_reps; rep++) {
        size_t base = rep * per_rep_fq4;
        for (a = 0U; a < j_coins; a++) {
            vpool->coin_shares[a * num_reps + rep] = all_rand[base + a];
        }
        vpool->mask_a0[rep] = all_rand[base + j_coins];
        vpool->mask_b0[rep] = all_rand[base + j_coins + 1U];
    }
    sieve_wipe(all_rand, total_fq4 * sizeof(fq4_t));
    free(all_rand);

    if (with_king_masks) {
        vpool->king_masks =
            (fq4_t *)calloc(num_reps * SHAMIR_MAX_PARTIES, sizeof(fq4_t));
        if (vpool->king_masks == NULL ||
            deal_king_masks_fq4(party, vpool->king_masks, num_reps) !=
                MPC_OK) {
            mpc_verify_pool_free(vpool);
            return MPC_ABORT;
        }
        vpool->has_king_masks = 1;
    }
    return MPC_OK;
}

void mpc_verify_pool_free(mpc_verify_pool_t *vpool)
{
    size_t coin_elems;

    if (vpool == NULL) {
        return;
    }
    coin_elems = vpool->num_reps * vpool->coins_per_rep;
    if (vpool->coin_shares != NULL && coin_elems > 0U) {
        sieve_wipe(vpool->coin_shares, coin_elems * sizeof(fq4_t));
    }
    if (vpool->mask_a0 != NULL && vpool->num_reps > 0U) {
        sieve_wipe(vpool->mask_a0, vpool->num_reps * sizeof(fq4_t));
    }
    if (vpool->mask_b0 != NULL && vpool->num_reps > 0U) {
        sieve_wipe(vpool->mask_b0, vpool->num_reps * sizeof(fq4_t));
    }
    if (vpool->king_masks != NULL && vpool->num_reps > 0U) {
        sieve_wipe(vpool->king_masks,
                   vpool->num_reps * SHAMIR_MAX_PARTIES * sizeof(fq4_t));
    }
    free(vpool->coin_shares);
    free(vpool->mask_a0);
    free(vpool->mask_b0);
    free(vpool->king_masks);
    sieve_wipe(vpool, sizeof(*vpool));
}

/*
 * Execute 1 round of direct resharing (pi_DirectIP) by the dealer set
 * T = {0 .. 2*t} on `num_prods` extension-field values across `num_reps`
 * parallel verification instances, optionally piggybacking the `num_reps`
 * public-scalar digests (`check_digest`) and `num_reps * n` king-dealing
 * degree-check shares (`check_kings`) in the same round.
 */
static int verify_direct_ip_round(mpc_party_t *party, fq4_t *c_out,
                                  const fq4_t *local_prods,
                                  size_t num_prods, size_t num_reps,
                                  int check_digest,
                                  const fq4_t *my_digests, int check_kings,
                                  const fq4_t *my_king_chk)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t num_T = 2U * t + 1U;
    size_t prod_elems = 4U * num_prods;
    size_t dig_elems = check_digest ? (4U * num_reps) : 0U;
    size_t king_elems = check_kings ? (4U * num_reps * n) : 0U;
    size_t extra_elems = dig_elems + king_elems;
    int self_in_T = (party->self_idx < num_T) ? 1 : 0;
    size_t my_tx_elems = (self_in_T ? prod_elems : 0U) + extra_elems;
    size_t my_tx_bytes = pack_fq_23_bytes(my_tx_elems);
    uint32_t *poly_coeffs = NULL;
    uint32_t *tx_evals = NULL;
    uint32_t *rx_prod_T = NULL;
    uint32_t *rx_king_all = NULL;
    uint32_t *c_flat_out = NULL;
    uint32_t *tmp_unpack = NULL;
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];
    const uint32_t *t_ptrs[SHAMIR_MAX_PARTIES];
    uint64_t fail_mask = 0ULL;
    size_t rep, i, k;
    int rc = MPC_ABORT;

    rx_prod_T = (uint32_t *)malloc(num_T * prod_elems * sizeof(uint32_t));
    c_flat_out = (uint32_t *)malloc(prod_elems * sizeof(uint32_t));
    tmp_unpack = (uint32_t *)malloc((prod_elems + extra_elems + 1U) *
                                    sizeof(uint32_t));
    if (!rx_prod_T || !c_flat_out || !tmp_unpack) {
        goto cleanup;
    }

    if (check_kings) {
        rx_king_all =
            (uint32_t *)malloc(n * king_elems * sizeof(uint32_t));
        if (rx_king_all == NULL) {
            goto cleanup;
        }
    }

    if (my_tx_elems > 0U) {
        tx_evals = (uint32_t *)malloc(n * my_tx_elems * sizeof(uint32_t));
        if (tx_evals == NULL) {
            goto cleanup;
        }
    }

    if (self_in_T) {
        const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
        poly_coeffs =
            (uint32_t *)malloc((t + 1U) * prod_elems * sizeof(uint32_t));
        if (poly_coeffs == NULL) {
            goto cleanup;
        }
        for (i = 0U; i < num_prods; i++) {
            poly_coeffs[4U * i + 0U] = local_prods[i].c[0];
            poly_coeffs[4U * i + 1U] = local_prods[i].c[1];
            poly_coeffs[4U * i + 2U] = local_prods[i].c[2];
            poly_coeffs[4U * i + 3U] = local_prods[i].c[3];
        }
        mpc_rng_fq_vec(&party->rng, poly_coeffs + prod_elems,
                       t * prod_elems);
        for (k = 0U; k <= t; k++) {
            c_ptrs[k] = poly_coeffs + k * prod_elems;
        }
        for (i = 0U; i < n; i++) {
            fq_vec_lincomb(tx_evals + i * my_tx_elems,
                           &party->alpha_pow[i * n], c_ptrs, t + 1U,
                           prod_elems);
        }
    }

    if (extra_elems > 0U) {
        for (i = 0U; i < n; i++) {
            uint32_t *dst =
                tx_evals + i * my_tx_elems + (self_in_T ? prod_elems : 0U);
            size_t pos = 0U;
            if (check_digest) {
                for (rep = 0U; rep < num_reps; rep++) {
                    dst[pos + 0U] = my_digests[rep].c[0];
                    dst[pos + 1U] = my_digests[rep].c[1];
                    dst[pos + 2U] = my_digests[rep].c[2];
                    dst[pos + 3U] = my_digests[rep].c[3];
                    pos += 4U;
                }
            }
            if (check_kings) {
                for (rep = 0U; rep < num_reps; rep++) {
                    const fq4_t *mk_r = my_king_chk + rep * n;
                    for (k = 0U; k < n; k++) {
                        dst[pos + 4U * k + 0U] = mk_r[k].c[0];
                        dst[pos + 4U * k + 1U] = mk_r[k].c[1];
                        dst[pos + 4U * k + 2U] = mk_r[k].c[2];
                        dst[pos + 4U * k + 3U] = mk_r[k].c[3];
                    }
                    pos += 4U * n;
                }
            }
        }
    }

    {
        uint8_t *tx_wire = mpc_party_tx_buf(party, n * my_tx_bytes + 1U);
        if (tx_wire == NULL) {
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            size_t peer_elems =
                ((i < num_T) ? prod_elems : 0U) + extra_elems;
            send_mask[i] =
                (my_tx_elems > 0U && i != party->self_idx) ? 1U : 0U;
            recv_mask[i] =
                (peer_elems > 0U && i != party->self_idx) ? 1U : 0U;
            send_bufs[i] = tx_wire + i * my_tx_bytes;
            send_lens[i] = my_tx_bytes;
            if (send_mask[i]) {
                pack_fq_23(tx_wire + i * my_tx_bytes,
                           tx_evals + i * my_tx_elems, my_tx_elems);
            }
        }
        if (mpc_round_exchange(party, send_mask, send_bufs, send_lens,
                               recv_mask, recv_bufs,
                               recv_lens) != MPC_OK) {
            goto cleanup;
        }
    }

    for (i = 0U; i < n; i++) {
        size_t peer_prod = (i < num_T) ? prod_elems : 0U;
        size_t peer_elems = peer_prod + extra_elems;
        size_t peer_bytes = pack_fq_23_bytes(peer_elems);
        const uint32_t *src_vec;

        if (peer_elems == 0U) {
            continue;
        }
        if (i == party->self_idx) {
            src_vec = tx_evals + i * my_tx_elems;
        } else {
            if (recv_bufs[i] == NULL || recv_lens[i] != peer_bytes ||
                unpack_fq_23(tmp_unpack, recv_bufs[i], peer_elems) != 0) {
                goto cleanup;
            }
            src_vec = tmp_unpack;
        }

        if (i < num_T) {
            memcpy(rx_prod_T + i * prod_elems, src_vec,
                   prod_elems * sizeof(uint32_t));
            t_ptrs[i] = rx_prod_T + i * prod_elems;
        }

        if (extra_elems > 0U) {
            const uint32_t *ext = src_vec + peer_prod;
            size_t pos = 0U;
            if (check_digest) {
                for (rep = 0U; rep < num_reps; rep++) {
                    fq4_t pd;
                    pd.c[0] = ext[pos + 0U];
                    pd.c[1] = ext[pos + 1U];
                    pd.c[2] = ext[pos + 2U];
                    pd.c[3] = ext[pos + 3U];
                    if (!fq4_eq(pd, my_digests[rep])) {
                        size_t bit = (rep < 63U) ? rep : 63U;
                        fail_mask |= (1ULL << bit);
                    }
                    pos += 4U;
                }
            }
            if (check_kings) {
                memcpy(rx_king_all + i * king_elems, ext + pos,
                       king_elems * sizeof(uint32_t));
            }
        }
    }

    if (check_kings) {
        const uint32_t *k_ptrs[SHAMIR_MAX_PARTIES];
        for (rep = 0U; rep < num_reps; rep++) {
            for (i = 0U; i < n; i++) {
                k_ptrs[i] = rx_king_all + i * king_elems + rep * 4U * n;
            }
            if (!shamir_check_consistent(&party->parity_t, k_ptrs,
                                         4U * n)) {
                size_t bit = (rep < 63U) ? rep : 63U;
                fail_mask |= (1ULL << bit);
            }
        }
    }

    party->last_verify_fail_mask |= fail_mask;
    if (fail_mask != 0ULL) {
        goto cleanup;
    }

    fq_vec_lincomb(c_flat_out, party->lambda_T, t_ptrs, num_T, prod_elems);
    for (i = 0U; i < num_prods; i++) {
        c_out[i].c[0] = c_flat_out[4U * i + 0U];
        c_out[i].c[1] = c_flat_out[4U * i + 1U];
        c_out[i].c[2] = c_flat_out[4U * i + 2U];
        c_out[i].c[3] = c_flat_out[4U * i + 3U];
    }
    rc = MPC_OK;

cleanup:
    free(poly_coeffs);
    free(tx_evals);
    free(rx_prod_T);
    free(rx_king_all);
    free(c_flat_out);
    free(tmp_unpack);
    return rc;
}

static pthread_mutex_t g_ver_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ver_scratch_cv = PTHREAD_COND_INITIALIZER;
static size_t g_ver_scratch_active = 0U;

static void ver_scratch_acquire(int *held_io, int enable)
{
    if (!enable || *held_io) {
        return;
    }
    pthread_mutex_lock(&g_ver_scratch_mu);
    while (g_ver_scratch_active >= 4U) {
        pthread_cond_wait(&g_ver_scratch_cv, &g_ver_scratch_mu);
    }
    g_ver_scratch_active++;
    pthread_mutex_unlock(&g_ver_scratch_mu);
    *held_io = 1;
}

static void ver_scratch_release(int *held_io)
{
    if (!*held_io) {
        return;
    }
    pthread_mutex_lock(&g_ver_scratch_mu);
    if (g_ver_scratch_active > 0U) {
        g_ver_scratch_active--;
    }
    pthread_cond_signal(&g_ver_scratch_cv);
    pthread_mutex_unlock(&g_ver_scratch_mu);
    *held_io = 0;
}

static void delin_assertions_for_rep(uint32_t *xc[4], fq4_t *z_out,
                                     fq4_t r_coin,
                                     const mpc_transcript_t *tr,
                                     size_t m_cur)
{
    static const uint32_t one4[4] = {1U, 0U, 0U, 0U};
    size_t g, b;

    if (tr->num_gates == m_cur) {
        fq4_delin_scalars(xc, z_out->c, one4, r_coin.c, tr->x_vec,
                          tr->z_vec, m_cur, NULL);
        return;
    }

    {
        uint32_t rm_coin[7];
        fq4_t r_pow = fq4_one();
        rm_coin[0] = fq_to_mont(r_coin.c[0]);
        rm_coin[1] = fq_to_mont(r_coin.c[1]);
        rm_coin[2] = fq_to_mont(r_coin.c[2]);
        rm_coin[3] = fq_to_mont(r_coin.c[3]);
        rm_coin[4] = fq_to_mont(fq_mul(r_coin.c[1], MPC_EXT_BETA));
        rm_coin[5] = fq_to_mont(fq_mul(r_coin.c[2], MPC_EXT_BETA));
        rm_coin[6] = fq_to_mont(fq_mul(r_coin.c[3], MPC_EXT_BETA));

        fq4_pow_dot_fq(z_out->c, one4, r_coin.c, tr->z_vec, tr->num_gates,
                       NULL);

        for (g = 0U; g < tr->num_gates; g++) {
            size_t off = tr->gate_offsets[g];
            size_t glen = tr->gate_offsets[g + 1U] - off;
            if (glen <= 64U) {
                const uint32_t *xp = tr->x_vec + off;
                uint32_t *x0 = xc[0] + off;
                uint32_t *x1 = xc[1] + off;
                uint32_t *x2 = xc[2] + off;
                uint32_t *x3 = xc[3] + off;
                int64_t m0 = (int64_t)fq_to_mont(r_pow.c[0]);
                int64_t m1 = (int64_t)fq_to_mont(r_pow.c[1]);
                int64_t m2 = (int64_t)fq_to_mont(r_pow.c[2]);
                int64_t m3 = (int64_t)fq_to_mont(r_pow.c[3]);
                size_t idx;
                for (idx = 0U; idx < glen; idx++) {
                    int64_t xv = (int64_t)xp[idx];
                    x0[idx] = fq_montgomery_reduce_canon(xv * m0);
                    x1[idx] = fq_montgomery_reduce_canon(xv * m1);
                    x2[idx] = fq_montgomery_reduce_canon(xv * m2);
                    x3[idx] = fq_montgomery_reduce_canon(xv * m3);
                }
            } else {
                const uint32_t *xp = tr->x_vec + off;
                for (b = 0U; b < 4U; b++) {
                    fq_vec_lincomb(xc[b] + off, &r_pow.c[b], &xp, 1U,
                                   glen);
                }
            }
            {
                int64_t a0 = (int64_t)r_pow.c[0];
                int64_t a1 = (int64_t)r_pow.c[1];
                int64_t a2 = (int64_t)r_pow.c[2];
                int64_t a3 = (int64_t)r_pow.c[3];
                r_pow.c[0] = fq_montgomery_reduce_canon(
                    a0 * (int64_t)rm_coin[0] + a1 * (int64_t)rm_coin[6] +
                    a2 * (int64_t)rm_coin[5] + a3 * (int64_t)rm_coin[4]);
                r_pow.c[1] = fq_montgomery_reduce_canon(
                    a0 * (int64_t)rm_coin[1] + a1 * (int64_t)rm_coin[0] +
                    a2 * (int64_t)rm_coin[6] + a3 * (int64_t)rm_coin[5]);
                r_pow.c[2] = fq_montgomery_reduce_canon(
                    a0 * (int64_t)rm_coin[2] + a1 * (int64_t)rm_coin[1] +
                    a2 * (int64_t)rm_coin[0] + a3 * (int64_t)rm_coin[6]);
                r_pow.c[3] = fq_montgomery_reduce_canon(
                    a0 * (int64_t)rm_coin[3] + a1 * (int64_t)rm_coin[2] +
                    a2 * (int64_t)rm_coin[1] + a3 * (int64_t)rm_coin[0]);
            }
        }
    }
}

static int mpc_verify_impl_legacy(mpc_party_t *party,
                                  const mpc_transcript_t *tr,
                                  mpc_transcript_t *tr_mut, size_t kappa,
                                  const mpc_verify_pool_t *vpool)
{
    size_t eff_k = (kappa == 0U) ? MPC_DEFAULT_KAPPA : kappa;
    size_t num_reps;
    size_t l_red;
    size_t m_cur;
    int has_kings = 0;
    int check_digest;
    int first_prod_round = 1;
    mpc_verify_pool_t auto_vpool;
    int owns_vpool = 0;
    int throttle_scratch = 0;
    int recomp_lvl0 = 0;
    int holding_slot = 0;
    fq4_t *r_coins = NULL;
    fq4_t *my_digests = NULL;
    fq4_t *my_king_chk = NULL;
    fq4_t *z_cur = NULL;
    uint32_t **x_cur = NULL;
    uint32_t **y_cur = NULL;
    int y_is_fq = 1;
    const uint32_t *y_fq_cur;
    size_t coin_stg = 0U;
    size_t rep, k, b, lvl;
    int rc = MPC_ABORT;

    memset(&auto_vpool, 0, sizeof(auto_vpool));
    if (party == NULL || tr == NULL || eff_k < 2U) {
        return MPC_ABORT;
    }
    party->last_verify_fail_mask = 0ULL;
    if (tr->num_gates == 0U) {
        return MPC_OK;
    }

    if (tr->tile_kappa != 0U) {
        if (tr_mut != NULL) {
            if (tr_untile_in_place(tr_mut) != MPC_OK) {
                return MPC_ABORT;
            }
            tr = tr_mut;
        } else {
            mpc_transcript_t flat_tr = *tr;
            size_t ncap =
                (tr->total_vec_len < 64U) ? 64U : tr->total_vec_len;
            int flat_rc;
            flat_tr.x_vec = (uint32_t *)malloc(ncap * sizeof(uint32_t));
            flat_tr.y_vec = (uint32_t *)malloc(ncap * sizeof(uint32_t));
            if (!flat_tr.x_vec || !flat_tr.y_vec) {
                free(flat_tr.x_vec);
                free(flat_tr.y_vec);
                return MPC_ABORT;
            }
            tr_untile_copy(flat_tr.x_vec, flat_tr.y_vec, tr);
            flat_tr.vec_cap = ncap;
            flat_tr.tile_kappa = 0U;
            flat_tr.tile_m_next = 0U;
            flat_tr.tile_count = 0U;
            flat_tr.tile_expected_len = 0U;
            flat_rc = mpc_verify_impl_legacy(party, &flat_tr, NULL, kappa,
                                             vpool);
            free(flat_tr.x_vec);
            free(flat_tr.y_vec);
            return flat_rc;
        }
    }

    num_reps = mpc_party_get_verify_reps(party);
    m_cur = tr->total_vec_len;
    l_red = mpc_verify_num_reductions(m_cur, eff_k);
    throttle_scratch = (party->n > 8U && m_cur >= 250000U) ? 1 : 0;
    recomp_lvl0 =
        (party->n > 64U && party->self_idx > 0U && tr_mut != NULL &&
         tr->num_gates == m_cur && l_red >= 1U && mpc_is_ntt_kappa(eff_k))
            ? 1
            : 0;
    check_digest = (tr->num_dn_scalars > 0U) ? 1 : 0;
    for (k = 0U; k < party->n; k++) {
        if (tr->king_counts[k] > 0U) {
            has_kings = 1;
            break;
        }
    }

    if (vpool == NULL) {
        int saved_rec = party->record_dealings;
        party->record_dealings = 0;
        if (mpc_verify_pool_gen(party, &auto_vpool, m_cur, eff_k,
                                has_kings) != MPC_OK) {
            party->record_dealings = saved_rec;
            return MPC_ABORT;
        }
        party->record_dealings = saved_rec;
        owns_vpool = 1;
        vpool = &auto_vpool;
    } else if (vpool->num_reps != num_reps ||
               vpool->coins_per_rep < l_red + 2U ||
               vpool->coin_shares == NULL || vpool->mask_a0 == NULL ||
               vpool->mask_b0 == NULL ||
               (has_kings &&
                (!vpool->has_king_masks || vpool->king_masks == NULL))) {
        return MPC_ABORT;
    }

    r_coins = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    my_digests = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    z_cur = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    x_cur = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
    y_cur = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
    if (has_kings) {
        my_king_chk = (fq4_t *)calloc(num_reps * party->n, sizeof(fq4_t));
    }
    if (!r_coins || !my_digests || !z_cur || !x_cur || !y_cur ||
        (has_kings && !my_king_chk)) {
        goto cleanup;
    }

    /* Verifier Round 1: open `num_reps` de-linearization coins in F_{q^4}.
     */
    {
        SPROF_DECL(pt_ver);
        static const uint32_t one4[4] = {1U, 0U, 0U, 0U};
        size_t x0_cap = (l_red > 0U)
                            ? (eff_k * ((m_cur + eff_k - 1U) / eff_k))
                            : m_cur;

        if (mpc_open_direct_fq4(party, r_coins,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto cleanup;
        }
        coin_stg++;

        if (!recomp_lvl0) {
            ver_scratch_acquire(&holding_slot, throttle_scratch);
            for (rep = 0U; rep < num_reps; rep++) {
                for (b = 0U; b < 4U; b++) {
                    x_cur[4U * rep + b] =
                        (uint32_t *)malloc(x0_cap * sizeof(uint32_t));
                    if (x_cur[4U * rep + b] == NULL) {
                        goto cleanup;
                    }
                    if (x0_cap > m_cur) {
                        memset(x_cur[4U * rep + b] + m_cur, 0,
                               (x0_cap - m_cur) * sizeof(uint32_t));
                    }
                }
                delin_assertions_for_rep(&x_cur[4U * rep], &z_cur[rep],
                                         r_coins[rep], tr, m_cur);
            }
        } else {
            for (rep = 0U; rep < num_reps; rep++) {
                fq4_pow_dot_fq(z_cur[rep].c, one4, r_coins[rep].c,
                               tr->z_vec, m_cur, NULL);
            }
        }
        y_fq_cur = tr->y_vec;
        y_is_fq = 1;

        /* Public masked scalar digests d_u = sum_{j < A_DN} e_j * r_u^j.
         */
        if (check_digest) {
            for (rep = 0U; rep < num_reps; rep++) {
                fq4_pow_dot_fq(my_digests[rep].c, one4, r_coins[rep].c,
                               tr->dn_scalars, tr->num_dn_scalars, NULL);
            }
        }

        /* King resharing degree-check combinations under each coin r_u. */
        if (has_kings) {
            for (rep = 0U; rep < num_reps; rep++) {
                const fq4_t *km_r =
                    &vpool->king_masks[rep * SHAMIR_MAX_PARTIES];
                fq4_t *dst_r = my_king_chk + rep * party->n;
                for (k = 0U; k < party->n; k++) {
                    fq4_t comb = km_r[k];
                    if (tr->king_counts[k] > 0U) {
                        fq4_t dot;
                        fq4_pow_dot_fq(dot.c, r_coins[rep].c,
                                       r_coins[rep].c, tr->king_shares[k],
                                       tr->king_counts[k], NULL);
                        comb = fq4_add(comb, dot);
                    }
                    dst_r[k] = comb;
                }
            }
        }

        if (tr_mut != NULL) {
            free(tr_mut->gate_offsets);
            tr_mut->gate_offsets = NULL;
            if (!recomp_lvl0) {
                free(tr_mut->x_vec);
                tr_mut->x_vec = NULL;
            }
            free(tr_mut->z_vec);
            tr_mut->z_vec = NULL;
            free(tr_mut->dn_scalars);
            tr_mut->dn_scalars = NULL;
            for (k = 0U; k < SHAMIR_MAX_PARTIES; k++) {
                free(tr_mut->king_shares[k]);
                tr_mut->king_shares[k] = NULL;
                tr_mut->king_counts[k] = 0U;
                tr_mut->king_caps[k] = 0U;
            }
        }
        SPROF_ACC(SPROF_VER_DELIN, pt_ver);
    }

    /* Dimension-reduction loop (pi_ReduceIP[m_cur, eff_k] x `num_reps`).
     */
    for (lvl = 0U; lvl < l_red; lvl++) {
        SPROF_DECL(pt_stg);
        size_t m_next = (m_cur + eff_k - 1U) / eff_k;
        size_t pad_len = eff_k * m_next;
        size_t ext_len = (eff_k - 1U) * m_next;
        size_t num_j = 2U * (eff_k - 1U);
        size_t tot_j = num_reps * num_j;
        int use_ntt = mpc_is_ntt_kappa(eff_k);

        uint32_t **x_pad = NULL;
        uint32_t **x_ext = NULL;
        uint32_t *y_pad_fq = NULL;
        uint32_t *y_ext_fq = NULL;
        uint32_t *y_cfs_fq = NULL;
        uint32_t **y_pad4 = NULL;
        uint32_t **y_ext4 = NULL;
        uint32_t **x_next =
            (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
        uint32_t **y_next =
            (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
        fq4_t *local_c = (fq4_t *)malloc(tot_j * sizeof(fq4_t));
        fq4_t *resh_c = (fq4_t *)malloc(tot_j * sizeof(fq4_t));
        fq4_t *all_c = (fq4_t *)malloc((2U * eff_k - 1U) * sizeof(fq4_t));
        fq4_t *s_coins = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        size_t j;
        int stage_ok = 0;

        if (!x_next || !y_next || !local_c || !resh_c || !all_c ||
            !s_coins) {
            goto stage_cleanup;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            for (b = 0U; b < 4U; b++) {
                x_next[4U * rep + b] =
                    (uint32_t *)malloc(m_next * sizeof(uint32_t));
                y_next[4U * rep + b] =
                    (uint32_t *)malloc(m_next * sizeof(uint32_t));
                if (!x_next[4U * rep + b] || !y_next[4U * rep + b]) {
                    goto stage_cleanup;
                }
            }
        }

        if (use_ntt) {
            if (recomp_lvl0 && lvl == 0U) {
                static const uint32_t one4[4] = {1U, 0U, 0U, 0U};
                uint32_t dummy_z[4];
                uint32_t *tmp_x[4] = {NULL, NULL, NULL, NULL};
                int rok = 1;

                ver_scratch_acquire(&holding_slot, throttle_scratch);
                y_cfs_fq = (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                for (b = 0U; b < 4U; b++) {
                    tmp_x[b] =
                        (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                    if (tmp_x[b] == NULL) {
                        rok = 0;
                    }
                }
                if (rok && y_cfs_fq != NULL) {
                    for (rep = 0U; rep < num_reps; rep++) {
                        if (pad_len > m_cur) {
                            for (b = 0U; b < 4U; b++) {
                                memset(
                                    tmp_x[b] + m_cur, 0,
                                    (pad_len - m_cur) * sizeof(uint32_t));
                            }
                        }
                        fq4_delin_scalars(tmp_x, dummy_z, one4,
                                          r_coins[rep].c, tr_mut->x_vec,
                                          tr_mut->x_vec, m_cur, NULL);
                        if (mpc_coset_reduce_ip(local_c + rep * num_j,
                                                tmp_x, 1, tr_mut->y_vec,
                                                m_cur, y_cfs_fq, NULL,
                                                eff_k, m_next) != 0) {
                            rok = 0;
                            break;
                        }
                    }
                } else {
                    rok = 0;
                }
                for (b = 0U; b < 4U; b++) {
                    free(tmp_x[b]);
                }
                free(y_cfs_fq);
                y_cfs_fq = NULL;
                ver_scratch_release(&holding_slot);
                if (!rok) {
                    goto stage_cleanup;
                }
            } else {
                if (lvl > 0U && pad_len > m_cur) {
                    for (rep = 0U; rep < num_reps; rep++) {
                        for (b = 0U; b < 4U; b++) {
                            uint32_t *nx = (uint32_t *)realloc(
                                x_cur[4U * rep + b],
                                pad_len * sizeof(uint32_t));
                            if (nx == NULL) {
                                goto stage_cleanup;
                            }
                            memset(nx + m_cur, 0,
                                   (pad_len - m_cur) * sizeof(uint32_t));
                            x_cur[4U * rep + b] = nx;
                            if (!y_is_fq) {
                                uint32_t *ny = (uint32_t *)realloc(
                                    y_cur[4U * rep + b],
                                    pad_len * sizeof(uint32_t));
                                if (ny == NULL) {
                                    goto stage_cleanup;
                                }
                                memset(
                                    ny + m_cur, 0,
                                    (pad_len - m_cur) * sizeof(uint32_t));
                                y_cur[4U * rep + b] = ny;
                            }
                        }
                    }
                }
                if (y_is_fq) {
                    y_cfs_fq =
                        (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                    if (y_cfs_fq == NULL) {
                        goto stage_cleanup;
                    }
                }
                for (rep = 0U; rep < num_reps; rep++) {
                    if (mpc_coset_reduce_ip(
                            local_c + rep * num_j, &x_cur[4U * rep],
                            y_is_fq, y_fq_cur, m_cur, y_cfs_fq,
                            &y_cur[4U * rep], eff_k, m_next) != 0) {
                        goto stage_cleanup;
                    }
                }
                if (y_is_fq && tr_mut != NULL) {
                    free(tr_mut->y_vec);
                    tr_mut->y_vec = NULL;
                    y_fq_cur = NULL;
                }
            }
            SPROF_ACC(SPROF_VER_NTT_EXTRAP, pt_stg);
        } else {
            x_pad = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
            x_ext = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
            if (!x_pad || !x_ext) {
                goto stage_cleanup;
            }
            if (!y_is_fq) {
                y_pad4 =
                    (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
                y_ext4 =
                    (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
                if (!y_pad4 || !y_ext4) {
                    goto stage_cleanup;
                }
            }
            for (rep = 0U; rep < num_reps; rep++) {
                for (b = 0U; b < 4U; b++) {
                    x_pad[4U * rep + b] =
                        (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                    x_ext[4U * rep + b] =
                        (uint32_t *)malloc(ext_len * sizeof(uint32_t));
                    if (!x_pad[4U * rep + b] || !x_ext[4U * rep + b]) {
                        goto stage_cleanup;
                    }
                    if (!y_is_fq) {
                        y_pad4[4U * rep + b] =
                            (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                        y_ext4[4U * rep + b] =
                            (uint32_t *)malloc(ext_len * sizeof(uint32_t));
                        if (!y_pad4[4U * rep + b] ||
                            !y_ext4[4U * rep + b]) {
                            goto stage_cleanup;
                        }
                    }
                }
            }
            if (y_is_fq) {
                y_pad_fq = (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                y_ext_fq = (uint32_t *)malloc(ext_len * sizeof(uint32_t));
                if (!y_pad_fq || !y_ext_fq) {
                    goto stage_cleanup;
                }
                memcpy(y_pad_fq, y_fq_cur, m_cur * sizeof(uint32_t));
                if (tr_mut != NULL) {
                    free(tr_mut->y_vec);
                    tr_mut->y_vec = NULL;
                    y_fq_cur = NULL;
                }
                if (pad_len > m_cur) {
                    memset(y_pad_fq + m_cur, 0,
                           (pad_len - m_cur) * sizeof(uint32_t));
                }
                if (fq_seq_extrapolate_vec(y_ext_fq, y_pad_fq, eff_k,
                                           m_next) != 0) {
                    goto stage_cleanup;
                }
            }

            for (rep = 0U; rep < num_reps; rep++) {
                fq4_t *lc_r = local_c + rep * num_j;
                for (b = 0U; b < 4U; b++) {
                    memcpy(x_pad[4U * rep + b], x_cur[4U * rep + b],
                           m_cur * sizeof(uint32_t));
                    free(x_cur[4U * rep + b]);
                    x_cur[4U * rep + b] = NULL;
                    if (pad_len > m_cur) {
                        memset(x_pad[4U * rep + b] + m_cur, 0,
                               (pad_len - m_cur) * sizeof(uint32_t));
                    }
                    if (fq_seq_extrapolate_vec(x_ext[4U * rep + b],
                                               x_pad[4U * rep + b], eff_k,
                                               m_next) != 0) {
                        goto stage_cleanup;
                    }
                }
                if (!y_is_fq) {
                    for (b = 0U; b < 4U; b++) {
                        memcpy(y_pad4[4U * rep + b], y_cur[4U * rep + b],
                               m_cur * sizeof(uint32_t));
                        free(y_cur[4U * rep + b]);
                        y_cur[4U * rep + b] = NULL;
                        if (pad_len > m_cur) {
                            memset(y_pad4[4U * rep + b] + m_cur, 0,
                                   (pad_len - m_cur) * sizeof(uint32_t));
                        }
                        if (fq_seq_extrapolate_vec(y_ext4[4U * rep + b],
                                                   y_pad4[4U * rep + b],
                                                   eff_k, m_next) != 0) {
                            goto stage_cleanup;
                        }
                    }
                }
                for (j = 0U; j < eff_k - 1U; j++) {
                    const uint32_t *fx[4] = {
                        x_pad[4U * rep + 0U] + j * m_next,
                        x_pad[4U * rep + 1U] + j * m_next,
                        x_pad[4U * rep + 2U] + j * m_next,
                        x_pad[4U * rep + 3U] + j * m_next};
                    const uint32_t *fx_ext[4] = {
                        x_ext[4U * rep + 0U] + j * m_next,
                        x_ext[4U * rep + 1U] + j * m_next,
                        x_ext[4U * rep + 2U] + j * m_next,
                        x_ext[4U * rep + 3U] + j * m_next};
                    if (y_is_fq) {
                        lc_r[j] = fq4_soa_dot_fq(fx, y_pad_fq + j * m_next,
                                                 m_next);
                        lc_r[eff_k - 1U + j] = fq4_soa_dot_fq(
                            fx_ext, y_ext_fq + j * m_next, m_next);
                    } else {
                        const uint32_t *gy[4] = {
                            y_pad4[4U * rep + 0U] + j * m_next,
                            y_pad4[4U * rep + 1U] + j * m_next,
                            y_pad4[4U * rep + 2U] + j * m_next,
                            y_pad4[4U * rep + 3U] + j * m_next};
                        const uint32_t *gy_ext[4] = {
                            y_ext4[4U * rep + 0U] + j * m_next,
                            y_ext4[4U * rep + 1U] + j * m_next,
                            y_ext4[4U * rep + 2U] + j * m_next,
                            y_ext4[4U * rep + 3U] + j * m_next};
                        lc_r[j] = fq4_soa_dot_fq4(fx, gy, m_next);
                        lc_r[eff_k - 1U + j] =
                            fq4_soa_dot_fq4(fx_ext, gy_ext, m_next);
                    }
                }
            }
            SPROF_ACC(SPROF_VER_BLOCK_IP, pt_stg);
        }

        ver_scratch_release(&holding_slot);

        if (verify_direct_ip_round(
                party, resh_c, local_c, tot_j, num_reps,
                first_prod_round ? check_digest : 0, my_digests,
                first_prod_round ? has_kings : 0, my_king_chk) != MPC_OK) {
            goto stage_cleanup;
        }
        first_prod_round = 0;

        if (mpc_open_direct_fq4(party, s_coins,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto stage_cleanup;
        }
        coin_stg++;
        SPROF_ACC(SPROF_VER_DIRECT_RESH, pt_stg);

        if (use_ntt) {
            uint32_t *nodes =
                (uint32_t *)malloc((2U * eff_k - 1U) * sizeof(uint32_t));
            if (nodes == NULL) {
                goto stage_cleanup;
            }
            fq_coset_nodes(nodes, NULL, eff_k);
            for (rep = 0U; rep < num_reps; rep++) {
                for (j = 0U; j < eff_k; j++) {
                    if (fq4_eq(s_coins[rep], fq4_from_fq(nodes[j]))) {
                        free(nodes);
                        goto stage_cleanup;
                    }
                }
            }
            free(nodes);

            if (recomp_lvl0 && lvl == 0U) {
                static const uint32_t one4[4] = {1U, 0U, 0U, 0U};
                uint32_t dummy_z[4];
                uint32_t *tmp_x[4] = {NULL, NULL, NULL, NULL};
                fq4_t *dummy_c = (fq4_t *)malloc(num_j * sizeof(fq4_t));
                int rok = 1;

                ver_scratch_acquire(&holding_slot, throttle_scratch);
                y_cfs_fq = (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                for (b = 0U; b < 4U; b++) {
                    tmp_x[b] =
                        (uint32_t *)malloc(pad_len * sizeof(uint32_t));
                    if (tmp_x[b] == NULL) {
                        rok = 0;
                    }
                }
                if (rok && dummy_c != NULL && y_cfs_fq != NULL) {
                    for (rep = 0U; rep < num_reps; rep++) {
                        const fq4_t *rc_r = resh_c + rep * num_j;
                        fq4_t sum_lo = fq4_zero();
                        const uint32_t *xc_const[4];

                        if (pad_len > m_cur) {
                            for (b = 0U; b < 4U; b++) {
                                memset(
                                    tmp_x[b] + m_cur, 0,
                                    (pad_len - m_cur) * sizeof(uint32_t));
                            }
                        }
                        fq4_delin_scalars(tmp_x, dummy_z, one4,
                                          r_coins[rep].c, tr_mut->x_vec,
                                          tr_mut->x_vec, m_cur, NULL);
                        if (mpc_coset_reduce_ip(
                                dummy_c, tmp_x, 1, tr_mut->y_vec, m_cur,
                                y_cfs_fq, NULL, eff_k, m_next) != 0) {
                            rok = 0;
                            break;
                        }
                        xc_const[0] = tmp_x[0];
                        xc_const[1] = tmp_x[1];
                        xc_const[2] = tmp_x[2];
                        xc_const[3] = tmp_x[3];
                        if (fq4_eval_poly_vec(&x_next[4U * rep], xc_const,
                                              eff_k, m_next,
                                              s_coins[rep]) != 0 ||
                            fq_eval_poly_vec_at_fq4(
                                &y_next[4U * rep], y_cfs_fq, eff_k, m_next,
                                s_coins[rep]) != 0) {
                            rok = 0;
                            break;
                        }
                        for (j = 0U; j < eff_k - 1U; j++) {
                            all_c[j] = rc_r[j];
                            all_c[eff_k + j] = rc_r[eff_k - 1U + j];
                            sum_lo = fq4_add(sum_lo, rc_r[j]);
                        }
                        all_c[eff_k - 1U] = fq4_sub(z_cur[rep], sum_lo);
                        z_cur[rep] = fq4_coset_bary_eval(all_c, eff_k,
                                                         s_coins[rep]);
                    }
                } else {
                    rok = 0;
                }
                for (b = 0U; b < 4U; b++) {
                    free(tmp_x[b]);
                }
                free(dummy_c);
                free(y_cfs_fq);
                y_cfs_fq = NULL;
                free(tr_mut->x_vec);
                tr_mut->x_vec = NULL;
                free(tr_mut->y_vec);
                tr_mut->y_vec = NULL;
                y_fq_cur = NULL;
                ver_scratch_release(&holding_slot);
                if (!rok) {
                    goto stage_cleanup;
                }
            } else {
                for (rep = 0U; rep < num_reps; rep++) {
                    const fq4_t *rc_r = resh_c + rep * num_j;
                    fq4_t sum_lo = fq4_zero();
                    const uint32_t *xc_const[4] = {
                        x_cur[4U * rep + 0U], x_cur[4U * rep + 1U],
                        x_cur[4U * rep + 2U], x_cur[4U * rep + 3U]};

                    for (j = 0U; j < eff_k - 1U; j++) {
                        all_c[j] = rc_r[j];
                        all_c[eff_k + j] = rc_r[eff_k - 1U + j];
                        sum_lo = fq4_add(sum_lo, rc_r[j]);
                    }
                    all_c[eff_k - 1U] = fq4_sub(z_cur[rep], sum_lo);

                    if (fq4_eval_poly_vec(&x_next[4U * rep], xc_const,
                                          eff_k, m_next,
                                          s_coins[rep]) != 0) {
                        goto stage_cleanup;
                    }
                    if (y_is_fq) {
                        if (fq_eval_poly_vec_at_fq4(
                                &y_next[4U * rep], y_cfs_fq, eff_k, m_next,
                                s_coins[rep]) != 0) {
                            goto stage_cleanup;
                        }
                    } else {
                        const uint32_t *yc_const[4] = {
                            y_cur[4U * rep + 0U], y_cur[4U * rep + 1U],
                            y_cur[4U * rep + 2U], y_cur[4U * rep + 3U]};
                        if (fq4_eval_poly_vec(&y_next[4U * rep], yc_const,
                                              eff_k, m_next,
                                              s_coins[rep]) != 0) {
                            goto stage_cleanup;
                        }
                    }
                    z_cur[rep] =
                        fq4_coset_bary_eval(all_c, eff_k, s_coins[rep]);
                }
            }
        } else {
            for (rep = 0U; rep < num_reps; rep++) {
                const fq4_t *rc_r = resh_c + rep * num_j;
                fq4_t sum_lo = fq4_zero();
                const uint32_t *xp_const[4] = {
                    x_pad[4U * rep + 0U], x_pad[4U * rep + 1U],
                    x_pad[4U * rep + 2U], x_pad[4U * rep + 3U]};

                for (j = 0U; j < eff_k; j++) {
                    if (fq4_eq(s_coins[rep], fq4_from_fq((uint32_t)j))) {
                        goto stage_cleanup;
                    }
                }
                for (j = 0U; j < eff_k - 1U; j++) {
                    all_c[j] = rc_r[j];
                    all_c[eff_k + j] = rc_r[eff_k - 1U + j];
                    sum_lo = fq4_add(sum_lo, rc_r[j]);
                }
                all_c[eff_k - 1U] = fq4_sub(z_cur[rep], sum_lo);

                if (fq4_seq_eval_vec(&x_next[4U * rep], xp_const, eff_k,
                                     m_next, s_coins[rep]) != 0) {
                    goto stage_cleanup;
                }
                if (y_is_fq) {
                    if (fq_seq_eval_vec_at_fq4(&y_next[4U * rep], y_pad_fq,
                                               eff_k, m_next,
                                               s_coins[rep]) != 0) {
                        goto stage_cleanup;
                    }
                } else {
                    const uint32_t *yp_const[4] = {
                        y_pad4[4U * rep + 0U], y_pad4[4U * rep + 1U],
                        y_pad4[4U * rep + 2U], y_pad4[4U * rep + 3U]};
                    if (fq4_seq_eval_vec(&y_next[4U * rep], yp_const,
                                         eff_k, m_next,
                                         s_coins[rep]) != 0) {
                        goto stage_cleanup;
                    }
                }
                if (fq4_seq_eval_scalar(&z_cur[rep], all_c,
                                        2U * eff_k - 2U,
                                        s_coins[rep]) != 0) {
                    goto stage_cleanup;
                }
            }
        }

        SPROF_ACC(SPROF_VER_FOLD_EVAL, pt_stg);
        for (b = 0U; b < 4U * num_reps; b++) {
            free(x_cur[b]);
            x_cur[b] = x_next[b];
            x_next[b] = NULL;
            free(y_cur[b]);
            y_cur[b] = y_next[b];
            y_next[b] = NULL;
        }
        y_is_fq = 0;
        m_cur = m_next;
        stage_ok = 1;

    stage_cleanup:
        ver_scratch_release(&holding_slot);
        if (x_pad != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(x_pad[b]);
            }
            free(x_pad);
        }
        if (x_ext != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(x_ext[b]);
            }
            free(x_ext);
        }
        if (y_pad4 != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(y_pad4[b]);
            }
            free(y_pad4);
        }
        if (y_ext4 != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(y_ext4[b]);
            }
            free(y_ext4);
        }
        if (x_next != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(x_next[b]);
            }
            free(x_next);
        }
        if (y_next != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(y_next[b]);
            }
            free(y_next);
        }
        free(y_pad_fq);
        free(y_ext_fq);
        free(y_cfs_fq);
        free(local_c);
        free(resh_c);
        free(all_c);
        free(s_coins);
        if (!stage_ok) {
            goto cleanup;
        }
    }

    /* Terminal check (pi_RandomizeCheck[h] x `num_reps`, 1 <= h <= eff_k).
     */
    {
        SPROF_DECL(pt_term);
        size_t h = m_cur;
        size_t tot_t = num_reps * 2U * h;
        fq4_t *a_term =
            (fq4_t *)malloc(num_reps * (h + 1U) * sizeof(fq4_t));
        fq4_t *b_term =
            (fq4_t *)malloc(num_reps * (h + 1U) * sizeof(fq4_t));
        fq4_t *a_ext = (fq4_t *)malloc(h * sizeof(fq4_t));
        fq4_t *b_ext = (fq4_t *)malloc(h * sizeof(fq4_t));
        fq4_t *local_t = (fq4_t *)malloc(tot_t * sizeof(fq4_t));
        fq4_t *resh_t = (fq4_t *)malloc(tot_t * sizeof(fq4_t));
        fq4_t *all_t = (fq4_t *)malloc((2U * h + 1U) * sizeof(fq4_t));
        fq4_t *s_terms = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        fq4_t *final_sh = (fq4_t *)malloc(3U * num_reps * sizeof(fq4_t));
        fq4_t *final_open = (fq4_t *)malloc(3U * num_reps * sizeof(fq4_t));
        uint64_t term_fail_mask = 0ULL;
        size_t j;
        int term_ok = 0;

        if (!a_term || !b_term || !a_ext || !b_ext || !local_t ||
            !resh_t || !all_t || !s_terms || !final_sh || !final_open) {
            goto term_cleanup;
        }

        for (rep = 0U; rep < num_reps; rep++) {
            fq4_t *at_r = a_term + rep * (h + 1U);
            fq4_t *bt_r = b_term + rep * (h + 1U);
            fq4_t *lt_r = local_t + rep * 2U * h;

            at_r[0] = vpool->mask_a0[rep];
            bt_r[0] = vpool->mask_b0[rep];
            for (j = 0U; j < h; j++) {
                at_r[j + 1U].c[0] = x_cur[4U * rep + 0U][j];
                at_r[j + 1U].c[1] = x_cur[4U * rep + 1U][j];
                at_r[j + 1U].c[2] = x_cur[4U * rep + 2U][j];
                at_r[j + 1U].c[3] = x_cur[4U * rep + 3U][j];
                if (y_is_fq) {
                    bt_r[j + 1U] = fq4_from_fq(y_fq_cur[j]);
                } else {
                    bt_r[j + 1U].c[0] = y_cur[4U * rep + 0U][j];
                    bt_r[j + 1U].c[1] = y_cur[4U * rep + 1U][j];
                    bt_r[j + 1U].c[2] = y_cur[4U * rep + 2U][j];
                    bt_r[j + 1U].c[3] = y_cur[4U * rep + 3U][j];
                }
            }

            if (fq4_seq_extrapolate_scalars_pair(a_ext, b_ext, at_r, bt_r,
                                                 h) != 0) {
                goto term_cleanup;
            }
            for (j = 0U; j < h; j++) {
                lt_r[j] = fq4_mul(at_r[j], bt_r[j]);
                lt_r[h + j] = fq4_mul(a_ext[j], b_ext[j]);
            }
        }

        if (verify_direct_ip_round(
                party, resh_t, local_t, tot_t, num_reps,
                first_prod_round ? check_digest : 0, my_digests,
                first_prod_round ? has_kings : 0, my_king_chk) != MPC_OK) {
            goto term_cleanup;
        }

        if (mpc_open_direct_fq4(party, s_terms,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto term_cleanup;
        }
        coin_stg++;

        for (rep = 0U; rep < num_reps; rep++) {
            const fq4_t *at_r = a_term + rep * (h + 1U);
            const fq4_t *bt_r = b_term + rep * (h + 1U);
            const fq4_t *rt_r = resh_t + rep * 2U * h;
            fq4_t sum_1_to_hm1 = fq4_zero();

            for (j = 0U; j <= h; j++) {
                if (fq4_eq(s_terms[rep], fq4_from_fq((uint32_t)j))) {
                    goto term_cleanup;
                }
            }

            all_t[0] = rt_r[0];
            for (j = 1U; j < h; j++) {
                all_t[j] = rt_r[j];
                sum_1_to_hm1 = fq4_add(sum_1_to_hm1, rt_r[j]);
            }
            all_t[h] = fq4_sub(z_cur[rep], sum_1_to_hm1);
            for (j = 0U; j < h; j++) {
                all_t[h + 1U + j] = rt_r[h + j];
            }

            if (fq4_seq_eval_scalar(&final_sh[3U * rep + 0U], at_r, h,
                                    s_terms[rep]) != 0 ||
                fq4_seq_eval_scalar(&final_sh[3U * rep + 1U], bt_r, h,
                                    s_terms[rep]) != 0 ||
                fq4_seq_eval_scalar(&final_sh[3U * rep + 2U], all_t,
                                    2U * h, s_terms[rep]) != 0) {
                goto term_cleanup;
            }
        }

        if (mpc_open_direct_fq4(party, final_open, final_sh,
                                3U * num_reps) != MPC_OK) {
            goto term_cleanup;
        }

        for (rep = 0U; rep < num_reps; rep++) {
            if (!fq4_eq(fq4_mul(final_open[3U * rep + 0U],
                                final_open[3U * rep + 1U]),
                        final_open[3U * rep + 2U])) {
                size_t bit = (rep < 63U) ? rep : 63U;
                term_fail_mask |= (1ULL << bit);
            }
        }
        party->last_verify_fail_mask |= term_fail_mask;
        if (term_fail_mask != 0ULL) {
            goto term_cleanup;
        }
        SPROF_ACC(SPROF_VER_TERMINAL, pt_term);
        term_ok = 1;

    term_cleanup:
        free(a_term);
        free(b_term);
        free(a_ext);
        free(b_ext);
        free(local_t);
        free(resh_t);
        free(all_t);
        free(s_terms);
        free(final_sh);
        free(final_open);
        if (!term_ok) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    ver_scratch_release(&holding_slot);
    if (owns_vpool) {
        mpc_verify_pool_free(&auto_vpool);
    }
    if (x_cur != NULL) {
        for (b = 0U; b < 4U * num_reps; b++) {
            free(x_cur[b]);
        }
        free(x_cur);
    }
    if (y_cur != NULL) {
        for (b = 0U; b < 4U * num_reps; b++) {
            free(y_cur[b]);
        }
        free(y_cur);
    }
    free(r_coins);
    free(my_digests);
    free(my_king_chk);
    free(z_cur);
    return rc;
}

static int mpc_verify_impl(mpc_party_t *party, const mpc_transcript_t *tr,
                           mpc_transcript_t *tr_mut, size_t kappa,
                           const mpc_verify_pool_t *vpool)
{
    size_t eff_k = (kappa == 0U) ? MPC_DEFAULT_KAPPA : kappa;
    size_t num_reps;
    size_t l_red;
    size_t m_cur;
    size_t m_next0;
    int is_tiled = 0;
    int has_kings = 0;
    int check_digest;
    int first_prod_round = 1;
    mpc_verify_pool_t auto_vpool;
    int owns_vpool = 0;
    mpc_transcript_t temp_flat_tr;
    int owns_temp_flat = 0;
    fq4_t *r_coins = NULL;
    fq4_t *my_digests = NULL;
    fq4_t *my_king_chk = NULL;
    fq4_t *z_cur = NULL;
    uint32_t **x_cur = NULL;
    uint32_t **y_cur = NULL;
    size_t coin_stg = 0U;
    size_t rep, k, b, lvl;
    int rc = MPC_ABORT;

    memset(&auto_vpool, 0, sizeof(auto_vpool));
    memset(&temp_flat_tr, 0, sizeof(temp_flat_tr));

    if (party == NULL || tr == NULL || eff_k < 2U) {
        return MPC_ABORT;
    }
    if (mpc_get_verify_legacy()) {
        return mpc_verify_impl_legacy(party, tr, tr_mut, kappa, vpool);
    }
    party->last_verify_fail_mask = 0ULL;
    if (tr->num_gates == 0U) {
        return MPC_OK;
    }

    m_cur = tr->total_vec_len;
    l_red = mpc_verify_num_reductions(m_cur, eff_k);
    if (l_red == 0U || !mpc_is_ntt_kappa(eff_k)) {
        return mpc_verify_impl_legacy(party, tr, tr_mut, kappa, vpool);
    }

    m_next0 = (m_cur + eff_k - 1U) / eff_k;
    if (tr->tile_kappa != 0U) {
        if (tr->tile_kappa == eff_k && tr->tile_m_next == m_next0 &&
            m_cur <= tr->tile_expected_len) {
            is_tiled = 1;
        } else if (tr_mut != NULL) {
            if (tr_untile_in_place(tr_mut) != MPC_OK) {
                return MPC_ABORT;
            }
            tr = tr_mut;
            is_tiled = 0;
        } else {
            size_t ncap = (m_cur < 64U) ? 64U : m_cur;
            temp_flat_tr = *tr;
            temp_flat_tr.x_vec =
                (uint32_t *)malloc(ncap * sizeof(uint32_t));
            temp_flat_tr.y_vec =
                (uint32_t *)malloc(ncap * sizeof(uint32_t));
            if (!temp_flat_tr.x_vec || !temp_flat_tr.y_vec) {
                free(temp_flat_tr.x_vec);
                free(temp_flat_tr.y_vec);
                return MPC_ABORT;
            }
            tr_untile_copy(temp_flat_tr.x_vec, temp_flat_tr.y_vec, tr);
            temp_flat_tr.vec_cap = ncap;
            temp_flat_tr.tile_kappa = 0U;
            temp_flat_tr.tile_m_next = 0U;
            temp_flat_tr.tile_count = 0U;
            temp_flat_tr.tile_expected_len = 0U;
            owns_temp_flat = 1;
            tr = &temp_flat_tr;
            is_tiled = 0;
        }
    }

    num_reps = mpc_party_get_verify_reps(party);
    check_digest = (tr->num_dn_scalars > 0U) ? 1 : 0;
    for (k = 0U; k < party->n; k++) {
        if (tr->king_counts[k] > 0U) {
            has_kings = 1;
            break;
        }
    }

    if (vpool == NULL) {
        int saved_rec = party->record_dealings;
        party->record_dealings = 0;
        if (mpc_verify_pool_gen(party, &auto_vpool, m_cur, eff_k,
                                has_kings) != MPC_OK) {
            party->record_dealings = saved_rec;
            goto cleanup;
        }
        party->record_dealings = saved_rec;
        owns_vpool = 1;
        vpool = &auto_vpool;
    } else if (vpool->num_reps != num_reps ||
               vpool->coins_per_rep < l_red + 2U ||
               vpool->coin_shares == NULL || vpool->mask_a0 == NULL ||
               vpool->mask_b0 == NULL ||
               (has_kings &&
                (!vpool->has_king_masks || vpool->king_masks == NULL))) {
        goto cleanup;
    }

    r_coins = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    my_digests = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    z_cur = (fq4_t *)calloc(num_reps, sizeof(fq4_t));
    x_cur = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
    y_cur = (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
    if (has_kings) {
        my_king_chk = (fq4_t *)calloc(num_reps * party->n, sizeof(fq4_t));
    }
    if (!r_coins || !my_digests || !z_cur || !x_cur || !y_cur ||
        (has_kings && !my_king_chk)) {
        goto cleanup;
    }

    /* Verifier Round 1: open coins and compute scalar z_cur, digests, and
     * king degree-check linear combinations without allocating x_cur. */
    {
        SPROF_DECL(pt_ver);
        static const uint32_t one4[4] = {1U, 0U, 0U, 0U};

        if (mpc_open_direct_fq4(party, r_coins,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto cleanup;
        }
        coin_stg++;

        for (rep = 0U; rep < num_reps; rep++) {
            fq4_pow_dot_fq(z_cur[rep].c, one4, r_coins[rep].c, tr->z_vec,
                           tr->num_gates, NULL);
        }

        if (check_digest) {
            for (rep = 0U; rep < num_reps; rep++) {
                fq4_pow_dot_fq(my_digests[rep].c, one4, r_coins[rep].c,
                               tr->dn_scalars, tr->num_dn_scalars, NULL);
            }
        }

        if (has_kings) {
            for (rep = 0U; rep < num_reps; rep++) {
                const fq4_t *km_r =
                    &vpool->king_masks[rep * SHAMIR_MAX_PARTIES];
                fq4_t *dst_r = my_king_chk + rep * party->n;
                for (k = 0U; k < party->n; k++) {
                    fq4_t comb = km_r[k];
                    if (tr->king_counts[k] > 0U) {
                        fq4_t dot;
                        fq4_pow_dot_fq(dot.c, r_coins[rep].c,
                                       r_coins[rep].c, tr->king_shares[k],
                                       tr->king_counts[k], NULL);
                        comb = fq4_add(comb, dot);
                    }
                    dst_r[k] = comb;
                }
            }
        }

        if (tr_mut != NULL) {
            if (tr_mut->num_gates == m_cur) {
                free(tr_mut->gate_offsets);
                tr_mut->gate_offsets = NULL;
            }
            wipe_free_u32(&tr_mut->z_vec, tr_mut->gate_cap);
            free(tr_mut->dn_scalars);
            tr_mut->dn_scalars = NULL;
            for (k = 0U; k < SHAMIR_MAX_PARTIES; k++) {
                wipe_free_u32(&tr_mut->king_shares[k],
                              tr_mut->king_caps[k]);
                tr_mut->king_counts[k] = 0U;
                tr_mut->king_caps[k] = 0U;
            }
        }
        SPROF_ACC(SPROF_VER_DELIN, pt_ver);
    }

    /* Dimension-reduction loop: level 0 streams directly from base-field
     * transcript tiles; higher levels operate on folded m_next vectors. */
    for (lvl = 0U; lvl < l_red; lvl++) {
        SPROF_DECL(pt_stg);
        size_t m_next = (m_cur + eff_k - 1U) / eff_k;
        size_t pad_len = eff_k * m_next;
        size_t num_j = 2U * (eff_k - 1U);
        size_t tot_j = num_reps * num_j;
        uint32_t **x_next =
            (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
        uint32_t **y_next =
            (uint32_t **)calloc(4U * num_reps, sizeof(uint32_t *));
        fq4_t *local_c = (fq4_t *)malloc(tot_j * sizeof(fq4_t));
        fq4_t *resh_c = (fq4_t *)malloc(tot_j * sizeof(fq4_t));
        fq4_t *all_c = (fq4_t *)malloc((2U * eff_k - 1U) * sizeof(fq4_t));
        fq4_t *s_coins = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        uint32_t *nodes =
            (uint32_t *)malloc((2U * eff_k - 1U) * sizeof(uint32_t));
        size_t j;
        int stage_ok = 0;

        if (!x_next || !y_next || !local_c || !resh_c || !all_c ||
            !s_coins || !nodes) {
            goto stage_cleanup;
        }
        for (rep = 0U; rep < num_reps; rep++) {
            for (b = 0U; b < 4U; b++) {
                x_next[4U * rep + b] =
                    (uint32_t *)malloc(m_next * sizeof(uint32_t));
                y_next[4U * rep + b] =
                    (uint32_t *)malloc(m_next * sizeof(uint32_t));
                if (!x_next[4U * rep + b] || !y_next[4U * rep + b]) {
                    goto stage_cleanup;
                }
            }
        }

        if (lvl == 0U) {
            if (mpc_coset_reduce_lvl0(local_c, r_coins, num_reps, tr,
                                      is_tiled, eff_k, m_cur,
                                      m_next) != 0) {
                goto stage_cleanup;
            }
        } else {
            if (pad_len > m_cur) {
                for (b = 0U; b < 4U * num_reps; b++) {
                    uint32_t *nx = (uint32_t *)realloc(
                        x_cur[b], pad_len * sizeof(uint32_t));
                    uint32_t *ny;
                    if (nx == NULL) {
                        goto stage_cleanup;
                    }
                    memset(nx + m_cur, 0,
                           (pad_len - m_cur) * sizeof(uint32_t));
                    x_cur[b] = nx;
                    ny = (uint32_t *)realloc(y_cur[b],
                                             pad_len * sizeof(uint32_t));
                    if (ny == NULL) {
                        goto stage_cleanup;
                    }
                    memset(ny + m_cur, 0,
                           (pad_len - m_cur) * sizeof(uint32_t));
                    y_cur[b] = ny;
                }
            }
            for (rep = 0U; rep < num_reps; rep++) {
                if (mpc_coset_reduce_ip(local_c + rep * num_j,
                                        &x_cur[4U * rep], 0, NULL, m_cur,
                                        NULL, &y_cur[4U * rep], eff_k,
                                        m_next) != 0) {
                    goto stage_cleanup;
                }
            }
        }
#ifdef SIEVE_PROFILE
        if (lvl > 0U) {
            g_sieve_prof_cycles[SPROF_VER_NTT_L1] +=
                sieve_prof_cpu_tsc() - pt_stg;
        }
#endif
        SPROF_ACC(SPROF_VER_NTT_EXTRAP, pt_stg);

        if (verify_direct_ip_round(
                party, resh_c, local_c, tot_j, num_reps,
                first_prod_round ? check_digest : 0, my_digests,
                first_prod_round ? has_kings : 0, my_king_chk) != MPC_OK) {
            goto stage_cleanup;
        }
        first_prod_round = 0;

        if (mpc_open_direct_fq4(party, s_coins,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto stage_cleanup;
        }
        coin_stg++;
        SPROF_ACC(SPROF_VER_DIRECT_RESH, pt_stg);

        fq_coset_nodes(nodes, NULL, eff_k);
        for (rep = 0U; rep < num_reps; rep++) {
            for (j = 0U; j < eff_k; j++) {
                if (fq4_eq(s_coins[rep], fq4_from_fq(nodes[j]))) {
                    goto stage_cleanup;
                }
            }
        }

        if (lvl == 0U) {
            if (mpc_fold_lvl0_lagrange(
                    x_next, y_next, z_cur, resh_c, r_coins, s_coins,
                    num_reps, tr, is_tiled, eff_k, m_cur, m_next) != 0) {
                goto stage_cleanup;
            }
            if (tr_mut != NULL) {
                free(tr_mut->gate_offsets);
                tr_mut->gate_offsets = NULL;
                wipe_free_u32(&tr_mut->x_vec, tr_mut->vec_cap);
                wipe_free_u32(&tr_mut->y_vec, tr_mut->vec_cap);
            }
            if (owns_temp_flat) {
                free(temp_flat_tr.x_vec);
                free(temp_flat_tr.y_vec);
                temp_flat_tr.x_vec = NULL;
                temp_flat_tr.y_vec = NULL;
                owns_temp_flat = 0;
            }
        } else {
            for (rep = 0U; rep < num_reps; rep++) {
                const fq4_t *rc_r = resh_c + rep * num_j;
                fq4_t sum_lo = fq4_zero();
                const uint32_t *xc_const[4] = {
                    x_cur[4U * rep + 0U], x_cur[4U * rep + 1U],
                    x_cur[4U * rep + 2U], x_cur[4U * rep + 3U]};
                const uint32_t *yc_const[4] = {
                    y_cur[4U * rep + 0U], y_cur[4U * rep + 1U],
                    y_cur[4U * rep + 2U], y_cur[4U * rep + 3U]};

                for (j = 0U; j < eff_k - 1U; j++) {
                    all_c[j] = rc_r[j];
                    all_c[eff_k + j] = rc_r[eff_k - 1U + j];
                    sum_lo = fq4_add(sum_lo, rc_r[j]);
                }
                all_c[eff_k - 1U] = fq4_sub(z_cur[rep], sum_lo);

                if (fq4_eval_poly_vec(&x_next[4U * rep], xc_const, eff_k,
                                      m_next, s_coins[rep]) != 0 ||
                    fq4_eval_poly_vec(&y_next[4U * rep], yc_const, eff_k,
                                      m_next, s_coins[rep]) != 0) {
                    goto stage_cleanup;
                }
                z_cur[rep] =
                    fq4_coset_bary_eval(all_c, eff_k, s_coins[rep]);
            }
        }
#ifdef SIEVE_PROFILE
        if (lvl > 0U) {
            g_sieve_prof_cycles[SPROF_VER_FOLD_L1] +=
                sieve_prof_cpu_tsc() - pt_stg;
        }
#endif
        SPROF_ACC(SPROF_VER_FOLD_EVAL, pt_stg);

        for (b = 0U; b < 4U * num_reps; b++) {
            free(x_cur[b]);
            x_cur[b] = x_next[b];
            x_next[b] = NULL;
            free(y_cur[b]);
            y_cur[b] = y_next[b];
            y_next[b] = NULL;
        }
        m_cur = m_next;
        stage_ok = 1;

    stage_cleanup:
        if (x_next != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(x_next[b]);
            }
            free(x_next);
        }
        if (y_next != NULL) {
            for (b = 0U; b < 4U * num_reps; b++) {
                free(y_next[b]);
            }
            free(y_next);
        }
        free(local_c);
        free(resh_c);
        free(all_c);
        free(s_coins);
        free(nodes);
        if (!stage_ok) {
            goto cleanup;
        }
    }

    /* Terminal check (pi_RandomizeCheck[h] x `num_reps`, 1 <= h <= eff_k).
     */
    {
        SPROF_DECL(pt_term);
        size_t h = m_cur;
        size_t tot_t = num_reps * 2U * h;
        fq4_t *a_term =
            (fq4_t *)malloc(num_reps * (h + 1U) * sizeof(fq4_t));
        fq4_t *b_term =
            (fq4_t *)malloc(num_reps * (h + 1U) * sizeof(fq4_t));
        fq4_t *a_ext = (fq4_t *)malloc(h * sizeof(fq4_t));
        fq4_t *b_ext = (fq4_t *)malloc(h * sizeof(fq4_t));
        fq4_t *local_t = (fq4_t *)malloc(tot_t * sizeof(fq4_t));
        fq4_t *resh_t = (fq4_t *)malloc(tot_t * sizeof(fq4_t));
        fq4_t *all_t = (fq4_t *)malloc((2U * h + 1U) * sizeof(fq4_t));
        fq4_t *s_terms = (fq4_t *)malloc(num_reps * sizeof(fq4_t));
        fq4_t *final_sh = (fq4_t *)malloc(3U * num_reps * sizeof(fq4_t));
        fq4_t *final_open = (fq4_t *)malloc(3U * num_reps * sizeof(fq4_t));
        uint64_t term_fail_mask = 0ULL;
        size_t j;
        int term_ok = 0;

        if (!a_term || !b_term || !a_ext || !b_ext || !local_t ||
            !resh_t || !all_t || !s_terms || !final_sh || !final_open) {
            goto term_cleanup;
        }

        for (rep = 0U; rep < num_reps; rep++) {
            fq4_t *at_r = a_term + rep * (h + 1U);
            fq4_t *bt_r = b_term + rep * (h + 1U);
            fq4_t *lt_r = local_t + rep * 2U * h;

            at_r[0] = vpool->mask_a0[rep];
            bt_r[0] = vpool->mask_b0[rep];
            for (j = 0U; j < h; j++) {
                at_r[j + 1U].c[0] = x_cur[4U * rep + 0U][j];
                at_r[j + 1U].c[1] = x_cur[4U * rep + 1U][j];
                at_r[j + 1U].c[2] = x_cur[4U * rep + 2U][j];
                at_r[j + 1U].c[3] = x_cur[4U * rep + 3U][j];
                bt_r[j + 1U].c[0] = y_cur[4U * rep + 0U][j];
                bt_r[j + 1U].c[1] = y_cur[4U * rep + 1U][j];
                bt_r[j + 1U].c[2] = y_cur[4U * rep + 2U][j];
                bt_r[j + 1U].c[3] = y_cur[4U * rep + 3U][j];
            }

            if (fq4_seq_extrapolate_scalars_pair(a_ext, b_ext, at_r, bt_r,
                                                 h) != 0) {
                goto term_cleanup;
            }
            for (j = 0U; j < h; j++) {
                lt_r[j] = fq4_mul(at_r[j], bt_r[j]);
                lt_r[h + j] = fq4_mul(a_ext[j], b_ext[j]);
            }
        }

        if (verify_direct_ip_round(
                party, resh_t, local_t, tot_t, num_reps,
                first_prod_round ? check_digest : 0, my_digests,
                first_prod_round ? has_kings : 0, my_king_chk) != MPC_OK) {
            goto term_cleanup;
        }

        if (mpc_open_direct_fq4(party, s_terms,
                                &vpool->coin_shares[coin_stg * num_reps],
                                num_reps) != MPC_OK) {
            goto term_cleanup;
        }
        coin_stg++;

        for (rep = 0U; rep < num_reps; rep++) {
            const fq4_t *at_r = a_term + rep * (h + 1U);
            const fq4_t *bt_r = b_term + rep * (h + 1U);
            const fq4_t *rt_r = resh_t + rep * 2U * h;
            fq4_t sum_1_to_hm1 = fq4_zero();

            for (j = 0U; j <= h; j++) {
                if (fq4_eq(s_terms[rep], fq4_from_fq((uint32_t)j))) {
                    goto term_cleanup;
                }
            }

            all_t[0] = rt_r[0];
            for (j = 1U; j < h; j++) {
                all_t[j] = rt_r[j];
                sum_1_to_hm1 = fq4_add(sum_1_to_hm1, rt_r[j]);
            }
            all_t[h] = fq4_sub(z_cur[rep], sum_1_to_hm1);
            for (j = 0U; j < h; j++) {
                all_t[h + 1U + j] = rt_r[h + j];
            }

            if (fq4_seq_eval_scalar(&final_sh[3U * rep + 0U], at_r, h,
                                    s_terms[rep]) != 0 ||
                fq4_seq_eval_scalar(&final_sh[3U * rep + 1U], bt_r, h,
                                    s_terms[rep]) != 0 ||
                fq4_seq_eval_scalar(&final_sh[3U * rep + 2U], all_t,
                                    2U * h, s_terms[rep]) != 0) {
                goto term_cleanup;
            }
        }

        if (mpc_open_direct_fq4(party, final_open, final_sh,
                                3U * num_reps) != MPC_OK) {
            goto term_cleanup;
        }

        for (rep = 0U; rep < num_reps; rep++) {
            if (!fq4_eq(fq4_mul(final_open[3U * rep + 0U],
                                final_open[3U * rep + 1U]),
                        final_open[3U * rep + 2U])) {
                size_t bit = (rep < 63U) ? rep : 63U;
                term_fail_mask |= (1ULL << bit);
            }
        }
        party->last_verify_fail_mask |= term_fail_mask;
        if (term_fail_mask != 0ULL) {
            goto term_cleanup;
        }
        SPROF_ACC(SPROF_VER_TERMINAL, pt_term);
        term_ok = 1;

    term_cleanup:
        free(a_term);
        free(b_term);
        free(a_ext);
        free(b_ext);
        free(local_t);
        free(resh_t);
        free(all_t);
        free(s_terms);
        free(final_sh);
        free(final_open);
        if (!term_ok) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    if (owns_temp_flat) {
        free(temp_flat_tr.x_vec);
        free(temp_flat_tr.y_vec);
    }
    if (owns_vpool) {
        mpc_verify_pool_free(&auto_vpool);
    }
    if (x_cur != NULL) {
        for (b = 0U; b < 4U * num_reps; b++) {
            free(x_cur[b]);
        }
        free(x_cur);
    }
    if (y_cur != NULL) {
        for (b = 0U; b < 4U * num_reps; b++) {
            free(y_cur[b]);
        }
        free(y_cur);
    }
    free(r_coins);
    free(my_digests);
    free(my_king_chk);
    free(z_cur);
    return rc;
}

static int mpc_verify_body(mpc_party_t *party, const mpc_transcript_t *tr,
                           size_t kappa, const mpc_verify_pool_t *vpool)
{
    return mpc_verify_impl(party, tr, NULL, kappa, vpool);
}

int mpc_verify(mpc_party_t *party, const mpc_transcript_t *tr,
               size_t kappa, const mpc_verify_pool_t *vpool)
{
    SPROF_XBEGIN(SPROF_X_VERIFY, sp_t0);
    int sp_rc = mpc_verify_body(party, tr, kappa, vpool);
    SPROF_XEND(SPROF_X_VERIFY, sp_t0);
    return sp_rc;
}

static int mpc_verify_consume_body(mpc_party_t *party,
                                   mpc_transcript_t *tr, size_t kappa,
                                   const mpc_verify_pool_t *vpool)
{
    int rc = mpc_verify_impl(party, tr, tr, kappa, vpool);
    mpc_transcript_free(tr);
    return rc;
}

int mpc_verify_consume(mpc_party_t *party, mpc_transcript_t *tr,
                       size_t kappa, const mpc_verify_pool_t *vpool)
{
    SPROF_XBEGIN(SPROF_X_VERIFY, sp_t0);
    int sp_rc = mpc_verify_consume_body(party, tr, kappa, vpool);
    SPROF_XEND(SPROF_X_VERIFY, sp_t0);
    return sp_rc;
}
