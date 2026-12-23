/*
 * Baseline implementation of the Quorus 2.0 three-round virtual-lookup
 * threshold ML-DSA online signing variant (ePrint 2026/3044, Appendix J,
 * Procedure 27 and Protocol 28) with trusted-dealer preprocessing bundles.
 */

#include "baselines/quorus2/q2lut_online.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define Q2LUT_OMEGA_8192 1938117U
#define Q2LUT_RECV_STRIDE (Q2_D + 16U)
#define Q2LUT_DEALER_CHUNK_TESTS 64U

#define Q2LUT_BZ ((int32_t)(MLDSA_GAMMA1 - MLDSA_BETA))
#define Q2LUT_BW ((int32_t)(MLDSA_GAMMA2 - MLDSA_BETA))

#define Q2LUT_Y_BYTES (((23U * (size_t)Q2_Z) + 7U) / 8U)
#define Q2LUT_G_BYTES (((23U * (size_t)Q2_W) + 7U) / 8U)
#define Q2LUT_RTILDE_BYTES (((23U * (size_t)Q2_D) + 7U) / 8U)
#define Q2LUT_PHI_BYTES (((23U * (size_t)Q2_W) + 7U) / 8U)
#define Q2LUT_CHI_ELEMS ((size_t)Q2_D * (size_t)Q2LUT_CELLS)
#define Q2LUT_CHI_BYTES (((23U * Q2LUT_CHI_ELEMS) + 7U) / 8U)
#define Q2LUT_RHO_BYTES (((23U * (size_t)Q2_Z) + 7U) / 8U)
#define Q2LUT_Z2T_BYTES (((23U * (size_t)Q2_Z) + 7U) / 8U)

_Static_assert(((FQ_Q - 1U) % Q2LUT_NU) == 0U, "nu must divide q - 1");
_Static_assert((Q2LUT_NU & (Q2LUT_NU - 1U)) == 0U,
               "nu must be a power of two");
_Static_assert(Q2LUT_NU > 4U * (uint32_t)MLDSA_BETA + 1U,
               "nu must exceed 4 * beta + 1");
_Static_assert((uint64_t)Q2LUT_WINDOW_LEN *(uint64_t)(FQ_Q - 1U) <=
                   (uint64_t)UINT32_MAX,
               "per-test unreduced window sum must fit in uint32_t");
_Static_assert(8ULL * (uint64_t)Q2LUT_TOTAL_PEER_BYTES ==
                   46ULL * (uint64_t)Q2_D + 768ULL,
               "online wire bytes per peer must equal (46 * D + 768) / 8");
_Static_assert(
    (Q2LUT_Y_BYTES + Q2LUT_G_BYTES + Q2LUT_RTILDE_BYTES + Q2LUT_PHI_BYTES +
     Q2LUT_CHI_BYTES + Q2LUT_RHO_BYTES + Q2LUT_Z2T_BYTES) ==
        Q2LUT_BUNDLE_WIRE_BYTES,
    "section byte boundaries must sum to Q2LUT_BUNDLE_WIRE_BYTES");

static pthread_once_t g_q2lut_once = PTHREAD_ONCE_INIT;
static uint32_t g_q2lut_gen_pow[Q2_DELTA];

static void q2lut_store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void q2lut_store_le64(uint8_t out[8], uint64_t v)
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

static uint32_t q2lut_i64_to_fq(int64_t x)
{
    int64_t r = x % (int64_t)FQ_Q;
    if (r < 0) {
        r += (int64_t)FQ_Q;
    }
    return (uint32_t)r;
}

static uint32_t q2lut_pow_fq(uint32_t base, uint64_t exponent)
{
    uint32_t res = 1U;
    uint32_t cur = base;

    while (exponent > 0ULL) {
        if ((exponent & 1ULL) != 0ULL) {
            res = fq_mul(res, cur);
        }
        cur = fq_mul(cur, cur);
        exponent >>= 1U;
    }
    return res;
}

static void q2lut_init_once(void)
{
    uint32_t gen;
    size_t s;

    q2_init_tables();
    gen = q2_subgroup_generator();
    g_q2lut_gen_pow[0] = 1U;
    for (s = 1U; s < Q2_DELTA; s++) {
        g_q2lut_gen_pow[s] = fq_mul(g_q2lut_gen_pow[s - 1U], gen);
    }
}

static void q2lut_ensure_init(void)
{
    (void)pthread_once(&g_q2lut_once, q2lut_init_once);
}

/* -------------------------------------------------------------------------
 */
/* Virtual Lookup Primitives (Appendix J.1, Equations (52)-(56), Lemma 58)
 */
/* -------------------------------------------------------------------------
 */

void q2lut_edge_flags(int32_t x, int32_t b_bar, uint32_t *phi_plus_out,
                      uint32_t *phi_minus_out, uint32_t *phi_out)
{
    int32_t edge = b_bar - (int32_t)MLDSA_BETA;
    uint32_t phi_p = (x >= edge) ? 1U : 0U;
    uint32_t phi_m = (x <= -edge) ? 1U : 0U;

    if (phi_plus_out != NULL) {
        *phi_plus_out = phi_p;
    }
    if (phi_minus_out != NULL) {
        *phi_minus_out = phi_m;
    }
    if (phi_out != NULL) {
        *phi_out = phi_p + phi_m;
    }
}

int32_t q2lut_shift(int32_t x, int32_t b_bar)
{
    uint32_t phi_p = 0U;
    uint32_t phi_m = 0U;
    uint32_t phi = 0U;
    int64_t sh;

    q2lut_edge_flags(x, b_bar, &phi_p, &phi_m, &phi);
    sh = (int64_t)phi * (int64_t)x - (int64_t)b_bar * (int64_t)phi_p +
         ((int64_t)b_bar + 2LL * (int64_t)MLDSA_BETA) * (int64_t)phi_m -
         ((int64_t)MLDSA_BETA + 1LL) * (1LL - (int64_t)phi);
    return (int32_t)sh;
}

size_t q2lut_addr(uint32_t j_res)
{
    if (j_res == FQ_Q - 1U) {
        return (size_t)Q2LUT_STAR_IDX;
    }
    return (size_t)(j_res & (Q2LUT_NU - 1U));
}

void q2lut_build_cells_plain(uint32_t chi_out[Q2LUT_CELLS], uint32_t r_val)
{
    memset(chi_out, 0, Q2LUT_CELLS * sizeof(uint32_t));
    chi_out[q2lut_addr(r_val)] = 1U;
}

static inline uint32_t q2lut_sum_slice_u32(const uint32_t *ptr, size_t len)
{
    uint32_t acc = 0U;
    size_t i;

    for (i = 0U; i < len; i++) {
        acc += ptr[i];
    }
    return acc;
}

/*
 * Unreduced sum of the (2 * beta + 1) canonical F_q cell shares hit by
 * residues (j_open - k) mod q for k = 0 .. 2 * beta. Since nu divides q -
 * 1 and 2 * beta + 1 < nu, the residues form at most two contiguous slices
 * of chi_cells[0 .. nu - 1], plus chi_cells[STAR] whenever q - 1 lies in
 * the window (namely j_open == q - 1 or j_open < 2 * beta).
 */
static inline uint32_t q2lut_eval_window_raw(
    uint32_t j_open, const uint32_t chi_cells[Q2LUT_CELLS])
{
    const uint32_t b2 = 2U * (uint32_t)MLDSA_BETA;
    const uint32_t mask = Q2LUT_NU - 1U;

    if (j_open == FQ_Q - 1U) {
        return chi_cells[Q2LUT_STAR_IDX] +
               q2lut_sum_slice_u32(chi_cells + (Q2LUT_NU - b2),
                                   (size_t)b2);
    }
    if (j_open < b2) {
        uint32_t rem = b2 - 1U - j_open;
        uint32_t acc =
            q2lut_sum_slice_u32(chi_cells, (size_t)j_open + 1U) +
            chi_cells[Q2LUT_STAR_IDX];
        if (rem > 0U) {
            acc += q2lut_sum_slice_u32(chi_cells + (Q2LUT_NU - rem),
                                       (size_t)rem);
        }
        return acc;
    }
    {
        uint32_t end_a = j_open & mask;
        if (end_a >= b2) {
            return q2lut_sum_slice_u32(chi_cells + (end_a - b2),
                                       (size_t)Q2LUT_WINDOW_LEN);
        } else {
            uint32_t rem = b2 - end_a;
            return q2lut_sum_slice_u32(chi_cells, (size_t)end_a + 1U) +
                   q2lut_sum_slice_u32(chi_cells + (Q2LUT_NU - rem),
                                       (size_t)rem);
        }
    }
}

uint32_t q2lut_eval_window(uint32_t j_open,
                           const uint32_t chi_cells[Q2LUT_CELLS])
{
    uint32_t raw = q2lut_eval_window_raw(j_open, chi_cells);
    return (uint32_t)((uint64_t)raw % (uint64_t)FQ_Q);
}

/* -------------------------------------------------------------------------
 */
/* Trusted-Dealer Virtual-Lookup Bundle Generator */
/* -------------------------------------------------------------------------
 */

typedef struct {
    mld_shake256ctx ctx;
    uint8_t buf[544];
    size_t pos;
    size_t avail;
} q2lut_shake_rng_t;

static void q2lut_rng_init(q2lut_shake_rng_t *rng, const uint8_t seed[32],
                           uint64_t domain_hi, uint64_t domain_lo)
{
    uint8_t block[52];

    memcpy(block, seed, 32U);
    q2lut_store_le64(block + 32U, domain_hi);
    q2lut_store_le64(block + 40U, domain_lo);
    q2lut_store_le32(block + 48U, (uint32_t)MLD_CONFIG_PARAMETER_SET);

    mld_shake256_init(&rng->ctx);
    mld_shake256_absorb(&rng->ctx, block, sizeof(block));
    mld_shake256_finalize(&rng->ctx);
    rng->pos = 0U;
    rng->avail = 0U;
}

static void q2lut_rng_release(q2lut_shake_rng_t *rng)
{
    mld_shake256_release(&rng->ctx);
}

static void q2lut_rng_sample_vec(q2lut_shake_rng_t *rng, uint32_t *out,
                                 size_t m)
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

static void q2lut_ntt_precomp_tables(uint16_t *bitrev, uint32_t *tw_mont,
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
        uint32_t step =
            q2lut_pow_fq(root, (uint64_t)(n_slots / (2U * len)));
        uint32_t w = 1U;
        for (i = 0U; i < len; i++) {
            dst[i] = fq_to_mont(w);
            w = fq_mul(w, step);
        }
    }
}

static void q2lut_dealer_eval_poly_rows(const q2lut_dealer_t *dealer,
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

static int q2lut_dealer_share_vec(q2lut_dealer_t *dealer,
                                  q2lut_shake_rng_t *rng,
                                  uint32_t *const *shares_out,
                                  const uint32_t *secret, size_t d,
                                  size_t m)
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
        q2lut_rng_sample_vec(rng, row, m);
        row_ptrs[r] = row;
    }

    q2lut_dealer_eval_poly_rows(dealer, shares_out, row_ptrs, d, m);
    return 0;
}

int q2lut_dealer_init(q2lut_dealer_t *dealer, const uint8_t *parties,
                      size_t n, size_t t, shamir_point_mode_t point_mode,
                      const uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
                      const uint8_t master_seed[32])
{
    size_t chunk_elems, ws_t, ws_2t;
    size_t i, r;

    if (dealer == NULL || parties == NULL || pk == NULL ||
        master_seed == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        2U * t + 1U > n) {
        return -1;
    }

    q2lut_ensure_init();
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
        uint32_t omega_n = q2lut_pow_fq(Q2LUT_OMEGA_8192,
                                        8192ULL / (uint64_t)dealer->ntt_n);
        q2lut_ntt_precomp_tables(dealer->ntt_bitrev,
                                 dealer->ntt_fwd_tw_mont, dealer->ntt_n,
                                 omega_n);
        dealer->is_full_ntt = 1;
    }

    mld_polyvec_matrix_expand(&dealer->mat, pk);

    chunk_elems = (size_t)Q2LUT_DEALER_CHUNK_TESTS * (size_t)Q2LUT_CELLS;
    if (chunk_elems < (size_t)Q2_D) {
        chunk_elems = (size_t)Q2_D;
    }
    ws_t = (t + 1U) * chunk_elems;
    ws_2t = (2U * t + 1U) * (size_t)Q2_Z;
    dealer->poly_ws_elems = (ws_t > ws_2t) ? ws_t : ws_2t;
    dealer->poly_ws =
        (uint32_t *)malloc(dealer->poly_ws_elems * sizeof(uint32_t));
    dealer->plain_chi = (uint32_t *)malloc(chunk_elems * sizeof(uint32_t));
    if (dealer->poly_ws == NULL || dealer->plain_chi == NULL) {
        q2lut_dealer_free(dealer);
        return -1;
    }

    return 0;
}

void q2lut_dealer_free(q2lut_dealer_t *dealer)
{
    if (dealer == NULL) {
        return;
    }
    free(dealer->poly_ws);
    free(dealer->plain_chi);
    memset(dealer, 0, sizeof(*dealer));
}

int q2lut_dealer_presign(q2lut_dealer_t *dealer,
                         q2lut_attempt_bundle_t *bundles,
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
    uint32_t rtilde_plain[Q2_D];
    uint32_t phi_w_plain[Q2_W];
    uint32_t rho_fq[Q2_Z];
    uint8_t rhoprime[MLDSA_CRHBYTES];
    uint8_t mask_in[44];

    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    q2lut_shake_rng_t rng;
    uint64_t attempt_id;
    size_t i, off, c;
    unsigned int l, k, j;
    int rc = -1;

    if (dealer == NULL || bundles == NULL || dealer->n == 0U ||
        dealer->poly_ws == NULL || dealer->plain_chi == NULL) {
        return -1;
    }

    q2lut_ensure_init();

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
    q2lut_store_le64(mask_in + 32U, attempt_id);
    q2lut_store_le32(mask_in + 40U, (uint32_t)MLD_CONFIG_PARAMETER_SET);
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

    q2lut_rng_init(&rng, dealer->master_seed, 0x51324C5554505231ULL,
                   attempt_id);
    q2lut_rng_sample_vec(&rng, r_plain, Q2_D);

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t z_idx = (size_t)l * MLDSA_N + j;
            int32_t y_v = y_vec->vec.vec[l].coeffs[j];
            int32_t sh_y = q2lut_shift(y_v, Q2LUT_BZ);
            y_fq[z_idx] = q2lut_i64_to_fq((int64_t)y_v);
            rtilde_plain[z_idx] =
                q2lut_i64_to_fq((int64_t)r_plain[z_idx] + (int64_t)sh_y);
        }
    }

    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t w_idx = (size_t)k * MLDSA_N + j;
            size_t d_idx = (size_t)Q2_Z + w_idx;
            uint32_t w1_v = (uint32_t)w1_vec->vec[k].coeffs[j];
            int32_t w0_v = w0_vec->vec[k].coeffs[j];
            uint32_t phi = 0U;
            int32_t sh_w0 = q2lut_shift(w0_v, Q2LUT_BW);
            int64_t pre_mask;

            q2lut_edge_flags(w0_v, Q2LUT_BW, NULL, NULL, &phi);
            G_fq[w_idx] = g_q2lut_gen_pow[w1_v];
            phi_w_plain[w_idx] = phi;
            pre_mask =
                (int64_t)r_plain[d_idx] + (int64_t)sh_w0 +
                (int64_t)(2 * MLDSA_GAMMA2) * (int64_t)w1_v * (int64_t)phi;
            rtilde_plain[d_idx] = q2lut_i64_to_fq(pre_mask);
        }
    }

    for (i = 0U; i < dealer->n; i++) {
        bundles[i].consumed = 0;
    }

    /* 2. Share [[y]], [[G]], [[rtilde]] / [[rtilde_pre]], and [[phi_w]].
     */
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].y_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, y_fq, dealer->t,
                               Q2_Z) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].G_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, G_fq, dealer->t,
                               Q2_W) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].rtilde_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, rtilde_plain,
                               dealer->t, Q2_D) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].phi_w_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, phi_w_plain,
                               dealer->t, Q2_W) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    /* 3. Build and share one-hot cells [[chi]] in cache-friendly chunks.
     */
    for (off = 0U; off < Q2_D; off += Q2LUT_DEALER_CHUNK_TESTS) {
        size_t blk = (Q2_D - off < Q2LUT_DEALER_CHUNK_TESTS)
                         ? (Q2_D - off)
                         : Q2LUT_DEALER_CHUNK_TESTS;
        for (c = 0U; c < blk; c++) {
            q2lut_build_cells_plain(
                dealer->plain_chi + c * (size_t)Q2LUT_CELLS,
                r_plain[off + c]);
        }
        for (i = 0U; i < dealer->n; i++) {
            share_ptrs[i] =
                bundles[i].chi_share + off * (size_t)Q2LUT_CELLS;
        }
        if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs,
                                   dealer->plain_chi, dealer->t,
                                   blk * (size_t)Q2LUT_CELLS) != 0) {
            q2lut_rng_release(&rng);
            goto cleanup;
        }
    }

    /* 4. Share release mask [[rho]] (deg t) and [[0]]_{2t} (deg 2t). */
    q2lut_rng_sample_vec(&rng, rho_fq, Q2_Z);
    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].rho_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, rho_fq, dealer->t,
                               Q2_Z) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < dealer->n; i++) {
        share_ptrs[i] = bundles[i].zero_2t_share;
    }
    if (q2lut_dealer_share_vec(dealer, &rng, share_ptrs, NULL,
                               2U * dealer->t, Q2_Z) != 0) {
        q2lut_rng_release(&rng);
        goto cleanup;
    }

    q2lut_rng_release(&rng);
    rc = 0;

cleanup:
    free(w0_vec);
    free(w1_vec);
    free(w_vec);
    free(y_scratch);
    free(y_vec);
    return rc;
}

void q2lut_bundle_pack_wire(uint8_t out[Q2LUT_BUNDLE_WIRE_BYTES],
                            const q2lut_attempt_bundle_t *bundle)
{
    size_t off = 0U;

    if (out == NULL || bundle == NULL) {
        return;
    }

    pack_fq_23(out + off, bundle->y_share, Q2_Z);
    off += Q2LUT_Y_BYTES;
    pack_fq_23(out + off, bundle->G_share, Q2_W);
    off += Q2LUT_G_BYTES;
    pack_fq_23(out + off, bundle->rtilde_share, Q2_D);
    off += Q2LUT_RTILDE_BYTES;
    pack_fq_23(out + off, bundle->phi_w_share, Q2_W);
    off += Q2LUT_PHI_BYTES;
    pack_fq_23(out + off, bundle->chi_share, Q2LUT_CHI_ELEMS);
    off += Q2LUT_CHI_BYTES;
    pack_fq_23(out + off, bundle->rho_share, Q2_Z);
    off += Q2LUT_RHO_BYTES;
    pack_fq_23(out + off, bundle->zero_2t_share, Q2_Z);
}

int q2lut_bundle_unpack_wire(q2lut_attempt_bundle_t *bundle,
                             const sieve_party_key_t *key,
                             const uint8_t in[Q2LUT_BUNDLE_WIRE_BYTES])
{
    size_t off = 0U;

    if (bundle == NULL || key == NULL || in == NULL) {
        return -1;
    }

    bundle->consumed = 0;
    if (unpack_fq_23(bundle->y_share, in + off, Q2_Z) != 0) {
        return -1;
    }
    off += Q2LUT_Y_BYTES;
    if (unpack_fq_23(bundle->G_share, in + off, Q2_W) != 0) {
        return -1;
    }
    off += Q2LUT_G_BYTES;
    if (unpack_fq_23(bundle->rtilde_share, in + off, Q2_D) != 0) {
        return -1;
    }
    off += Q2LUT_RTILDE_BYTES;
    if (unpack_fq_23(bundle->phi_w_share, in + off, Q2_W) != 0) {
        return -1;
    }
    off += Q2LUT_PHI_BYTES;
    if (unpack_fq_23(bundle->chi_share, in + off, Q2LUT_CHI_ELEMS) != 0) {
        return -1;
    }
    off += Q2LUT_CHI_BYTES;
    if (unpack_fq_23(bundle->rho_share, in + off, Q2_Z) != 0) {
        return -1;
    }
    off += Q2LUT_RHO_BYTES;
    if (unpack_fq_23(bundle->zero_2t_share, in + off, Q2_Z) != 0) {
        return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 */
/* Three-Round Quorus 2.0 Virtual-Lookup Online State Machine (Protocol 28)
 */
/* -------------------------------------------------------------------------
 */

int q2lut_online_state_init(q2lut_online_state_t *state, size_t n)
{
    size_t i;

    if (state == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return -1;
    }

    q2lut_ensure_init();
    memset(state, 0, sizeof(*state));
    state->phase = Q2LUT_PHASE_INIT;
    state->n = n;
    state->recv_buf =
        (uint32_t *)calloc(n * Q2LUT_RECV_STRIDE, sizeof(uint32_t));
    if (state->recv_buf == NULL) {
        return -1;
    }
    for (i = 0U; i < n; i++) {
        state->recv_ptrs[i] = state->recv_buf + i * Q2LUT_RECV_STRIDE;
    }
    return 0;
}

void q2lut_online_state_free(q2lut_online_state_t *state)
{
    if (state == NULL) {
        return;
    }
    free(state->recv_buf);
    memset(state, 0, sizeof(*state));
}

static void q2lut_form_tag(q2lut_online_state_t *state,
                           const uint8_t sid[SIEVE_SID_BYTES],
                           uint64_t ssid, const uint8_t mu[MLDSA_CRHBYTES])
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

    q2lut_store_le64(state->tag + Q2_SID_TAG_BYTES, ssid);
    memcpy(state->tag + Q2_SID_TAG_BYTES + Q2_SSID_BYTES, mu,
           MLDSA_CRHBYTES);
}

static int q2lut_post_process(q2lut_online_state_t *state,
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

int q2lut_online_round1_send(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             q2lut_attempt_bundle_t *bundle,
                             const uint8_t sid[SIEVE_SID_BYTES],
                             uint64_t ssid,
                             const uint8_t mu[MLDSA_CRHBYTES],
                             uint8_t msg_out[Q2LUT_R1_MSG_BYTES])
{
    if (state == NULL || key == NULL || bundle == NULL || sid == NULL ||
        mu == NULL || msg_out == NULL || state->recv_buf == NULL ||
        state->n != key->n) {
        return SIEVE_SIGN_ABORT;
    }
    if (bundle->consumed != 0) {
        state->phase = Q2LUT_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    bundle->consumed = 1;
    q2lut_form_tag(state, sid, ssid, mu);
    memcpy(msg_out, state->tag, Q2_TAG_BYTES);
    pack_fq_23(msg_out + Q2_TAG_BYTES, bundle->G_share, Q2_W);
    state->phase = Q2LUT_PHASE_R1_SENT;
    return 0;
}

int q2lut_online_round1_recv(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             const q2_key_ext_t *key_ext,
                             const q2lut_attempt_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens)
{
    uint32_t G_open[Q2_W];
    uint32_t cs1_share[Q2_Z];
    uint32_t ce_share[Q2_W];
    mld_shake256ctx st;
    mld_poly prod;
    size_t i;
    unsigned int l, k, j;

    if (state == NULL || key == NULL || key_ext == NULL ||
        bundle == NULL || peer_msgs == NULL || peer_lens == NULL ||
        state->phase != Q2LUT_PHASE_R1_SENT) {
        if (state != NULL) {
            state->phase = Q2LUT_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2LUT_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2LUT_R1_MSG_BYTES) {
            state->phase = Q2LUT_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        if (memcmp(peer_msgs[i], state->tag, Q2_TAG_BYTES) != 0) {
            state->phase = Q2LUT_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        if (unpack_fq_23(dst, peer_msgs[i] + Q2_TAG_BYTES, Q2_W) != 0) {
            state->phase = Q2LUT_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(G_open, &key->parity_t,
                                   state->recv_ptrs, Q2_W) != 0) {
        state->phase = Q2LUT_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    /* Decode w1 from G_v = g^{w1_v} by discrete logarithm in <g>. */
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            int dlog = q2_discrete_log(G_open[(size_t)k * MLDSA_N + j]);
            if (dlog < 0) {
                state->phase = Q2LUT_PHASE_ABORTED;
                return SIEVE_SIGN_ABORT;
            }
            state->w1.vec[k].coeffs[j] = (int32_t)dlog;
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
        state->phase = Q2LUT_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    state->chat = state->c_poly;
    mld_poly_ntt(&state->chat);

    /* Compute c * [[s1]], [[z]] = c * [[s1]] + [[y]], and response J_j. */
    for (l = 0U; l < MLDSA_L; l++) {
        prod = key->s1hat_share.vec[l];
        mld_poly_pointwise_montgomery(&prod, &state->chat);
        mld_poly_invntt_tomont(&prod);
        mld_poly_caddq(&prod);
        memcpy(cs1_share + (size_t)l * MLDSA_N, prod.coeffs,
               MLDSA_N * sizeof(uint32_t));
    }
    fq_vec_add(state->z_share, cs1_share, bundle->y_share, Q2_Z);
    fq_vec_add(state->j_idx_share, cs1_share, bundle->rtilde_share, Q2_Z);

    /*
     * Compute c * [[s2]], complete commitment lookup masks (Protocol 28,
     * line 3): [[rtilde_{Z+j}]] = [[rtilde^pre_{Z+j}]] -
     * 2*gamma2*w1_j*[[phi_j]], and form [[J_{Z+j}]] = -(c * [[s2]])_j +
     * [[rtilde_{Z+j}]].
     */
    for (k = 0U; k < MLDSA_K; k++) {
        prod = key_ext->s2hat_share.vec[k];
        mld_poly_pointwise_montgomery(&prod, &state->chat);
        mld_poly_invntt_tomont(&prod);
        mld_poly_caddq(&prod);
        memcpy(ce_share + (size_t)k * MLDSA_N, prod.coeffs,
               MLDSA_N * sizeof(uint32_t));
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t w_idx = (size_t)k * MLDSA_N + j;
            uint32_t two_g2_w1 = (uint32_t)(2 * MLDSA_GAMMA2) *
                                 (uint32_t)state->w1.vec[k].coeffs[j];
            uint32_t corr = fq_mul(two_g2_w1, bundle->phi_w_share[w_idx]);
            uint32_t rtilde_w =
                fq_sub(bundle->rtilde_share[Q2_Z + w_idx], corr);
            state->j_idx_share[Q2_Z + w_idx] =
                fq_sub(rtilde_w, ce_share[w_idx]);
        }
    }

    state->phase = Q2LUT_PHASE_R1_DONE;
    return 0;
}

int q2lut_online_round2_send(q2lut_online_state_t *state,
                             uint8_t msg_out[Q2LUT_R2_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != Q2LUT_PHASE_R1_DONE) {
        if (state != NULL) {
            state->phase = Q2LUT_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    pack_fq_23(msg_out, state->j_idx_share, Q2_D);
    state->phase = Q2LUT_PHASE_R2_SENT;
    return 0;
}

int q2lut_online_round2_recv(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             const q2lut_attempt_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens)
{
    uint32_t j_open[Q2_D];
    uint64_t sigma_acc64 = 0ULL;
    uint32_t sigma_acc;
    size_t i, d;

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != Q2LUT_PHASE_R2_SENT) {
        if (state != NULL) {
            state->phase = Q2LUT_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2LUT_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2LUT_R2_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], Q2_D) != 0) {
            state->phase = Q2LUT_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(j_open, &key->parity_t,
                                   state->recv_ptrs, Q2_D) != 0) {
        state->phase = Q2LUT_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    /* Evaluate all D virtual lookup tables and sum [[sigma]] = sum_d
     * [[f_d]]. */
    for (d = 0U; d < Q2_D; d++) {
        const uint32_t *chi_d =
            bundle->chi_share + d * (size_t)Q2LUT_CELLS;
        sigma_acc64 += (uint64_t)q2lut_eval_window_raw(j_open[d], chi_d);
    }
    sigma_acc = (uint32_t)(sigma_acc64 % (uint64_t)FQ_Q);
    state->sigma_share = sigma_acc;

    /*
     * Form degree-2t conditional release (Protocol 28, line 6):
     * [[z_tilde]]_{2t} = [[z]] + LocalMult([[sigma]], [[rho]]) +
     * [[0]]_{2t}.
     */
    memcpy(state->release_share, state->z_share, Q2_Z * sizeof(uint32_t));
    fq_vec_axpy(state->release_share, sigma_acc, bundle->rho_share, Q2_Z);
    fq_vec_add(state->release_share, state->release_share,
               bundle->zero_2t_share, Q2_Z);

    state->phase = Q2LUT_PHASE_R2_DONE;
    return 0;
}

int q2lut_online_round3_send(q2lut_online_state_t *state,
                             uint8_t msg_out[Q2LUT_R3_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != Q2LUT_PHASE_R2_DONE) {
        if (state != NULL) {
            state->phase = Q2LUT_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    pack_fq_23(msg_out, state->release_share, Q2_Z);
    state->phase = Q2LUT_PHASE_R3_SENT;
    return 0;
}

int q2lut_online_round3_recv(q2lut_online_state_t *state,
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
        state->phase != Q2LUT_PHASE_R3_SENT) {
        if (state != NULL) {
            state->phase = Q2LUT_PHASE_ABORTED;
        }
        return SIEVE_SIGN_ABORT;
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * Q2LUT_RECV_STRIDE;
        if (peer_msgs[i] == NULL || peer_lens[i] != Q2LUT_R3_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], Q2_Z) != 0) {
            state->phase = Q2LUT_PHASE_ABORTED;
            return SIEVE_SIGN_ABORT;
        }
        state->recv_ptrs[i] = dst;
    }

    if (shamir_reconstruct_checked(z_prime, &key->parity_2t,
                                   state->recv_ptrs, Q2_Z) != 0) {
        state->phase = Q2LUT_PHASE_ABORTED;
        return SIEVE_SIGN_ABORT;
    }

    rc = q2lut_post_process(state, key, z_prime, sig_out);
    state->phase = Q2LUT_PHASE_FINISHED;
    return rc;
}

int q2lut_online_run_sim(sim_net_t *net, q2lut_online_state_t *states,
                         const sieve_party_key_t *keys,
                         const q2_key_ext_t *key_exts,
                         q2lut_attempt_bundle_t *bundles, size_t n,
                         const uint8_t sid[SIEVE_SID_BYTES], uint64_t ssid,
                         const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                         uint8_t *sigs_out)
{
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t r1_buf[Q2LUT_R1_MSG_BYTES];
    uint8_t r2_buf[Q2LUT_R2_MSG_BYTES];
    uint8_t r3_buf[Q2LUT_R3_MSG_BYTES];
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
        if (q2lut_online_round1_send(&states[i], &keys[i], &bundles[i],
                                     sid, ssid, mu, r1_buf) != 0 ||
            sim_net_broadcast(net, 0U, i, r1_buf, Q2LUT_R1_MSG_BYTES) !=
                0) {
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
        if (q2lut_online_round1_recv(&states[i], &keys[i], &key_exts[i],
                                     &bundles[i], peer_msgs,
                                     peer_lens) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 2: broadcast D masked lookup indices J_1, ..., J_D. */
    for (i = 0U; i < n; i++) {
        if (q2lut_online_round2_send(&states[i], r2_buf) != 0 ||
            sim_net_broadcast(net, 1U, i, r2_buf, Q2LUT_R2_MSG_BYTES) !=
                0) {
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
        if (q2lut_online_round2_recv(&states[i], &keys[i], &bundles[i],
                                     peer_msgs, peer_lens) != 0) {
            any_abort = 1;
        }
    }
    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 3: broadcast degree-2t conditional release and run Post. */
    for (i = 0U; i < n; i++) {
        if (q2lut_online_round3_send(&states[i], r3_buf) != 0 ||
            sim_net_broadcast(net, 2U, i, r3_buf, Q2LUT_R3_MSG_BYTES) !=
                0) {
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
        outcomes[i] = q2lut_online_round3_recv(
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
