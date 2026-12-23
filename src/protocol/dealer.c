/*
 * Trusted-dealer key generation and presignature bundle generator for
 * threshold ML-DSA (stand-in for distributed preprocessing).
 */

#include <stdlib.h>
#include <string.h>

#include "protocol/protocol.h"
#include "sieve_wipe.h"

static void store_le32_u8(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void store_le64_u8(uint8_t out[8], uint64_t v)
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

static int32_t abs_i32(int32_t x)
{
    return (x < 0) ? -x : x;
}

static uint32_t i32_to_fq(int32_t x)
{
    return fq_montgomery_reduce_canon((int64_t)x * (int64_t)FQ_R_MOD_Q);
}

static int32_t mod_q_centered_i64(int64_t a)
{
    int64_t r = a % (int64_t)MLDSA_Q;
    if (r < 0) {
        r += (int64_t)MLDSA_Q;
    }
    if (r > (MLDSA_Q - 1) / 2) {
        r -= (int64_t)MLDSA_Q;
    }
    return (int32_t)r;
}

static int32_t mod_q_pos_i64(int64_t a)
{
    int64_t r = a % (int64_t)MLDSA_Q;
    if (r < 0) {
        r += (int64_t)MLDSA_Q;
    }
    return (int32_t)r;
}

/*
 * Buffered SHAKE256 byte reader for unbiased rejection sampling of F_q
 * elements (draws 23-bit candidates; acceptance probability q / 2^23 >
 * 0.9990).
 */
typedef struct {
    mld_shake256ctx ctx;
    uint8_t buf[544];
    size_t pos;
    size_t avail;
} shake_fq_rng_t;

static void shake_fq_rng_init(shake_fq_rng_t *rng, const uint8_t seed[32],
                              uint64_t domain_hi, uint64_t domain_lo)
{
    uint8_t block[32 + 16 + 4];

    memcpy(block, seed, 32U);
    store_le64_u8(block + 32U, domain_hi);
    store_le64_u8(block + 40U, domain_lo);
    store_le32_u8(block + 48U, (uint32_t)MLD_CONFIG_PARAMETER_SET);

    mld_shake256_init(&rng->ctx);
    mld_shake256_absorb(&rng->ctx, block, sizeof(block));
    mld_shake256_finalize(&rng->ctx);
    rng->pos = 0U;
    rng->avail = 0U;
}

static void shake_fq_rng_release(shake_fq_rng_t *rng)
{
    mld_shake256_release(&rng->ctx);
    sieve_wipe(rng->buf, sizeof(rng->buf));
    rng->pos = 0U;
    rng->avail = 0U;
}

static void shake_fq_rng_sample_vec(shake_fq_rng_t *rng, uint32_t *out,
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

#define DEALER_OMEGA_8192 1938117U

static uint32_t dealer_pow_fq(uint32_t base, uint64_t exp)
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

static void dealer_ntt_precomp_tables(uint16_t *bitrev, uint32_t *tw_mont,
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
            dealer_pow_fq(root, (uint64_t)(n_slots / (2U * len)));
        uint32_t w = 1U;
        for (i = 0U; i < len; i++) {
            dst[i] = fq_to_mont(w);
            w = fq_mul(w, step);
        }
    }
}

static void dealer_eval_poly_rows(const sieve_dealer_t *dealer,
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
            if (blk == FQ_NTT_TILE_W) {
                for (r = 0U; r <= d; r++) {
                    memcpy(tile + (size_t)dealer->ntt_bitrev[r] *
                                      FQ_NTT_TILE_W,
                           row_ptrs[r] + off,
                           FQ_NTT_TILE_W * sizeof(uint32_t));
                }
                fq_ntt_16_stages(tile, ntt_n, dealer->ntt_fwd_tw_mont);
                for (i = 0U; i < dealer->n; i++) {
                    memcpy(
                        shares_out[i] + off,
                        tile + (size_t)dealer->parties[i] * FQ_NTT_TILE_W,
                        FQ_NTT_TILE_W * sizeof(uint32_t));
                }
            } else {
                for (r = 0U; r <= d; r++) {
                    memcpy(tile + (size_t)dealer->ntt_bitrev[r] *
                                      FQ_NTT_TILE_W,
                           row_ptrs[r] + off, blk * sizeof(uint32_t));
                }
                fq_ntt_16_stages(tile, ntt_n, dealer->ntt_fwd_tw_mont);
                for (i = 0U; i < dealer->n; i++) {
                    memcpy(
                        shares_out[i] + off,
                        tile + (size_t)dealer->parties[i] * FQ_NTT_TILE_W,
                        blk * sizeof(uint32_t));
                }
            }
        }
        return;
    }

    for (i = 0U; i < dealer->n; i++) {
        fq_vec_lincomb(shares_out[i], dealer->vdm[i], row_ptrs, d + 1U, m);
    }
}

/*
 * SIMD-accelerated Shamir vector sharing using precomputed Vandermonde
 * rows (or forward NTT when root-of-unity points cover 1..N-1): samples
 * `d` uniform coefficient vectors of length `m` from `rng`, sets row 0 to
 * `secret` (or all zeros when `secret == NULL`), and evaluates at all `n`
 * parties.
 */
static int dealer_share_vec(const sieve_dealer_t *dealer,
                            shake_fq_rng_t *rng,
                            uint32_t *const *shares_out,
                            const uint32_t *secret, size_t d, size_t m,
                            uint32_t *poly_workspace)
{
    const uint32_t *row_ptrs[SHAMIR_MAX_PARTIES];
    size_t r;

    if (d >= SHAMIR_MAX_PARTIES || d >= dealer->n) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }

    if (secret != NULL) {
        memcpy(poly_workspace, secret, m * sizeof(uint32_t));
    } else {
        memset(poly_workspace, 0, m * sizeof(uint32_t));
    }
    row_ptrs[0] = poly_workspace;

    for (r = 1U; r <= d; r++) {
        uint32_t *row = poly_workspace + r * m;
        shake_fq_rng_sample_vec(rng, row, m);
        row_ptrs[r] = row;
    }

    dealer_eval_poly_rows(dealer, shares_out, row_ptrs, d, m);
    return 0;
}

static void derive_mask_rhoprime(uint8_t rhoprime[MLDSA_CRHBYTES],
                                 const uint8_t master_seed[32],
                                 uint64_t attempt_id,
                                 uint64_t resample_idx)
{
    uint8_t in[32 + 16 + 4];

    memcpy(in, master_seed, 32U);
    store_le64_u8(in + 32U, attempt_id);
    store_le64_u8(in + 40U, resample_idx);
    store_le32_u8(in + 48U, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    mld_shake256(rhoprime, MLDSA_CRHBYTES, in, sizeof(in));
}

int sieve_dealer_keygen_ex(sieve_dealer_t *dealer,
                           sieve_party_key_t *party_keys,
                           const uint8_t *parties, size_t n, size_t t,
                           const uint8_t key_seed[MLDSA_SEEDBYTES],
                           const uint8_t share_seed[32],
                           shamir_point_mode_t point_mode)
{
    uint8_t sk_key_unused[MLDSA_SEEDBYTES];
    uint32_t s1_fq[SIEVE_Z];
    uint32_t s2_fq[SIEVE_W];
    uint32_t *s1_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t *s2_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t *workspace = NULL;
    shake_fq_rng_t rng;
    size_t max_m;
    size_t i, r;
    unsigned int l, k, j;

    if (dealer == NULL || party_keys == NULL || parties == NULL ||
        key_seed == NULL || share_seed == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || 2U * t + 1U > n) {
        return -1;
    }

    memset(dealer, 0, sizeof(*dealer));
    dealer->n = n;
    dealer->t = t;
    dealer->point_mode = point_mode;
    memcpy(dealer->parties, parties, n * sizeof(uint8_t));
    memcpy(dealer->master_seed, share_seed, 32U);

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
        uint32_t omega_n = dealer_pow_fq(
            DEALER_OMEGA_8192, 8192ULL / (uint64_t)dealer->ntt_n);
        dealer_ntt_precomp_tables(dealer->ntt_bitrev,
                                  dealer->ntt_fwd_tw_mont, dealer->ntt_n,
                                  omega_n);
        dealer->is_full_ntt = 1;
    }

    if (mld_sign_keypair_internal(dealer->pk, dealer->sk, key_seed,
                                  NULL) != 0) {
        return -1;
    }

    mld_unpack_sk(dealer->rho, dealer->tr, sk_key_unused, &dealer->t0hat,
                  &dealer->s1hat, &dealer->s2hat, dealer->sk);
    mld_polyvecl_unpack_eta(&dealer->s1_plain,
                            dealer->sk + MLDSA_SK_S1_OFFSET);
    mld_polyveck_unpack_eta(&dealer->s2_plain,
                            dealer->sk + MLDSA_SK_S2_OFFSET);
    mld_polyvec_matrix_expand(&dealer->mat, dealer->rho);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_unpack_pk_t1(&dealer->t1_shifted_hat.vec[k], dealer->pk, k);
        mld_poly_shiftl(&dealer->t1_shifted_hat.vec[k]);
        mld_poly_ntt(&dealer->t1_shifted_hat.vec[k]);
    }

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            s1_fq[(size_t)l * MLDSA_N + j] =
                i32_to_fq(dealer->s1_plain.vec[l].coeffs[j]);
        }
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            s2_fq[(size_t)k * MLDSA_N + j] =
                i32_to_fq(dealer->s2_plain.vec[k].coeffs[j]);
        }
    }

    max_m = (SIEVE_Z > SIEVE_W) ? SIEVE_Z : SIEVE_W;
    workspace = (uint32_t *)malloc((t + 1U) * max_m * sizeof(uint32_t));
    if (workspace == NULL) {
        return -1;
    }

    for (i = 0U; i < n; i++) {
        memset(&party_keys[i], 0, sizeof(party_keys[i]));
        s1_ptrs[i] = party_keys[i].s1_share;
        s2_ptrs[i] = party_keys[i].s2_share;
    }

    shake_fq_rng_init(&rng, share_seed, 0x4B455947454E3031ULL, 0ULL);
    if (dealer_share_vec(dealer, &rng, s1_ptrs, s1_fq, t, SIEVE_Z,
                         workspace) != 0 ||
        dealer_share_vec(dealer, &rng, s2_ptrs, s2_fq, t, SIEVE_W,
                         workspace) != 0) {
        shake_fq_rng_release(&rng);
        sieve_wipe(workspace, (t + 1U) * max_m * sizeof(uint32_t));
        sieve_wipe(s1_fq, sizeof(s1_fq));
        sieve_wipe(s2_fq, sizeof(s2_fq));
        sieve_wipe(sk_key_unused, sizeof(sk_key_unused));
        free(workspace);
        sieve_dealer_free(dealer);
        return -1;
    }
    shake_fq_rng_release(&rng);
    sieve_wipe(workspace, (t + 1U) * max_m * sizeof(uint32_t));
    sieve_wipe(s1_fq, sizeof(s1_fq));
    sieve_wipe(s2_fq, sizeof(s2_fq));
    sieve_wipe(sk_key_unused, sizeof(sk_key_unused));
    free(workspace);

    for (i = 0U; i < n; i++) {
        party_keys[i].party_idx = i;
        party_keys[i].party_id = parties[i];
        party_keys[i].n = n;
        party_keys[i].t = t;
        party_keys[i].point_mode = point_mode;
        memcpy(party_keys[i].parties, parties, n * sizeof(uint8_t));

        if (shamir_parity_init_ex(&party_keys[i].parity_t, parties, n, t,
                                  point_mode) != 0 ||
            shamir_parity_init_ex(&party_keys[i].parity_2t, parties, n,
                                  2U * t, point_mode) != 0) {
            size_t prev;
            for (prev = 0U; prev <= i; prev++) {
                sieve_party_key_free(&party_keys[prev]);
            }
            return -1;
        }

        memcpy(party_keys[i].pk, dealer->pk, MLDSA_CRYPTO_PUBLICKEYBYTES);
        memcpy(party_keys[i].tr, dealer->tr, MLDSA_TRBYTES);
        party_keys[i].mat = dealer->mat;
        party_keys[i].t1_shifted_hat = dealer->t1_shifted_hat;
        party_keys[i].t0hat = dealer->t0hat;

        for (l = 0U; l < MLDSA_L; l++) {
            for (j = 0U; j < MLDSA_N; j++) {
                party_keys[i].s1hat_share.vec[l].coeffs[j] =
                    (int32_t)party_keys[i]
                        .s1_share[(size_t)l * MLDSA_N + j];
            }
        }
        mld_polyvecl_ntt(&party_keys[i].s1hat_share);
    }

    return 0;
}

int sieve_dealer_keygen(sieve_dealer_t *dealer,
                        sieve_party_key_t *party_keys,
                        const uint8_t *parties, size_t n, size_t t,
                        const uint8_t key_seed[MLDSA_SEEDBYTES],
                        const uint8_t share_seed[32])
{
    return sieve_dealer_keygen_ex(dealer, party_keys, parties, n, t,
                                  key_seed, share_seed, SHAMIR_POINTS_SEQ);
}

void sieve_dealer_free(sieve_dealer_t *dealer)
{
    if (dealer == NULL) {
        return;
    }
    sieve_wipe(dealer, sizeof(*dealer));
}

void sieve_party_key_free(sieve_party_key_t *key)
{
    if (key == NULL) {
        return;
    }
    shamir_parity_free(&key->parity_t);
    shamir_parity_free(&key->parity_2t);
    sieve_wipe(key, sizeof(*key));
}

void sieve_presig_bundle_wipe(sieve_presig_bundle_t *bundle)
{
    if (bundle == NULL) {
        return;
    }
    sieve_wipe(bundle->y_share, sizeof(bundle->y_share));
    sieve_wipe(bundle->w1_share, sizeof(bundle->w1_share));
    sieve_wipe(bundle->a_share, sizeof(bundle->a_share));
    sieve_wipe(bundle->G_share, sizeof(bundle->G_share));
    sieve_wipe(bundle->xi_share, sizeof(bundle->xi_share));
    sieve_wipe(bundle->H_share, sizeof(bundle->H_share));
    sieve_wipe(bundle->u_mask_share, sizeof(bundle->u_mask_share));
    sieve_wipe(bundle->zero_2t_share, sizeof(bundle->zero_2t_share));
    if (bundle->has_b5 != 0) {
        /* theta fields hold data only in B5 presignatures; otherwise
           they were zeroed when the bundle was built or loaded. */
        sieve_wipe(&bundle->theta_share, sizeof(bundle->theta_share));
        sieve_wipe(bundle->theta_u_share, sizeof(bundle->theta_u_share));
    }
    bundle->has_b5 = 0;
    bundle->d_w1 = 0U;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&bundle->consumed, SIEVE_BUNDLE_CONSUMED,
                     __ATOMIC_RELEASE);
#else
    bundle->consumed = SIEVE_BUNDLE_CONSUMED;
#endif
}

int sieve_presig_bundle_is_wiped(const sieve_presig_bundle_t *bundle)
{
    /* A wiped bundle is consumed with d_w1 = 0, which no valid bundle
       has (d_w1 is t or 2t >= 1). */
    return bundle != NULL && bundle->d_w1 == 0U && bundle->has_b5 == 0 &&
           bundle->consumed == SIEVE_BUNDLE_CONSUMED;
}

void sieve_presig_bundles_free(sieve_presig_bundle_t *bundles,
                               size_t count)
{
    if (bundles == NULL) {
        return;
    }
    if (count > 0U) {
        sieve_wipe(bundles, count * sizeof(*bundles));
    }
    free(bundles);
}

/*
 * Fill slot column `slot_idx` of `G_plain` (shape [256][SIEVE_SLOTS]) with
 * orientation * row `coeff_idx` of the negacyclic multiplication matrix of
 * `s_poly`:
 *   (c * s_poly)[coeff_idx] * eps == sum_{r=0..255} c[r] * G[r][slot_idx].
 */
static void fill_negacyclic_slot_row(uint32_t *G_plain, size_t slot_idx,
                                     const mld_poly *s_poly,
                                     unsigned int coeff_idx, int32_t eps)
{
    unsigned int r;

    for (r = 0U; r <= coeff_idx; r++) {
        int32_t val = eps * s_poly->coeffs[coeff_idx - r];
        G_plain[(size_t)r * SIEVE_SLOTS + slot_idx] = i32_to_fq(val);
    }
    for (r = coeff_idx + 1U; r < MLDSA_N; r++) {
        int32_t val = -eps * s_poly->coeffs[MLDSA_N + coeff_idx - r];
        G_plain[(size_t)r * SIEVE_SLOTS + slot_idx] = i32_to_fq(val);
    }
}

int sieve_dealer_presign_mode(sieve_dealer_t *dealer,
                              sieve_presig_bundle_t *bundles,
                              sieve_online_mode_t mode, size_t d_w1,
                              sieve_dealer_attempt_debug_t *dbg_out)
{
    const uint32_t *P_poly;
    mld_yvec *y_vec = NULL;
    mld_yvec_scratch *y_scratch = NULL;
    mld_polyveck *w_vec = NULL;
    mld_polyveck *w1_vec = NULL;
    mld_polyveck *w0_vec = NULL;
    uint32_t *poly_ws = NULL;
    uint32_t *xi_poly = NULL;
    uint32_t *H_poly = NULL;

    uint32_t y_fq[SIEVE_Z];
    uint32_t w1_fq[SIEVE_W];
    uint32_t a_fq[SIEVE_SLOTS];
    uint32_t G_fq[MLDSA_N * SIEVE_SLOTS];
    uint32_t xi_base[SIEVE_SLOTS];
    uint32_t u_mask_fq[SIEVE_Z];
    uint32_t theta_fq = 0U;
    uint32_t theta_u_fq[SIEVE_Z];

    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *const_ptrs[SHAMIR_MAX_PARTIES];
    shake_fq_rng_t rng;
    uint64_t attempt_id;
    uint64_t resample_idx = 0ULL;
    uint64_t discards_here = 0ULL;
    size_t slot_count = 0U;
    size_t max_ws_elems;
    size_t t, n;
    size_t i, r, s;
    unsigned int l, k, j;
    int is_b5 = 0;
    int rc = -1;

    if (dealer == NULL || bundles == NULL || dealer->n == 0U) {
        return -1;
    }
    t = dealer->t;
    n = dealer->n;

    if (mode == SIEVE_MODE_ABORT) {
        if (d_w1 == 0U) {
            d_w1 = t;
        }
        if (2U * t + 1U > n || (d_w1 != t && d_w1 != 2U * t) ||
            d_w1 >= n) {
            return -1;
        }
    } else if (mode == SIEVE_MODE_ROBUST_A3) {
        if (d_w1 == 0U) {
            d_w1 = 2U * t;
        }
        if (4U * t + 1U > n || d_w1 != 2U * t) {
            return -1;
        }
    } else if (mode == SIEVE_MODE_ROBUST_B5) {
        if (d_w1 == 0U) {
            d_w1 = t;
        }
        if (3U * t + 1U > n || d_w1 != t) {
            return -1;
        }
        is_b5 = 1;
    } else {
        return -1;
    }

    P_poly = gate_get_threshold_poly((uint32_t)MLDSA_BETA);
    if (P_poly == NULL) {
        return -1;
    }

    y_vec = (mld_yvec *)sieve_alloc_aligned(sizeof(*y_vec));
    y_scratch =
        (mld_yvec_scratch *)sieve_alloc_aligned(sizeof(*y_scratch));
    w_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w_vec));
    w1_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w1_vec));
    w0_vec = (mld_polyveck *)sieve_alloc_aligned(sizeof(*w0_vec));

    /*
     * Workspace sizes:
     *   - poly_ws: max((2*t + 1) * max(W, Z), (t + 1) * 256 * SIEVE_SLOTS)
     *   - xi_poly and H_poly: (t + 1) * SIEVE_GATE_TABLE_LEN each
     */
    max_ws_elems =
        (2U * t + 1U) * ((SIEVE_W > SIEVE_Z) ? SIEVE_W : SIEVE_Z);
    if ((t + 1U) * (size_t)MLDSA_N * SIEVE_SLOTS > max_ws_elems) {
        max_ws_elems = (t + 1U) * (size_t)MLDSA_N * SIEVE_SLOTS;
    }
    poly_ws = (uint32_t *)malloc(max_ws_elems * sizeof(uint32_t));
    xi_poly = (uint32_t *)malloc((t + 1U) * SIEVE_GATE_TABLE_LEN *
                                 sizeof(uint32_t));
    H_poly = (uint32_t *)malloc((t + 1U) * SIEVE_GATE_TABLE_LEN *
                                sizeof(uint32_t));

    if (y_vec == NULL || y_scratch == NULL || w_vec == NULL ||
        w1_vec == NULL || w0_vec == NULL || poly_ws == NULL ||
        xi_poly == NULL || H_poly == NULL) {
        goto cleanup;
    }

    attempt_id = dealer->attempt_counter++;

    /* Sample y and decompose w = A*y until at-risk count <= SIEVE_SLOTS.
     */
    for (;;) {
        uint8_t rhoprime[MLDSA_CRHBYTES];

        derive_mask_rhoprime(rhoprime, dealer->master_seed, attempt_id,
                             resample_idx);
        mld_yvec_init(y_vec, rhoprime, 0U);
        mld_polyvec_matrix_pointwise_montgomery_yvec(w_vec, &dealer->mat,
                                                     y_vec, y_scratch);
        mld_polyveck_caddq(w_vec);

        for (k = 0U; k < MLDSA_K; k++) {
            w0_vec->vec[k] = w_vec->vec[k];
            mld_poly_decompose(&w1_vec->vec[k], &w0_vec->vec[k]);
        }

        memset(a_fq, 0, sizeof(a_fq));
        memset(G_fq, 0, sizeof(G_fq));
        slot_count = 0U;

        for (l = 0U; l < MLDSA_L; l++) {
            for (j = 0U; j < MLDSA_N; j++) {
                int32_t yv = y_vec->vec.vec[l].coeffs[j];
                int32_t ay = abs_i32(yv);
                if (ay >= MLDSA_GAMMA1 - 2 * MLDSA_BETA) {
                    if (slot_count < SIEVE_SLOTS) {
                        int32_t eps = (yv > 0) ? 1 : -1;
                        a_fq[slot_count] =
                            (uint32_t)(ay -
                                       (MLDSA_GAMMA1 - 2 * MLDSA_BETA));
                        fill_negacyclic_slot_row(G_fq, slot_count,
                                                 &dealer->s1_plain.vec[l],
                                                 j, eps);
                    }
                    slot_count++;
                }
            }
        }

        for (k = 0U; k < MLDSA_K; k++) {
            for (j = 0U; j < MLDSA_N; j++) {
                int32_t w0v = w0_vec->vec[k].coeffs[j];
                int32_t aw0 = abs_i32(w0v);
                if (aw0 >= MLDSA_GAMMA2 - 2 * MLDSA_BETA) {
                    if (slot_count < SIEVE_SLOTS) {
                        int32_t eps = (w0v > 0) ? -1 : 1;
                        a_fq[slot_count] =
                            (uint32_t)(aw0 -
                                       (MLDSA_GAMMA2 - 2 * MLDSA_BETA));
                        fill_negacyclic_slot_row(G_fq, slot_count,
                                                 &dealer->s2_plain.vec[k],
                                                 j, eps);
                    }
                    slot_count++;
                }
            }
        }

        if (slot_count <= SIEVE_SLOTS) {
            break;
        }
        dealer->total_discards++;
        discards_here++;
        resample_idx++;
    }

    if (dbg_out != NULL) {
        dbg_out->y = *y_vec;
        dbg_out->w = *w_vec;
        dbg_out->w1 = *w1_vec;
        dbg_out->w0 = *w0_vec;
        dbg_out->at_risk_count = slot_count;
        dbg_out->discards_before_accept = discards_here;
    }

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            y_fq[(size_t)l * MLDSA_N + j] =
                i32_to_fq(y_vec->vec.vec[l].coeffs[j]);
        }
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            w1_fq[(size_t)k * MLDSA_N + j] =
                (uint32_t)w1_vec->vec[k].coeffs[j];
        }
    }

    shake_fq_rng_init(&rng, dealer->master_seed, 0x5052455349473031ULL,
                      attempt_id);

    /* Sample slot masks xi_j and release mask u_mask in F_q^Z. */
    shake_fq_rng_sample_vec(&rng, xi_base, SIEVE_SLOTS);
    shake_fq_rng_sample_vec(&rng, u_mask_fq, SIEVE_Z);

    for (i = 0U; i < n; i++) {
        bundles[i].consumed = 0;
        bundles[i].has_b5 = is_b5;
        bundles[i].d_w1 = d_w1;
        bundles[i].theta_share = 0U;
        memset(bundles[i].theta_u_share, 0,
               sizeof(bundles[i].theta_u_share));
        memset(bundles[i].zero_2t_share, 0,
               sizeof(bundles[i].zero_2t_share));
    }

    /* Share y (deg t), w1 (deg d_w1), a (deg t), G (deg t), u_mask (deg
     * t), and either zero (deg 2*t) or (theta, theta * u_mask) (deg t). */
    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].y_share;
    }
    if (dealer_share_vec(dealer, &rng, share_ptrs, y_fq, t, SIEVE_Z,
                         poly_ws) != 0) {
        shake_fq_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].w1_share;
    }
    if (dealer_share_vec(dealer, &rng, share_ptrs, w1_fq, d_w1, SIEVE_W,
                         poly_ws) != 0) {
        shake_fq_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].a_share;
    }
    if (dealer_share_vec(dealer, &rng, share_ptrs, a_fq, t, SIEVE_SLOTS,
                         poly_ws) != 0) {
        shake_fq_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].G_share;
    }
    if (dealer_share_vec(dealer, &rng, share_ptrs, G_fq, t,
                         (size_t)MLDSA_N * SIEVE_SLOTS, poly_ws) != 0) {
        shake_fq_rng_release(&rng);
        goto cleanup;
    }

    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].u_mask_share;
    }
    if (dealer_share_vec(dealer, &rng, share_ptrs, u_mask_fq, t, SIEVE_Z,
                         poly_ws) != 0) {
        shake_fq_rng_release(&rng);
        goto cleanup;
    }

    if (!is_b5) {
        for (i = 0U; i < n; i++) {
            share_ptrs[i] = bundles[i].zero_2t_share;
        }
        if (dealer_share_vec(dealer, &rng, share_ptrs, NULL, 2U * t,
                             SIEVE_Z, poly_ws) != 0) {
            shake_fq_rng_release(&rng);
            goto cleanup;
        }
    } else {
        shake_fq_rng_sample_vec(&rng, &theta_fq, 1U);
        for (s = 0U; s < SIEVE_Z; s++) {
            theta_u_fq[s] = fq_mul(theta_fq, u_mask_fq[s]);
        }
        for (i = 0U; i < n; i++) {
            share_ptrs[i] = &bundles[i].theta_share;
        }
        if (dealer_share_vec(dealer, &rng, share_ptrs, &theta_fq, t, 1U,
                             poly_ws) != 0) {
            shake_fq_rng_release(&rng);
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            share_ptrs[i] = bundles[i].theta_u_share;
        }
        if (dealer_share_vec(dealer, &rng, share_ptrs, theta_u_fq, t,
                             SIEVE_Z, poly_ws) != 0) {
            shake_fq_rng_release(&rng);
            goto cleanup;
        }
    }

    /*
     * Build power-tuple sharing polynomials for (1, xi_j^1, ...,
     * xi_j^{4b}) and convert via gate_convert_powers into shifted gate
     * shares H_j(V) = P(V - xi_j), keeping [xi_j^1] consistent with Round
     * 2 slot openings.
     */
    for (s = 0U; s < SIEVE_SLOTS; s++) {
        uint32_t cur = 1U;
        size_t p_deg;
        for (p_deg = 0U; p_deg <= SIEVE_GATE_DEG; p_deg++) {
            xi_poly[p_deg * SIEVE_SLOTS + s] = cur;
            cur = fq_mul(cur, xi_base[s]);
        }
    }
    for (r = 1U; r <= t; r++) {
        uint32_t *tbl = xi_poly + r * SIEVE_GATE_TABLE_LEN;
        memset(tbl, 0, SIEVE_SLOTS * sizeof(uint32_t));
        shake_fq_rng_sample_vec(&rng, tbl + SIEVE_SLOTS,
                                SIEVE_GATE_DEG * SIEVE_SLOTS);
    }
    shake_fq_rng_release(&rng);

    /* Evaluate [xi_j^1] for each party from row 1 of the power tuple. */
    for (r = 0U; r <= t; r++) {
        const_ptrs[r] = xi_poly + r * SIEVE_GATE_TABLE_LEN + SIEVE_SLOTS;
    }
    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].xi_share;
    }
    dealer_eval_poly_rows(dealer, share_ptrs, const_ptrs, t, SIEVE_SLOTS);

    /* Convert power-tuple polynomial coefficients to H(V) = P(V - xi). */
    for (r = 0U; r <= t; r++) {
        if (gate_convert_powers(H_poly + r * SIEVE_GATE_TABLE_LEN, P_poly,
                                xi_poly + r * SIEVE_GATE_TABLE_LEN,
                                SIEVE_GATE_DEG, SIEVE_SLOTS) != 0) {
            goto cleanup;
        }
        const_ptrs[r] = H_poly + r * SIEVE_GATE_TABLE_LEN;
    }
    for (i = 0U; i < n; i++) {
        share_ptrs[i] = bundles[i].H_share;
    }
    dealer_eval_poly_rows(dealer, share_ptrs, const_ptrs, t,
                          SIEVE_GATE_TABLE_LEN);

    rc = 0;

cleanup:
    if (rc != 0 && bundles != NULL) {
        for (i = 0U; i < n; i++) {
            sieve_presig_bundle_wipe(&bundles[i]);
        }
    }
    sieve_wipe(y_fq, sizeof(y_fq));
    sieve_wipe(w1_fq, sizeof(w1_fq));
    sieve_wipe(a_fq, sizeof(a_fq));
    sieve_wipe(G_fq, sizeof(G_fq));
    sieve_wipe(xi_base, sizeof(xi_base));
    sieve_wipe(u_mask_fq, sizeof(u_mask_fq));
    sieve_wipe(&theta_fq, sizeof(theta_fq));
    sieve_wipe(theta_u_fq, sizeof(theta_u_fq));
    if (H_poly != NULL) {
        sieve_wipe(H_poly,
                   (t + 1U) * SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
        free(H_poly);
    }
    if (xi_poly != NULL) {
        sieve_wipe(xi_poly,
                   (t + 1U) * SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
        free(xi_poly);
    }
    if (poly_ws != NULL) {
        sieve_wipe(poly_ws, max_ws_elems * sizeof(uint32_t));
        free(poly_ws);
    }
    if (w0_vec != NULL) {
        sieve_wipe(w0_vec, sizeof(*w0_vec));
        free(w0_vec);
    }
    if (w1_vec != NULL) {
        sieve_wipe(w1_vec, sizeof(*w1_vec));
        free(w1_vec);
    }
    if (w_vec != NULL) {
        sieve_wipe(w_vec, sizeof(*w_vec));
        free(w_vec);
    }
    if (y_scratch != NULL) {
        sieve_wipe(y_scratch, sizeof(*y_scratch));
        free(y_scratch);
    }
    if (y_vec != NULL) {
        sieve_wipe(y_vec, sizeof(*y_vec));
        free(y_vec);
    }
    return rc;
}

int sieve_dealer_presign(sieve_dealer_t *dealer,
                         sieve_presig_bundle_t *bundles, size_t d_w1,
                         sieve_dealer_attempt_debug_t *dbg_out)
{
    if (dealer == NULL || (d_w1 != dealer->t && d_w1 != 2U * dealer->t)) {
        return -1;
    }
    return sieve_dealer_presign_mode(dealer, bundles, SIEVE_MODE_ABORT,
                                     d_w1, dbg_out);
}

void sieve_dealer_check_rejection_plain(
    const sieve_dealer_t *dealer, const sieve_dealer_attempt_debug_t *dbg,
    const mld_poly *c_poly, int *secret_accept_out, int *full_accept_out)
{
    mld_poly chat;
    mld_poly tmp;
    int reject_z = 0;
    int reject_r0 = 0;
    int ct0_ok = 1;
    unsigned int hint_weight = 0U;
    unsigned int l, k, j;

    if (secret_accept_out != NULL) {
        *secret_accept_out = 0;
    }
    if (full_accept_out != NULL) {
        *full_accept_out = 0;
    }
    if (dealer == NULL || dbg == NULL || c_poly == NULL) {
        return;
    }

    chat = *c_poly;
    mld_poly_ntt(&chat);

    for (l = 0U; l < MLDSA_L; l++) {
        mld_sk_s1hat_get_poly(&tmp, &dealer->s1hat, l);
        mld_poly_pointwise_montgomery(&tmp, &chat);
        mld_poly_invntt_tomont(&tmp);
        for (j = 0U; j < MLDSA_N; j++) {
            int32_t cs1_v = mod_q_centered_i64((int64_t)tmp.coeffs[j]);
            int32_t zv = dbg->y.vec.vec[l].coeffs[j] + cs1_v;
            if (abs_i32(zv) >= MLDSA_GAMMA1 - MLDSA_BETA) {
                reject_z = 1;
            }
        }
    }

    for (k = 0U; k < MLDSA_K; k++) {
        mld_poly ct0_p;

        mld_sk_s2hat_get_poly(&tmp, &dealer->s2hat, k);
        mld_poly_pointwise_montgomery(&tmp, &chat);
        mld_poly_invntt_tomont(&tmp);

        mld_sk_t0hat_get_poly(&ct0_p, &dealer->t0hat, k);
        mld_poly_pointwise_montgomery(&ct0_p, &chat);
        mld_poly_invntt_tomont(&ct0_p);

        for (j = 0U; j < MLDSA_N; j++) {
            int32_t cs2_v = mod_q_centered_i64((int64_t)tmp.coeffs[j]);
            int32_t ct0_v = mod_q_centered_i64((int64_t)ct0_p.coeffs[j]);
            int32_t w_minus_cs2 =
                mod_q_pos_i64((int64_t)dbg->w.vec[k].coeffs[j] - cs2_v);
            int32_t r0_v, r1_v;
            int32_t r_hint, h1_v, h0_v;

            mld_decompose(&r0_v, &r1_v, w_minus_cs2);
            if (abs_i32(r0_v) >= MLDSA_GAMMA2 - MLDSA_BETA) {
                reject_r0 = 1;
            }
            if (abs_i32(ct0_v) >= MLDSA_GAMMA2) {
                ct0_ok = 0;
            }
            r_hint = mod_q_pos_i64((int64_t)w_minus_cs2 + (int64_t)ct0_v);
            mld_decompose(&h0_v, &h1_v, r_hint);
            if (h1_v != r1_v) {
                hint_weight++;
            }
        }
    }

    if (!reject_z && !reject_r0) {
        if (secret_accept_out != NULL) {
            *secret_accept_out = 1;
        }
        if (ct0_ok && hint_weight <= MLDSA_OMEGA) {
            if (full_accept_out != NULL) {
                *full_accept_out = 1;
            }
        }
    }
}
