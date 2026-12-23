/*
 * MPC party context, ChaCha20 CSPRNG, Vandermonde / coordinator matrices,
 * round-statistics wrapper, in-process multi-thread `sim_net_t`
 * coordinator, and deterministic single-party replay transport.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>

#include "mpc/mpc_internal.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

/* -------------------------------------------------------------------------
 */
/* ChaCha20 CSPRNG (RFC 8439) */
/* -------------------------------------------------------------------------
 */

static uint32_t load_le32_local(const uint8_t b[4])
{
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8U) |
           ((uint32_t)b[2] << 16U) | ((uint32_t)b[3] << 24U);
}

static void store_le32_local(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8U) & 0xFFU);
    out[2] = (uint8_t)((v >> 16U) & 0xFFU);
    out[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static inline uint32_t rotl32(uint32_t x, unsigned int c)
{
    return (x << c) | (x >> (32U - c));
}

#define CHACHA_QR(a, b, c, d)         \
    do {                              \
        (a) += (b);                   \
        (d) = rotl32((d) ^ (a), 16U); \
        (c) += (d);                   \
        (b) = rotl32((b) ^ (c), 12U); \
        (a) += (b);                   \
        (d) = rotl32((d) ^ (a), 8U);  \
        (c) += (d);                   \
        (b) = rotl32((b) ^ (c), 7U);  \
    } while (0)

static void chacha20_refill(mpc_rng_t *rng)
{
    uint32_t st[16];
    uint32_t ws[16];
    int r;
    size_t i;

    st[0] = 0x61707865U;
    st[1] = 0x3320646EU;
    st[2] = 0x79622D32U;
    st[3] = 0x6B206574U;
    for (i = 0U; i < 8U; i++) {
        st[4U + i] = rng->key[i];
    }
    st[12] = (uint32_t)(rng->counter & 0xFFFFFFFFULL);
    st[13] = (uint32_t)(rng->counter >> 32U);
    st[14] = (uint32_t)(rng->nonce & 0xFFFFFFFFULL);
    st[15] = (uint32_t)(rng->nonce >> 32U);
    rng->counter++;

    memcpy(ws, st, sizeof(ws));
    for (r = 0; r < 10; r++) {
        CHACHA_QR(ws[0], ws[4], ws[8], ws[12]);
        CHACHA_QR(ws[1], ws[5], ws[9], ws[13]);
        CHACHA_QR(ws[2], ws[6], ws[10], ws[14]);
        CHACHA_QR(ws[3], ws[7], ws[11], ws[15]);

        CHACHA_QR(ws[0], ws[5], ws[10], ws[15]);
        CHACHA_QR(ws[1], ws[6], ws[11], ws[12]);
        CHACHA_QR(ws[2], ws[7], ws[8], ws[13]);
        CHACHA_QR(ws[3], ws[4], ws[9], ws[14]);
    }
    for (i = 0U; i < 16U; i++) {
        store_le32_local(rng->buf + 4U * i, ws[i] + st[i]);
    }
    rng->pos = 0U;
}

/*
 * Generate 16 consecutive ChaCha20 blocks (1024 bytes) in SoA layout
 * `ws[word][block]` so the compiler vectorizes all 16 blocks across SIMD
 * lanes while producing the exact RFC 8439 byte stream.
 */
static void chacha20_blocks16(mpc_rng_t *rng, uint8_t out[1024])
{
    static const uint32_t k_cst[4] = {0x61707865U, 0x3320646EU,
                                      0x79622D32U, 0x6B206574U};
    uint32_t init_st[16][16];
    uint32_t ws[16][16];
    size_t w, b;
    int r;

    for (b = 0U; b < 16U; b++) {
        uint64_t ctr = rng->counter + (uint64_t)b;
        init_st[0][b] = k_cst[0];
        init_st[1][b] = k_cst[1];
        init_st[2][b] = k_cst[2];
        init_st[3][b] = k_cst[3];
        init_st[4][b] = rng->key[0];
        init_st[5][b] = rng->key[1];
        init_st[6][b] = rng->key[2];
        init_st[7][b] = rng->key[3];
        init_st[8][b] = rng->key[4];
        init_st[9][b] = rng->key[5];
        init_st[10][b] = rng->key[6];
        init_st[11][b] = rng->key[7];
        init_st[12][b] = (uint32_t)(ctr & 0xFFFFFFFFULL);
        init_st[13][b] = (uint32_t)(ctr >> 32U);
        init_st[14][b] = (uint32_t)(rng->nonce & 0xFFFFFFFFULL);
        init_st[15][b] = (uint32_t)(rng->nonce >> 32U);
    }
    rng->counter += 16ULL;
    memcpy(ws, init_st, sizeof(ws));

#define QR16(ia, ib, ic, id)                                \
    do {                                                    \
        for (b = 0U; b < 16U; b++) {                        \
            ws[ia][b] += ws[ib][b];                         \
            ws[id][b] = rotl32(ws[id][b] ^ ws[ia][b], 16U); \
            ws[ic][b] += ws[id][b];                         \
            ws[ib][b] = rotl32(ws[ib][b] ^ ws[ic][b], 12U); \
            ws[ia][b] += ws[ib][b];                         \
            ws[id][b] = rotl32(ws[id][b] ^ ws[ia][b], 8U);  \
            ws[ic][b] += ws[id][b];                         \
            ws[ib][b] = rotl32(ws[ib][b] ^ ws[ic][b], 7U);  \
        }                                                   \
    } while (0)

    for (r = 0; r < 10; r++) {
        QR16(0, 4, 8, 12);
        QR16(1, 5, 9, 13);
        QR16(2, 6, 10, 14);
        QR16(3, 7, 11, 15);
        QR16(0, 5, 10, 15);
        QR16(1, 6, 11, 12);
        QR16(2, 7, 8, 13);
        QR16(3, 4, 9, 14);
    }
#undef QR16

    for (b = 0U; b < 16U; b++) {
        uint8_t *dst = out + b * 64U;
        for (w = 0U; w < 16U; w++) {
            store_le32_local(dst + 4U * w, ws[w][b] + init_st[w][b]);
        }
    }
}

#undef CHACHA_QR

static volatile int g_mpc_test_rng_fail = 0;

void mpc_test_set_rng_fail(int fail)
{
    g_mpc_test_rng_fail = (fail != 0) ? 1 : 0;
}

int mpc_os_random(uint8_t *out, size_t len)
{
    size_t off = 0U;

    if (len == 0U) {
        return 0;
    }
    if (out == NULL || g_mpc_test_rng_fail != 0) {
        return -1;
    }
    while (off < len) {
        ssize_t got = getrandom(out + off, len - off, 0U);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            sieve_wipe(out, len);
            return -1;
        }
        if (got == 0) {
            sieve_wipe(out, len);
            return -1;
        }
        off += (size_t)got;
    }
    return 0;
}

void mpc_os_random_or_abort(uint8_t *out, size_t len)
{
    if (mpc_os_random(out, len) != 0) {
        fprintf(stderr, "sieve: fatal OS entropy failure (getrandom)\n");
        abort();
    }
}

static void rng_load_key_words(mpc_rng_t *rng, const uint8_t key_bytes[32],
                               uint64_t domain)
{
    size_t i;

    for (i = 0U; i < 8U; i++) {
        rng->key[i] = load_le32_local(key_bytes + 4U * i);
    }
    rng->counter = 0ULL;
    rng->nonce = domain;
    sieve_wipe(rng->buf, sizeof(rng->buf));
    rng->pos = 64U;
}

void mpc_rng_init(mpc_rng_t *rng, uint64_t domain)
{
    uint8_t os_seed[32];

    if (rng == NULL) {
        abort();
    }
    mpc_os_random_or_abort(os_seed, sizeof(os_seed));
    rng_load_key_words(rng, os_seed, domain);
    sieve_wipe(os_seed, sizeof(os_seed));
}

void mpc_rng_init_bench_seed(mpc_rng_t *rng, const uint8_t seed[32],
                             uint64_t domain)
{
    if (rng == NULL || seed == NULL) {
        fprintf(stderr,
                "sieve: mpc_rng_init_bench_seed requires non-NULL seed\n");
        abort();
    }
    rng_load_key_words(rng, seed, domain);
}

static void mpc_rng_bytes_body(mpc_rng_t *rng, uint8_t *out, size_t len)
{
    size_t off = 0U;
    while (off < len) {
        size_t avail;
        size_t take;
        if (rng->pos >= 64U) {
            chacha20_refill(rng);
        }
        avail = 64U - rng->pos;
        take = (len - off < avail) ? (len - off) : avail;
        memcpy(out + off, rng->buf + rng->pos, take);
        rng->pos += take;
        off += take;
    }
}

void mpc_rng_bytes(mpc_rng_t *rng, uint8_t *out, size_t len)
{
    SPROF_XBEGIN(SPROF_X_PRG, sp_t0);
    mpc_rng_bytes_body(rng, out, len);
    SPROF_XEND(SPROF_X_PRG, sp_t0);
}

uint32_t mpc_rng_fq(mpc_rng_t *rng)
{
    for (;;) {
        uint8_t b[3];
        uint32_t v;
        if (rng->pos + 3U <= 64U) {
            b[0] = rng->buf[rng->pos];
            b[1] = rng->buf[rng->pos + 1U];
            b[2] = rng->buf[rng->pos + 2U];
            rng->pos += 3U;
        } else {
            mpc_rng_bytes(rng, b, 3U);
        }
        v = ((uint32_t)b[0] | ((uint32_t)b[1] << 8U) |
             ((uint32_t)b[2] << 16U)) &
            0x7FFFFFU;
        if (v < FQ_Q) {
            return v;
        }
    }
}

static void mpc_rng_fq_vec_body(mpc_rng_t *rng, uint32_t *out,
                                size_t count)
{
    uint8_t stream[64U + 1024U];
    size_t i = 0U;

    while (count - i >= 365U) {
        size_t rem = (rng->pos < 64U) ? (64U - rng->pos) : 0U;
        size_t tot = rem + 1024U;
        size_t off = 0U;
        size_t left;

        if (rem > 0U) {
            memcpy(stream, rng->buf + rng->pos, rem);
        }
        chacha20_blocks16(rng, stream + rem);

        for (; off + 12U <= tot; off += 12U) {
            const uint8_t *p = stream + off;
            uint32_t v0 = ((uint32_t)p[0] | ((uint32_t)p[1] << 8U) |
                           ((uint32_t)p[2] << 16U)) &
                          0x7FFFFFU;
            uint32_t v1 = ((uint32_t)p[3] | ((uint32_t)p[4] << 8U) |
                           ((uint32_t)p[5] << 16U)) &
                          0x7FFFFFU;
            uint32_t v2 = ((uint32_t)p[6] | ((uint32_t)p[7] << 8U) |
                           ((uint32_t)p[8] << 16U)) &
                          0x7FFFFFU;
            uint32_t v3 = ((uint32_t)p[9] | ((uint32_t)p[10] << 8U) |
                           ((uint32_t)p[11] << 16U)) &
                          0x7FFFFFU;
            if (v0 < FQ_Q && v1 < FQ_Q && v2 < FQ_Q && v3 < FQ_Q) {
                out[i + 0U] = v0;
                out[i + 1U] = v1;
                out[i + 2U] = v2;
                out[i + 3U] = v3;
                i += 4U;
            } else {
                if (v0 < FQ_Q) {
                    out[i++] = v0;
                }
                if (v1 < FQ_Q) {
                    out[i++] = v1;
                }
                if (v2 < FQ_Q) {
                    out[i++] = v2;
                }
                if (v3 < FQ_Q) {
                    out[i++] = v3;
                }
            }
        }
        for (; off + 3U <= tot; off += 3U) {
            const uint8_t *p = stream + off;
            uint32_t v = ((uint32_t)p[0] | ((uint32_t)p[1] << 8U) |
                          ((uint32_t)p[2] << 16U)) &
                         0x7FFFFFU;
            if (v < FQ_Q) {
                out[i++] = v;
            }
        }
        left = tot - off;
        if (left > 0U) {
            memcpy(rng->buf + (64U - left), stream + off, left);
        }
        rng->pos = 64U - left;
    }

    while (i < count) {
        if (rng->pos + 3U <= 64U) {
            const uint8_t *p = rng->buf + rng->pos;
            uint32_t v = ((uint32_t)p[0] | ((uint32_t)p[1] << 8U) |
                          ((uint32_t)p[2] << 16U)) &
                         0x7FFFFFU;
            rng->pos += 3U;
            if (v < FQ_Q) {
                out[i++] = v;
            }
        } else {
            out[i++] = mpc_rng_fq(rng);
        }
    }
}

void mpc_rng_fq_vec(mpc_rng_t *rng, uint32_t *out, size_t count)
{
    SPROF_XBEGIN(SPROF_X_PRG, sp_t0);
    mpc_rng_fq_vec_body(rng, out, count);
    SPROF_XEND(SPROF_X_PRG, sp_t0);
}

fq4_t mpc_rng_fq4(mpc_rng_t *rng)
{
    fq4_t r;
    mpc_rng_fq_vec(rng, r.c, 4U);
    return r;
}

/* -------------------------------------------------------------------------
 */
/* Party Context & Precomputed Vandermonde Tables */
/* -------------------------------------------------------------------------
 */

/*
 * Precompute the (k x k) inverse Vandermonde matrix on `parties[0 .. k -
 * 1]` where k = t + 1: entry [j * k + u] is the coefficient of Y^j in the
 * u-th Lagrange basis polynomial L_u(Y) = prod_{v != u} (Y - a_v) / (a_u -
 * a_v).
 */
static int compute_inv_vandermonde(uint32_t *inv_v, const uint8_t *parties,
                                   size_t k)
{
    uint32_t master[SHAMIR_MAX_PARTIES + 1U];
    uint32_t quot[SHAMIR_MAX_PARTIES];
    uint32_t denoms[SHAMIR_MAX_PARTIES] = {0};
    uint32_t inv_denoms[SHAMIR_MAX_PARTIES] = {0};
    size_t i, u, j;

    memset(master, 0, sizeof(master));
    master[0] = 1U;
    for (i = 0U; i < k; i++) {
        uint32_t neg_a = fq_neg((uint32_t)parties[i]);
        size_t d;
        master[i + 1U] = master[i];
        for (d = i; d >= 1U; d--) {
            master[d] = fq_add(master[d - 1U], fq_mul(neg_a, master[d]));
        }
        master[0] = fq_mul(neg_a, master[0]);
    }

    for (u = 0U; u < k; u++) {
        uint32_t au = (uint32_t)parties[u];
        uint32_t prod = 1U;
        for (i = 0U; i < k; i++) {
            if (i != u) {
                prod = fq_mul(prod, fq_sub(au, (uint32_t)parties[i]));
            }
        }
        denoms[u] = prod;
    }
    fq_batch_inv(inv_denoms, denoms, k);

    for (u = 0U; u < k; u++) {
        uint32_t au = (uint32_t)parties[u];
        uint32_t w = inv_denoms[u];
        quot[k - 1U] = master[k];
        for (j = k - 1U; j > 0U; j--) {
            quot[j - 1U] = fq_add(master[j], fq_mul(au, quot[j]));
        }
        for (j = 0U; j < k; j++) {
            inv_v[j * k + u] = fq_mul(quot[j], w);
        }
    }
    return 0;
}

static int party_init_common(mpc_party_t *party, size_t n, size_t t,
                             size_t self_idx, const uint8_t *parties,
                             mpc_transport_t *transport)
{
    uint8_t default_parties[SHAMIR_MAX_PARTIES];
    const uint8_t *pts = parties;
    size_t extract_rows;
    size_t max_deg;
    size_t k_t1;
    size_t i, k;

    if (party == NULL || transport == NULL || t == 0U || n < 2U * t + 1U ||
        n > SHAMIR_MAX_PARTIES || self_idx >= n) {
        return MPC_ABORT;
    }

    memset(party, 0, sizeof(*party));
    if (pts == NULL) {
        for (i = 0U; i < n; i++) {
            default_parties[i] = (uint8_t)(i + 1U);
        }
        pts = default_parties;
    }

    party->n = n;
    party->t = t;
    party->self_idx = self_idx;
    party->self_id = pts[self_idx];
    memcpy(party->parties, pts, n * sizeof(uint8_t));
    party->transport = transport;
    party->verify_reps = MPC_DEFAULT_VERIFY_REPS;

    if (shamir_parity_init(&party->parity_t, pts, n, t) != 0) {
        mpc_party_free(party);
        return MPC_ABORT;
    }
    if (shamir_parity_init(&party->parity_2t, pts, n, 2U * t) != 0) {
        mpc_party_free(party);
        return MPC_ABORT;
    }
    if (shamir_lagrange_zero(party->lambda_all, pts, n) != 0) {
        mpc_party_free(party);
        return MPC_ABORT;
    }
    party->inv_lambda_all0 = fq_inv(party->lambda_all[0]);

    if (shamir_lagrange_zero(party->lambda_T, pts, 2U * t + 1U) != 0) {
        mpc_party_free(party);
        return MPC_ABORT;
    }

    max_deg = n - 1U;
    extract_rows = n - t;
    k_t1 = t + 1U;

    party->alpha_pow =
        (uint32_t *)calloc(n * (max_deg + 1U), sizeof(uint32_t));
    party->extract_V =
        (uint32_t *)calloc(extract_rows * n, sizeof(uint32_t));
    party->expand_C = (uint32_t *)calloc(n * t, sizeof(uint32_t));
    party->inv_vand_t1 = (uint32_t *)calloc(k_t1 * k_t1, sizeof(uint32_t));
    party->round_stats_cap = 64U;
    party->round_bytes_sent =
        (uint64_t *)calloc(party->round_stats_cap, sizeof(uint64_t));
    party->round_bytes_recv =
        (uint64_t *)calloc(party->round_stats_cap, sizeof(uint64_t));

    if (!party->alpha_pow || !party->extract_V || !party->expand_C ||
        !party->inv_vand_t1 || !party->round_bytes_sent ||
        !party->round_bytes_recv) {
        mpc_party_free(party);
        return MPC_ABORT;
    }

    for (i = 0U; i < n; i++) {
        uint32_t ai = (uint32_t)pts[i];
        uint32_t pwr = 1U;
        for (k = 0U; k <= max_deg; k++) {
            party->alpha_pow[i * (max_deg + 1U) + k] = pwr;
            pwr = fq_mul(pwr, ai);
        }
    }

    /* Vandermonde extraction matrix V_{a, j} = parties[j]^a (0 <= a <
     * n-t). */
    for (k = 0U; k < extract_rows; k++) {
        for (i = 0U; i < n; i++) {
            party->extract_V[k * n + i] =
                party->alpha_pow[i * (max_deg + 1U) + k];
        }
    }

    /* Coordinator expansion matrix C_{i, b} = parties[i]^b (0 <= b < t).
     */
    for (i = 0U; i < n; i++) {
        for (k = 0U; k < t; k++) {
            party->expand_C[i * t + k] =
                party->alpha_pow[i * (max_deg + 1U) + k];
        }
    }

    compute_inv_vandermonde(party->inv_vand_t1, pts, k_t1);
    return MPC_OK;
}

int mpc_party_init(mpc_party_t *party, size_t n, size_t t, size_t self_idx,
                   const uint8_t *parties, mpc_transport_t *transport)
{
    if (party_init_common(party, n, t, self_idx, parties, transport) !=
        MPC_OK) {
        return MPC_ABORT;
    }
    mpc_rng_init(&party->rng, (uint64_t)self_idx + 1ULL);
    return MPC_OK;
}

int mpc_party_init_bench_seed(mpc_party_t *party, size_t n, size_t t,
                              size_t self_idx, const uint8_t *parties,
                              mpc_transport_t *transport,
                              const uint8_t seed[32])
{
    if (seed == NULL) {
        return MPC_ABORT;
    }
    if (party_init_common(party, n, t, self_idx, parties, transport) !=
        MPC_OK) {
        return MPC_ABORT;
    }
    mpc_rng_init_bench_seed(&party->rng, seed, (uint64_t)self_idx + 1ULL);
    return MPC_OK;
}

void mpc_party_clear_dealings(mpc_party_t *party)
{
    size_t c, d;
    if (party == NULL) {
        return;
    }
    for (c = 0U; c < MPC_MAX_DEG_CLASSES; c++) {
        mpc_degcheck_buf_t *dc = &party->deg_classes[c];
        for (d = 0U; d < SHAMIR_MAX_PARTIES; d++) {
            if (dc->shares[d] != NULL && dc->cap_per_dealer[d] > 0U) {
                sieve_wipe(dc->shares[d],
                           dc->cap_per_dealer[d] * sizeof(uint32_t));
            }
            free(dc->shares[d]);
            dc->shares[d] = NULL;
            dc->count_per_dealer[d] = 0U;
            dc->cap_per_dealer[d] = 0U;
        }
        dc->active = 0;
    }
}

void mpc_party_set_record_dealings(mpc_party_t *party, int enable)
{
    if (party == NULL) {
        return;
    }
    party->record_dealings = enable ? 1 : 0;
}

int mpc_party_set_verify_reps(mpc_party_t *party, size_t verify_reps)
{
    if (party == NULL || verify_reps == 0U) {
        return MPC_ABORT;
    }
    party->verify_reps = verify_reps;
    return MPC_OK;
}

size_t mpc_party_get_verify_reps(const mpc_party_t *party)
{
    if (party == NULL || party->verify_reps == 0U) {
        return MPC_DEFAULT_VERIFY_REPS;
    }
    return party->verify_reps;
}

void mpc_party_free(mpc_party_t *party)
{
    if (party == NULL) {
        return;
    }
    mpc_party_clear_dealings(party);
    shamir_parity_free(&party->parity_t);
    shamir_parity_free(&party->parity_2t);
    free(party->alpha_pow);
    free(party->extract_V);
    free(party->expand_C);
    free(party->inv_vand_t1);
    free(party->round_bytes_sent);
    free(party->round_bytes_recv);
    if (party->tx_scratch != NULL && party->tx_scratch_cap > 0U) {
        sieve_wipe(party->tx_scratch, party->tx_scratch_cap);
    }
    free(party->tx_scratch);
    sieve_wipe(party, sizeof(*party));
}

void mpc_party_reset_stats(mpc_party_t *party)
{
    if (party == NULL) {
        return;
    }
    party->rounds_executed = 0U;
    party->total_bytes_sent = 0ULL;
    party->total_bytes_recv = 0ULL;
    if (party->round_bytes_sent != NULL && party->round_stats_cap > 0U) {
        memset(party->round_bytes_sent, 0,
               party->round_stats_cap * sizeof(uint64_t));
        memset(party->round_bytes_recv, 0,
               party->round_stats_cap * sizeof(uint64_t));
    }
}

uint8_t *mpc_party_tx_buf(mpc_party_t *party, size_t needed)
{
    size_t new_cap;
    uint8_t *nb;

    if (needed == 0U) {
        needed = 1U;
    }
    if (needed <= party->tx_scratch_cap) {
        return party->tx_scratch;
    }
    new_cap =
        (party->tx_scratch_cap == 0U) ? 4096U : party->tx_scratch_cap * 2U;
    if (new_cap < needed) {
        new_cap = needed;
    }
    nb = (uint8_t *)realloc(party->tx_scratch, new_cap);
    if (nb == NULL) {
        return NULL;
    }
    party->tx_scratch = nb;
    party->tx_scratch_cap = new_cap;
    return party->tx_scratch;
}

int mpc_record_dealing(mpc_party_t *party, size_t deg, int is_zero,
                       size_t dealer_idx, const uint32_t *shares,
                       size_t count)
{
    size_t c;
    mpc_degcheck_buf_t *slot = NULL;

    if (!party->record_dealings || count == 0U) {
        return MPC_OK;
    }
    for (c = 0U; c < MPC_MAX_DEG_CLASSES; c++) {
        if (party->deg_classes[c].active &&
            party->deg_classes[c].degree == deg &&
            party->deg_classes[c].is_zero_const == is_zero) {
            slot = &party->deg_classes[c];
            break;
        }
    }
    if (slot == NULL) {
        for (c = 0U; c < MPC_MAX_DEG_CLASSES; c++) {
            if (!party->deg_classes[c].active) {
                slot = &party->deg_classes[c];
                slot->active = 1;
                slot->degree = deg;
                slot->is_zero_const = is_zero;
                slot->n = party->n;
                break;
            }
        }
    }
    if (slot == NULL || dealer_idx >= party->n) {
        return MPC_ABORT;
    }

    if (slot->count_per_dealer[dealer_idx] + count >
        slot->cap_per_dealer[dealer_idx]) {
        size_t nc = (slot->cap_per_dealer[dealer_idx] == 0U)
                        ? 256U
                        : slot->cap_per_dealer[dealer_idx] * 2U;
        uint32_t *nb;
        if (nc < slot->count_per_dealer[dealer_idx] + count) {
            nc = slot->count_per_dealer[dealer_idx] + count;
        }
        nb = (uint32_t *)realloc(slot->shares[dealer_idx],
                                 nc * sizeof(uint32_t));
        if (nb == NULL) {
            return MPC_ABORT;
        }
        slot->shares[dealer_idx] = nb;
        slot->cap_per_dealer[dealer_idx] = nc;
    }
    memcpy(slot->shares[dealer_idx] + slot->count_per_dealer[dealer_idx],
           shares, count * sizeof(uint32_t));
    slot->count_per_dealer[dealer_idx] += count;
    return MPC_OK;
}

int mpc_round_exchange(mpc_party_t *party, const uint8_t *send_mask,
                       const uint8_t *const *send_bufs,
                       const size_t *send_lens, const uint8_t *recv_mask,
                       const uint8_t **recv_bufs_out,
                       size_t *recv_lens_out)
{
    uint64_t b_sent = 0ULL;
    uint64_t b_recv = 0ULL;
    size_t r_idx;
    int rc;

    if (party == NULL || party->transport == NULL ||
        party->transport->exchange == NULL) {
        return MPC_ABORT;
    }

    r_idx = party->rounds_executed;
    if (r_idx >= party->round_stats_cap) {
        size_t nc = party->round_stats_cap * 2U;
        uint64_t *ns = (uint64_t *)realloc(party->round_bytes_sent,
                                           nc * sizeof(uint64_t));
        uint64_t *nr;
        if (ns == NULL) {
            return MPC_ABORT;
        }
        party->round_bytes_sent = ns;
        nr = (uint64_t *)realloc(party->round_bytes_recv,
                                 nc * sizeof(uint64_t));
        if (nr == NULL) {
            return MPC_ABORT;
        }
        party->round_bytes_recv = nr;
        memset(party->round_bytes_sent + party->round_stats_cap, 0,
               (nc - party->round_stats_cap) * sizeof(uint64_t));
        memset(party->round_bytes_recv + party->round_stats_cap, 0,
               (nc - party->round_stats_cap) * sizeof(uint64_t));
        party->round_stats_cap = nc;
    }

    {
#ifdef SIEVE_PROFILE
        uint64_t io_t0 = sieve_prof_rdtsc();
#endif
        rc = party->transport->exchange(
            party->transport->impl, r_idx, party->self_idx, party->n,
            send_mask, send_bufs, send_lens, recv_mask, recv_bufs_out,
            recv_lens_out, &b_sent, &b_recv);
#ifdef SIEVE_PROFILE
        g_sieve_prof_cycles[SPROF_PREP_TRANSPORT_IO] +=
            (sieve_prof_rdtsc() - io_t0);
#endif
    }

    party->round_bytes_sent[r_idx] = b_sent;
    party->round_bytes_recv[r_idx] = b_recv;
    party->total_bytes_sent += b_sent;
    party->total_bytes_recv += b_recv;
    party->rounds_executed++;
    return rc;
}

int mpc_round_broadcast(mpc_party_t *party, const uint8_t *send_buf,
                        size_t send_len, const uint8_t **recv_bufs_out,
                        size_t *recv_lens_out)
{
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    size_t send_lens[SHAMIR_MAX_PARTIES];
    size_t i;

    if (party == NULL) {
        return MPC_ABORT;
    }
    for (i = 0U; i < party->n; i++) {
        send_bufs[i] = send_buf;
        send_lens[i] = send_len;
    }
    if (mpc_round_exchange(party, NULL, send_bufs, send_lens, NULL,
                           recv_bufs_out, recv_lens_out) != 0) {
        return MPC_ABORT;
    }
    if (recv_bufs_out != NULL) {
        recv_bufs_out[party->self_idx] = send_buf;
    }
    if (recv_lens_out != NULL) {
        recv_lens_out[party->self_idx] = send_len;
    }
    return MPC_OK;
}

/* -------------------------------------------------------------------------
 */
/* In-Process Multi-Party Simulator (`mpc_sim_shared_t` + `mpc_replay_t`)
 */
/* -------------------------------------------------------------------------
 */

typedef struct {
    uint8_t *slab;
    size_t off[SHAMIR_MAX_PARTIES];
    size_t len[SHAMIR_MAX_PARTIES];
    uint8_t present[SHAMIR_MAX_PARTIES];
    uint64_t bytes_sent;
    uint64_t bytes_recv;
} mpc_p0_round_rec_t;

typedef struct {
    const uint8_t *send_mask;
    const uint8_t *const *send_bufs;
    const size_t *send_lens;
    const uint8_t *recv_mask;
    uint8_t *rx_slab;
    size_t rx_slab_cap;
    size_t rx_off[SHAMIR_MAX_PARTIES];
    size_t rx_len[SHAMIR_MAX_PARTIES];
    uint8_t rx_ok[SHAMIR_MAX_PARTIES];
    uint64_t sent_bytes;
    uint64_t recv_bytes;
    int status;
} mpc_sim_slot_t;

struct mpc_sim_shared {
    size_t n;
    sim_net_t net;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    size_t active_threads;
    size_t arrived;
    size_t cur_round;

    mpc_sim_slot_t slots[SHAMIR_MAX_PARTIES];

    size_t num_corrupt;
    mpc_corrupt_rule_t corrupt_rules[MPC_MAX_CORRUPT_RULES];

    int record_party0;
    size_t rec_count;
    size_t rec_cap;
    mpc_p0_round_rec_t *recs;
};

static int slot_ensure_rx_cap(mpc_sim_slot_t *slot, size_t needed)
{
    size_t nc;
    uint8_t *nb;
    if (needed == 0U) {
        needed = 1U;
    }
    if (needed <= slot->rx_slab_cap) {
        return 0;
    }
    nc = (slot->rx_slab_cap == 0U) ? 4096U : slot->rx_slab_cap * 2U;
    if (nc < needed) {
        nc = needed;
    }
    nb = (uint8_t *)realloc(slot->rx_slab, nc);
    if (nb == NULL) {
        return -1;
    }
    slot->rx_slab = nb;
    slot->rx_slab_cap = nc;
    return 0;
}

static void sim_configure_link_corrupt(mpc_sim_shared_t *sim,
                                       size_t round_idx, size_t sender,
                                       size_t dst)
{
    size_t k;
    sim_net_clear_corrupt(&sim->net);
    for (k = 0U; k < sim->num_corrupt; k++) {
        const mpc_corrupt_rule_t *r = &sim->corrupt_rules[k];
        if (r->round == round_idx && r->sender_idx == sender &&
            (r->target_idx < 0 || (size_t)r->target_idx == dst)) {
            if (r->kind == SIM_CORRUPT_ADD_SHARE) {
                (void)sim_net_corrupt_share(
                    &sim->net, 0U, sender, (int)dst, r->payload_offset,
                    r->num_elems, r->index, r->delta);
            } else if (r->kind == SIM_CORRUPT_XOR_BYTE) {
                (void)sim_net_corrupt_byte(&sim->net, 0U, sender, (int)dst,
                                           r->index, (uint8_t)r->delta);
            } else if (r->kind == SIM_CORRUPT_DROP) {
                (void)sim_net_corrupt_drop(&sim->net, 0U, sender,
                                           (int)dst);
            }
            break;
        }
    }
}

static int sim_record_p0_round(mpc_sim_shared_t *sim,
                               const mpc_sim_slot_t *s0)
{
    mpc_p0_round_rec_t *rec;
    size_t total_rx = 0U;
    size_t p;

    if (sim->rec_count >= sim->rec_cap) {
        size_t nc = (sim->rec_cap == 0U) ? 32U : sim->rec_cap * 2U;
        mpc_p0_round_rec_t *nr = (mpc_p0_round_rec_t *)realloc(
            sim->recs, nc * sizeof(mpc_p0_round_rec_t));
        if (nr == NULL) {
            return -1;
        }
        memset(nr + sim->rec_cap, 0,
               (nc - sim->rec_cap) * sizeof(mpc_p0_round_rec_t));
        sim->recs = nr;
        sim->rec_cap = nc;
    }

    rec = &sim->recs[sim->rec_count];
    free(rec->slab);
    memset(rec, 0, sizeof(*rec));

    for (p = 0U; p < sim->n; p++) {
        if (s0->rx_ok[p]) {
            total_rx += s0->rx_len[p];
        }
    }
    rec->slab = (uint8_t *)malloc((total_rx == 0U) ? 1U : total_rx);
    if (rec->slab == NULL) {
        return -1;
    }

    total_rx = 0U;
    for (p = 0U; p < sim->n; p++) {
        if (s0->rx_ok[p]) {
            rec->present[p] = 1U;
            rec->off[p] = total_rx;
            rec->len[p] = s0->rx_len[p];
            if (s0->rx_len[p] > 0U) {
                memcpy(rec->slab + total_rx, s0->rx_slab + s0->rx_off[p],
                       s0->rx_len[p]);
            }
            total_rx += s0->rx_len[p];
        }
    }
    rec->bytes_sent = s0->sent_bytes;
    rec->bytes_recv = s0->recv_bytes;
    sim->rec_count++;
    return 0;
}

static void sim_dispatch_round_locked(mpc_sim_shared_t *sim)
{
    size_t n = sim->n;
    size_t r_idx = sim->cur_round;
    size_t max_len = 1U;
    size_t s, d;

    sim_net_clear_messages(&sim->net);
    for (s = 0U; s < n; s++) {
        const mpc_sim_slot_t *sl = &sim->slots[s];
        for (d = 0U; d < n; d++) {
            if (d == s) {
                continue;
            }
            if (sl->send_mask == NULL || sl->send_mask[d] != 0U) {
                if (sl->send_lens[d] > max_len) {
                    max_len = sl->send_lens[d];
                }
            }
        }
    }

    if (sim_net_ensure_cap(&sim->net, 0U, max_len) != 0) {
        for (d = 0U; d < n; d++) {
            sim->slots[d].status = MPC_ABORT;
        }
        return;
    }

    for (s = 0U; s < n; s++) {
        mpc_sim_slot_t *sl = &sim->slots[s];
        sl->sent_bytes = 0ULL;
        for (d = 0U; d < n; d++) {
            if (d == s) {
                continue;
            }
            if (sl->send_mask == NULL || sl->send_mask[d] != 0U) {
                const uint8_t *buf =
                    (sl->send_bufs != NULL) ? sl->send_bufs[d] : NULL;
                size_t len =
                    (sl->send_lens != NULL) ? sl->send_lens[d] : 0U;
                sim_configure_link_corrupt(sim, r_idx, s, d);
                if (sim_net_send(&sim->net, 0U, s, d, buf, len) != 0) {
                    sl->status = MPC_ABORT;
                }
            }
        }
        sl->sent_bytes = sim->net.bytes_sent[s][0];
    }
    sim_net_clear_corrupt(&sim->net);

    for (d = 0U; d < n; d++) {
        mpc_sim_slot_t *dl = &sim->slots[d];
        size_t needed = 0U;
        size_t off = 0U;
        dl->recv_bytes = 0ULL;
        dl->status = MPC_OK;
        memset(dl->rx_ok, 0, n * sizeof(uint8_t));
        memset(dl->rx_len, 0, n * sizeof(size_t));
        memset(dl->rx_off, 0, n * sizeof(size_t));

        for (s = 0U; s < n; s++) {
            size_t rlen = 0U;
            const uint8_t *ptr;
            if (s == d) {
                continue;
            }
            if (dl->recv_mask != NULL && dl->recv_mask[s] == 0U) {
                continue;
            }
            ptr = sim_net_recv(&sim->net, 0U, s, d, &rlen);
            if (ptr == NULL) {
                dl->status = MPC_ABORT;
            } else {
                needed += rlen;
            }
        }

        if (slot_ensure_rx_cap(dl, needed) != 0) {
            dl->status = MPC_ABORT;
            continue;
        }

        for (s = 0U; s < n; s++) {
            size_t rlen = 0U;
            const uint8_t *ptr;
            if (s == d) {
                continue;
            }
            if (dl->recv_mask != NULL && dl->recv_mask[s] == 0U) {
                continue;
            }
            ptr = sim_net_recv(&sim->net, 0U, s, d, &rlen);
            if (ptr != NULL) {
                dl->rx_ok[s] = 1U;
                dl->rx_off[s] = off;
                dl->rx_len[s] = rlen;
                if (rlen > 0U) {
                    memcpy(dl->rx_slab + off, ptr, rlen);
                }
                off += rlen;
                dl->recv_bytes += (uint64_t)rlen;
            }
        }
    }

    if (sim->record_party0) {
        (void)sim_record_p0_round(sim, &sim->slots[0]);
    }
}

static int sim_exchange_cb(void *impl, size_t round_idx, size_t self_idx,
                           size_t n, const uint8_t *send_mask,
                           const uint8_t *const *send_bufs,
                           const size_t *send_lens,
                           const uint8_t *recv_mask,
                           const uint8_t **recv_bufs_out,
                           size_t *recv_lens_out, uint64_t *bytes_sent_out,
                           uint64_t *bytes_recv_out)
{
    mpc_sim_endpoint_t *ep = (mpc_sim_endpoint_t *)impl;
    mpc_sim_shared_t *sim = ep->shared;
    mpc_sim_slot_t *sl;
    size_t s;

    (void)round_idx;
    if (sim == NULL || self_idx != ep->party_idx || n != sim->n) {
        return MPC_ABORT;
    }

    pthread_mutex_lock(&sim->mu);
    if (sim->active_threads < sim->n) {
        pthread_mutex_unlock(&sim->mu);
        return MPC_ABORT;
    }

    sl = &sim->slots[self_idx];
    sl->send_mask = send_mask;
    sl->send_bufs = send_bufs;
    sl->send_lens = send_lens;
    sl->recv_mask = recv_mask;

    {
        size_t my_round = sim->cur_round;
        sim->arrived++;
        if (sim->arrived == sim->n) {
            sim_dispatch_round_locked(sim);
            sim->arrived = 0U;
            sim->cur_round++;
            pthread_cond_broadcast(&sim->cv);
        } else {
            while (sim->cur_round == my_round &&
                   sim->active_threads == sim->n) {
                pthread_cond_wait(&sim->cv, &sim->mu);
            }
            if (sim->cur_round == my_round &&
                sim->active_threads < sim->n) {
                pthread_mutex_unlock(&sim->mu);
                return MPC_ABORT;
            }
        }
    }
    pthread_mutex_unlock(&sim->mu);

    *bytes_sent_out = sl->sent_bytes;
    *bytes_recv_out = sl->recv_bytes;

    if (recv_bufs_out != NULL && recv_lens_out != NULL) {
        for (s = 0U; s < n; s++) {
            if (s != self_idx && sl->rx_ok[s]) {
                recv_bufs_out[s] = sl->rx_slab + sl->rx_off[s];
                recv_lens_out[s] = sl->rx_len[s];
            } else {
                recv_bufs_out[s] = NULL;
                recv_lens_out[s] = 0U;
            }
        }
    }

    return sl->status;
}

int mpc_sim_init(mpc_sim_shared_t **sim_out,
                 mpc_sim_endpoint_t *endpoints_out, size_t n,
                 size_t init_cap, int record_party0)
{
    mpc_sim_shared_t *sim;
    size_t i;

    if (sim_out == NULL || endpoints_out == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES) {
        return MPC_ABORT;
    }
    if (init_cap == 0U) {
        init_cap = 256U;
    }

    sim = (mpc_sim_shared_t *)calloc(1U, sizeof(*sim));
    if (sim == NULL) {
        return MPC_ABORT;
    }
    sim->n = n;
    sim->active_threads = n;
    sim->record_party0 = record_party0 ? 1 : 0;

    if (sim_net_init(&sim->net, n, init_cap, 16U, 16U) != 0) {
        free(sim);
        return MPC_ABORT;
    }
    pthread_mutex_init(&sim->mu, NULL);
    pthread_cond_init(&sim->cv, NULL);

    for (i = 0U; i < n; i++) {
        endpoints_out[i].shared = sim;
        endpoints_out[i].party_idx = i;
        endpoints_out[i].transport.impl = &endpoints_out[i];
        endpoints_out[i].transport.exchange = sim_exchange_cb;
    }

    *sim_out = sim;
    return MPC_OK;
}

static void sim_free_records(mpc_sim_shared_t *sim)
{
    size_t i;
    for (i = 0U; i < sim->rec_cap; i++) {
        free(sim->recs[i].slab);
        sim->recs[i].slab = NULL;
    }
    sim->rec_count = 0U;
}

void mpc_sim_reset(mpc_sim_shared_t *sim)
{
    if (sim == NULL) {
        return;
    }
    sim_net_reset(&sim->net);
    sim->active_threads = sim->n;
    sim->arrived = 0U;
    sim->cur_round = 0U;
    sim->num_corrupt = 0U;
    sim_free_records(sim);
}

void mpc_sim_free(mpc_sim_shared_t *sim)
{
    size_t i;
    if (sim == NULL) {
        return;
    }
    sim_free_records(sim);
    free(sim->recs);
    for (i = 0U; i < sim->n; i++) {
        free(sim->slots[i].rx_slab);
    }
    pthread_cond_destroy(&sim->cv);
    pthread_mutex_destroy(&sim->mu);
    sim_net_free(&sim->net);
    free(sim);
}

int mpc_sim_add_corrupt(mpc_sim_shared_t *sim,
                        const mpc_corrupt_rule_t *rule)
{
    if (sim == NULL || rule == NULL ||
        sim->num_corrupt >= MPC_MAX_CORRUPT_RULES) {
        return MPC_ABORT;
    }
    sim->corrupt_rules[sim->num_corrupt++] = *rule;
    return MPC_OK;
}

void mpc_sim_clear_corrupt(mpc_sim_shared_t *sim)
{
    if (sim == NULL) {
        return;
    }
    sim->num_corrupt = 0U;
}

size_t mpc_sim_recorded_rounds(const mpc_sim_shared_t *sim)
{
    return (sim != NULL) ? sim->rec_count : 0U;
}

typedef struct {
    mpc_sim_shared_t *sim;
    mpc_party_t *party;
    mpc_party_entry_fn fn;
    void *arg;
    int rc;
} sim_worker_arg_t;

static void *sim_worker_main(void *varg)
{
    sim_worker_arg_t *w = (sim_worker_arg_t *)varg;
    w->rc = w->fn(w->party, w->arg);
    pthread_mutex_lock(&w->sim->mu);
    if (w->sim->active_threads > 0U) {
        w->sim->active_threads--;
    }
    pthread_cond_broadcast(&w->sim->cv);
    pthread_mutex_unlock(&w->sim->mu);
    return NULL;
}

int mpc_sim_run(mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
                mpc_party_entry_fn fn, void *const *args, int *rc_out)
{
    pthread_t threads[SHAMIR_MAX_PARTIES];
    sim_worker_arg_t wargs[SHAMIR_MAX_PARTIES];
    size_t i;
    int all_ok = MPC_OK;

    if (sim == NULL || parties == NULL || fn == NULL || n != sim->n) {
        return MPC_ABORT;
    }

    pthread_mutex_lock(&sim->mu);
    sim->active_threads = n;
    sim->arrived = 0U;
    pthread_mutex_unlock(&sim->mu);

    for (i = 0U; i < n; i++) {
        wargs[i].sim = sim;
        wargs[i].party = &parties[i];
        wargs[i].fn = fn;
        wargs[i].arg = (args != NULL) ? args[i] : NULL;
        wargs[i].rc = MPC_ABORT;
    }

    for (i = 1U; i < n; i++) {
        if (pthread_create(&threads[i], NULL, sim_worker_main,
                           &wargs[i]) != 0) {
            size_t j;
            pthread_mutex_lock(&sim->mu);
            sim->active_threads = 0U;
            pthread_cond_broadcast(&sim->cv);
            pthread_mutex_unlock(&sim->mu);
            for (j = 1U; j < i; j++) {
                (void)pthread_join(threads[j], NULL);
            }
            return MPC_ABORT;
        }
    }

    /* Run party 0 on the calling thread to save one thread spawn. */
    (void)sim_worker_main(&wargs[0]);

    for (i = 1U; i < n; i++) {
        (void)pthread_join(threads[i], NULL);
    }

    for (i = 0U; i < n; i++) {
        if (rc_out != NULL) {
            rc_out[i] = wargs[i].rc;
        }
        if (wargs[i].rc != MPC_OK) {
            all_ok = MPC_ABORT;
        }
    }
    return all_ok;
}

/* -------------------------------------------------------------------------
 */
/* Single-Party Replay Transport (`mpc_replay_t`) */
/* -------------------------------------------------------------------------
 */

static int replay_exchange_cb(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out)
{
    mpc_replay_t *rep = (mpc_replay_t *)impl;
    const mpc_sim_shared_t *sim = rep->sim;
    const mpc_p0_round_rec_t *rec;
    uint64_t b_sent = 0ULL;
    size_t d;

    (void)round_idx;
    (void)send_bufs;

    if (sim == NULL || self_idx != 0U || n != sim->n ||
        rep->cursor >= sim->rec_count) {
        return MPC_ABORT;
    }

    rec = &sim->recs[rep->cursor++];
    for (d = 1U; d < n; d++) {
        if (send_mask == NULL || send_mask[d] != 0U) {
            b_sent += (uint64_t)((send_lens != NULL) ? send_lens[d] : 0U);
        }
    }
    *bytes_sent_out = b_sent;
    *bytes_recv_out = rec->bytes_recv;

    if (recv_bufs_out != NULL && recv_lens_out != NULL) {
        recv_bufs_out[0] = NULL;
        recv_lens_out[0] = 0U;
        for (d = 1U; d < n; d++) {
            if ((recv_mask == NULL || recv_mask[d] != 0U) &&
                rec->present[d]) {
                recv_bufs_out[d] = rec->slab + rec->off[d];
                recv_lens_out[d] = rec->len[d];
            } else if (recv_mask == NULL || recv_mask[d] != 0U) {
                return MPC_ABORT;
            } else {
                recv_bufs_out[d] = NULL;
                recv_lens_out[d] = 0U;
            }
        }
    }
    return MPC_OK;
}

int mpc_replay_init(mpc_replay_t *rep, const mpc_sim_shared_t *sim)
{
    if (rep == NULL || sim == NULL || !sim->record_party0) {
        return MPC_ABORT;
    }
    rep->sim = sim;
    rep->cursor = 0U;
    rep->transport.impl = rep;
    rep->transport.exchange = replay_exchange_cb;
    return MPC_OK;
}

void mpc_replay_reset(mpc_replay_t *rep, size_t start_round)
{
    if (rep != NULL) {
        rep->cursor = start_round;
    }
}

size_t mpc_prep_threads(void)
{
    static int sel = -1;
    if (sel < 0) {
        const char *env = getenv("SIEVE_PREP_THREADS");
        long v = (env != NULL) ? strtol(env, NULL, 10) : 1L;
        if (v < 1L) {
            v = 1L;
        }
        if (v > (long)MPC_MAX_PREP_THREADS) {
            v = (long)MPC_MAX_PREP_THREADS;
        }
        sel = (int)v;
    }
    return (size_t)sel;
}
