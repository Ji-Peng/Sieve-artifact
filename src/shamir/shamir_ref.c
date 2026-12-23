/*
 * Portable C11 implementation of Shamir secret sharing, dual-code
 * consistency checking, random share generation, and Gao Reed-Solomon
 * decoding over F_q.
 */

#include <stdlib.h>
#include <string.h>

#include "shamir.h"

/* Validate that parties[0..n-1] are non-zero and pairwise distinct. */
static int validate_parties(const uint8_t *parties, size_t n)
{
    uint8_t seen[256];
    size_t i;

    if (parties == NULL || n == 0 || n > SHAMIR_MAX_PARTIES) {
        return -1;
    }
    memset(seen, 0, sizeof(seen));
    for (i = 0; i < n; i++) {
        uint8_t p = parties[i];
        if (p == 0 || seen[p] != 0) {
            return -1;
        }
        seen[p] = 1;
    }
    return 0;
}

/* SplitMix64 deterministic PRNG for test share generation and RS folding.
 */
typedef struct {
    uint64_t state;
} prng_t;

static uint64_t load_le64(const uint8_t b[8])
{
    return (uint64_t)b[0] | ((uint64_t)b[1] << 8) |
           ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) |
           ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) |
           ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
}

static void prng_init(prng_t *rng, const uint8_t seed[32], uint64_t domain)
{
    uint64_t s0 = load_le64(seed + 0);
    uint64_t s1 = load_le64(seed + 8);
    uint64_t s2 = load_le64(seed + 16);
    uint64_t s3 = load_le64(seed + 24);
    rng->state = s0 ^ (s1 * 0x9E3779B97F4A7C15ULL) ^
                 (s2 * 0xBF58476D1CE4E5B9ULL) ^
                 (s3 * 0x94D049BB133111EBULL) ^ domain;
}

static uint64_t prng_next_u64(prng_t *rng)
{
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t prng_uniform_fq(prng_t *rng)
{
    const uint64_t limit = (UINT64_MAX / (uint64_t)FQ_Q) * (uint64_t)FQ_Q;
    uint64_t v;
    do {
        v = prng_next_u64(rng);
    } while (v >= limit);
    return (uint32_t)(v % (uint64_t)FQ_Q);
}

#define SHAMIR_OMEGA_8192 1938117U

static uint32_t shamir_pow_fq(uint32_t base, uint64_t exp)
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

static void shamir_ntt_precomp_tables(uint16_t *bitrev, uint32_t *tw_mont,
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
            shamir_pow_fq(root, (uint64_t)(n_slots / (2U * len)));
        uint32_t w = 1U;
        for (i = 0U; i < len; i++) {
            dst[i] = fq_to_mont(w);
            w = fq_mul(w, step);
        }
    }
}

int shamir_eval_points(uint32_t *alpha_out, size_t *ntt_n_out,
                       const uint8_t *parties, size_t n,
                       shamir_point_mode_t mode, size_t ntt_n_hint)
{
    size_t i;

    if (alpha_out == NULL || validate_parties(parties, n) != 0) {
        return -1;
    }

    if (mode == SHAMIR_POINTS_SEQ) {
        if (ntt_n_hint != 0U) {
            return -1;
        }
        for (i = 0U; i < n; i++) {
            alpha_out[i] = (uint32_t)parties[i];
        }
        if (ntt_n_out != NULL) {
            *ntt_n_out = 0U;
        }
        return 0;
    }

    if (mode == SHAMIR_POINTS_NTT) {
        uint32_t pows[256];
        uint32_t omega_n;
        uint8_t max_pid = 0U;
        size_t ntt_n;

        for (i = 0U; i < n; i++) {
            if (parties[i] > max_pid) {
                max_pid = parties[i];
            }
        }
        if (ntt_n_hint != 0U) {
            if (ntt_n_hint < 2U || ntt_n_hint > 256U ||
                (ntt_n_hint & (ntt_n_hint - 1U)) != 0U ||
                ntt_n_hint <= (size_t)max_pid) {
                return -1;
            }
            ntt_n = ntt_n_hint;
        } else {
            ntt_n = 2U;
            while (ntt_n <= (size_t)max_pid) {
                ntt_n <<= 1U;
            }
        }

        omega_n =
            shamir_pow_fq(SHAMIR_OMEGA_8192, 8192ULL / (uint64_t)ntt_n);
        pows[0] = 1U;
        for (i = 1U; i < ntt_n; i++) {
            pows[i] = fq_mul(pows[i - 1U], omega_n);
        }
        for (i = 0U; i < n; i++) {
            alpha_out[i] = pows[parties[i]];
        }
        if (ntt_n_out != NULL) {
            *ntt_n_out = ntt_n;
        }
        return 0;
    }

    return -1;
}

int shamir_lagrange_zero_points(uint32_t *lambda, const uint32_t *alpha,
                                size_t k)
{
    uint32_t denom[SHAMIR_MAX_PARTIES] = {0};
    uint32_t inv_denom[SHAMIR_MAX_PARTIES] = {0};
    uint32_t num_prod = 1U;
    size_t i, j;

    if (lambda == NULL || alpha == NULL || k == 0U ||
        k > SHAMIR_MAX_PARTIES) {
        return -1;
    }

    for (i = 0; i < k; i++) {
        uint32_t ai = alpha[i];
        uint32_t di = ai;
        if (ai == 0U || ai >= FQ_Q) {
            return -1;
        }
        num_prod = fq_mul(num_prod, ai);
        for (j = 0; j < k; j++) {
            if (j != i) {
                uint32_t diff = fq_sub(ai, alpha[j]);
                if (diff == 0U) {
                    return -1;
                }
                di = fq_mul(di, diff);
            }
        }
        denom[i] = di;
    }

    if ((k & 1U) == 0U) {
        num_prod = fq_neg(num_prod);
    }

    fq_batch_inv(inv_denom, denom, k);
    for (i = 0; i < k; i++) {
        lambda[i] = fq_mul(num_prod, inv_denom[i]);
    }
    return 0;
}

int shamir_lagrange_zero(uint32_t *lambda, const uint8_t *parties,
                         size_t k)
{
    uint32_t alpha[SHAMIR_MAX_PARTIES];

    if (shamir_eval_points(alpha, NULL, parties, k, SHAMIR_POINTS_SEQ,
                           0U) != 0) {
        return -1;
    }
    return shamir_lagrange_zero_points(lambda, alpha, k);
}

int shamir_reconstruct_subset_points(uint32_t *out, const uint32_t *alpha,
                                     const uint32_t *const *shares,
                                     size_t k, size_t m)
{
    uint32_t lambda[SHAMIR_MAX_PARTIES];

    if (out == NULL || shares == NULL) {
        return -1;
    }
    if (shamir_lagrange_zero_points(lambda, alpha, k) != 0) {
        return -1;
    }
    fq_vec_lincomb(out, lambda, shares, k, m);
    return 0;
}

int shamir_reconstruct_subset(uint32_t *out, const uint8_t *parties,
                              const uint32_t *const *shares, size_t k,
                              size_t m)
{
    uint32_t lambda[SHAMIR_MAX_PARTIES];

    if (out == NULL || shares == NULL) {
        return -1;
    }
    if (shamir_lagrange_zero(lambda, parties, k) != 0) {
        return -1;
    }
    fq_vec_lincomb(out, lambda, shares, k, m);
    return 0;
}

static int shamir_parity_build_from_alpha(shamir_parity_t *ctx)
{
    uint32_t bary[SHAMIR_MAX_PARTIES];
    uint32_t inv_bary[SHAMIR_MAX_PARTIES];
    size_t n = ctx->n;
    size_t k = ctx->d + 1U;
    size_t r, j;

    if (shamir_lagrange_zero_points(ctx->lambda_zero, ctx->alpha, k) !=
        0) {
        return -1;
    }

    if (ctx->num_rows == 0U) {
        return 0;
    }

    ctx->H = (uint32_t *)calloc(ctx->num_rows * n, sizeof(uint32_t));
    ctx->H_mont = (uint32_t *)calloc(ctx->num_rows * n, sizeof(uint32_t));
    if (ctx->H == NULL || ctx->H_mont == NULL) {
        shamir_parity_free(ctx);
        return -1;
    }

    /*
     * Barycentric weights for the base interpolation nodes
     * alpha_0..alpha_d: inv_bary[j] = prod_{0 <= u <= d, u != j} (alpha_j
     * - alpha_u)^{-1}.
     */
    for (j = 0U; j < k; j++) {
        uint32_t aj = ctx->alpha[j];
        uint32_t prod = 1U;
        size_t u;
        for (u = 0U; u < k; u++) {
            if (u != j) {
                prod = fq_mul(prod, fq_sub(aj, ctx->alpha[u]));
            }
        }
        bary[j] = prod;
    }
    fq_batch_inv(inv_bary, bary, k);

    /*
     * Row r checks party index idx = d + 1 + r:
     *   sum_{j=0..d} ell_j(alpha_{idx}) * y_j - y_{idx} == 0 (mod q).
     */
    for (r = 0U; r < ctx->num_rows; r++) {
        uint32_t target = ctx->alpha[k + r];
        uint32_t diffs[SHAMIR_MAX_PARTIES];
        uint32_t inv_diffs[SHAMIR_MAX_PARTIES];
        uint32_t full_num = 1U;
        uint32_t *row = ctx->H + r * n;
        uint32_t *row_mont = ctx->H_mont + r * n;

        for (j = 0U; j < k; j++) {
            uint32_t diff = fq_sub(target, ctx->alpha[j]);
            diffs[j] = diff;
            full_num = fq_mul(full_num, diff);
        }
        fq_batch_inv(inv_diffs, diffs, k);

        for (j = 0U; j < k; j++) {
            uint32_t w =
                fq_mul(full_num, fq_mul(inv_diffs[j], inv_bary[j]));
            row[j] = w;
            row_mont[j] = fq_to_mont(w);
        }
        row[k + r] = FQ_Q - 1U;
        row_mont[k + r] = fq_to_mont(FQ_Q - 1U);
    }

    return 0;
}

static int shamir_parity_init_points(shamir_parity_t *ctx,
                                     const uint32_t *alpha, size_t n,
                                     size_t d)
{
    if (ctx == NULL || alpha == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || d >= n) {
        return -1;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->n = n;
    ctx->d = d;
    ctx->num_rows = n - d - 1U;
    ctx->point_mode = SHAMIR_POINTS_SEQ;
    memcpy(ctx->alpha, alpha, n * sizeof(uint32_t));
    return shamir_parity_build_from_alpha(ctx);
}

int shamir_parity_init_ex(shamir_parity_t *ctx, const uint8_t *parties,
                          size_t n, size_t d, shamir_point_mode_t mode)
{
    if (ctx == NULL || validate_parties(parties, n) != 0 || d >= n) {
        return -1;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->n = n;
    ctx->d = d;
    ctx->num_rows = n - d - 1U;
    ctx->point_mode = mode;
    memcpy(ctx->parties, parties, n * sizeof(uint8_t));

    if (shamir_eval_points(ctx->alpha, &ctx->ntt_n, parties, n, mode,
                           0U) != 0) {
        return -1;
    }

    if (mode == SHAMIR_POINTS_NTT && n == ctx->ntt_n - 1U) {
        uint16_t bitrev[256];
        uint32_t omega_n = shamir_pow_fq(SHAMIR_OMEGA_8192,
                                         8192ULL / (uint64_t)ctx->ntt_n);
        uint32_t inv_omega_n = fq_inv(omega_n);
        size_t i;

        ctx->ntt_inv_tw_mont =
            (uint32_t *)calloc(ctx->ntt_n, sizeof(uint32_t));
        if (ctx->ntt_inv_tw_mont == NULL) {
            shamir_parity_free(ctx);
            return -1;
        }
        shamir_ntt_precomp_tables(bitrev, ctx->ntt_inv_tw_mont, ctx->ntt_n,
                                  inv_omega_n);
        ctx->ntt_inv_n_mont = fq_to_mont(fq_inv((uint32_t)ctx->ntt_n));
        for (i = 0U; i < n; i++) {
            ctx->ntt_y0_weights[i] = fq_neg(ctx->alpha[i]);
            ctx->ntt_party_bitrev[i] = bitrev[parties[i]];
        }
        ctx->is_full_ntt = 1;
    }

    return shamir_parity_build_from_alpha(ctx);
}

int shamir_parity_init(shamir_parity_t *ctx, const uint8_t *parties,
                       size_t n, size_t d)
{
    return shamir_parity_init_ex(ctx, parties, n, d, SHAMIR_POINTS_SEQ);
}

void shamir_parity_free(shamir_parity_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    free(ctx->ntt_inv_tw_mont);
    free(ctx->H);
    free(ctx->H_mont);
    ctx->ntt_inv_tw_mont = NULL;
    ctx->H = NULL;
    ctx->H_mont = NULL;
    ctx->is_full_ntt = 0;
    ctx->ntt_n = 0;
    ctx->num_rows = 0;
}

int shamir_ntt_check_interp_ref(uint32_t *out, const shamir_parity_t *ctx,
                                const uint32_t *const *shares, size_t m)
{
    _Alignas(64) uint32_t tile[256U * FQ_NTT_TILE_W];
    uint32_t y0_chunk[256];
    const uint32_t *sub_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t bad_or = 0U;
    uint32_t inv_n_mont;
    size_t n, d, ntt_n, base, off, i, u, lane;

    if (ctx == NULL || shares == NULL || !ctx->is_full_ntt ||
        ctx->ntt_inv_tw_mont == NULL) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }
    if (ctx->num_rows == 0U) {
        if (out != NULL) {
            fq_vec_lincomb(out, ctx->lambda_zero, shares, ctx->d + 1U, m);
        }
        return 0;
    }

    n = ctx->n;
    d = ctx->d;
    ntt_n = ctx->ntt_n;
    inv_n_mont = ctx->ntt_inv_n_mont;

    for (base = 0U; base < m; base += 256U) {
        size_t chunk = (m - base < 256U) ? (m - base) : 256U;

        for (i = 0U; i < n; i++) {
            sub_ptrs[i] = shares[i] + base;
        }
        fq_vec_lincomb(y0_chunk, ctx->ntt_y0_weights, sub_ptrs, n, chunk);

        for (off = 0U; off < chunk; off += FQ_NTT_TILE_W) {
            size_t blk = (chunk - off < FQ_NTT_TILE_W) ? (chunk - off)
                                                       : FQ_NTT_TILE_W;

            if (blk == FQ_NTT_TILE_W) {
                memcpy(tile, y0_chunk + off,
                       FQ_NTT_TILE_W * sizeof(uint32_t));
                for (i = 0U; i < n; i++) {
                    memcpy(tile + (size_t)ctx->ntt_party_bitrev[i] *
                                      FQ_NTT_TILE_W,
                           sub_ptrs[i] + off,
                           FQ_NTT_TILE_W * sizeof(uint32_t));
                }
            } else {
                memset(tile, 0, ntt_n * FQ_NTT_TILE_W * sizeof(uint32_t));
                memcpy(tile, y0_chunk + off, blk * sizeof(uint32_t));
                for (i = 0U; i < n; i++) {
                    memcpy(tile + (size_t)ctx->ntt_party_bitrev[i] *
                                      FQ_NTT_TILE_W,
                           sub_ptrs[i] + off, blk * sizeof(uint32_t));
                }
            }

            fq_ntt_16_stages(tile, ntt_n, ctx->ntt_inv_tw_mont);

            for (u = d + 1U; u < ntt_n; u++) {
                const uint32_t *row = tile + u * FQ_NTT_TILE_W;
                for (lane = 0U; lane < blk; lane++) {
                    bad_or |= row[lane];
                }
            }

            if (out != NULL) {
                uint32_t *dst = out + base + off;
                for (lane = 0U; lane < blk; lane++) {
                    dst[lane] = fq_montgomery_reduce_canon(
                        (int64_t)tile[lane] * (int64_t)inv_n_mont);
                }
            }
        }
    }

    if (bad_or != 0U) {
        if (out != NULL) {
            memset(out, 0, m * sizeof(uint32_t));
        }
        return -1;
    }
    return 0;
}

int shamir_check_consistent_ref(const shamir_parity_t *ctx,
                                const uint32_t *const *shares, size_t m)
{
    uint32_t bad_or = 0U;
    size_t n;
    size_t r, j, col;

    if (ctx == NULL || shares == NULL) {
        return 0;
    }
    if (ctx->num_rows == 0 || m == 0) {
        return 1;
    }

    n = ctx->n;
    /* Since n <= 255 < FQ_LAZY_MAX_TERMS, one 64-bit pass per row
     * suffices. */
    for (r = 0; r < ctx->num_rows; r++) {
        const uint32_t *hm = ctx->H_mont + r * n;
        for (j = 0; j < m; j++) {
            int64_t acc = 0;
            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                if (c != 0U) {
                    acc += (int64_t)c * (int64_t)shares[col][j];
                }
            }
            bad_or |= fq_montgomery_reduce_canon(acc);
        }
    }

    return (bad_or == 0U) ? 1 : 0;
}

int shamir_reconstruct_checked(uint32_t *out, const shamir_parity_t *ctx,
                               const uint32_t *const *shares, size_t m)
{
    if (out == NULL || ctx == NULL || shares == NULL) {
        return -1;
    }
    if (ctx->is_full_ntt && ctx->num_rows > 0U && ctx->ntt_n >= 16U) {
        return shamir_ntt_check_interp(out, ctx, shares, m);
    }
    if (!shamir_check_consistent(ctx, shares, m)) {
        return -1;
    }
    fq_vec_lincomb(out, ctx->lambda_zero, shares, ctx->d + 1U, m);
    return 0;
}

int shamir_share_gen_ex(uint32_t *const *shares, const uint32_t *secret,
                        const uint8_t *parties, size_t n, size_t d,
                        size_t m, const uint8_t seed[32],
                        shamir_point_mode_t mode)
{
    prng_t rng;
    uint32_t alpha[SHAMIR_MAX_PARTIES];
    uint32_t poly[SHAMIR_MAX_PARTIES + 1U];
    size_t i, j, deg_idx;

    if (shares == NULL || (m > 0 && secret == NULL) || seed == NULL ||
        d > SHAMIR_MAX_PARTIES ||
        shamir_eval_points(alpha, NULL, parties, n, mode, 0U) != 0) {
        return -1;
    }

    prng_init(&rng, seed, 0x5348414D49524745ULL);

    for (j = 0; j < m; j++) {
        poly[0] = secret[j];
        for (deg_idx = 1; deg_idx <= d; deg_idx++) {
            poly[deg_idx] = prng_uniform_fq(&rng);
        }
        for (i = 0; i < n; i++) {
            uint32_t x = alpha[i];
            uint32_t acc = poly[d];
            size_t k;
            for (k = d; k > 0; k--) {
                acc = fq_add(fq_mul(acc, x), poly[k - 1U]);
            }
            shares[i][j] = acc;
        }
    }
    return 0;
}

int shamir_share_gen(uint32_t *const *shares, const uint32_t *secret,
                     const uint8_t *parties, size_t n, size_t d, size_t m,
                     const uint8_t seed[32])
{
    return shamir_share_gen_ex(shares, secret, parties, n, d, m, seed,
                               SHAMIR_POINTS_SEQ);
}

/* Dense univariate polynomial helper types for Gao RS decoding (deg <=
 * 255). */
typedef struct {
    int deg;
    uint32_t c[SHAMIR_MAX_PARTIES + 1U];
} fq_poly_t;

static void poly_normalize(fq_poly_t *p)
{
    while (p->deg >= 0 && p->c[p->deg] == 0U) {
        p->deg--;
    }
}

static uint32_t poly_eval(const fq_poly_t *p, uint32_t x)
{
    int k;
    uint32_t acc = 0U;
    for (k = p->deg; k >= 0; k--) {
        acc = fq_add(fq_mul(acc, x), p->c[k]);
    }
    return acc;
}

static void poly_mul(fq_poly_t *out, const fq_poly_t *a,
                     const fq_poly_t *b)
{
    fq_poly_t res;
    int i, j;

    memset(&res, 0, sizeof(res));
    if (a->deg < 0 || b->deg < 0) {
        res.deg = -1;
        *out = res;
        return;
    }
    res.deg = a->deg + b->deg;
    for (i = 0; i <= a->deg; i++) {
        uint32_t ai = a->c[i];
        if (ai == 0U) {
            continue;
        }
        for (j = 0; j <= b->deg; j++) {
            res.c[i + j] = fq_add(res.c[i + j], fq_mul(ai, b->c[j]));
        }
    }
    poly_normalize(&res);
    *out = res;
}

static void poly_sub(fq_poly_t *out, const fq_poly_t *a,
                     const fq_poly_t *b)
{
    fq_poly_t res;
    int max_d = (a->deg > b->deg) ? a->deg : b->deg;
    int i;

    memset(&res, 0, sizeof(res));
    res.deg = max_d;
    for (i = 0; i <= max_d; i++) {
        uint32_t av = (i <= a->deg) ? a->c[i] : 0U;
        uint32_t bv = (i <= b->deg) ? b->c[i] : 0U;
        res.c[i] = fq_sub(av, bv);
    }
    poly_normalize(&res);
    *out = res;
}

static int poly_divmod(fq_poly_t *q_out, fq_poly_t *r_out,
                       const fq_poly_t *a, const fq_poly_t *b)
{
    fq_poly_t rem = *a;
    fq_poly_t quo;
    uint32_t inv_lc;

    if (b->deg < 0) {
        return -1;
    }
    memset(&quo, 0, sizeof(quo));
    quo.deg = (a->deg >= b->deg) ? (a->deg - b->deg) : -1;
    inv_lc = fq_inv(b->c[b->deg]);

    while (rem.deg >= b->deg) {
        int shift = rem.deg - b->deg;
        uint32_t factor = fq_mul(rem.c[rem.deg], inv_lc);
        int i;
        quo.c[shift] = factor;
        for (i = 0; i <= b->deg; i++) {
            rem.c[shift + i] =
                fq_sub(rem.c[shift + i], fq_mul(factor, b->c[i]));
        }
        poly_normalize(&rem);
    }
    poly_normalize(&quo);
    *q_out = quo;
    *r_out = rem;
    return 0;
}

/*
 * Gao's RS error locator on scalar evaluations (alpha[i], ys[i]):
 *   1. g0(X) = prod_{i=0..n-1} (X - alpha[i]).
 *   2. g1(X) = unique interpolant of degree < n with g1(alpha[i]) = ys[i].
 *   3. Partial Extended GCD on (g0, g1) stopping at the first remainder r1
 *      with deg(r1) <= d + e.
 *   4. Verify deg(v1) <= e, v1 divides r1 with quotient f_hat of degree
 *      <= d, and v1 has exactly deg(v1) distinct roots in
 *      {alpha[0]..alpha[n-1]}. If `secret_out != NULL`, writes f_hat(0).
 */
static int gao_locate_errors(uint32_t *secret_out,
                             uint8_t is_err[SHAMIR_MAX_PARTIES],
                             size_t *err_cnt, const uint32_t *alpha,
                             const uint32_t *ys, size_t n, size_t d,
                             size_t e)
{
    fq_poly_t g0, g1, r0, r1, v0, v1;
    fq_poly_t quot[SHAMIR_MAX_PARTIES];
    uint32_t denoms[SHAMIR_MAX_PARTIES] = {0};
    uint32_t inv_denoms[SHAMIR_MAX_PARTIES] = {0};
    fq_poly_t f_hat, rem;
    size_t i;
    size_t found = 0;

    memset(&g0, 0, sizeof(g0));
    g0.deg = 0;
    g0.c[0] = 1U;

    for (i = 0; i < n; i++) {
        uint32_t neg_a = fq_neg(alpha[i]);
        int k;
        g0.c[i + 1U] = g0.c[i];
        for (k = (int)i; k >= 1; k--) {
            g0.c[k] = fq_add(g0.c[k - 1], fq_mul(neg_a, g0.c[k]));
        }
        g0.c[0] = fq_mul(neg_a, g0.c[0]);
        g0.deg = (int)(i + 1U);
    }

    for (i = 0; i < n; i++) {
        uint32_t ai = alpha[i];
        fq_poly_t *qi = &quot[i];
        int k;
        memset(qi, 0, sizeof(*qi));
        qi->deg = (int)n - 1;
        qi->c[n - 1U] = g0.c[n];
        for (k = (int)n - 2; k >= 0; k--) {
            qi->c[k] = fq_add(g0.c[k + 1], fq_mul(ai, qi->c[k + 1]));
        }
        denoms[i] = poly_eval(qi, ai);
    }
    fq_batch_inv(inv_denoms, denoms, n);

    memset(&g1, 0, sizeof(g1));
    g1.deg = (int)n - 1;
    for (i = 0; i < n; i++) {
        uint32_t w = fq_mul(ys[i], inv_denoms[i]);
        size_t k;
        if (w == 0U) {
            continue;
        }
        for (k = 0; k < n; k++) {
            g1.c[k] = fq_add(g1.c[k], fq_mul(w, quot[i].c[k]));
        }
    }
    poly_normalize(&g1);

    r0 = g0;
    r1 = g1;
    memset(&v0, 0, sizeof(v0));
    v0.deg = -1;
    memset(&v1, 0, sizeof(v1));
    v1.deg = 0;
    v1.c[0] = 1U;

    while (r1.deg > (int)(d + e)) {
        fq_poly_t q_step, r2, qv, v2;
        if (poly_divmod(&q_step, &r2, &r0, &r1) != 0) {
            return -1;
        }
        poly_mul(&qv, &q_step, &v1);
        poly_sub(&v2, &v0, &qv);
        r0 = r1;
        r1 = r2;
        v0 = v1;
        v1 = v2;
    }

    if (v1.deg < 0 || (size_t)v1.deg > e) {
        return -1;
    }
    if (poly_divmod(&f_hat, &rem, &r1, &v1) != 0) {
        return -1;
    }
    if (rem.deg != -1 || f_hat.deg > (int)d) {
        return -1;
    }

    memset(is_err, 0, SHAMIR_MAX_PARTIES);
    for (i = 0; i < n; i++) {
        if (poly_eval(&v1, alpha[i]) == 0U) {
            is_err[i] = 1U;
            found++;
        }
    }
    if (found != (size_t)v1.deg) {
        return -1;
    }

    if (secret_out != NULL) {
        *secret_out = (f_hat.deg >= 0) ? f_hat.c[0] : 0U;
    }
    *err_cnt = found;
    return 0;
}

int shamir_reconstruct_rs(uint32_t *out, uint8_t *err_parties,
                          size_t *num_err, const uint8_t *parties,
                          const uint32_t *const *shares, size_t n,
                          size_t d, size_t e, size_t m,
                          const uint8_t seed[32])
{
    uint32_t stack_weights[2048];
    uint32_t *weights = stack_weights;
    uint32_t alpha[SHAMIR_MAX_PARTIES] = {0};
    uint32_t ys[SHAMIR_MAX_PARTIES] = {0};
    uint8_t is_err[SHAMIR_MAX_PARTIES] = {0};
    uint32_t good_alpha[SHAMIR_MAX_PARTIES];
    const uint32_t *good_shares[SHAMIR_MAX_PARTIES];
    prng_t rng;
    int attempt;

    if (out == NULL || num_err == NULL || shares == NULL || seed == NULL ||
        (e > 0 && err_parties == NULL) ||
        shamir_eval_points(alpha, NULL, parties, n, SHAMIR_POINTS_SEQ,
                           0U) != 0) {
        return -1;
    }
    if (n < d + 2U * e + 1U) {
        return -1;
    }
    if (m == 0U) {
        *num_err = 0;
        return 0;
    }
    if (m == 1U) {
        size_t i, err_cnt = 0U, pos = 0U;
        for (i = 0U; i < n; i++) {
            ys[i] = shares[i][0];
        }
        if (gao_locate_errors(&out[0], is_err, &err_cnt, alpha, ys, n, d,
                              e) != 0) {
            return -1;
        }
        for (i = 0U; i < n; i++) {
            if (is_err[i]) {
                err_parties[pos++] = parties[i];
            }
        }
        *num_err = err_cnt;
        return 0;
    }

    if (m > 2048U) {
        weights = (uint32_t *)malloc(m * sizeof(uint32_t));
        if (weights == NULL) {
            return -1;
        }
    }

    prng_init(&rng, seed, 0x52534445434F4445ULL);

    /*
     * Each trial draws non-zero weights r in (F_q^*)^m; a corrupted
     * party's non-zero error vector cancels modulo q with probability <= 1
     * / (q-1). Up to 3 trials drive false-cancellation below (e / (q-1))^3
     * < 2^{-60} while still rejecting inputs with > e errors immediately
     * via the full-vector consistency check on the remaining parties.
     */
    for (attempt = 0; attempt < 3; attempt++) {
        size_t i, j;
        size_t err_cnt = 0;
        size_t good_cnt = 0;
        shamir_parity_t good_parity;
        int rc;

        for (j = 0; j < m; j++) {
            weights[j] = 1U + (prng_uniform_fq(&rng) % (FQ_Q - 1U));
        }
        for (i = 0; i < n; i++) {
            ys[i] = fq_vec_dot(weights, shares[i], m);
        }

        if (gao_locate_errors(NULL, is_err, &err_cnt, alpha, ys, n, d,
                              e) != 0) {
            continue;
        }

        for (i = 0; i < n; i++) {
            if (!is_err[i]) {
                good_alpha[good_cnt] = alpha[i];
                good_shares[good_cnt] = shares[i];
                good_cnt++;
            }
        }

        if (shamir_parity_init_points(&good_parity, good_alpha, good_cnt,
                                      d) != 0) {
            continue;
        }
        rc = shamir_reconstruct_checked(out, &good_parity, good_shares, m);
        shamir_parity_free(&good_parity);

        if (rc == 0) {
            size_t pos = 0;
            for (i = 0; i < n; i++) {
                if (is_err[i]) {
                    err_parties[pos++] = parties[i];
                }
            }
            *num_err = err_cnt;
            if (weights != stack_weights) {
                free(weights);
            }
            return 0;
        }
    }

    if (weights != stack_weights) {
        free(weights);
    }
    return -1;
}

int shamir_decode_rs(uint32_t *out, uint8_t *wrong_slots,
                     size_t *num_wrong, const shamir_parity_t *ctx,
                     size_t t, const uint32_t *const *shares, size_t m,
                     const uint8_t seed[32])
{
    uint32_t stack_weights[2048];
    uint32_t *weights = stack_weights;
    uint8_t pres_slot[SHAMIR_MAX_PARTIES] = {0};
    uint32_t pres_alpha[SHAMIR_MAX_PARTIES] = {0};
    const uint32_t *pres_shares[SHAMIR_MAX_PARTIES] = {0};
    uint32_t ys[SHAMIR_MAX_PARTIES] = {0};
    uint8_t is_err[SHAMIR_MAX_PARTIES] = {0};
    uint8_t is_err_union[SHAMIR_MAX_PARTIES] = {0};
    uint32_t good_alpha[SHAMIR_MAX_PARTIES];
    const uint32_t *good_shares[SHAMIR_MAX_PARTIES];
    prng_t rng;
    size_t n, d, n_pres = 0U, f_erasures, e_max;
    size_t k, u, j;
    int attempt;

    if (num_wrong != NULL) {
        *num_wrong = 0U;
    }
    if (out == NULL || num_wrong == NULL || ctx == NULL ||
        shares == NULL || seed == NULL ||
        (t > 0U && wrong_slots == NULL)) {
        return -1;
    }

    n = ctx->n;
    d = ctx->d;
    if (n == 0U || n > SHAMIR_MAX_PARTIES || n < d + 2U * t + 1U) {
        return -1;
    }

    for (k = 0U; k < n; k++) {
        if (shares[k] != NULL) {
            pres_slot[n_pres] = (uint8_t)k;
            pres_alpha[n_pres] = ctx->alpha[k];
            pres_shares[n_pres] = shares[k];
            n_pres++;
        }
    }
    if (n_pres < n - t) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }

    f_erasures = n - n_pres;
    e_max = t - f_erasures;

    if (m == 1U) {
        size_t err_cnt = 0U;
        size_t pos = 0U;
        for (u = 0U; u < n_pres; u++) {
            ys[u] = pres_shares[u][0];
        }
        if (gao_locate_errors(&out[0], is_err, &err_cnt, pres_alpha, ys,
                              n_pres, d, e_max) != 0) {
            return -1;
        }
        for (u = 0U; u < n_pres; u++) {
            if (is_err[u]) {
                wrong_slots[pos++] = pres_slot[u];
            }
        }
        *num_wrong = pos;
        return 0;
    }

    if (m > 2048U) {
        weights = (uint32_t *)malloc(m * sizeof(uint32_t));
        if (weights == NULL) {
            return -1;
        }
    }

    prng_init(&rng, seed, 0x52534445434F4445ULL);

    for (attempt = 0; attempt < 3; attempt++) {
        size_t err_cnt = 0U;
        int rc;

        for (j = 0U; j < m; j++) {
            weights[j] = 1U + (prng_uniform_fq(&rng) % (FQ_Q - 1U));
        }
        for (u = 0U; u < n_pres; u++) {
            ys[u] = fq_vec_dot(weights, pres_shares[u], m);
        }

        if (gao_locate_errors(NULL, is_err, &err_cnt, pres_alpha, ys,
                              n_pres, d, e_max) != 0) {
            continue;
        }

        if (f_erasures == 0U && err_cnt == 0U) {
            rc = shamir_reconstruct_checked(out, ctx, pres_shares, m);
        } else {
            size_t good_cnt = 0U;
            shamir_parity_t good_parity;
            for (u = 0U; u < n_pres; u++) {
                if (!is_err[u]) {
                    good_alpha[good_cnt] = pres_alpha[u];
                    good_shares[good_cnt] = pres_shares[u];
                    good_cnt++;
                }
            }
            if (shamir_parity_init_points(&good_parity, good_alpha,
                                          good_cnt, d) != 0) {
                continue;
            }
            rc = shamir_reconstruct_checked(out, &good_parity, good_shares,
                                            m);
            shamir_parity_free(&good_parity);
        }

        if (rc == 0) {
            size_t pos = 0U;
            for (u = 0U; u < n_pres; u++) {
                if (is_err[u]) {
                    wrong_slots[pos++] = pres_slot[u];
                }
            }
            *num_wrong = pos;
            if (weights != stack_weights) {
                free(weights);
            }
            return 0;
        }
    }

    if (weights != stack_weights) {
        free(weights);
    }

    /*
     * Exact coordinatewise fallback: guarantees zero failure probability
     * even under adversarial split-coordinate errors on partial quorums.
     */
    memset(is_err_union, 0, sizeof(is_err_union));
    for (j = 0U; j < m; j++) {
        size_t err_cnt = 0U;
        for (u = 0U; u < n_pres; u++) {
            ys[u] = pres_shares[u][j];
        }
        if (gao_locate_errors(&out[j], is_err, &err_cnt, pres_alpha, ys,
                              n_pres, d, e_max) != 0) {
            memset(out, 0, m * sizeof(uint32_t));
            return -1;
        }
        for (u = 0U; u < n_pres; u++) {
            is_err_union[u] |= is_err[u];
        }
    }

    {
        size_t pos = 0U;
        for (u = 0U; u < n_pres; u++) {
            if (is_err_union[u]) {
                wrong_slots[pos++] = pres_slot[u];
            }
        }
        *num_wrong = pos;
    }
    return 0;
}
