/*
 * Distributed presignature generation for threshold ML-DSA over F_q
 * (q = 8380417 = 2^23 - 2^13 + 1) with batched verification over F_{q^4}.
 */

#include "prep/prep.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "mpc/mpc_internal.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

/*
 * PREP_NO_LOOP_VECTORIZE keeps GCC 15 from loop-vectorizing the loop that
 * follows it. With 512-bit auto-vectorization (-march=x86-64-v4, znver4/5
 * and similar), GCC 15.2 vectorizes the outer loop of the 16-lane int64
 * multiply-accumulate in prep_eval_attempt_indicators with wrongly
 * permuted lanes, and the sums come out wrong. GCC 13, GCC 16 and clang
 * compile the loop correctly and are left alone; under GCC 15 the loop
 * runs as scalar code, which is as fast as its 256-bit vectorization.
 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 15
#    define PREP_NO_LOOP_VECTORIZE _Pragma("GCC novector")
#else
#    define PREP_NO_LOOP_VECTORIZE
#endif

/* Multiplicative inverse of 2 modulo q = 8380417: (q + 1) / 2 = 4190209.
 */
#define PREP_INV2_FQ 4190209U

/* Primitive root 10 modulo q = 8380417 (q - 1 = 2^13 * 3 * 11 * 31). */
#define PREP_PRIM_ROOT 10U

/* Odd part Q_odd = 1023 and 2-adic valuation S_2 = 13 of q - 1 = 2^13 *
 * 1023, plus 10^1023 mod q = 1938117 (primitive 2^13-th root of unity for
 * sqrt). */
#define PREP_SQRT_S2 13U
#define PREP_SQRT_C_INIT 1938117U
#define PREP_SQRT_HT_BITS 14U
#define PREP_SQRT_HT_SIZE (1U << PREP_SQRT_HT_BITS)
#define PREP_SQRT_HT_MASK (PREP_SQRT_HT_SIZE - 1U)

/* Five-block decomposition profile (5, 5, 5, 4, 4) covering bits 22..0. */
#define PREP_NUM_BLOCKS 5U
#define PREP_MASK_SUBSETS_PER_CAND 128U
#define PREP_RAW_PAIRS_PER_CAND 42U
#define PREP_RAW_T34_PER_CAND 55U
#define PREP_LT_DEG 23U
#define PREP_YFLAG_MAX_WIRES 96U
#define PREP_YFLAG_MAX_GATES 48U

typedef struct {
    uint8_t in_a;
    uint8_t in_b;
    uint8_t out_wire;
    uint8_t layer;
    uint8_t is_dn;
    uint8_t dn_slot;
} yflag_gate_t;

typedef struct {
    size_t base_wires; /* 2 * SIEVE_PREP_BY */
    size_t total_wires;
    size_t num_l03;
    size_t total_gates; /* num_l03 + 2 == c_y (39 / 42 / 40) */
    size_t layer_cnt[4];
    size_t layer_dn_cnt[4];
    size_t s3_dn;
    size_t s3_pr;
    size_t s4_dn;
    size_t s4_pr;
    yflag_gate_t gates[PREP_YFLAG_MAX_GATES];
    uint8_t t_wire[2];
    uint32_t sq_const[2];
    uint32_t sq_coeff[2][PREP_YFLAG_MAX_WIRES];
} yflag_plan_t;

static const uint8_t k_blk_lo[PREP_NUM_BLOCKS] = {18U, 13U, 8U, 4U, 0U};
static const uint8_t k_blk_width[PREP_NUM_BLOCKS] = {5U, 5U, 5U, 4U, 4U};
static const uint8_t k_blk_off[PREP_NUM_BLOCKS] = {0U, 32U, 64U, 96U,
                                                   112U};

typedef struct {
    uint32_t g_gen;
    uint32_t inv_delta;
    uint32_t g_pow[SIEVE_DELTA];
    uint32_t g_inv_bit_m1[FQ_BITS];
    uint32_t block_f_coeff[PREP_MASK_SUBSETS_PER_CAND];
    uint32_t inv_pow2[6];
    uint32_t inv_pow2_mont[6];
    uint8_t popcnt[32];
    uint8_t ctz5[32];
    uint8_t parity_sign[32]; /* 0 -> +1, 1 -> q - 1 */

    /* Open-addressed table mapping g_2^{2k} -> mont(g_2^{-k}) for
     * 0<=k<4096.
     */
    uint32_t sqrt_ht_key[PREP_SQRT_HT_SIZE];
    uint32_t sqrt_ht_fac[PREP_SQRT_HT_SIZE];

    /* Shifted polynomial tables S[h][m] = (-1)^h * C(h+m, h) * P[h+m]. */
    uint32_t q5_shift[PREP_LT_DEG + 1U][PREP_LT_DEG + 1U];
    uint32_t lambda_shift[SIEVE_DELTA][SIEVE_DELTA];

    /* Indicator polynomials E_j(Y) = sum_{k=0..L} E_coeffs[j-1][k] * Y^k
     * for j = 1..SIEVE_SLOTS on {0, 1, ..., SIEVE_SLOTS}, plus EGF
     * factorial scaling tables for shifted power evaluation.
     */
    uint32_t E_coeffs[SIEVE_SLOTS][SIEVE_SLOTS + 1U];
    uint32_t signed_binom_L[SIEVE_SLOTS + 1U][SIEVE_SLOTS + 1U];
    uint32_t fact_L_r2[SIEVE_SLOTS + 1U];
    uint32_t inv_fact_L_mont[SIEVE_SLOTS + 1U];
    uint32_t signed_inv_fact_L_mont[SIEVE_SLOTS + 1U];

    /* Depth-5 Sklansky prefix comparison plan for nonce at-risk flags. */
    yflag_plan_t yplan;
} prep_tables_t;

static prep_tables_t g_prep_tbl;
static pthread_once_t g_prep_tbl_once = PTHREAD_ONCE_INIT;

static uint32_t fq_pow_u64_prep(uint32_t base, uint64_t exp)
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

/*
 * Interpolate a polynomial P(X) = sum_{k=0..deg} coeffs_out[k] * X^k over
 * integer nodes 0, 1, ..., deg with values vals[0 .. deg] in F_q.
 */
static void interpolate_seq_nodes(uint32_t *coeffs_out,
                                  const uint32_t *vals, size_t deg)
{
    uint32_t master[64];
    uint32_t quot[64];
    uint32_t fact[64];
    uint32_t inv_fact[64];
    size_t i, k;

    memset(master, 0, sizeof(master));
    memset(coeffs_out, 0, (deg + 1U) * sizeof(uint32_t));
    master[0] = 1U;
    for (i = 0U; i <= deg; i++) {
        uint32_t neg_i = fq_neg((uint32_t)i);
        size_t d;
        master[i + 1U] = master[i];
        for (d = i; d >= 1U; d--) {
            master[d] = fq_add(master[d - 1U], fq_mul(neg_i, master[d]));
        }
        master[0] = fq_mul(neg_i, master[0]);
    }

    fact[0] = 1U;
    for (i = 1U; i <= deg; i++) {
        fact[i] = fq_mul(fact[i - 1U], (uint32_t)i);
    }
    fq_batch_inv(inv_fact, fact, deg + 1U);

    for (i = 0U; i <= deg; i++) {
        uint32_t w;
        if (vals[i] == 0U) {
            continue;
        }
        w = fq_mul(inv_fact[i], inv_fact[deg - i]);
        if (((deg - i) & 1U) != 0U) {
            w = fq_neg(w);
        }
        w = fq_mul(w, vals[i]);

        quot[deg] = master[deg + 1U];
        for (k = deg; k > 0U; k--) {
            quot[k - 1U] = fq_add(master[k], fq_mul((uint32_t)i, quot[k]));
        }
        for (k = 0U; k <= deg; k++) {
            coeffs_out[k] = fq_add(coeffs_out[k], fq_mul(w, quot[k]));
        }
    }
}

static uint8_t yplan_add_gate(yflag_plan_t *pl, uint8_t a, uint8_t b,
                              uint8_t layer)
{
    uint8_t w = (uint8_t)pl->total_wires++;
    size_t idx = pl->num_l03++;
    pl->gates[idx].in_a = a;
    pl->gates[idx].in_b = b;
    pl->gates[idx].out_wire = w;
    pl->gates[idx].layer = layer;
    pl->gates[idx].is_dn = 0U;
    pl->gates[idx].dn_slot = 0U;
    return w;
}

static void yplan_sklansky_rec(yflag_plan_t *pl, uint8_t *p_wires,
                               int *p_lvls, size_t m)
{
    size_t a, j;
    uint8_t w_left;
    int l_left;

    if (m <= 1U) {
        return;
    }
    a = (m + 1U) / 2U;
    yplan_sklansky_rec(pl, p_wires, p_lvls, a);
    yplan_sklansky_rec(pl, p_wires + a, p_lvls + a, m - a);

    w_left = p_wires[a - 1U];
    l_left = p_lvls[a - 1U];
    for (j = 0U; j < m - a; j++) {
        int lr = p_lvls[a + j];
        int lvl = ((l_left > lr) ? l_left : lr) + 1;
        uint8_t nw =
            yplan_add_gate(pl, w_left, p_wires[a + j], (uint8_t)lvl);
        p_wires[a + j] = nw;
        p_lvls[a + j] = lvl;
    }
}

static void build_y_flag_plan(yflag_plan_t *pl)
{
    const uint32_t bounds[2] = {(uint32_t)(2 * MLDSA_BETA),
                                (uint32_t)(2 * MLDSA_BETA + 1)};
    size_t b_y = SIEVE_PREP_BY;
    size_t fl, i, g, g2;

    memset(pl, 0, sizeof(*pl));
    pl->base_wires = 2U * b_y;
    pl->total_wires = pl->base_wires;

    for (fl = 0U; fl < 2U; fl++) {
        uint32_t C = bounds[fl];
        size_t kappa_c = 0U;
        size_t z_c = 0U;
        uint8_t e_wire[24];
        uint8_t cur_w[24];
        size_t cur_len = 0U;
        uint8_t p_wires[24];
        int p_lvls[24];
        size_t m_len, lvl, r;

        while ((C >> kappa_c) != 0U) {
            kappa_c++;
        }
        while (((C >> z_c) & 1U) == 0U) {
            z_c++;
        }

        for (i = 0U; i < b_y; i++) {
            uint32_t ci = (C >> i) & 1U;
            if (fl == 0U) {
                /* u_i = b_i -> e_i = b_i if c_i == 1 else (1 - b_i). */
                e_wire[i] = (uint8_t)((ci != 0U) ? i : (b_y + i));
            } else {
                /* u_i = 1 - b_i -> e_i = (1 - b_i) if c_i == 1 else b_i.
                 */
                e_wire[i] = (uint8_t)((ci != 0U) ? (b_y + i) : i);
            }
        }

        /* Balanced product tree T = prod_{i = kappa_c .. b_y - 1} e_i. */
        for (i = kappa_c; i < b_y; i++) {
            cur_w[cur_len++] = e_wire[i];
        }
        lvl = 0U;
        while (cur_len > 1U) {
            uint8_t nxt[24];
            size_t nxt_len = 0U;
            size_t j;
            for (j = 0U; j + 1U < cur_len; j += 2U) {
                nxt[nxt_len++] = yplan_add_gate(
                    pl, cur_w[j], cur_w[j + 1U], (uint8_t)lvl);
            }
            if ((cur_len & 1U) != 0U) {
                nxt[nxt_len++] = cur_w[cur_len - 1U];
            }
            memcpy(cur_w, nxt, nxt_len * sizeof(uint8_t));
            cur_len = nxt_len;
            lvl++;
        }
        pl->t_wire[fl] = cur_w[0];

        /* Sklansky prefix network on (e_{kappa_c - 1}, ..., e_{z_c}). */
        m_len = kappa_c - z_c;
        for (i = 0U; i < m_len; i++) {
            p_wires[i] = e_wire[kappa_c - 1U - i];
            p_lvls[i] = -1;
        }
        yplan_sklansky_rec(pl, p_wires, p_lvls, m_len);

        /* SQ = sum_{r = z_c .. kappa_c - 1 : c_r == 1} (Q_r - Q_{r - 1}),
         * where Q_{kappa_c - 1} = 1 and Q_{kappa_c - 1 - k} = p_wires[k -
         * 1]. */
        for (r = z_c; r < kappa_c; r++) {
            if (((C >> r) & 1U) == 0U) {
                continue;
            }
            if (r == kappa_c - 1U) {
                pl->sq_const[fl] = fq_add(pl->sq_const[fl], 1U);
            } else {
                size_t k_idx = kappa_c - 1U - r;
                uint8_t qw = p_wires[k_idx - 1U];
                pl->sq_coeff[fl][qw] = fq_add(pl->sq_coeff[fl][qw], 1U);
            }
            {
                size_t k_m1 = kappa_c - r;
                uint8_t qm1 = p_wires[k_m1 - 1U];
                pl->sq_coeff[fl][qm1] = fq_sub(pl->sq_coeff[fl][qm1], 1U);
            }
        }
    }

    pl->total_gates = pl->num_l03 + 2U;

    /* Identify L1->L2 dependencies inside paired stages (0, 1) and (2, 3).
     */
    for (g = 0U; g < pl->num_l03; g++) {
        uint8_t l = pl->gates[g].layer;
        pl->layer_cnt[l]++;
        if (l == 0U || l == 2U) {
            uint8_t next_l = (uint8_t)(l + 1U);
            uint8_t out_w = pl->gates[g].out_wire;
            for (g2 = 0U; g2 < pl->num_l03; g2++) {
                if (pl->gates[g2].layer == next_l &&
                    (pl->gates[g2].in_a == out_w ||
                     pl->gates[g2].in_b == out_w)) {
                    pl->gates[g].is_dn = 1U;
                    break;
                }
            }
            if (pl->gates[g].is_dn) {
                pl->gates[g].dn_slot = (uint8_t)pl->layer_dn_cnt[l]++;
            }
        }
    }

    pl->s3_dn = pl->layer_dn_cnt[0];
    pl->s3_pr =
        (pl->layer_cnt[0] - pl->layer_dn_cnt[0]) + pl->layer_cnt[1];
    pl->s4_dn = pl->layer_dn_cnt[2];
    pl->s4_pr =
        (pl->layer_cnt[2] - pl->layer_dn_cnt[2]) + pl->layer_cnt[3];
}

static void build_shift_table(uint32_t *table_flat, size_t stride,
                              const uint32_t *poly, size_t deg)
{
    uint32_t binom[64][64];
    size_t n_idx, k_idx, h, m;

    memset(binom, 0, sizeof(binom));
    for (n_idx = 0U; n_idx <= deg; n_idx++) {
        binom[n_idx][0] = 1U;
        for (k_idx = 1U; k_idx <= n_idx; k_idx++) {
            binom[n_idx][k_idx] = fq_add(binom[n_idx - 1U][k_idx - 1U],
                                         binom[n_idx - 1U][k_idx]);
        }
    }

    for (h = 0U; h <= deg; h++) {
        for (m = 0U; m <= deg; m++) {
            table_flat[h * stride + m] = 0U;
        }
        for (m = 0U; m <= deg - h; m++) {
            uint32_t term = fq_mul(binom[h + m][h], poly[h + m]);
            if ((h & 1U) != 0U) {
                term = fq_neg(term);
            }
            table_flat[h * stride + m] = term;
        }
    }
}

static void init_prep_tables_once(void)
{
    uint32_t q5_vals[PREP_LT_DEG + 1U];
    uint32_t q5_poly[PREP_LT_DEG + 1U];
    uint32_t lambda_poly[SIEVE_DELTA];
    uint32_t e_vals[SIEVE_SLOTS + 1U];
    uint32_t g_inv;
    size_t i, k, blk, mask;

    memset(&g_prep_tbl, 0, sizeof(g_prep_tbl));

    g_prep_tbl.g_gen =
        fq_pow_u64_prep(PREP_PRIM_ROOT, (FQ_Q - 1U) / SIEVE_DELTA);
    g_prep_tbl.inv_delta = fq_inv(SIEVE_DELTA);
    g_prep_tbl.g_pow[0] = 1U;
    for (i = 1U; i < SIEVE_DELTA; i++) {
        g_prep_tbl.g_pow[i] =
            fq_mul(g_prep_tbl.g_pow[i - 1U], g_prep_tbl.g_gen);
    }

    g_inv = fq_inv(g_prep_tbl.g_gen);
    for (i = 0U; i < FQ_BITS; i++) {
        uint64_t exp = (1ULL << i) % (uint64_t)SIEVE_DELTA;
        uint32_t g_neg_2i = fq_pow_u64_prep(g_inv, exp);
        g_prep_tbl.g_inv_bit_m1[i] = fq_sub(g_neg_2i, 1U);
    }

    g_prep_tbl.inv_pow2[0] = 1U;
    g_prep_tbl.inv_pow2_mont[0] = fq_to_mont(1U);
    for (i = 1U; i <= 5U; i++) {
        g_prep_tbl.inv_pow2[i] =
            fq_mul(g_prep_tbl.inv_pow2[i - 1U], PREP_INV2_FQ);
        g_prep_tbl.inv_pow2_mont[i] = fq_to_mont(g_prep_tbl.inv_pow2[i]);
    }

    for (mask = 0U; mask < 32U; mask++) {
        uint8_t pc = 0U;
        uint8_t first_b = 0U;
        int seen = 0;
        size_t b;
        for (b = 0U; b < 5U; b++) {
            if (((mask >> b) & 1U) != 0U) {
                if (!seen) {
                    first_b = (uint8_t)b;
                    seen = 1;
                }
                pc++;
            }
        }
        g_prep_tbl.popcnt[mask] = pc;
        g_prep_tbl.ctz5[mask] = first_b;
        g_prep_tbl.parity_sign[mask] = (uint8_t)(pc & 1U);
    }

    /* Precompute 2^12 = 4096 even 2^13-th roots of unity for O(1) sqrt. */
    {
        uint32_t c_sq = fq_mul(PREP_SQRT_C_INIT, PREP_SQRT_C_INIT);
        uint32_t inv_c = fq_inv(PREP_SQRT_C_INIT);
        uint32_t cur_key = 1U;
        uint32_t cur_fac = 1U;
        for (k = 0U; k < 4096U; k++) {
            size_t slot = (size_t)((cur_key * 2654435761U) >>
                                   (32U - PREP_SQRT_HT_BITS)) &
                          PREP_SQRT_HT_MASK;
            while (g_prep_tbl.sqrt_ht_key[slot] != 0U) {
                slot = (slot + 1U) & PREP_SQRT_HT_MASK;
            }
            g_prep_tbl.sqrt_ht_key[slot] = cur_key;
            g_prep_tbl.sqrt_ht_fac[slot] = fq_to_mont(cur_fac);
            cur_key = fq_mul(cur_key, c_sq);
            cur_fac = fq_mul(cur_fac, inv_c);
        }
    }

    for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
        size_t w = k_blk_width[blk];
        size_t lo = k_blk_lo[blk];
        size_t off = k_blk_off[blk];
        for (mask = 0U; mask < (1U << w); mask++) {
            uint32_t prod = 1U;
            size_t u;
            for (u = 0U; u < w; u++) {
                if (((mask >> u) & 1U) != 0U) {
                    prod = fq_mul(prod, g_prep_tbl.g_inv_bit_m1[lo + u]);
                }
            }
            g_prep_tbl.block_f_coeff[off + mask] = prod;
        }
    }

    /* Threshold polynomial Q_5(s) = [s >= 16] on s in {0, ..., 23}. */
    for (i = 0U; i <= PREP_LT_DEG; i++) {
        q5_vals[i] = (i >= 16U) ? 1U : 0U;
    }
    interpolate_seq_nodes(q5_poly, q5_vals, PREP_LT_DEG);
    build_shift_table(&g_prep_tbl.q5_shift[0][0], PREP_LT_DEG + 1U,
                      q5_poly, PREP_LT_DEG);

    /* Discrete-log polynomial Lambda(g^i) = i on i in {0, ..., delta - 1}
     * via inverse DFT over <g>: Lambda_k = delta^{-1} sum_i i * g^{-i*k}.
     */
    for (k = 0U; k < SIEVE_DELTA; k++) {
        uint32_t acc = 0U;
        for (i = 0U; i < SIEVE_DELTA; i++) {
            size_t neg_ik =
                (SIEVE_DELTA - ((i * k) % SIEVE_DELTA)) % SIEVE_DELTA;
            acc =
                fq_add(acc, fq_mul((uint32_t)i, g_prep_tbl.g_pow[neg_ik]));
        }
        lambda_poly[k] = fq_mul(acc, g_prep_tbl.inv_delta);
    }
    build_shift_table(&g_prep_tbl.lambda_shift[0][0], SIEVE_DELTA,
                      lambda_poly, SIEVE_DELTA - 1U);

    /* Rank indicator polynomials E_j(x) = [x == j] on {0, ..., L}. */
    for (i = 1U; i <= SIEVE_SLOTS; i++) {
        memset(e_vals, 0, sizeof(e_vals));
        e_vals[i] = 1U;
        interpolate_seq_nodes(g_prep_tbl.E_coeffs[i - 1U], e_vals,
                              SIEVE_SLOTS);
    }

    for (i = 0U; i <= SIEVE_SLOTS; i++) {
        g_prep_tbl.signed_binom_L[i][0] = 1U;
        for (k = 1U; k <= i; k++) {
            uint32_t prev_a = g_prep_tbl.signed_binom_L[i - 1U][k - 1U];
            uint32_t prev_b =
                (k < i) ? g_prep_tbl.signed_binom_L[i - 1U][k] : 0U;
            /* (-1)^k C(i, k) = (-1)^k C(i-1, k) - (-1)^{k-1} C(i-1, k-1)
             */
            g_prep_tbl.signed_binom_L[i][k] = fq_sub(prev_b, prev_a);
        }
    }
    {
        uint32_t fact[SIEVE_SLOTS + 1U];
        uint32_t inv_fact[SIEVE_SLOTS + 1U];
        fact[0] = 1U;
        for (i = 1U; i <= SIEVE_SLOTS; i++) {
            fact[i] = fq_mul(fact[i - 1U], (uint32_t)i);
        }
        fq_batch_inv(inv_fact, fact, SIEVE_SLOTS + 1U);
        for (i = 0U; i <= SIEVE_SLOTS; i++) {
            uint32_t s_if =
                ((i & 1U) != 0U) ? fq_neg(inv_fact[i]) : inv_fact[i];
            g_prep_tbl.fact_L_r2[i] = fq_to_mont(fq_to_mont(fact[i]));
            g_prep_tbl.inv_fact_L_mont[i] = fq_to_mont(inv_fact[i]);
            g_prep_tbl.signed_inv_fact_L_mont[i] = fq_to_mont(s_if);
        }
    }

    build_y_flag_plan(&g_prep_tbl.yplan);
    gate_init();
}

static const prep_tables_t *get_prep_tables(void)
{
    pthread_once(&g_prep_tbl_once, init_prep_tables_once);
    return &g_prep_tbl;
}

/*
 * Evaluate `[Q(u - theta)] = sum_{h=0..deg} c_h(u) * [theta^h]` using a
 * precomputed shifted coefficient table `shift_tbl` of stride `stride`,
 * where `pow_shares[0 .. deg - 1]` holds `([theta^1], ..., [theta^deg])`
 * and `[theta^0] = 1`.
 */
static uint32_t eval_shifted_poly(const uint32_t *shift_tbl, size_t stride,
                                  size_t deg, uint32_t u,
                                  const uint32_t *pow_shares)
{
    uint32_t u_pow[64];
    uint64_t out_acc = 0ULL;
    size_t h, m;

    u_pow[0] = 1U;
    for (m = 1U; m <= deg; m++) {
        u_pow[m] = fq_mul(u_pow[m - 1U], u);
    }

    for (h = 0U; h <= deg; h++) {
        const uint32_t *row = shift_tbl + h * stride;
        uint64_t c_acc = 0ULL;
        uint32_t c_h;
        uint32_t th_sh = (h == 0U) ? 1U : pow_shares[h - 1U];

        for (m = 0U; m <= deg - h; m++) {
            c_acc += (uint64_t)row[m] * (uint64_t)u_pow[m];
        }
        c_h = fq_montgomery_reduce_canon(
            (int64_t)fq_montgomery_reduce_canon((int64_t)c_acc) *
            (int64_t)FQ_R2_MOD_Q);
        out_acc += (uint64_t)c_h * (uint64_t)th_sh;
    }
    return fq_montgomery_reduce_canon(
        (int64_t)fq_montgomery_reduce_canon((int64_t)out_acc) *
        (int64_t)FQ_R2_MOD_Q);
}

/* -------------------------------------------------------------------------
 */
/* Pool sizing, canonical square root, and canonical 256-point NTT */
/* -------------------------------------------------------------------------
 */

static double binomial_log_lower_tail(size_t n_trials, size_t needed,
                                      double lp, double l1p)
{
    size_t k_idx = needed - 1U;
    double lgn = lgamma((double)n_trials + 1.0);
    double log_term = lgn - lgamma((double)k_idx + 1.0) -
                      lgamma((double)(n_trials - k_idx) + 1.0) +
                      (double)k_idx * lp +
                      (double)(n_trials - k_idx) * l1p;
    double max_lt = log_term;
    double acc = 1.0;
    double cur = log_term;

    while (k_idx > 0U) {
        cur += log((double)k_idx) - log((double)(n_trials - k_idx + 1U)) +
               l1p - lp;
        if (cur - max_lt < -60.0) {
            break;
        }
        acc += exp(cur - max_lt);
        k_idx--;
    }
    return max_lt + log(acc);
}

size_t sieve_prep_pool_size(size_t needed, double p_accept,
                            uint32_t tail_u)
{
    double target;
    double lp;
    double l1p;
    size_t lo;
    size_t hi;

    if (needed == 0U) {
        return 0U;
    }
    if (p_accept <= 0.0 || p_accept >= 1.0) {
        return needed;
    }

    target = -(double)tail_u * log(2.0);
    lp = log(p_accept);
    l1p = log1p(-p_accept);

    lo = needed;
    hi = (size_t)ceil(((double)needed / p_accept) * 1.15) + 512U;
    if (hi < needed + 10U) {
        hi = needed + 10U;
    }
    while (binomial_log_lower_tail(hi, needed, lp, l1p) > target) {
        hi = hi + (hi / 2U) + 16U;
    }
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (binomial_log_lower_tail(mid, needed, lp, l1p) <= target) {
            hi = mid;
        } else {
            lo = mid + 1U;
        }
    }
    return lo;
}

static inline uint32_t sqrt_lookup_canon(const prep_tables_t *tbl,
                                         uint32_t v, uint32_t r0,
                                         uint32_t t0, int *is_sq_out)
{
    size_t slot;
    uint32_t key, r;

    if (v == 0U) {
        *is_sq_out = 1;
        return 0U;
    }
    if (v >= FQ_Q) {
        *is_sq_out = 0;
        return 0U;
    }

    slot = (size_t)((t0 * 2654435761U) >> (32U - PREP_SQRT_HT_BITS)) &
           PREP_SQRT_HT_MASK;
    for (;;) {
        key = tbl->sqrt_ht_key[slot];
        if (key == t0) {
            break;
        }
        if (key == 0U) {
            *is_sq_out = 0;
            return 0U;
        }
        slot = (slot + 1U) & PREP_SQRT_HT_MASK;
    }

    r = fq_montgomery_reduce_canon((int64_t)r0 *
                                   (int64_t)tbl->sqrt_ht_fac[slot]);
    if (fq_mul(r, r) != v) {
        *is_sq_out = 0;
        return 0U;
    }
    if (r > (FQ_Q - 1U) / 2U) {
        r = FQ_Q - r;
    }
    *is_sq_out = 1;
    return r;
}

uint32_t sieve_prep_sqrt_canon(uint32_t v, int *is_square_out)
{
    const prep_tables_t *tbl;
    uint32_t r0, t0, r;
    int is_sq = 0;

    if (v >= FQ_Q) {
        if (is_square_out != NULL) {
            *is_square_out = 0;
        }
        return 0U;
    }
    if (v == 0U) {
        if (is_square_out != NULL) {
            *is_square_out = 1;
        }
        return 0U;
    }

    tbl = get_prep_tables();
    fq_vec_pow_512_1023_ref(&r0, &t0, &v, 1U);
    r = sqrt_lookup_canon(tbl, v, r0, t0, &is_sq);
    if (is_square_out != NULL) {
        *is_square_out = is_sq;
    }
    return r;
}

static int sieve_prep_sqrt_canon_batch(uint32_t *roots_out,
                                       const uint32_t *v_in, size_t count)
{
    const prep_tables_t *tbl = get_prep_tables();
    uint32_t r0_buf[1024];
    uint32_t t0_buf[1024];
    size_t base, i;

    for (base = 0U; base < count; base += 1024U) {
        size_t blk = (count - base < 1024U) ? (count - base) : 1024U;
        fq_vec_pow_512_1023(r0_buf, t0_buf, v_in + base, blk);
        for (i = 0U; i < blk; i++) {
            int is_sq = 0;
            roots_out[base + i] = sqrt_lookup_canon(
                tbl, v_in[base + i], r0_buf[i], t0_buf[i], &is_sq);
            if (!is_sq) {
                return -1;
            }
        }
    }
    return 0;
}

void sieve_prep_ntt256(uint32_t out[MLDSA_N], const uint32_t in[MLDSA_N])
{
    mld_poly p;
    unsigned int j;

    for (j = 0U; j < MLDSA_N; j++) {
        p.coeffs[j] = (int32_t)in[j];
    }
    mld_poly_ntt(&p);
    mld_poly_reduce(&p);
    mld_poly_caddq(&p);
    for (j = 0U; j < MLDSA_N; j++) {
        out[j] = (uint32_t)p.coeffs[j];
    }
}

void sieve_prep_invntt256(uint32_t out[MLDSA_N],
                          const uint32_t in[MLDSA_N])
{
    mld_poly p;
    unsigned int j;

    for (j = 0U; j < MLDSA_N; j++) {
        p.coeffs[j] = (int32_t)fq_montgomery_reduce_canon((int64_t)in[j]);
    }
    mld_poly_invntt_tomont(&p);
    mld_poly_reduce(&p);
    mld_poly_caddq(&p);
    for (j = 0U; j < MLDSA_N; j++) {
        out[j] = (uint32_t)p.coeffs[j];
    }
}

static void compute_w_from_y_share(uint32_t w_share[SIEVE_W],
                                   const mld_polymat *mat,
                                   const uint32_t y_share[SIEVE_Z])
{
    mld_polyvecl y_hat;
    mld_poly w_poly;
    unsigned int l, k, j;

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            y_hat.vec[l].coeffs[j] =
                (int32_t)y_share[(size_t)l * MLDSA_N + j];
        }
    }
    mld_polyvecl_ntt(&y_hat);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_polyvecl_pointwise_acc_montgomery(&w_poly, &mat->vec[k],
                                              &y_hat);
        mld_poly_reduce(&w_poly);
        mld_poly_invntt_tomont(&w_poly);
        mld_poly_reduce(&w_poly);
        mld_poly_caddq(&w_poly);
        for (j = 0U; j < MLDSA_N; j++) {
            w_share[(size_t)k * MLDSA_N + j] = (uint32_t)w_poly.coeffs[j];
        }
    }
}

/* -------------------------------------------------------------------------
 */
/* Paired-layer two-round multiplication stage execution */
/* -------------------------------------------------------------------------
 */

typedef struct prep_coalesce_io prep_coalesce_io_t;

typedef int (*prep_coalesce_mid_fn)(mpc_party_t *party,
                                    prep_coalesce_io_t *cio);

struct prep_coalesce_io {
    size_t r1_elems;
    const uint32_t *r1_tx;
    uint32_t *r1_rx;
    prep_coalesce_mid_fn mid_fn;
    void *ctx;
    size_t r2_elems;
    uint32_t *r2_tx;
    uint32_t *r2_rx;
};

/*
 * Execute `dn_count` public-scalar (Damgard-Nielsen) multiplications and
 * `priv_count` private (ATLAS) multiplications concurrently in 2 rounds
 * (optionally coalescing `cio` elements in Rounds 1 and 2), recording all
 * scalar assertions, public masked scalars, and coordinator resharings
 * into `tr`.
 */
static int prep_exec_mul_stage_ex(
    mpc_party_t *party, uint32_t *dn_z_out, uint32_t *dn_e_out,
    const uint32_t *dn_x, const uint32_t *dn_y, const uint32_t *dn_r_t,
    const uint32_t *dn_o_n1, size_t dn_count, uint32_t *priv_z_out,
    const uint32_t *priv_x, const uint32_t *priv_y, mpc_mask_pool_t *pool,
    size_t priv_count, mpc_transcript_t *tr, prep_coalesce_io_t *cio)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t me = party->self_idx;
    size_t c_r1 = (cio != NULL) ? cio->r1_elems : 0U;
    size_t c_r2 = (cio != NULL) ? cio->r2_elems : 0U;
    size_t tot = dn_count + priv_count;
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
    uint8_t send_mask[SHAMIR_MAX_PARTIES];
    uint8_t recv_mask[SHAMIR_MAX_PARTIES];
    const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
    const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
    size_t recv_lens[SHAMIR_MAX_PARTIES];

    uint32_t *dn_masked = NULL;
    uint32_t *pr_masked = NULL;
    uint32_t *r1_part = NULL;
    size_t r1_part_off[SHAMIR_MAX_PARTIES];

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
        if (pool == NULL || pool->cursor + priv_count > pool->capacity) {
            return MPC_ABORT;
        }
        priv_r_t = pool->r_t + pool->cursor;
        priv_R_n1 = pool->R_n1 + pool->cursor;
        pool->cursor += priv_count;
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

    /* Round 1: send masked evaluations (plus optional cio->r1_tx) to
     * peers. */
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

    /* Round 2: coordinators distribute public scalars and degree-t shares
     * (plus optional cio->r2_tx). */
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
        if (tr != NULL && k_pr > 0U) {
            if (mpc_transcript_record_king(
                    tr, k, pr_shares_all + pr_koff[k], k_pr) != MPC_OK) {
                goto cleanup;
            }
        }
    }

    if (dn_count > 0U) {
        mpc_gather_by_king(dn_e_out, dn_clear_all, dn_koff, dn_count, n);
        fq_vec_sub(dn_z_out, dn_e_out, dn_r_t, dn_count);
        if (tr != NULL) {
            if (mpc_transcript_record_scalars(tr, dn_x, dn_y, dn_z_out,
                                              dn_count) != MPC_OK ||
                mpc_transcript_record_dn(tr, dn_e_out, dn_count) !=
                    MPC_OK) {
                goto cleanup;
            }
        }
    }

    if (priv_count > 0U) {
        mpc_gather_by_king(pr_reordered, pr_shares_all, pr_koff,
                           priv_count, n);
        fq_vec_sub(priv_z_out, pr_reordered, priv_r_t, priv_count);
        if (tr != NULL) {
            if (mpc_transcript_record_scalars(tr, priv_x, priv_y,
                                              priv_z_out,
                                              priv_count) != MPC_OK) {
                goto cleanup;
            }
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

static int prep_exec_mul_stage(
    mpc_party_t *party, uint32_t *dn_z_out, uint32_t *dn_e_out,
    const uint32_t *dn_x, const uint32_t *dn_y, const uint32_t *dn_r_t,
    const uint32_t *dn_o_n1, size_t dn_count, uint32_t *priv_z_out,
    const uint32_t *priv_x, const uint32_t *priv_y, mpc_mask_pool_t *pool,
    size_t priv_count, mpc_transcript_t *tr)
{
    return prep_exec_mul_stage_ex(
        party, dn_z_out, dn_e_out, dn_x, dn_y, dn_r_t, dn_o_n1, dn_count,
        priv_z_out, priv_x, priv_y, pool, priv_count, tr, NULL);
}

static inline uint32_t paired_assemble(uint32_t u, uint32_t a_sh,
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
/* Full-range mask candidates (CommitMask & FullRandBits) and LTBits */
/* -------------------------------------------------------------------------
 */

/*
 * Populate Stage-1 raw pair operands (`42` per candidate) from `h_cand`
 * (`23` squaring bases per candidate).
 */
static void mask_cand_stage1_pairs_prep(uint32_t *px, uint32_t *py,
                                        const uint32_t *h_cand,
                                        size_t num_cands)
{
    size_t c, blk, mask;
    size_t pos = 0U;

    for (c = 0U; c < num_cands; c++) {
        const uint32_t *hc = h_cand + c * FQ_BITS;
        for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
            size_t w = k_blk_width[blk];
            size_t lo = k_blk_lo[blk];
            for (mask = 0U; mask < (1U << w); mask++) {
                if (g_prep_tbl.popcnt[mask] == 2U) {
                    size_t u = 0U;
                    size_t v;
                    while (((mask >> u) & 1U) == 0U) {
                        u++;
                    }
                    v = u + 1U;
                    while (((mask >> v) & 1U) == 0U) {
                        v++;
                    }
                    px[pos] = hc[lo + u];
                    py[pos] = hc[lo + v];
                    pos++;
                }
            }
        }
    }
}

/*
 * Populate Stage-2 raw triple and quadruple operands (`55` per candidate)
 * from `h_cand` and Stage-1 `raw_pairs` (`42` per candidate).
 */
static void mask_cand_stage2_t34_prep(uint32_t *px, uint32_t *py,
                                      const uint32_t *h_cand,
                                      const uint32_t *raw_pairs,
                                      size_t num_cands)
{
    size_t c, blk, mask;
    size_t pos = 0U;

    for (c = 0U; c < num_cands; c++) {
        const uint32_t *hc = h_cand + c * FQ_BITS;
        const uint32_t *rp = raw_pairs + c * PREP_RAW_PAIRS_PER_CAND;
        size_t pair_idx[PREP_MASK_SUBSETS_PER_CAND];
        size_t p_cur = 0U;

        for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
            size_t w = k_blk_width[blk];
            size_t off = k_blk_off[blk];
            for (mask = 0U; mask < (1U << w); mask++) {
                if (g_prep_tbl.popcnt[mask] == 2U) {
                    pair_idx[off + mask] = p_cur++;
                }
            }
        }

        for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
            size_t w = k_blk_width[blk];
            size_t lo = k_blk_lo[blk];
            size_t off = k_blk_off[blk];
            for (mask = 0U; mask < (1U << w); mask++) {
                uint8_t pc = g_prep_tbl.popcnt[mask];
                if (pc == 3U || pc == 4U) {
                    size_t u = 0U;
                    size_t v;
                    size_t low2, rem;
                    while (((mask >> u) & 1U) == 0U) {
                        u++;
                    }
                    v = u + 1U;
                    while (((mask >> v) & 1U) == 0U) {
                        v++;
                    }
                    low2 = (1U << u) | (1U << v);
                    rem = mask ^ low2;
                    px[pos] = rp[pair_idx[off + low2]];
                    if (pc == 3U) {
                        size_t r_u = 0U;
                        while (((rem >> r_u) & 1U) == 0U) {
                            r_u++;
                        }
                        py[pos] = hc[lo + r_u];
                    } else {
                        py[pos] = rp[pair_idx[off + rem]];
                    }
                    pos++;
                }
            }
        }
    }
}

/*
 * Normalize bits and size <= 4 block monomials for `num_cands` candidates
 * once square roots `roots` and batch inverses `inv_roots` are known.
 * Writes `M_all` (`128` elements per candidate) and `zero_flag` (`1` if
 * any of the 23 roots is 0, else `0`).
 */
static void mask_cand_normalize(uint32_t *M_all, uint8_t *zero_flag,
                                const uint32_t *h_cand,
                                const uint32_t *roots_cand,
                                const uint32_t *inv_roots_cand,
                                const uint32_t *raw_pairs,
                                const uint32_t *raw_t34, size_t num_cands)
{
    uint32_t inv2_m = fq_to_mont(PREP_INV2_FQ);
    size_t c, blk, mask;

    for (c = 0U; c < num_cands; c++) {
        const uint32_t *hc = h_cand + c * FQ_BITS;
        const uint32_t *rc = roots_cand + c * FQ_BITS;
        const uint32_t *ic = inv_roots_cand + c * FQ_BITS;
        const uint32_t *rp = raw_pairs + c * PREP_RAW_PAIRS_PER_CAND;
        const uint32_t *rt = raw_t34 + c * PREP_RAW_T34_PER_CAND;
        uint32_t *mc = M_all + c * PREP_MASK_SUBSETS_PER_CAND;
        uint32_t neg_inv[FQ_BITS];
        uint32_t bit_sh[FQ_BITS];
        uint8_t has_zero = 0U;
        size_t p_cur = 0U;
        size_t t_cur = 0U;
        size_t b;

        for (b = 0U; b < FQ_BITS; b++) {
            if (rc[b] == 0U) {
                has_zero = 1U;
                neg_inv[b] = 0U;
                bit_sh[b] = 0U;
            } else {
                uint32_t q_val = fq_mul(hc[b], ic[b]);
                neg_inv[b] = fq_neg(ic[b]);
                bit_sh[b] = fq_montgomery_reduce_canon(
                    (int64_t)fq_sub(1U, q_val) * (int64_t)inv2_m);
            }
        }
        zero_flag[c] = has_zero;

        for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
            size_t w = k_blk_width[blk];
            size_t lo = k_blk_lo[blk];
            size_t off = k_blk_off[blk];
            size_t n_sub = 1U << w;
            uint32_t coeff[32];
            uint32_t zeta[32];
            uint32_t zero_mask = 0U;
            size_t u, step_b, base_m, j_m;

            coeff[0] = 1U;
            for (u = 0U; u < w; u++) {
                coeff[1U << u] = neg_inv[lo + u];
                if (rc[lo + u] == 0U) {
                    zero_mask |= (uint32_t)(1U << u);
                }
            }
            for (mask = 3U; mask < n_sub; mask++) {
                if ((mask & (mask - 1U)) != 0U) {
                    size_t lsb = mask & (0U - mask);
                    coeff[mask] = fq_mul(coeff[mask ^ lsb], coeff[lsb]);
                }
            }

            zeta[0] = 1U;
            for (mask = 1U; mask < n_sub; mask++) {
                uint8_t pc = g_prep_tbl.popcnt[mask];
                uint32_t raw_v;
                if (pc == 1U) {
                    raw_v = hc[lo + g_prep_tbl.ctz5[mask]];
                } else if (pc == 2U) {
                    raw_v = rp[p_cur++];
                } else if (pc <= 4U) {
                    raw_v = rt[t_cur++];
                } else {
                    raw_v = 0U;
                }
                zeta[mask] = fq_mul(raw_v, coeff[mask]);
            }

            /* Unreduced w-bit Sum-Over-Subsets butterfly (< 32 * q <
             * 2^28).
             */
            for (u = 0U; u < w; u++) {
                size_t bit = 1U << u;
                step_b = bit << 1U;
                for (base_m = 0U; base_m < n_sub; base_m += step_b) {
                    for (j_m = 0U; j_m < bit; j_m++) {
                        zeta[base_m + bit + j_m] += zeta[base_m + j_m];
                    }
                }
            }

            mc[off + 0U] = 1U;
            for (mask = 1U; mask < n_sub; mask++) {
                uint8_t pc = g_prep_tbl.popcnt[mask];
                if (pc == 1U) {
                    mc[off + mask] = bit_sh[lo + g_prep_tbl.ctz5[mask]];
                } else if (pc <= 4U &&
                           ((uint32_t)mask & zero_mask) == 0U) {
                    mc[off + mask] = fq_montgomery_reduce_canon(
                        (int64_t)zeta[mask] *
                        (int64_t)g_prep_tbl.inv_pow2_mont[pc]);
                } else {
                    mc[off + mask] = 0U;
                }
            }
        }
    }
}

static uint32_t block_all_zero_partial(const uint32_t *mc_blk,
                                       size_t max_m)
{
    uint32_t acc = 0U;
    size_t m;
    for (m = 0U; m <= max_m; m++) {
        if (g_prep_tbl.parity_sign[m] == 0U) {
            acc = fq_add(acc, mc_blk[m]);
        } else {
            acc = fq_sub(acc, mc_blk[m]);
        }
    }
    return acc;
}

static uint32_t block_factor_partial(const uint32_t *mc_blk, size_t off,
                                     size_t max_m)
{
    uint32_t acc = 0U;
    size_t m;
    for (m = 0U; m <= max_m; m++) {
        acc = fq_add(acc,
                     fq_mul(g_prep_tbl.block_f_coeff[off + m], mc_blk[m]));
    }
    return acc;
}

/*
 * Local block comparison `pi_LTBitsLocal` + 5-block bounded score `[S]` in
 * [0, 23] and top-block strict flag `[L_0]`, given public `T_val` in [0,
 * q) and normalized `mc[0 .. 127]`.
 */
static void ltbits_score_local(uint32_t *score_sh_out, uint32_t *l0_sh_out,
                               uint32_t T_val, const uint32_t *mc)
{
    uint32_t L_sh[PREP_NUM_BLOCKS];
    uint32_t E_sh[PREP_NUM_BLOCKS];
    size_t blk;

    for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
        size_t w = k_blk_width[blk];
        size_t lo = k_blk_lo[blk];
        const uint32_t *mb = mc + k_blk_off[blk];
        uint32_t t_blk = (T_val >> lo) & ((1U << w) - 1U);
        uint32_t P_prev = 1U;
        uint32_t l_acc = 0U;
        size_t h;

        for (h = 1U; h <= w; h++) {
            size_t top_pos = w - h;
            uint32_t s1_mask = 0U;
            uint32_t s0_mask = 0U;
            uint32_t P_cur = 0U;
            size_t u, sub;

            for (u = top_pos; u < w; u++) {
                if (((t_blk >> u) & 1U) != 0U) {
                    s1_mask |= (uint32_t)(1U << u);
                } else {
                    s0_mask |= (uint32_t)(1U << u);
                }
            }
            sub = s0_mask;
            for (;;) {
                uint32_t term = mb[s1_mask | (uint32_t)sub];
                if (g_prep_tbl.parity_sign[sub] == 0U) {
                    P_cur = fq_add(P_cur, term);
                } else {
                    P_cur = fq_sub(P_cur, term);
                }
                if (sub == 0U) {
                    break;
                }
                sub = (sub - 1U) & s0_mask;
            }
            if (((t_blk >> top_pos) & 1U) == 0U) {
                l_acc = fq_add(l_acc, fq_sub(P_prev, P_cur));
            }
            P_prev = P_cur;
        }
        L_sh[blk] = l_acc;
        E_sh[blk] = P_prev;
    }

    /* R_j = 2 * L_j + E_j for j = 1, 2, 3; S = 8*E_0 + 4*R_1 + 2*R_2 + R_3
     * + L_4. */
    {
        uint32_t R1 = fq_add(fq_add(L_sh[1], L_sh[1]), E_sh[1]);
        uint32_t R2 = fq_add(fq_add(L_sh[2], L_sh[2]), E_sh[2]);
        uint32_t R3 = fq_add(fq_add(L_sh[3], L_sh[3]), E_sh[3]);
        uint64_t s_acc = 8ULL * (uint64_t)E_sh[0] + 4ULL * (uint64_t)R1 +
                         2ULL * (uint64_t)R2 + (uint64_t)R3 +
                         (uint64_t)L_sh[4];
        *score_sh_out = fq_reduce_u64_small(s_acc);
        *l0_sh_out = L_sh[0];
    }
}

static uint32_t ltbits_finish(uint32_t l0_sh, uint32_t u_open,
                              const uint32_t *pow23_sh)
{
    uint32_t q_eval =
        eval_shifted_poly(&g_prep_tbl.q5_shift[0][0], PREP_LT_DEG + 1U,
                          PREP_LT_DEG, u_open, pow23_sh);
    return fq_add(l0_sh, q_eval);
}

/* -------------------------------------------------------------------------
 */
/* Power-tuple batch generator across 5 stages */
/* -------------------------------------------------------------------------
 */

/*
 * Generate `num_tuples` power tuples of degree `deg` (`15 <= deg <= 784`)
 * from base shares `bases[0 .. num_tuples - 1]` into `out_pows` of shape
 * `[num_tuples][deg]` (`out_pows[t * deg + (h - 1)]` = `[base_t^h]` for
 * `1 <= h <= deg`).
 *
 * Uses 5 stages of `prep_exec_mul_stage`:
 *   - For `deg <= 32`: 5 unpaired doubling stages (1->2->4->8->16->deg),
 *     consuming `0` DN scalars and `deg - 1` private gates per tuple.
 *   - For `32 < deg <= 64`: 4 unpaired stages (1->16) + 1 paired stage
 *     (16->32->deg), consuming `1` (or `2` when `deg > 48`) DN scalars.
 *   - For `64 < deg <= 1024`: 5 paired stages (1->4->16->64->256->deg).
 */
static int power_tuples_gen_standalone(
    mpc_party_t *party, uint32_t *out_pows, const uint32_t *bases,
    size_t num_tuples, size_t deg, mpc_mask_pool_t *pool,
    const uint32_t *dn_r_pool, const uint32_t *dn_o_pool,
    size_t *dn_cursor, mpc_transcript_t *tr)
{
    size_t cur_max = 1U;
    size_t stg, t_idx, h;

    if (num_tuples == 0U || deg <= 1U) {
        for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
            out_pows[t_idx * deg] = bases[t_idx];
        }
        return MPC_OK;
    }

    for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
        out_pows[t_idx * deg + 0U] = bases[t_idx];
    }

    for (stg = 0U; stg < 5U && cur_max < deg; stg++) {
        int pair_here = 0;
        if (deg > 64U) {
            pair_here = (cur_max * 2U < deg) ? 1 : 0;
        } else if (deg > 32U && stg == 4U) {
            pair_here = 1;
        }

        if (!pair_here) {
            size_t next_max = (cur_max * 2U < deg) ? (cur_max * 2U) : deg;
            size_t per_t = next_max - cur_max;
            size_t p_cnt = num_tuples * per_t;
            uint32_t *px = (uint32_t *)malloc(p_cnt * sizeof(uint32_t));
            uint32_t *py = (uint32_t *)malloc(p_cnt * sizeof(uint32_t));
            uint32_t *pz = (uint32_t *)malloc(p_cnt * sizeof(uint32_t));
            int rc;

            if (!px || !py || !pz) {
                free(px);
                free(py);
                free(pz);
                return MPC_ABORT;
            }
            for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
                const uint32_t *tp = out_pows + t_idx * deg;
                for (h = 1U; h <= per_t; h++) {
                    px[t_idx * per_t + (h - 1U)] = tp[cur_max - 1U];
                    py[t_idx * per_t + (h - 1U)] = tp[h - 1U];
                }
            }
            rc =
                prep_exec_mul_stage(party, NULL, NULL, NULL, NULL, NULL,
                                    NULL, 0U, pz, px, py, pool, p_cnt, tr);
            if (rc == MPC_OK) {
                for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
                    uint32_t *tp = out_pows + t_idx * deg;
                    for (h = 1U; h <= per_t; h++) {
                        tp[cur_max + h - 1U] =
                            pz[t_idx * per_t + (h - 1U)];
                    }
                }
            }
            free(px);
            free(py);
            free(pz);
            if (rc != MPC_OK) {
                return MPC_ABORT;
            }
            cur_max = next_max;
        } else {
            /* Paired 4x stage: L1 builds cur_max+1 .. 2*cur_max,
             * L2 builds 2*cur_max+1 .. min(deg, 4*cur_max) as V_{2M} *
             * V_j. */
            size_t m1 = cur_max;
            size_t m2 = 2U * cur_max;
            size_t next_max = (4U * cur_max < deg) ? (4U * cur_max) : deg;
            size_t l2_per_t = next_max - m2;
            /* In L1 (j = 1..m1), V_{m1+j} is needed in L2 iff j == m1
             * (i.e. V_{2*m1}) OR m2 + (m1 + j) <= next_max (i.e. j <=
             * next_max - 3*m1). */
            size_t extra_dn =
                (next_max > 3U * m1) ? (next_max - 3U * m1) : 0U;
            size_t dn_per_t = (extra_dn == m1) ? m1 : (extra_dn + 1U);
            size_t l1_priv_per_t = m1 - dn_per_t;
            size_t pr_per_t = l1_priv_per_t + l2_per_t;

            size_t dn_cnt = num_tuples * dn_per_t;
            size_t pr_cnt = num_tuples * pr_per_t;
            const uint32_t *r_slice = dn_r_pool + *dn_cursor;
            const uint32_t *o_slice = dn_o_pool + *dn_cursor;

            uint32_t *dx = (uint32_t *)malloc(dn_cnt * sizeof(uint32_t));
            uint32_t *dy = (uint32_t *)malloc(dn_cnt * sizeof(uint32_t));
            uint32_t *dz = (uint32_t *)malloc(dn_cnt * sizeof(uint32_t));
            uint32_t *de = (uint32_t *)malloc(dn_cnt * sizeof(uint32_t));
            uint32_t *px = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
            uint32_t *py = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
            uint32_t *pz = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
            int rc;

            *dn_cursor += dn_cnt;
            if (!dx || !dy || !dz || !de || !px || !py || !pz) {
                free(dx);
                free(dy);
                free(dz);
                free(de);
                free(px);
                free(py);
                free(pz);
                return MPC_ABORT;
            }

            for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
                const uint32_t *tp = out_pows + t_idx * deg;
                const uint32_t *rt_t = r_slice + t_idx * dn_per_t;
                uint32_t r_2m = rt_t[dn_per_t - 1U];
                size_t d_pos = 0U;
                size_t p_pos = 0U;

                for (h = 1U; h <= m1; h++) {
                    int is_dn = (h <= extra_dn || h == m1) ? 1 : 0;
                    if (is_dn) {
                        dx[t_idx * dn_per_t + d_pos] = tp[m1 - 1U];
                        dy[t_idx * dn_per_t + d_pos] = tp[h - 1U];
                        d_pos++;
                    } else {
                        px[t_idx * pr_per_t + p_pos] = tp[m1 - 1U];
                        py[t_idx * pr_per_t + p_pos] = tp[h - 1U];
                        p_pos++;
                    }
                }
                for (h = 1U; h <= l2_per_t; h++) {
                    px[t_idx * pr_per_t + p_pos] = r_2m;
                    if (h <= m1) {
                        py[t_idx * pr_per_t + p_pos] = fq_neg(tp[h - 1U]);
                    } else {
                        size_t j_sub = h - m1; /* 1 .. extra_dn */
                        py[t_idx * pr_per_t + p_pos] = rt_t[j_sub - 1U];
                    }
                    p_pos++;
                }
            }

            rc = prep_exec_mul_stage(party, dz, de, dx, dy, r_slice,
                                     o_slice, dn_cnt, pz, px, py, pool,
                                     pr_cnt, tr);
            if (rc == MPC_OK) {
                for (t_idx = 0U; t_idx < num_tuples; t_idx++) {
                    uint32_t *tp = out_pows + t_idx * deg;
                    const uint32_t *rt_t = r_slice + t_idx * dn_per_t;
                    const uint32_t *et_t = de + t_idx * dn_per_t;
                    const uint32_t *zt_dn = dz + t_idx * dn_per_t;
                    const uint32_t *zt_pr = pz + t_idx * pr_per_t;
                    uint32_t e_2m = et_t[dn_per_t - 1U];
                    uint32_t r_2m = rt_t[dn_per_t - 1U];
                    size_t d_pos = 0U;
                    size_t p_pos = 0U;

                    for (h = 1U; h <= m1; h++) {
                        int is_dn = (h <= extra_dn || h == m1) ? 1 : 0;
                        if (is_dn) {
                            tp[m1 + h - 1U] = zt_dn[d_pos++];
                        } else {
                            tp[m1 + h - 1U] = zt_pr[p_pos++];
                        }
                    }
                    for (h = 1U; h <= l2_per_t; h++) {
                        uint32_t ab_sh = zt_pr[p_pos++];
                        if (h <= m1) {
                            tp[m2 + h - 1U] = paired_assemble(
                                e_2m, r_2m, 0U, fq_neg(tp[h - 1U]), ab_sh);
                        } else {
                            size_t j_sub = h - m1;
                            tp[m2 + h - 1U] = paired_assemble(
                                e_2m, r_2m, et_t[j_sub - 1U],
                                rt_t[j_sub - 1U], ab_sh);
                        }
                    }
                }
            }

            free(dx);
            free(dy);
            free(dz);
            free(de);
            free(px);
            free(py);
            free(pz);
            if (rc != MPC_OK) {
                return MPC_ABORT;
            }
            cur_max = next_max;
        }
    }
    return MPC_OK;
}

static void power_tuple_counts(size_t deg, size_t *priv_out,
                               size_t *dn_out)
{
    size_t cur = 1U;
    size_t stg;
    size_t dn = 0U;

    for (stg = 0U; stg < 5U && cur < deg; stg++) {
        int pair_here = 0;
        if (deg > 64U) {
            pair_here = (cur * 2U < deg) ? 1 : 0;
        } else if (deg > 32U && stg == 4U) {
            pair_here = 1;
        }
        if (!pair_here) {
            cur = (cur * 2U < deg) ? (cur * 2U) : deg;
        } else {
            size_t m1 = cur;
            size_t next_max = (4U * cur < deg) ? (4U * cur) : deg;
            size_t extra_dn =
                (next_max > 3U * m1) ? (next_max - 3U * m1) : 0U;
            size_t dn_per = (extra_dn == m1) ? m1 : (extra_dn + 1U);
            dn += dn_per;
            cur = next_max;
        }
    }
    *dn_out = dn;
    *priv_out = (deg - 1U) - dn;
}

/* -------------------------------------------------------------------------
 */
/* Step 1 simulation test worker */
/* -------------------------------------------------------------------------
 */

typedef struct {
    const sieve_party_key_t *key;
    size_t batch_B;
    uint32_t *y_out;
    uint32_t *w_out;
} step1_party_arg_t;

static int step1_party_worker(mpc_party_t *party, void *varg)
{
    step1_party_arg_t *arg = (step1_party_arg_t *)varg;
    double p_y = pow(1.0 - 1.0 / (double)FQ_Q, (double)SIEVE_PREP_BY);
    size_t needed_words = arg->batch_B * SIEVE_Z;
    size_t cy = sieve_prep_pool_size(needed_words, p_y, SIEVE_PREP_POOL_U);
    size_t s_total = cy * (size_t)SIEVE_PREP_BY;

    uint32_t *h_sh = NULL;
    uint32_t *h2_sh = NULL;
    uint32_t *h2_open = NULL;
    uint32_t *roots = NULL;
    uint32_t *inv_roots = NULL;
    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
    size_t c, bit, kept;
    int rc = MPC_ABORT;

    (void)get_prep_tables();
    memset(&pool, 0, sizeof(pool));
    memset(&vpool, 0, sizeof(vpool));
    if (mpc_transcript_init_tiled(&tr, party->n, s_total, s_total,
                                  4096U) != MPC_OK) {
        return MPC_ABORT;
    }

    h_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_open = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    inv_roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    if (!h_sh || !h2_sh || !h2_open || !roots || !inv_roots) {
        goto cleanup;
    }

    mpc_party_set_record_dealings(party, 1);
    if (mpc_rand_sharings(party, h_sh, s_total) != MPC_OK ||
        mpc_mask_pool_gen(party, &pool, s_total) != MPC_OK ||
        mpc_verify_pool_gen(party, &vpool, s_total, 4096U, 1) != MPC_OK) {
        mpc_party_set_record_dealings(party, 0);
        goto cleanup;
    }
    mpc_party_set_record_dealings(party, 0);

    if (mpc_degree_check_recorded(party) != MPC_OK) {
        goto cleanup;
    }
    if (mpc_mul_batch(party, h2_sh, h_sh, h_sh, s_total, &pool, &tr) !=
        MPC_OK) {
        goto cleanup;
    }
    if (mpc_open_batch(party, h2_open, h2_sh, s_total, 0, NULL) !=
        MPC_OK) {
        goto cleanup;
    }

    if (sieve_prep_sqrt_canon_batch(roots, h2_open, s_total) != 0) {
        goto cleanup;
    }
    fq_batch_inv(inv_roots, roots, s_total);

    if (mpc_verify_consume(party, &tr, 4096U, &vpool) != MPC_OK) {
        goto cleanup;
    }

    kept = 0U;
    for (c = 0U; c < cy && kept < needed_words; c++) {
        size_t base = c * (size_t)SIEVE_PREP_BY;
        int has_zero = 0;
        uint32_t word_sh = 0U;

        for (bit = 0U; bit < SIEVE_PREP_BY; bit++) {
            if (roots[base + bit] == 0U) {
                has_zero = 1;
                break;
            }
        }
        if (has_zero) {
            continue;
        }

        for (bit = SIEVE_PREP_BY; bit > 0U; bit--) {
            size_t idx = base + (bit - 1U);
            uint32_t quot = fq_mul(h_sh[idx], inv_roots[idx]);
            uint32_t b_sh = fq_mul(PREP_INV2_FQ, fq_sub(1U, quot));
            word_sh = fq_add(fq_add(word_sh, word_sh), b_sh);
        }
        arg->y_out[kept] = fq_sub(word_sh, (uint32_t)(MLDSA_GAMMA1 - 1));
        kept++;
    }
    if (kept < needed_words) {
        goto cleanup;
    }

    for (c = 0U; c < arg->batch_B; c++) {
        compute_w_from_y_share(arg->w_out + c * SIEVE_W, &arg->key->mat,
                               arg->y_out + c * SIEVE_Z);
    }
    rc = MPC_OK;

cleanup:
    mpc_verify_pool_free(&vpool);
    mpc_mask_pool_free(&pool);
    mpc_transcript_free(&tr);
    free(h_sh);
    free(h2_sh);
    free(h2_open);
    free(roots);
    free(inv_roots);
    return rc;
}

int sieve_prep_step1_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, uint32_t *y_shares_out,
                         uint32_t *w_shares_out)
{
    step1_party_arg_t args[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    size_t i;

    if (sim == NULL || parties == NULL || keys == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || batch_B == 0U || y_shares_out == NULL ||
        w_shares_out == NULL) {
        return SIEVE_PREP_ABORT;
    }
    mpc_sim_reset(sim);
    for (i = 0U; i < n; i++) {
        args[i].key = &keys[i];
        args[i].batch_B = batch_B;
        args[i].y_out = y_shares_out + i * batch_B * SIEVE_Z;
        args[i].w_out = w_shares_out + i * batch_B * SIEVE_W;
        arg_ptrs[i] = &args[i];
    }
    return (mpc_sim_run(sim, parties, n, step1_party_worker, arg_ptrs,
                        NULL) == MPC_OK)
               ? SIEVE_PREP_OK
               : SIEVE_PREP_ABORT;
}

/* -------------------------------------------------------------------------
 */
/* Step 2 simulation test worker: CommitMask + LTBits + Decomposition */
/* -------------------------------------------------------------------------
 */

/*
 * Run Stages 3 and 4 of `CommitMask` (`cw` candidates) + `FullRandBits`
 * (`cov` candidates, starting at `cw`) on normalized `M_all` (`128` per
 * candidate), writing range flags `d_sh[0 .. cw + cov - 1]`, mask values
 * `r_sh[0 .. cw + cov - 1]`, group factors `F_sh[0 .. cw - 1]`, and
 * factor products `Fp_sh[0 .. cw - 1]`.
 */
static int mask_cand_eval_range_and_group(
    mpc_party_t *party, uint32_t *M_all, const uint8_t *zero_flag,
    const uint32_t *rho_sh, size_t cw, size_t cov, uint32_t *d_sh_out,
    uint32_t *r_sh_out, uint32_t *F_sh_out, uint32_t *Fp_sh_out,
    mpc_mask_pool_t *pool, const uint32_t *dn_r_pool,
    const uint32_t *dn_o_pool, size_t *dn_cursor, mpc_transcript_t *tr)
{
    size_t tot_c = cw + cov;
    const int is_d44 = (SIEVE_DELTA == 44U) ? 1 : 0;

    /* Stage 3 counts:
     * L1 DN: 4 * tot_c (M0_31, M1_31, M2_31, V) + (is_d44 ? cw : 0) (F34).
     * L1 priv: (!is_d44 ? cw : 0) (Fp = F4 * rho).
     * L2 priv: 2 * tot_c (T, N) + (is_d44 ? 2 * cw : 0) (F01, F234). */
    size_t s3_dn = 4U * tot_c + (is_d44 ? cw : 0U);
    size_t s3_pr =
        (!is_d44 ? cw : 0U) + 2U * tot_c + (is_d44 ? 2U * cw : 0U);
    const uint32_t *s3_r = dn_r_pool + *dn_cursor;
    const uint32_t *s3_o = dn_o_pool + *dn_cursor;

    uint32_t *dx = NULL;
    uint32_t *dy = NULL;
    uint32_t *dz = NULL;
    uint32_t *de = NULL;
    uint32_t *px = NULL;
    uint32_t *py = NULL;
    uint32_t *pz = NULL;

    uint32_t *T_sh = NULL;
    uint32_t *N_sh = NULL;
    uint32_t *F01_sh = NULL;
    uint32_t *F234_sh = NULL;
    uint32_t *b2_part = NULL;
    uint32_t *f_part[3] = {NULL, NULL, NULL};

    size_t c, bit;
    int rc = MPC_ABORT;

    *dn_cursor += s3_dn;

    dx = (uint32_t *)calloc(s3_dn + 1U, sizeof(uint32_t));
    dy = (uint32_t *)calloc(s3_dn + 1U, sizeof(uint32_t));
    dz = (uint32_t *)calloc(s3_dn + 1U, sizeof(uint32_t));
    de = (uint32_t *)calloc(s3_dn + 1U, sizeof(uint32_t));
    px = (uint32_t *)calloc(s3_pr + 1U, sizeof(uint32_t));
    py = (uint32_t *)calloc(s3_pr + 1U, sizeof(uint32_t));
    pz = (uint32_t *)calloc(s3_pr + 1U, sizeof(uint32_t));
    T_sh = (uint32_t *)malloc(tot_c * sizeof(uint32_t));
    N_sh = (uint32_t *)malloc(tot_c * sizeof(uint32_t));
    b2_part = (uint32_t *)malloc(tot_c * sizeof(uint32_t));
    if (!dx || !dy || !dz || !de || !px || !py || !pz || !T_sh || !N_sh ||
        !b2_part) {
        goto cleanup;
    }
    if (is_d44 && cw > 0U) {
        F01_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
        F234_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[0] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[1] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[2] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        if (!F01_sh || !F234_sh || !f_part[0] || !f_part[1] ||
            !f_part[2]) {
            goto cleanup;
        }
    }

    /* Prepare Stage 3 operands. */
    {
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        uint32_t c31_f0 = g_prep_tbl.block_f_coeff[k_blk_off[0] + 31U];
        uint32_t c31_f1 = g_prep_tbl.block_f_coeff[k_blk_off[1] + 31U];
        uint32_t c31_f2 = g_prep_tbl.block_f_coeff[k_blk_off[2] + 31U];

        for (c = 0U; c < tot_c; c++) {
            const uint32_t *mc = M_all + c * PREP_MASK_SUBSETS_PER_CAND;
            uint32_t B3 = block_all_zero_partial(mc + k_blk_off[3], 15U);
            uint32_t B4 = block_all_zero_partial(mc + k_blk_off[4], 15U);
            size_t dn_base = d_pos;

            b2_part[c] = block_all_zero_partial(mc + k_blk_off[2], 30U);

            /* M0_31, M1_31, M2_31, V = B3 * B4 */
            dx[d_pos] = mc[k_blk_off[0] + 3U];
            dy[d_pos] = mc[k_blk_off[0] + 28U];
            d_pos++;
            dx[d_pos] = mc[k_blk_off[1] + 3U];
            dy[d_pos] = mc[k_blk_off[1] + 28U];
            d_pos++;
            dx[d_pos] = mc[k_blk_off[2] + 3U];
            dy[d_pos] = mc[k_blk_off[2] + 28U];
            d_pos++;
            dx[d_pos] = B3;
            dy[d_pos] = B4;
            d_pos++;

            /* L2: T = M0_31 * M1_31; N = B2 * V */
            px[p_pos] = s3_r[dn_base + 0U];
            py[p_pos] = s3_r[dn_base + 1U];
            p_pos++;

            /* rep(B2): B2 = b2_part - M2_31 = (-e_M2) - (-b2_part - r_M2)
             */
            px[p_pos] = fq_neg(fq_add(b2_part[c], s3_r[dn_base + 2U]));
            py[p_pos] = s3_r[dn_base + 3U];
            p_pos++;

            if (c < cw) {
                uint32_t F4 = block_factor_partial(mc + k_blk_off[4],
                                                   k_blk_off[4], 15U);
                if (!is_d44) {
                    F_sh_out[c] = F4;
                    px[p_pos] = F4;
                    py[p_pos] = rho_sh[c];
                    p_pos++;
                } else {
                    uint32_t F3 = block_factor_partial(mc + k_blk_off[3],
                                                       k_blk_off[3], 15U);
                    size_t f34_dn = d_pos;
                    dx[d_pos] = F3;
                    dy[d_pos] = F4;
                    d_pos++;

                    f_part[0][c] = block_factor_partial(mc + k_blk_off[0],
                                                        k_blk_off[0], 30U);
                    f_part[1][c] = block_factor_partial(mc + k_blk_off[1],
                                                        k_blk_off[1], 30U);
                    f_part[2][c] = block_factor_partial(mc + k_blk_off[2],
                                                        k_blk_off[2], 30U);

                    /* rep(F_b): F_b = f_part[b] + c31 * M_b_31
                     *         = (c31 * e) - (-f_part[b] + c31 * r). */
                    px[p_pos] = fq_sub(fq_mul(c31_f0, s3_r[dn_base + 0U]),
                                       f_part[0][c]);
                    py[p_pos] = fq_sub(fq_mul(c31_f1, s3_r[dn_base + 1U]),
                                       f_part[1][c]);
                    p_pos++;

                    px[p_pos] = fq_sub(fq_mul(c31_f2, s3_r[dn_base + 2U]),
                                       f_part[2][c]);
                    py[p_pos] = s3_r[f34_dn];
                    p_pos++;
                }
            }
        }
    }

    if (prep_exec_mul_stage(party, dz, de, dx, dy, s3_r, s3_o, s3_dn, pz,
                            px, py, pool, s3_pr, tr) != MPC_OK) {
        goto cleanup;
    }

    /* Assemble Stage 3 outputs. */
    {
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        uint32_t c31_f0 = g_prep_tbl.block_f_coeff[k_blk_off[0] + 31U];
        uint32_t c31_f1 = g_prep_tbl.block_f_coeff[k_blk_off[1] + 31U];
        uint32_t c31_f2 = g_prep_tbl.block_f_coeff[k_blk_off[2] + 31U];

        for (c = 0U; c < tot_c; c++) {
            uint32_t *mc = M_all + c * PREP_MASK_SUBSETS_PER_CAND;
            size_t dn_base = d_pos;
            uint32_t a_b2;

            mc[k_blk_off[0] + 31U] = dz[dn_base + 0U];
            mc[k_blk_off[1] + 31U] = dz[dn_base + 1U];
            mc[k_blk_off[2] + 31U] = dz[dn_base + 2U];
            d_pos += 4U;

            T_sh[c] = paired_assemble(de[dn_base + 0U], s3_r[dn_base + 0U],
                                      de[dn_base + 1U], s3_r[dn_base + 1U],
                                      pz[p_pos++]);
            a_b2 = fq_neg(fq_add(b2_part[c], s3_r[dn_base + 2U]));
            N_sh[c] = paired_assemble(fq_neg(de[dn_base + 2U]), a_b2,
                                      de[dn_base + 3U], s3_r[dn_base + 3U],
                                      pz[p_pos++]);

            if (c < cw) {
                if (!is_d44) {
                    Fp_sh_out[c] = pz[p_pos++];
                } else {
                    size_t f34_dn = d_pos++;
                    uint32_t u_f0 = fq_mul(c31_f0, de[dn_base + 0U]);
                    uint32_t a_f0 = fq_sub(
                        fq_mul(c31_f0, s3_r[dn_base + 0U]), f_part[0][c]);
                    uint32_t u_f1 = fq_mul(c31_f1, de[dn_base + 1U]);
                    uint32_t a_f1 = fq_sub(
                        fq_mul(c31_f1, s3_r[dn_base + 1U]), f_part[1][c]);
                    uint32_t u_f2 = fq_mul(c31_f2, de[dn_base + 2U]);
                    uint32_t a_f2 = fq_sub(
                        fq_mul(c31_f2, s3_r[dn_base + 2U]), f_part[2][c]);

                    F01_sh[c] = paired_assemble(u_f0, a_f0, u_f1, a_f1,
                                                pz[p_pos++]);
                    F234_sh[c] = paired_assemble(
                        u_f2, a_f2, de[f34_dn], s3_r[f34_dn], pz[p_pos++]);
                }
            }
        }
    }

    /* Stage 4: U = T * N (private), plus if delta == 44: F = F01 * F234
     * (DN) paired with F' = F * rho (private). */
    {
        size_t s4_dn = is_d44 ? cw : 0U;
        size_t s4_pr = tot_c + (is_d44 ? cw : 0U);
        const uint32_t *s4_r = dn_r_pool + *dn_cursor;
        const uint32_t *s4_o = dn_o_pool + *dn_cursor;
        uint32_t *dx4 = (s4_dn > 0U)
                            ? (uint32_t *)malloc(s4_dn * sizeof(uint32_t))
                            : NULL;
        uint32_t *dy4 = (s4_dn > 0U)
                            ? (uint32_t *)malloc(s4_dn * sizeof(uint32_t))
                            : NULL;
        uint32_t *dz4 = (s4_dn > 0U)
                            ? (uint32_t *)malloc(s4_dn * sizeof(uint32_t))
                            : NULL;
        uint32_t *de4 = (s4_dn > 0U)
                            ? (uint32_t *)malloc(s4_dn * sizeof(uint32_t))
                            : NULL;
        uint32_t *px4 = (uint32_t *)malloc(s4_pr * sizeof(uint32_t));
        uint32_t *py4 = (uint32_t *)malloc(s4_pr * sizeof(uint32_t));
        uint32_t *pz4 = (uint32_t *)malloc(s4_pr * sizeof(uint32_t));
        int s4_rc;

        *dn_cursor += s4_dn;
        if (!px4 || !py4 || !pz4 ||
            (s4_dn > 0U && (!dx4 || !dy4 || !dz4 || !de4))) {
            free(dx4);
            free(dy4);
            free(dz4);
            free(de4);
            free(px4);
            free(py4);
            free(pz4);
            goto cleanup;
        }

        for (c = 0U; c < tot_c; c++) {
            px4[c] = T_sh[c];
            py4[c] = N_sh[c];
        }
        if (is_d44) {
            for (c = 0U; c < cw; c++) {
                dx4[c] = F01_sh[c];
                dy4[c] = F234_sh[c];
                px4[tot_c + c] = s4_r[c];
                py4[tot_c + c] = fq_neg(rho_sh[c]);
            }
        }

        s4_rc = prep_exec_mul_stage(party, dz4, de4, dx4, dy4, s4_r, s4_o,
                                    s4_dn, pz4, px4, py4, pool, s4_pr, tr);
        if (s4_rc == MPC_OK) {
            for (c = 0U; c < tot_c; c++) {
                const uint32_t *mc =
                    M_all + c * PREP_MASK_SUBSETS_PER_CAND;
                if (zero_flag[c]) {
                    d_sh_out[c] = 1U;
                    r_sh_out[c] = 0U;
                } else {
                    uint64_t r_acc = 0ULL;
                    d_sh_out[c] = fq_sub(T_sh[c], pz4[c]);
                    for (bit = 0U; bit < FQ_BITS; bit++) {
                        size_t blk_i = 4U;
                        if (bit >= 18U) {
                            blk_i = 0U;
                        } else if (bit >= 13U) {
                            blk_i = 1U;
                        } else if (bit >= 8U) {
                            blk_i = 2U;
                        } else if (bit >= 4U) {
                            blk_i = 3U;
                        }
                        {
                            size_t u = bit - k_blk_lo[blk_i];
                            uint32_t b_sh =
                                mc[k_blk_off[blk_i] + (1U << u)];
                            r_acc += (uint64_t)b_sh << bit;
                        }
                    }
                    r_sh_out[c] = fq_reduce_u64_small(r_acc);
                }
            }
            if (is_d44) {
                for (c = 0U; c < cw; c++) {
                    F_sh_out[c] = dz4[c];
                    Fp_sh_out[c] =
                        paired_assemble(de4[c], s4_r[c], 0U,
                                        fq_neg(rho_sh[c]), pz4[tot_c + c]);
                }
            }
        }

        free(dx4);
        free(dy4);
        free(dz4);
        free(de4);
        free(px4);
        free(py4);
        free(pz4);
        if (s4_rc != MPC_OK) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    free(dx);
    free(dy);
    free(dz);
    free(de);
    free(px);
    free(py);
    free(pz);
    free(T_sh);
    free(N_sh);
    free(F01_sh);
    free(F234_sh);
    free(b2_part);
    free(f_part[0]);
    free(f_part[1]);
    free(f_part[2]);
    return rc;
}

/*
 * Pack range-flag shares `d_sh[c]` of all candidates without a zero root
 * into 22-bit words, open them directly in 1 round, verify each word lies
 * in [0, 2^s), and unpack into `d_open_out[0 .. tot_c - 1]` (with
 * `d_open_out[c] = 1` for zero-root candidates).
 */
static int open_packed_candidate_flags(mpc_party_t *party,
                                       uint8_t *d_open_out,
                                       const uint32_t *d_sh,
                                       const uint8_t *zero_flag,
                                       size_t tot_c)
{
    size_t non_zero_cnt = 0U;
    size_t num_words;
    uint32_t *w_sh = NULL;
    uint32_t *w_open = NULL;
    uint8_t *w_bits = NULL;
    size_t c, w_idx, bit_pos;
    int rc = MPC_ABORT;

    for (c = 0U; c < tot_c; c++) {
        if (!zero_flag[c]) {
            non_zero_cnt++;
        } else {
            d_open_out[c] = 1U;
        }
    }
    if (non_zero_cnt == 0U) {
        return MPC_OK;
    }

    num_words = (non_zero_cnt + 21U) / 22U;
    w_sh = (uint32_t *)calloc(num_words, sizeof(uint32_t));
    w_open = (uint32_t *)malloc(num_words * sizeof(uint32_t));
    w_bits = (uint8_t *)calloc(num_words, sizeof(uint8_t));
    if (!w_sh || !w_open || !w_bits) {
        goto cleanup;
    }

    w_idx = 0U;
    bit_pos = 0U;
    for (c = 0U; c < tot_c; c++) {
        if (zero_flag[c]) {
            continue;
        }
        w_sh[w_idx] = fq_add(w_sh[w_idx],
                             fq_mul(d_sh[c], (uint32_t)(1U << bit_pos)));
        w_bits[w_idx]++;
        bit_pos++;
        if (bit_pos == 22U) {
            bit_pos = 0U;
            w_idx++;
        }
    }

    if (mpc_open_direct(party, w_open, w_sh, num_words) != MPC_OK) {
        goto cleanup;
    }

    for (w_idx = 0U; w_idx < num_words; w_idx++) {
        if (w_open[w_idx] >= (1U << w_bits[w_idx])) {
            goto cleanup;
        }
    }

    w_idx = 0U;
    bit_pos = 0U;
    for (c = 0U; c < tot_c; c++) {
        if (zero_flag[c]) {
            continue;
        }
        d_open_out[c] = (uint8_t)((w_open[w_idx] >> bit_pos) & 1U);
        bit_pos++;
        if (bit_pos == 22U) {
            bit_pos = 0U;
            w_idx++;
        }
    }
    rc = MPC_OK;

cleanup:
    free(w_sh);
    free(w_open);
    free(w_bits);
    return rc;
}

typedef struct {
    const sieve_party_key_t *key;
    size_t batch_B;
    size_t d_w1;
    uint32_t *y_out;
    uint32_t *w_out;
    uint32_t *g_out;
    uint32_t *w1_out;
    uint32_t *w0_out;
    uint32_t *w1_packed_out;
} step2_party_arg_t;

static int step2_party_worker(mpc_party_t *party, void *varg)
{
    step2_party_arg_t *arg = (step2_party_arg_t *)varg;
    const prep_tables_t *tbl = get_prep_tables();
    size_t B = arg->batch_B;
    size_t bw = B * SIEVE_W;
    size_t bz = B * SIEVE_Z;

    double p_c = ((double)FQ_Q / (double)(1UL << 23)) *
                 pow(1.0 - 1.0 / (double)FQ_Q, 23.0);
    double p_y = pow(1.0 - 1.0 / (double)FQ_Q, (double)SIEVE_PREP_BY);
    size_t cw = sieve_prep_pool_size(bw, p_c, SIEVE_PREP_POOL_U);
    size_t cy = sieve_prep_pool_size(bz, p_y, SIEVE_PREP_POOL_U);
    size_t s_total = cw * FQ_BITS + cy * (size_t)SIEVE_PREP_BY;

    size_t pow23_pr, pow23_dn, pow_w1_pr, pow_w1_dn;
    size_t dn_cand = ((SIEVE_DELTA == 44U) ? 6U : 4U) * cw;
    size_t pr_cand = (97U + 3U + ((SIEVE_DELTA == 44U) ? 3U : 4U)) * cw;
    size_t tot_dn, tot_pr, tot_mc;

    uint32_t *h_sh = NULL;
    uint32_t *h2_sh = NULL;
    uint32_t *h2_open = NULL;
    uint32_t *roots = NULL;
    uint32_t *inv_roots = NULL;
    uint32_t *raw_pairs = NULL;
    uint32_t *raw_t34 = NULL;
    uint32_t *M_all = NULL;
    uint8_t *zero_flag = NULL;
    uint32_t *rho_sh = NULL;
    uint32_t *d_sh = NULL;
    uint32_t *r_sh = NULL;
    uint32_t *F_sh = NULL;
    uint32_t *Fp_sh = NULL;
    uint8_t *d_open = NULL;
    size_t *kept_cw = NULL;

    uint32_t *th_o_base = NULL;
    uint32_t *th_w_base = NULL;
    uint32_t *pow_o = NULL;
    uint32_t *pow_w = NULL;

    uint32_t *dn_r_pool = NULL;
    uint32_t *dn_o_pool = NULL;
    uint32_t *zeta_dw = NULL;

    uint32_t *sw_sh = NULL;
    uint32_t *s_hat = NULL;
    uint32_t *l0_o = NULL;
    uint32_t *u_o = NULL;
    uint32_t *wrap_sh = NULL;
    uint32_t *d_open_v = NULL;
    uint32_t *u_w = NULL;
    uint32_t *tmp_open_in = NULL;

    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
    size_t dn_cur = 0U;
    size_t c, v, m_idx, kept_cnt;
    int rc = MPC_ABORT;

    power_tuple_counts(PREP_LT_DEG, &pow23_pr, &pow23_dn);
    power_tuple_counts(SIEVE_DELTA - 1U, &pow_w1_pr, &pow_w1_dn);
    tot_dn = dn_cand + bw * (pow23_dn + pow_w1_dn);
    tot_pr = s_total + pr_cand + bw * (pow23_pr + pow_w1_pr);
    tot_mc = tot_dn + tot_pr;

    memset(&pool, 0, sizeof(pool));
    memset(&vpool, 0, sizeof(vpool));
    if (mpc_transcript_init_tiled(&tr, party->n, tot_mc, tot_mc, 4096U) !=
        MPC_OK) {
        return MPC_ABORT;
    }

    h_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_open = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    inv_roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    raw_pairs = (uint32_t *)malloc(cw * PREP_RAW_PAIRS_PER_CAND *
                                   sizeof(uint32_t));
    raw_t34 =
        (uint32_t *)malloc(cw * PREP_RAW_T34_PER_CAND * sizeof(uint32_t));
    M_all = (uint32_t *)malloc(cw * PREP_MASK_SUBSETS_PER_CAND *
                               sizeof(uint32_t));
    zero_flag = (uint8_t *)malloc(cw * sizeof(uint8_t));
    rho_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    d_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    r_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    F_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    Fp_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    d_open = (uint8_t *)malloc(cw * sizeof(uint8_t));
    kept_cw = (size_t *)malloc(bw * sizeof(size_t));

    th_o_base = (uint32_t *)malloc(bw * sizeof(uint32_t));
    th_w_base = (uint32_t *)malloc(bw * sizeof(uint32_t));
    pow_o = (uint32_t *)malloc(bw * PREP_LT_DEG * sizeof(uint32_t));
    pow_w = (uint32_t *)malloc(bw * (SIEVE_DELTA - 1U) * sizeof(uint32_t));

    dn_r_pool = (uint32_t *)malloc((tot_dn + 1U) * sizeof(uint32_t));
    dn_o_pool = (uint32_t *)malloc((tot_dn + 1U) * sizeof(uint32_t));

    sw_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    s_hat = (uint32_t *)malloc(bw * sizeof(uint32_t));
    l0_o = (uint32_t *)malloc(bw * sizeof(uint32_t));
    u_o = (uint32_t *)malloc(bw * sizeof(uint32_t));
    wrap_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    d_open_v = (uint32_t *)malloc(bw * sizeof(uint32_t));
    u_w = (uint32_t *)malloc(bw * sizeof(uint32_t));
    tmp_open_in = (uint32_t *)malloc(bw * sizeof(uint32_t));

    if (!h_sh || !h2_sh || !h2_open || !roots || !inv_roots ||
        !raw_pairs || !raw_t34 || !M_all || !zero_flag || !rho_sh ||
        !d_sh || !r_sh || !F_sh || !Fp_sh || !d_open || !kept_cw ||
        !th_o_base || !th_w_base || !pow_o || !pow_w || !dn_r_pool ||
        !dn_o_pool || !sw_sh || !s_hat || !l0_o || !u_o || !wrap_sh ||
        !d_open_v || !u_w || !tmp_open_in) {
        goto cleanup;
    }

    if (arg->d_w1 > party->t) {
        zeta_dw =
            (uint32_t *)malloc(B * SIEVE_W1_PACKED_LEN * sizeof(uint32_t));
        if (zeta_dw == NULL) {
            goto cleanup;
        }
    }

    mpc_party_set_record_dealings(party, 1);
    if (mpc_rand_sharings(party, h_sh, s_total) != MPC_OK ||
        mpc_rand_sharings(party, rho_sh, cw) != MPC_OK ||
        mpc_rand_sharings(party, th_o_base, bw) != MPC_OK ||
        mpc_rand_sharings(party, th_w_base, bw) != MPC_OK ||
        mpc_rand_sharings(party, dn_r_pool, tot_dn) != MPC_OK ||
        mpc_zero_sharings_n1(party, dn_o_pool, tot_dn) != MPC_OK ||
        mpc_mask_pool_gen(party, &pool, tot_pr) != MPC_OK ||
        mpc_verify_pool_gen(party, &vpool, tot_mc, 4096U, 1) != MPC_OK) {
        mpc_party_set_record_dealings(party, 0);
        goto cleanup;
    }
    if (arg->d_w1 > party->t) {
        if (mpc_zero_sharings_deg(party, zeta_dw, B * SIEVE_W1_PACKED_LEN,
                                  arg->d_w1) != MPC_OK) {
            mpc_party_set_record_dealings(party, 0);
            goto cleanup;
        }
    }
    mpc_party_set_record_dealings(party, 0);

    if (mpc_degree_check_recorded(party) != MPC_OK) {
        goto cleanup;
    }

    /* Squares and raw pairs/triples/quads for the cw mask candidates. */
    if (mpc_mul_batch(party, h2_sh, h_sh, h_sh, s_total, &pool, &tr) !=
        MPC_OK) {
        goto cleanup;
    }
    {
        size_t np = cw * PREP_RAW_PAIRS_PER_CAND;
        size_t nt = cw * PREP_RAW_T34_PER_CAND;
        uint32_t *px = (uint32_t *)malloc(np * sizeof(uint32_t));
        uint32_t *py = (uint32_t *)malloc(np * sizeof(uint32_t));
        uint32_t *tx = (uint32_t *)malloc(nt * sizeof(uint32_t));
        uint32_t *ty = (uint32_t *)malloc(nt * sizeof(uint32_t));
        int ok = 0;

        if (px && py && tx && ty) {
            mask_cand_stage1_pairs_prep(px, py, h_sh, cw);
            if (mpc_mul_batch(party, raw_pairs, px, py, np, &pool, &tr) ==
                MPC_OK) {
                mask_cand_stage2_t34_prep(tx, ty, h_sh, raw_pairs, cw);
                if (mpc_mul_batch(party, raw_t34, tx, ty, nt, &pool,
                                  &tr) == MPC_OK) {
                    ok = 1;
                }
            }
        }
        free(px);
        free(py);
        free(tx);
        free(ty);
        if (!ok) {
            goto cleanup;
        }
    }

    if (mpc_open_batch(party, h2_open, h2_sh, s_total, 0, NULL) !=
        MPC_OK) {
        goto cleanup;
    }
    if (sieve_prep_sqrt_canon_batch(roots, h2_open, s_total) != 0) {
        goto cleanup;
    }
    fq_batch_inv(inv_roots, roots, s_total);
    mask_cand_normalize(M_all, zero_flag, h_sh, roots, inv_roots,
                        raw_pairs, raw_t34, cw);

    if (mask_cand_eval_range_and_group(
            party, M_all, zero_flag, rho_sh, cw, 0U, d_sh, r_sh, F_sh,
            Fp_sh, &pool, dn_r_pool, dn_o_pool, &dn_cur, &tr) != MPC_OK) {
        goto cleanup;
    }

    if (power_tuples_gen_standalone(party, pow_o, th_o_base, bw,
                                    PREP_LT_DEG, &pool, dn_r_pool,
                                    dn_o_pool, &dn_cur, &tr) != MPC_OK ||
        power_tuples_gen_standalone(party, pow_w, th_w_base, bw,
                                    SIEVE_DELTA - 1U, &pool, dn_r_pool,
                                    dn_o_pool, &dn_cur, &tr) != MPC_OK) {
        goto cleanup;
    }

    /* Verify all multiplications before opening candidate flags or post
     * values. */
    if (mpc_verify_consume(party, &tr, 4096U, &vpool) != MPC_OK) {
        goto cleanup;
    }

    if (open_packed_candidate_flags(party, d_open, d_sh, zero_flag, cw) !=
        MPC_OK) {
        goto cleanup;
    }

    kept_cnt = 0U;
    for (c = 0U; c < cw && kept_cnt < bw; c++) {
        if (d_open[c] == 0U && !zero_flag[c]) {
            kept_cw[kept_cnt++] = c;
        }
    }
    if (kept_cnt < bw) {
        goto cleanup;
    }

    /* Form y and w = A * y from the cy nonce candidates (offset cw * 23).
     */
    kept_cnt = 0U;
    for (c = 0U; c < cy && kept_cnt < bz; c++) {
        size_t base = cw * FQ_BITS + c * (size_t)SIEVE_PREP_BY;
        int has_zero = 0;
        uint32_t word_sh = 0U;
        size_t bit;

        for (bit = 0U; bit < SIEVE_PREP_BY; bit++) {
            if (roots[base + bit] == 0U) {
                has_zero = 1;
                break;
            }
        }
        if (has_zero) {
            continue;
        }
        for (bit = SIEVE_PREP_BY; bit > 0U; bit--) {
            size_t idx = base + (bit - 1U);
            uint32_t quot = fq_mul(h_sh[idx], inv_roots[idx]);
            uint32_t b_sh = fq_mul(PREP_INV2_FQ, fq_sub(1U, quot));
            word_sh = fq_add(fq_add(word_sh, word_sh), b_sh);
        }
        arg->y_out[kept_cnt++] =
            fq_sub(word_sh, (uint32_t)(MLDSA_GAMMA1 - 1));
    }
    if (kept_cnt < bz) {
        goto cleanup;
    }

    for (m_idx = 0U; m_idx < B; m_idx++) {
        compute_w_from_y_share(arg->w_out + m_idx * SIEVE_W,
                               &arg->key->mat,
                               arg->y_out + m_idx * SIEVE_Z);
    }

    /* Post-verification step 1: s_w = -delta * w + (q - 1) / 2; open s_hat
     * = s_w + r. */
    for (v = 0U; v < bw; v++) {
        uint32_t dw = fq_mul(SIEVE_DELTA, arg->w_out[v]);
        sw_sh[v] = fq_sub((FQ_Q - 1U) / 2U, dw);
        tmp_open_in[v] = fq_add(sw_sh[v], r_sh[kept_cw[v]]);
    }
    if (mpc_open_rerand(party, s_hat, tmp_open_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }

    /* Post-verification step 2: wrap bit [varpi] = LTBits(s_hat; M,
     * pow_o). */
    for (v = 0U; v < bw; v++) {
        uint32_t sc_sh;
        const uint32_t *mc =
            M_all + kept_cw[v] * PREP_MASK_SUBSETS_PER_CAND;
        ltbits_score_local(&sc_sh, &l0_o[v], s_hat[v], mc);
        tmp_open_in[v] = fq_add(sc_sh, pow_o[v * PREP_LT_DEG + 0U]);
    }
    if (mpc_open_rerand(party, u_o, tmp_open_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }
    for (v = 0U; v < bw; v++) {
        wrap_sh[v] =
            ltbits_finish(l0_o[v], u_o[v], pow_o + v * PREP_LT_DEG);
    }

    /* Post-verification step 3: open d_v = wrap_v - rho_v; compute [G_v] =
     * g^{w1_v}. */
    for (v = 0U; v < bw; v++) {
        tmp_open_in[v] = fq_sub(wrap_sh[v], rho_sh[kept_cw[v]]);
    }
    if (mpc_open_rerand(party, d_open_v, tmp_open_in, NULL, bw) !=
        MPC_OK) {
        goto cleanup;
    }
    for (v = 0U; v < bw; v++) {
        size_t kc = kept_cw[v];
        uint32_t g_shat = tbl->g_pow[s_hat[v] % SIEVE_DELTA];
        uint32_t f_v = F_sh[kc];
        uint32_t fp_v = Fp_sh[kc];
        uint32_t f_wrap = fq_add(fp_v, fq_mul(d_open_v[v], f_v));
        uint32_t gm1 = fq_sub(tbl->g_gen, 1U);
        uint32_t inner = fq_add(f_v, fq_mul(gm1, f_wrap));
        arg->g_out[v] = fq_mul(g_shat, inner);
    }

    /* Post-verification step 4: open u_w = G_v + theta_w; evaluate Lambda
     * -> [w1_v], [w0_v] = gamma2 - delta^{-1} * (s_w - w1), and base-delta
     * pack w1. */
    for (v = 0U; v < bw; v++) {
        tmp_open_in[v] =
            fq_add(arg->g_out[v], pow_w[v * (SIEVE_DELTA - 1U) + 0U]);
    }
    if (mpc_open_rerand(party, u_w, tmp_open_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }
    for (v = 0U; v < bw; v++) {
        uint32_t w1_s = eval_shifted_poly(
            &tbl->lambda_shift[0][0], SIEVE_DELTA, SIEVE_DELTA - 1U,
            u_w[v], pow_w + v * (SIEVE_DELTA - 1U));
        uint32_t diff = fq_sub(sw_sh[v], w1_s);
        arg->w1_out[v] = w1_s;
        arg->w0_out[v] =
            fq_sub((uint32_t)MLDSA_GAMMA2, fq_mul(tbl->inv_delta, diff));
    }

    for (m_idx = 0U; m_idx < B; m_idx++) {
        uint32_t *w1_m = arg->w1_out + m_idx * SIEVE_W;
        uint32_t *pk_m = arg->w1_packed_out + m_idx * SIEVE_W1_PACKED_LEN;
        if (arg->d_w1 > party->t) {
            size_t m_pack = (SIEVE_DELTA == 44U) ? 4U : 5U;
            size_t g_idx;
            for (g_idx = 0U; g_idx < SIEVE_W1_PACKED_LEN; g_idx++) {
                w1_m[g_idx * m_pack] =
                    fq_add(w1_m[g_idx * m_pack],
                           zeta_dw[m_idx * SIEVE_W1_PACKED_LEN + g_idx]);
            }
        }
        if (pack_w1_shares(pk_m, w1_m, SIEVE_W, SIEVE_DELTA) != 0) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    mpc_verify_pool_free(&vpool);
    mpc_mask_pool_free(&pool);
    mpc_transcript_free(&tr);
    free(h_sh);
    free(h2_sh);
    free(h2_open);
    free(roots);
    free(inv_roots);
    free(raw_pairs);
    free(raw_t34);
    free(M_all);
    free(zero_flag);
    free(rho_sh);
    free(d_sh);
    free(r_sh);
    free(F_sh);
    free(Fp_sh);
    free(d_open);
    free(kept_cw);
    free(th_o_base);
    free(th_w_base);
    free(pow_o);
    free(pow_w);
    free(dn_r_pool);
    free(dn_o_pool);
    free(zeta_dw);
    free(sw_sh);
    free(s_hat);
    free(l0_o);
    free(u_o);
    free(wrap_sh);
    free(d_open_v);
    free(u_w);
    free(tmp_open_in);
    return rc;
}

int sieve_prep_step2_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, size_t d_w1,
                         uint32_t *y_shares_out, uint32_t *w_shares_out,
                         uint32_t *g_shares_out, uint32_t *w1_shares_out,
                         uint32_t *w0_shares_out,
                         uint32_t *w1_packed_shares_out)
{
    step2_party_arg_t args[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    size_t i;

    if (sim == NULL || parties == NULL || keys == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || batch_B == 0U || y_shares_out == NULL ||
        w_shares_out == NULL || g_shares_out == NULL ||
        w1_shares_out == NULL || w0_shares_out == NULL ||
        w1_packed_shares_out == NULL) {
        return SIEVE_PREP_ABORT;
    }
    mpc_sim_reset(sim);
    for (i = 0U; i < n; i++) {
        args[i].key = &keys[i];
        args[i].batch_B = batch_B;
        args[i].d_w1 = d_w1;
        args[i].y_out = y_shares_out + i * batch_B * SIEVE_Z;
        args[i].w_out = w_shares_out + i * batch_B * SIEVE_W;
        args[i].g_out = g_shares_out + i * batch_B * SIEVE_W;
        args[i].w1_out = w1_shares_out + i * batch_B * SIEVE_W;
        args[i].w0_out = w0_shares_out + i * batch_B * SIEVE_W;
        args[i].w1_packed_out =
            w1_packed_shares_out + i * batch_B * SIEVE_W1_PACKED_LEN;
        arg_ptrs[i] = &args[i];
    }
    return (mpc_sim_run(sim, parties, n, step2_party_worker, arg_ptrs,
                        NULL) == MPC_OK)
               ? SIEVE_PREP_OK
               : SIEVE_PREP_ABORT;
}

/* -------------------------------------------------------------------------
 */
/* Nonce Sklansky prefix flag evaluator and Step 3 simulation test */
/* -------------------------------------------------------------------------
 */

/*
 * Evaluate `yplan` across all `cy` nonce-word candidates in 3 stages
 * (paired layers (0,1), paired layers (2,3), and single layer 4),
 * producing
 * `[f^-_c]` and `[f^+_c]` for every candidate `0 <= c < cy` (including
 * unusable zero-root candidates, whose bit wires default to 0 so all gates
 * remain verified uniformly).
 */
static int nonce_flags_eval_standalone(
    mpc_party_t *party, uint32_t *fm_out, uint32_t *fp_out,
    const uint32_t *h_y, const uint32_t *roots_y,
    const uint32_t *inv_roots_y, size_t cy, mpc_mask_pool_t *pool,
    const uint32_t *dn_r_pool, const uint32_t *dn_o_pool,
    size_t *dn_cursor, mpc_transcript_t *tr)
{
    const yflag_plan_t *pl = &g_prep_tbl.yplan;
    size_t b_y = SIEVE_PREP_BY;
    size_t tw = pl->total_wires;
    uint32_t *wires = (uint32_t *)calloc(cy * tw, sizeof(uint32_t));
    size_t c, bit, pair_idx, g;
    int rc = MPC_ABORT;

    if (wires == NULL) {
        return MPC_ABORT;
    }

    /* Populate base wires 0..b_y-1 ([b_i]) and b_y..2*b_y-1 ([1 - b_i]).
     */
    for (c = 0U; c < cy; c++) {
        uint32_t *wc = wires + c * tw;
        size_t base = c * b_y;
        for (bit = 0U; bit < b_y; bit++) {
            uint32_t b_sh = 0U;
            if (roots_y[base + bit] != 0U) {
                uint32_t qv =
                    fq_mul(h_y[base + bit], inv_roots_y[base + bit]);
                b_sh = fq_mul(PREP_INV2_FQ, fq_sub(1U, qv));
            }
            wc[bit] = b_sh;
            wc[b_y + bit] = fq_sub(1U, b_sh);
        }
    }

    /* Paired stages for (layer 0, 1) and (layer 2, 3). */
    for (pair_idx = 0U; pair_idx < 2U; pair_idx++) {
        uint8_t l_even = (uint8_t)(2U * pair_idx);
        uint8_t l_odd = (uint8_t)(2U * pair_idx + 1U);
        size_t dn_per = (pair_idx == 0U) ? pl->s3_dn : pl->s4_dn;
        size_t pr_per = (pair_idx == 0U) ? pl->s3_pr : pl->s4_pr;
        size_t dn_cnt = cy * dn_per;
        size_t pr_cnt = cy * pr_per;
        const uint32_t *r_sl = dn_r_pool + *dn_cursor;
        const uint32_t *o_sl = dn_o_pool + *dn_cursor;

        uint32_t *dx = (dn_cnt > 0U)
                           ? (uint32_t *)malloc(dn_cnt * sizeof(uint32_t))
                           : NULL;
        uint32_t *dy = (dn_cnt > 0U)
                           ? (uint32_t *)malloc(dn_cnt * sizeof(uint32_t))
                           : NULL;
        uint32_t *dz = (dn_cnt > 0U)
                           ? (uint32_t *)malloc(dn_cnt * sizeof(uint32_t))
                           : NULL;
        uint32_t *de = (dn_cnt > 0U)
                           ? (uint32_t *)malloc(dn_cnt * sizeof(uint32_t))
                           : NULL;
        uint32_t *px = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
        uint32_t *py = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)malloc(pr_cnt * sizeof(uint32_t));
        uint8_t is_even_dn[PREP_YFLAG_MAX_WIRES];
        uint8_t even_dn_slot[PREP_YFLAG_MAX_WIRES];
        int st_rc;

        *dn_cursor += dn_cnt;
        if (!px || !py || !pz ||
            (dn_cnt > 0U && (!dx || !dy || !dz || !de))) {
            free(dx);
            free(dy);
            free(dz);
            free(de);
            free(px);
            free(py);
            free(pz);
            goto cleanup;
        }

        memset(is_even_dn, 0, sizeof(is_even_dn));
        memset(even_dn_slot, 0, sizeof(even_dn_slot));
        for (g = 0U; g < pl->num_l03; g++) {
            if (pl->gates[g].layer == l_even && pl->gates[g].is_dn) {
                is_even_dn[pl->gates[g].out_wire] = 1U;
                even_dn_slot[pl->gates[g].out_wire] = pl->gates[g].dn_slot;
            }
        }

        for (c = 0U; c < cy; c++) {
            const uint32_t *wc = wires + c * tw;
            const uint32_t *rc_dn = r_sl + c * dn_per;
            size_t d_pos = 0U;
            size_t p_pos = 0U;

            for (g = 0U; g < pl->num_l03; g++) {
                const yflag_gate_t *gt = &pl->gates[g];
                if (gt->layer == l_even) {
                    if (gt->is_dn) {
                        dx[c * dn_per + d_pos] = wc[gt->in_a];
                        dy[c * dn_per + d_pos] = wc[gt->in_b];
                        d_pos++;
                    } else {
                        px[c * pr_per + p_pos] = wc[gt->in_a];
                        py[c * pr_per + p_pos] = wc[gt->in_b];
                        p_pos++;
                    }
                }
            }
            for (g = 0U; g < pl->num_l03; g++) {
                const yflag_gate_t *gt = &pl->gates[g];
                if (gt->layer == l_odd) {
                    uint32_t a_sh = is_even_dn[gt->in_a]
                                        ? rc_dn[even_dn_slot[gt->in_a]]
                                        : fq_neg(wc[gt->in_a]);
                    uint32_t b_sh = is_even_dn[gt->in_b]
                                        ? rc_dn[even_dn_slot[gt->in_b]]
                                        : fq_neg(wc[gt->in_b]);
                    px[c * pr_per + p_pos] = a_sh;
                    py[c * pr_per + p_pos] = b_sh;
                    p_pos++;
                }
            }
        }

        st_rc = prep_exec_mul_stage(party, dz, de, dx, dy, r_sl, o_sl,
                                    dn_cnt, pz, px, py, pool, pr_cnt, tr);
        if (st_rc == MPC_OK) {
            for (c = 0U; c < cy; c++) {
                uint32_t *wc = wires + c * tw;
                const uint32_t *rc_dn = r_sl + c * dn_per;
                const uint32_t *ec_dn = de + c * dn_per;
                const uint32_t *zc_dn = dz + c * dn_per;
                const uint32_t *zc_pr = pz + c * pr_per;
                size_t d_pos = 0U;
                size_t p_pos = 0U;

                for (g = 0U; g < pl->num_l03; g++) {
                    const yflag_gate_t *gt = &pl->gates[g];
                    if (gt->layer == l_even) {
                        if (gt->is_dn) {
                            wc[gt->out_wire] = zc_dn[d_pos++];
                        } else {
                            wc[gt->out_wire] = zc_pr[p_pos++];
                        }
                    }
                }
                for (g = 0U; g < pl->num_l03; g++) {
                    const yflag_gate_t *gt = &pl->gates[g];
                    if (gt->layer == l_odd) {
                        uint32_t u_a = is_even_dn[gt->in_a]
                                           ? ec_dn[even_dn_slot[gt->in_a]]
                                           : 0U;
                        uint32_t a_sh = is_even_dn[gt->in_a]
                                            ? rc_dn[even_dn_slot[gt->in_a]]
                                            : fq_neg(wc[gt->in_a]);
                        uint32_t u_b = is_even_dn[gt->in_b]
                                           ? ec_dn[even_dn_slot[gt->in_b]]
                                           : 0U;
                        uint32_t b_sh = is_even_dn[gt->in_b]
                                            ? rc_dn[even_dn_slot[gt->in_b]]
                                            : fq_neg(wc[gt->in_b]);
                        wc[gt->out_wire] = paired_assemble(
                            u_a, a_sh, u_b, b_sh, zc_pr[p_pos++]);
                    }
                }
            }
        }

        free(dx);
        free(dy);
        free(dz);
        free(de);
        free(px);
        free(py);
        free(pz);
        if (st_rc != MPC_OK) {
            goto cleanup;
        }
    }

    /* Layer 4 (Stage 5): final 2 products per candidate (T * SQ). */
    {
        size_t l4_cnt = 2U * cy;
        uint32_t *px = (uint32_t *)malloc(l4_cnt * sizeof(uint32_t));
        uint32_t *py = (uint32_t *)malloc(l4_cnt * sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)malloc(l4_cnt * sizeof(uint32_t));
        int l4_rc;

        if (!px || !py || !pz) {
            free(px);
            free(py);
            free(pz);
            goto cleanup;
        }

        for (c = 0U; c < cy; c++) {
            const uint32_t *wc = wires + c * tw;
            size_t fl, w_idx;
            for (fl = 0U; fl < 2U; fl++) {
                uint32_t sq = pl->sq_const[fl];
                for (w_idx = 0U; w_idx < tw; w_idx++) {
                    uint32_t cf = pl->sq_coeff[fl][w_idx];
                    if (cf == 1U) {
                        sq = fq_add(sq, wc[w_idx]);
                    } else if (cf == FQ_Q - 1U) {
                        sq = fq_sub(sq, wc[w_idx]);
                    } else if (cf != 0U) {
                        sq = fq_add(sq, fq_mul(cf, wc[w_idx]));
                    }
                }
                px[2U * c + fl] = wc[pl->t_wire[fl]];
                py[2U * c + fl] = sq;
            }
        }

        l4_rc =
            prep_exec_mul_stage(party, NULL, NULL, NULL, NULL, NULL, NULL,
                                0U, pz, px, py, pool, l4_cnt, tr);
        if (l4_rc == MPC_OK) {
            for (c = 0U; c < cy; c++) {
                fm_out[c] = pz[2U * c + 0U];
                fp_out[c] = pz[2U * c + 1U];
            }
        }

        free(px);
        free(py);
        free(pz);
        if (l4_rc != MPC_OK) {
            goto cleanup;
        }
    }

    rc = MPC_OK;

cleanup:
    free(wires);
    return rc;
}

typedef struct {
    const sieve_party_key_t *key;
    size_t batch_B;
    uint32_t *y_out;
    uint32_t *w0_out;
    uint32_t *f_out;
    uint32_t *eps_out;
    uint32_t *vp_out;
} step3_party_arg_t;

static int step3_party_worker(mpc_party_t *party, void *varg)
{
    step3_party_arg_t *arg = (step3_party_arg_t *)varg;
    const prep_tables_t *tbl = get_prep_tables();
    size_t B = arg->batch_B;
    size_t bw = B * SIEVE_W;
    size_t bz = B * SIEVE_Z;

    double p_c = ((double)FQ_Q / (double)(1UL << 23)) *
                 pow(1.0 - 1.0 / (double)FQ_Q, 23.0);
    double p_y = pow(1.0 - 1.0 / (double)FQ_Q, (double)SIEVE_PREP_BY);
    size_t cw = sieve_prep_pool_size(bw, p_c, SIEVE_PREP_POOL_U);
    size_t cy = sieve_prep_pool_size(bz, p_y, SIEVE_PREP_POOL_U);
    size_t s_total = cw * FQ_BITS + cy * (size_t)SIEVE_PREP_BY;

    size_t pow23_pr, pow23_dn, pow_w1_pr, pow_w1_dn;
    size_t dn_cand = ((SIEVE_DELTA == 44U) ? 6U : 4U) * cw;
    size_t pr_cand = (97U + 3U + ((SIEVE_DELTA == 44U) ? 3U : 4U)) * cw;
    size_t dn_yfl = cy * (tbl->yplan.s3_dn + tbl->yplan.s4_dn);
    size_t pr_yfl = cy * (tbl->yplan.s3_pr + tbl->yplan.s4_pr + 2U);
    size_t tot_dn, tot_pr, tot_mc;

    uint32_t *h_sh = NULL;
    uint32_t *h2_sh = NULL;
    uint32_t *h2_open = NULL;
    uint32_t *roots = NULL;
    uint32_t *inv_roots = NULL;
    uint32_t *raw_pairs = NULL;
    uint32_t *raw_t34 = NULL;
    uint32_t *M_all = NULL;
    uint8_t *zero_flag = NULL;
    uint32_t *rho_sh = NULL;
    uint32_t *d_sh = NULL;
    uint32_t *r_sh = NULL;
    uint32_t *F_sh = NULL;
    uint32_t *Fp_sh = NULL;
    uint8_t *d_open = NULL;
    size_t *kept_cw = NULL;

    uint32_t *fm_cand = NULL;
    uint32_t *fp_cand = NULL;

    /* 3 degree-23 tuples per W coeff (o, +, -) + 1 degree-(delta-1) tuple.
     */
    uint32_t *th23_base = NULL;
    uint32_t *thw_base = NULL;
    uint32_t *pow23 = NULL;
    uint32_t *poww = NULL;
    uint32_t *dn_r_pool = NULL;
    uint32_t *dn_o_pool = NULL;

    uint32_t *w_sh = NULL;
    uint32_t *sw_sh = NULL;
    uint32_t *s_hat = NULL;
    uint32_t *l0_3w = NULL;
    uint32_t *u_3w = NULL;
    uint32_t *wrap_sh = NULL;
    uint32_t *d_open_v = NULL;
    uint32_t *g_sh = NULL;
    uint32_t *u_w = NULL;
    uint32_t *tmp_in = NULL;

    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
    size_t dn_cur = 0U;
    size_t c, v, m_idx, kept_cnt;
    int rc = MPC_ABORT;

    power_tuple_counts(PREP_LT_DEG, &pow23_pr, &pow23_dn);
    power_tuple_counts(SIEVE_DELTA - 1U, &pow_w1_pr, &pow_w1_dn);
    tot_dn = dn_cand + dn_yfl + 3U * bw * pow23_dn + bw * pow_w1_dn;
    tot_pr =
        s_total + pr_cand + pr_yfl + 3U * bw * pow23_pr + bw * pow_w1_pr;
    tot_mc = tot_dn + tot_pr;

    memset(&pool, 0, sizeof(pool));
    memset(&vpool, 0, sizeof(vpool));
    if (mpc_transcript_init_tiled(&tr, party->n, tot_mc, tot_mc, 4096U) !=
        MPC_OK) {
        return MPC_ABORT;
    }

    h_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_sh = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    h2_open = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    inv_roots = (uint32_t *)malloc(s_total * sizeof(uint32_t));
    raw_pairs = (uint32_t *)malloc(cw * PREP_RAW_PAIRS_PER_CAND *
                                   sizeof(uint32_t));
    raw_t34 =
        (uint32_t *)malloc(cw * PREP_RAW_T34_PER_CAND * sizeof(uint32_t));
    M_all = (uint32_t *)malloc(cw * PREP_MASK_SUBSETS_PER_CAND *
                               sizeof(uint32_t));
    zero_flag = (uint8_t *)malloc(cw * sizeof(uint8_t));
    rho_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    d_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    r_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    F_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    Fp_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    d_open = (uint8_t *)malloc(cw * sizeof(uint8_t));
    kept_cw = (size_t *)malloc(bw * sizeof(size_t));

    fm_cand = (uint32_t *)malloc(cy * sizeof(uint32_t));
    fp_cand = (uint32_t *)malloc(cy * sizeof(uint32_t));

    th23_base = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
    thw_base = (uint32_t *)malloc(bw * sizeof(uint32_t));
    pow23 = (uint32_t *)malloc(3U * bw * PREP_LT_DEG * sizeof(uint32_t));
    poww = (uint32_t *)malloc(bw * (SIEVE_DELTA - 1U) * sizeof(uint32_t));
    dn_r_pool = (uint32_t *)malloc((tot_dn + 1U) * sizeof(uint32_t));
    dn_o_pool = (uint32_t *)malloc((tot_dn + 1U) * sizeof(uint32_t));

    w_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    sw_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    s_hat = (uint32_t *)malloc(bw * sizeof(uint32_t));
    l0_3w = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
    u_3w = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
    wrap_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    d_open_v = (uint32_t *)malloc(bw * sizeof(uint32_t));
    g_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    u_w = (uint32_t *)malloc(bw * sizeof(uint32_t));
    tmp_in = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));

    if (!h_sh || !h2_sh || !h2_open || !roots || !inv_roots ||
        !raw_pairs || !raw_t34 || !M_all || !zero_flag || !rho_sh ||
        !d_sh || !r_sh || !F_sh || !Fp_sh || !d_open || !kept_cw ||
        !fm_cand || !fp_cand || !th23_base || !thw_base || !pow23 ||
        !poww || !dn_r_pool || !dn_o_pool || !w_sh || !sw_sh || !s_hat ||
        !l0_3w || !u_3w || !wrap_sh || !d_open_v || !g_sh || !u_w ||
        !tmp_in) {
        goto cleanup;
    }

    mpc_party_set_record_dealings(party, 1);
    if (mpc_rand_sharings(party, h_sh, s_total) != MPC_OK ||
        mpc_rand_sharings(party, rho_sh, cw) != MPC_OK ||
        mpc_rand_sharings(party, th23_base, 3U * bw) != MPC_OK ||
        mpc_rand_sharings(party, thw_base, bw) != MPC_OK ||
        mpc_rand_sharings(party, dn_r_pool, tot_dn) != MPC_OK ||
        mpc_zero_sharings_n1(party, dn_o_pool, tot_dn) != MPC_OK ||
        mpc_mask_pool_gen(party, &pool, tot_pr) != MPC_OK ||
        mpc_verify_pool_gen(party, &vpool, tot_mc, 4096U, 1) != MPC_OK) {
        mpc_party_set_record_dealings(party, 0);
        goto cleanup;
    }
    mpc_party_set_record_dealings(party, 0);

    if (mpc_degree_check_recorded(party) != MPC_OK) {
        goto cleanup;
    }

    if (mpc_mul_batch(party, h2_sh, h_sh, h_sh, s_total, &pool, &tr) !=
        MPC_OK) {
        goto cleanup;
    }
    {
        size_t np = cw * PREP_RAW_PAIRS_PER_CAND;
        size_t nt = cw * PREP_RAW_T34_PER_CAND;
        uint32_t *px = (uint32_t *)malloc(np * sizeof(uint32_t));
        uint32_t *py = (uint32_t *)malloc(np * sizeof(uint32_t));
        uint32_t *tx = (uint32_t *)malloc(nt * sizeof(uint32_t));
        uint32_t *ty = (uint32_t *)malloc(nt * sizeof(uint32_t));
        int ok = 0;

        if (px && py && tx && ty) {
            mask_cand_stage1_pairs_prep(px, py, h_sh, cw);
            if (mpc_mul_batch(party, raw_pairs, px, py, np, &pool, &tr) ==
                MPC_OK) {
                mask_cand_stage2_t34_prep(tx, ty, h_sh, raw_pairs, cw);
                if (mpc_mul_batch(party, raw_t34, tx, ty, nt, &pool,
                                  &tr) == MPC_OK) {
                    ok = 1;
                }
            }
        }
        free(px);
        free(py);
        free(tx);
        free(ty);
        if (!ok) {
            goto cleanup;
        }
    }

    if (mpc_open_batch(party, h2_open, h2_sh, s_total, 0, NULL) !=
        MPC_OK) {
        goto cleanup;
    }
    if (sieve_prep_sqrt_canon_batch(roots, h2_open, s_total) != 0) {
        goto cleanup;
    }
    fq_batch_inv(inv_roots, roots, s_total);
    mask_cand_normalize(M_all, zero_flag, h_sh, roots, inv_roots,
                        raw_pairs, raw_t34, cw);

    if (mask_cand_eval_range_and_group(
            party, M_all, zero_flag, rho_sh, cw, 0U, d_sh, r_sh, F_sh,
            Fp_sh, &pool, dn_r_pool, dn_o_pool, &dn_cur, &tr) != MPC_OK ||
        nonce_flags_eval_standalone(
            party, fm_cand, fp_cand, h_sh + cw * FQ_BITS,
            roots + cw * FQ_BITS, inv_roots + cw * FQ_BITS, cy, &pool,
            dn_r_pool, dn_o_pool, &dn_cur, &tr) != MPC_OK ||
        power_tuples_gen_standalone(party, pow23, th23_base, 3U * bw,
                                    PREP_LT_DEG, &pool, dn_r_pool,
                                    dn_o_pool, &dn_cur, &tr) != MPC_OK ||
        power_tuples_gen_standalone(party, poww, thw_base, bw,
                                    SIEVE_DELTA - 1U, &pool, dn_r_pool,
                                    dn_o_pool, &dn_cur, &tr) != MPC_OK) {
        goto cleanup;
    }

    if (mpc_verify_consume(party, &tr, 4096U, &vpool) != MPC_OK) {
        goto cleanup;
    }
    if (open_packed_candidate_flags(party, d_open, d_sh, zero_flag, cw) !=
        MPC_OK) {
        goto cleanup;
    }

    kept_cnt = 0U;
    for (c = 0U; c < cw && kept_cnt < bw; c++) {
        if (d_open[c] == 0U && !zero_flag[c]) {
            kept_cw[kept_cnt++] = c;
        }
    }
    if (kept_cnt < bw) {
        goto cleanup;
    }

    /* Select usable nonce candidates and assign y, f^+_y, f^-_y. */
    kept_cnt = 0U;
    for (c = 0U; c < cy && kept_cnt < bz; c++) {
        size_t base = cw * FQ_BITS + c * (size_t)SIEVE_PREP_BY;
        int has_zero = 0;
        uint32_t word_sh = 0U;
        size_t bit, m_i, z_i, d_off;

        for (bit = 0U; bit < SIEVE_PREP_BY; bit++) {
            if (roots[base + bit] == 0U) {
                has_zero = 1;
                break;
            }
        }
        if (has_zero) {
            continue;
        }
        for (bit = SIEVE_PREP_BY; bit > 0U; bit--) {
            size_t idx = base + (bit - 1U);
            uint32_t qv = fq_mul(h_sh[idx], inv_roots[idx]);
            uint32_t b_sh = fq_mul(PREP_INV2_FQ, fq_sub(1U, qv));
            word_sh = fq_add(fq_add(word_sh, word_sh), b_sh);
        }
        arg->y_out[kept_cnt] =
            fq_sub(word_sh, (uint32_t)(MLDSA_GAMMA1 - 1));

        m_i = kept_cnt / SIEVE_Z;
        z_i = kept_cnt % SIEVE_Z;
        d_off = m_i * SIEVE_PREP_D + z_i;
        arg->f_out[d_off] = fq_add(fp_cand[c], fm_cand[c]);
        arg->eps_out[d_off] = fq_sub(fp_cand[c], fm_cand[c]);
        arg->vp_out[d_off] =
            fq_sub(arg->y_out[kept_cnt],
                   fq_mul((uint32_t)(MLDSA_GAMMA1 - 2 * MLDSA_BETA),
                          arg->eps_out[d_off]));
        kept_cnt++;
    }
    if (kept_cnt < bz) {
        goto cleanup;
    }

    for (m_idx = 0U; m_idx < B; m_idx++) {
        compute_w_from_y_share(w_sh + m_idx * SIEVE_W, &arg->key->mat,
                               arg->y_out + m_idx * SIEVE_Z);
    }

    /* Post-verification step 1: open s_hat = s_w + r. */
    for (v = 0U; v < bw; v++) {
        sw_sh[v] = fq_sub((FQ_Q - 1U) / 2U, fq_mul(SIEVE_DELTA, w_sh[v]));
        tmp_in[v] = fq_add(sw_sh[v], r_sh[kept_cw[v]]);
    }
    if (mpc_open_rerand(party, s_hat, tmp_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }

    /* Post-verification step 2: 3 parallel LTBits per w-coeff (wrap o,
     * C^+, C^-). */
    {
        const uint32_t c_plus =
            (uint32_t)(2 * MLDSA_BETA + 1) * SIEVE_DELTA;
        const uint32_t c_minus =
            FQ_Q - 1U - (uint32_t)(2 * MLDSA_BETA) * SIEVE_DELTA;

        for (v = 0U; v < bw; v++) {
            const uint32_t *mc =
                M_all + kept_cw[v] * PREP_MASK_SUBSETS_PER_CAND;
            uint32_t tp = (s_hat[v] + FQ_Q - c_plus) % FQ_Q;
            uint32_t tm = (s_hat[v] + FQ_Q - c_minus) % FQ_Q;
            uint32_t sc0, scp, scm;

            ltbits_score_local(&sc0, &l0_3w[3U * v + 0U], s_hat[v], mc);
            ltbits_score_local(&scp, &l0_3w[3U * v + 1U], tp, mc);
            ltbits_score_local(&scm, &l0_3w[3U * v + 2U], tm, mc);

            tmp_in[3U * v + 0U] =
                fq_add(sc0, pow23[(3U * v + 0U) * PREP_LT_DEG]);
            tmp_in[3U * v + 1U] =
                fq_add(scp, pow23[(3U * v + 1U) * PREP_LT_DEG]);
            tmp_in[3U * v + 2U] =
                fq_add(scm, pow23[(3U * v + 2U) * PREP_LT_DEG]);
        }
        if (mpc_open_rerand(party, u_3w, tmp_in, NULL, 3U * bw) !=
            MPC_OK) {
            goto cleanup;
        }
        for (v = 0U; v < bw; v++) {
            uint32_t tp = (s_hat[v] + FQ_Q - c_plus) % FQ_Q;
            uint32_t tm = (s_hat[v] + FQ_Q - c_minus) % FQ_Q;
            uint32_t bp = (tp < FQ_Q - c_plus) ? 1U : 0U;
            uint32_t bm = (tm < FQ_Q - c_minus) ? 1U : 0U;
            uint32_t o_sh =
                ltbits_finish(l0_3w[3U * v + 0U], u_3w[3U * v + 0U],
                              pow23 + (3U * v + 0U) * PREP_LT_DEG);
            uint32_t lp_sh =
                ltbits_finish(l0_3w[3U * v + 1U], u_3w[3U * v + 1U],
                              pow23 + (3U * v + 1U) * PREP_LT_DEG);
            uint32_t lm_sh =
                ltbits_finish(l0_3w[3U * v + 2U], u_3w[3U * v + 2U],
                              pow23 + (3U * v + 2U) * PREP_LT_DEG);
            uint32_t fp_w = fq_sub(fq_add(fq_sub(1U, o_sh), lp_sh), bp);
            uint32_t fm_w = fq_add(fq_sub(o_sh, lm_sh), bm);
            size_t m_i = v / SIEVE_W;
            size_t w_i = v % SIEVE_W;
            size_t d_off = m_i * SIEVE_PREP_D + SIEVE_Z + w_i;

            wrap_sh[v] = o_sh;
            arg->f_out[d_off] = fq_add(fp_w, fm_w);
            arg->eps_out[d_off] = fq_sub(fm_w, fp_w); /* varsigma = -1 */
        }
    }

    /* Post-verification step 3 & step 4 for w0 and Vp_iota (iota >= Z). */
    for (v = 0U; v < bw; v++) {
        tmp_in[v] = fq_sub(wrap_sh[v], rho_sh[kept_cw[v]]);
    }
    if (mpc_open_rerand(party, d_open_v, tmp_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }
    for (v = 0U; v < bw; v++) {
        size_t kc = kept_cw[v];
        uint32_t g_shat = tbl->g_pow[s_hat[v] % SIEVE_DELTA];
        uint32_t f_wrap = fq_add(Fp_sh[kc], fq_mul(d_open_v[v], F_sh[kc]));
        uint32_t inner =
            fq_add(F_sh[kc], fq_mul(fq_sub(tbl->g_gen, 1U), f_wrap));
        g_sh[v] = fq_mul(g_shat, inner);
        tmp_in[v] = fq_add(g_sh[v], poww[v * (SIEVE_DELTA - 1U)]);
    }
    if (mpc_open_rerand(party, u_w, tmp_in, NULL, bw) != MPC_OK) {
        goto cleanup;
    }
    for (v = 0U; v < bw; v++) {
        uint32_t w1_s = eval_shifted_poly(
            &tbl->lambda_shift[0][0], SIEVE_DELTA, SIEVE_DELTA - 1U,
            u_w[v], poww + v * (SIEVE_DELTA - 1U));
        uint32_t w0_s =
            fq_sub((uint32_t)MLDSA_GAMMA2,
                   fq_mul(tbl->inv_delta, fq_sub(sw_sh[v], w1_s)));
        size_t m_i = v / SIEVE_W;
        size_t w_i = v % SIEVE_W;
        size_t d_off = m_i * SIEVE_PREP_D + SIEVE_Z + w_i;

        arg->w0_out[v] = w0_s;
        arg->vp_out[d_off] = fq_sub(
            fq_neg(w0_s), fq_mul((uint32_t)(MLDSA_GAMMA2 - 2 * MLDSA_BETA),
                                 arg->eps_out[d_off]));
    }

    rc = MPC_OK;

cleanup:
    mpc_verify_pool_free(&vpool);
    mpc_mask_pool_free(&pool);
    mpc_transcript_free(&tr);
    free(h_sh);
    free(h2_sh);
    free(h2_open);
    free(roots);
    free(inv_roots);
    free(raw_pairs);
    free(raw_t34);
    free(M_all);
    free(zero_flag);
    free(rho_sh);
    free(d_sh);
    free(r_sh);
    free(F_sh);
    free(Fp_sh);
    free(d_open);
    free(kept_cw);
    free(fm_cand);
    free(fp_cand);
    free(th23_base);
    free(thw_base);
    free(pow23);
    free(poww);
    free(dn_r_pool);
    free(dn_o_pool);
    free(w_sh);
    free(sw_sh);
    free(s_hat);
    free(l0_3w);
    free(u_3w);
    free(wrap_sh);
    free(d_open_v);
    free(g_sh);
    free(u_w);
    free(tmp_in);
    return rc;
}

int sieve_prep_step3_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, uint32_t *y_shares_out,
                         uint32_t *w0_shares_out, uint32_t *f_shares_out,
                         uint32_t *eps_shares_out, uint32_t *vp_shares_out)
{
    step3_party_arg_t args[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    size_t i;

    if (sim == NULL || parties == NULL || keys == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || batch_B == 0U || y_shares_out == NULL ||
        w0_shares_out == NULL || f_shares_out == NULL ||
        eps_shares_out == NULL || vp_shares_out == NULL) {
        return SIEVE_PREP_ABORT;
    }
    mpc_sim_reset(sim);
    for (i = 0U; i < n; i++) {
        args[i].key = &keys[i];
        args[i].batch_B = batch_B;
        args[i].y_out = y_shares_out + i * batch_B * SIEVE_Z;
        args[i].w0_out = w0_shares_out + i * batch_B * SIEVE_W;
        args[i].f_out = f_shares_out + i * batch_B * SIEVE_PREP_D;
        args[i].eps_out = eps_shares_out + i * batch_B * SIEVE_PREP_D;
        args[i].vp_out = vp_shares_out + i * batch_B * SIEVE_PREP_D;
        arg_ptrs[i] = &args[i];
    }
    return (mpc_sim_run(sim, parties, n, step3_party_worker, arg_ptrs,
                        NULL) == MPC_OK)
               ? SIEVE_PREP_OK
               : SIEVE_PREP_ABORT;
}

/* -------------------------------------------------------------------------
 */
/* Coalesced 29/34-round batch engine: dealing, 5-stage muls, compaction */
/* -------------------------------------------------------------------------
 */

#define PREP_N_POLY (MLDSA_L + MLDSA_K)
#define PREP_SCALARS_PER_SLOT (2U + MLDSA_N) /* eps, V', T_0 .. T_255 */

static size_t align_up_n(size_t val, size_t n)
{
    if (val == 0U) {
        return 0U;
    }
    return ((val + n - 1U) / n) * n;
}

static void store_u32_le_prep(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8U) & 0xFFU);
    out[2] = (uint8_t)((v >> 16U) & 0xFFU);
    out[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void store_u64_le_prep(uint8_t out[8], uint64_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8U) & 0xFFU);
    out[2] = (uint8_t)((v >> 16U) & 0xFFU);
    out[3] = (uint8_t)((v >> 24U) & 0xFFU);
    out[4] = (uint8_t)((v >> 32U) & 0xFFU);
    out[5] = (uint8_t)((v >> 40U) & 0xFFU);
    out[6] = (uint8_t)((v >> 48U) & 0xFFU);
    out[7] = (uint8_t)((v >> 56U) & 0xFFU);
}

static size_t build_admission_tag(uint8_t *tag_out, size_t n, size_t t,
                                  size_t d_w1, size_t batch_B,
                                  const uint8_t *parties,
                                  const uint8_t sid[SIEVE_SID_BYTES],
                                  const uint64_t *bid)
{
    static const uint8_t k_magic[16] = {'S', 'I', 'E', 'V', 'E', '-',
                                        'P', 'R', 'E', 'P', '-', 'B',
                                        'A', 'T', 'C', 'H'};
    size_t pos = 0U;
    size_t m;

    memcpy(tag_out + pos, k_magic, 16U);
    pos += 16U;
    store_u32_le_prep(tag_out + pos, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    pos += 4U;
    store_u32_le_prep(tag_out + pos, (uint32_t)n);
    pos += 4U;
    store_u32_le_prep(tag_out + pos, (uint32_t)t);
    pos += 4U;
    store_u32_le_prep(tag_out + pos, (uint32_t)d_w1);
    pos += 4U;
    store_u32_le_prep(tag_out + pos, (uint32_t)batch_B);
    pos += 4U;
    memcpy(tag_out + pos, sid, SIEVE_SID_BYTES);
    pos += SIEVE_SID_BYTES;
    memcpy(tag_out + pos, parties, n);
    pos += n;
    for (m = 0U; m < batch_B; m++) {
        store_u64_le_prep(tag_out + pos, bid[m]);
        pos += 8U;
    }
    return pos;
}

/*
 * Choose a power-of-two coset-NTT block size kappa in {2, 4, ..., 4096}
 * (q - 1 = 2^13 * 3 * 11 * 31 has 2-adic valuation 13, so 2 * kappa <=
 * 8192 is the maximum coset-NTT transform length).
 *   - If `explicit_kappa != 0`, validates
 * `mpc_is_ntt_kappa(explicit_kappa)` and returns `0` on invalid input.
 *   - If `target_levels == 0`, uses the default single-stage
 * auto-selection in {1024, 2048, 4096} (falling back to multi-stage kappa
 * = 4096 when `vec_len > 4096^2`).
 *   - If `target_levels > 0`, picks the power-of-two `kappa` in `[2,
 * 4096]` minimizing per-instance F_{q^4} verifier traffic `2 * l * (kappa
 * - 1)
 *     + 2 * h + l` subject to `l <= target_levels` (or `4096` if
 *     `vec_len > 4096^(target_levels + 1)`).
 */
size_t sieve_prep_choose_verify_kappa(size_t vec_len,
                                      size_t explicit_kappa,
                                      size_t target_levels)
{
    size_t k;
    size_t best_k = 4096U;
    size_t best_cost = ~(size_t)0U;
    size_t best_l = ~(size_t)0U;

    if (explicit_kappa != 0U) {
        return mpc_is_ntt_kappa(explicit_kappa) ? explicit_kappa : 0U;
    }
    if (target_levels == 0U) {
        if (vec_len <= 1024ULL * 1024ULL) {
            return 1024U;
        }
        if (vec_len <= 2048ULL * 2048ULL) {
            return 2048U;
        }
        return 4096U;
    }
    if (vec_len == 0U) {
        return 1024U;
    }

    for (k = 2U; k <= 4096U; k <<= 1U) {
        size_t l = mpc_verify_num_reductions(vec_len, k);
        size_t h = vec_len;
        size_t s, cost;

        if (l > target_levels) {
            continue;
        }
        for (s = 0U; s < l; s++) {
            h = (h + k - 1U) / k;
        }
        cost = 2U * l * (k - 1U) + 2U * h + l;
        if (cost < best_cost || (cost == best_cost && l < best_l)) {
            best_cost = cost;
            best_l = l;
            best_k = k;
        }
    }
    return best_k;
}

typedef struct {
    uint32_t *pows;
    size_t num_tuples;
    size_t deg;
    size_t cur_max;
} tuple_batch_state_t;

static void tuple_stage_geom(size_t deg, size_t cur_max, size_t stg,
                             int *paired_out, size_t *dn_per_out,
                             size_t *pr_per_out, size_t *next_max_out)
{
    int pair_here = 0;

    if (cur_max >= deg) {
        *paired_out = 0;
        *dn_per_out = 0U;
        *pr_per_out = 0U;
        *next_max_out = deg;
        return;
    }
    if (deg > 64U) {
        pair_here = (cur_max * 2U < deg) ? 1 : 0;
    } else if (deg > 32U && stg == 4U) {
        pair_here = 1;
    }

    if (!pair_here) {
        size_t next_m = (cur_max * 2U < deg) ? (cur_max * 2U) : deg;
        *paired_out = 0;
        *dn_per_out = 0U;
        *pr_per_out = next_m - cur_max;
        *next_max_out = next_m;
    } else {
        size_t m1 = cur_max;
        size_t m2 = 2U * cur_max;
        size_t next_m = (4U * cur_max < deg) ? (4U * cur_max) : deg;
        size_t l2_per = next_m - m2;
        size_t extra_dn = (next_m > 3U * m1) ? (next_m - 3U * m1) : 0U;
        size_t dn_per = (extra_dn == m1) ? m1 : (extra_dn + 1U);
        size_t l1_pr = m1 - dn_per;
        *paired_out = 1;
        *dn_per_out = dn_per;
        *pr_per_out = l1_pr + l2_per;
        *next_max_out = next_m;
    }
}

static void tuple_stage_fill(const tuple_batch_state_t *ts, size_t stg,
                             uint32_t *dx, uint32_t *dy,
                             const uint32_t *r_sl, size_t *d_pos_io,
                             uint32_t *px, uint32_t *py, size_t *p_pos_io)
{
    int paired = 0;
    size_t dn_per = 0U;
    size_t pr_per = 0U;
    size_t next_m = ts->cur_max;
    size_t d_base = *d_pos_io;
    size_t p_base = *p_pos_io;
    size_t t_idx, h;

    tuple_stage_geom(ts->deg, ts->cur_max, stg, &paired, &dn_per, &pr_per,
                     &next_m);
    if (ts->num_tuples == 0U || (dn_per == 0U && pr_per == 0U)) {
        return;
    }

    if (!paired) {
        for (t_idx = 0U; t_idx < ts->num_tuples; t_idx++) {
            const uint32_t *tp = ts->pows + t_idx * ts->deg;
            for (h = 1U; h <= pr_per; h++) {
                px[p_base + t_idx * pr_per + (h - 1U)] =
                    tp[ts->cur_max - 1U];
                py[p_base + t_idx * pr_per + (h - 1U)] = tp[h - 1U];
            }
        }
    } else {
        size_t m1 = ts->cur_max;
        size_t m2 = 2U * ts->cur_max;
        size_t l2_per = next_m - m2;
        size_t extra_dn = (next_m > 3U * m1) ? (next_m - 3U * m1) : 0U;

        for (t_idx = 0U; t_idx < ts->num_tuples; t_idx++) {
            const uint32_t *tp = ts->pows + t_idx * ts->deg;
            const uint32_t *rt_t = r_sl + t_idx * dn_per;
            uint32_t r_2m = rt_t[dn_per - 1U];
            size_t dp = 0U;
            size_t pp = 0U;

            for (h = 1U; h <= m1; h++) {
                if (h <= extra_dn || h == m1) {
                    dx[d_base + t_idx * dn_per + dp] = tp[m1 - 1U];
                    dy[d_base + t_idx * dn_per + dp] = tp[h - 1U];
                    dp++;
                } else {
                    px[p_base + t_idx * pr_per + pp] = tp[m1 - 1U];
                    py[p_base + t_idx * pr_per + pp] = tp[h - 1U];
                    pp++;
                }
            }
            for (h = 1U; h <= l2_per; h++) {
                px[p_base + t_idx * pr_per + pp] = r_2m;
                if (h <= m1) {
                    py[p_base + t_idx * pr_per + pp] = fq_neg(tp[h - 1U]);
                } else {
                    py[p_base + t_idx * pr_per + pp] = rt_t[(h - m1) - 1U];
                }
                pp++;
            }
        }
    }

    *d_pos_io = d_base + ts->num_tuples * dn_per;
    *p_pos_io = p_base + ts->num_tuples * pr_per;
}

static void tuple_stage_finish(tuple_batch_state_t *ts, size_t stg,
                               const uint32_t *r_sl, const uint32_t *dz,
                               const uint32_t *de, size_t *d_pos_io,
                               const uint32_t *pz, size_t *p_pos_io)
{
    int paired = 0;
    size_t dn_per = 0U;
    size_t pr_per = 0U;
    size_t next_m = ts->cur_max;
    size_t d_base = *d_pos_io;
    size_t p_base = *p_pos_io;
    size_t t_idx, h;

    tuple_stage_geom(ts->deg, ts->cur_max, stg, &paired, &dn_per, &pr_per,
                     &next_m);
    if (ts->num_tuples == 0U || (dn_per == 0U && pr_per == 0U)) {
        ts->cur_max = next_m;
        return;
    }

    if (!paired) {
        for (t_idx = 0U; t_idx < ts->num_tuples; t_idx++) {
            uint32_t *tp = ts->pows + t_idx * ts->deg;
            for (h = 1U; h <= pr_per; h++) {
                tp[ts->cur_max + h - 1U] =
                    pz[p_base + t_idx * pr_per + (h - 1U)];
            }
        }
    } else {
        size_t m1 = ts->cur_max;
        size_t m2 = 2U * ts->cur_max;
        size_t l2_per = next_m - m2;
        size_t extra_dn = (next_m > 3U * m1) ? (next_m - 3U * m1) : 0U;

        for (t_idx = 0U; t_idx < ts->num_tuples; t_idx++) {
            uint32_t *tp = ts->pows + t_idx * ts->deg;
            const uint32_t *rt_t = r_sl + t_idx * dn_per;
            const uint32_t *et_t = de + d_base + t_idx * dn_per;
            const uint32_t *zt_dn = dz + d_base + t_idx * dn_per;
            const uint32_t *zt_pr = pz + p_base + t_idx * pr_per;
            uint32_t e_2m = et_t[dn_per - 1U];
            uint32_t r_2m = rt_t[dn_per - 1U];
            size_t dp = 0U;
            size_t pp = 0U;

            for (h = 1U; h <= m1; h++) {
                if (h <= extra_dn || h == m1) {
                    tp[m1 + h - 1U] = zt_dn[dp++];
                } else {
                    tp[m1 + h - 1U] = zt_pr[pp++];
                }
            }
            for (h = 1U; h <= l2_per; h++) {
                uint32_t ab_sh = zt_pr[pp++];
                if (h <= m1) {
                    tp[m2 + h - 1U] = paired_assemble(
                        e_2m, r_2m, 0U, fq_neg(tp[h - 1U]), ab_sh);
                } else {
                    size_t j_sub = h - m1;
                    tp[m2 + h - 1U] =
                        paired_assemble(e_2m, r_2m, et_t[j_sub - 1U],
                                        rt_t[j_sub - 1U], ab_sh);
                }
            }
        }
    }

    *d_pos_io = d_base + ts->num_tuples * dn_per;
    *p_pos_io = p_base + ts->num_tuples * pr_per;
    ts->cur_max = next_m;
}

/*
 * Stage 1 coalesced midpoint callback: reconstruct public coin gamma in
 * F_{q^4} and evaluate combined class degree-check polynomials c_cl.
 */
typedef struct {
    const uint32_t *rx_r1;
    size_t r1_stride;
    size_t v_reps;
    size_t off_rand_t;
    size_t b_tf; /* b_rand_t + b_dbl */
    size_t off_zero_t;
    size_t b_zero_t;
    size_t off_zero_2t;
    size_t b_zero_2t;
    size_t off_mu_tf;
    size_t off_mu_tz;
    size_t off_mu_2tz;
    int chk_2tz;
    size_t num_chk_cl;
} stage1_deg_ctx_t;

static int stage1_degcheck_mid(mpc_party_t *party, prep_coalesce_io_t *cio)
{
    SPROF_DECL(pt_deg);
    const stage1_deg_ctx_t *ctx = (const stage1_deg_ctx_t *)cio->ctx;
    size_t n = party->n;
    size_t v_reps = ctx->v_reps;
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
        fq4_t gamma;
        fq4_t cur0, cur1, cur2;
        fq4_t c_cl[3];

        gamma.c[0] = gamma_flat[4U * rep + 0U];
        gamma.c[1] = gamma_flat[4U * rep + 1U];
        gamma.c[2] = gamma_flat[4U * rep + 2U];
        gamma.c[3] = gamma_flat[4U * rep + 3U];

        c_cl[0] = fq4_zero();
        c_cl[1] = fq4_zero();
        c_cl[2] = fq4_zero();
        cur0 = gamma;
        cur1 = gamma;
        cur2 = gamma;

        for (d = 0U; d < n; d++) {
            const uint32_t *rd = ctx->rx_r1 + d * ctx->r1_stride;
            fq4_t mu0, mu1, dot;
            mu0.c[0] = rd[ctx->off_mu_tf + 4U * rep + 0U];
            mu0.c[1] = rd[ctx->off_mu_tf + 4U * rep + 1U];
            mu0.c[2] = rd[ctx->off_mu_tf + 4U * rep + 2U];
            mu0.c[3] = rd[ctx->off_mu_tf + 4U * rep + 3U];
            c_cl[0] = fq4_add(c_cl[0], mu0);
            if (ctx->b_tf > 0U) {
                fq4_pow_dot_fq(dot.c, cur0.c, gamma.c,
                               rd + ctx->off_rand_t, ctx->b_tf, cur0.c);
                c_cl[0] = fq4_add(c_cl[0], dot);
            }

            mu1.c[0] = rd[ctx->off_mu_tz + 4U * rep + 0U];
            mu1.c[1] = rd[ctx->off_mu_tz + 4U * rep + 1U];
            mu1.c[2] = rd[ctx->off_mu_tz + 4U * rep + 2U];
            mu1.c[3] = rd[ctx->off_mu_tz + 4U * rep + 3U];
            c_cl[1] = fq4_add(c_cl[1], mu1);
            if (ctx->b_zero_t > 0U) {
                fq4_pow_dot_fq(dot.c, cur1.c, gamma.c,
                               rd + ctx->off_zero_t, ctx->b_zero_t,
                               cur1.c);
                c_cl[1] = fq4_add(c_cl[1], dot);
            }

            if (ctx->chk_2tz) {
                fq4_t mu2;
                mu2.c[0] = rd[ctx->off_mu_2tz + 4U * rep + 0U];
                mu2.c[1] = rd[ctx->off_mu_2tz + 4U * rep + 1U];
                mu2.c[2] = rd[ctx->off_mu_2tz + 4U * rep + 2U];
                mu2.c[3] = rd[ctx->off_mu_2tz + 4U * rep + 3U];
                c_cl[2] = fq4_add(c_cl[2], mu2);
                if (ctx->b_zero_2t > 0U) {
                    fq4_pow_dot_fq(dot.c, cur2.c, gamma.c,
                                   rd + ctx->off_zero_2t, ctx->b_zero_2t,
                                   cur2.c);
                    c_cl[2] = fq4_add(c_cl[2], dot);
                }
            }
        }

        for (d = 0U; d < n; d++) {
            uint32_t *dst = cio->r2_tx + d * cio->r2_elems;
            for (s = 0U; s < ctx->num_chk_cl; s++) {
                size_t idx = (s * v_reps + rep) * 4U;
                dst[idx + 0U] = c_cl[s].c[0];
                dst[idx + 1U] = c_cl[s].c[1];
                dst[idx + 2U] = c_cl[s].c[2];
                dst[idx + 3U] = c_cl[s].c[3];
            }
        }
    }

    free(gamma_flat);
    SPROF_ACC(SPROF_PREP_DEGCHECK, pt_deg);
    return MPC_OK;
}

/*
 * Stage 2 coalesced midpoint callback: reconstruct compressed square-block
 * evaluations X_b(alpha_self) and replicate for Round 2 broadcast.
 */
static int stage2_sq_mid(mpc_party_t *party, prep_coalesce_io_t *cio)
{
    size_t n = party->n;
    size_t b_op = cio->r1_elems;
    const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES] = {NULL};
    uint32_t *my_v = (uint32_t *)malloc((b_op + 1U) * sizeof(uint32_t));
    size_t i;

    if (my_v == NULL) {
        return MPC_ABORT;
    }
    for (i = 0U; i < n; i++) {
        rx_ptrs[i] = cio->r1_rx + i * b_op;
    }
    if (shamir_reconstruct_checked(my_v, &party->parity_t, rx_ptrs,
                                   b_op) != 0) {
        free(my_v);
        return MPC_ABORT;
    }
    for (i = 0U; i < n; i++) {
        memcpy(cio->r2_tx + i * b_op, my_v, b_op * sizeof(uint32_t));
    }
    free(my_v);
    return MPC_OK;
}

/*
 * Compute NTT-domain adjoint key-share polynomials s_adj_hat[k * N_poly +
 * p] for k in [0, 256) and p in [0, MLDSA_L + MLDSA_K).
 */
static void prep_compute_key_adj_ntt(uint32_t *s_adj_hat,
                                     const sieve_party_key_t *key)
{
    uint32_t adj[MLDSA_N];
    uint32_t adj_ntt[MLDSA_N];
    size_t p, u, k;

    for (p = 0U; p < PREP_N_POLY; p++) {
        const uint32_t *src =
            (p < MLDSA_L) ? (key->s1_share + p * MLDSA_N)
                          : (key->s2_share + (p - MLDSA_L) * MLDSA_N);
        adj[0] = src[0];
        for (u = 1U; u < MLDSA_N; u++) {
            adj[u] = fq_neg(src[MLDSA_N - u]);
        }
        sieve_prep_ntt256(adj_ntt, adj);
        for (k = 0U; k < MLDSA_N; k++) {
            s_adj_hat[k * PREP_N_POLY + p] = adj_ntt[k];
        }
    }
}

/*
 * Evaluate rank indicator shares `[e_{j, iota}]` (`[L][D]`) and their
 * per-polynomial NTT shares `e_hat[(j * 256 + k) * N_poly + p]` for one
 * attempt from opened `u_rk[0..D-1]` and degree-L tuples `pow_rk[D][L]`.
 */
static void prep_eval_attempt_indicators(
    uint32_t *e_sh_out, uint32_t *e_hat_out, const uint32_t *u_rk,
    const uint32_t *pow_rk, uint32_t *y_ws, const prep_tables_t *tbl)
{
    SPROF_DECL(pt_ind);
    const uint32_t *y_ptrs[SIEVE_SLOTS + 1U];
    uint32_t tmp_ntt[MLDSA_N];
    size_t iota, k_deg, h, j, p, k_ntt, lane;

    /*
     * 16-way blocked Exponential Generating Function convolution:
     *   [(u - theta)^k] = k! * sum_{h=0..k} (u^{k-h}/(k-h)!) *
     * ((-theta)^h/h!) Note SIEVE_PREP_D in {2048, 3328, 3840} is an exact
     * multiple of 16.
     */
    for (iota = 0U; iota < SIEVE_PREP_D; iota += 16U) {
        uint32_t u_egf[SIEVE_SLOTS + 1U][16];
        uint32_t t_egf[SIEVE_SLOTS + 1U][16];
        uint32_t u_cur[16];
        uint32_t u_mont[16];

        for (lane = 0U; lane < 16U; lane++) {
            uint32_t uv = u_rk[iota + lane];
            u_egf[0][lane] = 1U;
            t_egf[0][lane] = 1U;
            u_cur[lane] = 1U;
            u_mont[lane] = fq_to_mont(uv);
            y_ws[0U * SIEVE_PREP_D + iota + lane] = 1U;
        }

        for (h = 1U; h <= SIEVE_SLOTS; h++) {
            int64_t if_m = (int64_t)tbl->inv_fact_L_mont[h];
            int64_t sif_m = (int64_t)tbl->signed_inv_fact_L_mont[h];
            for (lane = 0U; lane < 16U; lane++) {
                const uint32_t *tp = pow_rk + (iota + lane) * SIEVE_SLOTS;
                uint32_t up = fq_montgomery_reduce_canon(
                    (int64_t)u_cur[lane] * (int64_t)u_mont[lane]);
                u_cur[lane] = up;
                u_egf[h][lane] =
                    fq_montgomery_reduce_canon((int64_t)up * if_m);
                t_egf[h][lane] = fq_montgomery_reduce_canon(
                    (int64_t)tp[h - 1U] * sif_m);
            }
        }

        for (k_deg = 1U; k_deg <= SIEVE_SLOTS; k_deg++) {
            int64_t acc[16] = {0};
            int64_t fr2 = (int64_t)tbl->fact_L_r2[k_deg];
            uint32_t *ydst = y_ws + k_deg * SIEVE_PREP_D + iota;
            PREP_NO_LOOP_VECTORIZE
            for (h = 0U; h <= k_deg; h++) {
                const uint32_t *ue = u_egf[k_deg - h];
                const uint32_t *te = t_egf[h];
                for (lane = 0U; lane < 16U; lane++) {
                    acc[lane] += (int64_t)ue[lane] * (int64_t)te[lane];
                }
            }
            for (lane = 0U; lane < 16U; lane++) {
                uint32_t red = fq_montgomery_reduce_canon(acc[lane]);
                ydst[lane] =
                    fq_montgomery_reduce_canon((int64_t)red * fr2);
            }
        }
    }

    for (k_deg = 0U; k_deg <= SIEVE_SLOTS; k_deg++) {
        y_ptrs[k_deg] = y_ws + k_deg * SIEVE_PREP_D;
    }
    SPROF_ACC(SPROF_PREP_IND_POLY, pt_ind);

    for (j = 0U; j < SIEVE_SLOTS; j++) {
        uint32_t *ej = e_sh_out + j * SIEVE_PREP_D;
        fq_vec_lincomb(ej, tbl->E_coeffs[j], y_ptrs, SIEVE_SLOTS + 1U,
                       SIEVE_PREP_D);
        SPROF_ACC(SPROF_PREP_IND_POLY, pt_ind);
        for (p = 0U; p < PREP_N_POLY; p++) {
            sieve_prep_ntt256(tmp_ntt, ej + p * MLDSA_N);
            for (k_ntt = 0U; k_ntt < MLDSA_N; k_ntt++) {
                e_hat_out[(j * MLDSA_N + k_ntt) * PREP_N_POLY + p] =
                    tmp_ntt[k_ntt];
            }
        }
        SPROF_ACC(SPROF_PREP_IND_NTT, pt_ind);
    }
}

/*
 * Compute the `258 * SIEVE_SLOTS` local degree-2t masked shares for one
 * attempt (`omega^eps_j, omega^V_j, omega^T_{j,0..255}` for j = 0..L-1).
 */
static void prep_mode_v_local_attempt(
    uint32_t *omega_sh_out, const uint32_t *e_sh, const uint32_t *e_hat,
    const uint32_t *eps_sh, const uint32_t *vp_sh,
    const uint32_t *s_adj_hat, const uint32_t *slot_masks_sh,
    const uint32_t *zero_2t_comp_sh)
{
    size_t j, k_ntt, p;

    for (j = 0U; j < SIEVE_SLOTS; j++) {
        size_t base = j * PREP_SCALARS_PER_SLOT;
        const uint32_t *ej = e_sh + j * SIEVE_PREP_D;
        uint32_t d_eps = fq_vec_dot(ej, eps_sh, SIEVE_PREP_D);
        uint32_t d_v = fq_vec_dot(ej, vp_sh, SIEVE_PREP_D);

        omega_sh_out[base + 0U] = fq_add(
            fq_add(slot_masks_sh[base + 0U], zero_2t_comp_sh[base + 0U]),
            d_eps);
        omega_sh_out[base + 1U] = fq_add(
            fq_add(slot_masks_sh[base + 1U], zero_2t_comp_sh[base + 1U]),
            d_v);

        for (k_ntt = 0U; k_ntt < MLDSA_N; k_ntt++) {
            const uint32_t *eh =
                e_hat + (j * MLDSA_N + k_ntt) * PREP_N_POLY;
            const uint32_t *sh = s_adj_hat + k_ntt * PREP_N_POLY;
            int64_t acc_t = 0;
            uint32_t dot_t;
            for (p = 0U; p < PREP_N_POLY; p++) {
                acc_t += (int64_t)eh[p] * (int64_t)sh[p];
            }
            dot_t = fq_montgomery_reduce_canon(
                (int64_t)fq_montgomery_reduce_canon(acc_t) *
                (int64_t)FQ_R2_MOD_Q);
            omega_sh_out[base + 2U + k_ntt] =
                fq_add(fq_add(slot_masks_sh[base + 2U + k_ntt],
                              zero_2t_comp_sh[base + 2U + k_ntt]),
                       dot_t);
        }
    }
}

/*
 * Post-verification step 5 opening: open `ov_sh[0..B-1]` (re-randomized
 * with `z_ov_t`, degree t) and `omega_sh[0..omega_cnt-1]` (degree 2t)
 * concurrently:
 *   - `!use_batched`: 1-round broadcast reconstruction.
 *   - `use_batched`: 2-round block-compressed opening of `ov` coalesced
 * with 2-round coordinator reconstruction of `omega`.
 */
static int prep_p5_open_ov_and_scalars(
    mpc_party_t *party, uint32_t *ov_out, uint32_t *omega_out,
    const uint32_t *ov_sh, const uint32_t *z_ov_t,
    const uint32_t *omega_sh, size_t batch_B, size_t omega_cnt,
    int use_batched)
{
    size_t n = party->n;
    size_t t = party->t;
    size_t me = party->self_idx;
    size_t m_idx;

    if (!use_batched) {
        size_t tot = batch_B + omega_cnt;
        size_t pbytes = pack_fq_23_bytes(tot);
        uint32_t *my_tx = (uint32_t *)malloc(tot * sizeof(uint32_t));
        uint32_t *rx_all = (uint32_t *)malloc(n * tot * sizeof(uint32_t));
        const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
        size_t recv_lens[SHAMIR_MAX_PARTIES];
        const uint32_t *ptrs_ov[SHAMIR_MAX_PARTIES];
        const uint32_t *ptrs_om[SHAMIR_MAX_PARTIES];
        uint8_t *tx_wire = mpc_party_tx_buf(party, pbytes + 1U);
        size_t i;
        int rc = MPC_ABORT;

        if (!my_tx || !rx_all || !tx_wire) {
            free(my_tx);
            free(rx_all);
            return MPC_ABORT;
        }
        fq_vec_add(my_tx, ov_sh, z_ov_t, batch_B);
        memcpy(my_tx + batch_B, omega_sh, omega_cnt * sizeof(uint32_t));
        pack_fq_23(tx_wire, my_tx, tot);

        if (mpc_round_broadcast(party, tx_wire, pbytes, recv_bufs,
                                recv_lens) != MPC_OK) {
            goto direct_done;
        }
        memcpy(rx_all + me * tot, my_tx, tot * sizeof(uint32_t));
        for (i = 0U; i < n; i++) {
            if (i != me) {
                if (recv_bufs[i] == NULL || recv_lens[i] != pbytes ||
                    unpack_fq_23(rx_all + i * tot, recv_bufs[i], tot) !=
                        0) {
                    goto direct_done;
                }
            }
            ptrs_ov[i] = rx_all + i * tot;
            ptrs_om[i] = rx_all + i * tot + batch_B;
        }
        if (shamir_reconstruct_checked(ov_out, &party->parity_t, ptrs_ov,
                                       batch_B) != 0 ||
            shamir_reconstruct_checked(omega_out, &party->parity_2t,
                                       ptrs_om, omega_cnt) != 0) {
            goto direct_done;
        }
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            if (ov_out[m_idx] > 1U) {
                goto direct_done;
            }
        }
        rc = MPC_OK;

    direct_done:
        free(my_tx);
        free(rx_all);
        return rc;
    } else {
        size_t k_t1 = t + 1U;
        size_t b_op = (batch_B + k_t1 - 1U) / k_t1;
        size_t king_cnt[SHAMIR_MAX_PARTIES];
        size_t king_off[SHAMIR_MAX_PARTIES];
        size_t r1_el[SHAMIR_MAX_PARTIES];
        size_t r1_bytes[SHAMIR_MAX_PARTIES];
        size_t r2_el[SHAMIR_MAX_PARTIES];
        size_t r2_bytes[SHAMIR_MAX_PARTIES];
        uint8_t send_mask[SHAMIR_MAX_PARTIES];
        uint8_t recv_mask[SHAMIR_MAX_PARTIES];
        const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
        const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
        size_t recv_lens[SHAMIR_MAX_PARTIES];
        const uint32_t *blk_ptrs[SHAMIR_MAX_PARTIES + 1U];

        uint32_t *ov_blocks =
            (uint32_t *)calloc(k_t1 * b_op + 1U, sizeof(uint32_t));
        uint32_t *ov_tx_r1 =
            (uint32_t *)malloc((n * b_op + 1U) * sizeof(uint32_t));
        uint32_t *ov_rx_r1 =
            (uint32_t *)malloc((n * b_op + 1U) * sizeof(uint32_t));
        uint32_t *my_ov_v =
            (uint32_t *)malloc((b_op + 1U) * sizeof(uint32_t));
        uint32_t *ov_rx_r2 =
            (uint32_t *)malloc((n * b_op + 1U) * sizeof(uint32_t));
        uint32_t *ov_coeffs =
            (uint32_t *)malloc((k_t1 * b_op + 1U) * sizeof(uint32_t));
        uint32_t *om_part =
            (uint32_t *)malloc((omega_cnt + 1U) * sizeof(uint32_t));
        uint32_t *my_om_rx = NULL;
        uint32_t *my_om_clear = NULL;
        uint32_t *om_clear_rx =
            (uint32_t *)malloc((omega_cnt + 1U) * sizeof(uint32_t));
        size_t tot_r1_b = 0U;
        size_t max_r1_el = 0U;
        size_t max_r2_el = 0U;
        size_t k, idx;
        int rc = MPC_ABORT;

        if (!ov_blocks || !ov_tx_r1 || !ov_rx_r1 || !my_ov_v ||
            !ov_rx_r2 || !ov_coeffs || !om_part || !om_clear_rx) {
            goto batch_done;
        }

        for (idx = 0U; idx < batch_B; idx++) {
            uint32_t val = fq_add(ov_sh[idx], z_ov_t[idx]);
            ov_blocks[(idx % k_t1) * b_op + (idx / k_t1)] = val;
        }
        for (k = 0U; k < k_t1; k++) {
            blk_ptrs[k] = ov_blocks + k * b_op;
        }
        for (k = 0U; k < n; k++) {
            fq_vec_lincomb(ov_tx_r1 + k * b_op, &party->alpha_pow[k * n],
                           blk_ptrs, k_t1, b_op);
        }

        for (k = 0U; k < n; k++) {
            king_cnt[k] =
                (k < omega_cnt) ? ((omega_cnt - 1U - k) / n + 1U) : 0U;
            king_off[k] =
                (k == 0U) ? 0U : (king_off[k - 1U] + king_cnt[k - 1U]);
            r1_el[k] = b_op + king_cnt[k];
            r1_bytes[k] = pack_fq_23_bytes(r1_el[k]);
            tot_r1_b += r1_bytes[k];
            if (r1_el[k] > max_r1_el) {
                max_r1_el = r1_el[k];
            }
            r2_el[k] = b_op + king_cnt[k];
            r2_bytes[k] = pack_fq_23_bytes(r2_el[k]);
            if (r2_el[k] > max_r2_el) {
                max_r2_el = r2_el[k];
            }
        }

        mpc_scatter_by_king(om_part, king_off, omega_sh, omega_cnt, n);

        /* Round 1 of batched post-step 5. */
        {
            uint8_t *tx_wire = mpc_party_tx_buf(party, tot_r1_b + 1U);
            uint32_t *comb =
                (uint32_t *)malloc((max_r1_el + 1U) * sizeof(uint32_t));
            size_t off = 0U;
            if (!tx_wire || !comb) {
                free(comb);
                goto batch_done;
            }
            for (k = 0U; k < n; k++) {
                send_mask[k] = (k != me) ? 1U : 0U;
                recv_mask[k] = (k != me) ? 1U : 0U;
                send_bufs[k] = tx_wire + off;
                if (send_mask[k]) {
                    memcpy(comb, ov_tx_r1 + k * b_op,
                           b_op * sizeof(uint32_t));
                    if (king_cnt[k] > 0U) {
                        memcpy(comb + b_op, om_part + king_off[k],
                               king_cnt[k] * sizeof(uint32_t));
                    }
                    pack_fq_23(tx_wire + off, comb, r1_el[k]);
                }
                off += r1_bytes[k];
            }
            free(comb);
            if (mpc_round_exchange(party, send_mask, send_bufs, r1_bytes,
                                   recv_mask, recv_bufs,
                                   recv_lens) != MPC_OK) {
                goto batch_done;
            }
        }

        /* Reconstruct my compressed ov evaluations + my king omega slice.
         */
        {
            size_t my_kc = king_cnt[me];
            size_t my_r1_el = r1_el[me];
            size_t my_r1_b = r1_bytes[me];
            uint32_t *tmp =
                (uint32_t *)malloc((my_r1_el + 1U) * sizeof(uint32_t));
            const uint32_t *ptrs_ov[SHAMIR_MAX_PARTIES];

            if (tmp == NULL) {
                goto batch_done;
            }
            if (my_kc > 0U) {
                my_om_rx =
                    (uint32_t *)malloc(n * my_kc * sizeof(uint32_t));
                my_om_clear = (uint32_t *)malloc(my_kc * sizeof(uint32_t));
                if (!my_om_rx || !my_om_clear) {
                    free(tmp);
                    goto batch_done;
                }
                memcpy(my_om_rx + me * my_kc, om_part + king_off[me],
                       my_kc * sizeof(uint32_t));
            }
            memcpy(ov_rx_r1 + me * b_op, ov_tx_r1 + me * b_op,
                   b_op * sizeof(uint32_t));

            for (k = 0U; k < n; k++) {
                if (k != me) {
                    if (recv_bufs[k] == NULL || recv_lens[k] != my_r1_b ||
                        unpack_fq_23(tmp, recv_bufs[k], my_r1_el) != 0) {
                        free(tmp);
                        goto batch_done;
                    }
                    memcpy(ov_rx_r1 + k * b_op, tmp,
                           b_op * sizeof(uint32_t));
                    if (my_kc > 0U) {
                        memcpy(my_om_rx + k * my_kc, tmp + b_op,
                               my_kc * sizeof(uint32_t));
                    }
                }
                ptrs_ov[k] = ov_rx_r1 + k * b_op;
            }
            free(tmp);

            if (shamir_reconstruct_checked(my_ov_v, &party->parity_t,
                                           ptrs_ov, b_op) != 0) {
                goto batch_done;
            }
            if (my_kc > 0U) {
                const uint32_t *ptrs_om[SHAMIR_MAX_PARTIES];
                for (k = 0U; k < n; k++) {
                    ptrs_om[k] = my_om_rx + k * my_kc;
                }
                if (shamir_reconstruct_checked(my_om_clear,
                                               &party->parity_2t, ptrs_om,
                                               my_kc) != 0) {
                    goto batch_done;
                }
            }
        }

        /* Round 2 of batched post-step 5. */
        {
            size_t my_r2_el = r2_el[me];
            size_t my_r2_b = r2_bytes[me];
            size_t s_lens[SHAMIR_MAX_PARTIES];
            uint32_t *comb =
                (uint32_t *)malloc((my_r2_el + 1U) * sizeof(uint32_t));
            uint8_t *tx_wire = mpc_party_tx_buf(party, my_r2_b + 1U);
            if (!comb || !tx_wire) {
                free(comb);
                goto batch_done;
            }
            memcpy(comb, my_ov_v, b_op * sizeof(uint32_t));
            if (king_cnt[me] > 0U) {
                memcpy(comb + b_op, my_om_clear,
                       king_cnt[me] * sizeof(uint32_t));
            }
            pack_fq_23(tx_wire, comb, my_r2_el);
            free(comb);

            for (k = 0U; k < n; k++) {
                send_mask[k] = (k != me) ? 1U : 0U;
                recv_mask[k] = (k != me) ? 1U : 0U;
                send_bufs[k] = tx_wire;
                s_lens[k] = my_r2_b;
            }
            if (mpc_round_exchange(party, send_mask, send_bufs, s_lens,
                                   recv_mask, recv_bufs,
                                   recv_lens) != MPC_OK) {
                goto batch_done;
            }
        }

        /* Unpack Round 2 and finish ov + omega. */
        {
            uint32_t *tmp =
                (uint32_t *)malloc((max_r2_el + 1U) * sizeof(uint32_t));
            const uint32_t *ptrs_ov2[SHAMIR_MAX_PARTIES];
            if (tmp == NULL) {
                goto batch_done;
            }
            memcpy(ov_rx_r2 + me * b_op, my_ov_v, b_op * sizeof(uint32_t));
            if (king_cnt[me] > 0U) {
                memcpy(om_clear_rx + king_off[me], my_om_clear,
                       king_cnt[me] * sizeof(uint32_t));
            }
            for (k = 0U; k < n; k++) {
                if (k != me) {
                    if (recv_bufs[k] == NULL ||
                        recv_lens[k] != r2_bytes[k] ||
                        unpack_fq_23(tmp, recv_bufs[k], r2_el[k]) != 0) {
                        free(tmp);
                        goto batch_done;
                    }
                    memcpy(ov_rx_r2 + k * b_op, tmp,
                           b_op * sizeof(uint32_t));
                    if (king_cnt[k] > 0U) {
                        memcpy(om_clear_rx + king_off[k], tmp + b_op,
                               king_cnt[k] * sizeof(uint32_t));
                    }
                }
                ptrs_ov2[k] = ov_rx_r2 + k * b_op;
            }
            free(tmp);

            if (!shamir_check_consistent(&party->parity_t, ptrs_ov2,
                                         b_op)) {
                goto batch_done;
            }
            for (k = 0U; k < k_t1; k++) {
                fq_vec_lincomb(ov_coeffs + k * b_op,
                               &party->inv_vand_t1[k * k_t1], ptrs_ov2,
                               k_t1, b_op);
            }
            for (idx = 0U; idx < batch_B; idx++) {
                ov_out[idx] =
                    ov_coeffs[(idx % k_t1) * b_op + (idx / k_t1)];
                if (ov_out[idx] > 1U) {
                    goto batch_done;
                }
            }
            mpc_gather_by_king(omega_out, om_clear_rx, king_off, omega_cnt,
                               n);
        }
        rc = MPC_OK;

    batch_done:
        free(ov_blocks);
        free(ov_tx_r1);
        free(ov_rx_r1);
        free(my_ov_v);
        free(ov_rx_r2);
        free(ov_coeffs);
        free(om_part);
        free(my_om_rx);
        free(my_om_clear);
        free(om_clear_rx);
        return rc;
    }
}

static int prep_open_post_rerand(mpc_party_t *party, uint32_t *out,
                                 const uint32_t *shares,
                                 const uint32_t *zero_t_pool,
                                 size_t *zero_t_cursor, size_t count,
                                 int use_batched)
{
    const uint32_t *z_sl = zero_t_pool + *zero_t_cursor;
    *zero_t_cursor += count;
    if (use_batched) {
        return mpc_open_batch(party, out, shares, count, 1, z_sl);
    }
    return mpc_open_rerand(party, out, shares, z_sl, count);
}

int sieve_prep_batch_party_opts(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, sieve_online_mode_t online_mode, size_t d_w1,
    sieve_prep_open_mode_t open_mode,
    const sieve_prep_verify_opts_t *vopts,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out,
    const sieve_prep_fault_t *fault)
{
    const prep_tables_t *tbl;
    const uint32_t *P_poly;
    size_t n, t, me, extract;
    int use_batched;
    int is_b5 = 0;
    size_t d_w1_tag;
    size_t bw, bz, bd, bl;
    double p_c, p_y;
    size_t cw, cov, tot_mcand, cy, s_squares;
    size_t ntup_23, ntup_w, ntup_rk, ntup_xi;
    const int is_d44 = (SIEVE_DELTA == 44U) ? 1 : 0;

    size_t stg_dn[5];
    size_t stg_pr[5];
    size_t tot_dn_aligned = 0U;
    size_t tot_pr_aligned = 0U;
    size_t tot_mc1 = 0U;
    size_t kappa1, kappa2;
    size_t j_coins1, j_coins2, v_reps;

    size_t R_t_total, Z_t_total, Z_2t_total;
    size_t groups_pr, d_seed_pr, groups_dn, z_seed_n1;
    size_t b_rand_t, b_dbl, b_zero_t, b_zero_2t, b_zero_n1;
    int chk_2tz;
    size_t num_chk_cl;
    size_t off_gamma, off_rand_t, off_dbl_t, off_dbl_n1, off_king_m;
    size_t off_zero_t, off_zero_2t, off_zero_n1;
    size_t off_mu_tf, off_mu_tz, off_mu_2tz, r1_fq_elems;

    uint8_t *my_tag = NULL;
    uint32_t *rx_r1 = NULL;
    uint32_t *rand_t_all = NULL;
    uint32_t *zero_t_pool = NULL;
    uint32_t *zero_2t_pool = NULL;
    uint32_t *dn_o_pool = NULL;
    uint32_t *gamma_sh = NULL;

    /* Pointers sliced inside rand_t_all (not individually freed). */
    uint32_t *h_sh = NULL;
    uint32_t *rho_sh = NULL;
    uint32_t *th23_base = NULL;
    uint32_t *thw_base = NULL;
    uint32_t *thrk_base = NULL;
    uint32_t *thxi_base = NULL;
    uint32_t *chi_sh = NULL;
    uint32_t *chip_sh = NULL;
    uint32_t *slot_masks_sh = NULL;
    uint32_t *u_mask_sh = NULL;
    uint32_t *theta_sh = NULL;
    uint32_t *dn_r_pool = NULL;

    /* Pointers sliced inside zero_t_pool and zero_2t_pool. */
    uint32_t *zero_t_pi = NULL;
    uint32_t *zeta_tw_sh = NULL;
    uint32_t *zero_2t_rel = NULL;
    uint32_t *zero_2t_comp = NULL;
    uint32_t *zeta_dw_sh = NULL;

    /* Stage 1..5 working buffers. */
    uint32_t *h2_sh = NULL;
    uint32_t *h2_open = NULL;
    uint32_t *roots = NULL;
    uint32_t *inv_roots = NULL;
    uint32_t *raw_pairs = NULL;
    uint32_t *raw_t34 = NULL;
    uint32_t *M_all = NULL;
    uint8_t *zero_flag = NULL;
    uint32_t *d_cand_sh = NULL;
    uint32_t *r_cand_sh = NULL;
    uint32_t *F_sh = NULL;
    uint32_t *Fp_sh = NULL;
    uint32_t *T_mc_sh = NULL;
    uint32_t *N_mc_sh = NULL;
    uint32_t *F01_sh = NULL;
    uint32_t *F234_sh = NULL;
    uint32_t *b2_part = NULL;
    uint32_t *f_part[3] = {NULL, NULL, NULL};

    uint32_t *y_cand_word = NULL;
    uint8_t *y_cand_ok = NULL;
    uint32_t *y_wires = NULL;
    uint32_t *fm_cand = NULL;
    uint32_t *fp_cand = NULL;

    uint32_t *chi_prod_sh = NULL;
    uint32_t *slot_prods_sh = NULL; /* 257 * B * L: [p^V, p^T_{0..255}] */
    uint32_t *theta_u_raw = NULL;

    uint32_t *pow23 = NULL;
    uint32_t *poww = NULL;
    uint32_t *powrk = NULL;
    uint32_t *powxi = NULL;
    tuple_batch_state_t tstates[4];

    /* Post-phase buffers. */
    uint8_t *d_cand_open = NULL;
    size_t *kept_cw = NULL;
    size_t *kept_cov = NULL;
    uint32_t *y_kept_sh = NULL;
    uint32_t *w_sh = NULL;
    uint32_t *sw_sh = NULL;
    uint32_t *f_sh = NULL;
    uint32_t *eps_sh = NULL;
    uint32_t *vp_sh = NULL;
    uint32_t *s_hat = NULL;
    uint32_t *l0_3w = NULL;
    uint32_t *u_3w = NULL;
    uint32_t *wrap_sh = NULL;
    uint32_t *P_pref_sh = NULL;
    uint32_t *K_sh = NULL;
    uint32_t *p3_in = NULL;
    uint32_t *p3_open = NULL;
    uint32_t *G_grp_sh = NULL;
    uint32_t *rk_sh = NULL;
    uint32_t *l0_ov = NULL;
    uint32_t *p4_in = NULL;
    uint32_t *p4_open = NULL;
    uint32_t *w1_all_sh = NULL;
    uint32_t *ov_sh = NULL;
    uint32_t *ov_open = NULL;

    uint32_t *s_adj_hat = NULL;
    uint32_t *e_sh_all = NULL;
    uint32_t *e_hat_all = NULL;
    uint32_t *omega_sh = NULL;
    uint32_t *omega_open = NULL;

    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool1;
    mpc_verify_pool_t vpool2;
    mpc_transcript_t tr1;
    mpc_transcript_t tr2;
    size_t dn_cur = 0U;
    size_t zt_cur = 0U;
    size_t m_idx, stg;
    int rc = SIEVE_PREP_ABORT;
    SPROF_DECL(pt_prep);

    if (bundles_out != NULL && batch_B > 0U) {
        memset(bundles_out, 0, batch_B * sizeof(*bundles_out));
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            bundles_out[m_idx].consumed = 1;
        }
    }
    if (overflow_out != NULL && batch_B > 0U) {
        memset(overflow_out, 1, batch_B);
    }

    if (party == NULL || key == NULL || sid == NULL || bid == NULL ||
        batch_B == 0U || bundles_out == NULL) {
        return SIEVE_PREP_ABORT;
    }

    n = party->n;
    t = party->t;
    me = party->self_idx;
    if (n != key->n || t != key->t || me != key->party_idx || t == 0U ||
        memcmp(party->parties, key->parties, n) != 0) {
        return SIEVE_PREP_ABORT;
    }

    if (online_mode == SIEVE_MODE_ABORT) {
        if (2U * t + 1U > n || (d_w1 != t && d_w1 != 2U * t) ||
            d_w1 >= n) {
            return SIEVE_PREP_ABORT;
        }
        d_w1_tag = d_w1;
    } else if (online_mode == SIEVE_MODE_ROBUST_A3) {
        if (d_w1 == 0U) {
            d_w1 = 2U * t;
        }
        if (4U * t + 1U > n || d_w1 != 2U * t) {
            return SIEVE_PREP_ABORT;
        }
        d_w1_tag = d_w1 | 0x40000000U;
    } else if (online_mode == SIEVE_MODE_ROBUST_B5) {
        if (d_w1 == 0U) {
            d_w1 = t;
        }
        if (3U * t + 1U > n || d_w1 != t) {
            return SIEVE_PREP_ABORT;
        }
        is_b5 = 1;
        d_w1_tag = d_w1 | 0x80000000U;
    } else {
        return SIEVE_PREP_ABORT;
    }
    for (m_idx = 0U; m_idx < batch_B; m_idx++) {
        size_t m2;
        for (m2 = m_idx + 1U; m2 < batch_B; m2++) {
            if (bid[m_idx] == bid[m2]) {
                return SIEVE_PREP_ABORT;
            }
        }
    }

    tbl = get_prep_tables();
    P_poly = gate_get_threshold_poly((uint32_t)MLDSA_BETA);
    if (P_poly == NULL) {
        return SIEVE_PREP_ABORT;
    }

    memset(&pool, 0, sizeof(pool));
    memset(&vpool1, 0, sizeof(vpool1));
    memset(&vpool2, 0, sizeof(vpool2));
    memset(&tr1, 0, sizeof(tr1));
    memset(&tr2, 0, sizeof(tr2));

    use_batched = (open_mode == SIEVE_PREP_OPEN_BATCHED) ||
                  (open_mode == SIEVE_PREP_OPEN_AUTO && n > 3U);
    extract = n - t;

    bw = batch_B * SIEVE_W;
    bz = batch_B * SIEVE_Z;
    bd = batch_B * SIEVE_PREP_D;
    bl = batch_B * SIEVE_SLOTS;

    p_c = ((double)FQ_Q / (double)(1UL << 23)) *
          pow(1.0 - 1.0 / (double)FQ_Q, 23.0);
    p_y = pow(1.0 - 1.0 / (double)FQ_Q, (double)SIEVE_PREP_BY);
    cw = sieve_prep_pool_size(bw, p_c, SIEVE_PREP_POOL_U);
    cov = sieve_prep_pool_size(batch_B, p_c, SIEVE_PREP_POOL_U);
    tot_mcand = cw + cov;
    cy = sieve_prep_pool_size(bz, p_y, SIEVE_PREP_POOL_U);
    s_squares = tot_mcand * FQ_BITS + cy * (size_t)SIEVE_PREP_BY;

    ntup_23 = 3U * bw + 2U * batch_B;
    ntup_w = bw;
    ntup_rk = bd;
    ntup_xi = bl;

    /* Compute exact per-stage DN and private gate counts across
     * Stages 1..5. */
    {
        size_t cur_d[4] = {1U, 1U, 1U, 1U};
        size_t degs[4] = {PREP_LT_DEG, SIEVE_DELTA - 1U, SIEVE_SLOTS,
                          SIEVE_GATE_DEG};
        size_t cnts[4] = {ntup_23, ntup_w, ntup_rk, ntup_xi};
        size_t f;

        for (stg = 0U; stg < 5U; stg++) {
            stg_dn[stg] = 0U;
            stg_pr[stg] = 0U;
            for (f = 0U; f < 4U; f++) {
                int prd = 0;
                size_t d_p = 0U;
                size_t p_p = 0U;
                size_t nxt = cur_d[f];
                tuple_stage_geom(degs[f], cur_d[f], stg, &prd, &d_p, &p_p,
                                 &nxt);
                stg_dn[stg] += cnts[f] * d_p;
                stg_pr[stg] += cnts[f] * p_p;
                cur_d[f] = nxt;
            }
        }

        /* Stage 1: squares + 42 raw pairs + rank triples + 257*B*L slot
         * prods (+ B*Z theta * u_mask products in B5 mode). */
        stg_pr[0] += s_squares + tot_mcand * PREP_RAW_PAIRS_PER_CAND + bd +
                     (MLDSA_N + 1U) * bl + (is_b5 ? bz : 0U);
        /* Stage 2: 55 raw triples/quads */
        stg_pr[1] += tot_mcand * PREP_RAW_T34_PER_CAND;
        /* Stage 3: mask_cand Stage 3 + yplan Stage 3 */
        stg_dn[2] +=
            4U * tot_mcand + (is_d44 ? cw : 0U) + cy * tbl->yplan.s3_dn;
        stg_pr[2] += (!is_d44 ? cw : 0U) + 2U * tot_mcand +
                     (is_d44 ? 2U * cw : 0U) + cy * tbl->yplan.s3_pr;
        /* Stage 4: mask_cand Stage 4 + yplan Stage 4 */
        stg_dn[3] += (is_d44 ? cw : 0U) + cy * tbl->yplan.s4_dn;
        stg_pr[3] +=
            tot_mcand + (is_d44 ? cw : 0U) + cy * tbl->yplan.s4_pr;
        /* Stage 5: yplan Layer 4 */
        stg_pr[4] += 2U * cy;

        for (stg = 0U; stg < 5U; stg++) {
            tot_dn_aligned += align_up_n(stg_dn[stg], n);
            tot_pr_aligned += align_up_n(stg_pr[stg], n);
            tot_mc1 += stg_dn[stg] + stg_pr[stg];
        }
    }

    {
        size_t req_k1 = (vopts != NULL) ? vopts->kappa1 : 0U;
        size_t req_k2 = (vopts != NULL) ? vopts->kappa2 : 0U;
        size_t req_lvls = (vopts != NULL) ? vopts->target_levels : 0U;

        kappa1 = sieve_prep_choose_verify_kappa(tot_mc1, req_k1, req_lvls);
        kappa2 = sieve_prep_choose_verify_kappa(3U * SIEVE_PREP_D * bl,
                                                req_k2, req_lvls);
        if (kappa1 == 0U || kappa2 == 0U) {
            return SIEVE_PREP_ABORT;
        }
    }
    j_coins1 = mpc_verify_num_reductions(tot_mc1, kappa1) + 2U;
    j_coins2 =
        mpc_verify_num_reductions(3U * SIEVE_PREP_D * bl, kappa2) + 2U;
    v_reps = mpc_party_get_verify_reps(party);

    /* Round-1 dealing counts. */
    R_t_total = s_squares + cw + ntup_23 + ntup_w + ntup_rk + ntup_xi +
                2U * bd + PREP_SCALARS_PER_SLOT * bl + bz +
                (is_b5 ? batch_B : 0U) + tot_dn_aligned +
                4U * v_reps * (j_coins1 + 2U + j_coins2 + 2U);
    Z_t_total = batch_B * (6U * SIEVE_W + 3U * SIEVE_PREP_D + 4U) +
                (is_b5 ? (bz + batch_B * SIEVE_W1_PACKED_LEN) : 0U);
    Z_2t_total = (is_b5 ? 0U : bz) + PREP_SCALARS_PER_SLOT * bl +
                 ((d_w1 > t) ? (batch_B * SIEVE_W1_PACKED_LEN) : 0U);

    groups_pr = (tot_pr_aligned + n - 1U) / n;
    d_seed_pr = t * groups_pr;
    groups_dn = (tot_dn_aligned + n - 1U) / n;
    z_seed_n1 = t * groups_dn;

    b_rand_t = (R_t_total + extract - 1U) / extract;
    b_dbl = (d_seed_pr + extract - 1U) / extract;
    b_zero_t = (Z_t_total + extract - 1U) / extract;
    b_zero_2t = (Z_2t_total + extract - 1U) / extract;
    b_zero_n1 = (z_seed_n1 + extract - 1U) / extract;

    chk_2tz = (2U * t < n - 1U && b_zero_2t > 0U) ? 1 : 0;
    num_chk_cl = chk_2tz ? 3U : 2U;

    off_gamma = 0U;
    off_rand_t = off_gamma + 4U * v_reps;
    off_dbl_t = off_rand_t + b_rand_t;
    off_dbl_n1 = off_dbl_t + b_dbl;
    off_king_m = off_dbl_n1 + b_dbl;
    off_zero_t = off_king_m + 4U * v_reps;
    off_zero_2t = off_zero_t + b_zero_t;
    off_zero_n1 = off_zero_2t + b_zero_2t;
    off_mu_tf = off_zero_n1 + b_zero_n1;
    off_mu_tz = off_mu_tf + 4U * v_reps;
    off_mu_2tz = off_mu_tz + 4U * v_reps;
    r1_fq_elems = off_mu_2tz + (chk_2tz ? 4U * v_reps : 0U);

    /* Round 1: exchange admission tag + all combined dealings in 1 round.
     */
    SPROF_START(pt_prep);
    {
        size_t tag_len = 68U + n + 8U * batch_B;
        size_t fq_bytes = pack_fq_23_bytes(r1_fq_elems);
        size_t pkt_bytes = tag_len + fq_bytes;
        uint32_t *tx_r1 =
            (uint32_t *)malloc(n * r1_fq_elems * sizeof(uint32_t));
        uint8_t *tx_wire = mpc_party_tx_buf(party, n * pkt_bytes + 1U);
        const uint8_t *send_bufs[SHAMIR_MAX_PARTIES];
        size_t send_lens[SHAMIR_MAX_PARTIES];
        const uint8_t *recv_bufs[SHAMIR_MAX_PARTIES];
        size_t recv_lens[SHAMIR_MAX_PARTIES];
        size_t i, k;

        my_tag = (uint8_t *)malloc(tag_len);
        rx_r1 = (uint32_t *)malloc(n * r1_fq_elems * sizeof(uint32_t));
        if (!tx_r1 || !tx_wire || !my_tag || !rx_r1) {
            free(tx_r1);
            goto cleanup;
        }
        (void)build_admission_tag(my_tag, n, t, d_w1_tag, batch_B,
                                  party->parties, sid, bid);

        /* 1a. Sample & evaluate all degree-t free polynomials at once:
         *     4*v_reps (gamma) + b_rand_t + b_dbl + 4*v_reps (king_m) +
         *     4*v_reps (mu_tf). */
        {
            size_t tot_tf_gen =
                4U * v_reps + b_rand_t + b_dbl + 4U * v_reps + 4U * v_reps;
            uint32_t *cfs = (uint32_t *)malloc((t + 1U) * tot_tf_gen *
                                               sizeof(uint32_t));
            uint32_t *ev =
                (uint32_t *)malloc(n * tot_tf_gen * sizeof(uint32_t));
            const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES + 1U];
            if (!cfs || !ev) {
                free(cfs);
                free(ev);
                free(tx_r1);
                goto cleanup;
            }
            mpc_rng_fq_vec(&party->rng, cfs, (t + 1U) * tot_tf_gen);
            for (k = 0U; k <= t; k++) {
                c_ptrs[k] = cfs + k * tot_tf_gen;
            }
            for (i = 0U; i < n; i++) {
                const uint32_t *src_i = ev + i * tot_tf_gen;
                uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
                fq_vec_lincomb(ev + i * tot_tf_gen,
                               &party->alpha_pow[i * n], c_ptrs, t + 1U,
                               tot_tf_gen);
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

            /* 1b. Degree-(n - 1) half of double sharings matching cfs. */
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
                    goto cleanup;
                }
                mpc_rng_fq_vec(&party->rng, hi_ev + b_dbl,
                               (n - 1U) * b_dbl);
                for (i = 1U; i < n; i++) {
                    rest_ptrs[i - 1U] = hi_ev + i * b_dbl;
                }
                fq_vec_lincomb(hi_ev, &party->lambda_all[1], rest_ptrs,
                               n - 1U, b_dbl);
                fq_vec_sub(hi_ev, cfs + 4U * v_reps + b_rand_t, hi_ev,
                           b_dbl);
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

        /* 1c. Degree-t zero polynomials: b_zero_t + 4*v_reps (mu_tz). */
        {
            size_t tot_tz_gen = b_zero_t + 4U * v_reps;
            uint32_t *cfs =
                (uint32_t *)malloc(t * tot_tz_gen * sizeof(uint32_t));
            uint32_t *ev =
                (uint32_t *)malloc(n * tot_tz_gen * sizeof(uint32_t));
            const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES];
            if (!cfs || !ev) {
                free(cfs);
                free(ev);
                free(tx_r1);
                goto cleanup;
            }
            mpc_rng_fq_vec(&party->rng, cfs, t * tot_tz_gen);
            for (k = 0U; k < t; k++) {
                c_ptrs[k] = cfs + k * tot_tz_gen;
            }
            for (i = 0U; i < n; i++) {
                const uint32_t *src_i = ev + i * tot_tz_gen;
                uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
                fq_vec_lincomb(ev + i * tot_tz_gen,
                               &party->alpha_pow[i * n + 1U], c_ptrs, t,
                               tot_tz_gen);
                memcpy(dst_i + off_zero_t, src_i,
                       b_zero_t * sizeof(uint32_t));
                memcpy(dst_i + off_mu_tz, src_i + b_zero_t,
                       4U * v_reps * sizeof(uint32_t));
            }
            free(cfs);
            free(ev);
        }

        /* 1d. Degree-2t zero polynomials (+ mu_2tz if 2t < n - 1) and
         *     degree-(n - 1) zero seeds. */
        if (2U * t < n - 1U) {
            size_t tot_2t_gen = b_zero_2t + (chk_2tz ? 4U * v_reps : 0U);
            if (tot_2t_gen > 0U) {
                size_t deg2t = 2U * t;
                uint32_t *cfs = (uint32_t *)malloc(deg2t * tot_2t_gen *
                                                   sizeof(uint32_t));
                uint32_t *ev =
                    (uint32_t *)malloc(n * tot_2t_gen * sizeof(uint32_t));
                const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES];
                if (!cfs || !ev) {
                    free(cfs);
                    free(ev);
                    free(tx_r1);
                    goto cleanup;
                }
                mpc_rng_fq_vec(&party->rng, cfs, deg2t * tot_2t_gen);
                for (k = 0U; k < deg2t; k++) {
                    c_ptrs[k] = cfs + k * tot_2t_gen;
                }
                for (i = 0U; i < n; i++) {
                    const uint32_t *src_i = ev + i * tot_2t_gen;
                    uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
                    fq_vec_lincomb(ev + i * tot_2t_gen,
                                   &party->alpha_pow[i * n + 1U], c_ptrs,
                                   deg2t, tot_2t_gen);
                    memcpy(dst_i + off_zero_2t, src_i,
                           b_zero_2t * sizeof(uint32_t));
                    if (chk_2tz) {
                        memcpy(dst_i + off_mu_2tz, src_i + b_zero_2t,
                               4U * v_reps * sizeof(uint32_t));
                    }
                }
                free(cfs);
                free(ev);
            }
        }

        {
            /* When 2t == n - 1, b_zero_2t is also degree (n - 1) zero! */
            size_t tot_n1_z =
                b_zero_n1 + ((2U * t == n - 1U) ? b_zero_2t : 0U);
            if (tot_n1_z > 0U) {
                uint32_t *zv =
                    (uint32_t *)malloc(n * tot_n1_z * sizeof(uint32_t));
                uint32_t *zeros =
                    (uint32_t *)calloc(tot_n1_z, sizeof(uint32_t));
                const uint32_t *rest_ptrs[SHAMIR_MAX_PARTIES];
                uint32_t inv_l0 = party->inv_lambda_all0;
                const uint32_t *row0_ptr;
                if (!zv || !zeros) {
                    free(zv);
                    free(zeros);
                    free(tx_r1);
                    goto cleanup;
                }
                mpc_rng_fq_vec(&party->rng, zv + tot_n1_z,
                               (n - 1U) * tot_n1_z);
                for (i = 1U; i < n; i++) {
                    rest_ptrs[i - 1U] = zv + i * tot_n1_z;
                }
                fq_vec_lincomb(zv, &party->lambda_all[1], rest_ptrs,
                               n - 1U, tot_n1_z);
                fq_vec_sub(zv, zeros, zv, tot_n1_z);
                row0_ptr = zv;
                fq_vec_lincomb(zv, &inv_l0, &row0_ptr, 1U, tot_n1_z);
                for (i = 0U; i < n; i++) {
                    const uint32_t *src_i = zv + i * tot_n1_z;
                    uint32_t *dst_i = tx_r1 + i * r1_fq_elems;
                    if (b_zero_n1 > 0U) {
                        memcpy(dst_i + off_zero_n1, src_i,
                               b_zero_n1 * sizeof(uint32_t));
                    }
                    if (2U * t == n - 1U && b_zero_2t > 0U) {
                        memcpy(dst_i + off_zero_2t, src_i + b_zero_n1,
                               b_zero_2t * sizeof(uint32_t));
                    }
                }
                free(zv);
                free(zeros);
            }
        }

        if (fault != NULL && fault->kind == SIEVE_PREP_FAULT_DEAL_DEGREE &&
            me == fault->target_party && fault->delta != 0U) {
            size_t peer_idx = (me + 1U) % n;
            size_t f_off = off_rand_t + (fault->gate_index % b_rand_t);
            tx_r1[peer_idx * r1_fq_elems + f_off] =
                fq_add(tx_r1[peer_idx * r1_fq_elems + f_off],
                       fault->delta % FQ_Q);
        }

        /* Pack tag + Round-1 shares per peer and exchange Round 1. */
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
            goto cleanup;
        }

        memcpy(rx_r1 + me * r1_fq_elems, tx_r1 + me * r1_fq_elems,
               r1_fq_elems * sizeof(uint32_t));
        free(tx_r1);

        /* Verify admission tag equality and unpack Round-1 dealings. */
        for (i = 0U; i < n; i++) {
            if (i != me) {
                if (recv_bufs[i] == NULL || recv_lens[i] != pkt_bytes ||
                    memcmp(recv_bufs[i], my_tag, tag_len) != 0 ||
                    unpack_fq_23(rx_r1 + i * r1_fq_elems,
                                 recv_bufs[i] + tag_len,
                                 r1_fq_elems) != 0) {
                    goto cleanup;
                }
            }
        }
    }

    SPROF_ACC(SPROF_PREP_DEAL_GEN, pt_prep);

    /* Vandermonde extraction + coordinator seed expansion from rx_r1. */
    {
        size_t i, a, rep;

        gamma_sh = (uint32_t *)calloc(4U * v_reps, sizeof(uint32_t));
        vpool1.king_masks =
            (fq4_t *)calloc(v_reps * SHAMIR_MAX_PARTIES, sizeof(fq4_t));
        if (!gamma_sh || !vpool1.king_masks) {
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            const uint32_t *ri = rx_r1 + i * r1_fq_elems;
            for (a = 0U; a < 4U * v_reps; a++) {
                gamma_sh[a] = fq_add(gamma_sh[a], ri[off_gamma + a]);
            }
            for (rep = 0U; rep < v_reps; rep++) {
                fq4_t *km =
                    &vpool1.king_masks[rep * SHAMIR_MAX_PARTIES + i];
                km->c[0] = ri[off_king_m + 4U * rep + 0U];
                km->c[1] = ri[off_king_m + 4U * rep + 1U];
                km->c[2] = ri[off_king_m + 4U * rep + 2U];
                km->c[3] = ri[off_king_m + 4U * rep + 3U];
            }
        }
        vpool1.has_king_masks = 1;

        /* Extract rand_t_all. */
        rand_t_all =
            (uint32_t *)malloc(extract * b_rand_t * sizeof(uint32_t));
        if (rand_t_all == NULL) {
            goto cleanup;
        }
        {
            const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
            for (i = 0U; i < n; i++) {
                ptrs[i] = rx_r1 + i * r1_fq_elems + off_rand_t;
            }
            for (a = 0U; a < extract; a++) {
                fq_vec_lincomb(rand_t_all + a * b_rand_t,
                               &party->extract_V[a * n], ptrs, n,
                               b_rand_t);
            }
        }

        /* Slice rand_t_all. */
        {
            size_t r_cur = 0U;
            h_sh = rand_t_all + r_cur;
            r_cur += s_squares;
            rho_sh = rand_t_all + r_cur;
            r_cur += cw;
            th23_base = rand_t_all + r_cur;
            r_cur += ntup_23;
            thw_base = rand_t_all + r_cur;
            r_cur += ntup_w;
            thrk_base = rand_t_all + r_cur;
            r_cur += ntup_rk;
            thxi_base = rand_t_all + r_cur;
            r_cur += ntup_xi;
            chi_sh = rand_t_all + r_cur;
            r_cur += bd;
            chip_sh = rand_t_all + r_cur;
            r_cur += bd;
            slot_masks_sh = rand_t_all + r_cur;
            r_cur += PREP_SCALARS_PER_SLOT * bl;
            u_mask_sh = rand_t_all + r_cur;
            r_cur += bz;
            if (is_b5) {
                theta_sh = rand_t_all + r_cur;
                r_cur += batch_B;
            }
            dn_r_pool = rand_t_all + r_cur;
            r_cur += tot_dn_aligned;

            vpool1.coin_shares =
                (fq4_t *)malloc(v_reps * j_coins1 * sizeof(fq4_t));
            vpool1.mask_a0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
            vpool1.mask_b0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
            vpool2.coin_shares =
                (fq4_t *)malloc(v_reps * j_coins2 * sizeof(fq4_t));
            vpool2.mask_a0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
            vpool2.mask_b0 = (fq4_t *)malloc(v_reps * sizeof(fq4_t));
            if (!vpool1.coin_shares || !vpool1.mask_a0 ||
                !vpool1.mask_b0 || !vpool2.coin_shares ||
                !vpool2.mask_a0 || !vpool2.mask_b0) {
                goto cleanup;
            }
            vpool1.num_reps = v_reps;
            vpool1.coins_per_rep = j_coins1;
            vpool2.num_reps = v_reps;
            vpool2.coins_per_rep = j_coins2;
            for (rep = 0U; rep < v_reps; rep++) {
                for (a = 0U; a < j_coins1; a++) {
                    for (i = 0U; i < 4U; i++) {
                        vpool1.coin_shares[a * v_reps + rep].c[i] =
                            rand_t_all[r_cur++];
                    }
                }
                for (i = 0U; i < 4U; i++) {
                    vpool1.mask_a0[rep].c[i] = rand_t_all[r_cur++];
                }
                for (i = 0U; i < 4U; i++) {
                    vpool1.mask_b0[rep].c[i] = rand_t_all[r_cur++];
                }
            }
            for (rep = 0U; rep < v_reps; rep++) {
                for (a = 0U; a < j_coins2; a++) {
                    for (i = 0U; i < 4U; i++) {
                        vpool2.coin_shares[a * v_reps + rep].c[i] =
                            rand_t_all[r_cur++];
                    }
                }
                for (i = 0U; i < 4U; i++) {
                    vpool2.mask_a0[rep].c[i] = rand_t_all[r_cur++];
                }
                for (i = 0U; i < 4U; i++) {
                    vpool2.mask_b0[rep].c[i] = rand_t_all[r_cur++];
                }
            }
        }

        /* Extract and expand double sharings into `pool`. */
        {
            uint32_t *ext_r = (uint32_t *)malloc((extract * b_dbl + 1U) *
                                                 sizeof(uint32_t));
            uint32_t *ext_R = (uint32_t *)malloc((extract * b_dbl + 1U) *
                                                 sizeof(uint32_t));
            uint32_t *exp_r = (uint32_t *)malloc((n * groups_pr + 1U) *
                                                 sizeof(uint32_t));
            uint32_t *exp_R = (uint32_t *)malloc((n * groups_pr + 1U) *
                                                 sizeof(uint32_t));
            const uint32_t *pr_t[SHAMIR_MAX_PARTIES];
            const uint32_t *pr_hi[SHAMIR_MAX_PARTIES];
            const uint32_t *sr_p[SHAMIR_MAX_PARTIES];
            const uint32_t *sR_p[SHAMIR_MAX_PARTIES];

            pool.r_t =
                (uint32_t *)malloc(tot_pr_aligned * sizeof(uint32_t));
            pool.R_n1 =
                (uint32_t *)malloc(tot_pr_aligned * sizeof(uint32_t));
            if (!ext_r || !ext_R || !exp_r || !exp_R || !pool.r_t ||
                !pool.R_n1) {
                free(ext_r);
                free(ext_R);
                free(exp_r);
                free(exp_R);
                goto cleanup;
            }
            for (i = 0U; i < n; i++) {
                pr_t[i] = rx_r1 + i * r1_fq_elems + off_dbl_t;
                pr_hi[i] = rx_r1 + i * r1_fq_elems + off_dbl_n1;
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
                fq_vec_lincomb(exp_r + i * groups_pr,
                               &party->expand_C[i * t], sr_p, t,
                               groups_pr);
                fq_vec_lincomb(exp_R + i * groups_pr,
                               &party->expand_C[i * t], sR_p, t,
                               groups_pr);
            }
            {
                size_t exp_off[SHAMIR_MAX_PARTIES];
                for (i = 0U; i < n; i++) {
                    exp_off[i] = i * groups_pr;
                }
                mpc_gather_by_king(pool.r_t, exp_r, exp_off,
                                   tot_pr_aligned, n);
                mpc_gather_by_king(pool.R_n1, exp_R, exp_off,
                                   tot_pr_aligned, n);
            }
            pool.capacity = tot_pr_aligned;
            pool.cursor = 0U;
            free(ext_r);
            free(ext_R);
            free(exp_r);
            free(exp_R);
        }

        /* Extract zero_t_pool and zero_2t_pool. */
        zero_t_pool = (uint32_t *)malloc((extract * b_zero_t + 1U) *
                                         sizeof(uint32_t));
        zero_2t_pool = (uint32_t *)malloc((extract * b_zero_2t + 1U) *
                                          sizeof(uint32_t));
        if (!zero_t_pool || !zero_2t_pool) {
            goto cleanup;
        }
        {
            const uint32_t *pt_z[SHAMIR_MAX_PARTIES];
            const uint32_t *p2t_z[SHAMIR_MAX_PARTIES];
            for (i = 0U; i < n; i++) {
                pt_z[i] = rx_r1 + i * r1_fq_elems + off_zero_t;
                p2t_z[i] = rx_r1 + i * r1_fq_elems + off_zero_2t;
            }
            for (a = 0U; a < extract; a++) {
                fq_vec_lincomb(zero_t_pool + a * b_zero_t,
                               &party->extract_V[a * n], pt_z, n,
                               b_zero_t);
                fq_vec_lincomb(zero_2t_pool + a * b_zero_2t,
                               &party->extract_V[a * n], p2t_z, n,
                               b_zero_2t);
            }
        }
        if (is_b5) {
            size_t zt_base =
                batch_B * (6U * SIEVE_W + 3U * SIEVE_PREP_D + 4U);
            zero_t_pi = zero_t_pool + zt_base;
            zeta_tw_sh = zero_t_pi + bz;
            zero_2t_rel = NULL;
            zero_2t_comp = zero_2t_pool;
        } else {
            zero_2t_rel = zero_2t_pool;
            zero_2t_comp = zero_2t_pool + bz;
            if (d_w1 > t) {
                zeta_dw_sh = zero_2t_comp + PREP_SCALARS_PER_SLOT * bl;
            }
        }

        /* Extract and expand degree-(n - 1) zero seeds into dn_o_pool. */
        dn_o_pool =
            (uint32_t *)calloc(tot_dn_aligned + 1U, sizeof(uint32_t));
        if (dn_o_pool == NULL) {
            goto cleanup;
        }
        if (tot_dn_aligned > 0U) {
            uint32_t *ext_o = (uint32_t *)malloc(
                (extract * b_zero_n1 + 1U) * sizeof(uint32_t));
            uint32_t *exp_o = (uint32_t *)malloc((n * groups_dn + 1U) *
                                                 sizeof(uint32_t));
            const uint32_t *pn1_z[SHAMIR_MAX_PARTIES];
            const uint32_t *so_p[SHAMIR_MAX_PARTIES];
            if (!ext_o || !exp_o) {
                free(ext_o);
                free(exp_o);
                goto cleanup;
            }
            for (i = 0U; i < n; i++) {
                pn1_z[i] = rx_r1 + i * r1_fq_elems + off_zero_n1;
            }
            for (a = 0U; a < extract; a++) {
                fq_vec_lincomb(ext_o + a * b_zero_n1,
                               &party->extract_V[a * n], pn1_z, n,
                               b_zero_n1);
            }
            for (a = 0U; a < t; a++) {
                so_p[a] = ext_o + a * groups_dn;
            }
            for (i = 0U; i < n; i++) {
                fq_vec_lincomb(exp_o + i * groups_dn,
                               &party->expand_C[i * t], so_p, t,
                               groups_dn);
            }
            {
                size_t exp_off[SHAMIR_MAX_PARTIES];
                for (i = 0U; i < n; i++) {
                    exp_off[i] = i * groups_dn;
                }
                mpc_gather_by_king(dn_o_pool, exp_o, exp_off,
                                   tot_dn_aligned, n);
            }
            free(ext_o);
            free(exp_o);
        }
    }

    /* Initialize transcript tr1 and power-tuple arrays. */
    if (mpc_transcript_init_tiled(&tr1, n, tot_mc1, tot_mc1, kappa1) !=
        MPC_OK) {
        goto cleanup;
    }

    pow23 = (uint32_t *)malloc(ntup_23 * PREP_LT_DEG * sizeof(uint32_t));
    poww =
        (uint32_t *)malloc(ntup_w * (SIEVE_DELTA - 1U) * sizeof(uint32_t));
    powrk = (uint32_t *)malloc(ntup_rk * SIEVE_SLOTS * sizeof(uint32_t));
    powxi =
        (uint32_t *)malloc(ntup_xi * SIEVE_GATE_DEG * sizeof(uint32_t));
    chi_prod_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
    slot_prods_sh =
        (uint32_t *)malloc((MLDSA_N + 1U) * bl * sizeof(uint32_t));
    if (is_b5) {
        theta_u_raw = (uint32_t *)malloc(bz * sizeof(uint32_t));
    }
    if (!pow23 || !poww || !powrk || !powxi || !chi_prod_sh ||
        !slot_prods_sh || (is_b5 && !theta_u_raw)) {
        goto cleanup;
    }

    {
        size_t idx;
        for (idx = 0U; idx < ntup_23; idx++) {
            pow23[idx * PREP_LT_DEG] = th23_base[idx];
        }
        for (idx = 0U; idx < ntup_w; idx++) {
            poww[idx * (SIEVE_DELTA - 1U)] = thw_base[idx];
        }
        for (idx = 0U; idx < ntup_rk; idx++) {
            powrk[idx * SIEVE_SLOTS] = thrk_base[idx];
        }
        for (idx = 0U; idx < ntup_xi; idx++) {
            powxi[idx * SIEVE_GATE_DEG] = thxi_base[idx];
        }
    }
    tstates[0].pows = pow23;
    tstates[0].num_tuples = ntup_23;
    tstates[0].deg = PREP_LT_DEG;
    tstates[0].cur_max = 1U;
    tstates[1].pows = poww;
    tstates[1].num_tuples = ntup_w;
    tstates[1].deg = SIEVE_DELTA - 1U;
    tstates[1].cur_max = 1U;
    tstates[2].pows = powrk;
    tstates[2].num_tuples = ntup_rk;
    tstates[2].deg = SIEVE_SLOTS;
    tstates[2].cur_max = 1U;
    tstates[3].pows = powxi;
    tstates[3].num_tuples = ntup_xi;
    tstates[3].deg = SIEVE_GATE_DEG;
    tstates[3].cur_max = 1U;

    /* Allocate Stage 1 & 2 mask-candidate arrays. */
    h2_sh = (uint32_t *)malloc(s_squares * sizeof(uint32_t));
    h2_open = (uint32_t *)malloc(s_squares * sizeof(uint32_t));
    roots = (uint32_t *)malloc(s_squares * sizeof(uint32_t));
    inv_roots = (uint32_t *)malloc(s_squares * sizeof(uint32_t));
    raw_pairs = (uint32_t *)malloc(tot_mcand * PREP_RAW_PAIRS_PER_CAND *
                                   sizeof(uint32_t));
    raw_t34 = (uint32_t *)malloc(tot_mcand * PREP_RAW_T34_PER_CAND *
                                 sizeof(uint32_t));
    if (!h2_sh || !h2_open || !roots || !inv_roots || !raw_pairs ||
        !raw_t34) {
        goto cleanup;
    }

    SPROF_ACC(SPROF_PREP_DEAL_EXTRACT, pt_prep);

    /* Rounds 2-3 (Stage 1): muls coalesced with gamma coin + c_cl check.
     */
    {
#ifdef SIEVE_PROFILE
        uint64_t deg_before = g_sieve_prof_cycles[SPROF_PREP_DEGCHECK];
#endif
        size_t d_cnt = stg_dn[0];
        size_t p_cnt = stg_pr[0];
        const uint32_t *r_sl = dn_r_pool + dn_cur;
        const uint32_t *o_sl = dn_o_pool + dn_cur;
        uint32_t *dx = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dy = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dz = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *de = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *px = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *py = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *c_r1_tx =
            (uint32_t *)malloc(n * 4U * v_reps * sizeof(uint32_t));
        uint32_t *c_r1_rx =
            (uint32_t *)malloc(n * 4U * v_reps * sizeof(uint32_t));
        size_t r2_el = 4U * num_chk_cl * v_reps;
        uint32_t *c_r2_tx =
            (uint32_t *)malloc(n * r2_el * sizeof(uint32_t));
        uint32_t *c_r2_rx =
            (uint32_t *)malloc(n * r2_el * sizeof(uint32_t));
        stage1_deg_ctx_t deg_ctx;
        prep_coalesce_io_t cio;
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        size_t np_cand = tot_mcand * PREP_RAW_PAIRS_PER_CAND;
        size_t s_slot_pr = (MLDSA_N + 1U) * bl;
        size_t idx, f;
        int s1_ok = 0;

        if (dx && dy && dz && de && px && py && pz && c_r1_tx && c_r1_rx &&
            c_r2_tx && c_r2_rx) {
            /* 1. Squares */
            memcpy(px + p_pos, h_sh, s_squares * sizeof(uint32_t));
            memcpy(py + p_pos, h_sh, s_squares * sizeof(uint32_t));
            p_pos += s_squares;

            /* 2. Raw pairs of mask candidates */
            mask_cand_stage1_pairs_prep(px + p_pos, py + p_pos, h_sh,
                                        tot_mcand);
            p_pos += np_cand;

            /* 3. Rank triples chi * chip */
            memcpy(px + p_pos, chi_sh, bd * sizeof(uint32_t));
            memcpy(py + p_pos, chip_sh, bd * sizeof(uint32_t));
            p_pos += bd;

            /* 4. Mode V slot mask products: x_eps * mu_V, x_eps * mu_T */
            for (idx = 0U; idx < bl; idx++) {
                const uint32_t *sm =
                    slot_masks_sh + idx * PREP_SCALARS_PER_SLOT;
                uint32_t x_e = sm[0];
                size_t k_i;
                for (k_i = 0U; k_i < MLDSA_N + 1U; k_i++) {
                    px[p_pos + idx * (MLDSA_N + 1U) + k_i] = x_e;
                    py[p_pos + idx * (MLDSA_N + 1U) + k_i] = sm[1U + k_i];
                }
            }
            p_pos += s_slot_pr;

            /* 4b. Mode B5 release mask products: theta_m * u_mask_{m,v} */
            if (is_b5) {
                size_t m_i, v_i;
                for (m_i = 0U; m_i < batch_B; m_i++) {
                    uint32_t th_m = theta_sh[m_i];
                    const uint32_t *um_m = u_mask_sh + m_i * SIEVE_Z;
                    uint32_t *px_m = px + p_pos + m_i * SIEVE_Z;
                    uint32_t *py_m = py + p_pos + m_i * SIEVE_Z;
                    for (v_i = 0U; v_i < SIEVE_Z; v_i++) {
                        px_m[v_i] = th_m;
                        py_m[v_i] = um_m[v_i];
                    }
                }
                p_pos += bz;
            }

            /* 5. Power tuples Stage 1 */
            for (f = 0U; f < 4U; f++) {
                tuple_stage_fill(&tstates[f], 0U, dx, dy, r_sl + d_pos,
                                 &d_pos, px, py, &p_pos);
            }

            for (idx = 0U; idx < n; idx++) {
                memcpy(c_r1_tx + idx * 4U * v_reps, gamma_sh,
                       4U * v_reps * sizeof(uint32_t));
            }
            deg_ctx.rx_r1 = rx_r1;
            deg_ctx.r1_stride = r1_fq_elems;
            deg_ctx.v_reps = v_reps;
            deg_ctx.off_rand_t = off_rand_t;
            deg_ctx.b_tf = b_rand_t + b_dbl;
            deg_ctx.off_zero_t = off_zero_t;
            deg_ctx.b_zero_t = b_zero_t;
            deg_ctx.off_zero_2t = off_zero_2t;
            deg_ctx.b_zero_2t = b_zero_2t;
            deg_ctx.off_mu_tf = off_mu_tf;
            deg_ctx.off_mu_tz = off_mu_tz;
            deg_ctx.off_mu_2tz = off_mu_2tz;
            deg_ctx.chk_2tz = chk_2tz;
            deg_ctx.num_chk_cl = num_chk_cl;

            cio.r1_elems = 4U * v_reps;
            cio.r1_tx = c_r1_tx;
            cio.r1_rx = c_r1_rx;
            cio.mid_fn = stage1_degcheck_mid;
            cio.ctx = &deg_ctx;
            cio.r2_elems = r2_el;
            cio.r2_tx = c_r2_tx;
            cio.r2_rx = c_r2_rx;

            party->last_degcheck_fail_mask = 0ULL;
            if (prep_exec_mul_stage_ex(party, dz, de, dx, dy, r_sl, o_sl,
                                       d_cnt, pz, px, py, &pool, p_cnt,
                                       &tr1, &cio) == MPC_OK) {
                uint64_t deg_fail = 0ULL;
                size_t rep;

                for (rep = 0U; rep < v_reps; rep++) {
                    const uint32_t *ptrs_c0[SHAMIR_MAX_PARTIES];
                    const uint32_t *ptrs_c1[SHAMIR_MAX_PARTIES];
                    uint32_t z_chk[4];
                    int rep_ok = 1;

                    for (idx = 0U; idx < n; idx++) {
                        ptrs_c0[idx] = c_r2_rx + idx * r2_el + 4U * rep;
                        ptrs_c1[idx] =
                            c_r2_rx + idx * r2_el + 4U * (v_reps + rep);
                    }
                    if (!shamir_check_consistent(&party->parity_t, ptrs_c0,
                                                 4U) ||
                        shamir_reconstruct_checked(z_chk, &party->parity_t,
                                                   ptrs_c1, 4U) != 0 ||
                        (z_chk[0] | z_chk[1] | z_chk[2] | z_chk[3]) !=
                            0U) {
                        rep_ok = 0;
                    }
                    if (chk_2tz) {
                        const uint32_t *ptrs_c2[SHAMIR_MAX_PARTIES];
                        for (idx = 0U; idx < n; idx++) {
                            ptrs_c2[idx] = c_r2_rx + idx * r2_el +
                                           4U * (2U * v_reps + rep);
                        }
                        if (shamir_reconstruct_checked(z_chk,
                                                       &party->parity_2t,
                                                       ptrs_c2, 4U) != 0 ||
                            (z_chk[0] | z_chk[1] | z_chk[2] | z_chk[3]) !=
                                0U) {
                            rep_ok = 0;
                        }
                    }
                    if (!rep_ok) {
                        size_t bit = (rep < 63U) ? rep : 63U;
                        deg_fail |= (1ULL << bit);
                    }
                }
                party->last_degcheck_fail_mask = deg_fail;
                if (deg_fail == 0ULL) {
                    d_pos = 0U;
                    p_pos = 0U;
                    memcpy(h2_sh, pz + p_pos,
                           s_squares * sizeof(uint32_t));
                    p_pos += s_squares;
                    memcpy(raw_pairs, pz + p_pos,
                           np_cand * sizeof(uint32_t));
                    p_pos += np_cand;
                    memcpy(chi_prod_sh, pz + p_pos, bd * sizeof(uint32_t));
                    p_pos += bd;
                    memcpy(slot_prods_sh, pz + p_pos,
                           s_slot_pr * sizeof(uint32_t));
                    p_pos += s_slot_pr;
                    if (is_b5) {
                        memcpy(theta_u_raw, pz + p_pos,
                               bz * sizeof(uint32_t));
                        p_pos += bz;
                    }
                    for (f = 0U; f < 4U; f++) {
                        tuple_stage_finish(&tstates[f], 0U, r_sl + d_pos,
                                           dz, de, &d_pos, pz, &p_pos);
                    }
                    s1_ok = 1;
                }
            }
        }
        dn_cur += align_up_n(d_cnt, n);
        pool.cursor = align_up_n(pool.cursor, n);

        free(dx);
        free(dy);
        free(dz);
        free(de);
        free(px);
        free(py);
        free(pz);
        free(c_r1_tx);
        free(c_r1_rx);
        free(c_r2_tx);
        free(c_r2_rx);
        free(rx_r1);
        rx_r1 = NULL;
        free(my_tag);
        my_tag = NULL;
        if (!s1_ok) {
            goto cleanup;
        }
#ifdef SIEVE_PROFILE
        {
            uint64_t _now = sieve_prof_cpu_tsc();
            uint64_t _dt = _now - pt_prep;
            uint64_t _deg_dt =
                g_sieve_prof_cycles[SPROF_PREP_DEGCHECK] - deg_before;
            pt_prep = _now;
            if (_dt > _deg_dt) {
                g_sieve_prof_cycles[SPROF_PREP_STG1_MUL] +=
                    (_dt - _deg_dt);
            }
        }
#endif
    }

    /* Rounds 4-5 (Stage 2): muls coalesced with 2-round batched square
     * open. */
    {
        size_t d_cnt = stg_dn[1];
        size_t p_cnt = stg_pr[1];
        const uint32_t *r_sl = dn_r_pool + dn_cur;
        const uint32_t *o_sl = dn_o_pool + dn_cur;
        size_t k_t1 = t + 1U;
        size_t b_sq = (s_squares + k_t1 - 1U) / k_t1;
        uint32_t *dx = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dy = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dz = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *de = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *px = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *py = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *sq_blocks =
            (uint32_t *)calloc(k_t1 * b_sq + 1U, sizeof(uint32_t));
        uint32_t *sq_r1_tx =
            (uint32_t *)malloc((n * b_sq + 1U) * sizeof(uint32_t));
        uint32_t *sq_r1_rx =
            (uint32_t *)malloc((n * b_sq + 1U) * sizeof(uint32_t));
        uint32_t *sq_r2_tx =
            (uint32_t *)malloc((n * b_sq + 1U) * sizeof(uint32_t));
        uint32_t *sq_r2_rx =
            (uint32_t *)malloc((n * b_sq + 1U) * sizeof(uint32_t));
        uint32_t *sq_coeffs =
            (uint32_t *)malloc((k_t1 * b_sq + 1U) * sizeof(uint32_t));
        const uint32_t *blk_ptrs[SHAMIR_MAX_PARTIES + 1U];
        prep_coalesce_io_t cio2;
        size_t nt_cand = tot_mcand * PREP_RAW_T34_PER_CAND;
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        size_t idx, f;
        int s2_ok = 0;

        if (dx && dy && dz && de && px && py && pz && sq_blocks &&
            sq_r1_tx && sq_r1_rx && sq_r2_tx && sq_r2_rx && sq_coeffs) {
            mask_cand_stage2_t34_prep(px + p_pos, py + p_pos, h_sh,
                                      raw_pairs, tot_mcand);
            p_pos += nt_cand;
            for (f = 0U; f < 4U; f++) {
                tuple_stage_fill(&tstates[f], 1U, dx, dy, r_sl + d_pos,
                                 &d_pos, px, py, &p_pos);
            }

            {
                size_t sq_off[SHAMIR_MAX_PARTIES];
                for (idx = 0U; idx < k_t1; idx++) {
                    sq_off[idx] = idx * b_sq;
                    blk_ptrs[idx] = sq_blocks + idx * b_sq;
                }
                mpc_scatter_by_king(sq_blocks, sq_off, h2_sh, s_squares,
                                    k_t1);
            }
            for (idx = 0U; idx < n; idx++) {
                fq_vec_lincomb(sq_r1_tx + idx * b_sq,
                               &party->alpha_pow[idx * n], blk_ptrs, k_t1,
                               b_sq);
            }

            cio2.r1_elems = b_sq;
            cio2.r1_tx = sq_r1_tx;
            cio2.r1_rx = sq_r1_rx;
            cio2.mid_fn = stage2_sq_mid;
            cio2.ctx = NULL;
            cio2.r2_elems = b_sq;
            cio2.r2_tx = sq_r2_tx;
            cio2.r2_rx = sq_r2_rx;

            if (prep_exec_mul_stage_ex(party, dz, de, dx, dy, r_sl, o_sl,
                                       d_cnt, pz, px, py, &pool, p_cnt,
                                       &tr1, &cio2) == MPC_OK) {
                const uint32_t *rx_ptrs[SHAMIR_MAX_PARTIES];
                for (idx = 0U; idx < n; idx++) {
                    rx_ptrs[idx] = sq_r2_rx + idx * b_sq;
                }
                if (shamir_check_consistent(&party->parity_t, rx_ptrs,
                                            b_sq)) {
                    for (idx = 0U; idx < k_t1; idx++) {
                        fq_vec_lincomb(sq_coeffs + idx * b_sq,
                                       &party->inv_vand_t1[idx * k_t1],
                                       rx_ptrs, k_t1, b_sq);
                    }
                    {
                        size_t sq_off[SHAMIR_MAX_PARTIES];
                        for (idx = 0U; idx < k_t1; idx++) {
                            sq_off[idx] = idx * b_sq;
                        }
                        mpc_gather_by_king(h2_open, sq_coeffs, sq_off,
                                           s_squares, k_t1);
                    }
                    d_pos = 0U;
                    p_pos = 0U;
                    memcpy(raw_t34, pz + p_pos,
                           nt_cand * sizeof(uint32_t));
                    p_pos += nt_cand;
                    for (f = 0U; f < 4U; f++) {
                        tuple_stage_finish(&tstates[f], 1U, r_sl + d_pos,
                                           dz, de, &d_pos, pz, &p_pos);
                    }
                    s2_ok = 1;
                }
            }
        }
        dn_cur += align_up_n(d_cnt, n);
        pool.cursor = align_up_n(pool.cursor, n);

        free(dx);
        free(dy);
        free(dz);
        free(de);
        free(px);
        free(py);
        free(pz);
        free(sq_blocks);
        free(sq_r1_tx);
        free(sq_r1_rx);
        free(sq_r2_tx);
        free(sq_r2_rx);
        free(sq_coeffs);
        if (!s2_ok) {
            goto cleanup;
        }
    }
    SPROF_ACC(SPROF_PREP_STG2_MUL, pt_prep);

    /* Compute square roots, batch inverses, normalized mask monomials, and
     * nonce candidate words + base wires; then free temporary square
     * arrays. */
    {
        size_t c, bit;
        size_t tw = tbl->yplan.total_wires;
        int64_t inv2_m = (int64_t)fq_to_mont(PREP_INV2_FQ);

        if (sieve_prep_sqrt_canon_batch(roots, h2_open, s_squares) != 0) {
            goto cleanup;
        }
        SPROF_ACC(SPROF_PREP_SQRT_CANON, pt_prep);
        fq_batch_inv(inv_roots, roots, s_squares);
        SPROF_ACC(SPROF_PREP_SQRT_BINV, pt_prep);

        M_all = (uint32_t *)malloc(tot_mcand * PREP_MASK_SUBSETS_PER_CAND *
                                   sizeof(uint32_t));
        zero_flag = (uint8_t *)malloc(tot_mcand * sizeof(uint8_t));
        y_cand_word = (uint32_t *)malloc(cy * sizeof(uint32_t));
        y_cand_ok = (uint8_t *)malloc(cy * sizeof(uint8_t));
        y_wires = (uint32_t *)calloc(cy * tw + 1U, sizeof(uint32_t));
        if (!M_all || !zero_flag || !y_cand_word || !y_cand_ok ||
            !y_wires) {
            goto cleanup;
        }

        mask_cand_normalize(M_all, zero_flag, h_sh, roots, inv_roots,
                            raw_pairs, raw_t34, tot_mcand);

        for (c = 0U; c < cy; c++) {
            size_t base = tot_mcand * FQ_BITS + c * (size_t)SIEVE_PREP_BY;
            uint32_t *wc = y_wires + c * tw;
            uint8_t ok = 1U;
            uint64_t word_acc = 0ULL;

            for (bit = 0U; bit < SIEVE_PREP_BY; bit++) {
                uint32_t b_sh = 0U;
                if (roots[base + bit] == 0U) {
                    ok = 0U;
                } else {
                    uint32_t qv =
                        fq_mul(h_sh[base + bit], inv_roots[base + bit]);
                    b_sh = fq_montgomery_reduce_canon(
                        (int64_t)fq_sub(1U, qv) * inv2_m);
                }
                wc[bit] = b_sh;
                wc[SIEVE_PREP_BY + bit] = fq_sub(1U, b_sh);
                word_acc += (uint64_t)b_sh << bit;
            }
            if (ok) {
                uint32_t word_sh = fq_reduce_u64_small(word_acc);
                y_cand_word[c] =
                    fq_sub(word_sh, (uint32_t)(MLDSA_GAMMA1 - 1));
            } else {
                y_cand_word[c] = 0U;
            }
            y_cand_ok[c] = ok;
        }

        free(h2_sh);
        h2_sh = NULL;
        free(h2_open);
        h2_open = NULL;
        free(roots);
        roots = NULL;
        free(inv_roots);
        inv_roots = NULL;
        free(raw_pairs);
        raw_pairs = NULL;
        free(raw_t34);
        raw_t34 = NULL;
    }
    SPROF_ACC(SPROF_PREP_CAND_NORM, pt_prep);

    /* Allocate Stage 3..5 candidate & flag intermediates. */
    d_cand_sh = (uint32_t *)malloc(tot_mcand * sizeof(uint32_t));
    r_cand_sh = (uint32_t *)malloc(tot_mcand * sizeof(uint32_t));
    F_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    Fp_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
    T_mc_sh = (uint32_t *)malloc(tot_mcand * sizeof(uint32_t));
    N_mc_sh = (uint32_t *)malloc(tot_mcand * sizeof(uint32_t));
    b2_part = (uint32_t *)malloc(tot_mcand * sizeof(uint32_t));
    fm_cand = (uint32_t *)malloc(cy * sizeof(uint32_t));
    fp_cand = (uint32_t *)malloc(cy * sizeof(uint32_t));
    if (!d_cand_sh || !r_cand_sh || !F_sh || !Fp_sh || !T_mc_sh ||
        !N_mc_sh || !b2_part || !fm_cand || !fp_cand) {
        goto cleanup;
    }
    if (is_d44 && cw > 0U) {
        F01_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
        F234_sh = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[0] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[1] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        f_part[2] = (uint32_t *)malloc(cw * sizeof(uint32_t));
        if (!F01_sh || !F234_sh || !f_part[0] || !f_part[1] ||
            !f_part[2]) {
            goto cleanup;
        }
    }

    /* Rounds 6-7 (Stage 3) and Rounds 8-9 (Stage 4). */
    for (stg = 2U; stg <= 3U; stg++) {
        size_t pair_idx = stg - 2U;
        uint8_t l_even = (uint8_t)(2U * pair_idx);
        uint8_t l_odd = (uint8_t)(2U * pair_idx + 1U);
        const yflag_plan_t *pl = &tbl->yplan;
        size_t tw = pl->total_wires;
        size_t y_dn_per = (pair_idx == 0U) ? pl->s3_dn : pl->s4_dn;
        size_t y_pr_per = (pair_idx == 0U) ? pl->s3_pr : pl->s4_pr;
        size_t d_cnt = stg_dn[stg];
        size_t p_cnt = stg_pr[stg];
        const uint32_t *r_sl = dn_r_pool + dn_cur;
        const uint32_t *o_sl = dn_o_pool + dn_cur;
        uint32_t *dx = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dy = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dz = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *de = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *px = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *py = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint8_t is_even_dn[PREP_YFLAG_MAX_WIRES];
        uint8_t even_dn_slot[PREP_YFLAG_MAX_WIRES];
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        size_t c, g, f;
        int st_ok = 0;

        if (!dx || !dy || !dz || !de || !px || !py || !pz) {
            free(dx);
            free(dy);
            free(dz);
            free(de);
            free(px);
            free(py);
            free(pz);
            goto cleanup;
        }

        memset(is_even_dn, 0, sizeof(is_even_dn));
        memset(even_dn_slot, 0, sizeof(even_dn_slot));
        for (g = 0U; g < pl->num_l03; g++) {
            if (pl->gates[g].layer == l_even && pl->gates[g].is_dn) {
                is_even_dn[pl->gates[g].out_wire] = 1U;
                even_dn_slot[pl->gates[g].out_wire] = pl->gates[g].dn_slot;
            }
        }

        /* 1. Mask candidates Stage 3 or Stage 4 */
        if (stg == 2U) {
            uint32_t c31_f0 = tbl->block_f_coeff[k_blk_off[0] + 31U];
            uint32_t c31_f1 = tbl->block_f_coeff[k_blk_off[1] + 31U];
            uint32_t c31_f2 = tbl->block_f_coeff[k_blk_off[2] + 31U];
            for (c = 0U; c < tot_mcand; c++) {
                const uint32_t *mc =
                    M_all + c * PREP_MASK_SUBSETS_PER_CAND;
                uint32_t B3 =
                    block_all_zero_partial(mc + k_blk_off[3], 15U);
                uint32_t B4 =
                    block_all_zero_partial(mc + k_blk_off[4], 15U);
                size_t dn_b = d_pos;

                b2_part[c] =
                    block_all_zero_partial(mc + k_blk_off[2], 30U);
                dx[d_pos] = mc[k_blk_off[0] + 3U];
                dy[d_pos] = mc[k_blk_off[0] + 28U];
                d_pos++;
                dx[d_pos] = mc[k_blk_off[1] + 3U];
                dy[d_pos] = mc[k_blk_off[1] + 28U];
                d_pos++;
                dx[d_pos] = mc[k_blk_off[2] + 3U];
                dy[d_pos] = mc[k_blk_off[2] + 28U];
                d_pos++;
                dx[d_pos] = B3;
                dy[d_pos] = B4;
                d_pos++;

                px[p_pos] = r_sl[dn_b + 0U];
                py[p_pos] = r_sl[dn_b + 1U];
                p_pos++;
                px[p_pos] = fq_neg(fq_add(b2_part[c], r_sl[dn_b + 2U]));
                py[p_pos] = r_sl[dn_b + 3U];
                p_pos++;

                if (c < cw) {
                    uint32_t F4 = block_factor_partial(mc + k_blk_off[4],
                                                       k_blk_off[4], 15U);
                    if (!is_d44) {
                        F_sh[c] = F4;
                        px[p_pos] = F4;
                        py[p_pos] = rho_sh[c];
                        p_pos++;
                    } else {
                        uint32_t F3 = block_factor_partial(
                            mc + k_blk_off[3], k_blk_off[3], 15U);
                        size_t f34_d = d_pos;
                        dx[d_pos] = F3;
                        dy[d_pos] = F4;
                        d_pos++;

                        f_part[0][c] = block_factor_partial(
                            mc + k_blk_off[0], k_blk_off[0], 30U);
                        f_part[1][c] = block_factor_partial(
                            mc + k_blk_off[1], k_blk_off[1], 30U);
                        f_part[2][c] = block_factor_partial(
                            mc + k_blk_off[2], k_blk_off[2], 30U);

                        px[p_pos] = fq_sub(fq_mul(c31_f0, r_sl[dn_b + 0U]),
                                           f_part[0][c]);
                        py[p_pos] = fq_sub(fq_mul(c31_f1, r_sl[dn_b + 1U]),
                                           f_part[1][c]);
                        p_pos++;
                        px[p_pos] = fq_sub(fq_mul(c31_f2, r_sl[dn_b + 2U]),
                                           f_part[2][c]);
                        py[p_pos] = r_sl[f34_d];
                        p_pos++;
                    }
                }
            }
        } else {
            for (c = 0U; c < tot_mcand; c++) {
                px[p_pos + c] = T_mc_sh[c];
                py[p_pos + c] = N_mc_sh[c];
            }
            p_pos += tot_mcand;
            if (is_d44) {
                for (c = 0U; c < cw; c++) {
                    dx[d_pos + c] = F01_sh[c];
                    dy[d_pos + c] = F234_sh[c];
                    px[p_pos + c] = r_sl[d_pos + c];
                    py[p_pos + c] = fq_neg(rho_sh[c]);
                }
                d_pos += cw;
                p_pos += cw;
            }
        }

        /* 2. yplan paired stage */
        {
            size_t yd_base = d_pos;
            size_t yp_base = p_pos;
            for (c = 0U; c < cy; c++) {
                const uint32_t *wc = y_wires + c * tw;
                const uint32_t *rc_dn = r_sl + yd_base + c * y_dn_per;
                size_t dp = 0U;
                size_t pp = 0U;
                for (g = 0U; g < pl->num_l03; g++) {
                    const yflag_gate_t *gt = &pl->gates[g];
                    if (gt->layer == l_even) {
                        if (gt->is_dn) {
                            dx[yd_base + c * y_dn_per + dp] = wc[gt->in_a];
                            dy[yd_base + c * y_dn_per + dp] = wc[gt->in_b];
                            dp++;
                        } else {
                            px[yp_base + c * y_pr_per + pp] = wc[gt->in_a];
                            py[yp_base + c * y_pr_per + pp] = wc[gt->in_b];
                            pp++;
                        }
                    }
                }
                for (g = 0U; g < pl->num_l03; g++) {
                    const yflag_gate_t *gt = &pl->gates[g];
                    if (gt->layer == l_odd) {
                        px[yp_base + c * y_pr_per + pp] =
                            is_even_dn[gt->in_a]
                                ? rc_dn[even_dn_slot[gt->in_a]]
                                : fq_neg(wc[gt->in_a]);
                        py[yp_base + c * y_pr_per + pp] =
                            is_even_dn[gt->in_b]
                                ? rc_dn[even_dn_slot[gt->in_b]]
                                : fq_neg(wc[gt->in_b]);
                        pp++;
                    }
                }
            }
            d_pos += cy * y_dn_per;
            p_pos += cy * y_pr_per;
        }

        /* 3. Power tuples Stage 3 or 4 */
        for (f = 0U; f < 4U; f++) {
            tuple_stage_fill(&tstates[f], stg, dx, dy, r_sl + d_pos,
                             &d_pos, px, py, &p_pos);
        }

        if (prep_exec_mul_stage_ex(party, dz, de, dx, dy, r_sl, o_sl,
                                   d_cnt, pz, px, py, &pool, p_cnt, &tr1,
                                   NULL) == MPC_OK) {
            d_pos = 0U;
            p_pos = 0U;
            if (stg == 2U) {
                uint32_t c31_f0 = tbl->block_f_coeff[k_blk_off[0] + 31U];
                uint32_t c31_f1 = tbl->block_f_coeff[k_blk_off[1] + 31U];
                uint32_t c31_f2 = tbl->block_f_coeff[k_blk_off[2] + 31U];
                for (c = 0U; c < tot_mcand; c++) {
                    uint32_t *mc = M_all + c * PREP_MASK_SUBSETS_PER_CAND;
                    size_t dn_b = d_pos;
                    uint32_t a_b2;

                    mc[k_blk_off[0] + 31U] = dz[dn_b + 0U];
                    mc[k_blk_off[1] + 31U] = dz[dn_b + 1U];
                    mc[k_blk_off[2] + 31U] = dz[dn_b + 2U];
                    d_pos += 4U;

                    T_mc_sh[c] = paired_assemble(
                        de[dn_b + 0U], r_sl[dn_b + 0U], de[dn_b + 1U],
                        r_sl[dn_b + 1U], pz[p_pos++]);
                    a_b2 = fq_neg(fq_add(b2_part[c], r_sl[dn_b + 2U]));
                    N_mc_sh[c] = paired_assemble(
                        fq_neg(de[dn_b + 2U]), a_b2, de[dn_b + 3U],
                        r_sl[dn_b + 3U], pz[p_pos++]);

                    if (c < cw) {
                        if (!is_d44) {
                            Fp_sh[c] = pz[p_pos++];
                        } else {
                            size_t f34_d = d_pos++;
                            uint32_t uf0 = fq_mul(c31_f0, de[dn_b + 0U]);
                            uint32_t af0 =
                                fq_sub(fq_mul(c31_f0, r_sl[dn_b + 0U]),
                                       f_part[0][c]);
                            uint32_t uf1 = fq_mul(c31_f1, de[dn_b + 1U]);
                            uint32_t af1 =
                                fq_sub(fq_mul(c31_f1, r_sl[dn_b + 1U]),
                                       f_part[1][c]);
                            uint32_t uf2 = fq_mul(c31_f2, de[dn_b + 2U]);
                            uint32_t af2 =
                                fq_sub(fq_mul(c31_f2, r_sl[dn_b + 2U]),
                                       f_part[2][c]);
                            F01_sh[c] = paired_assemble(uf0, af0, uf1, af1,
                                                        pz[p_pos++]);
                            F234_sh[c] =
                                paired_assemble(uf2, af2, de[f34_d],
                                                r_sl[f34_d], pz[p_pos++]);
                        }
                    }
                }
            } else {
                size_t bit;
                for (c = 0U; c < tot_mcand; c++) {
                    const uint32_t *mc =
                        M_all + c * PREP_MASK_SUBSETS_PER_CAND;
                    if (zero_flag[c]) {
                        d_cand_sh[c] = 1U;
                        r_cand_sh[c] = 0U;
                    } else {
                        uint64_t r_acc = 0ULL;
                        d_cand_sh[c] = fq_sub(T_mc_sh[c], pz[p_pos + c]);
                        for (bit = 0U; bit < FQ_BITS; bit++) {
                            size_t bi = 4U;
                            if (bit >= 18U) {
                                bi = 0U;
                            } else if (bit >= 13U) {
                                bi = 1U;
                            } else if (bit >= 8U) {
                                bi = 2U;
                            } else if (bit >= 4U) {
                                bi = 3U;
                            }
                            r_acc +=
                                (uint64_t)mc[k_blk_off[bi] +
                                             (1U << (bit - k_blk_lo[bi]))]
                                << bit;
                        }
                        r_cand_sh[c] = fq_reduce_u64_small(r_acc);
                    }
                }
                p_pos += tot_mcand;
                if (is_d44) {
                    for (c = 0U; c < cw; c++) {
                        F_sh[c] = dz[d_pos + c];
                        Fp_sh[c] = paired_assemble(
                            de[d_pos + c], r_sl[d_pos + c], 0U,
                            fq_neg(rho_sh[c]), pz[p_pos + c]);
                    }
                    d_pos += cw;
                    p_pos += cw;
                }
            }

            {
                size_t yd_base = d_pos;
                size_t yp_base = p_pos;
                for (c = 0U; c < cy; c++) {
                    uint32_t *wc = y_wires + c * tw;
                    const uint32_t *rc_dn = r_sl + yd_base + c * y_dn_per;
                    const uint32_t *ec_dn = de + yd_base + c * y_dn_per;
                    const uint32_t *zc_dn = dz + yd_base + c * y_dn_per;
                    const uint32_t *zc_pr = pz + yp_base + c * y_pr_per;
                    size_t dp = 0U;
                    size_t pp = 0U;
                    for (g = 0U; g < pl->num_l03; g++) {
                        const yflag_gate_t *gt = &pl->gates[g];
                        if (gt->layer == l_even) {
                            wc[gt->out_wire] =
                                gt->is_dn ? zc_dn[dp++] : zc_pr[pp++];
                        }
                    }
                    for (g = 0U; g < pl->num_l03; g++) {
                        const yflag_gate_t *gt = &pl->gates[g];
                        if (gt->layer == l_odd) {
                            uint32_t ua =
                                is_even_dn[gt->in_a]
                                    ? ec_dn[even_dn_slot[gt->in_a]]
                                    : 0U;
                            uint32_t ash =
                                is_even_dn[gt->in_a]
                                    ? rc_dn[even_dn_slot[gt->in_a]]
                                    : fq_neg(wc[gt->in_a]);
                            uint32_t ub =
                                is_even_dn[gt->in_b]
                                    ? ec_dn[even_dn_slot[gt->in_b]]
                                    : 0U;
                            uint32_t bsh =
                                is_even_dn[gt->in_b]
                                    ? rc_dn[even_dn_slot[gt->in_b]]
                                    : fq_neg(wc[gt->in_b]);
                            wc[gt->out_wire] = paired_assemble(
                                ua, ash, ub, bsh, zc_pr[pp++]);
                        }
                    }
                }
                d_pos += cy * y_dn_per;
                p_pos += cy * y_pr_per;
            }

            for (f = 0U; f < 4U; f++) {
                tuple_stage_finish(&tstates[f], stg, r_sl + d_pos, dz, de,
                                   &d_pos, pz, &p_pos);
            }
            st_ok = 1;
        }
        dn_cur += align_up_n(d_cnt, n);
        pool.cursor = align_up_n(pool.cursor, n);

        free(dx);
        free(dy);
        free(dz);
        free(de);
        free(px);
        free(py);
        free(pz);
        if (!st_ok) {
            goto cleanup;
        }
    }

    free(T_mc_sh);
    T_mc_sh = NULL;
    free(N_mc_sh);
    N_mc_sh = NULL;
    free(F01_sh);
    F01_sh = NULL;
    free(F234_sh);
    F234_sh = NULL;
    free(b2_part);
    b2_part = NULL;
    free(f_part[0]);
    f_part[0] = NULL;
    free(f_part[1]);
    f_part[1] = NULL;
    free(f_part[2]);
    f_part[2] = NULL;

    /* Rounds 10-11 (Stage 5): yplan Layer 4 + final power-tuple stage. */
    {
        const yflag_plan_t *pl = &tbl->yplan;
        size_t tw = pl->total_wires;
        size_t d_cnt = stg_dn[4];
        size_t p_cnt = stg_pr[4];
        const uint32_t *r_sl = dn_r_pool + dn_cur;
        const uint32_t *o_sl = dn_o_pool + dn_cur;
        uint32_t *dx = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dy = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *dz = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *de = (uint32_t *)calloc(d_cnt + 1U, sizeof(uint32_t));
        uint32_t *px = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *py = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        uint32_t *pz = (uint32_t *)calloc(p_cnt + 1U, sizeof(uint32_t));
        size_t d_pos = 0U;
        size_t p_pos = 0U;
        size_t c, fl, w_idx, f;
        int s5_ok = 0;

        if (dx && dy && dz && de && px && py && pz) {
            for (c = 0U; c < cy; c++) {
                const uint32_t *wc = y_wires + c * tw;
                for (fl = 0U; fl < 2U; fl++) {
                    uint32_t sq = pl->sq_const[fl];
                    for (w_idx = 0U; w_idx < tw; w_idx++) {
                        uint32_t cf = pl->sq_coeff[fl][w_idx];
                        if (cf == 1U) {
                            sq = fq_add(sq, wc[w_idx]);
                        } else if (cf == FQ_Q - 1U) {
                            sq = fq_sub(sq, wc[w_idx]);
                        } else if (cf != 0U) {
                            sq = fq_add(sq, fq_mul(cf, wc[w_idx]));
                        }
                    }
                    px[2U * c + fl] = wc[pl->t_wire[fl]];
                    py[2U * c + fl] = sq;
                }
            }
            p_pos = 2U * cy;
            for (f = 0U; f < 4U; f++) {
                tuple_stage_fill(&tstates[f], 4U, dx, dy, r_sl + d_pos,
                                 &d_pos, px, py, &p_pos);
            }

            if (prep_exec_mul_stage_ex(party, dz, de, dx, dy, r_sl, o_sl,
                                       d_cnt, pz, px, py, &pool, p_cnt,
                                       &tr1, NULL) == MPC_OK) {
                for (c = 0U; c < cy; c++) {
                    fm_cand[c] = pz[2U * c + 0U];
                    fp_cand[c] = pz[2U * c + 1U];
                }
                d_pos = 0U;
                p_pos = 2U * cy;
                for (f = 0U; f < 4U; f++) {
                    tuple_stage_finish(&tstates[f], 4U, r_sl + d_pos, dz,
                                       de, &d_pos, pz, &p_pos);
                }
                s5_ok = 1;
            }
        }

        free(dx);
        free(dy);
        free(dz);
        free(de);
        free(px);
        free(py);
        free(pz);
        free(y_wires);
        y_wires = NULL;
        mpc_mask_pool_free(&pool);
        free(dn_o_pool);
        dn_o_pool = NULL;
        if (!s5_ok) {
            goto cleanup;
        }
    }
    SPROF_ACC(SPROF_PREP_STG345_MUL, pt_prep);

    /* Optional test-only fault injection into Batch 1 before Freeze. */
    if (fault != NULL && fault->kind == SIEVE_PREP_FAULT_BATCH1_GATE &&
        fault->delta != 0U && tr1.num_gates > 0U) {
        size_t g_idx = fault->gate_index % tr1.num_gates;
        tr1.z_vec[g_idx] = fq_add(tr1.z_vec[g_idx], fault->delta % FQ_Q);
    }

    /* Rounds 12-17: Freeze #1 (6-round Goyal-Song verification of tr1). */
    if (mpc_verify_consume(party, &tr1, kappa1, &vpool1) != MPC_OK) {
        goto cleanup;
    }
    mpc_verify_pool_free(&vpool1);
    SPROF_ACC(SPROF_PREP_VER1_TOTAL, pt_prep);

    /* Round 18: 22-bit packed candidate flag opening and candidate
     * selection. */
    d_cand_open = (uint8_t *)malloc(tot_mcand * sizeof(uint8_t));
    kept_cw = (size_t *)malloc(bw * sizeof(size_t));
    kept_cov = (size_t *)malloc(batch_B * sizeof(size_t));
    y_kept_sh = (uint32_t *)malloc(bz * sizeof(uint32_t));
    w_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    sw_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    f_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
    eps_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
    vp_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
    if (!d_cand_open || !kept_cw || !kept_cov || !y_kept_sh || !w_sh ||
        !sw_sh || !f_sh || !eps_sh || !vp_sh) {
        goto cleanup;
    }

    if (open_packed_candidate_flags(party, d_cand_open, d_cand_sh,
                                    zero_flag, tot_mcand) != MPC_OK) {
        goto cleanup;
    }
    {
        size_t c, k_cnt = 0U;
        for (c = 0U; c < cw && k_cnt < bw; c++) {
            if (d_cand_open[c] == 0U && !zero_flag[c]) {
                kept_cw[k_cnt++] = c;
            }
        }
        if (k_cnt < bw) {
            goto cleanup;
        }
        k_cnt = 0U;
        for (c = cw; c < tot_mcand && k_cnt < batch_B; c++) {
            if (d_cand_open[c] == 0U && !zero_flag[c]) {
                kept_cov[k_cnt++] = c;
            }
        }
        if (k_cnt < batch_B) {
            goto cleanup;
        }
        k_cnt = 0U;
        for (c = 0U; c < cy && k_cnt < bz; c++) {
            if (y_cand_ok[c]) {
                size_t m_i = k_cnt / SIEVE_Z;
                size_t z_i = k_cnt % SIEVE_Z;
                size_t d_off = m_i * SIEVE_PREP_D + z_i;
                y_kept_sh[k_cnt] = y_cand_word[c];
                f_sh[d_off] = fq_add(fp_cand[c], fm_cand[c]);
                eps_sh[d_off] = fq_sub(fp_cand[c], fm_cand[c]);
                vp_sh[d_off] = fq_sub(
                    y_kept_sh[k_cnt],
                    fq_mul((uint32_t)(MLDSA_GAMMA1 - 2 * MLDSA_BETA),
                           eps_sh[d_off]));
                k_cnt++;
            }
        }
        if (k_cnt < bz) {
            goto cleanup;
        }
    }
    free(d_cand_sh);
    d_cand_sh = NULL;
    free(d_cand_open);
    d_cand_open = NULL;
    free(zero_flag);
    zero_flag = NULL;
    free(y_cand_word);
    y_cand_word = NULL;
    free(y_cand_ok);
    y_cand_ok = NULL;
    free(fm_cand);
    fm_cand = NULL;
    free(fp_cand);
    fp_cand = NULL;

    /* Post-verification step 1: local w = A * y, s_w = -delta * w + (q -
     * 1) / 2, open s_hat. */
    s_hat = (uint32_t *)malloc(bw * sizeof(uint32_t));
    if (s_hat == NULL) {
        goto cleanup;
    }
    for (m_idx = 0U; m_idx < batch_B; m_idx++) {
        compute_w_from_y_share(w_sh + m_idx * SIEVE_W, &key->mat,
                               y_kept_sh + m_idx * SIEVE_Z);
    }
    {
        uint32_t *p1_in = (uint32_t *)malloc(bw * sizeof(uint32_t));
        size_t v;
        int p1_rc;
        if (p1_in == NULL) {
            goto cleanup;
        }
        for (v = 0U; v < bw; v++) {
            sw_sh[v] =
                fq_sub((FQ_Q - 1U) / 2U, fq_mul(SIEVE_DELTA, w_sh[v]));
            p1_in[v] = fq_add(sw_sh[v], r_cand_sh[kept_cw[v]]);
        }
        p1_rc = prep_open_post_rerand(party, s_hat, p1_in, zero_t_pool,
                                      &zt_cur, bw, use_batched);
        free(p1_in);
        if (p1_rc != MPC_OK) {
            goto cleanup;
        }
    }
    free(w_sh);
    w_sh = NULL;
    SPROF_ACC(SPROF_PREP_POST_S1_AY, pt_prep);

    /* Post-verification step 2: 3 parallel LTBits per w-coeff -> wrap, f,
     * eps, P_pref, K. */
    l0_3w = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
    u_3w = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
    wrap_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
    P_pref_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
    K_sh = (uint32_t *)malloc(batch_B * sizeof(uint32_t));
    if (!l0_3w || !u_3w || !wrap_sh || !P_pref_sh || !K_sh) {
        goto cleanup;
    }
    {
        const uint32_t c_plus =
            (uint32_t)(2 * MLDSA_BETA + 1) * SIEVE_DELTA;
        const uint32_t c_minus =
            FQ_Q - 1U - (uint32_t)(2 * MLDSA_BETA) * SIEVE_DELTA;
        uint32_t *p2_in = (uint32_t *)malloc(3U * bw * sizeof(uint32_t));
        size_t v, iota;
        int p2_rc;

        if (p2_in == NULL) {
            goto cleanup;
        }
        for (v = 0U; v < bw; v++) {
            const uint32_t *mc =
                M_all + kept_cw[v] * PREP_MASK_SUBSETS_PER_CAND;
            uint32_t tp = (s_hat[v] + FQ_Q - c_plus) % FQ_Q;
            uint32_t tm = (s_hat[v] + FQ_Q - c_minus) % FQ_Q;
            uint32_t sc0, scp, scm;

            ltbits_score_local(&sc0, &l0_3w[3U * v + 0U], s_hat[v], mc);
            ltbits_score_local(&scp, &l0_3w[3U * v + 1U], tp, mc);
            ltbits_score_local(&scm, &l0_3w[3U * v + 2U], tm, mc);
            p2_in[3U * v + 0U] =
                fq_add(sc0, pow23[(3U * v + 0U) * PREP_LT_DEG]);
            p2_in[3U * v + 1U] =
                fq_add(scp, pow23[(3U * v + 1U) * PREP_LT_DEG]);
            p2_in[3U * v + 2U] =
                fq_add(scm, pow23[(3U * v + 2U) * PREP_LT_DEG]);
        }
        p2_rc = prep_open_post_rerand(party, u_3w, p2_in, zero_t_pool,
                                      &zt_cur, 3U * bw, use_batched);
        free(p2_in);
        if (p2_rc != MPC_OK) {
            goto cleanup;
        }

        for (v = 0U; v < bw; v++) {
            uint32_t tp = (s_hat[v] + FQ_Q - c_plus) % FQ_Q;
            uint32_t tm = (s_hat[v] + FQ_Q - c_minus) % FQ_Q;
            uint32_t bp = (tp < FQ_Q - c_plus) ? 1U : 0U;
            uint32_t bm = (tm < FQ_Q - c_minus) ? 1U : 0U;
            uint32_t o_s =
                ltbits_finish(l0_3w[3U * v + 0U], u_3w[3U * v + 0U],
                              pow23 + (3U * v + 0U) * PREP_LT_DEG);
            uint32_t lp_s =
                ltbits_finish(l0_3w[3U * v + 1U], u_3w[3U * v + 1U],
                              pow23 + (3U * v + 1U) * PREP_LT_DEG);
            uint32_t lm_s =
                ltbits_finish(l0_3w[3U * v + 2U], u_3w[3U * v + 2U],
                              pow23 + (3U * v + 2U) * PREP_LT_DEG);
            uint32_t fp_w = fq_sub(fq_add(fq_sub(1U, o_s), lp_s), bp);
            uint32_t fm_w = fq_add(fq_sub(o_s, lm_s), bm);
            size_t m_i = v / SIEVE_W;
            size_t w_i = v % SIEVE_W;
            size_t d_off = m_i * SIEVE_PREP_D + SIEVE_Z + w_i;

            wrap_sh[v] = o_s;
            f_sh[d_off] = fq_add(fp_w, fm_w);
            eps_sh[d_off] = fq_sub(fm_w, fp_w);
        }

        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            uint32_t pref = 1U;
            uint32_t k_sum = 0U;
            for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
                size_t idx = m_idx * SIEVE_PREP_D + iota;
                P_pref_sh[idx] = pref;
                pref = fq_add(pref, f_sh[idx]);
                k_sum = fq_add(k_sum, f_sh[idx]);
            }
            K_sh[m_idx] = k_sum;
        }
    }
    free(l0_3w);
    l0_3w = NULL;
    free(u_3w);
    u_3w = NULL;
    SPROF_ACC(SPROF_PREP_POST_S2_LT, pt_prep);

    /* Post-verification step 3: open d_v, k_hat, f_hat, P_hat -> compute
     * [G_v] and [rk_iota]. */
    {
        size_t p3_cnt = bw + batch_B + 2U * bd;
        size_t v, idx;
        p3_in = (uint32_t *)malloc(p3_cnt * sizeof(uint32_t));
        p3_open = (uint32_t *)malloc(p3_cnt * sizeof(uint32_t));
        G_grp_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
        rk_sh = (uint32_t *)malloc(bd * sizeof(uint32_t));
        if (!p3_in || !p3_open || !G_grp_sh || !rk_sh) {
            goto cleanup;
        }

        for (v = 0U; v < bw; v++) {
            p3_in[v] = fq_sub(wrap_sh[v], rho_sh[kept_cw[v]]);
        }
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            p3_in[bw + m_idx] =
                fq_add(K_sh[m_idx], r_cand_sh[kept_cov[m_idx]]);
        }
        for (idx = 0U; idx < bd; idx++) {
            p3_in[bw + batch_B + idx] = fq_add(f_sh[idx], chi_sh[idx]);
            p3_in[bw + batch_B + bd + idx] =
                fq_add(P_pref_sh[idx], chip_sh[idx]);
        }

        if (prep_open_post_rerand(party, p3_open, p3_in, zero_t_pool,
                                  &zt_cur, p3_cnt,
                                  use_batched) != MPC_OK) {
            goto cleanup;
        }

        for (v = 0U; v < bw; v++) {
            size_t kc = kept_cw[v];
            uint32_t d_val = p3_open[v];
            uint32_t g_shat = tbl->g_pow[s_hat[v] % SIEVE_DELTA];
            uint32_t f_wrap = fq_add(Fp_sh[kc], fq_mul(d_val, F_sh[kc]));
            uint32_t inner =
                fq_add(F_sh[kc], fq_mul(fq_sub(tbl->g_gen, 1U), f_wrap));
            G_grp_sh[v] = fq_mul(g_shat, inner);
        }
        for (idx = 0U; idx < bd; idx++) {
            uint32_t f_hat = p3_open[bw + batch_B + idx];
            uint32_t p_hat = p3_open[bw + batch_B + bd + idx];
            rk_sh[idx] = paired_assemble(f_hat, chi_sh[idx], p_hat,
                                         chip_sh[idx], chi_prod_sh[idx]);
        }
    }
    free(p3_in);
    p3_in = NULL;
    free(wrap_sh);
    wrap_sh = NULL;
    free(f_sh);
    f_sh = NULL;
    free(P_pref_sh);
    P_pref_sh = NULL;
    free(K_sh);
    K_sh = NULL;
    free(chi_prod_sh);
    chi_prod_sh = NULL;
    free(F_sh);
    F_sh = NULL;
    free(Fp_sh);
    Fp_sh = NULL;
    free(r_cand_sh);
    r_cand_sh = NULL;
    free(s_hat);
    s_hat = NULL;
    free(kept_cw);
    kept_cw = NULL;

    /* Post-verification step 4: open u^w_v, u^rk_iota, u^ov_1, u^ov_2 ->
     * [w1], [w0], [Vp], [ov], [e_{j,iota}]. */
    {
        size_t p4_cnt = bw + bd + 2U * batch_B;
        size_t v, idx;
        l0_ov = (uint32_t *)malloc(2U * batch_B * sizeof(uint32_t));
        p4_in = (uint32_t *)malloc(p4_cnt * sizeof(uint32_t));
        p4_open = (uint32_t *)malloc(p4_cnt * sizeof(uint32_t));
        w1_all_sh = (uint32_t *)malloc(bw * sizeof(uint32_t));
        ov_sh = (uint32_t *)malloc(batch_B * sizeof(uint32_t));
        if (!l0_ov || !p4_in || !p4_open || !w1_all_sh || !ov_sh) {
            goto cleanup;
        }

        for (v = 0U; v < bw; v++) {
            p4_in[v] = fq_add(G_grp_sh[v], poww[v * (SIEVE_DELTA - 1U)]);
        }
        for (idx = 0U; idx < bd; idx++) {
            p4_in[bw + idx] = fq_add(rk_sh[idx], powrk[idx * SIEVE_SLOTS]);
        }
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            uint32_t k_hat = p3_open[bw + m_idx];
            uint32_t t_ov2 = (k_hat + FQ_Q - (SIEVE_SLOTS + 1U)) % FQ_Q;
            const uint32_t *mc_ov =
                M_all + kept_cov[m_idx] * PREP_MASK_SUBSETS_PER_CAND;
            size_t ov_tup_base = 3U * bw + 2U * m_idx;
            uint32_t sc1, sc2;

            ltbits_score_local(&sc1, &l0_ov[2U * m_idx + 0U], k_hat,
                               mc_ov);
            ltbits_score_local(&sc2, &l0_ov[2U * m_idx + 1U], t_ov2,
                               mc_ov);
            p4_in[bw + bd + 2U * m_idx + 0U] =
                fq_add(sc1, pow23[(ov_tup_base + 0U) * PREP_LT_DEG]);
            p4_in[bw + bd + 2U * m_idx + 1U] =
                fq_add(sc2, pow23[(ov_tup_base + 1U) * PREP_LT_DEG]);
        }

        if (prep_open_post_rerand(party, p4_open, p4_in, zero_t_pool,
                                  &zt_cur, p4_cnt,
                                  use_batched) != MPC_OK) {
            goto cleanup;
        }

        for (v = 0U; v < bw; v++) {
            uint32_t w1_s = eval_shifted_poly(
                &tbl->lambda_shift[0][0], SIEVE_DELTA, SIEVE_DELTA - 1U,
                p4_open[v], poww + v * (SIEVE_DELTA - 1U));
            uint32_t w0_s =
                fq_sub((uint32_t)MLDSA_GAMMA2,
                       fq_mul(tbl->inv_delta, fq_sub(sw_sh[v], w1_s)));
            size_t m_i = v / SIEVE_W;
            size_t w_i = v % SIEVE_W;
            size_t d_off = m_i * SIEVE_PREP_D + SIEVE_Z + w_i;

            w1_all_sh[v] = w1_s;
            vp_sh[d_off] =
                fq_sub(fq_neg(w0_s),
                       fq_mul((uint32_t)(MLDSA_GAMMA2 - 2 * MLDSA_BETA),
                              eps_sh[d_off]));
        }

        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            uint32_t k_hat = p3_open[bw + m_idx];
            uint32_t t_ov2 = (k_hat + FQ_Q - (SIEVE_SLOTS + 1U)) % FQ_Q;
            uint32_t b_ov = (t_ov2 < FQ_Q - (SIEVE_SLOTS + 1U)) ? 1U : 0U;
            size_t ov_tup_base = 3U * bw + 2U * m_idx;
            uint32_t lam1 = ltbits_finish(
                l0_ov[2U * m_idx + 0U], p4_open[bw + bd + 2U * m_idx + 0U],
                pow23 + (ov_tup_base + 0U) * PREP_LT_DEG);
            uint32_t lam2 = ltbits_finish(
                l0_ov[2U * m_idx + 1U], p4_open[bw + bd + 2U * m_idx + 1U],
                pow23 + (ov_tup_base + 1U) * PREP_LT_DEG);
            ov_sh[m_idx] = fq_add(fq_sub(lam1, lam2), b_ov);

            if (d_w1 > t || is_b5) {
                const uint32_t *zeta_src = is_b5 ? zeta_tw_sh : zeta_dw_sh;
                uint32_t *w1_m = w1_all_sh + m_idx * SIEVE_W;
                size_t m_pack = (SIEVE_DELTA == 44U) ? 4U : 5U;
                size_t g_i;
                for (g_i = 0U; g_i < SIEVE_W1_PACKED_LEN; g_i++) {
                    w1_m[g_i * m_pack] = fq_add(
                        w1_m[g_i * m_pack],
                        zeta_src[m_idx * SIEVE_W1_PACKED_LEN + g_i]);
                }
            }
        }
    }
    free(p3_open);
    p3_open = NULL;
    free(p4_in);
    p4_in = NULL;
    free(l0_ov);
    l0_ov = NULL;
    free(G_grp_sh);
    G_grp_sh = NULL;
    free(rk_sh);
    rk_sh = NULL;
    free(sw_sh);
    sw_sh = NULL;
    free(M_all);
    M_all = NULL;
    free(kept_cov);
    kept_cov = NULL;
    free(pow23);
    pow23 = NULL;
    free(poww);
    poww = NULL;
    SPROF_ACC(SPROF_PREP_POST_S34, pt_prep);

    /* Evaluate rank indicators, NTT key adjoints, and Mode V local shares.
     */
    s_adj_hat =
        (uint32_t *)malloc(MLDSA_N * PREP_N_POLY * sizeof(uint32_t));
    e_sh_all = (uint32_t *)malloc(bl * SIEVE_PREP_D * sizeof(uint32_t));
    e_hat_all =
        (uint32_t *)malloc(bl * MLDSA_N * PREP_N_POLY * sizeof(uint32_t));
    omega_sh =
        (uint32_t *)malloc(PREP_SCALARS_PER_SLOT * bl * sizeof(uint32_t));
    omega_open =
        (uint32_t *)malloc(PREP_SCALARS_PER_SLOT * bl * sizeof(uint32_t));
    ov_open = (uint32_t *)malloc(batch_B * sizeof(uint32_t));
    if (!s_adj_hat || !e_sh_all || !e_hat_all || !omega_sh ||
        !omega_open || !ov_open) {
        goto cleanup;
    }

    prep_compute_key_adj_ntt(s_adj_hat, key);
    SPROF_ACC(SPROF_PREP_IND_NTT, pt_prep);
    {
        uint32_t *y_ws = (uint32_t *)malloc(
            (SIEVE_SLOTS + 1U) * SIEVE_PREP_D * sizeof(uint32_t));
        if (y_ws == NULL) {
            goto cleanup;
        }
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            uint32_t *em = e_sh_all + m_idx * SIEVE_SLOTS * SIEVE_PREP_D;
            uint32_t *ehm =
                e_hat_all + m_idx * SIEVE_SLOTS * MLDSA_N * PREP_N_POLY;
            /* Note: prep_eval_attempt_indicators accumulates E_coeffs +
             * NTT internally; y_ws binomial setup is timed before that
             * loop. */
            prep_eval_attempt_indicators(
                em, ehm, p4_open + bw + m_idx * SIEVE_PREP_D,
                powrk + m_idx * SIEVE_PREP_D * SIEVE_SLOTS, y_ws, tbl);
            SPROF_START(pt_prep);
            prep_mode_v_local_attempt(
                omega_sh + m_idx * PREP_SCALARS_PER_SLOT * SIEVE_SLOTS, em,
                ehm, eps_sh + m_idx * SIEVE_PREP_D,
                vp_sh + m_idx * SIEVE_PREP_D, s_adj_hat,
                slot_masks_sh +
                    m_idx * PREP_SCALARS_PER_SLOT * SIEVE_SLOTS,
                zero_2t_comp +
                    m_idx * PREP_SCALARS_PER_SLOT * SIEVE_SLOTS);
            SPROF_ACC(SPROF_PREP_MODEV_P5, pt_prep);
        }
        free(y_ws);
    }
    free(p4_open);
    p4_open = NULL;
    free(powrk);
    powrk = NULL;

    SPROF_START(pt_prep);
    /* Post-verification step 5: open overflow bits + Mode V compaction
     * scalars. */
    if (prep_p5_open_ov_and_scalars(party, ov_open, omega_open, ov_sh,
                                    zero_t_pool + zt_cur, omega_sh,
                                    batch_B, PREP_SCALARS_PER_SLOT * bl,
                                    use_batched) != MPC_OK) {
        goto cleanup;
    }
    zt_cur += batch_B;
    free(ov_sh);
    ov_sh = NULL;
    free(omega_sh);
    omega_sh = NULL;
    SPROF_ACC(SPROF_PREP_MODEV_P5, pt_prep);

    /* Optional test-only fault injection into a Mode V compaction scalar.
     */
    if (fault != NULL && fault->kind == SIEVE_PREP_FAULT_COMPACT_SCALAR &&
        fault->delta != 0U) {
        size_t sc_tot = PREP_SCALARS_PER_SLOT * bl;
        size_t s_idx = fault->gate_index % sc_tot;
        omega_open[s_idx] = fq_add(omega_open[s_idx], fault->delta % FQ_Q);
    }

    /* Post-verification step 6: record compaction assertions for ov_m == 0
     * and verify tr2. */
    {
        size_t b_kept = 0U;
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            if (ov_open[m_idx] == 0U) {
                b_kept++;
            }
        }
        if (b_kept > 0U) {
            size_t tot_g2 = PREP_SCALARS_PER_SLOT * SIEVE_SLOTS * b_kept;
            size_t tot_v2 =
                (2U * SIEVE_PREP_D + (size_t)MLDSA_N * PREP_N_POLY) *
                SIEVE_SLOTS * b_kept;
            size_t j, k_ntt;

            if (mpc_transcript_init_tiled(&tr2, n, tot_g2, tot_v2,
                                          kappa2) != MPC_OK) {
                goto cleanup;
            }
            for (m_idx = 0U; m_idx < batch_B; m_idx++) {
                const uint32_t *em =
                    e_sh_all + m_idx * SIEVE_SLOTS * SIEVE_PREP_D;
                const uint32_t *ehm = e_hat_all + m_idx * SIEVE_SLOTS *
                                                      MLDSA_N *
                                                      PREP_N_POLY;
                const uint32_t *epm = eps_sh + m_idx * SIEVE_PREP_D;
                const uint32_t *vpm = vp_sh + m_idx * SIEVE_PREP_D;
                const uint32_t *sm =
                    slot_masks_sh +
                    m_idx * PREP_SCALARS_PER_SLOT * SIEVE_SLOTS;
                const uint32_t *om =
                    omega_open +
                    m_idx * PREP_SCALARS_PER_SLOT * SIEVE_SLOTS;

                if (ov_open[m_idx] != 0U) {
                    continue;
                }
                if (mpc_transcript_record_dn(
                        &tr2, om, PREP_SCALARS_PER_SLOT * SIEVE_SLOTS) !=
                    MPC_OK) {
                    goto cleanup;
                }
                for (j = 0U; j < SIEVE_SLOTS; j++) {
                    const uint32_t *ej = em + j * SIEVE_PREP_D;
                    const uint32_t *smj = sm + j * PREP_SCALARS_PER_SLOT;
                    const uint32_t *omj = om + j * PREP_SCALARS_PER_SLOT;

                    if (mpc_transcript_record_ip(&tr2, ej, epm,
                                                 fq_sub(omj[0], smj[0]),
                                                 SIEVE_PREP_D) != MPC_OK ||
                        mpc_transcript_record_ip(&tr2, ej, vpm,
                                                 fq_sub(omj[1], smj[1]),
                                                 SIEVE_PREP_D) != MPC_OK) {
                        goto cleanup;
                    }
                    for (k_ntt = 0U; k_ntt < MLDSA_N; k_ntt++) {
                        const uint32_t *eh_jk =
                            ehm + (j * MLDSA_N + k_ntt) * PREP_N_POLY;
                        const uint32_t *sh_k =
                            s_adj_hat + k_ntt * PREP_N_POLY;
                        if (mpc_transcript_record_ip(
                                &tr2, eh_jk, sh_k,
                                fq_sub(omj[2U + k_ntt], smj[2U + k_ntt]),
                                PREP_N_POLY) != MPC_OK) {
                            goto cleanup;
                        }
                    }
                }
            }
            free(e_sh_all);
            e_sh_all = NULL;
            free(e_hat_all);
            e_hat_all = NULL;
            free(eps_sh);
            eps_sh = NULL;
            free(vp_sh);
            vp_sh = NULL;
            free(s_adj_hat);
            s_adj_hat = NULL;
            SPROF_ACC(SPROF_PREP_VER2_REC, pt_prep);

            if (mpc_verify_consume(party, &tr2, kappa2, &vpool2) !=
                MPC_OK) {
                goto cleanup;
            }
            SPROF_ACC(SPROF_PREP_VER2_TOTAL, pt_prep);
        }
    }

    /* Assemble verified output bundles and slot threshold gates. */
    {
        uint32_t *xi_powers =
            (uint32_t *)malloc(SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
        uint32_t g_hat[MLDSA_N];
        uint32_t g_time[MLDSA_N];
        size_t j, k_ntt, r_idx, h;

        if (xi_powers == NULL) {
            goto cleanup;
        }
        for (j = 0U; j < SIEVE_SLOTS; j++) {
            xi_powers[j] = 1U;
        }

        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            sieve_presig_bundle_t *bnd = &bundles_out[m_idx];
            if (ov_open[m_idx] != 0U) {
                if (overflow_out != NULL) {
                    overflow_out[m_idx] = 1U;
                }
                sieve_presig_bundle_wipe(bnd);
                bnd->has_b5 = is_b5;
                bnd->d_w1 = d_w1;
                continue;
            }
            if (overflow_out != NULL) {
                overflow_out[m_idx] = 0U;
            }
            bnd->consumed = 0;
            bnd->has_b5 = is_b5;
            bnd->d_w1 = d_w1;
            memcpy(bnd->y_share, y_kept_sh + m_idx * SIEVE_Z,
                   SIEVE_Z * sizeof(uint32_t));
            memcpy(bnd->w1_share, w1_all_sh + m_idx * SIEVE_W,
                   SIEVE_W * sizeof(uint32_t));
            memcpy(bnd->u_mask_share, u_mask_sh + m_idx * SIEVE_Z,
                   SIEVE_Z * sizeof(uint32_t));
            if (is_b5) {
                bnd->theta_share = theta_sh[m_idx];
                fq_vec_add(bnd->theta_u_share,
                           theta_u_raw + m_idx * SIEVE_Z,
                           zero_t_pi + m_idx * SIEVE_Z, SIEVE_Z);
                memset(bnd->zero_2t_share, 0, sizeof(bnd->zero_2t_share));
            } else {
                bnd->theta_share = 0U;
                memset(bnd->theta_u_share, 0, sizeof(bnd->theta_u_share));
                memcpy(bnd->zero_2t_share, zero_2t_rel + m_idx * SIEVE_Z,
                       SIEVE_Z * sizeof(uint32_t));
            }

            for (j = 0U; j < SIEVE_SLOTS; j++) {
                size_t sl_idx = m_idx * SIEVE_SLOTS + j;
                const uint32_t *smj =
                    slot_masks_sh + sl_idx * PREP_SCALARS_PER_SLOT;
                const uint32_t *spj =
                    slot_prods_sh + sl_idx * (MLDSA_N + 1U);
                const uint32_t *omj =
                    omega_open + sl_idx * PREP_SCALARS_PER_SLOT;
                const uint32_t *pxi = powxi + sl_idx * SIEVE_GATE_DEG;
                uint32_t tilde_eps = omj[0];
                uint32_t x_eps = smj[0];

                bnd->a_share[j] = paired_assemble(tilde_eps, x_eps, omj[1],
                                                  smj[1], spj[0]);
                for (k_ntt = 0U; k_ntt < MLDSA_N; k_ntt++) {
                    g_hat[k_ntt] =
                        paired_assemble(tilde_eps, x_eps, omj[2U + k_ntt],
                                        smj[2U + k_ntt], spj[1U + k_ntt]);
                }
                sieve_prep_invntt256(g_time, g_hat);
                for (r_idx = 0U; r_idx < MLDSA_N; r_idx++) {
                    bnd->G_share[r_idx * SIEVE_SLOTS + j] = g_time[r_idx];
                }

                bnd->xi_share[j] = pxi[0];
                for (h = 1U; h <= SIEVE_GATE_DEG; h++) {
                    xi_powers[h * SIEVE_SLOTS + j] = pxi[h - 1U];
                }
            }
            SPROF_ACC(SPROF_PREP_BND_INVNTT, pt_prep);

            if (gate_convert_powers(bnd->H_share, P_poly, xi_powers,
                                    SIEVE_GATE_DEG, SIEVE_SLOTS) != 0) {
                sieve_wipe(g_hat, sizeof(g_hat));
                sieve_wipe(g_time, sizeof(g_time));
                sieve_wipe(xi_powers,
                           SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
                free(xi_powers);
                goto cleanup;
            }
            SPROF_ACC(SPROF_PREP_GATE_CONV, pt_prep);
        }
        sieve_wipe(g_hat, sizeof(g_hat));
        sieve_wipe(g_time, sizeof(g_time));
        sieve_wipe(xi_powers, SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
        free(xi_powers);
    }

    rc = SIEVE_PREP_OK;

cleanup:
    if (rc != SIEVE_PREP_OK) {
        for (m_idx = 0U; m_idx < batch_B; m_idx++) {
            sieve_presig_bundle_wipe(&bundles_out[m_idx]);
        }
    }
    if (y_kept_sh != NULL) {
        sieve_wipe(y_kept_sh, batch_B * SIEVE_Z * sizeof(uint32_t));
    }
    if (w1_all_sh != NULL) {
        sieve_wipe(w1_all_sh, batch_B * SIEVE_W * sizeof(uint32_t));
    }
    if (powxi != NULL) {
        sieve_wipe(powxi, batch_B * SIEVE_SLOTS * SIEVE_GATE_DEG *
                              sizeof(uint32_t));
    }
    if (theta_u_raw != NULL && is_b5) {
        sieve_wipe(theta_u_raw, batch_B * SIEVE_Z * sizeof(uint32_t));
    }
    if (s_hat != NULL) {
        sieve_wipe(s_hat, SIEVE_PREP_D * sizeof(uint32_t));
    }
    if (s_adj_hat != NULL) {
        sieve_wipe(s_adj_hat, SIEVE_PREP_D * sizeof(uint32_t));
    }
    mpc_verify_pool_free(&vpool1);
    mpc_verify_pool_free(&vpool2);
    mpc_mask_pool_free(&pool);
    mpc_transcript_free(&tr1);
    mpc_transcript_free(&tr2);
    free(my_tag);
    free(rx_r1);
    free(gamma_sh);
    free(rand_t_all);
    free(zero_t_pool);
    free(zero_2t_pool);
    free(dn_o_pool);
    free(h2_sh);
    free(h2_open);
    free(roots);
    free(inv_roots);
    free(raw_pairs);
    free(raw_t34);
    free(M_all);
    free(zero_flag);
    free(d_cand_sh);
    free(r_cand_sh);
    free(F_sh);
    free(Fp_sh);
    free(T_mc_sh);
    free(N_mc_sh);
    free(F01_sh);
    free(F234_sh);
    free(b2_part);
    free(f_part[0]);
    free(f_part[1]);
    free(f_part[2]);
    free(y_cand_word);
    free(y_cand_ok);
    free(y_wires);
    free(fm_cand);
    free(fp_cand);
    free(chi_prod_sh);
    free(slot_prods_sh);
    free(theta_u_raw);
    free(pow23);
    free(poww);
    free(powrk);
    free(powxi);
    free(d_cand_open);
    free(kept_cw);
    free(kept_cov);
    free(y_kept_sh);
    free(w_sh);
    free(sw_sh);
    free(f_sh);
    free(eps_sh);
    free(vp_sh);
    free(s_hat);
    free(l0_3w);
    free(u_3w);
    free(wrap_sh);
    free(P_pref_sh);
    free(K_sh);
    free(p3_in);
    free(p3_open);
    free(G_grp_sh);
    free(rk_sh);
    free(l0_ov);
    free(p4_in);
    free(p4_open);
    free(w1_all_sh);
    free(ov_sh);
    free(ov_open);
    free(s_adj_hat);
    free(e_sh_all);
    free(e_hat_all);
    free(omega_sh);
    free(omega_open);
    return rc;
}

typedef struct {
    const sieve_party_key_t *key;
    const uint8_t *sid;
    const uint64_t *bid;
    size_t batch_B;
    sieve_online_mode_t online_mode;
    size_t d_w1;
    sieve_prep_open_mode_t open_mode;
    const sieve_prep_verify_opts_t *vopts;
    sieve_presig_bundle_t *bundles_out;
    uint8_t *overflow_out;
    const sieve_prep_fault_t *fault;
} batch_sim_party_arg_t;

int sieve_prep_batch_party_mode(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, sieve_online_mode_t online_mode, size_t d_w1,
    sieve_prep_open_mode_t open_mode, sieve_presig_bundle_t *bundles_out,
    uint8_t *overflow_out, const sieve_prep_fault_t *fault)
{
    return sieve_prep_batch_party_opts(party, key, sid, bid, batch_B,
                                       online_mode, d_w1, open_mode, NULL,
                                       bundles_out, overflow_out, fault);
}

int sieve_prep_batch_party_ex(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, size_t d_w1, sieve_prep_open_mode_t open_mode,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out,
    const sieve_prep_fault_t *fault)
{
    return sieve_prep_batch_party_opts(
        party, key, sid, bid, batch_B, SIEVE_MODE_ABORT, d_w1, open_mode,
        NULL, bundles_out, overflow_out, fault);
}

static int batch_sim_party_worker(mpc_party_t *party, void *varg)
{
    batch_sim_party_arg_t *a = (batch_sim_party_arg_t *)varg;
    return (sieve_prep_batch_party_opts(
                party, a->key, a->sid, a->bid, a->batch_B, a->online_mode,
                a->d_w1, a->open_mode, a->vopts, a->bundles_out,
                a->overflow_out, a->fault) == SIEVE_PREP_OK)
               ? MPC_OK
               : MPC_ABORT;
}

int sieve_prep_batch_sim_opts(mpc_sim_shared_t *sim, mpc_party_t *parties,
                              const sieve_party_key_t *keys, size_t n,
                              const uint8_t sid[SIEVE_SID_BYTES],
                              const uint64_t *bid, size_t batch_B,
                              sieve_online_mode_t online_mode, size_t d_w1,
                              sieve_prep_open_mode_t open_mode,
                              const sieve_prep_verify_opts_t *vopts,
                              sieve_presig_bundle_t *bundles_out,
                              uint8_t *overflow_out,
                              const sieve_prep_fault_t *fault)
{
    batch_sim_party_arg_t *args = NULL;
    void **arg_ptrs = NULL;
    uint8_t *ov_all = NULL;
    size_t i, m;
    int sim_rc;

    if (sim == NULL || parties == NULL || keys == NULL || sid == NULL ||
        bid == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        batch_B == 0U || bundles_out == NULL) {
        return SIEVE_PREP_ABORT;
    }

    args = (batch_sim_party_arg_t *)calloc(n, sizeof(*args));
    arg_ptrs = (void **)calloc(n, sizeof(void *));
    ov_all = (uint8_t *)calloc(n * batch_B, sizeof(uint8_t));
    if (!args || !arg_ptrs || !ov_all) {
        free(args);
        free(arg_ptrs);
        free(ov_all);
        return SIEVE_PREP_ABORT;
    }

    mpc_sim_reset(sim);
    for (i = 0U; i < n; i++) {
        args[i].key = &keys[i];
        args[i].sid = sid;
        args[i].bid = bid;
        args[i].batch_B = batch_B;
        args[i].online_mode = online_mode;
        args[i].d_w1 = d_w1;
        args[i].open_mode = open_mode;
        args[i].vopts = vopts;
        args[i].bundles_out = bundles_out + i * batch_B;
        args[i].overflow_out = ov_all + i * batch_B;
        args[i].fault = fault;
        arg_ptrs[i] = &args[i];
    }

    sim_rc = mpc_sim_run(sim, parties, n, batch_sim_party_worker, arg_ptrs,
                         NULL);
    if (sim_rc == MPC_OK && overflow_out != NULL) {
        for (m = 0U; m < batch_B; m++) {
            overflow_out[m] = ov_all[m];
        }
    }

    free(args);
    free(arg_ptrs);
    free(ov_all);
    return (sim_rc == MPC_OK) ? SIEVE_PREP_OK : SIEVE_PREP_ABORT;
}

int sieve_prep_batch_sim_mode(mpc_sim_shared_t *sim, mpc_party_t *parties,
                              const sieve_party_key_t *keys, size_t n,
                              const uint8_t sid[SIEVE_SID_BYTES],
                              const uint64_t *bid, size_t batch_B,
                              sieve_online_mode_t online_mode, size_t d_w1,
                              sieve_prep_open_mode_t open_mode,
                              sieve_presig_bundle_t *bundles_out,
                              uint8_t *overflow_out,
                              const sieve_prep_fault_t *fault)
{
    return sieve_prep_batch_sim_opts(
        sim, parties, keys, n, sid, bid, batch_B, online_mode, d_w1,
        open_mode, NULL, bundles_out, overflow_out, fault);
}

int sieve_prep_batch_sim_ex(mpc_sim_shared_t *sim, mpc_party_t *parties,
                            const sieve_party_key_t *keys, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            const uint64_t *bid, size_t batch_B,
                            size_t d_w1, sieve_prep_open_mode_t open_mode,
                            sieve_presig_bundle_t *bundles_out,
                            uint8_t *overflow_out,
                            const sieve_prep_fault_t *fault)
{
    return sieve_prep_batch_sim_mode(
        sim, parties, keys, n, sid, bid, batch_B, SIEVE_MODE_ABORT, d_w1,
        open_mode, bundles_out, overflow_out, fault);
}

int sieve_prep_step4_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, sieve_prep_open_mode_t open_mode,
                         uint32_t *y_shares_out, uint8_t *overflow_out,
                         uint32_t *a_shares_out, uint32_t *G_shares_out,
                         uint32_t *xi_shares_out, uint32_t *H_shares_out)
{
    uint8_t sid[SIEVE_SID_BYTES];
    uint64_t *bid = NULL;
    sieve_presig_bundle_t *bundles = NULL;
    size_t i, m;
    int rc;

    if (sim == NULL || parties == NULL || keys == NULL || n == 0U ||
        batch_B == 0U || y_shares_out == NULL || overflow_out == NULL ||
        a_shares_out == NULL || G_shares_out == NULL ||
        xi_shares_out == NULL || H_shares_out == NULL) {
        return SIEVE_PREP_ABORT;
    }

    memset(sid, 0x42, sizeof(sid));
    bid = (uint64_t *)malloc(batch_B * sizeof(uint64_t));
    bundles =
        (sieve_presig_bundle_t *)calloc(n * batch_B, sizeof(*bundles));
    if (!bid || !bundles) {
        free(bid);
        free(bundles);
        return SIEVE_PREP_ABORT;
    }
    for (m = 0U; m < batch_B; m++) {
        bid[m] = (uint64_t)(m + 1U);
    }

    rc = sieve_prep_batch_sim_ex(sim, parties, keys, n, sid, bid, batch_B,
                                 keys[0].t, open_mode, bundles,
                                 overflow_out, NULL);
    if (rc == SIEVE_PREP_OK) {
        for (i = 0U; i < n; i++) {
            for (m = 0U; m < batch_B; m++) {
                const sieve_presig_bundle_t *b = &bundles[i * batch_B + m];
                memcpy(y_shares_out + (i * batch_B + m) * SIEVE_Z,
                       b->y_share, SIEVE_Z * sizeof(uint32_t));
                memcpy(a_shares_out + (i * batch_B + m) * SIEVE_SLOTS,
                       b->a_share, SIEVE_SLOTS * sizeof(uint32_t));
                memcpy(G_shares_out +
                           (i * batch_B + m) * (MLDSA_N * SIEVE_SLOTS),
                       b->G_share,
                       MLDSA_N * SIEVE_SLOTS * sizeof(uint32_t));
                memcpy(xi_shares_out + (i * batch_B + m) * SIEVE_SLOTS,
                       b->xi_share, SIEVE_SLOTS * sizeof(uint32_t));
                memcpy(H_shares_out +
                           (i * batch_B + m) * SIEVE_GATE_TABLE_LEN,
                       b->H_share,
                       SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
            }
        }
    }

    free(bid);
    free(bundles);
    return rc;
}

void sieve_prep_local_mask_normalize(
    uint32_t *m_all_out, uint8_t *zero_flag_out, uint32_t *blk_zero_out,
    uint32_t *blk_fac_out, const uint32_t *h_cand,
    const uint32_t *roots_cand, const uint32_t *inv_roots_cand,
    const uint32_t *raw_pairs, const uint32_t *raw_t34, size_t num_cands)
{
    size_t c, blk;

    (void)get_prep_tables();
    mask_cand_normalize(m_all_out, zero_flag_out, h_cand, roots_cand,
                        inv_roots_cand, raw_pairs, raw_t34, num_cands);
    for (c = 0U; c < num_cands; c++) {
        const uint32_t *mc = m_all_out + c * PREP_MASK_SUBSETS_PER_CAND;
        for (blk = 0U; blk < PREP_NUM_BLOCKS; blk++) {
            size_t max_m = ((size_t)1U << k_blk_width[blk]) - 1U;
            size_t off = k_blk_off[blk];
            if (blk_zero_out != NULL) {
                blk_zero_out[c * PREP_NUM_BLOCKS + blk] =
                    block_all_zero_partial(mc + off, max_m);
            }
            if (blk_fac_out != NULL) {
                blk_fac_out[c * PREP_NUM_BLOCKS + blk] =
                    block_factor_partial(mc + off, off, max_m);
            }
        }
    }
}

void sieve_prep_local_w_from_y(uint32_t w_share_out[SIEVE_W],
                               const sieve_party_key_t *key,
                               const uint32_t y_share[SIEVE_Z])
{
    compute_w_from_y_share(w_share_out, &key->mat, y_share);
}

void sieve_prep_local_ltbits_decomp(
    uint32_t *score_sh_out, uint32_t *lt_sh_out, uint32_t *w1_sh_out,
    uint32_t *w0_sh_out, uint32_t s_hat, uint32_t u_lt_open,
    uint32_t u_w_open, uint32_t sw_sh, const uint32_t mc[128],
    const uint32_t pow23_sh[23], const uint32_t poww_sh[SIEVE_DELTA - 1U])
{
    const prep_tables_t *tbl = get_prep_tables();
    uint32_t l0_sh = 0U;
    uint32_t w1_s;

    ltbits_score_local(score_sh_out, &l0_sh, s_hat, mc);
    *lt_sh_out = ltbits_finish(l0_sh, u_lt_open, pow23_sh);
    w1_s = eval_shifted_poly(&tbl->lambda_shift[0][0], SIEVE_DELTA,
                             SIEVE_DELTA - 1U, u_w_open, poww_sh);
    *w1_sh_out = w1_s;
    *w0_sh_out = fq_sub((uint32_t)MLDSA_GAMMA2,
                        fq_mul(tbl->inv_delta, fq_sub(sw_sh, w1_s)));
}

void sieve_prep_nonce_flags_counts(size_t *dn_per_cand_out,
                                   size_t *priv_per_cand_out)
{
    const prep_tables_t *tbl = get_prep_tables();

    if (dn_per_cand_out != NULL) {
        *dn_per_cand_out = tbl->yplan.s3_dn + tbl->yplan.s4_dn;
    }
    if (priv_per_cand_out != NULL) {
        *priv_per_cand_out = tbl->yplan.s3_pr + tbl->yplan.s4_pr + 2U;
    }
}

int sieve_prep_local_nonce_flags(mpc_party_t *party, uint32_t *fm_out,
                                 uint32_t *fp_out, const uint32_t *h_y,
                                 const uint32_t *roots_y,
                                 const uint32_t *inv_roots_y, size_t cy,
                                 mpc_mask_pool_t *pool,
                                 const uint32_t *dn_r_pool,
                                 const uint32_t *dn_o_pool,
                                 mpc_transcript_t *tr)
{
    size_t dn_cur = 0U;

    (void)get_prep_tables();
    return nonce_flags_eval_standalone(party, fm_out, fp_out, h_y, roots_y,
                                       inv_roots_y, cy, pool, dn_r_pool,
                                       dn_o_pool, &dn_cur, tr);
}

int sieve_prep_local_compact_and_bundle(
    sieve_presig_bundle_t *bundle_out, uint32_t *omega_sh_out,
    const sieve_party_key_t *key, const uint32_t *u_rk,
    const uint32_t *pow_rk, const uint32_t *eps_sh, const uint32_t *vp_sh,
    const uint32_t *slot_masks_sh, const uint32_t *zero_2t_comp_sh,
    const uint32_t *slot_prods_sh, const uint32_t *omega_open,
    const uint32_t *pow_xi, const uint32_t *y_share,
    const uint32_t *w1_share, const uint32_t *u_mask_share,
    const uint32_t *zero_2t_share)
{
    const prep_tables_t *tbl = get_prep_tables();
    const uint32_t *p_poly = gate_get_threshold_poly((uint32_t)MLDSA_BETA);
    uint32_t *s_adj_hat =
        (uint32_t *)malloc(MLDSA_N * PREP_N_POLY * sizeof(uint32_t));
    uint32_t *e_sh =
        (uint32_t *)malloc(SIEVE_SLOTS * SIEVE_PREP_D * sizeof(uint32_t));
    uint32_t *e_hat = (uint32_t *)malloc(SIEVE_SLOTS * MLDSA_N *
                                         PREP_N_POLY * sizeof(uint32_t));
    uint32_t *y_ws = (uint32_t *)malloc((SIEVE_SLOTS + 1U) * SIEVE_PREP_D *
                                        sizeof(uint32_t));
    uint32_t *xi_powers =
        (uint32_t *)malloc(SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
    uint32_t g_hat[MLDSA_N];
    uint32_t g_time[MLDSA_N];
    size_t j, k_ntt, r_idx, h;
    int rc = SIEVE_PREP_ABORT;

    if (!p_poly || !s_adj_hat || !e_sh || !e_hat || !y_ws || !xi_powers) {
        goto done;
    }

    prep_compute_key_adj_ntt(s_adj_hat, key);
    prep_eval_attempt_indicators(e_sh, e_hat, u_rk, pow_rk, y_ws, tbl);
    prep_mode_v_local_attempt(omega_sh_out, e_sh, e_hat, eps_sh, vp_sh,
                              s_adj_hat, slot_masks_sh, zero_2t_comp_sh);

    bundle_out->consumed = 0;
    bundle_out->has_b5 = 0;
    bundle_out->d_w1 = key->t;
    memcpy(bundle_out->y_share, y_share, SIEVE_Z * sizeof(uint32_t));
    memcpy(bundle_out->w1_share, w1_share, SIEVE_W * sizeof(uint32_t));
    memcpy(bundle_out->u_mask_share, u_mask_share,
           SIEVE_Z * sizeof(uint32_t));
    memcpy(bundle_out->zero_2t_share, zero_2t_share,
           SIEVE_Z * sizeof(uint32_t));
    bundle_out->theta_share = 0U;
    memset(bundle_out->theta_u_share, 0,
           sizeof(bundle_out->theta_u_share));

    for (j = 0U; j < SIEVE_SLOTS; j++) {
        const uint32_t *smj = slot_masks_sh + j * PREP_SCALARS_PER_SLOT;
        const uint32_t *spj = slot_prods_sh + j * (MLDSA_N + 1U);
        const uint32_t *omj = omega_open + j * PREP_SCALARS_PER_SLOT;
        const uint32_t *pxi = pow_xi + j * SIEVE_GATE_DEG;

        xi_powers[j] = 1U;
        bundle_out->a_share[j] =
            paired_assemble(omj[0], smj[0], omj[1], smj[1], spj[0]);
        for (k_ntt = 0U; k_ntt < MLDSA_N; k_ntt++) {
            g_hat[k_ntt] =
                paired_assemble(omj[0], smj[0], omj[2U + k_ntt],
                                smj[2U + k_ntt], spj[1U + k_ntt]);
        }
        sieve_prep_invntt256(g_time, g_hat);
        for (r_idx = 0U; r_idx < MLDSA_N; r_idx++) {
            bundle_out->G_share[r_idx * SIEVE_SLOTS + j] = g_time[r_idx];
        }
        bundle_out->xi_share[j] = pxi[0];
        for (h = 1U; h <= SIEVE_GATE_DEG; h++) {
            xi_powers[h * SIEVE_SLOTS + j] = pxi[h - 1U];
        }
    }

    if (gate_convert_powers(bundle_out->H_share, p_poly, xi_powers,
                            SIEVE_GATE_DEG, SIEVE_SLOTS) == 0) {
        rc = SIEVE_PREP_OK;
    }

done:
    sieve_wipe(g_hat, sizeof(g_hat));
    sieve_wipe(g_time, sizeof(g_time));
    if (s_adj_hat != NULL) {
        sieve_wipe(s_adj_hat, MLDSA_N * PREP_N_POLY * sizeof(uint32_t));
        free(s_adj_hat);
    }
    if (e_sh != NULL) {
        sieve_wipe(e_sh, SIEVE_SLOTS * SIEVE_PREP_D * sizeof(uint32_t));
        free(e_sh);
    }
    if (e_hat != NULL) {
        sieve_wipe(e_hat,
                   SIEVE_SLOTS * MLDSA_N * PREP_N_POLY * sizeof(uint32_t));
        free(e_hat);
    }
    if (y_ws != NULL) {
        sieve_wipe(y_ws,
                   (SIEVE_SLOTS + 1U) * SIEVE_PREP_D * sizeof(uint32_t));
        free(y_ws);
    }
    if (xi_powers != NULL) {
        sieve_wipe(xi_powers, SIEVE_GATE_TABLE_LEN * sizeof(uint32_t));
        free(xi_powers);
    }
    return rc;
}
