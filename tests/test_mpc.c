/*
 * Unit and adversarial fault-injection tests for the honest-majority
 * arithmetic MPC backend (`src/mpc/`) over F_q and F_{q^4}:
 *   - Algebraic verification of F_{q^4} = F_q[X] / (X^4 - 5)
 * irreducibility, field axioms, coset NTT interpolation, and barycentric
 * evaluation.
 *   - Random, zero, and double sharings (degrees t, 2t, n - 1) and
 * uniformity sanity checks for n in {3, 5, 7, 15}, t = (n - 1) / 2, and n
 * > 2t + 1.
 *   - Direct, king, two-round batched, and re-randomized openings, plus
 * coin tossing and share-inconsistency detection (including t_corrupt <
 * t).
 *   - Batched F_{q^4} degree/zero checks catching wrong-degree and
 * non-zero constant dealings.
 *   - King-coordinated multiplication, Damgard-Nielsen public-scalar
 *     multiplication, and arbitrary-length inner products.
 *   - Goyal-Song batched verification accepting honest executions and
 *     rejecting additive errors injected at every protocol and verifier
 * step.
 *   - End-to-end TCP transport test over `src/net/` via
 * `mpc_net_adapter_t`.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "mpc/mpc_internal.h"
#include "test_util.h"

/* -------------------------------------------------------------------------
 */
/* 1. Extension field F_{q^4} and interpolation kernel tests */
/* -------------------------------------------------------------------------
 */

static fq4_t rand_fq4_test(uint64_t *st)
{
    fq4_t r;
    r.c[0] = test_rand_fq_edge(st);
    r.c[1] = test_rand_fq_edge(st);
    r.c[2] = test_rand_fq_edge(st);
    r.c[3] = test_rand_fq_edge(st);
    return r;
}

static void test_fq4_and_interp(void)
{
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t i;

    TEST_ASSERT(fq4_verify_irreducible() == 1,
                "X^4 - 5 must be verified irreducible over F_q");

    for (i = 0U; i < 500U; i++) {
        fq4_t a = rand_fq4_test(&rng);
        fq4_t b = rand_fq4_test(&rng);
        fq4_t c = rand_fq4_test(&rng);
        fq4_t lhs = fq4_mul(a, fq4_add(b, c));
        fq4_t rhs = fq4_add(fq4_mul(a, b), fq4_mul(a, c));
        TEST_ASSERT(fq4_eq(lhs, rhs), "fq4 distributivity");
        TEST_ASSERT(fq4_eq(fq4_mul(a, b), fq4_mul(b, a)),
                    "fq4 commutativity");
        TEST_ASSERT(
            fq4_eq(fq4_mul(fq4_mul(a, b), c), fq4_mul(a, fq4_mul(b, c))),
            "fq4 associativity");
        TEST_ASSERT(fq4_eq(fq4_sub(fq4_add(a, b), b), a), "fq4 add/sub");

        if (!fq4_is_zero(a)) {
            fq4_t inv_a = fq4_inv(a);
            TEST_ASSERT(fq4_eq(fq4_mul(a, inv_a), fq4_one()),
                        "fq4 multiplicative inverse");
        }
    }
    TEST_ASSERT(fq4_is_zero(fq4_inv(fq4_zero())), "fq4_inv(0) == 0");

    /* Verify coset NTT interpolation/extrapolation against direct Horner.
     */
    {
        size_t kappa = 16U;
        size_t vlen = 11U;
        uint32_t nodes[31];
        uint32_t evals[16U * 11U];
        uint32_t coeffs[16U * 11U];
        uint32_t ext[15U * 11U];
        size_t j, u, lane;

        fq_coset_nodes(nodes, NULL, kappa);
        for (i = 0U; i < kappa * vlen; i++) {
            evals[i] = test_rand_fq(&rng);
        }
        TEST_ASSERT(
            fq_coset_interp_extrap(ext, coeffs, evals, kappa, vlen) == 0,
            "coset NTT interp/extrap");

        for (j = 0U; j < 2U * kappa - 1U; j++) {
            uint32_t x = nodes[j];
            for (lane = 0U; lane < vlen; lane++) {
                uint32_t acc = 0U;
                uint32_t got = (j < kappa)
                                   ? evals[j * vlen + lane]
                                   : ext[(j - kappa) * vlen + lane];
                for (u = kappa; u > 0U; u--) {
                    acc = fq_add(fq_mul(acc, x),
                                 coeffs[(u - 1U) * vlen + lane]);
                }
                TEST_ASSERT(acc == got,
                            "coset NTT matches polynomial eval");
            }
        }
    }
}

/* -------------------------------------------------------------------------
 */
/* Test harness helpers for multi-party in-process simulation */
/* -------------------------------------------------------------------------
 */

typedef struct {
    size_t n;
    size_t t;
    mpc_sim_shared_t *sim;
    mpc_sim_endpoint_t *eps;
    mpc_party_t *parties;
} sim_fixture_t;

static void fixture_init(sim_fixture_t *fx, size_t n, size_t t,
                         uint64_t seed_tag)
{
    size_t i;
    memset(fx, 0, sizeof(*fx));
    fx->n = n;
    fx->t = t;
    fx->eps = (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    fx->parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    TEST_ASSERT(fx->eps != NULL && fx->parties != NULL, "alloc fixture");
    TEST_ASSERT(mpc_sim_init(&fx->sim, fx->eps, n, 4096U, 0) == MPC_OK,
                "mpc_sim_init");
    for (i = 0U; i < n; i++) {
        uint8_t seed[32];
        size_t b;
        for (b = 0U; b < 32U; b++) {
            seed[b] = (uint8_t)((seed_tag >> ((b & 7U) * 8U)) ^
                                (uint64_t)(i * 37U + b * 13U + 1U));
        }
        TEST_ASSERT(mpc_party_init_bench_seed(&fx->parties[i], n, t, i,
                                              NULL, &fx->eps[i].transport,
                                              seed) == MPC_OK,
                    "mpc_party_init_bench_seed");
    }
}

static void fixture_free(sim_fixture_t *fx)
{
    size_t i;
    for (i = 0U; i < fx->n; i++) {
        mpc_party_free(&fx->parties[i]);
    }
    mpc_sim_free(fx->sim);
    free(fx->eps);
    free(fx->parties);
}

/* -------------------------------------------------------------------------
 */
/* 2. Random, zero, and double sharings + uniformity + degree checks */
/* -------------------------------------------------------------------------
 */

typedef struct {
    size_t count;
    uint32_t *rand_t;
    uint32_t *rand_2t;
    uint32_t *zero_t;
    uint32_t *zero_2t;
    uint32_t *zero_n1;
    uint32_t *dbl_t;
    uint32_t *dbl_n1;
    uint32_t *dbl2_t;
    uint32_t *dbl2_2t;
} sharing_job_t;

static int worker_sharings(mpc_party_t *p, void *varg)
{
    sharing_job_t *j = (sharing_job_t *)varg;
    mpc_party_set_record_dealings(p, 1);
    if (mpc_rand_sharings(p, j->rand_t, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_rand_sharings_2t(p, j->rand_2t, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_zero_sharings_t(p, j->zero_t, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_zero_sharings_2t(p, j->zero_2t, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_zero_sharings_n1(p, j->zero_n1, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_double_sharings(p, j->dbl_t, j->dbl_n1, j->count) != MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_double_sharings_2t(p, j->dbl2_t, j->dbl2_2t, j->count) !=
        MPC_OK) {
        return MPC_ABORT;
    }
    if (mpc_degree_check_recorded(p) != MPC_OK) {
        return MPC_ABORT;
    }
    mpc_party_set_record_dealings(p, 0);
    return MPC_OK;
}

static void test_sharings_for_nt(size_t n, size_t t)
{
    const size_t m = 2048U;
    sim_fixture_t fx;
    sharing_job_t jobs[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *ptrs_a[SHAMIR_MAX_PARTIES];
    const uint32_t *ptrs_b[SHAMIR_MAX_PARTIES];
    uint32_t *rec_a = (uint32_t *)malloc(m * sizeof(uint32_t));
    uint32_t *rec_b = (uint32_t *)malloc(m * sizeof(uint32_t));
    size_t i, k;

    TEST_ASSERT(rec_a != NULL && rec_b != NULL, "alloc rec");
    fixture_init(&fx, n, t, 0xA1B2C3D4ULL + n * 100U + t);

    for (i = 0U; i < n; i++) {
        jobs[i].count = m;
        jobs[i].rand_t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].rand_2t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].zero_t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].zero_2t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].zero_n1 = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].dbl_t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].dbl_n1 = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].dbl2_t = (uint32_t *)malloc(m * sizeof(uint32_t));
        jobs[i].dbl2_2t = (uint32_t *)malloc(m * sizeof(uint32_t));
        arg_ptrs[i] = &jobs[i];
    }

    TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_sharings,
                            arg_ptrs, NULL) == MPC_OK,
                "honest sharing generation + batched degree check");

    /* 1. Random degree-t sharings: consistency + uniformity sanity. */
    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].rand_t;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_t,
                                           ptrs_a, m) == 0,
                "rand_t degree-t consistent");
    {
        uint64_t sum = 0ULL;
        size_t bins[16] = {0};
        size_t odd_cnt = 0U;
        double mean;
        double expected = (double)(FQ_Q - 1U) / 2.0;
        for (k = 0U; k < m; k++) {
            sum += rec_a[k];
            bins[(rec_a[k] * 16ULL) / FQ_Q]++;
            odd_cnt += (rec_a[k] & 1U);
        }
        mean = (double)sum / (double)m;
        TEST_ASSERT(fabs(mean - expected) < expected * 0.08,
                    "rand_t mean close to (q - 1) / 2");
        TEST_ASSERT(odd_cnt > m / 3U && odd_cnt < (2U * m) / 3U,
                    "rand_t parity balanced");
        for (k = 0U; k < 16U; k++) {
            TEST_ASSERT(bins[k] > m / 32U && bins[k] < (3U * m) / 16U,
                        "rand_t 16-bin histogram balanced");
        }
    }

    /* 2. Random degree-2t sharings: degree <= 2t, not degree <= t. */
    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].rand_2t;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_2t,
                                           ptrs_a, m) == 0,
                "rand_2t degree-2t consistent");
    TEST_ASSERT(
        !shamir_check_consistent(&fx.parties[0].parity_t, ptrs_a, m),
        "rand_2t has degree > t");

    /* 3. Zero sharings of degrees t, 2t, and n - 1 all reconstruct to 0.
     */
    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].zero_t;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_t,
                                           ptrs_a, m) == 0,
                "zero_t consistent");
    for (k = 0U; k < m; k++) {
        TEST_ASSERT(rec_a[k] == 0U, "zero_t == 0");
    }

    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].zero_2t;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_2t,
                                           ptrs_a, m) == 0,
                "zero_2t consistent");
    for (k = 0U; k < m; k++) {
        TEST_ASSERT(rec_a[k] == 0U, "zero_2t == 0");
    }

    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].zero_n1;
    }
    fq_vec_lincomb(rec_a, fx.parties[0].lambda_all, ptrs_a, n, m);
    for (k = 0U; k < m; k++) {
        TEST_ASSERT(rec_a[k] == 0U, "zero_n1 == 0");
    }

    /* 4. Double sharings (t, n - 1) and (t, 2t): matching constant terms.
     */
    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].dbl_t;
        ptrs_b[i] = jobs[i].dbl_n1;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_t,
                                           ptrs_a, m) == 0,
                "dbl_t degree-t consistent");
    fq_vec_lincomb(rec_b, fx.parties[0].lambda_all, ptrs_b, n, m);
    test_assert_vec_eq(rec_b, rec_a, m, "double (t, n-1) secret equality");

    for (i = 0U; i < n; i++) {
        ptrs_a[i] = jobs[i].dbl2_t;
        ptrs_b[i] = jobs[i].dbl2_2t;
    }
    TEST_ASSERT(shamir_reconstruct_checked(rec_a, &fx.parties[0].parity_t,
                                           ptrs_a, m) == 0,
                "dbl2_t degree-t consistent");
    TEST_ASSERT(shamir_reconstruct_checked(rec_b, &fx.parties[0].parity_2t,
                                           ptrs_b, m) == 0,
                "dbl2_2t degree-2t consistent");
    test_assert_vec_eq(rec_b, rec_a, m, "double (t, 2t) secret equality");

    for (i = 0U; i < n; i++) {
        free(jobs[i].rand_t);
        free(jobs[i].rand_2t);
        free(jobs[i].zero_t);
        free(jobs[i].zero_2t);
        free(jobs[i].zero_n1);
        free(jobs[i].dbl_t);
        free(jobs[i].dbl_n1);
        free(jobs[i].dbl2_t);
        free(jobs[i].dbl2_2t);
    }
    free(rec_a);
    free(rec_b);
    fixture_free(&fx);
}

/* -------------------------------------------------------------------------
 */
/* 3. Degree check catches wrong-degree and wrong-constant dealings */
/* -------------------------------------------------------------------------
 */

typedef struct {
    const uint32_t *dealt_row[SHAMIR_MAX_PARTIES];
    size_t counts[SHAMIR_MAX_PARTIES];
    size_t deg;
    int is_zero;
} degcheck_job_t;

static int worker_degcheck(mpc_party_t *p, void *varg)
{
    degcheck_job_t *j = (degcheck_job_t *)varg;
    return mpc_degree_check_class(p, j->dealt_row, j->counts, j->deg,
                                  j->is_zero);
}

static void test_degree_check_adversarial_reps(size_t n, size_t t,
                                               size_t v_reps)
{
    const size_t s_cnt = 24U;
    uint64_t exp_mask = (1ULL << v_reps) - 1ULL;
    sim_fixture_t fx;
    /* table[dealer][recipient][s] */
    uint32_t *table = (uint32_t *)calloc(n * n * s_cnt, sizeof(uint32_t));
    uint32_t *sh_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t secrets[24];
    degcheck_job_t jobs[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    uint64_t rng = 0x55AA77CC11223344ULL + n + 131ULL * v_reps;
    size_t d, r, s;

    TEST_ASSERT(table != NULL, "alloc degcheck table");
    fixture_init(&fx, n, t, 0x99887766ULL + n + 17ULL * v_reps);
    for (r = 0U; r < n; r++) {
        TEST_ASSERT(
            mpc_party_set_verify_reps(&fx.parties[r], v_reps) == MPC_OK,
            "set verify_reps on party");
    }

    /* 1. Honest degree-t dealings pass in exact 4 rounds. */
    for (d = 0U; d < n; d++) {
        uint8_t seed[32] = {0};
        seed[0] = (uint8_t)(d + 1U);
        seed[1] = (uint8_t)n;
        for (s = 0U; s < s_cnt; s++) {
            secrets[s] = test_rand_fq(&rng);
        }
        for (r = 0U; r < n; r++) {
            sh_ptrs[r] = table + (d * n + r) * s_cnt;
        }
        TEST_ASSERT(
            shamir_share_gen(sh_ptrs, secrets, fx.parties[0].parties, n, t,
                             s_cnt, seed) == 0,
            "honest deal gen");
    }

    for (r = 0U; r < n; r++) {
        mpc_party_reset_stats(&fx.parties[r]);
        for (d = 0U; d < n; d++) {
            jobs[r].dealt_row[d] = table + (d * n + r) * s_cnt;
            jobs[r].counts[d] = s_cnt;
        }
        jobs[r].deg = t;
        jobs[r].is_zero = 0;
        arg_ptrs[r] = &jobs[r];
    }

    TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_degcheck,
                            arg_ptrs, NULL) == MPC_OK,
                "honest batched degree check passes");
    for (r = 0U; r < n; r++) {
        TEST_ASSERT(fx.parties[r].rounds_executed == 4U,
                    "batched degree check executes exact 4 rounds");
        TEST_ASSERT(fx.parties[r].last_degcheck_fail_mask == 0ULL,
                    "honest degree check has zero fail mask");
    }

    /* 2. Add c_{t+1} * alpha_r^{t+1} to dealer 0 slot 11 -> every instance
     * rejects. */
    {
        uint32_t lead = 424242U;
        for (r = 0U; r < n; r++) {
            uint32_t x = (uint32_t)fx.parties[0].parties[r];
            uint32_t xp = 1U;
            size_t k;
            for (k = 0U; k <= t; k++) {
                xp = fq_mul(xp, x);
            }
            table[r * s_cnt + 11U] =
                fq_add(table[r * s_cnt + 11U], fq_mul(lead, xp));
        }
    }
    mpc_sim_reset(fx.sim);
    TEST_ASSERT(
        mpc_sim_run(fx.sim, fx.parties, n, worker_degcheck, arg_ptrs,
                    NULL) == MPC_ABORT,
        "batched degree check must reject a degree-(t+1) polynomial");
    for (r = 0U; r < n; r++) {
        TEST_ASSERT(fx.parties[r].last_degcheck_fail_mask == exp_mask,
                    "every degree-check instance rejects wrong degree");
    }

    /* 3. Zero-constant violation: valid degree-t poly with p(0) != 0 ->
     * every instance rejects. */
    mpc_sim_reset(fx.sim);
    memset(secrets, 0, sizeof(secrets));
    for (d = 0U; d < n; d++) {
        uint8_t seed[32] = {0};
        seed[0] = (uint8_t)(d + 51U);
        for (r = 0U; r < n; r++) {
            sh_ptrs[r] = table + (d * n + r) * s_cnt;
        }
        secrets[7] = (d == n - 1U) ? 1337U : 0U;
        TEST_ASSERT(
            shamir_share_gen(sh_ptrs, secrets, fx.parties[0].parties, n, t,
                             s_cnt, seed) == 0,
            "zero deal gen");
    }
    for (r = 0U; r < n; r++) {
        jobs[r].is_zero = 1;
    }
    TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_degcheck,
                            arg_ptrs, NULL) == MPC_ABORT,
                "batched zero check must reject non-zero constant term");
    for (r = 0U; r < n; r++) {
        TEST_ASSERT(fx.parties[r].last_degcheck_fail_mask == exp_mask,
                    "every degree-check instance rejects non-zero secret");
    }

    free(table);
    fixture_free(&fx);
}

static void test_degree_check_adversarial(size_t n, size_t t)
{
    test_degree_check_adversarial_reps(n, t, 1U);
    test_degree_check_adversarial_reps(n, t, 2U);
}

/* -------------------------------------------------------------------------
 */
/* 4. Openings (direct, rerand, king, batched) & coin tossing */
/* -------------------------------------------------------------------------
 */

typedef struct {
    int mode;
    size_t count;
    const uint32_t *in_shares;
    uint32_t *out_vals;
} open_job_t;

static int worker_open(mpc_party_t *p, void *varg)
{
    open_job_t *j = (open_job_t *)varg;
    if (j->mode == 0) {
        return mpc_open_direct(p, j->out_vals, j->in_shares, j->count);
    }
    if (j->mode == 1) {
        return mpc_open_rerand(p, j->out_vals, j->in_shares, NULL,
                               j->count);
    }
    if (j->mode == 2) {
        return mpc_open_king(p, j->out_vals, j->in_shares, j->count);
    }
    if (j->mode == 3) {
        return mpc_open_batch(p, j->out_vals, j->in_shares, j->count, 0,
                              NULL);
    }
    if (j->mode == 4) {
        return mpc_open_batch(p, j->out_vals, j->in_shares, j->count, 1,
                              NULL);
    }
    return mpc_coin_fq(p, j->out_vals, NULL, j->count);
}

static void test_openings_and_coins(size_t n, size_t t)
{
    const size_t cnt = 37U;
    sim_fixture_t fx;
    uint32_t secrets[37];
    uint32_t shares_buf[SHAMIR_MAX_PARTIES][37];
    uint32_t *sh_ptrs[SHAMIR_MAX_PARTIES];
    uint32_t outs[SHAMIR_MAX_PARTIES][37];
    open_job_t jobs[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    uint8_t seed[32] = {9, 8, 7, 6, 5};
    uint64_t rng = 0xCAFEBABE1234ULL + n;
    size_t i;
    int mode;

    fixture_init(&fx, n, t, 0x33445566ULL + n);
    for (i = 0U; i < cnt; i++) {
        secrets[i] = test_rand_fq(&rng);
    }
    for (i = 0U; i < n; i++) {
        sh_ptrs[i] = shares_buf[i];
        jobs[i].count = cnt;
        jobs[i].in_shares = shares_buf[i];
        jobs[i].out_vals = outs[i];
        arg_ptrs[i] = &jobs[i];
    }
    TEST_ASSERT(shamir_share_gen(sh_ptrs, secrets, fx.parties[0].parties,
                                 n, t, cnt, seed) == 0,
                "share_gen for openings");

    /* Honest modes: direct, rerand, king, batch, batch+rerand. */
    for (mode = 0; mode <= 4; mode++) {
        mpc_sim_reset(fx.sim);
        for (i = 0U; i < n; i++) {
            jobs[i].mode = mode;
            memset(outs[i], 0, sizeof(outs[i]));
        }
        TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_open,
                                arg_ptrs, NULL) == MPC_OK,
                    "honest opening succeeds");
        for (i = 0U; i < n; i++) {
            test_assert_vec_eq(outs[i], secrets, cnt, "opened == secrets");
        }
    }

    /* Coin tossing: all parties agree on identical coins. */
    mpc_sim_reset(fx.sim);
    for (i = 0U; i < n; i++) {
        jobs[i].mode = 5;
        memset(outs[i], 0, sizeof(outs[i]));
    }
    TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_open, arg_ptrs,
                            NULL) == MPC_OK,
                "honest coin tossing succeeds");
    for (i = 1U; i < n; i++) {
        test_assert_vec_eq(outs[i], outs[0], cnt,
                           "all parties agree on coins");
    }

    /* Corrupt 1 party (t_Q = 1 <= t, so t_Q < t for n >= 5) AND t_Q = t
     * parties in direct, king, and batched openings: must detect & abort!
     */
    if (n >= 2U * t + 1U) {
        size_t t_q_cases[2];
        size_t ci;
        t_q_cases[0] = 1U;
        t_q_cases[1] = t;
        for (ci = 0U; ci < 2U; ci++) {
            size_t t_q = t_q_cases[ci];
            size_t c_idx;

            /* Direct opening with t_q corrupted shares. */
            mpc_sim_reset(fx.sim);
            for (c_idx = 0U; c_idx < t_q; c_idx++) {
                mpc_corrupt_rule_t rule = {0};
                rule.kind = SIM_CORRUPT_ADD_SHARE;
                rule.round = 0U;
                rule.sender_idx = c_idx;
                rule.target_idx = -1;
                rule.payload_offset = 0U;
                rule.num_elems = cnt;
                rule.index = 5U;
                rule.delta = (uint32_t)(19U + c_idx);
                TEST_ASSERT(mpc_sim_add_corrupt(fx.sim, &rule) == MPC_OK,
                            "add corrupt direct");
            }
            for (i = 0U; i < n; i++) {
                jobs[i].mode = 0;
            }
            TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_open,
                                    arg_ptrs, NULL) == MPC_ABORT,
                        "direct open detects inconsistent shares");

            /* Batched opening Round 1 and Round 2 share corruption. */
            {
                size_t b_op = (cnt + t) / (t + 1U);
                size_t bad_round;
                for (bad_round = 0U; bad_round < 2U; bad_round++) {
                    mpc_corrupt_rule_t rule = {0};
                    mpc_sim_reset(fx.sim);
                    rule.kind = SIM_CORRUPT_ADD_SHARE;
                    rule.round = bad_round;
                    rule.sender_idx = 0U;
                    rule.target_idx = -1;
                    rule.payload_offset = 0U;
                    rule.num_elems = b_op;
                    rule.index = 0U;
                    rule.delta = 777U;
                    TEST_ASSERT(
                        mpc_sim_add_corrupt(fx.sim, &rule) == MPC_OK,
                        "add corrupt batch");
                    for (i = 0U; i < n; i++) {
                        jobs[i].mode = 3;
                    }
                    TEST_ASSERT(
                        mpc_sim_run(fx.sim, fx.parties, n, worker_open,
                                    arg_ptrs, NULL) == MPC_ABORT,
                        "batched open detects Round 1/2 corruption");
                }
            }

            /* King opening Round 1 share corruption. */
            {
                mpc_corrupt_rule_t rule = {0};
                size_t k0_cnt = (cnt - 1U) / n + 1U;
                mpc_sim_reset(fx.sim);
                rule.kind = SIM_CORRUPT_ADD_SHARE;
                rule.round = 0U;
                rule.sender_idx = 1U;
                rule.target_idx = 0;
                rule.payload_offset = 0U;
                rule.num_elems = k0_cnt;
                rule.index = 0U;
                rule.delta = 12345U;
                TEST_ASSERT(mpc_sim_add_corrupt(fx.sim, &rule) == MPC_OK,
                            "add corrupt king");
                for (i = 0U; i < n; i++) {
                    jobs[i].mode = 2;
                }
                TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_open,
                                        arg_ptrs, NULL) == MPC_ABORT,
                            "king open detects inconsistent share");
            }
        }
    }

    fixture_free(&fx);
}

/* -------------------------------------------------------------------------
 */
/* 5. Multiplication, Inner Products, DN Gates, and Batched Verification */
/* -------------------------------------------------------------------------
 */

typedef struct {
    size_t mul_cnt;
    const uint32_t *x_sh;
    const uint32_t *y_sh;
    uint32_t *z_sh;

    size_t ip_cnt;
    const size_t *ip_lens;
    const uint32_t *ip_x;
    const uint32_t *ip_y;
    uint32_t *ip_z;

    size_t dn_cnt;
    const uint32_t *dn_x;
    const uint32_t *dn_y;
    uint32_t *dn_z;

    size_t kappa;
    int corrupt_consistent_z_shift;
    uint32_t z_shift_share;
    uint64_t mul_only_bytes;
    uint64_t ip_only_bytes;
} mul_verify_job_t;

static int worker_mul_verify(mpc_party_t *p, void *varg)
{
    mul_verify_job_t *j = (mul_verify_job_t *)varg;
    mpc_mask_pool_t pool_mul;
    mpc_mask_pool_t pool_ip;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
    size_t total_vec = j->mul_cnt + j->dn_cnt;
    size_t g;
    int rc = MPC_ABORT;

    for (g = 0U; g < j->ip_cnt; g++) {
        total_vec += j->ip_lens[g];
    }

    if (mpc_transcript_init(&tr, p->n,
                            j->mul_cnt + j->ip_cnt + j->dn_cnt + 4U,
                            total_vec + 4U) != MPC_OK) {
        return MPC_ABORT;
    }

    /* Pre-generate pools before the multiplication/verification rounds so
     * round indices of each step are deterministic for fault injection. */
    if (mpc_mask_pool_gen(p, &pool_mul, j->mul_cnt) != MPC_OK) {
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }
    if (j->ip_cnt > 0U) {
        if (mpc_mask_pool_gen(p, &pool_ip, j->ip_cnt) != MPC_OK) {
            mpc_mask_pool_free(&pool_mul);
            mpc_transcript_free(&tr);
            return MPC_ABORT;
        }
    } else {
        memset(&pool_ip, 0, sizeof(pool_ip));
    }

    if (mpc_verify_pool_gen(p, &vpool, total_vec, j->kappa, 1) != MPC_OK) {
        mpc_mask_pool_free(&pool_mul);
        mpc_mask_pool_free(&pool_ip);
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }

    /* Reset round counters right before the evaluated multiplication
     * rounds! */
    mpc_party_reset_stats(p);

    /* Rounds 0..1: private king multiplications. */
    if (mpc_mul_batch(p, j->z_sh, j->x_sh, j->y_sh, j->mul_cnt, &pool_mul,
                      &tr) != MPC_OK) {
        goto done;
    }
    j->mul_only_bytes = p->total_bytes_sent;

    if (j->corrupt_consistent_z_shift) {
        tr.z_vec[3] = fq_add(tr.z_vec[3], j->z_shift_share);
    }

    /* Rounds 2..3 (if ip_cnt > 0): inner products with 1-mult comm cost.
     */
    if (j->ip_cnt > 0U) {
        uint64_t b0 = p->total_bytes_sent;
        if (mpc_inner_product_batch(p, j->ip_z, j->ip_x, j->ip_y,
                                    j->ip_lens, j->ip_cnt, &pool_ip,
                                    &tr) != MPC_OK) {
            goto done;
        }
        j->ip_only_bytes = p->total_bytes_sent - b0;
    }

    /* Next rounds (if dn_cnt > 0): public-scalar DN multiplications. */
    if (j->dn_cnt > 0U) {
        if (mpc_mul_dn_batch(p, j->dn_z, NULL, j->dn_x, j->dn_y, j->dn_cnt,
                             NULL, NULL, &tr) != MPC_OK) {
            goto done;
        }
    }

    /* Final 4 + 2*L_red rounds: Goyal-Song verification over F_{q^4}. */
    rc = mpc_verify(p, &tr, j->kappa, &vpool);

done:
    mpc_verify_pool_free(&vpool);
    mpc_mask_pool_free(&pool_mul);
    mpc_mask_pool_free(&pool_ip);
    mpc_transcript_free(&tr);
    return rc;
}

static void test_mul_ip_and_verification_reps(size_t n, size_t t,
                                              size_t v_reps)
{
    const size_t mul_cnt = 48U;
    static const size_t ip_lens[6] = {1U, 4U, 13U, 32U, 64U, 100U};
    const size_t ip_cnt = 6U;
    const size_t dn_cnt = 12U;
    uint64_t exp_mask = (1ULL << v_reps) - 1ULL;
    size_t ip_total = 0U;
    sim_fixture_t fx;
    uint64_t rng = 0x7711223344556688ULL + n * 17U + t + 97ULL * v_reps;

    uint32_t x_sec[48], y_sec[48], z_exp[48], z_rec[48];
    uint32_t *x_sh = (uint32_t *)calloc(n * mul_cnt, sizeof(uint32_t));
    uint32_t *y_sh = (uint32_t *)calloc(n * mul_cnt, sizeof(uint32_t));
    uint32_t *z_sh = (uint32_t *)calloc(n * mul_cnt, sizeof(uint32_t));

    uint32_t ipx_sec[214], ipy_sec[214], ipz_exp[6], ipz_rec[6];
    uint32_t *ipx_sh = (uint32_t *)calloc(n * 214U, sizeof(uint32_t));
    uint32_t *ipy_sh = (uint32_t *)calloc(n * 214U, sizeof(uint32_t));
    uint32_t *ipz_sh = (uint32_t *)calloc(n * ip_cnt, sizeof(uint32_t));

    uint32_t dnx_sec[12], dny_sec[12], dnz_exp[12], dnz_rec[12];
    uint32_t *dnx_sh = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    uint32_t *dny_sh = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    uint32_t *dnz_sh = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));

    uint32_t shift_sec = 987654U;
    uint32_t shift_sh[SHAMIR_MAX_PARTIES];

    uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *cptrs[SHAMIR_MAX_PARTIES];
    mul_verify_job_t jobs[SHAMIR_MAX_PARTIES];
    void *arg_ptrs[SHAMIR_MAX_PARTIES];
    uint8_t seed[32] = {0};
    size_t i, g, off;

    for (g = 0U; g < ip_cnt; g++) {
        ip_total += ip_lens[g];
    }

    fixture_init(&fx, n, t, 0xABCDEF01ULL + n * 31U + t + 53ULL * v_reps);
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(
            mpc_party_set_verify_reps(&fx.parties[i], v_reps) == MPC_OK,
            "set verify_reps on party");
    }

    for (g = 0U; g < mul_cnt; g++) {
        x_sec[g] = test_rand_fq_edge(&rng);
        y_sec[g] = test_rand_fq_edge(&rng);
        z_exp[g] = fq_mul(x_sec[g], y_sec[g]);
    }
    for (g = 0U; g < ip_total; g++) {
        ipx_sec[g] = test_rand_fq(&rng);
        ipy_sec[g] = test_rand_fq(&rng);
    }
    off = 0U;
    for (g = 0U; g < ip_cnt; g++) {
        ipz_exp[g] = fq_vec_dot(ipx_sec + off, ipy_sec + off, ip_lens[g]);
        off += ip_lens[g];
    }
    for (g = 0U; g < dn_cnt; g++) {
        dnx_sec[g] = test_rand_fq(&rng);
        dny_sec[g] = test_rand_fq(&rng);
        dnz_exp[g] = fq_mul(dnx_sec[g], dny_sec[g]);
    }

    seed[0] = 1U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = x_sh + i * mul_cnt;
    }
    shamir_share_gen(ptrs, x_sec, fx.parties[0].parties, n, t, mul_cnt,
                     seed);

    seed[0] = 2U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = y_sh + i * mul_cnt;
    }
    shamir_share_gen(ptrs, y_sec, fx.parties[0].parties, n, t, mul_cnt,
                     seed);

    seed[0] = 3U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = ipx_sh + i * 214U;
    }
    shamir_share_gen(ptrs, ipx_sec, fx.parties[0].parties, n, t, ip_total,
                     seed);

    seed[0] = 4U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = ipy_sh + i * 214U;
    }
    shamir_share_gen(ptrs, ipy_sec, fx.parties[0].parties, n, t, ip_total,
                     seed);

    seed[0] = 5U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = dnx_sh + i * dn_cnt;
    }
    shamir_share_gen(ptrs, dnx_sec, fx.parties[0].parties, n, t, dn_cnt,
                     seed);

    seed[0] = 6U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = dny_sh + i * dn_cnt;
    }
    shamir_share_gen(ptrs, dny_sec, fx.parties[0].parties, n, t, dn_cnt,
                     seed);

    seed[0] = 7U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = &shift_sh[i];
    }
    shamir_share_gen(ptrs, &shift_sec, fx.parties[0].parties, n, t, 1U,
                     seed);

    for (i = 0U; i < n; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        jobs[i].mul_cnt = mul_cnt;
        jobs[i].x_sh = x_sh + i * mul_cnt;
        jobs[i].y_sh = y_sh + i * mul_cnt;
        jobs[i].z_sh = z_sh + i * mul_cnt;
        jobs[i].ip_cnt = ip_cnt;
        jobs[i].ip_lens = ip_lens;
        jobs[i].ip_x = ipx_sh + i * 214U;
        jobs[i].ip_y = ipy_sh + i * 214U;
        jobs[i].ip_z = ipz_sh + i * ip_cnt;
        jobs[i].dn_cnt = dn_cnt;
        jobs[i].dn_x = dnx_sh + i * dn_cnt;
        jobs[i].dn_y = dny_sh + i * dn_cnt;
        jobs[i].dn_z = dnz_sh + i * dn_cnt;
        /* Coset-NTT path with L_red = 2 reductions. */
        jobs[i].kappa = 16U;
        jobs[i].z_shift_share = shift_sh[i];
        arg_ptrs[i] = &jobs[i];
    }

    /* A. Honest execution (coset-NTT kappa = 16 and non-power-of-2 kappa =
     * 7). */
    TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_mul_verify,
                            arg_ptrs, NULL) == MPC_OK,
                "honest mul + inner products + DN + verify (kappa=16)");
    for (i = 0U; i < n; i++) {
        /* 2 mul + 2 ip + 4 dn + 8 verify (L_red = 2) = 16 rounds after
         * stats reset. */
        TEST_ASSERT(fx.parties[i].rounds_executed == 16U,
                    "honest mul+ip+dn+verify round count unchanged");
        TEST_ASSERT(fx.parties[i].last_verify_fail_mask == 0ULL,
                    "honest verification fail mask is zero");
    }

    for (i = 0U; i < n; i++) {
        cptrs[i] = z_sh + i * mul_cnt;
    }
    TEST_ASSERT(shamir_reconstruct_checked(z_rec, &fx.parties[0].parity_t,
                                           cptrs, mul_cnt) == 0,
                "mul output degree-t consistent");
    test_assert_vec_eq(z_rec, z_exp, mul_cnt, "mul output correctness");

    for (i = 0U; i < n; i++) {
        cptrs[i] = ipz_sh + i * ip_cnt;
    }
    TEST_ASSERT(shamir_reconstruct_checked(
                    ipz_rec, &fx.parties[0].parity_t, cptrs, ip_cnt) == 0,
                "ip output degree-t consistent");
    test_assert_vec_eq(ipz_rec, ipz_exp, ip_cnt, "ip output correctness");

    for (i = 0U; i < n; i++) {
        cptrs[i] = dnz_sh + i * dn_cnt;
    }
    TEST_ASSERT(shamir_reconstruct_checked(
                    dnz_rec, &fx.parties[0].parity_t, cptrs, dn_cnt) == 0,
                "DN mul output degree-t consistent");
    test_assert_vec_eq(dnz_rec, dnz_exp, dn_cnt,
                       "DN mul output correctness");

    /* Verify inner-product wire cost == scalar-mul wire cost for equal
     * gate count! */
    {
        mpc_sim_reset(fx.sim);
        for (i = 0U; i < n; i++) {
            jobs[i].mul_cnt = ip_cnt;
            /* Also exercises non-power-of-two kappa. */
            jobs[i].kappa = 7U;
        }
        TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_mul_verify,
                                arg_ptrs, NULL) == MPC_OK,
                    "honest mul + ip + verify (kappa=7)");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                jobs[i].ip_only_bytes == jobs[i].mul_only_bytes,
                "inner product comm bytes == single mul comm bytes");
            jobs[i].mul_cnt = mul_cnt;
            jobs[i].kappa = 16U;
        }
    }

    /*
     * B. Adversarial error injection at EVERY step of multiplication,
     * inner products, DN scalar broadcast, and Goyal-Song verification!
     *
     * Note the exact global simulator round layout inside
     * `worker_mul_verify` with total_vec = 48 + 214 + 12 = 274 and kappa =
     * 16 (L_red = 2: 274 -> 18 -> 2): Round 0 : pool_mul double-sharing
     * dealing Round 1 : pool_ip double-sharing dealing Round 2 : vpool
     * F_{q^4} coin/mask dealing Round 3 : vpool king-mask dealing Round 4
     * : mpc_mul_batch Round 1 (masked product -> king) Round 5 :
     * mpc_mul_batch Round 2 (king resharing -> peers) Round 6 :
     * mpc_inner_product_batch Round 1 (masked dot -> king) Round 7 :
     * mpc_inner_product_batch Round 2 (king resharing -> peers) Round 8 :
     * dn_batch auto r_t dealing Round 9 : dn_batch auto o_n1 dealing Round
     * 10: dn_batch Round 1 (masked product -> king) Round 11: dn_batch
     * Round 2 (king clear scalar broadcast) Round 12: Verifier Round 1
     * (de-linearization coin r) Round 13: Verifier Round 2 (reduction 1
     * DirectIP + digest + king chk) Round 14: Verifier Round 3 (reduction
     * 1 coin s_1) Round 15: Verifier Round 4 (reduction 2 DirectIP) Round
     * 16: Verifier Round 5 (reduction 2 coin s_2) Round 17: Verifier Round
     * 6 (terminal DirectIP) Round 18: Verifier Round 7 (terminal coin
     * s_term) Round 19: Verifier Round 8 (terminal 3-element F_{q^4}
     * opening)
     */
    {
        typedef struct {
            const char *name;
            size_t round;
            size_t sender;
            int target;
            size_t num_elems;
            size_t elem_idx;
        } step_case_t;

        size_t mul_k0 = (mul_cnt - 1U) / n + 1U;
        size_t ip_k0 = (ip_cnt - 1U) / n + 1U;
        size_t dn_k0 = (dn_cnt - 1U) / n + 1U;
        size_t red1_elems = v_reps * (4U * 2U * (16U - 1U) + 4U + 4U * n);
        size_t red2_elems = v_reps * (4U * 2U * (16U - 1U));
        size_t term_h = 2U;
        size_t term_elems = v_reps * (4U * 2U * term_h);

        step_case_t cases[14];
        size_t ci;

        cases[0] = (step_case_t){
            "mul R1 masked product to king", 4U, 1U, 0, mul_k0, 0U};
        cases[1] = (step_case_t){
            "mul R2 king reshare to peer", 5U, 0U, 1, mul_k0, 0U};
        cases[2] = (step_case_t){
            "ip R1 masked dot product to king", 6U, 1U, 0, ip_k0, 0U};
        cases[3] = (step_case_t){
            "ip R2 king reshare to peer", 7U, 0U, 1, ip_k0, 0U};
        cases[4] = (step_case_t){
            "DN mul R1 masked product to king", 10U, 1U, 0, dn_k0, 0U};
        cases[5] = (step_case_t){
            "DN mul R2 forked public scalar", 11U, 0U, 1, dn_k0, 0U};
        cases[6] = (step_case_t){"verifier de-linearization coin",
                                 12U,
                                 0U,
                                 -1,
                                 4U * v_reps,
                                 0U};
        cases[7] = (step_case_t){"verifier reduction-1 DirectIP msg",
                                 13U,
                                 0U,
                                 -1,
                                 red1_elems,
                                 0U};
        cases[8] = (step_case_t){
            "verifier reduction-1 coin", 14U, 0U, -1, 4U * v_reps, 1U};
        cases[9] = (step_case_t){"verifier reduction-2 DirectIP msg",
                                 15U,
                                 0U,
                                 -1,
                                 red2_elems,
                                 2U};
        cases[10] = (step_case_t){
            "verifier reduction-2 coin", 16U, 0U, -1, 4U * v_reps, 0U};
        cases[11] = (step_case_t){
            "verifier terminal DirectIP msg", 17U, 0U, -1, term_elems, 0U};
        cases[12] = (step_case_t){
            "verifier terminal coin", 18U, 0U, -1, 4U * v_reps, 3U};
        cases[13] = (step_case_t){
            "verifier terminal opening", 19U, 0U, -1, 12U * v_reps, 8U};

        for (ci = 0U; ci < 14U; ci++) {
            mpc_corrupt_rule_t rule = {0};
            mpc_sim_reset(fx.sim);
            rule.kind = SIM_CORRUPT_ADD_SHARE;
            rule.round = cases[ci].round;
            rule.sender_idx = cases[ci].sender;
            rule.target_idx = cases[ci].target;
            rule.payload_offset = 0U;
            rule.num_elems = cases[ci].num_elems;
            rule.index = cases[ci].elem_idx;
            rule.delta = 314159U;
            TEST_ASSERT(mpc_sim_add_corrupt(fx.sim, &rule) == MPC_OK,
                        cases[ci].name);
            TEST_ASSERT(
                mpc_sim_run(fx.sim, fx.parties, n, worker_mul_verify,
                            arg_ptrs, NULL) == MPC_ABORT,
                cases[ci].name);
            /* For multiplication/IP/DN faults (cases 0..5), every honest
             * party rejects in every parallel verification instance! */
            if (ci < 6U) {
                for (i = 0U; i < n; i++) {
                    if (i != cases[ci].sender) {
                        TEST_ASSERT(fx.parties[i].last_verify_fail_mask ==
                                        exp_mask,
                                    "every parallel verifier instance "
                                    "rejects gate/king/digest fault");
                    }
                }
            }
        }

        /* Multi-corrupt t_Q < t (when t >= 2) and t_Q = t product
         * tampering. */
        if (t >= 2U) {
            mpc_corrupt_rule_t r1 = {0};
            mpc_corrupt_rule_t r2 = {0};
            mpc_sim_reset(fx.sim);
            r1.kind = SIM_CORRUPT_ADD_SHARE;
            r1.round = 4U;
            r1.sender_idx = 1U;
            r1.target_idx = 0;
            r1.num_elems = mul_k0;
            r1.index = 0U;
            r1.delta = 11111U;
            r2 = r1;
            r2.sender_idx = 2U;
            r2.delta = 22222U;
            TEST_ASSERT(mpc_sim_add_corrupt(fx.sim, &r1) == MPC_OK, "r1");
            TEST_ASSERT(mpc_sim_add_corrupt(fx.sim, &r2) == MPC_OK, "r2");
            TEST_ASSERT(
                mpc_sim_run(fx.sim, fx.parties, n, worker_mul_verify,
                            arg_ptrs, NULL) == MPC_ABORT,
                "multi-corrupt t_Q <= t product error rejected");
            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    fx.parties[i].last_verify_fail_mask == exp_mask,
                    "every instance rejects multi-corrupt product error");
            }
        }

        /* Also test a consistent degree-t shift on a product output wire!
         */
        mpc_sim_reset(fx.sim);
        for (i = 0U; i < n; i++) {
            jobs[i].corrupt_consistent_z_shift = 1;
        }
        TEST_ASSERT(mpc_sim_run(fx.sim, fx.parties, n, worker_mul_verify,
                                arg_ptrs, NULL) == MPC_ABORT,
                    "verifier rejects consistent degree-t product shift");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                fx.parties[i].last_verify_fail_mask == exp_mask,
                "every instance rejects consistent degree-t shift");
        }
    }

    free(x_sh);
    free(y_sh);
    free(z_sh);
    free(ipx_sh);
    free(ipy_sh);
    free(ipz_sh);
    free(dnx_sh);
    free(dny_sh);
    free(dnz_sh);
    fixture_free(&fx);
}

static void test_mul_ip_and_verification(size_t n, size_t t)
{
    test_mul_ip_and_verification_reps(n, t, 1U);
    test_mul_ip_and_verification_reps(n, t, 2U);
}

/* -------------------------------------------------------------------------
 */
/* 6. End-to-end TCP transport adapter test (`src/net/` + `src/mpc/`) */
/* -------------------------------------------------------------------------
 */

static void pick_ephemeral_ports(uint16_t *ports, size_t count)
{
    int fds[8];
    size_t i;

    for (i = 0U; i < count; i++) {
        struct sockaddr_in sin;
        socklen_t slen = (socklen_t)sizeof(sin);
        int one = 1;
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        TEST_ASSERT(fd >= 0, "socket");
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        TEST_ASSERT(bind(fd, (struct sockaddr *)&sin, slen) == 0, "bind");
        TEST_ASSERT(getsockname(fd, (struct sockaddr *)&sin, &slen) == 0,
                    "getsockname");
        ports[i] = ntohs(sin.sin_port);
        fds[i] = fd;
    }
    for (i = 0U; i < count; i++) {
        close(fds[i]);
    }
}

static int tcp_party_child(const char *cfg_path, size_t idx, size_t n,
                           size_t t, const uint32_t *x_sh,
                           const uint32_t *y_sh, const uint32_t *exp_z,
                           size_t cnt)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    mpc_net_adapter_t ad;
    mpc_party_t party;
    mpc_transcript_t tr;
    uint32_t z_sh[16];
    uint32_t z_open[16];
    uint8_t seed[32];
    size_t k;
    int rc = 1;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    if (net_init_mesh(&net, &cfg, (uint8_t)(idx + 1U), &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }

    for (k = 0U; k < 32U; k++) {
        seed[k] = (uint8_t)(idx * 29U + k + 1U);
    }
    if (mpc_net_adapter_init(&ad, &net, 42ULL, 1U) != MPC_OK ||
        mpc_party_init_bench_seed(&party, n, t, idx, NULL, &ad.transport,
                                  seed) != MPC_OK ||
        mpc_transcript_init(&tr, n, cnt, cnt) != MPC_OK) {
        net_free(&net);
        return 5;
    }

    if (mpc_mul_batch(&party, z_sh, x_sh, y_sh, cnt, NULL, &tr) ==
            MPC_OK &&
        mpc_verify(&party, &tr, 8U, NULL) == MPC_OK &&
        mpc_open_rerand(&party, z_open, z_sh, NULL, cnt) == MPC_OK) {
        rc = 0;
        for (k = 0U; k < cnt; k++) {
            if (z_open[k] != exp_z[k]) {
                rc = 6;
                break;
            }
        }
    }

    mpc_transcript_free(&tr);
    mpc_party_free(&party);
    (void)net_barrier(&net, 2ULL);
    net_free(&net);
    return rc;
}

static void test_tcp_transport_mpc(void)
{
    const size_t n = 3U;
    const size_t t = 1U;
    const size_t cnt = 16U;
    uint16_t ports[3];
    pid_t pids[3];
    char cfg_path[128];
    uint8_t parties[3] = {1U, 2U, 3U};
    uint32_t x_sec[16], y_sec[16], exp_z[16];
    uint32_t x_sh[3][16], y_sh[3][16];
    uint32_t *ptrs[3];
    uint8_t seed[32] = {11, 22, 33};
    uint64_t rng = 0x5566778899AABBCCULL;
    FILE *fp;
    size_t i;

    pick_ephemeral_ports(ports, n);
    snprintf(cfg_path, sizeof(cfg_path), "test_mpc_tcp_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write tcp cfg");
    for (i = 0U; i < n; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    for (i = 0U; i < cnt; i++) {
        x_sec[i] = test_rand_fq(&rng);
        y_sec[i] = test_rand_fq(&rng);
        exp_z[i] = fq_mul(x_sec[i], y_sec[i]);
    }
    for (i = 0U; i < n; i++) {
        ptrs[i] = x_sh[i];
    }
    shamir_share_gen(ptrs, x_sec, parties, n, t, cnt, seed);
    seed[0] = 99U;
    for (i = 0U; i < n; i++) {
        ptrs[i] = y_sh[i];
    }
    shamir_share_gen(ptrs, y_sec, parties, n, t, cnt, seed);

    fflush(stdout);
    for (i = 0U; i < n; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork");
        if (pid == 0) {
            int rc = tcp_party_child(cfg_path, i, n, t, x_sh[i], y_sh[i],
                                     exp_z, cnt);
            _exit(rc);
        }
        pids[i] = pid;
    }

    for (i = 0U; i < n; i++) {
        int st = 0;
        TEST_ASSERT(waitpid(pids[i], &st, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0,
                    "TCP MPC child succeeded");
    }
    (void)unlink(cfg_path);
}

typedef struct {
    mpc_transport_t *inner;
    uint64_t h1;
    uint64_t h2;
    uint64_t frames;
    mpc_transport_t transport;
} mpc_wire_tap_t;

static void mpc_tap_mix_u64(mpc_wire_tap_t *t, uint64_t v)
{
    t->h1 ^= v;
    t->h1 *= 1099511628211ULL;
    t->h2 += v ^ (t->h1 >> 29U);
    t->h2 *= 0x9E3779B97F4A7C15ULL;
}

static void mpc_tap_mix_bytes(mpc_wire_tap_t *t, const uint8_t *buf,
                              size_t len)
{
    size_t i;
    mpc_tap_mix_u64(t, (uint64_t)len);
    for (i = 0U; i < len; i++) {
        t->h1 ^= (uint64_t)buf[i];
        t->h1 *= 1099511628211ULL;
        t->h2 = ((t->h2 << 7U) | (t->h2 >> 57U)) ^
                ((uint64_t)buf[i] * 0xBF58476D1CE4E5B9ULL);
    }
}

static int mpc_tap_exchange(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out)
{
    mpc_wire_tap_t *t = (mpc_wire_tap_t *)impl;
    size_t p;
    int rc;

    for (p = 0U; p < n; p++) {
        if (p != self_idx && (send_mask == NULL || send_mask[p] != 0U)) {
            mpc_tap_mix_u64(t, 0x53454E44ULL);
            mpc_tap_mix_u64(t, (uint64_t)round_idx);
            mpc_tap_mix_u64(t, (uint64_t)p);
            mpc_tap_mix_bytes(t, send_bufs[p], send_lens[p]);
            t->frames++;
        }
    }
    rc = t->inner->exchange(t->inner->impl, round_idx, self_idx, n,
                            send_mask, send_bufs, send_lens, recv_mask,
                            recv_bufs_out, recv_lens_out, bytes_sent_out,
                            bytes_recv_out);
    if (rc == 0) {
        for (p = 0U; p < n; p++) {
            if (p != self_idx &&
                (recv_mask == NULL || recv_mask[p] != 0U)) {
                mpc_tap_mix_u64(t, 0x52454356ULL);
                mpc_tap_mix_u64(t, (uint64_t)round_idx);
                mpc_tap_mix_u64(t, (uint64_t)p);
                mpc_tap_mix_bytes(t, recv_bufs_out[p], recv_lens_out[p]);
                t->frames++;
            }
        }
    }
    return rc;
}

typedef struct {
    size_t scalar_cnt;
    const uint32_t *x_sh;
    const uint32_t *y_sh;
    uint32_t *z_sh;
    size_t ip_cnt;
    const size_t *ip_lens;
    const uint32_t *ip_x;
    const uint32_t *ip_y;
    uint32_t *ip_z;
    size_t dn_cnt;
    const uint32_t *dn_x;
    const uint32_t *dn_y;
    uint32_t *dn_z;
    size_t kappa;
    int use_tiled;
    int fault_gate;
} diff_verify_job_t;

static int worker_diff_verify(mpc_party_t *p, void *varg)
{
    diff_verify_job_t *j = (diff_verify_job_t *)varg;
    mpc_transcript_t tr;
    mpc_verify_pool_t vpool;
    size_t total_vec = j->scalar_cnt + j->dn_cnt;
    size_t total_gates = j->scalar_cnt + j->ip_cnt + j->dn_cnt;
    size_t g;
    int rc = MPC_ABORT;

    for (g = 0U; g < j->ip_cnt; g++) {
        total_vec += j->ip_lens[g];
    }
    if (j->use_tiled) {
        if (mpc_transcript_init_tiled(&tr, p->n, total_gates, total_vec,
                                      j->kappa) != MPC_OK) {
            return MPC_ABORT;
        }
    } else {
        if (mpc_transcript_init(&tr, p->n, total_gates, total_vec) !=
            MPC_OK) {
            return MPC_ABORT;
        }
    }
    if (mpc_verify_pool_gen(p, &vpool, total_vec, j->kappa, 1) != MPC_OK) {
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }
    if (j->scalar_cnt > 0U &&
        mpc_mul_batch(p, j->z_sh, j->x_sh, j->y_sh, j->scalar_cnt, NULL,
                      &tr) != MPC_OK) {
        goto done;
    }
    if (j->ip_cnt > 0U &&
        mpc_inner_product_batch(p, j->ip_z, j->ip_x, j->ip_y, j->ip_lens,
                                j->ip_cnt, NULL, &tr) != MPC_OK) {
        goto done;
    }
    if (j->dn_cnt > 0U &&
        mpc_mul_dn_batch(p, j->dn_z, NULL, j->dn_x, j->dn_y, j->dn_cnt,
                         NULL, NULL, &tr) != MPC_OK) {
        goto done;
    }
    if (j->fault_gate && p->self_idx == 0U && tr.num_gates > 0U) {
        tr.z_vec[tr.num_gates / 2U] =
            fq_add(tr.z_vec[tr.num_gates / 2U], 9U);
    }
    rc = mpc_verify_consume(p, &tr, j->kappa, &vpool);

done:
    mpc_verify_pool_free(&vpool);
    mpc_transcript_free(&tr);
    return rc;
}

static void run_diff_verify_case(size_t n, size_t t, size_t scalar_cnt,
                                 int with_ips, size_t kappa, int use_tiled,
                                 int fault_gate)
{
    static const size_t ip_lens[5] = {23U, 8U, 67U, 1U, 39U};
    size_t ip_cnt = with_ips ? 5U : 0U;
    size_t ip_tot = with_ips ? 138U : 0U;
    size_t dn_cnt = 19U;
    uint64_t rng = 0xD1FF000012345678ULL ^ (uint64_t)(n * 97U + kappa);
    uint8_t seed[32];
    uint32_t *x_sec =
        (uint32_t *)calloc(scalar_cnt + 1U, sizeof(uint32_t));
    uint32_t *y_sec =
        (uint32_t *)calloc(scalar_cnt + 1U, sizeof(uint32_t));
    uint32_t *x_sh =
        (uint32_t *)calloc(n * (scalar_cnt + 1U), sizeof(uint32_t));
    uint32_t *y_sh =
        (uint32_t *)calloc(n * (scalar_cnt + 1U), sizeof(uint32_t));
    uint32_t *ipx_sec = (uint32_t *)calloc(ip_tot + 1U, sizeof(uint32_t));
    uint32_t *ipy_sec = (uint32_t *)calloc(ip_tot + 1U, sizeof(uint32_t));
    uint32_t *ipx_sh =
        (uint32_t *)calloc(n * (ip_tot + 1U), sizeof(uint32_t));
    uint32_t *ipy_sh =
        (uint32_t *)calloc(n * (ip_tot + 1U), sizeof(uint32_t));
    uint32_t *dnx_sec = (uint32_t *)calloc(dn_cnt, sizeof(uint32_t));
    uint32_t *dny_sec = (uint32_t *)calloc(dn_cnt, sizeof(uint32_t));
    uint32_t *dnx_sh = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    uint32_t *dny_sh = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    sim_fixture_t fx_leg, fx_opt;
    mpc_wire_tap_t taps_leg[SHAMIR_MAX_PARTIES];
    mpc_wire_tap_t taps_opt[SHAMIR_MAX_PARTIES];
    diff_verify_job_t jobs_leg[SHAMIR_MAX_PARTIES];
    diff_verify_job_t jobs_opt[SHAMIR_MAX_PARTIES];
    void *args_leg[SHAMIR_MAX_PARTIES];
    void *args_opt[SHAMIR_MAX_PARTIES];
    uint32_t *z_leg =
        (uint32_t *)calloc(n * (scalar_cnt + 1U), sizeof(uint32_t));
    uint32_t *z_opt =
        (uint32_t *)calloc(n * (scalar_cnt + 1U), sizeof(uint32_t));
    uint32_t *ipz_leg =
        (uint32_t *)calloc(n * (ip_cnt + 1U), sizeof(uint32_t));
    uint32_t *ipz_opt =
        (uint32_t *)calloc(n * (ip_cnt + 1U), sizeof(uint32_t));
    uint32_t *dnz_leg = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    uint32_t *dnz_opt = (uint32_t *)calloc(n * dn_cnt, sizeof(uint32_t));
    int rc_leg, rc_opt;
    size_t i;

    fixture_init(&fx_leg, n, t, 401U + (uint32_t)kappa);
    fixture_init(&fx_opt, n, t, 401U + (uint32_t)kappa);

    for (i = 0U; i < scalar_cnt; i++) {
        x_sec[i] = test_rand_fq(&rng);
        y_sec[i] = test_rand_fq(&rng);
    }
    for (i = 0U; i < ip_tot; i++) {
        ipx_sec[i] = test_rand_fq(&rng);
        ipy_sec[i] = test_rand_fq(&rng);
    }
    for (i = 0U; i < dn_cnt; i++) {
        dnx_sec[i] = test_rand_fq(&rng);
        dny_sec[i] = test_rand_fq(&rng);
    }

    memset(seed, 0x31, sizeof(seed));
    if (scalar_cnt > 0U) {
        for (i = 0U; i < n; i++) {
            ptrs[i] = x_sh + i * scalar_cnt;
        }
        shamir_share_gen(ptrs, x_sec, fx_leg.parties[0].parties, n, t,
                         scalar_cnt, seed);
        seed[0]++;
        for (i = 0U; i < n; i++) {
            ptrs[i] = y_sh + i * scalar_cnt;
        }
        shamir_share_gen(ptrs, y_sec, fx_leg.parties[0].parties, n, t,
                         scalar_cnt, seed);
    }
    if (ip_tot > 0U) {
        seed[0]++;
        for (i = 0U; i < n; i++) {
            ptrs[i] = ipx_sh + i * ip_tot;
        }
        shamir_share_gen(ptrs, ipx_sec, fx_leg.parties[0].parties, n, t,
                         ip_tot, seed);
        seed[0]++;
        for (i = 0U; i < n; i++) {
            ptrs[i] = ipy_sh + i * ip_tot;
        }
        shamir_share_gen(ptrs, ipy_sec, fx_leg.parties[0].parties, n, t,
                         ip_tot, seed);
    }
    seed[0]++;
    for (i = 0U; i < n; i++) {
        ptrs[i] = dnx_sh + i * dn_cnt;
    }
    shamir_share_gen(ptrs, dnx_sec, fx_leg.parties[0].parties, n, t,
                     dn_cnt, seed);
    seed[0]++;
    for (i = 0U; i < n; i++) {
        ptrs[i] = dny_sh + i * dn_cnt;
    }
    shamir_share_gen(ptrs, dny_sec, fx_leg.parties[0].parties, n, t,
                     dn_cnt, seed);

    for (i = 0U; i < n; i++) {
        taps_leg[i].inner = fx_leg.parties[i].transport;
        taps_leg[i].h1 = 14695981039346656037ULL;
        taps_leg[i].h2 = 0x6A09E667F3BCC908ULL;
        taps_leg[i].frames = 0ULL;
        taps_leg[i].transport.impl = &taps_leg[i];
        taps_leg[i].transport.exchange = mpc_tap_exchange;
        fx_leg.parties[i].transport = &taps_leg[i].transport;

        taps_opt[i].inner = fx_opt.parties[i].transport;
        taps_opt[i].h1 = 14695981039346656037ULL;
        taps_opt[i].h2 = 0x6A09E667F3BCC908ULL;
        taps_opt[i].frames = 0ULL;
        taps_opt[i].transport.impl = &taps_opt[i];
        taps_opt[i].transport.exchange = mpc_tap_exchange;
        fx_opt.parties[i].transport = &taps_opt[i].transport;

        jobs_leg[i].scalar_cnt = scalar_cnt;
        jobs_leg[i].x_sh = x_sh + i * scalar_cnt;
        jobs_leg[i].y_sh = y_sh + i * scalar_cnt;
        jobs_leg[i].z_sh = z_leg + i * scalar_cnt;
        jobs_leg[i].ip_cnt = ip_cnt;
        jobs_leg[i].ip_lens = ip_lens;
        jobs_leg[i].ip_x = ipx_sh + i * ip_tot;
        jobs_leg[i].ip_y = ipy_sh + i * ip_tot;
        jobs_leg[i].ip_z = ipz_leg + i * ip_cnt;
        jobs_leg[i].dn_cnt = dn_cnt;
        jobs_leg[i].dn_x = dnx_sh + i * dn_cnt;
        jobs_leg[i].dn_y = dny_sh + i * dn_cnt;
        jobs_leg[i].dn_z = dnz_leg + i * dn_cnt;
        jobs_leg[i].kappa = kappa;
        jobs_leg[i].use_tiled = use_tiled;
        jobs_leg[i].fault_gate = fault_gate;
        args_leg[i] = &jobs_leg[i];

        jobs_opt[i] = jobs_leg[i];
        jobs_opt[i].z_sh = z_opt + i * scalar_cnt;
        jobs_opt[i].ip_z = ipz_opt + i * ip_cnt;
        jobs_opt[i].dn_z = dnz_opt + i * dn_cnt;
        args_opt[i] = &jobs_opt[i];
    }

    mpc_set_verify_legacy(1);
    rc_leg = mpc_sim_run(fx_leg.sim, fx_leg.parties, n, worker_diff_verify,
                         args_leg, NULL);
    mpc_set_verify_legacy(0);
    rc_opt = mpc_sim_run(fx_opt.sim, fx_opt.parties, n, worker_diff_verify,
                         args_opt, NULL);

    TEST_ASSERT(rc_leg == rc_opt, "legacy vs opt return code matches");
    TEST_ASSERT(rc_opt == (fault_gate ? MPC_ABORT : MPC_OK),
                "expected accept/reject outcome");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(fx_leg.parties[i].rounds_executed ==
                        fx_opt.parties[i].rounds_executed,
                    "legacy vs opt rounds match");
        TEST_ASSERT(fx_leg.parties[i].total_bytes_sent ==
                        fx_opt.parties[i].total_bytes_sent,
                    "legacy vs opt bytes sent match");
        TEST_ASSERT(fx_leg.parties[i].last_verify_fail_mask ==
                        fx_opt.parties[i].last_verify_fail_mask,
                    "legacy vs opt fail mask matches");
        TEST_ASSERT(taps_leg[i].frames == taps_opt[i].frames &&
                        taps_leg[i].h1 == taps_opt[i].h1 &&
                        taps_leg[i].h2 == taps_opt[i].h2,
                    "legacy vs opt wire transcript is bit-identical");
        TEST_ASSERT(memcmp(&fx_leg.parties[i].rng, &fx_opt.parties[i].rng,
                           sizeof(mpc_rng_t)) == 0,
                    "legacy vs opt party RNG state matches");
    }
    if (!fault_gate) {
        if (scalar_cnt > 0U) {
            test_assert_vec_eq(z_opt, z_leg, n * scalar_cnt,
                               "legacy vs opt scalar outputs");
        }
        if (ip_cnt > 0U) {
            test_assert_vec_eq(ipz_opt, ipz_leg, n * ip_cnt,
                               "legacy vs opt ip outputs");
        }
        test_assert_vec_eq(dnz_opt, dnz_leg, n * dn_cnt,
                           "legacy vs opt dn outputs");
    }

    fixture_free(&fx_leg);
    fixture_free(&fx_opt);
    free(x_sec);
    free(y_sec);
    free(x_sh);
    free(y_sh);
    free(ipx_sec);
    free(ipy_sec);
    free(ipx_sh);
    free(ipy_sh);
    free(dnx_sec);
    free(dny_sec);
    free(dnx_sh);
    free(dny_sh);
    free(z_leg);
    free(z_opt);
    free(ipz_leg);
    free(ipz_opt);
    free(dnz_leg);
    free(dnz_opt);
}

static void test_verify_differential_legacy_vs_opt(void)
{
    static const sieve_backend_t all_be[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    size_t b;

    /* Sweep scalar-only and mixed IP transcripts across L_red = 1, 2, 3,
     * tiled and untiled layouts, n = 3 and 7, honest and corrupted. */
    run_diff_verify_case(3U, 1U, 715U, 0, 256U, 1, 0);
    run_diff_verify_case(3U, 1U, 715U, 0, 256U, 0, 0);
    run_diff_verify_case(7U, 3U, 715U, 0, 16U, 1, 0);
    run_diff_verify_case(3U, 1U, 300U, 1, 16U, 1, 0);
    run_diff_verify_case(7U, 3U, 300U, 1, 64U, 1, 0);
    run_diff_verify_case(3U, 1U, 500U, 1, 8U, 1, 0);
    run_diff_verify_case(3U, 1U, 411U, 0, 16U, 1, 1);
    run_diff_verify_case(7U, 3U, 300U, 1, 16U, 1, 1);

    for (b = 0U; b < 4U; b++) {
        if (sieve_backend_available(all_be[b])) {
            sieve_set_backend(all_be[b]);
            run_diff_verify_case(3U, 1U, 533U, 0, 16U, 1, 0);
            run_diff_verify_case(3U, 1U, 211U, 1, 16U, 1, 0);
        }
    }
    sieve_set_backend(SIEVE_BACKEND_AUTO);
}

static void test_entropy_fail_closed(void)
{
    mpc_rng_t r1, r2;
    uint8_t out1[32], out2[32];
    mpc_sim_shared_t *sim = NULL;
    mpc_sim_endpoint_t eps[3];
    mpc_party_t p_prod;
    pid_t pid;
    int status = 0;

    /* Production mpc_rng_init draws fresh OS entropy via getrandom(). */
    mpc_rng_init(&r1, 1ULL);
    mpc_rng_init(&r2, 1ULL);
    mpc_rng_bytes(&r1, out1, sizeof(out1));
    mpc_rng_bytes(&r2, out2, sizeof(out2));
    TEST_ASSERT(memcmp(out1, out2, sizeof(out1)) != 0,
                "independent OS-seeded RNG streams must differ");

    /* Production mpc_party_init succeeds with OS entropy; bench_seed
     * rejects NULL seed. */
    TEST_ASSERT(mpc_sim_init(&sim, eps, 3U, 1024U, 0) == MPC_OK,
                "sim init for entropy test");
    TEST_ASSERT(mpc_party_init(&p_prod, 3U, 1U, 0U, NULL,
                               &eps[0].transport) == MPC_OK,
                "mpc_party_init with OS entropy");
    mpc_party_free(&p_prod);
    TEST_ASSERT(
        mpc_party_init_bench_seed(&p_prod, 3U, 1U, 0U, NULL,
                                  &eps[0].transport, NULL) == MPC_ABORT,
        "mpc_party_init_bench_seed must reject NULL seed");
    mpc_sim_free(sim);

    /* Simulated getrandom() failure must abort fail-closed (SIGABRT). */
    fflush(stdout);
    pid = fork();
    TEST_ASSERT(pid >= 0, "fork for rng failure test");
    if (pid == 0) {
        fclose(stderr);
        mpc_test_set_rng_fail(1);
        mpc_rng_init(&r1, 1ULL);
        _exit(0);
    }
    TEST_ASSERT(waitpid(pid, &status, 0) == pid, "waitpid rng fail");
    TEST_ASSERT(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
                "mpc_rng_init must abort on OS entropy failure");

    /* mpc_rng_init_bench_seed(rng, NULL, ...) must also abort. */
    fflush(stdout);
    pid = fork();
    TEST_ASSERT(pid >= 0, "fork for bench_seed NULL test");
    if (pid == 0) {
        fclose(stderr);
        mpc_rng_init_bench_seed(&r1, NULL, 1ULL);
        _exit(0);
    }
    TEST_ASSERT(waitpid(pid, &status, 0) == pid,
                "waitpid bench_seed NULL");
    TEST_ASSERT(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
                "mpc_rng_init_bench_seed must abort on NULL seed");
}

int main(void)
{
    static const size_t std_ns[4] = {3U, 5U, 7U, 15U};
    size_t idx;

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf("test_mpc (backend=%s):\n",
           sieve_backend_name(sieve_get_backend()));

    printf("  [1/5] F_{q^4} irreducibility, axioms, and coset NTT...\n");
    test_fq4_and_interp();

    printf(
        "  [2/5] sharings, uniformity, and degree checks (n=3,5,7,15 + "
        "n>2t+1)...\n");
    for (idx = 0U; idx < 4U; idx++) {
        size_t n = std_ns[idx];
        size_t t = (n - 1U) / 2U;
        test_sharings_for_nt(n, t);
        test_degree_check_adversarial(n, t);
    }
    /* Non-maximal threshold n > 2t + 1 cases. */
    test_sharings_for_nt(7U, 2U);
    test_sharings_for_nt(15U, 5U);
    test_degree_check_adversarial(7U, 2U);

    printf("  [3/5] openings, coins, and t_corrupt <= t detection...\n");
    for (idx = 0U; idx < 4U; idx++) {
        size_t n = std_ns[idx];
        size_t t = (n - 1U) / 2U;
        test_openings_and_coins(n, t);
    }
    test_openings_and_coins(7U, 2U);

    printf(
        "  [4/5] multiplication, inner products, DN, and step-by-step "
        "verification...\n");
    for (idx = 0U; idx < 4U; idx++) {
        size_t n = std_ns[idx];
        size_t t = (n - 1U) / 2U;
        test_mul_ip_and_verification(n, t);
    }
    test_mul_ip_and_verification(7U, 2U);

    /* Also sweep all compiled SIMD backends on n = 7, t = 3. */
    {
        static const sieve_backend_t all_be[4] = {
            SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
            SIEVE_BACKEND_NEON};
        size_t b;
        for (b = 0U; b < 4U; b++) {
            if (sieve_backend_available(all_be[b])) {
                sieve_set_backend(all_be[b]);
                test_mul_ip_and_verification(7U, 3U);
            }
        }
        sieve_set_backend(SIEVE_BACKEND_AUTO);
    }

    printf("  [5/5] TCP transport integration (mpc_net_adapter_t)...\n");
    test_tcp_transport_mpc();

    printf("  [6/7] legacy vs factored verifier differential check...\n");
    test_verify_differential_legacy_vs_opt();

    printf("  [7/7] OS entropy (getrandom) fail-closed checks...\n");
    test_entropy_fail_closed();

    printf("test_mpc: PASS\n");
    return 0;
}
