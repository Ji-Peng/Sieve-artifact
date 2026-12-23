/*
 * Communication and local CPU cycle benchmark for the honest-majority
 * arithmetic MPC backend (`src/mpc/`) over F_q and F_{q^4}.
 *
 * Benchmarks batches of M = 10^5 multiplications and their batched
 * Goyal-Song verification for n in {3, 7, 31, 127} with t = (n - 1) / 2:
 *   1. Executes a full n-party run over `mpc_sim_t` (verifying output
 *      product correctness and acceptance across all n parties) to record
 *      exact per-party bytes sent and capture party 0's incoming frames.
 *   2. Replays party 0's multiplication and verification computations
 * against `mpc_replay_t` in a single thread to measure median local CPU
 * cycles via serialized rdtsc / cntvct_el0 without barrier contention.
 *   3. Compares measured bytes per multiplication and per verification
 * against the analytical ATLAS + Goyal-Song communication formulas.
 */

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mpc/mpc.h"

#define BENCH_BATCH_M 100000U
#define BENCH_KAPPA 512U
#define BENCH_SAMPLES 7

static inline uint64_t read_cycles(void)
{
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi;
    __asm__ volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi)::"memory");
    return ((uint64_t)hi << 32U) | (uint64_t)lo;
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint64_t val;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(val)::"memory");
    return val;
#else
    return 0ULL;
#endif
}

static inline void compiler_barrier(const void *p)
{
    __asm__ volatile("" : : "r"(p) : "memory");
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

typedef struct {
    size_t count;
    const uint32_t *x_sh;
    const uint32_t *y_sh;
    uint32_t *z_sh;
    size_t kappa;

    mpc_rng_t rng_before_mul;
    mpc_rng_t rng_before_degchk;
    mpc_rng_t rng_before_ver;
    size_t round_before_degchk;
    size_t round_before_ver;

    uint64_t mul_bytes;
    uint64_t degchk_bytes;
    uint64_t ver_bytes;
    size_t mul_rounds;
    size_t degchk_rounds;
    size_t ver_rounds;
} bench_party_arg_t;

static int bench_live_worker(mpc_party_t *p, void *varg)
{
    bench_party_arg_t *a = (bench_party_arg_t *)varg;
    mpc_mask_pool_t pool;
    mpc_verify_pool_t vpool;
    mpc_transcript_t tr;
    uint64_t b0, b1, b2;
    size_t r0, r1, r2;
    int rc = MPC_ABORT;

    if (mpc_transcript_init(&tr, p->n, a->count, a->count) != MPC_OK) {
        return MPC_ABORT;
    }

    mpc_party_reset_stats(p);
    mpc_party_set_record_dealings(p, 1);

    /* Phase 1: mask-pair dealing + expansion + 2-round ATLAS
     * multiplication. */
    a->rng_before_mul = p->rng;
    r0 = p->rounds_executed;
    b0 = p->total_bytes_sent;

    if (mpc_mask_pool_gen(p, &pool, a->count) != MPC_OK) {
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }
    if (mpc_mul_batch(p, a->z_sh, a->x_sh, a->y_sh, a->count, &pool,
                      &tr) != MPC_OK) {
        mpc_mask_pool_free(&pool);
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }

    mpc_party_set_record_dealings(p, 0);
    r1 = p->rounds_executed;
    b1 = p->total_bytes_sent;
    a->mul_bytes = b1 - b0;
    a->mul_rounds = r1 - r0;

    /* Phase 2: batched degree check of Round-1 dealt sharings over
     * F_{q^4}. */
    a->rng_before_degchk = p->rng;
    a->round_before_degchk = r1;
    if (mpc_degree_check_recorded(p) != MPC_OK) {
        mpc_mask_pool_free(&pool);
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }
    r2 = p->rounds_executed;
    b2 = p->total_bytes_sent;
    a->degchk_bytes = b2 - b1;
    a->degchk_rounds = r2 - r1;

    /* Phase 3: verifier randomness pool + Goyal-Song verification. */
    a->rng_before_ver = p->rng;
    a->round_before_ver = r2;
    if (mpc_verify_pool_gen(p, &vpool, a->count, a->kappa, 1) != MPC_OK) {
        mpc_mask_pool_free(&pool);
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }
    if (mpc_verify(p, &tr, a->kappa, &vpool) != MPC_OK) {
        mpc_verify_pool_free(&vpool);
        mpc_mask_pool_free(&pool);
        mpc_transcript_free(&tr);
        return MPC_ABORT;
    }

    a->ver_bytes = p->total_bytes_sent - b2;
    a->ver_rounds = p->rounds_executed - r2;
    rc = MPC_OK;

    mpc_verify_pool_free(&vpool);
    mpc_mask_pool_free(&pool);
    mpc_transcript_free(&tr);
    return rc;
}

/*
 * Analytical communication model for a batch of M private multiplications
 * at n = 2*t + 1 (23-bit field elements):
 *   - Asymptotic bytes/mult:
 *       ((2*(n - 1)*t) / (n*(t + 1)) + 2*(n - 1) / n) * (23 / 8)
 *       = (4*(n - 1) / (n + 1)) * (23 / 8).
 *   - Finite-batch bytes/mult:
 *       D* = t * ceil(M / n),
 *       elems = 2*(n - 1)*ceil(D* / (t + 1)) + 2*(n - 1)*M / n.
 *   - Verification bytes (1 reduction level, d = 4, J = 3):
 *       h = ceil(M / kappa), Q_V = 2*(kappa - 1) + 2*h,
 *       elems_core = (n - 1)*4*(Q_V + J + 3) + (n - 1)*ceil(4*(J + 2)/(t +
 * 1)), elems_king_chk = (n - 1)*4*(n + 1).
 */
static void compute_analytical_bytes(size_t n, size_t m_batch,
                                     size_t kappa, size_t verify_reps,
                                     double *asymp_b_per_mul,
                                     double *batch_b_per_mul,
                                     double *ver_core_bytes,
                                     double *ver_with_king_bytes)
{
    size_t t = (n - 1U) / 2U;
    size_t groups = (m_batch + n - 1U) / n;
    size_t d_star = t * groups;
    size_t deal_batches = (d_star + t) / (t + 1U);
    double elems_mul =
        (double)(2U * (n - 1U) * deal_batches) +
        (2.0 * (double)(n - 1U) * (double)m_batch) / (double)n;

    size_t h = (m_batch + kappa - 1U) / kappa;
    size_t q_v = 2U * (kappa - 1U) + 2U * h;
    size_t j_coins = 3U;
    size_t rand_batches =
        (4U * verify_reps * (j_coins + 2U) + t) / (t + 1U);
    double elems_v_core =
        (double)((n - 1U) * 4U * verify_reps * (q_v + j_coins + 3U) +
                 (n - 1U) * rand_batches);
    double elems_king = (double)((n - 1U) * 4U * verify_reps * (n + 1U));

    *asymp_b_per_mul =
        (4.0 * (double)(n - 1U) / (double)(n + 1U)) * (23.0 / 8.0);
    *batch_b_per_mul = (elems_mul * (23.0 / 8.0)) / (double)m_batch;
    *ver_core_bytes = elems_v_core * (23.0 / 8.0);
    *ver_with_king_bytes = (elems_v_core + elems_king) * (23.0 / 8.0);
}

static void run_bench_for_n(size_t n, size_t verify_reps)
{
    const size_t m_batch = BENCH_BATCH_M;
    const size_t t = (n - 1U) / 2U;
    mpc_sim_shared_t *sim = NULL;
    mpc_sim_endpoint_t *eps =
        (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    mpc_party_t *parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    bench_party_arg_t *bargs =
        (bench_party_arg_t *)calloc(n, sizeof(bench_party_arg_t));
    void **arg_ptrs = (void **)calloc(n, sizeof(void *));

    uint32_t *x_sec = (uint32_t *)malloc(m_batch * sizeof(uint32_t));
    uint32_t *y_sec = (uint32_t *)malloc(m_batch * sizeof(uint32_t));
    uint32_t *z_rec = (uint32_t *)malloc(m_batch * sizeof(uint32_t));
    uint32_t *x_sh = (uint32_t *)malloc(n * m_batch * sizeof(uint32_t));
    uint32_t *y_sh = (uint32_t *)malloc(n * m_batch * sizeof(uint32_t));
    uint32_t *z_sh = (uint32_t *)malloc(n * m_batch * sizeof(uint32_t));
    uint32_t **sh_ptrs = (uint32_t **)malloc(n * sizeof(uint32_t *));
    const uint32_t **csh_ptrs =
        (const uint32_t **)malloc(n * sizeof(const uint32_t *));

    uint8_t p0_seed[32];
    uint8_t gen_seed[32] = {0x11, 0x22, 0x33, 0x44};
    uint64_t rng = 0x8877665544332211ULL ^ (uint64_t)n;
    size_t i, g;

    double sum_mul_bytes = 0.0;
    double sum_deg_bytes = 0.0;
    double sum_ver_bytes = 0.0;
    double mean_mul_b, mean_deg_b, mean_ver_b;
    double asymp_b, formula_b, ver_core_b, ver_full_b, ver_k4096_core_b,
        ver_k4096_full_b, dummy1, dummy2;

    uint64_t mul_samples[BENCH_SAMPLES];
    uint64_t ver_samples[BENCH_SAMPLES];

    if (!eps || !parties || !bargs || !arg_ptrs || !x_sec || !y_sec ||
        !z_rec || !x_sh || !y_sh || !z_sh || !sh_ptrs || !csh_ptrs) {
        fprintf(stderr, "bench_mpc: allocation failed\n");
        exit(1);
    }

    if (mpc_sim_init(&sim, eps, n, 8192U, 1) != MPC_OK) {
        fprintf(stderr, "bench_mpc: mpc_sim_init failed\n");
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        uint8_t seed[32];
        size_t b;
        for (b = 0U; b < 32U; b++) {
            seed[b] = (uint8_t)(i * 41U + b * 17U + 7U);
        }
        if (i == 0U) {
            memcpy(p0_seed, seed, 32U);
        }
        if (mpc_party_init_bench_seed(&parties[i], n, t, i, NULL,
                                      &eps[i].transport, seed) != MPC_OK ||
            mpc_party_set_verify_reps(&parties[i], verify_reps) !=
                MPC_OK) {
            fprintf(stderr, "bench_mpc: mpc_party_init failed\n");
            exit(1);
        }
    }

    for (g = 0U; g < m_batch; g++) {
        rng = (rng + 0x9E3779B97F4A7C15ULL);
        x_sec[g] = (uint32_t)(rng % FQ_Q);
        rng = (rng * 0xBF58476D1CE4E5B9ULL) ^ (rng >> 29U);
        y_sec[g] = (uint32_t)(rng % FQ_Q);
    }

    for (i = 0U; i < n; i++) {
        sh_ptrs[i] = x_sh + i * m_batch;
    }
    shamir_share_gen(sh_ptrs, x_sec, parties[0].parties, n, t, m_batch,
                     gen_seed);
    gen_seed[0] = 0x99U;
    for (i = 0U; i < n; i++) {
        sh_ptrs[i] = y_sh + i * m_batch;
    }
    shamir_share_gen(sh_ptrs, y_sec, parties[0].parties, n, t, m_batch,
                     gen_seed);

    for (i = 0U; i < n; i++) {
        bargs[i].count = m_batch;
        bargs[i].x_sh = x_sh + i * m_batch;
        bargs[i].y_sh = y_sh + i * m_batch;
        bargs[i].z_sh = z_sh + i * m_batch;
        bargs[i].kappa = BENCH_KAPPA;
        arg_ptrs[i] = &bargs[i];
    }

    /* 1. Full n-party live run + verification of all 10^5 outputs. */
    if (mpc_sim_run(sim, parties, n, bench_live_worker, arg_ptrs, NULL) !=
        MPC_OK) {
        fprintf(stderr, "bench_mpc: live n=%zu run failed\n", n);
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        csh_ptrs[i] = z_sh + i * m_batch;
        sum_mul_bytes += (double)bargs[i].mul_bytes;
        sum_deg_bytes += (double)bargs[i].degchk_bytes;
        sum_ver_bytes += (double)bargs[i].ver_bytes;
    }
    if (shamir_reconstruct_checked(z_rec, &parties[0].parity_t, csh_ptrs,
                                   m_batch) != 0) {
        fprintf(stderr, "bench_mpc: output shares inconsistent\n");
        exit(1);
    }
    for (g = 0U; g < m_batch; g++) {
        if (z_rec[g] != fq_mul(x_sec[g], y_sec[g])) {
            fprintf(stderr, "bench_mpc: product mismatch at %zu\n", g);
            exit(1);
        }
    }

    mean_mul_b = (sum_mul_bytes / (double)n) / (double)m_batch;
    mean_deg_b = (sum_deg_bytes / (double)n) / (double)m_batch;
    mean_ver_b = sum_ver_bytes / (double)n;

    /* 2. Single-thread replay on Party 0 for cycle-accurate measurement.
     */
    {
        mpc_replay_t rep;
        mpc_party_t p0;
        mpc_transcript_t tr;
        int s;

        if (mpc_replay_init(&rep, sim) != MPC_OK ||
            mpc_party_init_bench_seed(&p0, n, t, 0U, NULL, &rep.transport,
                                      p0_seed) != MPC_OK ||
            mpc_party_set_verify_reps(&p0, verify_reps) != MPC_OK ||
            mpc_transcript_init(&tr, n, m_batch, m_batch) != MPC_OK) {
            fprintf(stderr, "bench_mpc: replay init failed\n");
            exit(1);
        }

        /* Warmup + measure Multiplication (pool_gen + mul_batch). */
        for (s = -1; s < BENCH_SAMPLES; s++) {
            mpc_mask_pool_t pool;
            uint64_t t0, t1;

            mpc_transcript_reset(&tr);
            p0.rng = bargs[0].rng_before_mul;
            mpc_replay_reset(&rep, 0U);

            t0 = read_cycles();
            if (mpc_mask_pool_gen(&p0, &pool, m_batch) != MPC_OK ||
                mpc_mul_batch(&p0, z_rec, x_sh, y_sh, m_batch, &pool,
                              &tr) != MPC_OK) {
                fprintf(stderr, "bench_mpc: mul replay failed\n");
                exit(1);
            }
            t1 = read_cycles();
            compiler_barrier(z_rec);
            mpc_mask_pool_free(&pool);

            if (s >= 0) {
                mul_samples[s] = t1 - t0;
            }
        }

        /* Warmup + measure Verification (verify_pool_gen + verify). */
        for (s = -1; s < BENCH_SAMPLES; s++) {
            mpc_verify_pool_t vpool;
            uint64_t t0, t1;

            p0.rng = bargs[0].rng_before_ver;
            mpc_replay_reset(&rep, bargs[0].round_before_ver);

            t0 = read_cycles();
            if (mpc_verify_pool_gen(&p0, &vpool, m_batch, BENCH_KAPPA,
                                    1) != MPC_OK ||
                mpc_verify(&p0, &tr, BENCH_KAPPA, &vpool) != MPC_OK) {
                fprintf(stderr, "bench_mpc: verify replay failed\n");
                exit(1);
            }
            t1 = read_cycles();
            mpc_verify_pool_free(&vpool);

            if (s >= 0) {
                ver_samples[s] = t1 - t0;
            }
        }

        mpc_transcript_free(&tr);
        mpc_party_free(&p0);
    }

    qsort(mul_samples, BENCH_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(ver_samples, BENCH_SAMPLES, sizeof(uint64_t), cmp_u64);

    compute_analytical_bytes(n, m_batch, BENCH_KAPPA, verify_reps,
                             &asymp_b, &formula_b, &ver_core_b,
                             &ver_full_b);
    compute_analytical_bytes(n, m_batch, 4096U, verify_reps, &dummy1,
                             &dummy2, &ver_k4096_core_b,
                             &ver_k4096_full_b);

    {
        double cyc_per_mul =
            (double)mul_samples[BENCH_SAMPLES / 2] / (double)m_batch;
        uint64_t cyc_ver_tot = ver_samples[BENCH_SAMPLES / 2];
        double cyc_ver_per_mul = (double)cyc_ver_tot / (double)m_batch;
        double diff_pct = ((mean_mul_b - formula_b) / formula_b) * 100.0;

        printf(
            "  n=%3zu (t=%2zu) | mul: %6.3f B/mul [model %6.3f, asymp "
            "%6.3f, diff %+5.2f%%; +degchk %5.3f B] %7.1f cyc/mul | "
            "ver(k=%u): %7.1f KB (%5.2f B/mul, model_k4096 %6.1f KB) "
            "%8.2f Mcyc (%5.1f cyc/mul)\n",
            n, t, mean_mul_b, formula_b, asymp_b, diff_pct, mean_deg_b,
            cyc_per_mul, BENCH_KAPPA, mean_ver_b / 1000.0,
            mean_ver_b / (double)m_batch, ver_k4096_core_b / 1000.0,
            (double)cyc_ver_tot / 1e6, cyc_ver_per_mul);
    }

    for (i = 0U; i < n; i++) {
        mpc_party_free(&parties[i]);
    }
    mpc_sim_free(sim);
    free(eps);
    free(parties);
    free(bargs);
    free(arg_ptrs);
    free(x_sec);
    free(y_sec);
    free(z_rec);
    free(x_sh);
    free(y_sh);
    free(z_sh);
    free(sh_ptrs);
    free(csh_ptrs);
}

int main(int argc, char **argv)
{
    static const size_t ns[5] = {3U, 7U, 15U, 31U, 127U};
    size_t verify_reps = MPC_DEFAULT_VERIFY_REPS;
    size_t max_n = 127U;
    size_t idx;

    if (argc >= 2) {
        long v = strtol(argv[1], NULL, 10);
        if (v >= 1 && v <= 16) {
            verify_reps = (size_t)v;
        }
    }
    if (argc >= 3) {
        long v = strtol(argv[2], NULL, 10);
        if (v >= 3) {
            max_n = (size_t)v;
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf(
        "MPC backend benchmark (M=%u, kappa=%u, r=%zu, backend=%s, "
        "decimal "
        "KB):\n",
        BENCH_BATCH_M, BENCH_KAPPA, verify_reps,
        sieve_backend_name(sieve_get_backend()));

    for (idx = 0U; idx < 5U; idx++) {
        if (ns[idx] <= max_n) {
            run_bench_for_n(ns[idx], verify_reps);
        }
    }
    return 0;
}
