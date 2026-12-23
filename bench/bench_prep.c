/*
 * Distributed presignature generation benchmark for threshold ML-DSA.
 *
 * Measures exact round count, mean per-party communication per attempt
 * (decimal MB = 10^6 bytes), analytical communication model comparison,
 * and contention-free single-thread local CPU time and cycles per attempt
 * via deterministic Party-0 replay (`mpc_replay_t`) for n in {3, 7, 31,
 * 127} with threshold t = (n - 1) / 2.
 */

#ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#endif
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#ifdef __GLIBC__
#    include <malloc.h>
#endif
#ifdef __linux__
#    include <sched.h>
#endif

#include "prep/prep.h"
#include "sieve_profile.h"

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

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

static long current_maxrss_kb(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0L;
    }
    return ru.ru_maxrss;
}

/*
 * Pin the calling thread to the lowest W CPUs of its current affinity
 * mask, W = SIEVE_PREP_THREADS (default 1), so the replay (and its
 * verifier worker threads, which inherit the mask) runs on W cores.
 */
static void pin_self_lowest_cpu(void)
{
#ifdef __linux__
    cpu_set_t set, sel;
    size_t c, want = 1U, got = 0U;
    const char *env = getenv("SIEVE_PREP_THREADS");
    if (env != NULL) {
        long v = strtol(env, NULL, 10);
        if (v > 1L && v <= 64L) {
            want = (size_t)v;
        }
    }
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return;
    }
    CPU_ZERO(&sel);
    for (c = 0U; c < (size_t)CPU_SETSIZE && got < want; c++) {
        if (CPU_ISSET(c, &set)) {
            CPU_SET(c, &sel);
            got++;
        }
    }
    if (got > 0U) {
        (void)sched_setaffinity(0, sizeof(sel), &sel);
    }
#endif
}

/*
 * Optional start barrier for concurrent benchmark processes: with
 * SIEVE_BENCH_READY_FILE and SIEVE_BENCH_GO_FILE set, create the first
 * file after setup and wait until the second exists before timing.
 */
static void wait_for_go(void)
{
    const char *ready = getenv("SIEVE_BENCH_READY_FILE");
    const char *go = getenv("SIEVE_BENCH_GO_FILE");
    FILE *fp;
    if (ready == NULL || go == NULL) {
        return;
    }
    fp = fopen(ready, "w");
    if (fp != NULL) {
        fclose(fp);
    }
    for (;;) {
        struct timespec ts = {0, 1000000L};
        fp = fopen(go, "r");
        if (fp != NULL) {
            fclose(fp);
            return;
        }
        (void)nanosleep(&ts, NULL);
    }
}

static void unpin_self(const void *saved)
{
#ifdef __linux__
    (void)sched_setaffinity(0, sizeof(cpu_set_t),
                            (const cpu_set_t *)saved);
#else
    (void)saved;
#endif
}

static FILE *g_prep_csv = NULL;

static FILE *open_prep_csv(void)
{
    const char *env_csv = getenv("SIEVE_BENCH_CSV");
    FILE *fp;
    if (!env_csv || env_csv[0] == '\0') {
        return NULL;
    }
    fp = fopen(env_csv, "a+");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) == 0 && ftell(fp) == 0L) {
        fprintf(
            fp,
            "param_set,backend,mode,n,t,batch_B,verify_reps,samples,"
            "rounds,bytes_per_attempt,mb_per_attempt,model_mb_per_attempt,"
            "median_ms_per_attempt,p25_ms_per_attempt,p75_ms_per_attempt,"
            "min_ms_per_attempt,max_ms_per_attempt,"
            "median_mcyc_per_attempt,rss_mb\n");
    }
    return fp;
}

/*
 * Analytical communication model (decimal MB = 10^6 bytes per party per
 * attempt) at n = 2*t + 1 for a batch of `batch_B` attempts:
 *   - Batch 1: `M_c` multiplications (`A_dn` public-scalar, `M_c - A_dn`
 *     private), `R_rand` random sharings, `S` early square openings, `C_m`
 *     22-bit packed flag openings, and 1-level Goyal-Song verification
 *     (`kappa = 4096`).
 *   - Post phase: `O_post = B * (6*W + 3*D + 4)` re-randomized degree-t
 *     openings (direct `n - 1` or batched `2*(n - 1)/(t + 1)` elements per
 *     value, plus one degree-t zero sharing each), `M_v = 258 * B * L`
 *     degree-2t masked scalars (direct `n - 1` or coordinator `2*(n -
 * 1)/n` elements per scalar, plus one degree-2t zero sharing each), `B *
 * Z` degree-2t online zero sharings, and the second 1-level Goyal-Song
 *     verification (`M' = 258 * B * L`, `M'_ver = 3 * D * B * L`).
 */
static double analytical_mb_per_attempt(size_t n, size_t batch_B,
                                        int batched, size_t verify_reps,
                                        const sieve_prep_verify_opts_t *vo)
{
    size_t t = (n - 1U) / 2U;
    size_t bw = batch_B * SIEVE_W;
    size_t bz = batch_B * SIEVE_Z;
    size_t bd = batch_B * SIEVE_PREP_D;
    size_t bl = batch_B * SIEVE_SLOTS;
    double p_c = ((double)FQ_Q / (double)(1UL << 23)) *
                 pow(1.0 - 1.0 / (double)FQ_Q, 23.0);
    double p_y = pow(1.0 - 1.0 / (double)FQ_Q, (double)SIEVE_PREP_BY);
    size_t cw = sieve_prep_pool_size(bw, p_c, SIEVE_PREP_POOL_U);
    size_t cov = sieve_prep_pool_size(batch_B, p_c, SIEVE_PREP_POOL_U);
    size_t cy = sieve_prep_pool_size(bz, p_y, SIEVE_PREP_POOL_U);

    size_t a_delta = (SIEVE_DELTA == 44U) ? 109U : 105U;
    size_t c_y = (MLD_CONFIG_PARAMETER_SET == 44)
                     ? 39U
                     : ((MLD_CONFIG_PARAMETER_SET == 65) ? 42U : 40U);
    size_t s_sq = (cw + cov) * FQ_BITS + cy * (size_t)SIEVE_PREP_BY;
    size_t m_c = s_sq + cw * a_delta + cov * 104U +
                 (3U * bw + 2U * batch_B) * 22U + bw * (SIEVE_DELTA - 2U) +
                 cy * c_y + bd + bd * (SIEVE_SLOTS - 1U) +
                 bl * (SIEVE_GATE_DEG - 1U) + (MLDSA_N + 1U) * bl;
    size_t a_dn = ((SIEVE_DELTA == 44U) ? 6U : 4U) * cw + 4U * cov +
                  (3U * bw + 2U * batch_B) + bw + bd + bl;
    size_t m_priv = m_c - a_dn;

    size_t r_rand = s_sq + cw + (3U * bw + 2U * batch_B) + bw + bd + bl +
                    2U * bd + (MLDSA_N + 2U) * bl + bz;
    size_t o_post = batch_B * (6U * SIEVE_W + 3U * SIEVE_PREP_D + 4U);
    size_t m_v = (MLDSA_N + 2U) * bl;
    size_t z_tot = o_post + bz + m_v;
    size_t flag_words = (cw + cov + 21U) / 22U;
    size_t num_chk_cl = (2U * t < n - 1U) ? 3U : 2U;

    double nm1 = (double)(n - 1U);
    double tp1 = (double)(t + 1U);
    double vr = (double)verify_reps;
    double elems = 0.0;

    /* Dealing: random + zero + expanded double pairs + DN masks + degree
     * check. */
    elems += nm1 * ((double)(r_rand + a_dn + z_tot) / tp1);
    elems +=
        2.0 * nm1 * (((double)t * ceil((double)m_priv / (double)n)) / tp1);
    elems += nm1 * 4.0 * vr * (double)(1U + num_chk_cl + 1U + num_chk_cl);

    /* Multiplications in Batch 1 (2 rounds per gate via coordinators). */
    elems += 2.0 * nm1 * ((double)m_c / (double)n);

    /* Squares (2-round batched open) + packed flag words (direct open). */
    elems += 2.0 * nm1 * ((double)s_sq / tp1);
    elems += nm1 * (double)flag_words;

    /* Verifier 1 and Verifier 2 with power-of-two coset-NTT kappa. */
    {
        size_t req_k1 = (vo != NULL) ? vo->kappa1 : 0U;
        size_t req_k2 = (vo != NULL) ? vo->kappa2 : 0U;
        size_t req_lv = (vo != NULL) ? vo->target_levels : 0U;
        size_t k1 = sieve_prep_choose_verify_kappa(m_c, req_k1, req_lv);
        size_t l1 = mpc_verify_num_reductions(m_c, k1);
        size_t h1 = m_c;
        size_t lv;
        size_t m_ver2 = 3U * SIEVE_PREP_D * bl;
        size_t k2 = sieve_prep_choose_verify_kappa(m_ver2, req_k2, req_lv);
        size_t l2 = mpc_verify_num_reductions(m_ver2, k2);
        size_t h2 = m_ver2;
        size_t qv1, qv2, jc1, jc2;
        for (lv = 0U; lv < l1; lv++) {
            h1 = (h1 + k1 - 1U) / k1;
        }
        for (lv = 0U; lv < l2; lv++) {
            h2 = (h2 + k2 - 1U) / k2;
        }
        qv1 = 2U * l1 * (k1 - 1U) + 2U * h1;
        qv2 = 2U * l2 * (k2 - 1U) + 2U * h2;
        jc1 = l1 + 2U;
        jc2 = l2 + 2U;
        elems += nm1 * 4.0 * vr * (double)(qv1 + jc1 + 3U + (n + 1U)) +
                 nm1 * ceil((double)(4U * (jc1 + 2U)) * vr / tp1);
        elems += nm1 * 4.0 * vr * (double)(qv2 + jc2 + 3U + 1U) +
                 nm1 * ceil((double)(4U * (jc2 + 2U)) * vr / tp1);
    }

    /* Post openings + Mode V compaction scalars. */
    if (!batched) {
        elems += nm1 * (double)o_post;
        elems += nm1 * (double)m_v;
    } else {
        elems += 2.0 * nm1 * ((double)o_post / tp1);
        elems += 2.0 * nm1 * ((double)m_v / (double)n);
    }

    return (elems * (23.0 / 8.0)) / ((double)batch_B * 1e6);
}

typedef struct {
    const sieve_party_key_t *key;
    const uint8_t *sid;
    const uint64_t *bids;
    size_t batch_B;
    sieve_prep_open_mode_t mode;
    const sieve_prep_verify_opts_t *vopts;
    sieve_presig_bundle_t *bundles;
    uint8_t *ov;
    mpc_rng_t saved_rng;
} bench_prep_arg_t;

static int bench_prep_worker(mpc_party_t *party, void *varg)
{
    bench_prep_arg_t *a = (bench_prep_arg_t *)varg;
    mpc_party_reset_stats(party);
    a->saved_rng = party->rng;
    return (sieve_prep_batch_party_opts(
                party, a->key, a->sid, a->bids, a->batch_B,
                SIEVE_MODE_ABORT, a->key->t, a->mode, a->vopts, a->bundles,
                a->ov, NULL) == SIEVE_PREP_OK)
               ? MPC_OK
               : MPC_ABORT;
}

static void bench_mode_for_n(size_t n, sieve_prep_open_mode_t mode,
                             size_t batch_B, int replay_iters,
                             size_t verify_reps,
                             const sieve_prep_verify_opts_t *vopts)
{
    size_t t = (n - 1U) / 2U;
    int is_batched = (mode == SIEVE_PREP_OPEN_BATCHED ||
                      (mode == SIEVE_PREP_OPEN_AUTO && n > 3U))
                         ? 1
                         : 0;
    uint8_t party_ids[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t p0_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint64_t bids[32];

    mpc_sim_shared_t *sim = NULL;
    mpc_sim_endpoint_t *eps =
        (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    mpc_party_t *parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n * batch_B, sizeof(*bundles));
    uint8_t *ov = (uint8_t *)calloc(n * batch_B, sizeof(uint8_t));
    bench_prep_arg_t *args = (bench_prep_arg_t *)calloc(n, sizeof(*args));
    void **arg_ptrs = (void **)calloc(n, sizeof(void *));

    double sum_bytes = 0.0;
    double bytes_per_att, mb_per_att, model_mb, diff_pct;
    size_t rounds_exec;
    uint64_t ns_samples[1000];
    uint64_t cyc_samples[1000];
    size_t i, m;
    int s;

    if (!eps || !parties || !dealer || !keys || !bundles || !ov || !args ||
        !arg_ptrs) {
        fprintf(stderr, "bench_prep: allocation failed\n");
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        party_ids[i] = (uint8_t)(i + 1U);
    }
    for (i = 0U; i < MLDSA_SEEDBYTES; i++) {
        key_seed[i] = (uint8_t)(0x21U + i);
    }
    for (i = 0U; i < 32U; i++) {
        share_seed[i] = (uint8_t)(0x53U + i);
        sid[i] = (uint8_t)(0x97U + i);
    }
    for (m = 0U; m < batch_B; m++) {
        bids[m] = (uint64_t)(m + 1U);
    }

    if (sieve_dealer_keygen(dealer, keys, party_ids, n, t, key_seed,
                            share_seed) != 0 ||
        mpc_sim_init(&sim, eps, n, 16384U, 1) != MPC_OK) {
        fprintf(stderr, "bench_prep: setup failed\n");
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        uint8_t pseed[32];
        size_t b;
        for (b = 0U; b < 32U; b++) {
            pseed[b] = (uint8_t)(i * 37U + b * 13U + 5U);
        }
        if (i == 0U) {
            memcpy(p0_seed, pseed, 32U);
        }
        if (mpc_party_init_bench_seed(&parties[i], n, t, i, party_ids,
                                      &eps[i].transport,
                                      pseed) != MPC_OK ||
            mpc_party_set_verify_reps(&parties[i], verify_reps) !=
                MPC_OK) {
            fprintf(stderr, "bench_prep: party init failed\n");
            exit(1);
        }
        args[i].key = &keys[i];
        args[i].sid = sid;
        args[i].bids = bids;
        args[i].batch_B = batch_B;
        args[i].mode = mode;
        args[i].vopts = vopts;
        args[i].bundles = bundles + i * batch_B;
        args[i].ov = ov + i * batch_B;
        arg_ptrs[i] = &args[i];
    }

    if (mpc_sim_run(sim, parties, n, bench_prep_worker, arg_ptrs, NULL) !=
        MPC_OK) {
        fprintf(stderr, "bench_prep: live run failed for n=%zu\n", n);
        exit(1);
    }

    rounds_exec = parties[0].rounds_executed;
    for (i = 0U; i < n; i++) {
        sum_bytes += (double)parties[i].total_bytes_sent;
    }
    bytes_per_att = (sum_bytes / (double)n) / (double)batch_B;
    mb_per_att = bytes_per_att / 1e6;
    model_mb = analytical_mb_per_attempt(n, batch_B, is_batched,
                                         verify_reps, vopts);
    diff_pct = ((mb_per_att - model_mb) / model_mb) * 100.0;

    /* Free n-party bundles before Party-0 single-thread replay. */
    free(bundles);
    bundles = NULL;

    {
        mpc_replay_t rep;
        mpc_party_t p0;
        sieve_presig_bundle_t *p0_bundles =
            (sieve_presig_bundle_t *)calloc(batch_B, sizeof(*p0_bundles));
        uint8_t *p0_ov = (uint8_t *)calloc(batch_B, sizeof(uint8_t));

        if (!p0_bundles || !p0_ov ||
            mpc_replay_init(&rep, sim) != MPC_OK ||
            mpc_party_init_bench_seed(&p0, n, t, 0U, party_ids,
                                      &rep.transport, p0_seed) != MPC_OK ||
            mpc_party_set_verify_reps(&p0, verify_reps) != MPC_OK) {
            fprintf(stderr, "bench_prep: replay init failed\n");
            exit(1);
        }

#ifdef __linux__
        cpu_set_t saved_aff;
        CPU_ZERO(&saved_aff);
        (void)sched_getaffinity(0, sizeof(saved_aff), &saved_aff);
#else
        int saved_aff = 0;
#endif
        pin_self_lowest_cpu();
        wait_for_go();
#ifdef SIEVE_PROFILE
        sieve_prof_reset();
#endif
        for (s = 0; s < replay_iters; s++) {
            uint64_t t0, t1, c0, c1;
            p0.rng = args[0].saved_rng;
            mpc_replay_reset(&rep, 0U);
            t0 = monotonic_ns();
            c0 = read_cycles();
            if (sieve_prep_batch_party_opts(&p0, &keys[0], sid, bids,
                                            batch_B, SIEVE_MODE_ABORT, t,
                                            mode, vopts, p0_bundles, p0_ov,
                                            NULL) != SIEVE_PREP_OK) {
                fprintf(stderr, "bench_prep: replay failed\n");
                exit(1);
            }
            c1 = read_cycles();
            t1 = monotonic_ns();
            ns_samples[s] = t1 - t0;
            cyc_samples[s] = c1 - c0;
        }

        unpin_self(&saved_aff);
        mpc_party_free(&p0);
        free(p0_bundles);
        free(p0_ov);
    }

    {
        const char *env_ps = getenv("SIEVE_BENCH_PRINT_SAMPLES");
        if (env_ps != NULL && env_ps[0] == '1') {
            for (s = 0; s < replay_iters; s++) {
                printf("  sample n=%zu batch_ms=%.3f\n", n,
                       (double)ns_samples[s] / 1e6);
            }
        }
    }
    qsort(ns_samples, (size_t)replay_iters, sizeof(uint64_t), cmp_u64);
    qsort(cyc_samples, (size_t)replay_iters, sizeof(uint64_t), cmp_u64);

    {
        double ms_per_att =
            ((double)ns_samples[replay_iters / 2] / 1e6) / (double)batch_B;
        double mcyc_per_att =
            ((double)cyc_samples[replay_iters / 2] / 1e6) /
            (double)batch_B;
        double rss_mb = (double)current_maxrss_kb() / 1024.0;
        double p25_ms =
            ((double)ns_samples[replay_iters / 4] / 1e6) / (double)batch_B;
        double p75_ms =
            ((double)ns_samples[(3 * replay_iters) / 4] / 1e6) /
            (double)batch_B;
        double min_ms = ((double)ns_samples[0] / 1e6) / (double)batch_B;
        double max_ms =
            ((double)ns_samples[replay_iters - 1] / 1e6) / (double)batch_B;
        printf(
            "  n=%3zu (t=%2zu, %-7s, B=%2zu, r=%zu) | rounds=%2zu | "
            "%10.1f B/att (%6.2f MB/att, model %6.2f MB, %+5.2f%%) | "
            "%7.2f ms/att (%7.1f Mcyc) | rss=%.0f MB\n",
            n, t, is_batched ? "batched" : "direct", batch_B, verify_reps,
            rounds_exec, bytes_per_att, mb_per_att, model_mb, diff_pct,
            ms_per_att, mcyc_per_att, rss_mb);
        if (g_prep_csv) {
            fprintf(g_prep_csv,
                    "%d,%s,%s,%zu,%zu,%zu,%zu,%d,%zu,%.1f,%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,%.3f,%.2f,%.1f\n",
                    MLD_CONFIG_PARAMETER_SET,
                    sieve_backend_name(sieve_get_backend()),
                    is_batched ? "batched" : "direct", n, t, batch_B,
                    verify_reps, replay_iters, rounds_exec, bytes_per_att,
                    mb_per_att, model_mb, ms_per_att, p25_ms, p75_ms,
                    min_ms, max_ms, mcyc_per_att, rss_mb);
            fflush(g_prep_csv);
        }
#ifdef SIEVE_PROFILE
        {
            double ghz =
                (ms_per_att > 0.0) ? (mcyc_per_att / ms_per_att) : 3.6;
            sieve_prof_print_prep((double)replay_iters * (double)batch_B,
                                  ghz);
        }
#endif
        fflush(stdout);
    }

    for (i = 0U; i < n; i++) {
        mpc_party_free(&parties[i]);
        sieve_party_key_free(&keys[i]);
    }
    mpc_sim_free(sim);
    sieve_dealer_free(dealer);
    free(eps);
    free(parties);
    free(dealer);
    free(keys);
    free(ov);
    free(args);
    free(arg_ptrs);
#ifdef __GLIBC__
    (void)malloc_trim(0U);
#endif
}

int main(int argc, char **argv)
{
    static const size_t default_ns[5] = {3U, 7U, 15U, 31U, 127U};
    size_t max_n = 31U;
    size_t only_n = 0U;
    size_t custom_B = SIEVE_PREP_DEFAULT_B;
    int mode_sel = 0; /* 0 = both, 1 = direct, 2 = batched, 3 = auto */
    size_t verify_reps = MPC_DEFAULT_VERIFY_REPS;
    sieve_prep_verify_opts_t vopts = {0U, 0U, 0U};
    const sieve_prep_verify_opts_t *vopts_ptr = NULL;
    size_t idx;

    if (argc >= 2) {
        long v = strtol(argv[1], NULL, 10);
        if (v > 0) {
            max_n = (size_t)v;
        }
    }
    if (argc >= 3) {
        long v = strtol(argv[2], NULL, 10);
        if (v > 0) {
            only_n = (size_t)v;
        }
    }
    if (argc >= 4) {
        long v = strtol(argv[3], NULL, 10);
        if (v > 0 && v <= 32) {
            custom_B = (size_t)v;
        }
    }
    if (argc >= 5) {
        long v = strtol(argv[4], NULL, 10);
        if (v >= 0 && v <= 3) {
            mode_sel = (int)v;
        }
    }
    if (argc >= 6) {
        long v = strtol(argv[5], NULL, 10);
        if (v >= 1 && v <= 16) {
            verify_reps = (size_t)v;
        }
    }
    if (argc >= 7) {
        long v = strtol(argv[6], NULL, 10);
        if (v >= 0 && v <= 4096) {
            vopts.kappa1 = (size_t)v;
            vopts.kappa2 = (size_t)v;
            if (v > 0) {
                vopts_ptr = &vopts;
            }
        }
    }
    if (argc >= 8) {
        long v = strtol(argv[7], NULL, 10);
        if (v >= 0 && v <= 32) {
            vopts.target_levels = (size_t)v;
            if (v > 0) {
                vopts_ptr = &vopts;
            }
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    g_prep_csv = open_prep_csv();
    printf(
        "ML-DSA-%d preprocessing benchmark (backend=%s, B=%zu, "
        "L=%u, r=%zu, kappa=%zu, L_red=%zu, decimal MB):\n",
        MLD_CONFIG_PARAMETER_SET, sieve_backend_name(sieve_get_backend()),
        custom_B, SIEVE_SLOTS, verify_reps, vopts.kappa1,
        vopts.target_levels);
    fflush(stdout);

    for (idx = 0U; idx < 6U; idx++) {
        /* An explicit n outside the default list runs as a sixth entry. */
        size_t n = (idx < 5U) ? default_ns[idx] : only_n;
        if (idx == 5U &&
            (only_n == 0U || only_n == 3U || only_n == 7U ||
             only_n == 15U || only_n == 31U || only_n == 127U)) {
            continue;
        }
        int rep_iters = (n <= 7U) ? 3 : 1;
        const char *env_rep = getenv("SIEVE_BENCH_REPLAY");
        if (env_rep != NULL && env_rep[0] != '\0') {
            long v = strtol(env_rep, NULL, 10);
            if (v >= 1 && v <= 1000) {
                rep_iters = (int)v;
            }
        }
        if (only_n != 0U && n != only_n) {
            continue;
        }
        if (n > max_n) {
            continue;
        }
        if (mode_sel == 3) {
            bench_mode_for_n(n, SIEVE_PREP_OPEN_AUTO, custom_B, rep_iters,
                             verify_reps, vopts_ptr);
        } else {
            if (mode_sel == 0 || mode_sel == 1) {
                bench_mode_for_n(n, SIEVE_PREP_OPEN_DIRECT, custom_B,
                                 rep_iters, verify_reps, vopts_ptr);
            }
            if (mode_sel == 0 || mode_sel == 2) {
                bench_mode_for_n(n, SIEVE_PREP_OPEN_BATCHED, custom_B,
                                 rep_iters, verify_reps, vopts_ptr);
            }
        }
    }

    if (g_prep_csv) {
        fclose(g_prep_csv);
    }
    return 0;
}
