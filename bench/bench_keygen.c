/*
 * Benchmark for dealer-free distributed key generation and exact key
 * import across n = 3..15 (threshold t = (n - 1) / 2):
 *   - Measures exact round count, mean per-party communication (bytes and
 *     decimal KB), and contention-free single-party CPU time and cycles
 * via deterministic Party-0 replay (`mpc_replay_t`).
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "prep/prep.h"

static inline uint64_t read_cycles_kg(void)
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

static uint64_t monotonic_ns_kg(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64_kg(const void *a, const void *b)
{
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

static FILE *g_kg_csv = NULL;

static FILE *open_kg_csv(void)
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
        fprintf(fp,
                "param_set,backend,phase,n,t,verify_reps,samples,rounds,"
                "mean_bytes_per_party,median_ms,p25_ms,p75_ms,min_ms,"
                "max_ms,median_mcyc\n");
    }
    return fp;
}

typedef struct {
    int is_import;
    size_t importer_idx;
    const uint8_t *sid;
    const uint8_t *orig_sk;
    const uint8_t *orig_pk;
    sieve_party_key_t *key_out;
    mpc_rng_t saved_rng;
} bench_kg_arg_t;

static int bench_kg_worker(mpc_party_t *party, void *varg)
{
    bench_kg_arg_t *a = (bench_kg_arg_t *)varg;
    int rc;

    mpc_party_reset_stats(party);
    a->saved_rng = party->rng;
    if (!a->is_import) {
        rc = sieve_keygen_party(party, a->sid, a->key_out, NULL);
    } else {
        const uint8_t *my_sk =
            (party->self_idx == a->importer_idx) ? a->orig_sk : NULL;
        rc = sieve_import_party(party, a->sid, a->importer_idx, my_sk,
                                a->orig_pk, a->key_out, NULL);
    }
    return (rc == SIEVE_PREP_OK) ? MPC_OK : MPC_ABORT;
}

static void bench_one_n(size_t n, int is_import, int replay_iters,
                        size_t verify_reps)
{
    size_t t = (n - 1U) / 2U;
    uint8_t party_ids[SHAMIR_MAX_PARTIES];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t kg_seed[MLDSA_SEEDBYTES];
    uint8_t orig_pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t orig_sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    uint8_t p0_seed[32];

    mpc_sim_shared_t *sim = NULL;
    mpc_sim_endpoint_t *eps =
        (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    mpc_party_t *parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    bench_kg_arg_t *args = (bench_kg_arg_t *)calloc(n, sizeof(*args));
    void **arg_ptrs = (void **)calloc(n, sizeof(void *));

    double sum_bytes = 0.0;
    double mean_bytes = 0.0;
    size_t rounds_exec = 0U;
    uint64_t ns_samples[64];
    uint64_t cyc_samples[64];
    size_t i;
    int s;

    if (!eps || !parties || !keys || !args || !arg_ptrs) {
        fprintf(stderr, "bench_keygen: allocation failed\n");
        exit(1);
    }
    memset(keys, 0, n * sizeof(*keys));
    if (replay_iters > 64) {
        replay_iters = 64;
    }

    for (i = 0U; i < n; i++) {
        party_ids[i] = (uint8_t)(i + 1U);
    }
    for (i = 0U; i < 32U; i++) {
        sid[i] = (uint8_t)(0x41U + i * 3U + n);
        kg_seed[i] = (uint8_t)(0x73U + i * 5U + n);
    }
    if (mld_sign_keypair_internal(orig_pk, orig_sk, kg_seed, NULL) != 0 ||
        mpc_sim_init(&sim, eps, n, 16384U, 1) != MPC_OK) {
        fprintf(stderr, "bench_keygen: setup failed\n");
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        uint8_t pseed[32];
        size_t b;
        for (b = 0U; b < 32U; b++) {
            pseed[b] =
                (uint8_t)(i * 41U + b * 17U + 9U + (size_t)is_import);
        }
        if (i == 0U) {
            memcpy(p0_seed, pseed, 32U);
        }
        if (mpc_party_init_bench_seed(&parties[i], n, t, i, party_ids,
                                      &eps[i].transport,
                                      pseed) != MPC_OK ||
            mpc_party_set_verify_reps(&parties[i], verify_reps) !=
                MPC_OK) {
            fprintf(stderr, "bench_keygen: party init failed\n");
            exit(1);
        }
        args[i].is_import = is_import;
        args[i].importer_idx = 0U;
        args[i].sid = sid;
        args[i].orig_sk = orig_sk;
        args[i].orig_pk = orig_pk;
        args[i].key_out = &keys[i];
        arg_ptrs[i] = &args[i];
    }

    if (mpc_sim_run(sim, parties, n, bench_kg_worker, arg_ptrs, NULL) !=
        MPC_OK) {
        fprintf(stderr, "bench_keygen: live run failed for n=%zu\n", n);
        exit(1);
    }

    rounds_exec = parties[0].rounds_executed;
    for (i = 0U; i < n; i++) {
        sum_bytes += (double)parties[i].total_bytes_sent;
    }
    mean_bytes = sum_bytes / (double)n;

    {
        mpc_replay_t rep;
        mpc_party_t p0;
        sieve_party_key_t *p0_key =
            (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*p0_key));

        if (!p0_key || mpc_replay_init(&rep, sim) != MPC_OK ||
            mpc_party_init_bench_seed(&p0, n, t, 0U, party_ids,
                                      &rep.transport, p0_seed) != MPC_OK ||
            mpc_party_set_verify_reps(&p0, verify_reps) != MPC_OK) {
            fprintf(stderr, "bench_keygen: replay init failed\n");
            exit(1);
        }
        memset(p0_key, 0, sizeof(*p0_key));

        for (s = 0; s < replay_iters; s++) {
            uint64_t t0, t1, c0, c1;
            int rc;
            p0.rng = args[0].saved_rng;
            mpc_replay_reset(&rep, 0U);
            t0 = monotonic_ns_kg();
            c0 = read_cycles_kg();
            if (!is_import) {
                rc = sieve_keygen_party(&p0, sid, p0_key, NULL);
            } else {
                rc = sieve_import_party(&p0, sid, 0U, orig_sk, orig_pk,
                                        p0_key, NULL);
            }
            c1 = read_cycles_kg();
            t1 = monotonic_ns_kg();
            if (rc != SIEVE_PREP_OK) {
                fprintf(stderr, "bench_keygen: replay failed\n");
                exit(1);
            }
            ns_samples[s] = t1 - t0;
            cyc_samples[s] = c1 - c0;
        }

        sieve_party_key_free(p0_key);
        free(p0_key);
        mpc_party_free(&p0);
    }

    qsort(ns_samples, (size_t)replay_iters, sizeof(uint64_t), cmp_u64_kg);
    qsort(cyc_samples, (size_t)replay_iters, sizeof(uint64_t), cmp_u64_kg);

    {
        double ms = (double)ns_samples[replay_iters / 2] / 1e6;
        double p25_ms = (double)ns_samples[replay_iters / 4] / 1e6;
        double p75_ms = (double)ns_samples[(3 * replay_iters) / 4] / 1e6;
        double min_ms = (double)ns_samples[0] / 1e6;
        double max_ms = (double)ns_samples[replay_iters - 1] / 1e6;
        double mcyc = (double)cyc_samples[replay_iters / 2] / 1e6;
        if (!is_import) {
            printf(
                "  %-6s n=%2zu (t=%zu) | rounds=%2zu | %8.0f B/party "
                "(%6.2f kB) | %6.2f ms (%6.2f Mcyc)\n",
                "keygen", n, t, rounds_exec, mean_bytes, mean_bytes / 1e3,
                ms, mcyc);
        } else {
            printf(
                "  %-6s n=%2zu (t=%zu) | rounds=%2zu | %8.0f B/party "
                "(%6.2f kB, imp=%" PRIu64 " B, peer=%" PRIu64
                " B) | "
                "%6.2f ms (%6.2f Mcyc)\n",
                "import", n, t, rounds_exec, mean_bytes, mean_bytes / 1e3,
                parties[0].total_bytes_sent, parties[1].total_bytes_sent,
                ms, mcyc);
        }
        if (g_kg_csv) {
            fprintf(g_kg_csv,
                    "%d,%s,%s,%zu,%zu,%zu,%d,%zu,%.1f,%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f\n",
                    MLD_CONFIG_PARAMETER_SET,
                    sieve_backend_name(sieve_get_backend()),
                    is_import ? "import" : "keygen", n, t, verify_reps,
                    replay_iters, rounds_exec, mean_bytes, ms, p25_ms,
                    p75_ms, min_ms, max_ms, mcyc);
            fflush(g_kg_csv);
        }
        fflush(stdout);
    }

    for (i = 0U; i < n; i++) {
        mpc_party_free(&parties[i]);
        sieve_party_key_free(&keys[i]);
    }
    mpc_sim_free(sim);
    free(eps);
    free(parties);
    free(keys);
    free(args);
    free(arg_ptrs);
}

int main(int argc, char **argv)
{
    static const size_t default_ns[8] = {3U,  5U,  7U,  9U,
                                         11U, 13U, 15U, 31U};
    size_t max_n = 15U;
    int replay_iters = 21;
    size_t verify_reps = MPC_DEFAULT_VERIFY_REPS;
    size_t idx;

    if (argc >= 2) {
        long v = strtol(argv[1], NULL, 10);
        if (v >= 3) {
            max_n = (size_t)v;
        }
    }
    if (argc >= 3) {
        long v = strtol(argv[2], NULL, 10);
        if (v >= 1 && v <= 63) {
            replay_iters = (int)v;
        }
    }
    if (argc >= 4) {
        long v = strtol(argv[3], NULL, 10);
        if (v >= 1 && v <= 16) {
            verify_reps = (size_t)v;
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    g_kg_csv = open_kg_csv();
    printf(
        "ML-DSA-%d keygen & import benchmark (backend=%s, r=%zu, "
        "iters=%d):\n",
        MLD_CONFIG_PARAMETER_SET, sieve_backend_name(sieve_get_backend()),
        verify_reps, replay_iters);
    fflush(stdout);

    for (idx = 0U; idx < 8U; idx++) {
        size_t n = default_ns[idx];
        if (n <= max_n) {
            bench_one_n(n, 0, replay_iters, verify_reps);
        }
    }
    for (idx = 0U; idx < 8U; idx++) {
        size_t n = default_ns[idx];
        if (n <= max_n) {
            bench_one_n(n, 1, replay_iters, verify_reps);
        }
    }

    if (g_kg_csv) {
        fclose(g_kg_csv);
    }
    return 0;
}
