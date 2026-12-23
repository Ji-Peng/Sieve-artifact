/*
 * Online protocol and dealer benchmark for Sieve threshold ML-DSA.
 *
 * Measures per-party local CPU cycles in rounds 1, 2, and 3, exact bytes
 * per peer per round, and trusted-dealer presignature generation time for
 * n in {3, 7, 31, 127} with t = (n - 1) / 2.
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "protocol/protocol.h"
#include "sieve_profile.h"

static inline uint64_t read_cycles(void)
{
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi;
    __asm__ volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi)::"memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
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

#define NUM_SAMPLES 11

static FILE *g_csv = NULL;

static FILE *open_bench_csv(const char *header)
{
    const char *env_csv = getenv("SIEVE_BENCH_CSV");
    FILE *fp;
    long pos;

    if (!env_csv || env_csv[0] == '\0') {
        return NULL;
    }
    fp = fopen(env_csv, "a+");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) == 0) {
        pos = ftell(fp);
        if (pos == 0L) {
            fprintf(fp, "%s\n", header);
        }
    }
    return fp;
}

static void bench_for_n(size_t n, shamir_point_mode_t point_mode)
{
    const char *mode_tag =
        (point_mode == SHAMIR_POINTS_NTT) ? "ntt" : "seq";
    size_t t = (n - 1U) / 2U;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];

    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    int *outcomes = (int *)calloc(n, sizeof(int));
    sim_net_t net;

    const uint8_t *r1_ptrs[SHAMIR_MAX_PARTIES];
    size_t r1_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *r2_ptrs[SHAMIR_MAX_PARTIES];
    size_t r2_lens[SHAMIR_MAX_PARTIES];
    const uint8_t *r3_ptrs[SHAMIR_MAX_PARTIES];
    size_t r3_lens[SHAMIR_MAX_PARTIES];

    uint8_t r1_msg[SIEVE_R1_MSG_BYTES];
    uint8_t r2_msg[SIEVE_R2_MSG_BYTES];
    uint8_t r3_msg[SIEVE_R3_MSG_BYTES];
    uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

    uint64_t samples_r1[NUM_SAMPLES];
    uint64_t samples_r2[NUM_SAMPLES];
    uint64_t samples_r3_acc[NUM_SAMPLES];
    uint64_t samples_r3_rej[NUM_SAMPLES];

    int iters = (n <= 7U) ? 80 : ((n <= 31U) ? 40 : 12);
    int dealer_iters = (n <= 7U) ? 20 : ((n <= 31U) ? 8 : 3);
    uint64_t dealer_ns_total;
    uint64_t dealer_cyc_total;
    uint64_t pid_cur = 1ULL;
    size_t i, s_idx;
    int it;

    if (!dealer || !keys || !states || !bundles || !sigs || !outcomes) {
        fprintf(stderr, "FATAL: benchmark allocation failed\n");
        exit(1);
    }

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
        if (sieve_online_state_init(&states[i], n) != 0) {
            fprintf(stderr, "FATAL: state init failed\n");
            exit(1);
        }
    }
    if (sim_net_init(&net, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                     SIEVE_R3_MSG_BYTES) != 0) {
        fprintf(stderr, "FATAL: sim_net_init failed\n");
        exit(1);
    }

    for (i = 0U; i < MLDSA_SEEDBYTES; i++) {
        key_seed[i] = (uint8_t)(0x10U + i);
    }
    for (i = 0U; i < 32U; i++) {
        share_seed[i] = (uint8_t)(0x40U + i);
        sid[i] = (uint8_t)(0x80U + i);
    }

    if (sieve_dealer_keygen_ex(dealer, keys, parties, n, t, key_seed,
                               share_seed, point_mode) != 0) {
        fprintf(stderr, "FATAL: keygen failed\n");
        exit(1);
    }

    /* Warmup + measure dealer presignature generation time. */
    (void)sieve_dealer_presign(dealer, bundles, t, NULL);
    {
        uint64_t t0_ns = monotonic_ns();
        uint64_t c0 = read_cycles();
        for (it = 0; it < dealer_iters; it++) {
            if (sieve_dealer_presign(dealer, bundles, t, NULL) != 0) {
                fprintf(stderr, "FATAL: presign failed\n");
                exit(1);
            }
        }
        dealer_cyc_total = (read_cycles() - c0) / (uint64_t)dealer_iters;
        dealer_ns_total =
            (monotonic_ns() - t0_ns) / (uint64_t)dealer_iters;
    }

    /* Find one rejected attempt and measure Round 3 reject local cycles.
     */
    for (;;) {
        uint8_t msg[16];
        int rc;
        memset(msg, 0, sizeof(msg));
        msg[0] = (uint8_t)(pid_cur & 0xFFU);
        msg[1] = (uint8_t)((pid_cur >> 8) & 0xFFU);
        (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL, 0U);
        (void)sieve_dealer_presign(dealer, bundles, t, NULL);
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  pid_cur, mu, outcomes, sigs);
        if (rc == SIEVE_SIGN_REJECT) {
            break;
        }
        pid_cur++;
    }
    for (i = 0U; i < n; i++) {
        r3_ptrs[i] = sim_net_recv(&net, 2U, i, 0U, &r3_lens[i]);
    }
    for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
        uint64_t c0 = read_cycles();
        for (it = 0; it < iters; it++) {
            int rc;
            states[0].phase = SIEVE_PHASE_R2_DONE;
            (void)sieve_online_round3_send(&states[0], r3_msg);
            rc = sieve_online_round3_recv(&states[0], &keys[0], r3_ptrs,
                                          r3_lens, sig_buf);
            compiler_barrier(&rc);
        }
        samples_r3_rej[s_idx] = (read_cycles() - c0) / (uint64_t)iters;
    }

    /* Find one accepted attempt to capture full R1, R2, and R3 (accept).
     */
    pid_cur++;
    for (;;) {
        uint8_t msg[16];
        int rc;
        memset(msg, 0xA5, sizeof(msg));
        msg[0] = (uint8_t)(pid_cur & 0xFFU);
        msg[1] = (uint8_t)((pid_cur >> 8) & 0xFFU);
        sieve_presig_bundle_t saved_b0;
        (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL, 0U);
        (void)sieve_dealer_presign(dealer, bundles, t, NULL);
        saved_b0 = bundles[0];
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  pid_cur, mu, outcomes, sigs);
        if (rc == SIEVE_SIGN_ACCEPT) {
            bundles[0] = saved_b0;
            break;
        }
        pid_cur++;
    }

    for (i = 0U; i < n; i++) {
        r1_ptrs[i] = sim_net_recv(&net, 0U, i, 0U, &r1_lens[i]);
        r2_ptrs[i] = sim_net_recv(&net, 1U, i, 0U, &r2_lens[i]);
        r3_ptrs[i] = sim_net_recv(&net, 2U, i, 0U, &r3_lens[i]);
    }

    /* Benchmark Round 1 local computation on party 0. */
    for (it = 0; it < iters / 2 + 1; it++) {
        bundles[0].consumed = 0;
        (void)sieve_online_round1_send(&states[0], &keys[0], &bundles[0],
                                       sid, pid_cur, mu, r1_msg);
        (void)sieve_online_round1_recv(&states[0], &keys[0], r1_ptrs,
                                       r1_lens);
    }
#ifdef SIEVE_PROFILE
    sieve_prof_reset();
#endif
    for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
        uint64_t c0 = read_cycles();
        for (it = 0; it < iters; it++) {
            bundles[0].consumed = 0;
            (void)sieve_online_round1_send(&states[0], &keys[0],
                                           &bundles[0], sid, pid_cur, mu,
                                           r1_msg);
            (void)sieve_online_round1_recv(&states[0], &keys[0], r1_ptrs,
                                           r1_lens);
            compiler_barrier(states[0].c_tilde);
        }
        samples_r1[s_idx] = (read_cycles() - c0) / (uint64_t)iters;
    }

    /* Benchmark Round 2 local computation on party 0. */
    for (it = 0; it < iters / 2 + 1; it++) {
        states[0].phase = SIEVE_PHASE_R1_DONE;
        (void)sieve_online_round2_send(&states[0], &bundles[0], r2_msg);
        (void)sieve_online_round2_recv(&states[0], &keys[0], &bundles[0],
                                       r2_ptrs, r2_lens);
    }
#ifdef SIEVE_PROFILE
    g_sieve_prof_cycles[SPROF_ONL_R2_SEND] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R2_RECON] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R2_HORNER] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R2_CS1_REL] = 0ULL;
#endif
    for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
        uint64_t c0 = read_cycles();
        for (it = 0; it < iters; it++) {
            states[0].phase = SIEVE_PHASE_R1_DONE;
            (void)sieve_online_round2_send(&states[0], &bundles[0],
                                           r2_msg);
            (void)sieve_online_round2_recv(&states[0], &keys[0],
                                           &bundles[0], r2_ptrs, r2_lens);
            compiler_barrier(states[0].release_share);
        }
        samples_r2[s_idx] = (read_cycles() - c0) / (uint64_t)iters;
    }

    /* Benchmark Round 3 local computation (accepted attempt) on party 0.
     */
    for (it = 0; it < iters / 2 + 1; it++) {
        states[0].phase = SIEVE_PHASE_R2_DONE;
        (void)sieve_online_round3_send(&states[0], r3_msg);
        (void)sieve_online_round3_recv(&states[0], &keys[0], r3_ptrs,
                                       r3_lens, sig_buf);
    }
#ifdef SIEVE_PROFILE
    g_sieve_prof_cycles[SPROF_ONL_R3_SEND] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R3_RECON] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R3_ZNORM] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R3_AZ_HINT] = 0ULL;
    g_sieve_prof_cycles[SPROF_ONL_R3_PACK_VER] = 0ULL;
#endif
    for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
        uint64_t c0 = read_cycles();
        for (it = 0; it < iters; it++) {
            states[0].phase = SIEVE_PHASE_R2_DONE;
            (void)sieve_online_round3_send(&states[0], r3_msg);
            (void)sieve_online_round3_recv(&states[0], &keys[0], r3_ptrs,
                                           r3_lens, sig_buf);
            compiler_barrier(sig_buf);
        }
        samples_r3_acc[s_idx] = (read_cycles() - c0) / (uint64_t)iters;
    }

    qsort(samples_r1, NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(samples_r2, NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(samples_r3_acc, NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(samples_r3_rej, NUM_SAMPLES, sizeof(uint64_t), cmp_u64);

    printf("  [%s] n=%3zu (t=%2zu) | bytes/peer R1=%4" PRIu64
           " R2=%3" PRIu64 " R3=%4" PRIu64 " (tot=%4" PRIu64
           ") | cyc R1=%7" PRIu64 " R2=%7" PRIu64 " R3(acc)=%7" PRIu64
           " R3(rej)=%7" PRIu64 " | dealer=%8.2f us (%" PRIu64 " cyc)\n",
           mode_tag, n, t, net.bytes_per_peer[0][0],
           net.bytes_per_peer[0][1], net.bytes_per_peer[0][2],
           net.bytes_per_peer[0][0] + net.bytes_per_peer[0][1] +
               net.bytes_per_peer[0][2],
           samples_r1[NUM_SAMPLES / 2], samples_r2[NUM_SAMPLES / 2],
           samples_r3_acc[NUM_SAMPLES / 2],
           samples_r3_rej[NUM_SAMPLES / 2],
           (double)dealer_ns_total / 1000.0, dealer_cyc_total);
    if (g_csv) {
        fprintf(g_csv,
                "%d,%s,%s,%zu,%zu,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%.2f,%" PRIu64 "\n",
                MLD_CONFIG_PARAMETER_SET,
                sieve_backend_name(sieve_get_backend()), mode_tag, n, t,
                NUM_SAMPLES, net.bytes_per_peer[0][0],
                net.bytes_per_peer[0][1], net.bytes_per_peer[0][2],
                net.bytes_per_peer[0][0] + net.bytes_per_peer[0][1] +
                    net.bytes_per_peer[0][2],
                samples_r1[NUM_SAMPLES / 2], samples_r1[NUM_SAMPLES / 4],
                samples_r1[(3 * NUM_SAMPLES) / 4], samples_r1[0],
                samples_r1[NUM_SAMPLES - 1], samples_r2[NUM_SAMPLES / 2],
                samples_r3_acc[NUM_SAMPLES / 2],
                samples_r3_rej[NUM_SAMPLES / 2],
                (double)dealer_ns_total / 1000.0, dealer_cyc_total);
        fflush(g_csv);
    }
#ifdef SIEVE_PROFILE
    {
        double d_tot = (double)(NUM_SAMPLES * iters);
        sieve_prof_print_online(d_tot, d_tot, d_tot);
    }
#endif

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(outcomes);
    free(sigs);
    free(bundles);
    free(states);
    free(keys);
    free(dealer);
}

static void bench_robust_modes(shamir_point_mode_t point_mode)
{
    typedef struct {
        size_t n;
        size_t t;
    } qpair_t;

    static const qpair_t a3_qs[3] = {{5U, 1U}, {9U, 2U}, {13U, 3U}};
    static const qpair_t b5_qs[3] = {{4U, 1U}, {7U, 2U}, {10U, 3U}};
    const char *ptag = (point_mode == SHAMIR_POINTS_NTT) ? "ntt" : "seq";
    const int iters = 60;
    size_t q;

    for (q = 0U; q < 3U; q++) {
        size_t n = a3_qs[q].n;
        size_t t = a3_qs[q].t;
        uint8_t parties[16];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[16];

        sieve_dealer_t *d_ab =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_ab));
        sieve_dealer_t *d_a3 =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_a3));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *st_ab =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_ab));
        sieve_online_state_t *st_a3 =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_a3));
        sieve_presig_bundle_t *b_ab =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_ab));
        sieve_presig_bundle_t *b_a3 =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_a3));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net_ab, net_a3;

        const uint8_t *ab_p[3][16];
        size_t ab_l[3][16];
        const uint8_t *a3_p[3][16];
        size_t a3_l[3][16];
        const uint8_t *a3_rej_p[16];
        size_t a3_rej_l[16];
        const uint8_t *ab_rej_p[16];
        size_t ab_rej_l[16];

        uint8_t r1_m[SIEVE_R1_MSG_BYTES];
        uint8_t r2_m[SIEVE_R2_MSG_BYTES];
        uint8_t r3_m[SIEVE_R3_MSG_BYTES];
        uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

        uint64_t cyc_ab[4][NUM_SAMPLES];
        uint64_t cyc_a3[4][NUM_SAMPLES];
        uint64_t pid = 1ULL;
        size_t i, s_idx;
        int it;

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            (void)sieve_online_state_init(&st_ab[i], n);
            (void)sieve_online_state_init(&st_a3[i], n);
        }
        (void)sim_net_init(&net_ab, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        (void)sim_net_init(&net_a3, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        memset(key_seed, 0x15, sizeof(key_seed));
        memset(share_seed, 0x35, sizeof(share_seed));
        memset(sid, 0x55, sizeof(sid));
        (void)sieve_dealer_keygen_ex(d_ab, keys, parties, n, t, key_seed,
                                     share_seed, point_mode);
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        (void)sieve_dealer_keygen_ex(d_a3, keys, parties, n, t, key_seed,
                                     share_seed, point_mode);

        for (;;) {
            uint8_t msg[16] = {0};
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(
                d_a3, b_a3, SIEVE_MODE_ROBUST_A3, 2U * t, NULL);
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_REJECT &&
                sieve_online_a3_run_sim(&net_a3, st_a3, keys, b_a3, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_REJECT) {
                break;
            }
            pid++;
        }
        for (i = 0U; i < n; i++) {
            ab_rej_p[i] = sim_net_recv(&net_ab, 2U, i, 0U, &ab_rej_l[i]);
            a3_rej_p[i] = sim_net_recv(&net_a3, 2U, i, 0U, &a3_rej_l[i]);
        }
        for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
            uint64_t c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                int rc;
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], r3_m);
                rc = sieve_online_round3_recv(&st_ab[0], &keys[0],
                                              ab_rej_p, ab_rej_l, sig_buf);
                compiler_barrier(&rc);
            }
            cyc_ab[3][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                int rc;
                st_a3[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_a3_round3_send(&st_a3[0], r3_m);
                rc = sieve_online_a3_round3_recv(
                    &st_a3[0], &keys[0], a3_rej_p, a3_rej_l, sig_buf);
                compiler_barrier(&rc);
            }
            cyc_a3[3][s_idx] = (read_cycles() - c0) / (uint64_t)iters;
        }

        pid++;
        for (;;) {
            sieve_presig_bundle_t saved_ab, saved_a3;
            uint8_t msg[16];
            memset(msg, 0xA5, sizeof(msg));
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(
                d_a3, b_a3, SIEVE_MODE_ROBUST_A3, 2U * t, NULL);
            saved_ab = b_ab[0];
            saved_a3 = b_a3[0];
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_ACCEPT &&
                sieve_online_a3_run_sim(&net_a3, st_a3, keys, b_a3, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_ACCEPT) {
                b_ab[0] = saved_ab;
                b_a3[0] = saved_a3;
                break;
            }
            pid++;
        }
        for (i = 0U; i < n; i++) {
            size_t r;
            for (r = 0U; r < 3U; r++) {
                ab_p[r][i] = sim_net_recv(&net_ab, r, i, 0U, &ab_l[r][i]);
                a3_p[r][i] = sim_net_recv(&net_a3, r, i, 0U, &a3_l[r][i]);
            }
        }
        for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
            uint64_t c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                b_ab[0].consumed = 0;
                (void)sieve_online_round1_send(
                    &st_ab[0], &keys[0], &b_ab[0], sid, pid, mu, r1_m);
                (void)sieve_online_round1_recv(&st_ab[0], &keys[0],
                                               ab_p[0], ab_l[0]);
                compiler_barrier(st_ab[0].c_tilde);
            }
            cyc_ab[0][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_ab[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_round2_send(&st_ab[0], &b_ab[0], r2_m);
                (void)sieve_online_round2_recv(&st_ab[0], &keys[0],
                                               &b_ab[0], ab_p[1], ab_l[1]);
                compiler_barrier(st_ab[0].release_share);
            }
            cyc_ab[1][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], r3_m);
                (void)sieve_online_round3_recv(&st_ab[0], &keys[0],
                                               ab_p[2], ab_l[2], sig_buf);
                compiler_barrier(sig_buf);
            }
            cyc_ab[2][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                b_a3[0].consumed = 0;
                (void)sieve_online_a3_round1_send(
                    &st_a3[0], &keys[0], &b_a3[0], sid, pid, mu, r1_m);
                (void)sieve_online_a3_round1_recv(&st_a3[0], &keys[0],
                                                  a3_p[0], a3_l[0]);
                compiler_barrier(st_a3[0].c_tilde);
            }
            cyc_a3[0][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_a3[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_a3_round2_send(&st_a3[0], &b_a3[0],
                                                  r2_m);
                (void)sieve_online_a3_round2_recv(
                    &st_a3[0], &keys[0], &b_a3[0], a3_p[1], a3_l[1]);
                compiler_barrier(st_a3[0].release_share);
            }
            cyc_a3[1][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_a3[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_a3_round3_send(&st_a3[0], r3_m);
                (void)sieve_online_a3_round3_recv(
                    &st_a3[0], &keys[0], a3_p[2], a3_l[2], sig_buf);
                compiler_barrier(sig_buf);
            }
            cyc_a3[2][s_idx] = (read_cycles() - c0) / (uint64_t)iters;
        }

        for (i = 0U; i < 4U; i++) {
            qsort(cyc_ab[i], NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
            qsort(cyc_a3[i], NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
        }

        printf("  [abort-%s] n=%2zu (t=%zu) | B/peer R1=%4" PRIu64
               " R2=%3" PRIu64 " R3=%4" PRIu64 " (tot=%4" PRIu64
               ") | cyc R1=%6" PRIu64 " R2=%6" PRIu64 " R3(acc)=%6" PRIu64
               " R3(rej)=%6" PRIu64 "\n",
               ptag, n, t, net_ab.bytes_per_peer[0][0],
               net_ab.bytes_per_peer[0][1], net_ab.bytes_per_peer[0][2],
               net_ab.bytes_per_peer[0][0] + net_ab.bytes_per_peer[0][1] +
                   net_ab.bytes_per_peer[0][2],
               cyc_ab[0][NUM_SAMPLES / 2], cyc_ab[1][NUM_SAMPLES / 2],
               cyc_ab[2][NUM_SAMPLES / 2], cyc_ab[3][NUM_SAMPLES / 2]);
        printf("  [A3-%s   ] n=%2zu (t=%zu) | B/peer R1=%4" PRIu64
               " R2=%3" PRIu64 " R3=%4" PRIu64 " (tot=%4" PRIu64
               ") | cyc R1=%6" PRIu64 " R2=%6" PRIu64 " R3(acc)=%6" PRIu64
               " R3(rej)=%6" PRIu64 "\n",
               ptag, n, t, net_a3.bytes_per_peer[0][0],
               net_a3.bytes_per_peer[0][1], net_a3.bytes_per_peer[0][2],
               net_a3.bytes_per_peer[0][0] + net_a3.bytes_per_peer[0][1] +
                   net_a3.bytes_per_peer[0][2],
               cyc_a3[0][NUM_SAMPLES / 2], cyc_a3[1][NUM_SAMPLES / 2],
               cyc_a3[2][NUM_SAMPLES / 2], cyc_a3[3][NUM_SAMPLES / 2]);
        if (g_csv) {
            uint64_t ab_tot = net_ab.bytes_per_peer[0][0] +
                              net_ab.bytes_per_peer[0][1] +
                              net_ab.bytes_per_peer[0][2];
            uint64_t a3_tot = net_a3.bytes_per_peer[0][0] +
                              net_a3.bytes_per_peer[0][1] +
                              net_a3.bytes_per_peer[0][2];
            fprintf(
                g_csv,
                "%d,%s,abort,%s,%zu,%zu,%d,%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",0,0,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                MLD_CONFIG_PARAMETER_SET,
                sieve_backend_name(sieve_get_backend()), ptag, n, t,
                NUM_SAMPLES, ab_tot, cyc_ab[0][NUM_SAMPLES / 2],
                cyc_ab[1][NUM_SAMPLES / 2], cyc_ab[2][NUM_SAMPLES / 2],
                cyc_ab[3][NUM_SAMPLES / 2],
                cyc_ab[0][NUM_SAMPLES / 2] + cyc_ab[1][NUM_SAMPLES / 2] +
                    cyc_ab[2][NUM_SAMPLES / 2]);
            fprintf(
                g_csv,
                "%d,%s,a3,%s,%zu,%zu,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",0,0,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                MLD_CONFIG_PARAMETER_SET,
                sieve_backend_name(sieve_get_backend()), ptag, n, t,
                NUM_SAMPLES, a3_tot, cyc_a3[0][NUM_SAMPLES / 2],
                cyc_a3[1][NUM_SAMPLES / 2], cyc_a3[2][NUM_SAMPLES / 2],
                cyc_a3[3][NUM_SAMPLES / 2],
                cyc_a3[0][NUM_SAMPLES / 2] + cyc_a3[1][NUM_SAMPLES / 2] +
                    cyc_a3[2][NUM_SAMPLES / 2]);
            fflush(g_csv);
        }

        sim_net_free(&net_a3);
        sim_net_free(&net_ab);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&st_a3[i]);
            sieve_online_state_free(&st_ab[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(d_a3);
        sieve_dealer_free(d_ab);
        free(sigs);
        free(b_a3);
        free(b_ab);
        free(st_a3);
        free(st_ab);
        free(keys);
        free(d_a3);
        free(d_ab);
    }

    for (q = 0U; q < 3U; q++) {
        size_t n = b5_qs[q].n;
        size_t t = b5_qs[q].t;
        uint8_t parties[16];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[16];

        sieve_dealer_t *d_ab =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_ab));
        sieve_dealer_t *d_b5 =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_b5));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *st_ab =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_ab));
        sieve_online_state_t *st_b5 =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_b5));
        sieve_presig_bundle_t *b_ab =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_ab));
        sieve_presig_bundle_t *b_b5 =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_b5));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net_ab, net_b5;

        const uint8_t *ab_p[3][16];
        size_t ab_l[3][16];
        const uint8_t *b5_p[5][16];
        size_t b5_l[5][16];
        const uint8_t *ab_rej_p[16];
        size_t ab_rej_l[16];
        const uint8_t *b5_rej_p[16];
        size_t b5_rej_l[16];

        uint8_t r1_ab[SIEVE_R1_MSG_BYTES];
        uint8_t b5_r1[SIEVE_B5_R1_MSG_BYTES];
        uint8_t b5_r2[SIEVE_B5_R2_MSG_BYTES];
        uint8_t b5_r3[SIEVE_B5_R3_MSG_BYTES];
        uint8_t b5_r4[SIEVE_B5_R4_MSG_BYTES];
        uint8_t b5_r5[SIEVE_B5_R5_MSG_BYTES];
        uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

        uint64_t cyc_ab[4][NUM_SAMPLES];
        uint64_t cyc_b5[6][NUM_SAMPLES];
        uint64_t pid = 1ULL;
        size_t i, s_idx;
        int it;

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            (void)sieve_online_state_init(&st_ab[i], n);
            (void)sieve_online_state_init(&st_b5[i], n);
        }
        (void)sim_net_init(&net_ab, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        (void)sim_net_init(&net_b5, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        memset(key_seed, 0x25, sizeof(key_seed));
        memset(share_seed, 0x45, sizeof(share_seed));
        memset(sid, 0x65, sizeof(sid));
        (void)sieve_dealer_keygen_ex(d_ab, keys, parties, n, t, key_seed,
                                     share_seed, point_mode);
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        (void)sieve_dealer_keygen_ex(d_b5, keys, parties, n, t, key_seed,
                                     share_seed, point_mode);

        for (;;) {
            uint8_t msg[16] = {0};
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(d_b5, b_b5,
                                            SIEVE_MODE_ROBUST_B5, t, NULL);
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_REJECT &&
                sieve_online_b5_run_sim(&net_b5, st_b5, keys, b_b5, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_REJECT) {
                break;
            }
            pid++;
        }
        for (i = 0U; i < n; i++) {
            ab_rej_p[i] = sim_net_recv(&net_ab, 2U, i, 0U, &ab_rej_l[i]);
            b5_rej_p[i] = sim_net_recv(&net_b5, 4U, i, 0U, &b5_rej_l[i]);
        }
        for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
            uint64_t c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                int rc;
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], b5_r5);
                rc = sieve_online_round3_recv(&st_ab[0], &keys[0],
                                              ab_rej_p, ab_rej_l, sig_buf);
                compiler_barrier(&rc);
            }
            cyc_ab[3][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                int rc;
                st_b5[0].phase = SIEVE_PHASE_R4_DONE;
                (void)sieve_online_b5_round5_send(&st_b5[0], &b_b5[0],
                                                  b5_r5);
                rc = sieve_online_b5_round5_recv(
                    &st_b5[0], &keys[0], b5_rej_p, b5_rej_l, sig_buf);
                compiler_barrier(&rc);
            }
            cyc_b5[5][s_idx] = (read_cycles() - c0) / (uint64_t)iters;
        }

        pid++;
        for (;;) {
            sieve_presig_bundle_t saved_ab, saved_b5;
            uint8_t msg[16];
            memset(msg, 0xA5, sizeof(msg));
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(d_b5, b_b5,
                                            SIEVE_MODE_ROBUST_B5, t, NULL);
            saved_ab = b_ab[0];
            saved_b5 = b_b5[0];
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_ACCEPT &&
                sieve_online_b5_run_sim(&net_b5, st_b5, keys, b_b5, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_ACCEPT) {
                b_ab[0] = saved_ab;
                b_b5[0] = saved_b5;
                break;
            }
            pid++;
        }
        for (i = 0U; i < n; i++) {
            size_t r;
            for (r = 0U; r < 3U; r++) {
                ab_p[r][i] = sim_net_recv(&net_ab, r, i, 0U, &ab_l[r][i]);
            }
            for (r = 0U; r < 5U; r++) {
                b5_p[r][i] = sim_net_recv(&net_b5, r, i, 0U, &b5_l[r][i]);
            }
        }
        for (s_idx = 0U; s_idx < NUM_SAMPLES; s_idx++) {
            uint64_t c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                b_ab[0].consumed = 0;
                (void)sieve_online_round1_send(
                    &st_ab[0], &keys[0], &b_ab[0], sid, pid, mu, r1_ab);
                (void)sieve_online_round1_recv(&st_ab[0], &keys[0],
                                               ab_p[0], ab_l[0]);
                compiler_barrier(st_ab[0].c_tilde);
            }
            cyc_ab[0][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_ab[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_round2_send(&st_ab[0], &b_ab[0], b5_r3);
                (void)sieve_online_round2_recv(&st_ab[0], &keys[0],
                                               &b_ab[0], ab_p[1], ab_l[1]);
                compiler_barrier(st_ab[0].release_share);
            }
            cyc_ab[1][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], b5_r5);
                (void)sieve_online_round3_recv(&st_ab[0], &keys[0],
                                               ab_p[2], ab_l[2], sig_buf);
                compiler_barrier(sig_buf);
            }
            cyc_ab[2][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                b_b5[0].consumed = 0;
                (void)sieve_online_b5_round1_send(
                    &st_b5[0], &keys[0], &b_b5[0], sid, pid, mu, b5_r1);
                (void)sieve_online_b5_round1_recv(&st_b5[0], &keys[0],
                                                  b5_p[0], b5_l[0]);
                compiler_barrier(&st_b5[0].phase);
            }
            cyc_b5[0][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_b5[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_b5_round2_send(&st_b5[0], &b_b5[0],
                                                  b5_r2);
                (void)sieve_online_b5_round2_recv(&st_b5[0], &keys[0],
                                                  b5_p[1], b5_l[1]);
                compiler_barrier(st_b5[0].c_tilde);
            }
            cyc_b5[1][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_b5[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_b5_round3_send(&st_b5[0], &b_b5[0],
                                                  b5_r3);
                (void)sieve_online_b5_round3_recv(
                    &st_b5[0], &keys[0], &b_b5[0], b5_p[2], b5_l[2]);
                compiler_barrier(st_b5[0].z_share);
            }
            cyc_b5[2][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_b5[0].phase = SIEVE_PHASE_R3_DONE;
                (void)sieve_online_b5_round4_send(&st_b5[0], &b_b5[0],
                                                  b5_r4);
                (void)sieve_online_b5_round4_recv(&st_b5[0], &keys[0],
                                                  b5_p[3], b5_l[3]);
                compiler_barrier(&st_b5[0].d_open);
            }
            cyc_b5[3][s_idx] = (read_cycles() - c0) / (uint64_t)iters;

            c0 = read_cycles();
            for (it = 0; it < iters; it++) {
                st_b5[0].phase = SIEVE_PHASE_R4_DONE;
                (void)sieve_online_b5_round5_send(&st_b5[0], &b_b5[0],
                                                  b5_r5);
                (void)sieve_online_b5_round5_recv(
                    &st_b5[0], &keys[0], b5_p[4], b5_l[4], sig_buf);
                compiler_barrier(sig_buf);
            }
            cyc_b5[4][s_idx] = (read_cycles() - c0) / (uint64_t)iters;
        }

        for (i = 0U; i < 4U; i++) {
            qsort(cyc_ab[i], NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
        }
        for (i = 0U; i < 6U; i++) {
            qsort(cyc_b5[i], NUM_SAMPLES, sizeof(uint64_t), cmp_u64);
        }

        printf("  [abort-%s] n=%2zu (t=%zu) | B/peer R1=%4" PRIu64
               " R2=%3" PRIu64 " R3=%4" PRIu64 " (tot=%4" PRIu64
               ") | cyc R1=%6" PRIu64 " R2=%6" PRIu64 " R3(acc)=%6" PRIu64
               " R3(rej)=%6" PRIu64 "\n",
               ptag, n, t, net_ab.bytes_per_peer[0][0],
               net_ab.bytes_per_peer[0][1], net_ab.bytes_per_peer[0][2],
               net_ab.bytes_per_peer[0][0] + net_ab.bytes_per_peer[0][1] +
                   net_ab.bytes_per_peer[0][2],
               cyc_ab[0][NUM_SAMPLES / 2], cyc_ab[1][NUM_SAMPLES / 2],
               cyc_ab[2][NUM_SAMPLES / 2], cyc_ab[3][NUM_SAMPLES / 2]);
        printf("  [B5-%s   ] n=%2zu (t=%zu) | B/peer R1=%3" PRIu64
               " R2=%3" PRIu64 " R3=%3" PRIu64 " R4=%" PRIu64
               " R5=%4" PRIu64 " (tot=%4" PRIu64 ") | cyc R1=%5" PRIu64
               " R2=%6" PRIu64 " R3=%6" PRIu64 " R4=%5" PRIu64
               " R5(acc)=%6" PRIu64 " R5(rej)=%6" PRIu64 "\n",
               ptag, n, t, net_b5.bytes_per_peer[0][0],
               net_b5.bytes_per_peer[0][1], net_b5.bytes_per_peer[0][2],
               net_b5.bytes_per_peer[0][3], net_b5.bytes_per_peer[0][4],
               net_b5.bytes_per_peer[0][0] + net_b5.bytes_per_peer[0][1] +
                   net_b5.bytes_per_peer[0][2] +
                   net_b5.bytes_per_peer[0][3] +
                   net_b5.bytes_per_peer[0][4],
               cyc_b5[0][NUM_SAMPLES / 2], cyc_b5[1][NUM_SAMPLES / 2],
               cyc_b5[2][NUM_SAMPLES / 2], cyc_b5[3][NUM_SAMPLES / 2],
               cyc_b5[4][NUM_SAMPLES / 2], cyc_b5[5][NUM_SAMPLES / 2]);
        if (g_csv) {
            uint64_t b5_tot =
                net_b5.bytes_per_peer[0][0] + net_b5.bytes_per_peer[0][1] +
                net_b5.bytes_per_peer[0][2] + net_b5.bytes_per_peer[0][3] +
                net_b5.bytes_per_peer[0][4];
            fprintf(g_csv,
                    "%d,%s,b5,%s,%zu,%zu,%d,%" PRIu64 ",%" PRIu64
                    ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                    ",%" PRIu64 ",%" PRIu64 "\n",
                    MLD_CONFIG_PARAMETER_SET,
                    sieve_backend_name(sieve_get_backend()), ptag, n, t,
                    NUM_SAMPLES, b5_tot, cyc_b5[0][NUM_SAMPLES / 2],
                    cyc_b5[1][NUM_SAMPLES / 2], cyc_b5[2][NUM_SAMPLES / 2],
                    cyc_b5[3][NUM_SAMPLES / 2], cyc_b5[4][NUM_SAMPLES / 2],
                    cyc_b5[5][NUM_SAMPLES / 2],
                    cyc_b5[0][NUM_SAMPLES / 2] +
                        cyc_b5[1][NUM_SAMPLES / 2] +
                        cyc_b5[2][NUM_SAMPLES / 2] +
                        cyc_b5[3][NUM_SAMPLES / 2] +
                        cyc_b5[4][NUM_SAMPLES / 2]);
            fflush(g_csv);
        }

        sim_net_free(&net_b5);
        sim_net_free(&net_ab);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&st_b5[i]);
            sieve_online_state_free(&st_ab[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(d_b5);
        sieve_dealer_free(d_ab);
        free(sigs);
        free(b_b5);
        free(b_ab);
        free(st_b5);
        free(st_ab);
        free(keys);
        free(d_b5);
        free(d_ab);
    }
}

int main(int argc, char **argv)
{
    static const size_t ns[4] = {3U, 7U, 31U, 127U};
    int run_ntt = 1;
    int run_seq = 1;
    int run_rob = 1;
    size_t idx;

    if (argc > 1) {
        if (strcmp(argv[1], "ntt") == 0) {
            run_seq = 0;
            run_rob = 0;
        } else if (strcmp(argv[1], "seq") == 0) {
            run_ntt = 0;
            run_rob = 0;
        } else if (strcmp(argv[1], "robust") == 0) {
            run_ntt = 0;
            run_seq = 0;
            run_rob = 1;
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf(
        "ML-DSA-%d online benchmark (backend=%s, L=%u, tag=%u B, "
        "w1_23b=%u B):\n",
        MLD_CONFIG_PARAMETER_SET, sieve_backend_name(sieve_get_backend()),
        SIEVE_SLOTS, SIEVE_TAG_BYTES, SIEVE_R1_W1_BYTES);

    if (run_ntt || run_seq) {
        g_csv = open_bench_csv(
            "param_set,backend,mode,n,t,samples,r1_bytes,r2_bytes,"
            "r3_bytes,total_bytes_per_peer,r1_cyc,r1_p25_cyc,r1_p75_cyc,"
            "r1_min_cyc,r1_max_cyc,r2_cyc,r3_acc_cyc,r3_rej_cyc,"
            "dealer_us,dealer_cyc");
    } else if (run_rob) {
        g_csv = open_bench_csv(
            "param_set,backend,mode,points,n,t,samples,"
            "total_bytes_per_peer,r1_cyc,r2_cyc,r3_cyc,r4_cyc,"
            "r_final_acc_cyc,r_final_rej_cyc,total_acc_cyc");
    }

    if (run_ntt) {
        for (idx = 0U; idx < 4U; idx++) {
            bench_for_n(ns[idx], SHAMIR_POINTS_NTT);
        }
    }
    if (run_seq) {
        for (idx = 0U; idx < 4U; idx++) {
            bench_for_n(ns[idx], SHAMIR_POINTS_SEQ);
        }
    }
    if (run_rob && !run_ntt && !run_seq) {
        bench_robust_modes(SHAMIR_POINTS_SEQ);
    } else if (run_rob) {
        if (g_csv) {
            fclose(g_csv);
            g_csv = NULL;
        }
        bench_robust_modes(SHAMIR_POINTS_SEQ);
    }
    if (g_csv) {
        fclose(g_csv);
    }
    return 0;
}
