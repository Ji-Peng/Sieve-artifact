/*
 * In-process evaluation of signing scheduling profiles.
 *
 * Serves R signing requests with a trusted dealer and the abort-mode
 * online protocol run in process for all n parties (zero network delay).
 * Each request is served by waves of attempts as defined by the profile;
 * the signature is the accepted attempt with the lowest index, and every
 * attempt of a started wave is consumed. Reports, per completed signature:
 * attempts consumed (against the closed form), waves, online bytes per
 * party, and the in-process online time (per party), with median, mean,
 * p95 and p99. Every signature is checked with the FIPS 204 verifier.
 *
 * Usage: bench_sched_<44|65|87> [--profile balanced|economy|tail]
 *        [--waves K0,K1,...] [-K <k>] [-n <n>] [-t <t>] [--requests <R>]
 *        [--header shared|legacy] [--seed <u64>] [--csv <file>]
 *        [--max-z <z>]
 */

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "protocol/protocol.h"
#include "protocol/sched.h"

static uint64_t splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_bytes(uint8_t *out, size_t len, uint64_t *s)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(splitmix(s) & 0xFFU);
    }
}

static uint64_t now_ns(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Linear-interpolation quantile of a sorted array. */
static double quantile(const double *xs, size_t m, double q)
{
    double pos;
    size_t lo, hi;
    if (m == 0U) {
        return NAN;
    }
    pos = q * (double)(m - 1U);
    lo = (size_t)pos;
    hi = (lo + 1U < m) ? lo + 1U : lo;
    return xs[lo] + (pos - (double)lo) * (xs[hi] - xs[lo]);
}

typedef struct {
    double median, mean, p95, p99, sd;
} stats_t;

static stats_t summarize(double *xs, size_t m)
{
    stats_t st;
    double sum = 0.0, sq = 0.0;
    size_t i;
    qsort(xs, m, sizeof(double), cmp_double);
    for (i = 0U; i < m; i++) {
        sum += xs[i];
    }
    st.mean = sum / (double)m;
    for (i = 0U; i < m; i++) {
        sq += (xs[i] - st.mean) * (xs[i] - st.mean);
    }
    st.sd = (m > 1U) ? sqrt(sq / (double)(m - 1U)) : 0.0;
    st.median = quantile(xs, m, 0.5);
    st.p95 = quantile(xs, m, 0.95);
    st.p99 = quantile(xs, m, 0.99);
    return st;
}

int main(int argc, char **argv)
{
    sieve_sched_profile_t prof;
    const char *profile_name = "balanced";
    const char *waves_list = NULL;
    const char *csv_path = NULL;
    uint32_t k_bal = 0U;
    size_t n = 3U, t = 1U, requests = 2000U;
    int shared_header = 1;
    uint64_t seed = 1ULL;
    double max_z = 0.0;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    sieve_dealer_t *dealer = NULL;
    sieve_party_key_t *keys = NULL;
    sieve_online_state_t *states = NULL;
    sieve_presig_bundle_t *bundles = NULL;
    sieve_presig_bundle_t *one = NULL;
    double *att = NULL, *wav = NULL, *lat = NULL, *byt = NULL;
    uint64_t pid_next = 1ULL;
    uint64_t consumed_total = 0ULL;
    uint64_t r1_total = 0ULL;
    size_t one_wave = 0U;
    double geo_sum = 0.0;
    uint32_t kmax;
    FILE *csv = NULL;
    size_t i, r, k;
    int argi, exit_code = 1;

    for (argi = 1; argi < argc; argi++) {
        const char *a = argv[argi];
        if (strcmp(a, "--profile") == 0 && argi + 1 < argc) {
            profile_name = argv[++argi];
        } else if (strcmp(a, "--waves") == 0 && argi + 1 < argc) {
            waves_list = argv[++argi];
        } else if (strcmp(a, "-K") == 0 && argi + 1 < argc) {
            k_bal = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "-n") == 0 && argi + 1 < argc) {
            n = (size_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "-t") == 0 && argi + 1 < argc) {
            t = (size_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--requests") == 0 && argi + 1 < argc) {
            requests = (size_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--header") == 0 && argi + 1 < argc) {
            const char *h = argv[++argi];
            shared_header = (strcmp(h, "legacy") != 0);
        } else if (strcmp(a, "--seed") == 0 && argi + 1 < argc) {
            seed = (uint64_t)strtoull(argv[++argi], NULL, 0);
        } else if (strcmp(a, "--csv") == 0 && argi + 1 < argc) {
            csv_path = argv[++argi];
        } else if (strcmp(a, "--max-z") == 0 && argi + 1 < argc) {
            max_z = strtod(argv[++argi], NULL);
        } else {
            fprintf(stderr, "bench_sched: unknown argument %s\n", a);
            return 1;
        }
    }
    if ((waves_list != NULL ? sieve_sched_profile_parse(&prof, waves_list)
                            : sieve_sched_profile_named(
                                  &prof, profile_name, k_bal)) != 0) {
        fprintf(stderr, "bench_sched: invalid profile\n");
        return 1;
    }
    if (n < 2U * t + 1U || n > SHAMIR_MAX_PARTIES || requests == 0U) {
        fprintf(stderr,
                "bench_sched: need n >= 2t + 1 and requests > 0\n");
        return 1;
    }
    kmax = sieve_sched_max_wave_size(&prof);

    dealer = (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    keys = (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    states = (sieve_online_state_t *)sieve_alloc_aligned(n * kmax *
                                                         sizeof(*states));
    bundles = (sieve_presig_bundle_t *)calloc(n * kmax, sizeof(*bundles));
    one = (sieve_presig_bundle_t *)calloc(n, sizeof(*one));
    att = (double *)malloc(requests * sizeof(double));
    wav = (double *)malloc(requests * sizeof(double));
    lat = (double *)malloc(requests * sizeof(double));
    byt = (double *)malloc(requests * sizeof(double));
    if (dealer == NULL || keys == NULL || states == NULL ||
        bundles == NULL || one == NULL || att == NULL || wav == NULL ||
        lat == NULL || byt == NULL) {
        fprintf(stderr, "bench_sched: allocation failed\n");
        goto cleanup;
    }
    memset(states, 0, n * kmax * sizeof(*states));
    for (i = 0U; i < n * kmax; i++) {
        if (sieve_online_state_init(&states[i], n) != 0) {
            goto cleanup;
        }
    }
    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
    }
    fill_bytes(key_seed, sizeof(key_seed), &seed);
    fill_bytes(share_seed, sizeof(share_seed), &seed);
    if (sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                            share_seed) != 0) {
        fprintf(stderr, "bench_sched: keygen failed\n");
        goto cleanup;
    }
    if (csv_path != NULL) {
        csv = fopen(csv_path, "w");
        if (csv == NULL) {
            goto cleanup;
        }
        fprintf(
            csv,
            "param_set,profile,header,n,t,req,waves,attempts,"
            "winning_index,online_bytes,r1_bytes,online_ms_per_party\n");
    }

    for (r = 0U; r < requests; r++) {
        sieve_wave_hdr_t hdr;
        uint8_t msg[32];
        uint8_t sig[MLDSA_CRYPTO_BYTES];
        uint64_t attempts = 0ULL, bytes = 0ULL, r1b = 0ULL;
        uint64_t online_ns = 0ULL;
        size_t w = 0U;
        int64_t win_idx = -1;

        fill_bytes(hdr.sid, sizeof(hdr.sid), &seed);
        fill_bytes(msg, sizeof(msg), &seed);
        if (sieve_compute_mu(hdr.mu, keys[0].tr, msg, sizeof(msg), NULL,
                             0U) != 0) {
            goto cleanup;
        }
        while (win_idx < 0) {
            uint32_t kw = sieve_sched_wave_size(&prof, w);
            uint64_t pids[SIEVE_SCHED_MAX_K];
            sieve_wave_result_t res;
            uint64_t t0;

            if (w >= sieve_sched_max_waves(&prof)) {
                fprintf(stderr,
                        "bench_sched: attempt budget exhausted "
                        "waves\n");
                goto cleanup;
            }
            /* Draw K_w fresh presignatures from the pool (offline). */
            for (k = 0U; k < kw; k++) {
                if (sieve_dealer_presign(dealer, one, t, NULL) != 0) {
                    goto cleanup;
                }
                for (i = 0U; i < n; i++) {
                    bundles[i * kw + k] = one[i];
                }
                pids[k] = pid_next++;
            }
            hdr.wave = (uint32_t)w;
            hdr.first_idx = (uint32_t)sieve_sched_first_index(&prof, w);

            t0 = now_ns();
            if (sieve_wave_run_sim(states, keys, bundles, n, kw, &hdr,
                                   pids, shared_header, &res, sig) != 0 ||
                res.any_abort) {
                fprintf(stderr, "bench_sched: wave aborted\n");
                goto cleanup;
            }
            online_ns += now_ns() - t0;
            /* Every attempt of a started wave is consumed. */
            for (i = 0U; i < n * kw; i++) {
                if (bundles[i].consumed == 0) {
                    fprintf(stderr, "bench_sched: unconsumed bundle\n");
                    goto cleanup;
                }
            }
            attempts += kw;
            bytes += res.r1_bytes + res.r2_bytes + res.r3_bytes;
            r1b += res.r1_bytes;
            if (res.winner >= 0) {
                /* The winner is the lowest accepted index. */
                if ((res.accepted_mask &
                     ((1ULL << (unsigned)res.winner) - 1ULL)) != 0ULL) {
                    fprintf(stderr, "bench_sched: winner not lowest\n");
                    goto cleanup;
                }
                win_idx = (int64_t)hdr.first_idx + res.winner;
            }
            w++;
        }
        if (mld_sign_verify(sig, msg, sizeof(msg), NULL, 0U, dealer->pk,
                            NULL) != 0) {
            fprintf(stderr, "bench_sched: signature does not verify\n");
            goto cleanup;
        }
        consumed_total += attempts;
        one_wave += (w == 1U) ? 1U : 0U;
        geo_sum += (double)(win_idx + 1);
        r1_total += r1b;
        att[r] = (double)attempts;
        wav[r] = (double)w;
        byt[r] = (double)bytes;
        lat[r] = (double)online_ns / 1e6 / (double)n;
        if (csv != NULL) {
            fprintf(csv,
                    "%d,%s,%s,%zu,%zu,%zu,%zu,%" PRIu64 ",%" PRId64
                    ",%" PRIu64 ",%" PRIu64 ",%.4f\n",
                    MLD_CONFIG_PARAMETER_SET, prof.name,
                    shared_header ? "shared" : "legacy", n, t, r, w,
                    attempts, win_idx, bytes, r1b, lat[r]);
        }
    }

    {
        double p = sieve_sched_default_accept_p();
        double e_att = sieve_sched_expected_attempts(&prof, p);
        double e_wav = sieve_sched_expected_waves(&prof, p);
        stats_t sa = summarize(att, requests);
        stats_t sw = summarize(wav, requests);
        stats_t sb = summarize(byt, requests);
        stats_t sl = summarize(lat, requests);
        double se = sa.sd / sqrt((double)requests);
        double z = (se > 0.0) ? (sa.mean - e_att) / se : 0.0;

        printf("ML-DSA-%d profile=%s header=%s n=%zu t=%zu requests=%zu\n",
               MLD_CONFIG_PARAMETER_SET, prof.name,
               shared_header ? "shared" : "legacy", n, t, requests);
        printf(
            "  attempts/sig: mean=%.3f (closed form %.3f, z=%+.2f) "
            "median=%.0f p95=%.0f p99=%.0f\n",
            sa.mean, e_att, z, sa.median, sa.p95, sa.p99);
        printf(
            "  waves/sig:    mean=%.3f (closed form %.3f) median=%.0f "
            "p95=%.0f p99=%.0f; P(1 wave)=%.4f (closed form %.4f)\n",
            sw.mean, e_wav, sw.median, sw.p95, sw.p99,
            (double)one_wave / (double)requests,
            sieve_sched_done_within(&prof, p, 1U));
        printf(
            "  online bytes/sig per party: mean=%.0f median=%.0f "
            "p95=%.0f p99=%.0f; R1 mean=%.0f\n",
            sb.mean, sb.median, sb.p95, sb.p99,
            (double)r1_total / (double)requests);
        printf(
            "  online ms/sig per party (in process): mean=%.3f "
            "median=%.3f p95=%.3f p99=%.3f\n",
            sl.mean, sl.median, sl.p95, sl.p99);
        /* Maximum-likelihood acceptance rate of this key: the index of
         * the selected attempt is geometric with parameter p. */
        {
            double p_hat = (double)requests / geo_sum;
            printf(
                "  acceptance rate of this key: p_hat=%.4f (default "
                "%.4f); closed form at p_hat: attempts %.3f, waves "
                "%.3f\n",
                p_hat, p, sieve_sched_expected_attempts(&prof, p_hat),
                sieve_sched_expected_waves(&prof, p_hat));
        }
        printf("  presignatures consumed: %" PRIu64 " (%.3f per sig)\n",
               consumed_total, (double)consumed_total / (double)requests);
        printf(
            "SUMMARY,%d,%s,%s,%zu,%zu,%zu,%.4f,%.4f,%.2f,%.4f,%.4f,%.0f,"
            "%.0f,%.0f,%.0f,%.3f,%.3f,%.3f,%.3f\n",
            MLD_CONFIG_PARAMETER_SET, prof.name,
            shared_header ? "shared" : "legacy", n, t, requests, sa.mean,
            e_att, z, sw.mean, e_wav, sb.mean,
            (double)r1_total / (double)requests, sw.p95, sw.p99, sl.mean,
            sl.median, sl.p95, sl.p99);
        if (max_z > 0.0 && fabs(z) > max_z) {
            fprintf(stderr,
                    "bench_sched: attempts/sig deviates from the closed "
                    "form by %.2f standard errors\n",
                    z);
            goto cleanup;
        }
    }
    exit_code = 0;

cleanup:
    if (csv != NULL) {
        fclose(csv);
    }
    if (states != NULL) {
        for (i = 0U; i < n * kmax; i++) {
            sieve_online_state_free(&states[i]);
        }
        free(states);
    }
    if (keys != NULL) {
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        free(keys);
    }
    if (dealer != NULL) {
        sieve_dealer_free(dealer);
        free(dealer);
    }
    free(bundles);
    free(one);
    free(att);
    free(wav);
    free(lat);
    free(byt);
    return exit_code;
}
