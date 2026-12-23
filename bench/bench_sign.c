/*
 * Single-party ML-DSA reference benchmark (mldsa-native, deterministic
 * signing with rnd = 0, empty context). Each signature uses a distinct
 * 32-byte message, so the number of rejection-sampling attempts varies per
 * sample; the harness reports the median, mean and median absolute
 * deviation (MAD) of the wall time per signature and per verification
 * (CLOCK_MONOTONIC).
 *
 * Usage: bench_sign_<44|65|87> [count] (default 1001 signatures).
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sign.h"

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *v, size_t n)
{
    qsort(v, n, sizeof(double), cmp_dbl);
    return (n & 1U) ? v[n / 2U] : 0.5 * (v[n / 2U - 1U] + v[n / 2U]);
}

static FILE *g_sign_csv = NULL;

static const char *mldsa_backend_tag(void)
{
#if defined(MLD_FORCE_X86_64)
    return "x86_64_avx2";
#elif defined(MLD_FORCE_AARCH64)
    return "aarch64_neon";
#else
    return "portable_c";
#endif
}

static void print_stats(const char *what, double *v, size_t n)
{
    double sum = 0.0, med, mad, p25, p75;
    double *dev = (double *)malloc(n * sizeof(double));
    size_t i;
    if (!dev) {
        return;
    }
    for (i = 0; i < n; i++) {
        sum += v[i];
    }
    med = median_of(v, n);
    p25 = v[n / 4U];
    p75 = v[(3U * n) / 4U];
    for (i = 0; i < n; i++) {
        dev[i] = fabs(v[i] - med);
    }
    mad = median_of(dev, n);
    printf(
        "ML-DSA-%d %-7s n=%zu median_us=%.2f mean_us=%.2f mad_us=%.2f "
        "min_us=%.2f max_us=%.2f\n",
        MLD_CONFIG_PARAMETER_SET, what, n, med / 1e3,
        sum / (double)n / 1e3, mad / 1e3, v[0] / 1e3, v[n - 1U] / 1e3);
    if (g_sign_csv) {
        fprintf(g_sign_csv,
                "%d,%s,%s,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                MLD_CONFIG_PARAMETER_SET, mldsa_backend_tag(), what, n,
                med / 1e3, p25 / 1e3, p75 / 1e3, sum / (double)n / 1e3,
                mad / 1e3, v[0] / 1e3, v[n - 1U] / 1e3);
        fflush(g_sign_csv);
    }
    free(dev);
}

int main(int argc, char **argv)
{
    static uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    static uint8_t sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    static uint8_t sig[MLDSA_CRYPTO_BYTES];
    uint8_t seed[MLDSA_SEEDBYTES];
    uint8_t rnd[MLDSA_RNDBYTES];
    /* Pure ML-DSA prefix 0 || len(ctx) with an empty context. */
    static const uint8_t pre[2] = {0U, 0U};
    uint8_t msg[32];
    size_t count = 1001U;
    size_t i, w;
    double *t_sign, *t_ver;

    if (argc > 1) {
        long v = strtol(argv[1], NULL, 10);
        if (v >= 3) {
            count = (size_t)v;
        }
    }
    t_sign = (double *)malloc(count * sizeof(double));
    t_ver = (double *)malloc(count * sizeof(double));
    if (!t_sign || !t_ver) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (i = 0; i < sizeof(seed); i++) {
        seed[i] = (uint8_t)(0x5AU + 7U * i);
    }
    memset(rnd, 0, sizeof(rnd));
    if (mld_sign_keypair_internal(pk, sk, seed, NULL) != 0) {
        fprintf(stderr, "keypair failed\n");
        return 1;
    }

    for (w = 0; w < count / 10U + 1U; w++) {
        memset(msg, (int)(w & 0xFFU), sizeof(msg));
        if (mld_sign_signature_internal(sig, msg, sizeof(msg), pre, 2U,
                                        rnd, sk, 0, NULL) != 0) {
            fprintf(stderr, "warm-up signing failed\n");
            return 1;
        }
    }

    for (i = 0; i < count; i++) {
        uint64_t t0, t1, t2;
        size_t b;
        for (b = 0; b < sizeof(msg); b++) {
            msg[b] = (uint8_t)((i >> (8U * (b & 3U))) + b);
        }
        t0 = now_ns();
        if (mld_sign_signature_internal(sig, msg, sizeof(msg), pre, 2U,
                                        rnd, sk, 0, NULL) != 0) {
            fprintf(stderr, "signing failed\n");
            return 1;
        }
        t1 = now_ns();
        if (mld_sign_verify(sig, msg, sizeof(msg), NULL, 0U, pk, NULL) !=
            0) {
            fprintf(stderr, "verification failed\n");
            return 1;
        }
        t2 = now_ns();
        t_sign[i] = (double)(t1 - t0);
        t_ver[i] = (double)(t2 - t1);
    }

    {
        const char *env_csv = getenv("SIEVE_BENCH_CSV");
        if (env_csv && env_csv[0] != '\0') {
            g_sign_csv = fopen(env_csv, "a+");
            if (g_sign_csv && fseek(g_sign_csv, 0L, SEEK_END) == 0 &&
                ftell(g_sign_csv) == 0L) {
                fprintf(g_sign_csv,
                        "param_set,backend,op,samples,median_us,p25_us,"
                        "p75_us,mean_us,mad_us,min_us,max_us\n");
            }
        }
    }

    print_stats("sign", t_sign, count);
    print_stats("verify", t_ver, count);
    if (g_sign_csv) {
        fclose(g_sign_csv);
    }
    free(t_sign);
    free(t_ver);
    return 0;
}
