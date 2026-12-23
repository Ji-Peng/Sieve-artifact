/*
 * Benchmark harness for Sieve threshold ML-DSA kernels.
 *
 * Every kernel runs on every backend available on the host. Each sample is
 * the mean wall time per call over a fixed batch of calls
 * (CLOCK_MONOTONIC); the harness reports the median and the median
 * absolute deviation (MAD) over SIEVE_BENCH_SAMPLES samples (default 31).
 * When SIEVE_BENCH_CSV names a file, one CSV row per (kernel, backend)
 * with median, MAD, min and max in nanoseconds is written to it.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fq/fq.h"
#include "gate/gate.h"
#include "pack/pack.h"
#include "shamir/shamir.h"
#include "sparse/sparse.h"

#define MAX_SAMPLES 255U
#define MAX_BACKENDS 4U

static size_t g_n_samples = 31U;
static double g_samples[MAX_SAMPLES];
static double g_cyc_samples[MAX_SAMPLES];
static FILE *g_csv = NULL;
static const char *g_label = "";

typedef struct {
    double med;
    double mad;
    double min;
    double max;
    double med_cyc;
} bench_stat_t;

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

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void compiler_barrier(const void *p)
{
    __asm__ volatile("" : : "r"(p) : "memory");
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

static bench_stat_t summarize(void)
{
    double dev[MAX_SAMPLES];
    bench_stat_t st;
    size_t i;
    st.med = median_of(g_samples, g_n_samples);
    st.min = g_samples[0];
    st.max = g_samples[g_n_samples - 1U];
    for (i = 0; i < g_n_samples; i++) {
        dev[i] = fabs(g_samples[i] - st.med);
    }
    st.mad = median_of(dev, g_n_samples);
    st.med_cyc = median_of(g_cyc_samples, g_n_samples);
    return st;
}

static void report(sieve_backend_t be, bench_stat_t st)
{
    printf(" %10.1f", st.med);
    if (g_csv) {
        fprintf(g_csv, "\"%s\",%s,%.2f,%.2f,%.2f,%.2f,%zu,%.1f\n", g_label,
                sieve_backend_name(be), st.med, st.mad, st.min, st.max,
                g_n_samples, st.med_cyc);
    }
}

static void row_begin(const char *label)
{
    g_label = label;
    printf("%-36s", label);
}

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t rng_fq(uint64_t *s)
{
    return (uint32_t)(rng_next(s) % (uint64_t)FQ_Q);
}

/*
 * Time `body` on backend `be`: `iters / 2 + 1` warm-up calls, then
 * g_n_samples batches of `iters` calls each; prints the median ns/call.
 */
#define RUN_BENCH(be, iters, body)                                    \
    do {                                                              \
        size_t s_i;                                                   \
        int it;                                                       \
        sieve_set_backend(be);                                        \
        for (it = 0; it < (iters) / 2 + 1; it++) {                    \
            body;                                                     \
        }                                                             \
        for (s_i = 0; s_i < g_n_samples; s_i++) {                     \
            uint64_t t0 = now_ns();                                   \
            uint64_t c0 = read_cycles();                              \
            for (it = 0; it < (iters); it++) {                        \
                body;                                                 \
            }                                                         \
            uint64_t c1 = read_cycles();                              \
            uint64_t t1 = now_ns();                                   \
            g_samples[s_i] = (double)(t1 - t0) / (double)(iters);     \
            g_cyc_samples[s_i] = (double)(c1 - c0) / (double)(iters); \
        }                                                             \
        report(be, summarize());                                      \
    } while (0)

int main(void)
{
    static const sieve_backend_t all_be[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    sieve_backend_t active_be[MAX_BACKENDS];
    size_t n_be = 0;
    size_t b;
    uint64_t rng = 0x778899AABBCCDDEEULL;

    const size_t vec_m = 1024;
    const size_t max_n = 127;
    uint32_t *share_slab =
        (uint32_t *)malloc(max_n * vec_m * sizeof(uint32_t));
    uint32_t *share_ptrs[127];
    const uint32_t *cshare_ptrs[127];
    uint8_t parties[127];
    uint32_t coeffs[127];
    uint32_t out_vec[2048];
    uint32_t *gate_H = (uint32_t *)malloc(785U * 49U * sizeof(uint32_t));
    uint32_t gate_u[49], gate_out[49];
    uint32_t *sparse_G = (uint32_t *)malloc(256U * 47U * sizeof(uint32_t));
    int32_t c_tern[256];
    sparse_challenge_t sc39, sc49, sc60;
    uint32_t w1_sh[2048], w1_plain[2048], w1_pk44[256], w1_pk16[308];
    uint8_t fq_bytes[3000];
    uint8_t seed[32] = {1, 2, 3, 4};
    size_t i, j;

    if (!share_slab || !gate_H || !sparse_G) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    for (b = 0; b < sizeof(all_be) / sizeof(all_be[0]); b++) {
        if (sieve_backend_available(all_be[b])) {
            active_be[n_be++] = all_be[b];
        }
    }

    for (i = 0; i < max_n; i++) {
        share_ptrs[i] = share_slab + i * vec_m;
        cshare_ptrs[i] = share_ptrs[i];
        parties[i] = (uint8_t)(i + 1U);
        coeffs[i] = rng_fq(&rng);
    }
    for (j = 0; j < vec_m; j++) {
        out_vec[j] = rng_fq(&rng);
    }
    shamir_share_gen(share_ptrs, out_vec, parties, max_n, 63, vec_m, seed);

    for (i = 0; i < 785U * 47U; i++) {
        gate_H[i] = rng_fq(&rng);
    }
    for (i = 0; i < 47U; i++) {
        gate_u[i] = rng_fq(&rng);
    }
    /* Extra rows for L = 49 without disturbing the random stream. */
    for (i = 785U * 47U; i < 785U * 49U; i++) {
        gate_H[i] = (uint32_t)((i * 2654435761ULL) % FQ_Q);
    }
    gate_u[47] = 12345U;
    gate_u[48] = 678901U;
    for (i = 0; i < 256U * 47U; i++) {
        sparse_G[i] = rng_fq(&rng);
    }
    for (i = 0; i < 2048U; i++) {
        w1_sh[i] = rng_fq(&rng);
        w1_plain[i] = (uint32_t)(rng_next(&rng) % 16U);
    }

    memset(c_tern, 0, sizeof(c_tern));
    for (i = 0; i < 39; i++) {
        c_tern[i * 6] = (i & 1U) ? 1 : -1;
    }
    sparse_challenge_from_ternary(&sc39, c_tern);

    memset(c_tern, 0, sizeof(c_tern));
    for (i = 0; i < 49; i++) {
        c_tern[i * 5] = (i & 1U) ? 1 : -1;
    }
    sparse_challenge_from_ternary(&sc49, c_tern);

    memset(c_tern, 0, sizeof(c_tern));
    for (i = 0; i < 60; i++) {
        c_tern[i * 4] = (i & 1U) ? 1 : -1;
    }
    sparse_challenge_from_ternary(&sc60, c_tern);

    {
        const char *env_s = getenv("SIEVE_BENCH_SAMPLES");
        const char *env_csv = getenv("SIEVE_BENCH_CSV");
        if (env_s) {
            long v = strtol(env_s, NULL, 10);
            if (v >= 3 && v <= (long)MAX_SAMPLES) {
                g_n_samples = (size_t)v;
            }
        }
        if (env_csv && env_csv[0] != '\0') {
            g_csv = fopen(env_csv, "w");
            if (!g_csv) {
                fprintf(stderr, "cannot open %s\n", env_csv);
                return 1;
            }
            fprintf(g_csv,
                    "kernel,backend,median_ns,mad_ns,min_ns,"
                    "max_ns,samples,median_cycles\n");
        }
    }

    printf("# median ns/call over %zu samples (CLOCK_MONOTONIC)\n",
           g_n_samples);
    printf("%-36s", "Kernel");
    for (b = 0; b < n_be; b++) {
        printf(" %10s", sieve_backend_name(active_be[b]));
    }
    printf("\n");
    printf("%-36s", "------------------------------------");
    for (b = 0; b < n_be; b++) {
        printf(" %10s", "----------");
    }
    printf("\n");

    /* 1. Linear combination: n = 3, 7, 31, 127, m = 1024. */
    {
        static const size_t lc_ns[4] = {3, 7, 31, 127};
        size_t idx;
        for (idx = 0; idx < 4; idx++) {
            size_t kn = lc_ns[idx];
            char label[64];
            int iters = (kn <= 7) ? 500 : (kn <= 31 ? 200 : 60);
            snprintf(label, sizeof(label), "lincomb (n=%zu, m=1024)", kn);
            row_begin(label);
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], iters, {
                    fq_vec_lincomb(out_vec, coeffs, cshare_ptrs, kn,
                                   vec_m);
                    compiler_barrier(out_vec);
                });
            }
            printf("\n");
        }
    }

    /* 2. Consistency check: (n=7,d=3), (n=31,d=15), (n=127,d=63), m =
     * 1024. */
    {
        static const size_t cc_ns[3] = {7, 31, 127};
        size_t idx;
        for (idx = 0; idx < 3; idx++) {
            size_t cn = cc_ns[idx];
            size_t cd = (cn - 1U) / 2U;
            shamir_parity_t par;
            char label[64];
            int iters = (cn == 7) ? 300 : (cn == 31 ? 80 : 12);
            shamir_share_gen(share_ptrs, out_vec, parties, cn, cd, vec_m,
                             seed);
            shamir_parity_init(&par, parties, cn, cd);
            snprintf(label, sizeof(label),
                     "consistency (n=%zu, d=%zu, m=1024)", cn, cd);
            row_begin(label);
            for (b = 0; b < n_be; b++) {
                volatile int ok_sink = 0;
                RUN_BENCH(active_be[b], iters, {
                    ok_sink ^=
                        shamir_check_consistent(&par, cshare_ptrs, vec_m);
                });
                (void)ok_sink;
            }
            printf("\n");
            shamir_parity_free(&par);
        }
    }

    /* 3. Gate evaluation: L = 47, D = 312, 784, 480. */
    {
        static const size_t g_ds[3] = {312, 784, 480};
        size_t idx;
        for (idx = 0; idx < 3; idx++) {
            size_t D = g_ds[idx];
            char label[64];
            snprintf(label, sizeof(label), "gate_eval (L=47, D=%zu)", D);
            row_begin(label);
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 100, {
                    gate_eval_horner(gate_out, gate_H, gate_u, D, 47);
                    compiler_barrier(gate_out);
                });
            }
            printf("\n");
        }
    }

    /* 3b. Gate evaluation at the deployed slot counts L = 47/49/46. */
    {
        static const size_t g_ds[3] = {312, 784, 480};
        static const size_t g_ls[3] = {47, 49, 46};
        size_t idx;
        for (idx = 0; idx < 3; idx++) {
            size_t D = g_ds[idx];
            size_t L = g_ls[idx];
            char label[64];
            snprintf(label, sizeof(label), "gate_eval (L=%zu, D=%zu)", L,
                     D);
            row_begin(label);
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 100, {
                    gate_eval_horner(gate_out, gate_H, gate_u, D, L);
                    compiler_barrier(gate_out);
                });
            }
            printf("\n");
        }
    }

    /* 4. Sparse inner products: L = 47, tau = 39, 49, 60. */
    {
        const sparse_challenge_t *scs[3] = {&sc39, &sc49, &sc60};
        size_t idx;
        for (idx = 0; idx < 3; idx++) {
            const sparse_challenge_t *sc = scs[idx];
            char label[64];
            snprintf(label, sizeof(label), "sparse_ip (L=47, tau=%zu)",
                     sc->tau);
            row_begin(label);
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 1000, {
                    sparse_inner_product(gate_out, sc, sparse_G, 47);
                    compiler_barrier(gate_out);
                });
            }
            printf("\n");
        }
    }

    /* 5. Pack / unpack w1 and 23-bit F_q serialization. */
    row_begin("pack_w1 (delta=44, W=1024)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            pack_w1_shares(w1_pk44, w1_sh, 1024, 44);
            compiler_barrier(w1_pk44);
        });
    }
    printf("\n");

    pack_w1_shares_ref(w1_pk44, w1_plain, 1024, 44);
    row_begin("unpack_w1 (delta=44, W=1024)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            unpack_w1(out_vec, w1_pk44, 1024, 44);
            compiler_barrier(out_vec);
        });
    }
    printf("\n");

    row_begin("pack_w1 (delta=16, W=1536)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            pack_w1_shares(w1_pk16, w1_sh, 1536, 16);
            compiler_barrier(w1_pk16);
        });
    }
    printf("\n");

    pack_w1_shares_ref(w1_pk16, w1_plain, 1536, 16);
    row_begin("unpack_w1 (delta=16, W=1536)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            unpack_w1(out_vec, w1_pk16, 1536, 16);
            compiler_barrier(out_vec);
        });
    }
    printf("\n");

    row_begin("pack_fq_23 (m=1024)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            pack_fq_23(fq_bytes, w1_sh, 1024);
            compiler_barrier(fq_bytes);
        });
    }
    printf("\n");

    pack_fq_23_ref(fq_bytes, w1_sh, 1024);
    row_begin("unpack_fq_23 (m=1024)");
    for (b = 0; b < n_be; b++) {
        RUN_BENCH(active_be[b], 1000, {
            unpack_fq_23(out_vec, fq_bytes, 1024);
            compiler_barrier(out_vec);
        });
    }
    printf("\n");

    /* 6. Field kernels on the preprocessing hot path. */
    {
        const size_t fm = 4096U;
        const size_t ntt_slots = 2048U;
        const size_t acc_u = 256U;
        uint32_t *fa = (uint32_t *)malloc(fm * sizeof(uint32_t));
        uint32_t *fb = (uint32_t *)malloc(fm * sizeof(uint32_t));
        uint32_t *fc = (uint32_t *)malloc(fm * sizeof(uint32_t));
        uint32_t *tile = (uint32_t *)malloc(ntt_slots * FQ_NTT_TILE_W *
                                            sizeof(uint32_t));
        uint32_t *tw = (uint32_t *)malloc(ntt_slots * sizeof(uint32_t));
        uint32_t *tx_buf = (uint32_t *)malloc(4U * acc_u * FQ_NTT_TILE_W *
                                              sizeof(uint32_t));
        uint32_t *ty =
            (uint32_t *)malloc(acc_u * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *flat = (uint32_t *)malloc(4U * acc_u * FQ_NTT_TILE_W *
                                            sizeof(uint32_t));
        uint64_t *acc = (uint64_t *)calloc(4U * acc_u * FQ_NTT_TILE_W,
                                           sizeof(uint64_t));
        const uint32_t *tx[4];
        const uint32_t *dot_f[4];
        uint32_t start_pow[4], step_coin[4], dot_out[4];
        if (!fa || !fb || !fc || !tile || !tw || !tx_buf || !ty || !flat ||
            !acc) {
            fprintf(stderr, "allocation failed\n");
            return 1;
        }
        for (i = 0; i < fm; i++) {
            fa[i] = rng_fq(&rng);
            fb[i] = rng_fq(&rng);
        }
        for (i = 0; i < ntt_slots * FQ_NTT_TILE_W; i++) {
            tile[i] = rng_fq(&rng);
        }
        for (i = 0; i < ntt_slots; i++) {
            tw[i] = rng_fq(&rng);
        }
        for (i = 0; i < 4U * acc_u * FQ_NTT_TILE_W; i++) {
            tx_buf[i] = rng_fq(&rng);
        }
        for (i = 0; i < acc_u * FQ_NTT_TILE_W; i++) {
            ty[i] = rng_fq(&rng);
        }
        for (i = 0; i < 4U; i++) {
            tx[i] = tx_buf + i * acc_u * FQ_NTT_TILE_W;
            dot_f[i] = fa + i * (fm / 4U);
            start_pow[i] = rng_fq(&rng);
            step_coin[i] = rng_fq(&rng);
        }

        row_begin("fq_vec_mul (m=4096)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 200, {
                fq_vec_mul(fc, fa, fb, fm);
                compiler_barrier(fc);
            });
        }
        printf("\n");

        row_begin("fq_vec_dot4 (m=1024)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 500, {
                fq_vec_dot4(dot_out, dot_f, fb, fm / 4U);
                compiler_barrier(dot_out);
            });
        }
        printf("\n");

        row_begin("fq4_pow_dot_fq (m=4096)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 100, {
                fq4_pow_dot_fq(dot_out, start_pow, step_coin, fa, fm,
                               NULL);
                compiler_barrier(dot_out);
            });
        }
        printf("\n");

        row_begin("fq_vec_pow_512_1023 (m=4096)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 20, {
                fq_vec_pow_512_1023(fc, fb, fa, fm);
                compiler_barrier(fc);
            });
        }
        printf("\n");

        row_begin("fq_ntt_16_stages (slots=2048)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 10, {
                fq_ntt_16_stages(tile, ntt_slots, tw);
                compiler_barrier(tile);
            });
        }
        printf("\n");

        row_begin("fq4_tile16_acc+flush (u=256)");
        for (b = 0; b < n_be; b++) {
            RUN_BENCH(active_be[b], 100, {
                fq4_tile16_acc_fq(acc, tx, ty, acc_u, FQ_NTT_TILE_W);
                fq4_tile16_flush(flat, acc, acc_u);
                compiler_barrier(flat);
            });
        }
        printf("\n");

        /*
         * Verifier level-0 kernels at the block size kappa = 256 used by
         * the two-level verifier, on one 16-lane tile.
         */
        {
            const size_t k256 = 256U;
            static size_t br256[256];
            static uint32_t tw_i[256], tw_f[256], twist[256];
            static uint32_t rl[64];
            uint32_t step_rho[4];
            uint32_t *wk[4];
            const uint32_t *wkc[4];
            uint32_t *xin = tile;
            uint32_t *wbuf = flat;
            size_t lg = 8U;
            for (i = 0; i < k256; i++) {
                size_t r = 0U, v = i;
                for (j = 0; j < lg; j++) {
                    r = (r << 1U) | (v & 1U);
                    v >>= 1U;
                }
                br256[i] = r;
                tw_i[i] = rng_fq(&rng);
                tw_f[i] = rng_fq(&rng);
                twist[i] = rng_fq(&rng);
            }
            for (i = 0; i < 64U; i++) {
                rl[i] = rng_fq(&rng);
            }
            for (i = 0; i < 4U; i++) {
                step_rho[i] = rng_fq(&rng);
                wk[i] = wbuf + i * k256 * FQ_NTT_TILE_W;
                wkc[i] = wk[i];
            }

            row_begin("fq_ntt_16_stages (slots=256)");
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 200, {
                    fq_ntt_16_stages(xin, k256, tw_i);
                    compiler_barrier(xin);
                });
            }
            printf("\n");

            row_begin("coset extrapolation (kappa=256, 1 vec)");
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 100, {
                    fq_ntt_16_stages(xin, k256, tw_i);
                    fq_ntt_16_scale_twist(NULL, 0U, wk[0], xin, k256,
                                          FQ_NTT_TILE_W, tw_f[3], twist,
                                          br256);
                    fq_ntt_16_stages(wk[0], k256, tw_f);
                    compiler_barrier(wk[0]);
                });
            }
            printf("\n");

            row_begin("coset extrapolation fused (kappa=256)");
            for (b = 0; b < n_be; b++) {
                static uint32_t rowm[256];
                fq_ntt_twist_t tws;
                for (i = 0; i < k256; i++) {
                    rowm[i] = twist[i];
                }
                tws.dst_br = wk[0];
                tws.row_mont = rowm;
                tws.bitrev = br256;
                tws.valid_w = FQ_NTT_TILE_W;
                RUN_BENCH(active_be[b], 100, {
                    fq_ntt_16_stages_twist(xin, k256, tw_i, &tws);
                    fq_ntt_16_stages(wk[0], k256, tw_f);
                    compiler_barrier(wk[0]);
                });
            }
            printf("\n");

            row_begin("fq4_tile16_delin_br (kappa=256)");
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 200, {
                    fq4_tile16_delin_br(wk, xin, FQ_NTT_TILE_W, k256,
                                        FQ_NTT_TILE_W, rl, step_rho,
                                        br256);
                    compiler_barrier(wk[0]);
                });
            }
            printf("\n");

            row_begin("fq4_tile16_coset_acc (u=255)");
            for (b = 0; b < n_be; b++) {
                RUN_BENCH(active_be[b], 200, {
                    fq4_tile16_coset_acc(acc, wkc, xin, k256 - 1U,
                                         FQ_NTT_TILE_W);
                    compiler_barrier(acc);
                });
            }
            printf("\n");
        }

        free(fa);
        free(fb);
        free(fc);
        free(tile);
        free(tw);
        free(tx_buf);
        free(ty);
        free(flat);
        free(acc);
    }

    if (g_csv) {
        fclose(g_csv);
    }

    free(share_slab);
    free(gate_H);
    free(sparse_G);
    return 0;
}
