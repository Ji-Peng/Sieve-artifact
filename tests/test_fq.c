/*
 * Differential and edge-case tests for src/fq/ scalar and vector kernels.
 */

#include "mpc/mpc.h"
#include "test_util.h"

static void test_scalars(uint64_t *rng)
{
    static const uint32_t edges[] = {
        0U, 1U, 2U, 4190208U, 4190209U, FQ_Q - 2U, FQ_Q - 1U};
    size_t n_edges = sizeof(edges) / sizeof(edges[0]);
    size_t i, j;
    uint32_t in_batch[300];
    uint32_t out_batch[300];
    uint32_t inplace_batch[300];

    for (i = 0; i < n_edges; i++) {
        uint32_t a = edges[i];
        TEST_ASSERT(fq_add(a, fq_neg(a)) == 0U, "a + (-a) == 0");
        TEST_ASSERT(fq_sub(a, a) == 0U, "a - a == 0");
        if (a == 0U) {
            TEST_ASSERT(fq_inv(a) == 0U, "fq_inv(0) == 0");
        } else {
            TEST_ASSERT(fq_mul(a, fq_inv(a)) == 1U, "a * inv(a) == 1");
        }
        for (j = 0; j < n_edges; j++) {
            uint32_t b = edges[j];
            uint32_t exp_add = (uint32_t)(((uint64_t)a + b) % FQ_Q);
            uint32_t exp_sub = (uint32_t)(((uint64_t)a + FQ_Q - b) % FQ_Q);
            uint32_t exp_mul = (uint32_t)(((uint64_t)a * b) % FQ_Q);
            TEST_ASSERT(fq_add(a, b) == exp_add, "fq_add edge");
            TEST_ASSERT(fq_sub(a, b) == exp_sub, "fq_sub edge");
            TEST_ASSERT(fq_mul(a, b) == exp_mul, "fq_mul edge");
        }
    }

    for (i = 0; i < 5000; i++) {
        uint32_t a = test_rand_fq_edge(rng);
        uint32_t b = test_rand_fq_edge(rng);
        TEST_ASSERT(fq_add(a, b) == (uint32_t)(((uint64_t)a + b) % FQ_Q),
                    "fq_add random");
        TEST_ASSERT(
            fq_sub(a, b) == (uint32_t)(((uint64_t)a + FQ_Q - b) % FQ_Q),
            "fq_sub random");
        TEST_ASSERT(fq_mul(a, b) == (uint32_t)(((uint64_t)a * b) % FQ_Q),
                    "fq_mul random");
        if (a != 0U) {
            TEST_ASSERT(fq_mul(a, fq_inv(a)) == 1U, "fq_inv random");
        }
    }

    /* Batch inversion across sizes including zeros and in-place operation.
     */
    {
        static const size_t b_sizes[] = {0, 1, 2, 7, 16, 64, 255, 300};
        size_t s_idx;
        for (s_idx = 0; s_idx < sizeof(b_sizes) / sizeof(b_sizes[0]);
             s_idx++) {
            size_t n = b_sizes[s_idx];
            for (i = 0; i < n; i++) {
                in_batch[i] = test_rand_fq_edge(rng);
                inplace_batch[i] = in_batch[i];
            }
            fq_batch_inv(out_batch, in_batch, n);
            fq_batch_inv(inplace_batch, inplace_batch, n);
            for (i = 0; i < n; i++) {
                uint32_t exp = fq_inv(in_batch[i]);
                TEST_ASSERT(out_batch[i] == exp, "batch_inv out-of-place");
                TEST_ASSERT(inplace_batch[i] == exp, "batch_inv in-place");
            }
        }
    }
}

static void test_vec_backends(uint64_t *rng)
{
    static const size_t sizes[] = {0,  1,  2,  3,   4,   7,   8,    9,
                                   15, 16, 17, 31,  32,  33,  47,   63,
                                   64, 65, 99, 127, 256, 511, 1024, 2048};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    uint32_t a[2048], b[2048], y_ref[2048], y_got[2048];
    uint32_t out_ref[2048], out_got[2048];
    size_t s_idx, b_idx, i;

    for (s_idx = 0; s_idx < sizeof(sizes) / sizeof(sizes[0]); s_idx++) {
        size_t m = sizes[s_idx];
        int mode;
        for (mode = 0; mode < 3; mode++) {
            uint32_t scalar = (mode == 0)   ? (FQ_Q - 1U)
                              : (mode == 1) ? 0U
                                            : test_rand_fq_edge(rng);
            uint32_t dot_ref;

            for (i = 0; i < m; i++) {
                if (mode == 0) {
                    a[i] = FQ_Q - 1U;
                    b[i] = FQ_Q - 1U;
                    y_ref[i] = FQ_Q - 1U;
                } else if (mode == 1) {
                    a[i] = (i & 1U) ? (FQ_Q - 1U) : 0U;
                    b[i] = (i & 1U) ? 0U : (FQ_Q - 1U);
                    y_ref[i] = 0U;
                } else {
                    a[i] = test_rand_fq_edge(rng);
                    b[i] = test_rand_fq_edge(rng);
                    y_ref[i] = test_rand_fq_edge(rng);
                }
            }

            dot_ref = fq_vec_dot_ref(a, b, m);

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                sieve_backend_t be = backends[b_idx];
                if (!sieve_backend_available(be)) {
                    continue;
                }
                TEST_ASSERT(sieve_set_backend(be) == 0, "set_backend");

                fq_vec_add_ref(out_ref, a, b, m);
                fq_vec_add(out_got, a, b, m);
                test_assert_vec_eq(out_got, out_ref, m, "fq_vec_add");

                fq_vec_sub_ref(out_ref, a, b, m);
                fq_vec_sub(out_got, a, b, m);
                test_assert_vec_eq(out_got, out_ref, m, "fq_vec_sub");

                fq_vec_mul_ref(out_ref, a, b, m);
                fq_vec_mul(out_got, a, b, m);
                test_assert_vec_eq(out_got, out_ref, m, "fq_vec_mul");

                memcpy(out_ref, y_ref, m * sizeof(uint32_t));
                memcpy(y_got, y_ref, m * sizeof(uint32_t));
                fq_vec_axpy_ref(out_ref, scalar, a, m);
                fq_vec_axpy(y_got, scalar, a, m);
                test_assert_vec_eq(y_got, out_ref, m, "fq_vec_axpy");

                TEST_ASSERT(fq_vec_dot(a, b, m) == dot_ref, "fq_vec_dot");
            }
        }
    }
}

static void test_lincomb(uint64_t *rng)
{
    static const size_t ks[] = {0,  1,  2,   3,   7,   15,
                                31, 63, 127, 255, 256, 300};
    static const size_t ms[] = {0,  1,  7,  8,  15, 16, 17, 31,  32,  33,
                                46, 47, 48, 49, 63, 64, 65, 256, 2048};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t max_k = 300;
    const size_t max_m = 2048;
    uint32_t *slab = (uint32_t *)malloc(max_k * max_m * sizeof(uint32_t));
    const uint32_t *vecs[300];
    uint32_t coeffs[300];
    uint32_t out_ref[2048], out_got[2048];
    size_t k_idx, m_idx, b_idx, i, j;

    TEST_ASSERT(slab != NULL, "alloc slab");
    for (i = 0; i < max_k; i++) {
        vecs[i] = slab + i * max_m;
    }

    /* Worst-case bound check: all coeffs = q - 1, all vecs = q - 1. */
    for (i = 0; i < max_k; i++) {
        coeffs[i] = FQ_Q - 1U;
        for (j = 0; j < max_m; j++) {
            slab[i * max_m + j] = FQ_Q - 1U;
        }
    }
    for (k_idx = 0; k_idx < sizeof(ks) / sizeof(ks[0]); k_idx++) {
        size_t k = ks[k_idx];
        uint32_t term = fq_mul(FQ_Q - 1U, FQ_Q - 1U);
        uint32_t exp_val = fq_mul((uint32_t)(k % FQ_Q), term);
        fq_vec_lincomb_ref(out_ref, coeffs, vecs, k, 131);
        for (j = 0; j < 131; j++) {
            TEST_ASSERT(out_ref[j] == exp_val, "lincomb max-bound exact");
        }
        for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
             b_idx++) {
            if (!sieve_backend_available(backends[b_idx])) {
                continue;
            }
            sieve_set_backend(backends[b_idx]);
            fq_vec_lincomb(out_got, coeffs, vecs, k, 131);
            test_assert_vec_eq(out_got, out_ref, 131, "lincomb max-bound");
        }
    }

    /* Random + edge inputs across (k, m) matrix. */
    for (i = 0; i < max_k; i++) {
        coeffs[i] = test_rand_fq_edge(rng);
        for (j = 0; j < max_m; j++) {
            slab[i * max_m + j] = test_rand_fq_edge(rng);
        }
    }
    for (k_idx = 0; k_idx < sizeof(ks) / sizeof(ks[0]); k_idx++) {
        size_t k = ks[k_idx];
        for (m_idx = 0; m_idx < sizeof(ms) / sizeof(ms[0]); m_idx++) {
            size_t m = ms[m_idx];
            if (k == 300 && m == 2048) {
                /* Still fast (< 2 ms), include it! */
            }
            fq_vec_lincomb_ref(out_ref, coeffs, vecs, k, m);
            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(out_got, 0xAA, m * sizeof(uint32_t));
                fq_vec_lincomb(out_got, coeffs, vecs, k, m);
                test_assert_vec_eq(out_got, out_ref, m, "lincomb random");
            }
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(slab);
}

static void test_ext_and_ntt_kernels(uint64_t *rng)
{
    static const size_t sizes[] = {0,   1,   3,   4,   7,    8,   15,
                                   16,  17,  31,  33,  63,   64,  65,
                                   255, 256, 257, 513, 4096, 4119};
    static const size_t ntt_ns[] = {2,   4,   8,   16,   32,  64,
                                    128, 256, 512, 1024, 2048};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t max_m = 4200U;
    uint32_t *buf = (uint32_t *)malloc(22U * max_m * sizeof(uint32_t));
    uint32_t *f_c[4], *g_c[4], *xr_c[4], *xg_c[4];
    uint32_t *v_fq, *z_fq, *r0_ref, *t0_ref, *r0_got, *t0_got;
    size_t s_idx, b_idx, i, c;

    TEST_ASSERT(buf != NULL, "alloc ext test buf");
    for (c = 0; c < 4U; c++) {
        f_c[c] = buf + c * max_m;
        g_c[c] = buf + (4U + c) * max_m;
        xr_c[c] = buf + (8U + c) * max_m;
        xg_c[c] = buf + (12U + c) * max_m;
    }
    v_fq = buf + 16U * max_m;
    z_fq = buf + 17U * max_m;
    r0_ref = buf + 18U * max_m;
    t0_ref = buf + 19U * max_m;
    r0_got = buf + 20U * max_m;
    t0_got = buf + 21U * max_m;

    for (s_idx = 0; s_idx < sizeof(sizes) / sizeof(sizes[0]); s_idx++) {
        size_t m = sizes[s_idx];
        int mode;
        for (mode = 0; mode < 2; mode++) {
            uint32_t start_p[4], step_c[4];
            const uint32_t *fc_const[4] = {f_c[0], f_c[1], f_c[2], f_c[3]};
            const uint32_t *gc_const[4] = {g_c[0], g_c[1], g_c[2], g_c[3]};
            uint32_t d4_ref[4], d4_got[4];
            uint32_t soa_ref[4], soa_got[4];
            uint32_t pd_ref[4], pd_got[4], np_ref[4], np_got[4];
            uint32_t dz_ref[4], dz_got[4], dnp_ref[4], dnp_got[4];

            for (c = 0; c < 4U; c++) {
                start_p[c] =
                    (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
                step_c[c] =
                    (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
            }
            for (i = 0; i < m; i++) {
                for (c = 0; c < 4U; c++) {
                    f_c[c][i] =
                        (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
                    g_c[c][i] =
                        (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
                }
                v_fq[i] =
                    (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
                z_fq[i] =
                    (mode == 0) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
            }

            fq_vec_dot4_ref(d4_ref, fc_const, v_fq, m);
            fq4_vec_dot_soa_ref(soa_ref, fc_const, gc_const, m);
            fq4_pow_dot_fq_ref(pd_ref, start_p, step_c, v_fq, m, np_ref);
            fq4_delin_scalars_ref(xr_c, dz_ref, start_p, step_c, v_fq,
                                  z_fq, m, dnp_ref);
            fq_vec_pow_512_1023_ref(r0_ref, t0_ref, v_fq, m);

            for (c = 0; c < 4U; c++) {
                TEST_ASSERT(d4_ref[c] == fq_vec_dot_ref(f_c[c], v_fq, m),
                            "dot4_ref matches dot_ref");
            }

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);

                fq_vec_dot4(d4_got, fc_const, v_fq, m);
                test_assert_vec_eq(d4_got, d4_ref, 4U, "fq_vec_dot4");

                fq4_vec_dot_soa(soa_got, fc_const, gc_const, m);
                test_assert_vec_eq(soa_got, soa_ref, 4U,
                                   "fq4_vec_dot_soa");

                fq4_pow_dot_fq(pd_got, start_p, step_c, v_fq, m, np_got);
                test_assert_vec_eq(pd_got, pd_ref, 4U, "fq4_pow_dot_fq");
                test_assert_vec_eq(np_got, np_ref, 4U,
                                   "fq4_pow_dot_fq next");

                fq4_delin_scalars(xg_c, dz_got, start_p, step_c, v_fq,
                                  z_fq, m, dnp_got);
                test_assert_vec_eq(dz_got, dz_ref, 4U,
                                   "fq4_delin_scalars z");
                test_assert_vec_eq(dnp_got, dnp_ref, 4U,
                                   "fq4_delin_scalars next");
                for (c = 0; c < 4U; c++) {
                    test_assert_vec_eq(xg_c[c], xr_c[c], m,
                                       "fq4_delin_scalars x");
                }

                fq_vec_pow_512_1023(r0_got, t0_got, v_fq, m);
                test_assert_vec_eq(r0_got, r0_ref, m, "pow_512");
                test_assert_vec_eq(t0_got, t0_ref, m, "pow_1023");
            }
        }
    }

    for (s_idx = 0; s_idx < sizeof(ntt_ns) / sizeof(ntt_ns[0]); s_idx++) {
        size_t n_slots = ntt_ns[s_idx];
        uint32_t *tile_in =
            (uint32_t *)malloc(n_slots * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *tile_ref =
            (uint32_t *)malloc(n_slots * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *tile_got =
            (uint32_t *)malloc(n_slots * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *tw = (uint32_t *)malloc(n_slots * sizeof(uint32_t));
        size_t len, j;
        int mode;

        TEST_ASSERT(tile_in && tile_ref && tile_got && tw, "ntt alloc");
        /*
         * Mode 0: random edge-biased inputs and twiddles. Mode 1: every
         * input and twiddle equal to q - 1 (largest Montgomery products).
         * Mode 2: alternating 0 and q - 1 inputs with twiddles 1 and
         * q - 1.
         */
        for (mode = 0; mode < 3; mode++) {
            for (i = 0; i < n_slots * FQ_NTT_TILE_W; i++) {
                tile_in[i] = (mode == 0)   ? test_rand_fq_edge(rng)
                             : (mode == 1) ? (FQ_Q - 1U)
                                           : ((i & 1U) ? (FQ_Q - 1U) : 0U);
            }
            for (len = 1U; len < n_slots; len <<= 1U) {
                for (j = 0U; j < len; j++) {
                    uint32_t w =
                        (mode == 0)   ? fq_to_mont(test_rand_fq_edge(rng))
                        : (mode == 1) ? (FQ_Q - 1U)
                                      : ((j & 1U) ? (FQ_Q - 1U) : 1U);
                    tw[(len - 1U) + j] = (j == 0U) ? FQ_R_MOD_Q : w;
                }
            }
            memcpy(tile_ref, tile_in,
                   n_slots * FQ_NTT_TILE_W * sizeof(uint32_t));
            fq_ntt_16_stages_ref(tile_ref, n_slots, tw);

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memcpy(tile_got, tile_in,
                       n_slots * FQ_NTT_TILE_W * sizeof(uint32_t));
                fq_ntt_16_stages(tile_got, n_slots, tw);
                test_assert_vec_eq(tile_got, tile_ref,
                                   n_slots * FQ_NTT_TILE_W,
                                   "fq_ntt_16_stages");
            }
        }
        free(tile_in);
        free(tile_ref);
        free(tile_got);
        free(tw);
    }

    /* Differential tests for compact level-0 tile verification kernels. */
    {
        static const size_t test_ws[3] = {5U, 11U, 16U};
        size_t n_rows = 300U;
        size_t num_u = 299U;
        uint32_t *xt =
            (uint32_t *)malloc(n_rows * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *yt =
            (uint32_t *)malloc(n_rows * FQ_NTT_TILE_W * sizeof(uint32_t));
        uint32_t *tx_buf = (uint32_t *)malloc(4U * n_rows * FQ_NTT_TILE_W *
                                              sizeof(uint32_t));
        uint32_t *br_ref = (uint32_t *)malloc(4U * n_rows * FQ_NTT_TILE_W *
                                              sizeof(uint32_t));
        uint32_t *br_got = (uint32_t *)malloc(4U * n_rows * FQ_NTT_TILE_W *
                                              sizeof(uint32_t));
        uint32_t *weights =
            (uint32_t *)malloc(8U * n_rows * sizeof(uint32_t));
        uint32_t *rpow4 =
            (uint32_t *)malloc(4U * n_rows * sizeof(uint32_t));
        uint8_t *unif = (uint8_t *)malloc(n_rows * sizeof(uint8_t));
        size_t *bitrev = (size_t *)malloc(n_rows * sizeof(size_t));
        uint64_t *acc_r0 =
            (uint64_t *)calloc(num_u * 4U, sizeof(uint64_t));
        uint64_t *acc_r1 =
            (uint64_t *)calloc(num_u * 4U, sizeof(uint64_t));
        uint64_t *acc_g0 =
            (uint64_t *)calloc(num_u * 4U, sizeof(uint64_t));
        uint64_t *acc_g1 =
            (uint64_t *)calloc(num_u * 4U, sizeof(uint64_t));
        uint32_t *flat_r =
            (uint32_t *)calloc(num_u * 8U, sizeof(uint32_t));
        uint32_t *flat_g =
            (uint32_t *)calloc(num_u * 8U, sizeof(uint32_t));
        uint32_t rl0[64], rl1[64], rho[4];
        uint32_t out_r[8][32], out_g[8][32];
        size_t wi, t;

        TEST_ASSERT(xt && yt && tx_buf && br_ref && br_got && weights &&
                        rpow4 && unif && bitrev && acc_r0 && acc_r1 &&
                        acc_g0 && acc_g1 && flat_r && flat_g,
                    "tile16 alloc");

        for (i = 0; i < n_rows; i++) {
            bitrev[i] = n_rows - 1U - i;
            unif[i] = (uint8_t)((i % 3U) != 0U);
        }
        for (i = 0; i < n_rows * FQ_NTT_TILE_W; i++) {
            xt[i] = (i < 32U) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
            yt[i] = (i < 32U) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
        }
        for (i = 0; i < 4U * n_rows * FQ_NTT_TILE_W; i++) {
            tx_buf[i] = (i < 128U) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
        }
        for (i = 0; i < 8U * n_rows; i++) {
            weights[i] = test_rand_fq_edge(rng);
        }
        for (i = 0; i < 4U * n_rows; i++) {
            rpow4[i] = test_rand_fq_edge(rng);
        }
        for (i = 0; i < 64U; i++) {
            rl0[i] = (i < 16U) ? (FQ_Q - 1U) : test_rand_fq_edge(rng);
            rl1[i] = test_rand_fq_edge(rng);
        }
        for (i = 0; i < 4U; i++) {
            rho[i] = test_rand_fq_edge(rng);
        }

        for (wi = 0; wi < 3U; wi++) {
            size_t vw = test_ws[wi];
            const uint32_t *tx_c[4] = {
                tx_buf + 0U * n_rows * FQ_NTT_TILE_W,
                tx_buf + 1U * n_rows * FQ_NTT_TILE_W,
                tx_buf + 2U * n_rows * FQ_NTT_TILE_W,
                tx_buf + 3U * n_rows * FQ_NTT_TILE_W};
            uint32_t *br_r_ptrs[4] = {
                br_ref + 0U * n_rows * FQ_NTT_TILE_W,
                br_ref + 1U * n_rows * FQ_NTT_TILE_W,
                br_ref + 2U * n_rows * FQ_NTT_TILE_W,
                br_ref + 3U * n_rows * FQ_NTT_TILE_W};
            uint32_t *br_g_ptrs[4] = {
                br_got + 0U * n_rows * FQ_NTT_TILE_W,
                br_got + 1U * n_rows * FQ_NTT_TILE_W,
                br_got + 2U * n_rows * FQ_NTT_TILE_W,
                br_got + 3U * n_rows * FQ_NTT_TILE_W};
            uint64_t *ar_ptrs[2] = {acc_r0, acc_r1};
            uint64_t *ag_ptrs[2] = {acc_g0, acc_g1};
            const uint32_t *rl_ptrs[2] = {rl0, rl1};
            uint32_t *or_ptrs[8], *og_ptrs[8];

            for (i = 0; i < 8U; i++) {
                or_ptrs[i] = out_r[i];
                og_ptrs[i] = out_g[i];
            }

            memset(flat_r, 0, num_u * 8U * sizeof(uint32_t));
            for (t = 0; t < 16U; t++) {
                fq4_tile16_coset_acc_ref(acc_r0, tx_c, yt, num_u, vw);
                fq4_tile16_sub_scalar_acc_ref(ar_ptrs, rl_ptrs, 2U, xt,
                                              FQ_NTT_TILE_W, yt,
                                              FQ_NTT_TILE_W, num_u, vw);
            }
            fq4_tile16_acc4_flush_ref(flat_r, acc_r0, num_u);
            fq4_tile16_acc4_flush_ref(flat_r + num_u * 4U, acc_r1, num_u);

            memset(br_ref, 0,
                   4U * n_rows * FQ_NTT_TILE_W * sizeof(uint32_t));
            fq4_tile16_delin_br_ref(br_r_ptrs, xt, FQ_NTT_TILE_W, n_rows,
                                    vw, rl0, rho, bitrev);
            fq4_tile16_rowscale_br_ref(br_r_ptrs, xt, FQ_NTT_TILE_W,
                                       n_rows, vw, unif, rpow4, bitrev);
            memset(out_r, 0, sizeof(out_r));
            fq_tile16_fold_multi_ref(or_ptrs, 4U, weights, n_rows, 8U, xt,
                                     FQ_NTT_TILE_W, n_rows, vw);

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(flat_g, 0, num_u * 8U * sizeof(uint32_t));
                memset(acc_g0, 0, num_u * 4U * sizeof(uint64_t));
                memset(acc_g1, 0, num_u * 4U * sizeof(uint64_t));
                for (t = 0; t < 16U; t++) {
                    fq4_tile16_coset_acc(acc_g0, tx_c, yt, num_u, vw);
                    fq4_tile16_sub_scalar_acc(ag_ptrs, rl_ptrs, 2U, xt,
                                              FQ_NTT_TILE_W, yt,
                                              FQ_NTT_TILE_W, num_u, vw);
                }
                fq4_tile16_acc4_flush(flat_g, acc_g0, num_u);
                fq4_tile16_acc4_flush(flat_g + num_u * 4U, acc_g1, num_u);
                test_assert_vec_eq(flat_g, flat_r, num_u * 8U,
                                   "fq4_tile16_coset_and_sub_acc");

                memset(br_got, 0,
                       4U * n_rows * FQ_NTT_TILE_W * sizeof(uint32_t));
                fq4_tile16_delin_br(br_g_ptrs, xt, FQ_NTT_TILE_W, n_rows,
                                    vw, rl0, rho, bitrev);
                fq4_tile16_rowscale_br(br_g_ptrs, xt, FQ_NTT_TILE_W,
                                       n_rows, vw, unif, rpow4, bitrev);
                test_assert_vec_eq(br_got, br_ref,
                                   4U * n_rows * FQ_NTT_TILE_W,
                                   "fq4_tile16_delin_and_rowscale_br");

                memset(out_g, 0, sizeof(out_g));
                fq_tile16_fold_multi(og_ptrs, 4U, weights, n_rows, 8U, xt,
                                     FQ_NTT_TILE_W, n_rows, vw);
                test_assert_vec_eq(&out_g[0][0], &out_r[0][0], 8U * 32U,
                                   "fq_tile16_fold_multi");
            }
        }

        free(xt);
        free(yt);
        free(tx_buf);
        free(br_ref);
        free(br_got);
        free(weights);
        free(rpow4);
        free(unif);
        free(bitrev);
        free(acc_r0);
        free(acc_r1);
        free(acc_g0);
        free(acc_g1);
        free(flat_r);
        free(flat_g);
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(buf);
}

/*
 * Weight-table de-linearisation and F_{q^4} scale-and-add kernels: every
 * backend against the reference, and the scale-and-add against direct
 * F_{q^4} multiplication.
 */
static void test_tabscale_mulc(uint64_t *rng)
{
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t rows = 37U;
    uint32_t *wtab =
        (uint32_t *)malloc(rows * 8U * 16U * sizeof(uint32_t));
    uint32_t *xt = (uint32_t *)malloc(rows * 16U * sizeof(uint32_t));
    uint32_t *out_r =
        (uint32_t *)malloc(4U * 64U * 16U * sizeof(uint32_t));
    uint32_t *out_g =
        (uint32_t *)malloc(4U * 64U * 16U * sizeof(uint32_t));
    size_t br[64];
    uint32_t src[4U * 67U], dst0[4U * 67U], dst_r[4U * 67U],
        dst_g[4U * 67U];
    uint32_t c[4], cmat[16];
    size_t i, b, lane, vw, m, bi;

    TEST_ASSERT(wtab && xt && out_r && out_g, "tabscale alloc");
    for (i = 0U; i < 64U; i++) {
        br[i] = (i * 37U) % 64U;
    }
    for (i = 0U; i < rows; i++) {
        for (b = 0U; b < 4U; b++) {
            for (lane = 0U; lane < 16U; lane++) {
                uint32_t w = fq_to_mont(test_rand_fq_edge(rng));
                wtab[(8U * i + b) * 16U + lane] = w;
                wtab[(8U * i + 4U + b) * 16U + lane] =
                    w * (uint32_t)FQ_QINV;
            }
        }
        for (lane = 0U; lane < 16U; lane++) {
            xt[i * 16U + lane] = test_rand_fq_edge(rng);
        }
    }
    for (vw = 1U; vw <= 16U; vw += 5U) {
        uint32_t *pr[4], *pg[4];
        for (b = 0U; b < 4U; b++) {
            pr[b] = out_r + b * 64U * 16U;
            pg[b] = out_g + b * 64U * 16U;
        }
        memset(out_r, 0, 4U * 64U * 16U * sizeof(uint32_t));
        fq4_tile16_tabscale_br_ref(pr, xt, 16U, rows, vw, wtab, br);
        for (bi = 0U; bi < sizeof(backends) / sizeof(backends[0]); bi++) {
            if (!sieve_backend_available(backends[bi])) {
                continue;
            }
            sieve_set_backend(backends[bi]);
            memset(out_g, 0, 4U * 64U * 16U * sizeof(uint32_t));
            fq4_tile16_tabscale_br(pg, xt, 16U, rows, vw, wtab, br);
            test_assert_vec_eq(out_g, out_r, 4U * 64U * 16U,
                               "fq4_tile16_tabscale_br");
        }
    }

    for (m = 1U; m <= 67U; m += 11U) {
        for (i = 0U; i < 4U * m; i++) {
            src[i] = test_rand_fq_edge(rng);
            dst0[i] = test_rand_fq_edge(rng);
        }
        for (b = 0U; b < 4U; b++) {
            c[b] = test_rand_fq_edge(rng);
        }
        fq4_mulc_matrix(cmat, c);
        memcpy(dst_r, dst0, sizeof(uint32_t) * 4U * m);
        fq4_vec_mulc_add_ref(dst_r, src, m, cmat);
        for (i = 0U; i < m; i++) {
            fq4_t a, cc, p;
            for (b = 0U; b < 4U; b++) {
                a.c[b] = src[4U * i + b];
                cc.c[b] = c[b];
            }
            p = fq4_mul(a, cc);
            for (b = 0U; b < 4U; b++) {
                TEST_ASSERT(
                    dst_r[4U * i + b] == fq_add(dst0[4U * i + b], p.c[b]),
                    "fq4_vec_mulc_add math");
            }
        }
        for (bi = 0U; bi < sizeof(backends) / sizeof(backends[0]); bi++) {
            if (!sieve_backend_available(backends[bi])) {
                continue;
            }
            sieve_set_backend(backends[bi]);
            memcpy(dst_g, dst0, sizeof(uint32_t) * 4U * m);
            fq4_vec_mulc_add(dst_g, src, m, cmat);
            test_assert_vec_eq(dst_g, dst_r, 4U * m, "fq4_vec_mulc_add");
        }
    }
    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(wtab);
    free(xt);
    free(out_r);
    free(out_g);
}

/* Fused inverse transform + coset twist against the reference. */
static void test_ntt_twist(uint64_t *rng)
{
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    static const size_t ns[] = {4U, 16U, 64U, 256U, 512U, 1024U, 2048U};
    static const size_t ws[] = {16U, 9U, 1U};
    size_t si, wi, bi, i, len, j;
    for (si = 0U; si < sizeof(ns) / sizeof(ns[0]); si++) {
        size_t n = ns[si], lg = 0U;
        uint32_t *in = (uint32_t *)malloc(n * 16U * sizeof(uint32_t));
        uint32_t *t1 = (uint32_t *)malloc(n * 16U * sizeof(uint32_t));
        uint32_t *o_r = (uint32_t *)malloc(n * 16U * sizeof(uint32_t));
        uint32_t *o_g = (uint32_t *)malloc(n * 16U * sizeof(uint32_t));
        uint32_t *tw = (uint32_t *)malloc(n * sizeof(uint32_t));
        uint32_t *rowm = (uint32_t *)malloc(n * sizeof(uint32_t));
        size_t *br = (size_t *)malloc(n * sizeof(size_t));
        TEST_ASSERT(in && t1 && o_r && o_g && tw && rowm && br,
                    "twist alloc");
        while (((size_t)1U << lg) < n) {
            lg++;
        }
        for (i = 0U; i < n; i++) {
            size_t r = 0U, v = i, k;
            for (k = 0U; k < lg; k++) {
                r = (r << 1U) | (v & 1U);
                v >>= 1U;
            }
            br[i] = r;
            rowm[i] = fq_to_mont(test_rand_fq_edge(rng));
        }
        for (len = 1U; len < n; len <<= 1U) {
            for (j = 0U; j < len; j++) {
                tw[(len - 1U) + j] =
                    (j == 0U) ? FQ_R_MOD_Q
                              : fq_to_mont(test_rand_fq_edge(rng));
            }
        }
        for (wi = 0U; wi < sizeof(ws) / sizeof(ws[0]); wi++) {
            fq_ntt_twist_t tr, tg;
            int mode;
            for (mode = 0; mode < 2; mode++) {
                for (i = 0U; i < n * 16U; i++) {
                    in[i] =
                        (mode == 0) ? test_rand_fq_edge(rng) : (FQ_Q - 1U);
                }
                tr.dst_br = o_r;
                tr.row_mont = rowm;
                tr.bitrev = br;
                tr.valid_w = ws[wi];
                tg = tr;
                tg.dst_br = o_g;
                memcpy(t1, in, n * 16U * sizeof(uint32_t));
                fq_ntt_16_stages_twist_ref(t1, n, tw, &tr);
                for (bi = 0U; bi < sizeof(backends) / sizeof(backends[0]);
                     bi++) {
                    if (!sieve_backend_available(backends[bi])) {
                        continue;
                    }
                    sieve_set_backend(backends[bi]);
                    memcpy(t1, in, n * 16U * sizeof(uint32_t));
                    memset(o_g, 0xA5, n * 16U * sizeof(uint32_t));
                    fq_ntt_16_stages_twist(t1, n, tw, &tg);
                    test_assert_vec_eq(o_g, o_r, n * 16U,
                                       "fq_ntt_16_stages_twist");
                }
            }
        }
        sieve_set_backend(SIEVE_BACKEND_AUTO);
        free(in);
        free(t1);
        free(o_r);
        free(o_g);
        free(tw);
        free(rowm);
        free(br);
    }
}

int main(void)
{
    uint64_t rng = 0x123456789ABCDEF0ULL;

    test_scalars(&rng);
    test_vec_backends(&rng);
    test_lincomb(&rng);
    test_ext_and_ntt_kernels(&rng);
    test_tabscale_mulc(&rng);
    test_ntt_twist(&rng);

    printf("test_fq: PASS (best backend: %s)\n",
           sieve_backend_name(SIEVE_BACKEND_AUTO));
    return 0;
}
