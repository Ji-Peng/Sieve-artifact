/*
 * Differential SIMD tests and end-to-end threshold gate verification on
 * x in [-beta, 3*beta] for ML-DSA-44 (beta=78), ML-DSA-65 (beta=196), and
 * ML-DSA-87 (beta=120).
 */

#include "gate/gate.h"
#include "shamir/shamir.h"
#include "test_util.h"

static void test_gate_differential(uint64_t *rng)
{
    static const size_t ls[] = {1,  3,  4,  7,  8,  9,  15, 16, 17,
                                31, 32, 33, 46, 47, 48, 49, 63, 64};
    static const size_t ds[] = {0, 1, 2, 15, 78, 312, 480, 784, 1024};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};

    const size_t max_d = 1024;
    const size_t max_l = 64;
    uint32_t *H =
        (uint32_t *)malloc((max_d + 1U) * max_l * sizeof(uint32_t));
    uint32_t *xi_p =
        (uint32_t *)malloc((max_d + 1U) * max_l * sizeof(uint32_t));
    uint32_t *H_ref =
        (uint32_t *)malloc((max_d + 1U) * max_l * sizeof(uint32_t));
    uint32_t *H_got =
        (uint32_t *)malloc((max_d + 1U) * max_l * sizeof(uint32_t));
    uint32_t P[1025];
    uint32_t u[64], out_ref[64], out_got[64];
    size_t l_idx, d_idx, b_idx, i;

    TEST_ASSERT(H && xi_p && H_ref && H_got, "alloc gate buffers");

    /* Worst-case all-(q - 1) test for Horner lazy-add invariant. */
    for (i = 0; i < (max_d + 1U) * max_l; i++) {
        H[i] = FQ_Q - 1U;
    }
    for (i = 0; i < max_l; i++) {
        u[i] = FQ_Q - 1U;
    }
    gate_eval_horner_ref(out_ref, H, u, max_d, 47);
    for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
         b_idx++) {
        if (!sieve_backend_available(backends[b_idx])) {
            continue;
        }
        sieve_set_backend(backends[b_idx]);
        gate_eval_horner(out_got, H, u, max_d, 47);
        test_assert_vec_eq(out_got, out_ref, 47, "horner max-edge L=47");
    }

    /* Random + edge inputs across (D, L) grid. */
    for (i = 0; i < (max_d + 1U) * max_l; i++) {
        H[i] = test_rand_fq_edge(rng);
        xi_p[i] = test_rand_fq_edge(rng);
    }
    for (i = 0; i <= max_d; i++) {
        P[i] = test_rand_fq_edge(rng);
    }
    for (i = 0; i < max_l; i++) {
        u[i] = test_rand_fq_edge(rng);
    }

    for (d_idx = 0; d_idx < sizeof(ds) / sizeof(ds[0]); d_idx++) {
        size_t D = ds[d_idx];
        for (l_idx = 0; l_idx < sizeof(ls) / sizeof(ls[0]); l_idx++) {
            size_t L = ls[l_idx];
            gate_eval_horner_ref(out_ref, H, u, D, L);
            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(out_got, 0x55, L * sizeof(uint32_t));
                gate_eval_horner(out_got, H, u, D, L);
                test_assert_vec_eq(out_got, out_ref, L, "horner diff");
            }
        }
    }

    /* Differential tests for offline power-tuple conversion. */
    {
        static const size_t conv_ds[] = {0, 1, 15, 78, 312};
        static const size_t conv_ls[] = {1, 7, 8, 16, 31, 47, 64};
        for (d_idx = 0; d_idx < sizeof(conv_ds) / sizeof(conv_ds[0]);
             d_idx++) {
            size_t D = conv_ds[d_idx];
            for (l_idx = 0; l_idx < sizeof(conv_ls) / sizeof(conv_ls[0]);
                 l_idx++) {
                size_t L = conv_ls[l_idx];
                TEST_ASSERT(
                    gate_convert_powers_ref(H_ref, P, xi_p, D, L) == 0,
                    "convert_powers_ref");
                for (b_idx = 0;
                     b_idx < sizeof(backends) / sizeof(backends[0]);
                     b_idx++) {
                    if (!sieve_backend_available(backends[b_idx])) {
                        continue;
                    }
                    sieve_set_backend(backends[b_idx]);
                    TEST_ASSERT(
                        gate_convert_powers(H_got, P, xi_p, D, L) == 0,
                        "convert_powers");
                    test_assert_vec_eq(H_got, H_ref, (D + 1U) * L,
                                       "convert_powers diff");
                }
            }
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(H);
    free(xi_p);
    free(H_ref);
    free(H_got);
}

static void test_threshold_protocol_all_betas(uint64_t *rng)
{
    static const uint32_t betas[3] = {GATE_BETA_44, GATE_BETA_65,
                                      GATE_BETA_87};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};

    const size_t n = 3;
    const size_t d = 1;
    const size_t L = 47;
    uint8_t parties[3] = {1, 2, 3};
    shamir_parity_t parity;
    size_t beta_idx;

    TEST_ASSERT(shamir_parity_init(&parity, parties, n, d) == 0,
                "gate parity_init");

    for (beta_idx = 0; beta_idx < 3; beta_idx++) {
        uint32_t beta = betas[beta_idx];
        size_t D = 4U * (size_t)beta;
        size_t table_len = (D + 1U) * L;
        const uint32_t *P = gate_get_threshold_poly(beta);
        uint32_t *xi_plain =
            (uint32_t *)malloc(table_len * sizeof(uint32_t));
        uint32_t *xi_shares[3];
        uint32_t *H_shares[3];
        uint32_t eval_shares[3][47];
        const uint32_t *eval_ptrs[3];
        uint32_t u_pub[47], recon_out[47];
        int32_t x_vals[47];
        int32_t x_cur;
        size_t p_idx;

        TEST_ASSERT(P != NULL && xi_plain != NULL, "P_beta and xi_plain");
        for (p_idx = 0; p_idx < n; p_idx++) {
            xi_shares[p_idx] =
                (uint32_t *)malloc(table_len * sizeof(uint32_t));
            H_shares[p_idx] =
                (uint32_t *)malloc(table_len * sizeof(uint32_t));
            TEST_ASSERT(xi_shares[p_idx] && H_shares[p_idx],
                        "party alloc");
            eval_ptrs[p_idx] = eval_shares[p_idx];
        }

        /* 1. Direct check of P_beta(x) == [x >= beta] on [-beta, 3*beta].
         */
        for (x_cur = -(int32_t)beta; x_cur <= 3 * (int32_t)beta; x_cur++) {
            uint32_t x_fq = (x_cur < 0) ? (uint32_t)((int32_t)FQ_Q + x_cur)
                                        : (uint32_t)x_cur;
            uint32_t acc = P[D];
            size_t step;
            uint32_t exp = (x_cur >= (int32_t)beta) ? 1U : 0U;
            for (step = D; step > 0; step--) {
                acc = fq_add(fq_mul(acc, x_fq), P[step - 1U]);
            }
            TEST_ASSERT(acc == exp, "P_beta direct interpolation");
        }

        /*
         * 2. Full Shamir gate flow over every integer x in [-beta, 3*beta]
         *    packed into L=47-slot batches with fresh random masks xi_j.
         */
        x_cur = -(int32_t)beta;
        while (x_cur <= 3 * (int32_t)beta) {
            size_t j, k, b_idx;
            uint8_t seed[32];

            for (j = 0; j < L; j++) {
                uint32_t xi = test_rand_fq(rng);
                uint32_t cur_pow = 1U;
                int32_t xv = (x_cur <= 3 * (int32_t)beta) ? x_cur : 0;
                uint32_t x_fq = (xv < 0) ? (uint32_t)((int32_t)FQ_Q + xv)
                                         : (uint32_t)xv;
                x_vals[j] = xv;
                x_cur++;
                u_pub[j] = fq_add(x_fq, xi);
                for (k = 0; k <= D; k++) {
                    xi_plain[k * L + j] = cur_pow;
                    cur_pow = fq_mul(cur_pow, xi);
                }
            }

            for (j = 0; j < 32; j++) {
                seed[j] = (uint8_t)(test_rng_next(rng) & 0xFFU);
            }
            TEST_ASSERT(shamir_share_gen(xi_shares, xi_plain, parties, n,
                                         d, table_len, seed) == 0,
                        "share power tuples");

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                for (p_idx = 0; p_idx < n; p_idx++) {
                    TEST_ASSERT(
                        gate_convert_powers(H_shares[p_idx], P,
                                            xi_shares[p_idx], D, L) == 0,
                        "party convert_powers");
                    gate_eval_horner(eval_shares[p_idx], H_shares[p_idx],
                                     u_pub, D, L);
                }
                TEST_ASSERT(shamir_reconstruct_checked(recon_out, &parity,
                                                       eval_ptrs, L) == 0,
                            "reconstruct gate outputs");
                for (j = 0; j < L; j++) {
                    uint32_t exp = (x_vals[j] >= (int32_t)beta) ? 1U : 0U;
                    TEST_ASSERT(recon_out[j] == exp,
                                "shared gate == [x >= beta]");
                }
            }
        }

        for (p_idx = 0; p_idx < n; p_idx++) {
            free(xi_shares[p_idx]);
            free(H_shares[p_idx]);
        }
        free(xi_plain);
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    shamir_parity_free(&parity);
}

int main(void)
{
    uint64_t rng = 0x9876543210FEDCBAULL;

    test_gate_differential(&rng);
    test_threshold_protocol_all_betas(&rng);

    printf("test_gate: PASS\n");
    return 0;
}
