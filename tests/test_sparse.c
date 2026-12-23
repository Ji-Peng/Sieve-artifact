/*
 * Differential and dense-equivalence tests for src/sparse/ SampleInBall
 * inner products over F_q.
 */

#include "sparse/sparse.h"
#include "test_util.h"

static void sample_ball(int32_t c_tern[SPARSE_RING_N],
                        uint32_t c_fq[SPARSE_RING_N], size_t tau,
                        uint64_t *rng)
{
    size_t i;
    memset(c_tern, 0, SPARSE_RING_N * sizeof(int32_t));
    for (i = SPARSE_RING_N - tau; i < SPARSE_RING_N; i++) {
        size_t j = (size_t)(test_rng_next(rng) % (uint64_t)(i + 1U));
        int32_t s = (test_rng_next(rng) & 1ULL) ? 1 : -1;
        c_tern[i] = c_tern[j];
        c_tern[j] = s;
    }
    for (i = 0; i < SPARSE_RING_N; i++) {
        if (c_tern[i] == 1) {
            c_fq[i] = 1U;
        } else if (c_tern[i] == -1) {
            c_fq[i] = FQ_Q - 1U;
        } else {
            c_fq[i] = 0U;
        }
    }
}

int main(void)
{
    static const size_t taus[] = {0, 1, 39, 49, 60, 128, 255, 256};
    static const size_t ls[] = {0,  1,  3,  4,  7,  8,  9,  15, 16,
                                17, 31, 32, 33, 46, 47, 49, 64, 100};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};

    const size_t max_l = 100;
    uint32_t *G =
        (uint32_t *)malloc(SPARSE_RING_N * max_l * sizeof(uint32_t));
    int32_t c_tern[SPARSE_RING_N];
    uint32_t c_fq[SPARSE_RING_N];
    uint32_t col_dense[SPARSE_RING_N];
    uint32_t out_dense[100], out_ref[100], out_got[100];
    sparse_challenge_t sc1, sc2;
    uint64_t rng = 0x55AA55AA12349876ULL;
    size_t t_idx, l_idx, b_idx, r, j;

    TEST_ASSERT(G != NULL, "alloc G");

    /* Edge-case max accumulator test: all q - 1 with tau=255,256 (+/-1).
     */
    for (r = 0; r < SPARSE_RING_N * max_l; r++) {
        G[r] = FQ_Q - 1U;
    }
    for (t_idx = 6; t_idx < 8; t_idx++) {
        size_t tau = taus[t_idx];
        int sign_dir;
        for (sign_dir = -1; sign_dir <= 1; sign_dir += 2) {
            memset(c_tern, 0, sizeof(c_tern));
            for (r = 0; r < tau; r++) {
                c_tern[r] = sign_dir;
            }
            TEST_ASSERT(sparse_challenge_from_ternary(&sc1, c_tern) == 0,
                        "encode edge challenge");
            sparse_inner_product_ref(out_ref, &sc1, G, 47);
            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                sparse_inner_product(out_got, &sc1, G, 47);
                test_assert_vec_eq(out_got, out_ref, 47,
                                   "sparse max-accum edge");
            }
        }
    }

    /* Random tests comparing sparse_inner_product against dense dot
     * product. */
    for (t_idx = 0; t_idx < sizeof(taus) / sizeof(taus[0]); t_idx++) {
        size_t tau = taus[t_idx];
        sample_ball(c_tern, c_fq, tau, &rng);
        TEST_ASSERT(sparse_challenge_from_ternary(&sc1, c_tern) == 0,
                    "from_ternary");
        TEST_ASSERT(sparse_challenge_from_fq(&sc2, c_fq) == 0, "from_fq");
        TEST_ASSERT(sc1.tau == tau && sc2.tau == tau, "tau count");

        for (l_idx = 0; l_idx < sizeof(ls) / sizeof(ls[0]); l_idx++) {
            size_t L = ls[l_idx];
            for (r = 0; r < SPARSE_RING_N * L; r++) {
                G[r] = test_rand_fq_edge(&rng);
            }
            for (j = 0; j < L; j++) {
                for (r = 0; r < SPARSE_RING_N; r++) {
                    col_dense[r] = G[r * L + j];
                }
                out_dense[j] =
                    fq_vec_dot_ref(c_fq, col_dense, SPARSE_RING_N);
            }

            sparse_inner_product_ref(out_ref, &sc1, G, L);
            test_assert_vec_eq(out_ref, out_dense, L,
                               "sparse_ref == dense");

            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(out_got, 0xCC, L * sizeof(uint32_t));
                sparse_inner_product(out_got, &sc1, G, L);
                test_assert_vec_eq(out_got, out_dense, L,
                                   "sparse_simd == dense");
            }
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(G);
    printf("test_sparse: PASS\n");
    return 0;
}
