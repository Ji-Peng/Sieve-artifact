/*
 * Unit and differential tests for src/shamir/: subset reconstruction,
 * dual-code consistency verification, single-share corruption detection,
 * and Reed-Solomon error location/correction.
 */

#include "shamir/shamir.h"
#include "test_util.h"

static void sample_subset(uint8_t *out, const uint8_t *all, size_t n,
                          size_t k, uint64_t *rng)
{
    uint8_t pool[SHAMIR_MAX_PARTIES];
    size_t i;
    memcpy(pool, all, n);
    for (i = 0; i < k; i++) {
        size_t pick = i + (size_t)(test_rng_next(rng) % (uint64_t)(n - i));
        uint8_t tmp = pool[i];
        pool[i] = pool[pick];
        pool[pick] = tmp;
        out[i] = pool[i];
    }
}

static void test_subset_and_consistency(uint64_t *rng)
{
    static const size_t ns[] = {3, 7, 15, 31, 63, 127, 255};
    static const size_t ms[] = {1, 3, 4, 7, 8, 15, 16, 17, 47, 256};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t max_m = 256;
    uint32_t *slab =
        (uint32_t *)malloc(SHAMIR_MAX_PARTIES * max_m * sizeof(uint32_t));
    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *cshare_ptrs[SHAMIR_MAX_PARTIES];
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t sub_parties[SHAMIR_MAX_PARTIES];
    const uint32_t *sub_shares[SHAMIR_MAX_PARTIES];
    uint32_t secret[256], recon[256];
    uint8_t seed[32];
    size_t n_idx, m_idx, b_idx, i;

    TEST_ASSERT(slab != NULL, "alloc shamir slab");
    for (i = 0; i < SHAMIR_MAX_PARTIES; i++) {
        share_ptrs[i] = slab + i * max_m;
        cshare_ptrs[i] = share_ptrs[i];
        parties[i] = (uint8_t)(i + 1U);
    }

    /* Reject invalid party lists (zero or duplicates). */
    {
        uint8_t bad_zero[2] = {0, 1};
        uint8_t bad_dup[3] = {4, 9, 4};
        uint32_t lam[3];
        TEST_ASSERT(shamir_lagrange_zero(lam, bad_zero, 2) == -1,
                    "reject zero party");
        TEST_ASSERT(shamir_lagrange_zero(lam, bad_dup, 3) == -1,
                    "reject duplicate party");
    }

    for (n_idx = 0; n_idx < sizeof(ns) / sizeof(ns[0]); n_idx++) {
        size_t n = ns[n_idx];
        size_t t = (n - 1U) / 2U;
        size_t degs[2];
        int d_case;

        degs[0] = (t > 0U) ? (t / 2U + 1U) : 0U;
        degs[1] = (2U * degs[0] < n) ? (2U * degs[0]) : t;

        for (d_case = 0; d_case < 2; d_case++) {
            size_t d = degs[d_case];
            shamir_parity_t parity;
            TEST_ASSERT(shamir_parity_init(&parity, parties, n, d) == 0,
                        "parity_init");

            for (m_idx = 0; m_idx < sizeof(ms) / sizeof(ms[0]); m_idx++) {
                size_t m = ms[m_idx];
                int sub_trial;

                if (n == 255U && m > 47U) {
                    continue;
                }

                for (i = 0; i < m; i++) {
                    secret[i] = test_rand_fq_edge(rng);
                }
                for (i = 0; i < 32; i++) {
                    seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
                }
                TEST_ASSERT(shamir_share_gen(share_ptrs, secret, parties,
                                             n, d, m, seed) == 0,
                            "share_gen");

                /* Random subset reconstructions (size d+1 and size d+2).
                 */
                for (sub_trial = 0; sub_trial < 3; sub_trial++) {
                    size_t k = d + 1U +
                               ((sub_trial == 2 && d + 2U <= n) ? 1U : 0U);
                    size_t s;
                    sample_subset(sub_parties, parties, n, k, rng);
                    for (s = 0; s < k; s++) {
                        sub_shares[s] = cshare_ptrs[sub_parties[s] - 1U];
                    }
                    TEST_ASSERT(
                        shamir_reconstruct_subset(recon, sub_parties,
                                                  sub_shares, k, m) == 0,
                        "reconstruct_subset");
                    test_assert_vec_eq(recon, secret, m,
                                       "subset secret match");
                }

                /* Differential consistency check on valid shares. */
                for (b_idx = 0;
                     b_idx < sizeof(backends) / sizeof(backends[0]);
                     b_idx++) {
                    if (!sieve_backend_available(backends[b_idx])) {
                        continue;
                    }
                    sieve_set_backend(backends[b_idx]);
                    TEST_ASSERT(shamir_check_consistent(
                                    &parity, cshare_ptrs, m) == 1,
                                "consistent valid shares");
                    TEST_ASSERT(shamir_reconstruct_checked(
                                    recon, &parity, cshare_ptrs, m) == 0,
                                "reconstruct_checked valid");
                    test_assert_vec_eq(recon, secret, m,
                                       "checked secret match");
                }

                /* Single corrupted share detection (both < d+1 and >=
                 * d+1). */
                if (d + 1U < n) {
                    size_t test_parties[4];
                    size_t tp_cnt = 4;
                    size_t tp;
                    test_parties[0] = 0;
                    test_parties[1] = d;
                    test_parties[2] = d + 1U;
                    test_parties[3] = n - 1U;

                    for (tp = 0; tp < tp_cnt; tp++) {
                        size_t bad_p = test_parties[tp];
                        size_t bad_j = (size_t)(test_rng_next(rng) % m);
                        uint32_t orig = share_ptrs[bad_p][bad_j];
                        uint32_t delta =
                            1U + (test_rand_fq(rng) % (FQ_Q - 1U));
                        share_ptrs[bad_p][bad_j] = fq_add(orig, delta);

                        TEST_ASSERT(shamir_check_consistent_ref(
                                        &parity, cshare_ptrs, m) == 0,
                                    "ref detects 1 corrupted share");
                        for (b_idx = 0; b_idx < sizeof(backends) /
                                                    sizeof(backends[0]);
                             b_idx++) {
                            if (!sieve_backend_available(
                                    backends[b_idx])) {
                                continue;
                            }
                            sieve_set_backend(backends[b_idx]);
                            TEST_ASSERT(shamir_check_consistent(
                                            &parity, cshare_ptrs, m) == 0,
                                        "simd detects 1 corrupted share");
                            TEST_ASSERT(
                                shamir_reconstruct_checked(
                                    recon, &parity, cshare_ptrs, m) == -1,
                                "checked recon rejects corrupted share");
                        }
                        share_ptrs[bad_p][bad_j] = orig;
                    }
                }
            }
            shamir_parity_free(&parity);
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(slab);
}

static void test_rs_decoding(uint64_t *rng)
{
    typedef struct {
        size_t n;
        size_t d;
        size_t e;
        size_t m;
    } rs_case_t;

    static const rs_case_t cases[] = {{5, 1, 1, 1},     {7, 2, 2, 17},
                                      {11, 3, 3, 33},   {15, 4, 5, 64},
                                      {31, 8, 11, 49},  {63, 15, 23, 128},
                                      {127, 31, 47, 64}};

    const size_t max_m = 128;
    uint32_t *slab =
        (uint32_t *)malloc(SHAMIR_MAX_PARTIES * max_m * sizeof(uint32_t));
    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *cshare_ptrs[SHAMIR_MAX_PARTIES];
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t chosen_bad[SHAMIR_MAX_PARTIES];
    uint8_t exp_bad[SHAMIR_MAX_PARTIES];
    uint8_t got_bad[SHAMIR_MAX_PARTIES];
    uint32_t secret[128], recon[128];
    uint8_t seed[32], rs_seed[32];
    size_t c_idx, i;

    TEST_ASSERT(slab != NULL, "alloc rs slab");
    for (i = 0; i < SHAMIR_MAX_PARTIES; i++) {
        share_ptrs[i] = slab + i * max_m;
        cshare_ptrs[i] = share_ptrs[i];
        parties[i] = (uint8_t)(i + 1U);
    }

    for (c_idx = 0; c_idx < sizeof(cases) / sizeof(cases[0]); c_idx++) {
        size_t n = cases[c_idx].n;
        size_t d = cases[c_idx].d;
        size_t e = cases[c_idx].e;
        size_t m = cases[c_idx].m;
        size_t e_counts[4];
        size_t ec_idx;

        e_counts[0] = 0;
        e_counts[1] = 1;
        e_counts[2] = e / 2U;
        e_counts[3] = e;

        for (ec_idx = 0; ec_idx < 4; ec_idx++) {
            size_t e0 = e_counts[ec_idx];
            size_t num_err = 999;
            size_t exp_cnt = 0;

            for (i = 0; i < m; i++) {
                secret[i] = test_rand_fq_edge(rng);
            }
            for (i = 0; i < 32; i++) {
                seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
                rs_seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
            }
            TEST_ASSERT(shamir_share_gen(share_ptrs, secret, parties, n, d,
                                         m, seed) == 0,
                        "rs share_gen");

            sample_subset(chosen_bad, parties, n, e0, rng);
            for (i = 0; i < e0; i++) {
                size_t p_idx = (size_t)(chosen_bad[i] - 1U);
                /* Corrupt just ONE coordinate on odd i, all coords on
                 * even. */
                if ((i & 1U) != 0U) {
                    size_t cj = (size_t)(test_rng_next(rng) % m);
                    uint32_t delta =
                        1U + (test_rand_fq(rng) % (FQ_Q - 1U));
                    share_ptrs[p_idx][cj] =
                        fq_add(share_ptrs[p_idx][cj], delta);
                } else {
                    size_t cj;
                    for (cj = 0; cj < m; cj++) {
                        uint32_t delta =
                            1U + (test_rand_fq(rng) % (FQ_Q - 1U));
                        share_ptrs[p_idx][cj] =
                            fq_add(share_ptrs[p_idx][cj], delta);
                    }
                }
            }

            /* Build expected corrupted list in party-array order. */
            for (i = 0; i < n; i++) {
                size_t k;
                for (k = 0; k < e0; k++) {
                    if (parties[i] == chosen_bad[k]) {
                        exp_bad[exp_cnt++] = parties[i];
                        break;
                    }
                }
            }

            TEST_ASSERT(shamir_reconstruct_rs(recon, got_bad, &num_err,
                                              parties, cshare_ptrs, n, d,
                                              e, m, rs_seed) == 0,
                        "rs decode succeeds up to e errors");
            test_assert_vec_eq(recon, secret, m, "rs secret exact");
            TEST_ASSERT(num_err == exp_cnt, "rs error count exact");
            if (exp_cnt > 0) {
                TEST_ASSERT(memcmp(got_bad, exp_bad, exp_cnt) == 0,
                            "rs identified party IDs exact");
            }
        }

        /* Corrupting e + 2 (> e) parties must be rejected. */
        if (d + e + 2U <= n) {
            size_t bad_cnt = e + 1U;
            size_t num_err = 0;
            for (i = 0; i < 32; i++) {
                seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
                rs_seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
            }
            shamir_share_gen(share_ptrs, secret, parties, n, d, m, seed);
            for (i = 0; i < bad_cnt; i++) {
                share_ptrs[i][0] = fq_add(share_ptrs[i][0], 1U);
            }
            TEST_ASSERT(shamir_reconstruct_rs(recon, got_bad, &num_err,
                                              parties, cshare_ptrs, n, d,
                                              e, m, rs_seed) == -1,
                        "rs rejects > e errors");
        }
    }

    free(slab);
}

static void test_ntt_points_and_consistency(uint64_t *rng)
{
    static const size_t ns[] = {3, 5, 7, 11, 15, 31, 63, 127, 255};
    static const size_t ms[] = {1, 7, 16, 17, 47, 256, 308};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t max_m = 320;
    uint32_t *slab =
        (uint32_t *)malloc(SHAMIR_MAX_PARTIES * max_m * sizeof(uint32_t));
    uint32_t *share_ptrs[SHAMIR_MAX_PARTIES];
    const uint32_t *cshare_ptrs[SHAMIR_MAX_PARTIES];
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t sub_parties[SHAMIR_MAX_PARTIES];
    uint32_t sub_alpha[SHAMIR_MAX_PARTIES];
    const uint32_t *sub_shares[SHAMIR_MAX_PARTIES];
    uint32_t secret[320], recon[320];
    uint8_t seed[32];
    size_t n_idx, m_idx, b_idx, i;

    TEST_ASSERT(slab != NULL, "alloc ntt shamir slab");
    for (i = 0; i < SHAMIR_MAX_PARTIES; i++) {
        share_ptrs[i] = slab + i * max_m;
        cshare_ptrs[i] = share_ptrs[i];
        parties[i] = (uint8_t)(i + 1U);
    }

    for (n_idx = 0; n_idx < sizeof(ns) / sizeof(ns[0]); n_idx++) {
        size_t n = ns[n_idx];
        size_t t = (n - 1U) / 2U;
        size_t degs[2];
        int d_case;

        degs[0] = t;
        degs[1] = 2U * t;

        for (d_case = 0; d_case < 2; d_case++) {
            size_t d = degs[d_case];
            shamir_parity_t parity;
            TEST_ASSERT(shamir_parity_init_ex(&parity, parties, n, d,
                                              SHAMIR_POINTS_NTT) == 0,
                        "parity_init_ex ntt");

            for (m_idx = 0; m_idx < sizeof(ms) / sizeof(ms[0]); m_idx++) {
                size_t m = ms[m_idx];
                size_t k = d + 1U;
                size_t s;

                if (n == 255U && m > 47U) {
                    continue;
                }

                for (i = 0; i < m; i++) {
                    secret[i] = test_rand_fq_edge(rng);
                }
                for (i = 0; i < 32; i++) {
                    seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
                }
                TEST_ASSERT(
                    shamir_share_gen_ex(share_ptrs, secret, parties, n, d,
                                        m, seed, SHAMIR_POINTS_NTT) == 0,
                    "share_gen_ex ntt");

                sample_subset(sub_parties, parties, n, k, rng);
                for (s = 0; s < k; s++) {
                    size_t p_idx = (size_t)(sub_parties[s] - 1U);
                    sub_alpha[s] = parity.alpha[p_idx];
                    sub_shares[s] = cshare_ptrs[p_idx];
                }
                TEST_ASSERT(shamir_reconstruct_subset_points(
                                recon, sub_alpha, sub_shares, k, m) == 0,
                            "reconstruct_subset_points ntt");
                test_assert_vec_eq(recon, secret, m,
                                   "ntt subset secret match");

                TEST_ASSERT(shamir_check_consistent_ref(
                                &parity, cshare_ptrs, m) == 1,
                            "ntt dual-code ref consistent");

                for (b_idx = 0;
                     b_idx < sizeof(backends) / sizeof(backends[0]);
                     b_idx++) {
                    if (!sieve_backend_available(backends[b_idx])) {
                        continue;
                    }
                    sieve_set_backend(backends[b_idx]);
                    TEST_ASSERT(shamir_check_consistent(
                                    &parity, cshare_ptrs, m) == 1,
                                "ntt consistent valid shares");
                    TEST_ASSERT(shamir_reconstruct_checked(
                                    recon, &parity, cshare_ptrs, m) == 0,
                                "ntt reconstruct_checked valid");
                    test_assert_vec_eq(recon, secret, m,
                                       "ntt checked secret match");
                    if (parity.is_full_ntt) {
                        memset(recon, 0, m * sizeof(uint32_t));
                        TEST_ASSERT(
                            shamir_ntt_check_interp(recon, &parity,
                                                    cshare_ptrs, m) == 0,
                            "direct ntt_check_interp valid");
                        test_assert_vec_eq(recon, secret, m,
                                           "direct ntt secret match");
                    }
                }

                if (d + 1U < n) {
                    size_t test_parties[3];
                    size_t tp;
                    test_parties[0] = 0;
                    test_parties[1] = d;
                    test_parties[2] = n - 1U;

                    for (tp = 0; tp < 3; tp++) {
                        size_t bad_p = test_parties[tp];
                        size_t bad_j = (size_t)(test_rng_next(rng) % m);
                        uint32_t orig = share_ptrs[bad_p][bad_j];
                        uint32_t delta =
                            1U + (test_rand_fq(rng) % (FQ_Q - 1U));
                        share_ptrs[bad_p][bad_j] = fq_add(orig, delta);

                        TEST_ASSERT(shamir_check_consistent_ref(
                                        &parity, cshare_ptrs, m) == 0,
                                    "ntt ref detects corrupted share");
                        for (b_idx = 0; b_idx < sizeof(backends) /
                                                    sizeof(backends[0]);
                             b_idx++) {
                            if (!sieve_backend_available(
                                    backends[b_idx])) {
                                continue;
                            }
                            sieve_set_backend(backends[b_idx]);
                            TEST_ASSERT(shamir_check_consistent(
                                            &parity, cshare_ptrs, m) == 0,
                                        "ntt detects corrupted share");
                            TEST_ASSERT(
                                shamir_reconstruct_checked(
                                    recon, &parity, cshare_ptrs, m) == -1,
                                "ntt checked recon rejects corrupt");
                            if (parity.is_full_ntt) {
                                TEST_ASSERT(shamir_ntt_check_interp(
                                                recon, &parity,
                                                cshare_ptrs, m) == -1,
                                            "direct ntt rejects corrupt");
                            }
                        }
                        share_ptrs[bad_p][bad_j] = orig;
                    }
                }
            }
            shamir_parity_free(&parity);
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    free(slab);
}

int main(void)
{
    uint64_t rng = 0xCAFEBABE12345678ULL;

    test_subset_and_consistency(&rng);
    test_ntt_points_and_consistency(&rng);
    test_rs_decoding(&rng);

    printf("test_shamir: PASS\n");
    return 0;
}
