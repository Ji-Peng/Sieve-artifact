/*
 * Step-by-step differential, end-to-end online signing, and
 * fault-injection tests for distributed threshold ML-DSA presignature
 * generation.
 */

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prep/prep.h"
#include "test_util.h"

static int32_t fq_to_centered(uint32_t u)
{
    if (u > (FQ_Q - 1U) / 2U) {
        return (int32_t)u - (int32_t)FQ_Q;
    }
    return (int32_t)u;
}

static uint32_t centered_to_fq(int32_t x)
{
    int64_t r = (int64_t)x % (int64_t)FQ_Q;
    if (r < 0) {
        r += (int64_t)FQ_Q;
    }
    return (uint32_t)r;
}

static void fill_bytes_det(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

typedef struct {
    size_t n;
    size_t t;
    mpc_sim_shared_t *sim;
    mpc_sim_endpoint_t *eps;
    mpc_party_t *parties;
    sieve_dealer_t *dealer;
    sieve_party_key_t *keys;
} prep_test_env_t;

static void prep_env_init(prep_test_env_t *env, size_t n, size_t t,
                          uint64_t *rng)
{
    uint8_t party_ids[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    size_t i;

    memset(env, 0, sizeof(*env));
    env->n = n;
    env->t = t;
    env->eps = (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    env->parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    env->dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*env->dealer));
    env->keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*env->keys));
    TEST_ASSERT(env->eps && env->parties && env->dealer && env->keys,
                "alloc prep_test_env");

    for (i = 0U; i < n; i++) {
        party_ids[i] = (uint8_t)(i + 1U);
    }
    fill_bytes_det(key_seed, sizeof(key_seed), rng);
    fill_bytes_det(share_seed, sizeof(share_seed), rng);

    TEST_ASSERT(sieve_dealer_keygen(env->dealer, env->keys, party_ids, n,
                                    t, key_seed, share_seed) == 0,
                "dealer keygen for prep test");
    TEST_ASSERT(mpc_sim_init(&env->sim, env->eps, n, 8192U, 0) == MPC_OK,
                "mpc_sim_init");

    for (i = 0U; i < n; i++) {
        uint8_t pseed[32];
        fill_bytes_det(pseed, sizeof(pseed), rng);
        TEST_ASSERT(mpc_party_init_bench_seed(
                        &env->parties[i], n, t, i, party_ids,
                        &env->eps[i].transport, pseed) == MPC_OK,
                    "mpc_party_init_bench_seed");
    }
}

static void prep_env_free(prep_test_env_t *env)
{
    size_t i;
    for (i = 0U; i < env->n; i++) {
        mpc_party_free(&env->parties[i]);
        sieve_party_key_free(&env->keys[i]);
    }
    mpc_sim_free(env->sim);
    sieve_dealer_free(env->dealer);
    free(env->eps);
    free(env->parties);
    free(env->dealer);
    free(env->keys);
}

/*
 * Verify Tonelli-Shanks canonical square root, binomial pool sizing, and
 * canonical 256-point negacyclic NTT / INTT ring isomorphism.
 */
static void test_math_primitives(uint64_t *rng)
{
    uint32_t a[MLDSA_N];
    uint32_t b[MLDSA_N];
    uint32_t a_ntt[MLDSA_N];
    uint32_t b_ntt[MLDSA_N];
    uint32_t c_ntt[MLDSA_N];
    uint32_t c_got[MLDSA_N];
    uint32_t c_ref[MLDSA_N];
    size_t i, j;

    /* 1. Canonical square root on squares, 0, and non-squares. */
    {
        int is_sq = 0;
        TEST_ASSERT(sieve_prep_sqrt_canon(0U, &is_sq) == 0U && is_sq == 1,
                    "sqrt(0) == 0");
        /* 5 is a quadratic non-residue mod 8380417. */
        (void)sieve_prep_sqrt_canon(5U, &is_sq);
        TEST_ASSERT(is_sq == 0, "5 is a non-square mod q");

        for (i = 0U; i < 2000U; i++) {
            uint32_t x = test_rand_fq(rng);
            uint32_t sq = fq_mul(x, x);
            uint32_t r = sieve_prep_sqrt_canon(sq, &is_sq);
            uint32_t exp_r = (x <= (FQ_Q - 1U) / 2U) ? x : (FQ_Q - x);
            TEST_ASSERT(is_sq == 1 && r == exp_r,
                        "canonical sqrt recovers min(x, q-x)");
            if (sq != 0U) {
                uint32_t nsq = fq_mul(sq, 5U);
                (void)sieve_prep_sqrt_canon(nsq, &is_sq);
                TEST_ASSERT(is_sq == 0, "5 * x^2 is a non-square");
            }
        }
    }

    /* 2. Canonical 256-point negacyclic NTT / INTT ring isomorphism. */
    for (i = 0U; i < MLDSA_N; i++) {
        a[i] = test_rand_fq(rng);
        b[i] = test_rand_fq(rng);
        c_ref[i] = 0U;
    }
    for (i = 0U; i < MLDSA_N; i++) {
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t prod = fq_mul(a[i], b[j]);
            if (i + j < MLDSA_N) {
                c_ref[i + j] = fq_add(c_ref[i + j], prod);
            } else {
                c_ref[i + j - MLDSA_N] =
                    fq_sub(c_ref[i + j - MLDSA_N], prod);
            }
        }
    }
    sieve_prep_ntt256(a_ntt, a);
    sieve_prep_ntt256(b_ntt, b);
    sieve_prep_invntt256(c_got, a_ntt);
    test_assert_vec_eq(c_got, a, MLDSA_N, "invntt256(ntt256(a)) == a");

    fq_vec_mul(c_ntt, a_ntt, b_ntt, MLDSA_N);
    sieve_prep_invntt256(c_got, c_ntt);
    test_assert_vec_eq(c_got, c_ref, MLDSA_N,
                       "negacyclic NTT pointwise mul matches schoolbook");
}

/*
 * Step 1 test: verify distributed random bits -> y -> w = A * y against
 * plaintext FIPS 204 matrix-vector multiplication and range/uniformity.
 */
static void test_step1_bits_y_w(size_t n, size_t t, uint64_t *rng)
{
    const size_t batch_B = 4U;
    prep_test_env_t env;
    uint32_t *y_sh =
        (uint32_t *)malloc(n * batch_B * SIEVE_Z * sizeof(uint32_t));
    uint32_t *w_sh =
        (uint32_t *)malloc(n * batch_B * SIEVE_W * sizeof(uint32_t));
    uint32_t *y_rec =
        (uint32_t *)malloc(batch_B * SIEVE_Z * sizeof(uint32_t));
    uint32_t *w_rec =
        (uint32_t *)malloc(batch_B * SIEVE_W * sizeof(uint32_t));
    const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t i, m;
    int64_t y_sum = 0;
    size_t pos_cnt = 0U;
    size_t total_y = batch_B * SIEVE_Z;

    TEST_ASSERT(y_sh && w_sh && y_rec && w_rec, "alloc step1 buffers");
    prep_env_init(&env, n, t, rng);

    TEST_ASSERT(sieve_prep_step1_sim(env.sim, env.parties, env.keys, n,
                                     batch_B, y_sh, w_sh) == SIEVE_PREP_OK,
                "sieve_prep_step1_sim succeeds");

    for (i = 0U; i < n; i++) {
        ptrs[i] = y_sh + i * batch_B * SIEVE_Z;
    }
    TEST_ASSERT(shamir_reconstruct_checked(y_rec, &env.keys[0].parity_t,
                                           ptrs, batch_B * SIEVE_Z) == 0,
                "y shares are degree-t consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = w_sh + i * batch_B * SIEVE_W;
    }
    TEST_ASSERT(shamir_reconstruct_checked(w_rec, &env.keys[0].parity_t,
                                           ptrs, batch_B * SIEVE_W) == 0,
                "w shares are degree-t consistent");

    for (m = 0U; m < batch_B; m++) {
        mld_yvec *yv = (mld_yvec *)sieve_alloc_aligned(sizeof(*yv));
        mld_yvec_scratch *ys =
            (mld_yvec_scratch *)sieve_alloc_aligned(sizeof(*ys));
        mld_polyveck *wv =
            (mld_polyveck *)sieve_alloc_aligned(sizeof(*wv));
        unsigned int l, k, j;

        TEST_ASSERT(yv && ys && wv, "alloc plaintext y/w");
        for (l = 0U; l < MLDSA_L; l++) {
            for (j = 0U; j < MLDSA_N; j++) {
                int32_t val =
                    fq_to_centered(y_rec[m * SIEVE_Z + l * MLDSA_N + j]);
                TEST_ASSERT(
                    val >= -(MLDSA_GAMMA1 - 1) && val <= MLDSA_GAMMA1,
                    "y coefficient in [-gamma1 + 1, gamma1]");
                yv->vec.vec[l].coeffs[j] = val;
                y_sum += val;
                if (val > 0) {
                    pos_cnt++;
                }
            }
        }
        mld_polyvecl_ntt(&yv->vec);
        for (k = 0U; k < MLDSA_K; k++) {
            mld_polyvecl_pointwise_acc_montgomery(
                &wv->vec[k], &env.dealer->mat.vec[k], &yv->vec);
            mld_poly_reduce(&wv->vec[k]);
            mld_poly_invntt_tomont(&wv->vec[k]);
            mld_poly_caddq(&wv->vec[k]);
            for (j = 0U; j < MLDSA_N; j++) {
                uint32_t exp_w = centered_to_fq(wv->vec[k].coeffs[j]);
                uint32_t got_w = w_rec[m * SIEVE_W + k * MLDSA_N + j];
                TEST_ASSERT(got_w == exp_w,
                            "reconstructed w matches plaintext A * y");
            }
        }
        free(wv);
        free(ys);
        free(yv);
    }

    /* Uniformity sanity check across batch_B * Z >= 4096 coefficients. */
    {
        double mean = (double)y_sum / (double)total_y;
        TEST_ASSERT(fabs(mean) < (double)MLDSA_GAMMA1 * 0.08,
                    "y empirical mean near 0.5");
        TEST_ASSERT(
            pos_cnt > total_y / 3U && pos_cnt < (2U * total_y) / 3U,
            "y sign balance");
    }

    prep_env_free(&env);
    free(y_sh);
    free(w_sh);
    free(y_rec);
    free(w_rec);
}

/*
 * Step 2 test: verify CommitMask, power tuples, LTBits, G = g^{w1}, [w1],
 * [w0], and base-delta packed [w1] against plaintext FIPS 204
 * mld_decompose.
 */
static void test_step2_decomp(size_t n, size_t t, size_t d_w1,
                              uint64_t *rng)
{
    const size_t batch_B = 2U;
    size_t bw = batch_B * SIEVE_W;
    size_t bz = batch_B * SIEVE_Z;
    size_t bp = batch_B * SIEVE_W1_PACKED_LEN;
    prep_test_env_t env;

    uint32_t *y_sh = (uint32_t *)malloc(n * bz * sizeof(uint32_t));
    uint32_t *w_sh = (uint32_t *)malloc(n * bw * sizeof(uint32_t));
    uint32_t *g_sh = (uint32_t *)malloc(n * bw * sizeof(uint32_t));
    uint32_t *w1_sh = (uint32_t *)malloc(n * bw * sizeof(uint32_t));
    uint32_t *w0_sh = (uint32_t *)malloc(n * bw * sizeof(uint32_t));
    uint32_t *pk_sh = (uint32_t *)malloc(n * bp * sizeof(uint32_t));

    uint32_t *w_rec = (uint32_t *)malloc(bw * sizeof(uint32_t));
    uint32_t *g_rec = (uint32_t *)malloc(bw * sizeof(uint32_t));
    uint32_t *w1_rec = (uint32_t *)malloc(bw * sizeof(uint32_t));
    uint32_t *w0_rec = (uint32_t *)malloc(bw * sizeof(uint32_t));
    uint32_t *pk_rec = (uint32_t *)malloc(bp * sizeof(uint32_t));
    uint32_t *w1_unpacked = (uint32_t *)malloc(bw * sizeof(uint32_t));
    const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    uint32_t g_pow[SIEVE_DELTA];
    uint32_t g_gen = 1U;
    size_t i, v, m;

    TEST_ASSERT(y_sh && w_sh && g_sh && w1_sh && w0_sh && pk_sh && w_rec &&
                    g_rec && w1_rec && w0_rec && pk_rec && w1_unpacked,
                "alloc step2 buffers");
    prep_env_init(&env, n, t, rng);

    /* Compute g_gen = 10^((q - 1) / delta) mod q for plaintext check. */
    {
        uint32_t base = 10U;
        uint32_t exp = (FQ_Q - 1U) / SIEVE_DELTA;
        while (exp > 0U) {
            if ((exp & 1U) != 0U) {
                g_gen = fq_mul(g_gen, base);
            }
            base = fq_mul(base, base);
            exp >>= 1U;
        }
        g_pow[0] = 1U;
        for (i = 1U; i < SIEVE_DELTA; i++) {
            g_pow[i] = fq_mul(g_pow[i - 1U], g_gen);
        }
    }

    TEST_ASSERT(sieve_prep_step2_sim(env.sim, env.parties, env.keys, n,
                                     batch_B, d_w1, y_sh, w_sh, g_sh,
                                     w1_sh, w0_sh, pk_sh) == SIEVE_PREP_OK,
                "sieve_prep_step2_sim succeeds");

    for (i = 0U; i < n; i++) {
        ptrs[i] = w_sh + i * bw;
    }
    TEST_ASSERT(shamir_reconstruct_checked(w_rec, &env.keys[0].parity_t,
                                           ptrs, bw) == 0,
                "step2 w degree-t consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = g_sh + i * bw;
    }
    TEST_ASSERT(shamir_reconstruct_checked(g_rec, &env.keys[0].parity_t,
                                           ptrs, bw) == 0,
                "step2 G degree-t consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = w0_sh + i * bw;
    }
    TEST_ASSERT(shamir_reconstruct_checked(w0_rec, &env.keys[0].parity_t,
                                           ptrs, bw) == 0,
                "step2 w0 degree-t consistent");

    {
        const shamir_parity_t *par_w1 =
            (d_w1 == t) ? &env.keys[0].parity_t : &env.keys[0].parity_2t;
        for (i = 0U; i < n; i++) {
            ptrs[i] = w1_sh + i * bw;
        }
        TEST_ASSERT(
            shamir_reconstruct_checked(w1_rec, par_w1, ptrs, bw) == 0,
            "step2 w1 consistent at d_w1");
        for (i = 0U; i < n; i++) {
            ptrs[i] = pk_sh + i * bp;
        }
        TEST_ASSERT(
            shamir_reconstruct_checked(pk_rec, par_w1, ptrs, bp) == 0,
            "step2 packed w1 consistent at d_w1");
    }

    for (m = 0U; m < batch_B; m++) {
        TEST_ASSERT(unpack_w1(w1_unpacked + m * SIEVE_W,
                              pk_rec + m * SIEVE_W1_PACKED_LEN, SIEVE_W,
                              SIEVE_DELTA) == 0,
                    "unpack_w1 succeeds on reconstructed packed w1");
    }

    for (v = 0U; v < bw; v++) {
        int32_t plain_w0 = 0;
        int32_t plain_w1 = 0;
        mld_decompose(&plain_w0, &plain_w1, (int32_t)w_rec[v]);

        TEST_ASSERT(g_rec[v] == g_pow[(uint32_t)plain_w1],
                    "G == g^{w1} matches mld_decompose");
        if (d_w1 == t) {
            TEST_ASSERT(w1_rec[v] == (uint32_t)plain_w1,
                        "reconstructed [w1] matches mld_decompose");
        }
        TEST_ASSERT(w1_unpacked[v] == (uint32_t)plain_w1,
                    "unpacked online w1 matches mld_decompose");
        TEST_ASSERT(w0_rec[v] == centered_to_fq(plain_w0),
                    "reconstructed [w0] matches mld_decompose");
    }

    prep_env_free(&env);
    free(y_sh);
    free(w_sh);
    free(g_sh);
    free(w1_sh);
    free(w0_sh);
    free(pk_sh);
    free(w_rec);
    free(g_rec);
    free(w1_rec);
    free(w0_rec);
    free(pk_rec);
    free(w1_unpacked);
}

/*
 * Step 3 test: verify Sklansky nonce flags, reused-mask w0 flags,
 * orientations eps_iota, and offsets eps_iota * Vp_iota against plaintext
 * boundary checks across all D = Z + W coefficients.
 */
static void test_step3_flags(size_t n, size_t t, uint64_t *rng)
{
    const size_t batch_B = 4U;
    size_t bz = batch_B * SIEVE_Z;
    size_t bw = batch_B * SIEVE_W;
    size_t bd = batch_B * SIEVE_PREP_D;
    prep_test_env_t env;

    uint32_t *y_sh = (uint32_t *)malloc(n * bz * sizeof(uint32_t));
    uint32_t *w0_sh = (uint32_t *)malloc(n * bw * sizeof(uint32_t));
    uint32_t *f_sh = (uint32_t *)malloc(n * bd * sizeof(uint32_t));
    uint32_t *eps_sh = (uint32_t *)malloc(n * bd * sizeof(uint32_t));
    uint32_t *vp_sh = (uint32_t *)malloc(n * bd * sizeof(uint32_t));

    uint32_t *y_rec = (uint32_t *)malloc(bz * sizeof(uint32_t));
    uint32_t *w0_rec = (uint32_t *)malloc(bw * sizeof(uint32_t));
    uint32_t *f_rec = (uint32_t *)malloc(bd * sizeof(uint32_t));
    uint32_t *eps_rec = (uint32_t *)malloc(bd * sizeof(uint32_t));
    uint32_t *vp_rec = (uint32_t *)malloc(bd * sizeof(uint32_t));
    const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t total_at_risk = 0U;
    size_t i, m, iota;

    TEST_ASSERT(y_sh && w0_sh && f_sh && eps_sh && vp_sh && y_rec &&
                    w0_rec && f_rec && eps_rec && vp_rec,
                "alloc step3 buffers");
    prep_env_init(&env, n, t, rng);

    TEST_ASSERT(sieve_prep_step3_sim(env.sim, env.parties, env.keys, n,
                                     batch_B, y_sh, w0_sh, f_sh, eps_sh,
                                     vp_sh) == SIEVE_PREP_OK,
                "sieve_prep_step3_sim succeeds");

    for (i = 0U; i < n; i++) {
        ptrs[i] = y_sh + i * bz;
    }
    TEST_ASSERT(shamir_reconstruct_checked(y_rec, &env.keys[0].parity_t,
                                           ptrs, bz) == 0,
                "step3 y consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = w0_sh + i * bw;
    }
    TEST_ASSERT(shamir_reconstruct_checked(w0_rec, &env.keys[0].parity_t,
                                           ptrs, bw) == 0,
                "step3 w0 consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = f_sh + i * bd;
    }
    TEST_ASSERT(shamir_reconstruct_checked(f_rec, &env.keys[0].parity_t,
                                           ptrs, bd) == 0,
                "step3 f consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = eps_sh + i * bd;
    }
    TEST_ASSERT(shamir_reconstruct_checked(eps_rec, &env.keys[0].parity_t,
                                           ptrs, bd) == 0,
                "step3 eps consistent");

    for (i = 0U; i < n; i++) {
        ptrs[i] = vp_sh + i * bd;
    }
    TEST_ASSERT(shamir_reconstruct_checked(vp_rec, &env.keys[0].parity_t,
                                           ptrs, bd) == 0,
                "step3 vp consistent");

    for (m = 0U; m < batch_B; m++) {
        for (iota = 0U; iota < SIEVE_PREP_D; iota++) {
            size_t idx = m * SIEVE_PREP_D + iota;
            int32_t val;
            int32_t abs_val;
            int32_t bound;
            uint32_t exp_f;
            uint32_t exp_eps = 0U;

            if (iota < SIEVE_Z) {
                val = fq_to_centered(y_rec[m * SIEVE_Z + iota]);
                bound = MLDSA_GAMMA1 - 2 * MLDSA_BETA;
                abs_val = (val < 0) ? -val : val;
                exp_f = (abs_val >= bound) ? 1U : 0U;
                if (exp_f) {
                    exp_eps = (val > 0) ? 1U : (FQ_Q - 1U);
                }
            } else {
                val =
                    fq_to_centered(w0_rec[m * SIEVE_W + (iota - SIEVE_Z)]);
                bound = MLDSA_GAMMA2 - 2 * MLDSA_BETA;
                abs_val = (val < 0) ? -val : val;
                exp_f = (abs_val >= bound) ? 1U : 0U;
                if (exp_f) {
                    exp_eps = (val > 0) ? (FQ_Q - 1U) : 1U;
                }
            }

            TEST_ASSERT(f_rec[idx] == exp_f,
                        "flag f_iota matches plaintext at-risk predicate");
            TEST_ASSERT(eps_rec[idx] == exp_eps,
                        "orientation eps_iota matches plaintext");
            if (exp_f) {
                uint32_t exp_a = (uint32_t)(abs_val - bound);
                uint32_t got_a = fq_mul(eps_rec[idx], vp_rec[idx]);
                TEST_ASSERT(
                    got_a == exp_a,
                    "eps_iota * Vp_iota matches plaintext offset a");
                total_at_risk++;
            } else {
                TEST_ASSERT(fq_mul(eps_rec[idx], vp_rec[idx]) == 0U,
                            "non-at-risk eps_iota * Vp_iota == 0");
            }
        }
    }
    TEST_ASSERT(total_at_risk > 0U,
                "observed non-zero at-risk hits across 4 attempts");

    prep_env_free(&env);
    free(y_sh);
    free(w0_sh);
    free(f_sh);
    free(eps_sh);
    free(vp_sh);
    free(y_rec);
    free(w0_rec);
    free(f_rec);
    free(eps_rec);
    free(vp_rec);
}

static void fill_ref_slot_row(uint32_t *G_ref, size_t slot_idx,
                              const mld_poly *s_poly,
                              unsigned int coeff_idx, int32_t eps)
{
    unsigned int r;

    for (r = 0U; r <= coeff_idx; r++) {
        int32_t val = eps * s_poly->coeffs[coeff_idx - r];
        G_ref[(size_t)r * SIEVE_SLOTS + slot_idx] = centered_to_fq(val);
    }
    for (r = coeff_idx + 1U; r < MLDSA_N; r++) {
        int32_t val = -eps * s_poly->coeffs[MLDSA_N + coeff_idx - r];
        G_ref[(size_t)r * SIEVE_SLOTS + slot_idx] = centered_to_fq(val);
    }
}

/*
 * Step 4 test: verify rank compaction, overflow bit, Mode V verified slot
 * assembly (a_j and G_j from key shares), degree-(4*beta) slot threshold
 * gates H_j, and exact round counts (29 direct / 34 batched).
 */
static void test_step4_compaction_and_gates(size_t n, size_t t,
                                            sieve_prep_open_mode_t mode,
                                            uint64_t *rng)
{
    const size_t batch_B = 2U;
    size_t bz = batch_B * SIEVE_Z;
    size_t bl = batch_B * SIEVE_SLOTS;
    size_t bg = batch_B * MLDSA_N * SIEVE_SLOTS;
    size_t bh = batch_B * SIEVE_GATE_TABLE_LEN;
    size_t exp_rounds = (mode == SIEVE_PREP_OPEN_DIRECT) ? 29U : 34U;
    prep_test_env_t env;

    uint32_t *y_sh = (uint32_t *)malloc(n * bz * sizeof(uint32_t));
    uint8_t *ov_out = (uint8_t *)malloc(batch_B * sizeof(uint8_t));
    uint32_t *a_sh = (uint32_t *)malloc(n * bl * sizeof(uint32_t));
    uint32_t *G_sh = (uint32_t *)malloc(n * bg * sizeof(uint32_t));
    uint32_t *xi_sh = (uint32_t *)malloc(n * bl * sizeof(uint32_t));
    uint32_t *H_sh = (uint32_t *)malloc(n * bh * sizeof(uint32_t));

    uint32_t *y_rec = (uint32_t *)malloc(bz * sizeof(uint32_t));
    uint32_t *a_rec = (uint32_t *)malloc(bl * sizeof(uint32_t));
    uint32_t *G_rec = (uint32_t *)malloc(bg * sizeof(uint32_t));
    uint32_t *xi_rec = (uint32_t *)malloc(bl * sizeof(uint32_t));
    uint32_t *H_rec = (uint32_t *)malloc(bh * sizeof(uint32_t));
    const uint32_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t i, m, ch;

    TEST_ASSERT(y_sh && ov_out && a_sh && G_sh && xi_sh && H_sh && y_rec &&
                    a_rec && G_rec && xi_rec && H_rec,
                "alloc step4 buffers");
    prep_env_init(&env, n, t, rng);

    for (i = 0U; i < n; i++) {
        mpc_party_reset_stats(&env.parties[i]);
    }
    TEST_ASSERT(sieve_prep_step4_sim(env.sim, env.parties, env.keys, n,
                                     batch_B, mode, y_sh, ov_out, a_sh,
                                     G_sh, xi_sh, H_sh) == SIEVE_PREP_OK,
                "sieve_prep_step4_sim succeeds");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(env.parties[i].rounds_executed == exp_rounds,
                    "exact round schedule (29 direct / 34 batched)");
    }

    for (i = 0U; i < n; i++) {
        ptrs[i] = y_sh + i * bz;
    }
    TEST_ASSERT(shamir_reconstruct_checked(y_rec, &env.keys[0].parity_t,
                                           ptrs, bz) == 0,
                "step4 y degree-t consistent");
    for (i = 0U; i < n; i++) {
        ptrs[i] = a_sh + i * bl;
    }
    TEST_ASSERT(shamir_reconstruct_checked(a_rec, &env.keys[0].parity_t,
                                           ptrs, bl) == 0,
                "step4 a degree-t consistent");
    for (i = 0U; i < n; i++) {
        ptrs[i] = G_sh + i * bg;
    }
    TEST_ASSERT(shamir_reconstruct_checked(G_rec, &env.keys[0].parity_t,
                                           ptrs, bg) == 0,
                "step4 G degree-t consistent");
    for (i = 0U; i < n; i++) {
        ptrs[i] = xi_sh + i * bl;
    }
    TEST_ASSERT(shamir_reconstruct_checked(xi_rec, &env.keys[0].parity_t,
                                           ptrs, bl) == 0,
                "step4 xi degree-t consistent");
    for (i = 0U; i < n; i++) {
        ptrs[i] = H_sh + i * bh;
    }
    TEST_ASSERT(shamir_reconstruct_checked(H_rec, &env.keys[0].parity_t,
                                           ptrs, bh) == 0,
                "step4 H degree-t consistent");

    for (m = 0U; m < batch_B; m++) {
        sieve_dealer_attempt_debug_t dbg;
        uint32_t a_ref[SIEVE_SLOTS];
        uint32_t G_ref[MLDSA_N * SIEVE_SLOTS];
        mld_yvec_scratch *ys =
            (mld_yvec_scratch *)sieve_alloc_aligned(sizeof(*ys));
        size_t slot_cnt = 0U;
        unsigned int l, k, j;

        TEST_ASSERT(ys != NULL, "alloc yvec scratch");
        TEST_ASSERT(ov_out[m] == 0U, "no overflow in step4 batch");

        memset(&dbg, 0, sizeof(dbg));
        memset(a_ref, 0, sizeof(a_ref));
        memset(G_ref, 0, sizeof(G_ref));

        for (l = 0U; l < MLDSA_L; l++) {
            for (j = 0U; j < MLDSA_N; j++) {
                dbg.y.vec.vec[l].coeffs[j] =
                    fq_to_centered(y_rec[m * SIEVE_Z + l * MLDSA_N + j]);
            }
        }
        mld_polyvec_matrix_pointwise_montgomery_yvec(
            &dbg.w, &env.dealer->mat, &dbg.y, ys);
        mld_polyveck_caddq(&dbg.w);
        for (k = 0U; k < MLDSA_K; k++) {
            dbg.w0.vec[k] = dbg.w.vec[k];
            mld_poly_decompose(&dbg.w1.vec[k], &dbg.w0.vec[k]);
        }

        for (l = 0U; l < MLDSA_L; l++) {
            for (j = 0U; j < MLDSA_N; j++) {
                int32_t yv = dbg.y.vec.vec[l].coeffs[j];
                int32_t ay = (yv < 0) ? -yv : yv;
                if (ay >= MLDSA_GAMMA1 - 2 * MLDSA_BETA) {
                    int32_t eps = (yv > 0) ? 1 : -1;
                    TEST_ASSERT(slot_cnt < SIEVE_SLOTS, "slot fits in L");
                    a_ref[slot_cnt] =
                        (uint32_t)(ay - (MLDSA_GAMMA1 - 2 * MLDSA_BETA));
                    fill_ref_slot_row(G_ref, slot_cnt,
                                      &env.dealer->s1_plain.vec[l], j,
                                      eps);
                    slot_cnt++;
                }
            }
        }
        for (k = 0U; k < MLDSA_K; k++) {
            for (j = 0U; j < MLDSA_N; j++) {
                int32_t w0v = dbg.w0.vec[k].coeffs[j];
                int32_t aw0 = (w0v < 0) ? -w0v : w0v;
                if (aw0 >= MLDSA_GAMMA2 - 2 * MLDSA_BETA) {
                    int32_t eps = (w0v > 0) ? -1 : 1;
                    TEST_ASSERT(slot_cnt < SIEVE_SLOTS, "slot fits in L");
                    a_ref[slot_cnt] =
                        (uint32_t)(aw0 - (MLDSA_GAMMA2 - 2 * MLDSA_BETA));
                    fill_ref_slot_row(G_ref, slot_cnt,
                                      &env.dealer->s2_plain.vec[k], j,
                                      eps);
                    slot_cnt++;
                }
            }
        }

        test_assert_vec_eq(a_rec + m * SIEVE_SLOTS, a_ref, SIEVE_SLOTS,
                           "compacted slot offsets a_j match plaintext");
        test_assert_vec_eq(G_rec + m * MLDSA_N * SIEVE_SLOTS, G_ref,
                           MLDSA_N * SIEVE_SLOTS,
                           "compacted slot rows G_j match plaintext");

        /* Evaluate slot threshold gates across 16 random challenges. */
        for (ch = 0U; ch < 16U; ch++) {
            uint8_t ctilde[MLDSA_CTILDEBYTES];
            mld_poly c_poly;
            uint32_t u_open[SIEVE_SLOTS];
            uint32_t horner_sh[SHAMIR_MAX_PARTIES][SIEVE_SLOTS];
            const uint32_t *h_ptrs[SHAMIR_MAX_PARTIES];
            uint32_t horner_rec[SIEVE_SLOTS];
            uint32_t c_sum = 0U;
            int sec_ok = 0;
            size_t sl, r_i;

            fill_bytes_det(ctilde, sizeof(ctilde), rng);
            mld_poly_challenge(&c_poly, ctilde);

            for (sl = 0U; sl < SIEVE_SLOTS; sl++) {
                uint32_t dot = 0U;
                for (r_i = 0U; r_i < MLDSA_N; r_i++) {
                    int32_t cr = c_poly.coeffs[r_i];
                    uint32_t gval =
                        G_rec[(m * MLDSA_N + r_i) * SIEVE_SLOTS + sl];
                    if (cr == 1) {
                        dot = fq_add(dot, gval);
                    } else if (cr == -1) {
                        dot = fq_sub(dot, gval);
                    }
                }
                u_open[sl] =
                    fq_add(fq_add(a_rec[m * SIEVE_SLOTS + sl], dot),
                           xi_rec[m * SIEVE_SLOTS + sl]);
            }

            for (i = 0U; i < n; i++) {
                gate_eval_horner(
                    horner_sh[i],
                    H_sh + (i * batch_B + m) * SIEVE_GATE_TABLE_LEN,
                    u_open, SIEVE_GATE_DEG, SIEVE_SLOTS);
                h_ptrs[i] = horner_sh[i];
            }
            TEST_ASSERT(shamir_reconstruct_checked(
                            horner_rec, &env.keys[0].parity_t, h_ptrs,
                            SIEVE_SLOTS) == 0,
                        "Horner gate evaluation shares consistent");
            for (sl = 0U; sl < SIEVE_SLOTS; sl++) {
                TEST_ASSERT(horner_rec[sl] <= 1U,
                            "slot gate output in {0,1}");
                c_sum = fq_add(c_sum, horner_rec[sl]);
            }

            sieve_dealer_check_rejection_plain(env.dealer, &dbg, &c_poly,
                                               &sec_ok, NULL);
            TEST_ASSERT(
                (c_sum == 0U) == (sec_ok == 1),
                "slot gate C == 0 matches FIPS 204 rejection check");
        }
        free(ys);
    }

    prep_env_free(&env);
    free(y_sh);
    free(ov_out);
    free(a_sh);
    free(G_sh);
    free(xi_sh);
    free(H_sh);
    free(y_rec);
    free(a_rec);
    free(G_rec);
    free(xi_rec);
    free(H_rec);
}

/*
 * Step 5 end-to-end test:
 *   1. Distributively generates batches of B = SIEVE_PREP_DEFAULT_B
 *      presignature bundles for n = 3, 5, 7 (plus n = 5, t = 1, d_w1 =
 * 2*t), verifying release-material consistency ([u_mask]_t, [0]_{2t} == 0)
 *      and 0 empirical overflow rate.
 *   2. Runs unmodified `sieve_online_run_sim` across all generated
 * attempts: verifies C == 0 and online accept/reject match plaintext FIPS
 * 204 checks on reconstructed y, and verifies every accepted signature
 * with both `mld_sign_verify_extmu` and `mld_sign_verify`.
 *   3. Verifies that injected additive multiplication errors in either
 *      Batch 1 or Mode V compaction scalars cause unconditional batch
 * abort before any bundle is output.
 */
static void test_online_signing_for_quorum(size_t n, size_t t, size_t d_w1,
                                           size_t num_batches,
                                           uint64_t *rng)
{
    const size_t batch_B = SIEVE_PREP_DEFAULT_B;
    size_t exp_rounds = (n <= 3U) ? 29U : 34U;
    prep_test_env_t env;
    sim_net_t net;
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sieve_presig_bundle_t *batch_bundles = (sieve_presig_bundle_t *)calloc(
        n * batch_B, sizeof(*batch_bundles));
    sieve_presig_bundle_t *att_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*att_bundles));
    sieve_dealer_attempt_debug_t *dbg =
        (sieve_dealer_attempt_debug_t *)sieve_alloc_aligned(sizeof(*dbg));
    mld_yvec_scratch *ys =
        (mld_yvec_scratch *)sieve_alloc_aligned(sizeof(*ys));
    uint8_t *ov_flags = (uint8_t *)malloc(batch_B * sizeof(uint8_t));
    uint64_t *bids = (uint64_t *)malloc(batch_B * sizeof(uint64_t));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    int outcomes[SHAMIR_MAX_PARTIES];
    uint8_t sid[SIEVE_SID_BYTES];

    size_t total_attempts = 0U;
    size_t total_overflows = 0U;
    size_t accepts = 0U;
    size_t secret_accepts = 0U;
    size_t b_idx, m, i;

    TEST_ASSERT(states && batch_bundles && att_bundles && dbg && ys &&
                    ov_flags && bids && sigs,
                "alloc online prep test");
    prep_env_init(&env, n, t, rng);
    fill_bytes_det(sid, sizeof(sid), rng);

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "init online state");
    }
    TEST_ASSERT(sim_net_init(&net, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "init online sim_net");

    for (b_idx = 0U; b_idx < num_batches; b_idx++) {
        for (m = 0U; m < batch_B; m++) {
            bids[m] = (uint64_t)(b_idx * batch_B + m + 1U);
        }
        for (i = 0U; i < n; i++) {
            /* Alternate r = 1 on batch 0 and default r = 2 on subsequent
             * batches to verify both configurations pass honest signing
             * with identical round counts. */
            size_t vr = (b_idx == 0U && num_batches > 1U)
                            ? 1U
                            : MPC_DEFAULT_VERIFY_REPS;
            TEST_ASSERT(
                mpc_party_set_verify_reps(&env.parties[i], vr) == MPC_OK,
                "set verify_reps on prep party");
            mpc_party_reset_stats(&env.parties[i]);
        }

        TEST_ASSERT(
            sieve_prep_batch_sim(env.sim, env.parties, env.keys, n, sid,
                                 bids, batch_B, d_w1, SIEVE_PREP_OPEN_AUTO,
                                 batch_bundles, ov_flags) == SIEVE_PREP_OK,
            "distributed presignature batch succeeds");
        TEST_ASSERT(env.parties[0].rounds_executed == exp_rounds,
                    "distributed batch round count matches schedule");

        for (m = 0U; m < batch_B; m++) {
            uint32_t y_rec[SIEVE_Z];
            uint32_t u_rec[SIEVE_Z];
            uint32_t z2t_rec[SIEVE_Z];
            const uint32_t *ptrs_y[SHAMIR_MAX_PARTIES];
            const uint32_t *ptrs_u[SHAMIR_MAX_PARTIES];
            const uint32_t *ptrs_z[SHAMIR_MAX_PARTIES];
            uint32_t c_shares[SHAMIR_MAX_PARTIES];
            const uint32_t *c_ptrs[SHAMIR_MAX_PARTIES];
            uint32_t c_recon = 0U;
            uint8_t msg[48];
            uint8_t mu[MLDSA_CRHBYTES];
            int plain_secret_acc = 0;
            int plain_full_acc = 0;
            int rc;
            unsigned int l, k, j;

            total_attempts++;
            if (ov_flags[m] != 0U) {
                total_overflows++;
                continue;
            }

            /* Verify release material & reconstruct y (in test only). */
            for (i = 0U; i < n; i++) {
                const sieve_presig_bundle_t *src =
                    &batch_bundles[i * batch_B + m];
                TEST_ASSERT(src->consumed == 0 && src->d_w1 == d_w1,
                            "bundle ready with expected d_w1");
                att_bundles[i] = *src;
                ptrs_y[i] = src->y_share;
                ptrs_u[i] = src->u_mask_share;
                ptrs_z[i] = src->zero_2t_share;
            }
            TEST_ASSERT(
                shamir_reconstruct_checked(y_rec, &env.keys[0].parity_t,
                                           ptrs_y, SIEVE_Z) == 0,
                "bundle y_share degree-t consistent");
            TEST_ASSERT(
                shamir_reconstruct_checked(u_rec, &env.keys[0].parity_t,
                                           ptrs_u, SIEVE_Z) == 0,
                "bundle u_mask_share degree-t consistent");
            TEST_ASSERT(
                shamir_reconstruct_checked(z2t_rec, &env.keys[0].parity_2t,
                                           ptrs_z, SIEVE_Z) == 0,
                "bundle zero_2t_share degree-2t consistent");
            for (j = 0U; j < SIEVE_Z; j++) {
                TEST_ASSERT(z2t_rec[j] == 0U,
                            "bundle zero_2t_share reconstructs to 0");
            }

            memset(dbg, 0, sizeof(*dbg));
            for (l = 0U; l < MLDSA_L; l++) {
                for (j = 0U; j < MLDSA_N; j++) {
                    dbg->y.vec.vec[l].coeffs[j] =
                        fq_to_centered(y_rec[l * MLDSA_N + j]);
                }
            }
            mld_polyvec_matrix_pointwise_montgomery_yvec(
                &dbg->w, &env.dealer->mat, &dbg->y, ys);
            mld_polyveck_caddq(&dbg->w);
            for (k = 0U; k < MLDSA_K; k++) {
                dbg->w0.vec[k] = dbg->w.vec[k];
                mld_poly_decompose(&dbg->w1.vec[k], &dbg->w0.vec[k]);
            }

            fill_bytes_det(msg, sizeof(msg), rng);
            TEST_ASSERT(sieve_compute_mu(mu, env.keys[0].tr, msg,
                                         sizeof(msg), NULL, 0U) == 0,
                        "sieve_compute_mu");

            rc = sieve_online_run_sim(&net, states, env.keys, att_bundles,
                                      n, sid, bids[m], mu, outcomes, sigs);
            TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                        "online signing on distributed bundle succeeds");

            for (i = 0U; i < n; i++) {
                c_shares[i] = states[i].c_fail_share;
                c_ptrs[i] = &c_shares[i];
            }
            TEST_ASSERT(
                shamir_reconstruct_checked(&c_recon, &env.keys[0].parity_t,
                                           c_ptrs, 1U) == 0,
                "reconstruct online failure count C");

            sieve_dealer_check_rejection_plain(
                env.dealer, dbg, &states[0].c_poly, &plain_secret_acc,
                &plain_full_acc);
            TEST_ASSERT(((c_recon == 0U) ? 1 : 0) == plain_secret_acc,
                        "online C == 0 matches plaintext FIPS 204 check");
            TEST_ASSERT(
                ((rc == SIEVE_SIGN_ACCEPT) ? 1 : 0) == plain_full_acc,
                "online accept/reject matches full plaintext FIPS 204");

            if (c_recon == 0U) {
                secret_accepts++;
            }
            if (rc == SIEVE_SIGN_ACCEPT) {
                accepts++;
                TEST_ASSERT(mld_sign_verify_extmu(sigs, mu, env.keys[0].pk,
                                                  NULL) == 0,
                            "mld_sign_verify_extmu on distributed presig");
                TEST_ASSERT(mld_sign_verify(sigs, msg, sizeof(msg), NULL,
                                            0U, env.keys[0].pk, NULL) == 0,
                            "mld_sign_verify on distributed presig");
                for (i = 1U; i < n; i++) {
                    TEST_ASSERT(
                        memcmp(sigs, sigs + i * (size_t)MLDSA_CRYPTO_BYTES,
                               MLDSA_CRYPTO_BYTES) == 0,
                        "all parties output identical signature");
                }
            }
        }
    }

    printf(
        "  [online n=%zu, t=%zu, d_w1=%zu] attempts=%zu, accepts=%zu "
        "(secret=%zu), overflows=%zu\n",
        n, t, d_w1, total_attempts, accepts, secret_accepts,
        total_overflows);
    TEST_ASSERT(total_overflows == 0U, "overflow rate is 0 in practice");
    TEST_ASSERT(accepts > 0U,
                "at least one signature accepted and verified");

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
    }
    prep_env_free(&env);
    free(sigs);
    free(bids);
    free(ov_flags);
    free(ys);
    free(dbg);
    free(att_bundles);
    free(batch_bundles);
    free(states);
}

typedef struct {
    const sieve_party_key_t *key;
    const uint8_t *sid;
    const uint64_t *bids;
    size_t batch_B;
    sieve_presig_bundle_t *bundles;
} raw_prep_worker_arg_t;

static int raw_prep_worker(mpc_party_t *party, void *varg)
{
    raw_prep_worker_arg_t *a = (raw_prep_worker_arg_t *)varg;
    return (sieve_prep_batch_party(
                party, a->key, a->sid, a->bids, a->batch_B, a->key->t,
                SIEVE_PREP_OPEN_AUTO, a->bundles, NULL) == SIEVE_PREP_OK)
               ? MPC_OK
               : MPC_ABORT;
}

static void test_fault_injection_aborts(size_t n, size_t t, uint64_t *rng)
{
    const size_t batch_B = 2U;
    prep_test_env_t env;
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n * batch_B, sizeof(*bundles));
    uint8_t ov[2];
    uint64_t bids[2] = {101ULL, 102ULL};
    uint8_t sid[SIEVE_SID_BYTES];
    sieve_prep_fault_t fault;
    size_t idx, v_reps;

    TEST_ASSERT(bundles != NULL, "alloc fault test bundles");
    prep_env_init(&env, n, t, rng);
    fill_bytes_det(sid, sizeof(sid), rng);

    for (v_reps = 1U; v_reps <= 2U; v_reps++) {
        uint64_t exp_mask = (1ULL << v_reps) - 1ULL;
        for (idx = 0U; idx < n; idx++) {
            TEST_ASSERT(mpc_party_set_verify_reps(&env.parties[idx],
                                                  v_reps) == MPC_OK,
                        "set verify_reps for fault test");
        }

        /* 1. Wrong-degree Round-1 dealing -> coalesced degree check
         * rejects in every parallel instance. */
        fault.kind = SIEVE_PREP_FAULT_DEAL_DEGREE;
        fault.target_party = 0U;
        fault.gate_index = 17U;
        fault.delta = 5U;
        TEST_ASSERT(sieve_prep_batch_sim_ex(
                        env.sim, env.parties, env.keys, n, sid, bids,
                        batch_B, t, SIEVE_PREP_OPEN_AUTO, bundles, ov,
                        &fault) == SIEVE_PREP_ABORT,
                    "injected Round-1 dealing degree error must abort");
        for (idx = 0U; idx < n; idx++) {
            TEST_ASSERT(
                env.parties[idx].last_degcheck_fail_mask == exp_mask,
                "every parallel degree-check instance rejects bad "
                "dealing");
        }

        /* 2. Additive error in Batch 1 multiplication gate -> Freeze #1
         * rejects in every parallel instance. */
        fault.kind = SIEVE_PREP_FAULT_BATCH1_GATE;
        fault.target_party = 0U;
        fault.gate_index = 12345U;
        fault.delta = 1U;
        TEST_ASSERT(sieve_prep_batch_sim_ex(
                        env.sim, env.parties, env.keys, n, sid, bids,
                        batch_B, t, SIEVE_PREP_OPEN_AUTO, bundles, ov,
                        &fault) == SIEVE_PREP_ABORT,
                    "injected Batch 1 multiplication error must abort");
        for (idx = 0U; idx < n; idx++) {
            TEST_ASSERT(
                env.parties[idx].last_verify_fail_mask == exp_mask,
                "every parallel Freeze #1 instance rejects Batch 1 error");
        }
        for (idx = 0U; idx < n * batch_B; idx++) {
            TEST_ASSERT(bundles[idx].consumed == 1 &&
                            bundles[idx].y_share[0] == 0U,
                        "aborted Batch 1 leaves no usable bundle");
        }

        /* 3. Additive error in Mode V compaction scalar -> Verify #2
         * rejects in every parallel instance. */
        fault.kind = SIEVE_PREP_FAULT_COMPACT_SCALAR;
        fault.target_party = 0U;
        fault.gate_index = 77U;
        fault.delta = 42U;
        TEST_ASSERT(sieve_prep_batch_sim_ex(
                        env.sim, env.parties, env.keys, n, sid, bids,
                        batch_B, t, SIEVE_PREP_OPEN_AUTO, bundles, ov,
                        &fault) == SIEVE_PREP_ABORT,
                    "injected Mode V compaction scalar error must abort");
        for (idx = 0U; idx < n; idx++) {
            TEST_ASSERT(
                env.parties[idx].last_verify_fail_mask == exp_mask,
                "every parallel Verify #2 instance rejects Mode V error");
        }
        for (idx = 0U; idx < n * batch_B; idx++) {
            TEST_ASSERT(bundles[idx].consumed == 1 &&
                            bundles[idx].a_share[0] == 0U,
                        "aborted Verify #2 leaves no usable bundle");
        }
    }

    /* 3. Transport-level corruption of Round 1 admission tag -> aborts. */
    {
        mpc_corrupt_rule_t rule;
        raw_prep_worker_arg_t wargs[SHAMIR_MAX_PARTIES];
        void *wptrs[SHAMIR_MAX_PARTIES];
        memset(&rule, 0, sizeof(rule));
        rule.kind = SIM_CORRUPT_XOR_BYTE;
        rule.round = 0U;
        rule.sender_idx = 0U;
        rule.target_idx = 1;
        rule.index = 8U;
        rule.delta = 0xFFU;

        mpc_sim_reset(env.sim);
        TEST_ASSERT(mpc_sim_add_corrupt(env.sim, &rule) == MPC_OK,
                    "inject R1 tag byte xor");
        for (idx = 0U; idx < n; idx++) {
            wargs[idx].key = &env.keys[idx];
            wargs[idx].sid = sid;
            wargs[idx].bids = bids;
            wargs[idx].batch_B = batch_B;
            wargs[idx].bundles = bundles + idx * batch_B;
            wptrs[idx] = &wargs[idx];
        }
        TEST_ASSERT(mpc_sim_run(env.sim, env.parties, n, raw_prep_worker,
                                wptrs, NULL) == MPC_ABORT,
                    "corrupted R1 admission tag must abort");
        mpc_sim_clear_corrupt(env.sim);
    }

    /* 4. Duplicate bid check -> immediate abort. */
    bids[1] = bids[0];
    TEST_ASSERT(
        sieve_prep_batch_sim(env.sim, env.parties, env.keys, n, sid, bids,
                             batch_B, t, SIEVE_PREP_OPEN_AUTO, bundles,
                             ov) == SIEVE_PREP_ABORT,
        "duplicate attempt bid must abort");

    prep_env_free(&env);
    free(bundles);
}

static void test_multilevel_verifier_opts(uint64_t *rng)
{
    const size_t batch_B = 2U;
    prep_test_env_t env3;
    prep_test_env_t env5;
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(5U * batch_B, sizeof(*bundles));
    sieve_presig_bundle_t *att_bundles =
        (sieve_presig_bundle_t *)calloc(5U, sizeof(*att_bundles));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(5U * sizeof(*states));
    sim_net_t net;
    uint8_t sigs[5U * MLDSA_CRYPTO_BYTES];
    int outcomes[5];
    uint8_t ov[2];
    uint64_t bids[2] = {701ULL, 702ULL};
    uint8_t sid[SIEVE_SID_BYTES];
    sieve_prep_verify_opts_t vopts;
    sieve_prep_fault_t fault;
    size_t i, m;

    TEST_ASSERT(bundles != NULL && att_bundles != NULL && states != NULL,
                "alloc multilevel verifier test buffers");

    /* 1. Block-size selector unit checks. */
    TEST_ASSERT(sieve_prep_choose_verify_kappa(500000U, 0U, 0U) == 1024U,
                "default kappa <= 1024^2 selects 1024");
    TEST_ASSERT(sieve_prep_choose_verify_kappa(3000000U, 0U, 0U) == 2048U,
                "default kappa <= 2048^2 selects 2048");
    TEST_ASSERT(sieve_prep_choose_verify_kappa(9000000U, 0U, 0U) == 4096U,
                "default kappa <= 4096^2 selects 4096");
    TEST_ASSERT(sieve_prep_choose_verify_kappa(25000000U, 0U, 0U) == 4096U,
                "default kappa > 4096^2 stays on coset-NTT 4096");
    TEST_ASSERT(sieve_prep_choose_verify_kappa(8000000U, 0U, 2U) == 256U,
                "two-level selector chooses kappa = 256 for 8M gates");
    TEST_ASSERT(
        sieve_prep_choose_verify_kappa(8000000U, 3U, 0U) == 0U &&
            sieve_prep_choose_verify_kappa(8000000U, 8192U, 0U) == 0U,
        "non-coset-NTT explicit kappa rejected");

    prep_env_init(&env3, 3U, 1U, rng);
    prep_env_init(&env5, 5U, 2U, rng);
    fill_bytes_det(sid, sizeof(sid), rng);

    /* 2. Invalid explicit kappa aborts immediately. */
    vopts.kappa1 = 8192U;
    vopts.kappa2 = 256U;
    vopts.target_levels = 0U;
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env3.sim, env3.parties, env3.keys, 3U, sid, bids, 1U,
                    SIEVE_MODE_ABORT, 1U, SIEVE_PREP_OPEN_DIRECT, &vopts,
                    bundles, ov, NULL) == SIEVE_PREP_ABORT,
                "invalid explicit kappa must abort");

    /* 3. Two-level coset-NTT reduction (kappa = 256, L_red = 2 -> 33
     * direct rounds at n = 3 and 38 batched rounds at n = 5) plus online
     * signing check. */
    vopts.kappa1 = 256U;
    vopts.kappa2 = 256U;
    vopts.target_levels = 0U;
    for (i = 0U; i < 3U; i++) {
        mpc_party_reset_stats(&env3.parties[i]);
    }
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env3.sim, env3.parties, env3.keys, 3U, sid, bids,
                    batch_B, SIEVE_MODE_ABORT, 1U, SIEVE_PREP_OPEN_DIRECT,
                    &vopts, bundles, ov, NULL) == SIEVE_PREP_OK,
                "n=3 two-level coset-NTT batch succeeds");
    TEST_ASSERT(env3.parties[0].rounds_executed == 33U,
                "n=3 two-level coset-NTT executes 33 rounds");

    for (i = 0U; i < 3U; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], 3U) == 0,
                    "init n=3 online state");
    }
    TEST_ASSERT(sim_net_init(&net, 3U, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "init n=3 online sim_net");
    for (m = 0U; m < batch_B; m++) {
        uint8_t msg[32];
        uint8_t mu[MLDSA_CRHBYTES];
        int rc;
        TEST_ASSERT(ov[m] == 0U, "no overflow in n=3 two-level batch");
        for (i = 0U; i < 3U; i++) {
            att_bundles[i] = bundles[i * batch_B + m];
        }
        fill_bytes_det(msg, sizeof(msg), rng);
        TEST_ASSERT(sieve_compute_mu(mu, env3.keys[0].tr, msg, sizeof(msg),
                                     NULL, 0U) == 0,
                    "compute mu for two-level bundle");
        rc = sieve_online_run_sim(&net, states, env3.keys, att_bundles, 3U,
                                  sid, bids[m], mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "online signing on two-level bundle completes");
        if (rc == SIEVE_SIGN_ACCEPT) {
            TEST_ASSERT(mld_sign_verify(sigs, msg, sizeof(msg), NULL, 0U,
                                        env3.keys[0].pk, NULL) == 0,
                        "FIPS 204 verify on two-level presig");
        }
    }
    sim_net_free(&net);
    for (i = 0U; i < 3U; i++) {
        sieve_online_state_free(&states[i]);
    }

    /* Automatic target_levels = 2 on n = 5 (batched openings -> 38
     * rounds).
     */
    vopts.kappa1 = 0U;
    vopts.kappa2 = 0U;
    vopts.target_levels = 2U;
    for (i = 0U; i < 5U; i++) {
        mpc_party_reset_stats(&env5.parties[i]);
    }
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env5.sim, env5.parties, env5.keys, 5U, sid, bids,
                    batch_B, SIEVE_MODE_ABORT, 2U, SIEVE_PREP_OPEN_BATCHED,
                    &vopts, bundles, ov, NULL) == SIEVE_PREP_OK,
                "n=5 target_levels=2 batch succeeds");
    TEST_ASSERT(env5.parties[0].rounds_executed == 38U,
                "n=5 target_levels=2 executes 38 rounds");

    /* 4. Three-level coset-NTT reduction (kappa = 64, L_red = 3 -> 37
     * direct rounds at n = 3). */
    vopts.kappa1 = 64U;
    vopts.kappa2 = 64U;
    vopts.target_levels = 0U;
    for (i = 0U; i < 3U; i++) {
        mpc_party_reset_stats(&env3.parties[i]);
    }
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env3.sim, env3.parties, env3.keys, 3U, sid, bids, 1U,
                    SIEVE_MODE_ABORT, 1U, SIEVE_PREP_OPEN_DIRECT, &vopts,
                    bundles, ov, NULL) == SIEVE_PREP_OK,
                "n=3 three-level coset-NTT batch succeeds");
    TEST_ASSERT(env3.parties[0].rounds_executed == 37U,
                "n=3 three-level coset-NTT executes 37 rounds");

    /* 5. Fault injection under two-level reduction rejects in every
     * parallel instance. */
    vopts.kappa1 = 256U;
    vopts.kappa2 = 256U;
    vopts.target_levels = 0U;
    memset(&fault, 0, sizeof(fault));
    fault.kind = SIEVE_PREP_FAULT_BATCH1_GATE;
    fault.target_party = 0U;
    fault.gate_index = 4321U;
    fault.delta = 7U;
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env3.sim, env3.parties, env3.keys, 3U, sid, bids, 1U,
                    SIEVE_MODE_ABORT, 1U, SIEVE_PREP_OPEN_DIRECT, &vopts,
                    bundles, ov, &fault) == SIEVE_PREP_ABORT,
                "two-level verifier rejects Batch 1 gate fault");
    for (i = 0U; i < 3U; i++) {
        TEST_ASSERT(env3.parties[i].last_verify_fail_mask == 0x3ULL,
                    "both reps reject Batch 1 fault at L_red = 2");
    }

    fault.kind = SIEVE_PREP_FAULT_COMPACT_SCALAR;
    fault.gate_index = 19U;
    fault.delta = 13U;
    TEST_ASSERT(sieve_prep_batch_sim_opts(
                    env3.sim, env3.parties, env3.keys, 3U, sid, bids, 1U,
                    SIEVE_MODE_ABORT, 1U, SIEVE_PREP_OPEN_DIRECT, &vopts,
                    bundles, ov, &fault) == SIEVE_PREP_ABORT,
                "two-level verifier rejects Mode V compaction fault");
    for (i = 0U; i < 3U; i++) {
        TEST_ASSERT(env3.parties[i].last_verify_fail_mask == 0x3ULL,
                    "both reps reject Mode V fault at L_red = 2");
    }

    prep_env_free(&env5);
    prep_env_free(&env3);
    free(states);
    free(att_bundles);
    free(bundles);
}

typedef struct {
    mpc_transport_t *inner;
    uint64_t h1;
    uint64_t h2;
    uint64_t frames;
    mpc_transport_t transport;
} prep_wire_tap_t;

static void prep_tap_mix_u64(prep_wire_tap_t *t, uint64_t v)
{
    t->h1 ^= v;
    t->h1 *= 1099511628211ULL;
    t->h2 += v ^ (t->h1 >> 29U);
    t->h2 *= 0x9E3779B97F4A7C15ULL;
}

static void prep_tap_mix_bytes(prep_wire_tap_t *t, const uint8_t *buf,
                               size_t len)
{
    size_t i;
    prep_tap_mix_u64(t, (uint64_t)len);
    for (i = 0U; i < len; i++) {
        t->h1 ^= (uint64_t)buf[i];
        t->h1 *= 1099511628211ULL;
        t->h2 = ((t->h2 << 7U) | (t->h2 >> 57U)) ^
                ((uint64_t)buf[i] * 0xBF58476D1CE4E5B9ULL);
    }
}

static int prep_tap_exchange(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out)
{
    prep_wire_tap_t *t = (prep_wire_tap_t *)impl;
    size_t p;
    int rc;

    for (p = 0U; p < n; p++) {
        if (p != self_idx && (send_mask == NULL || send_mask[p] != 0U)) {
            prep_tap_mix_u64(t, 0x53454E44ULL);
            prep_tap_mix_u64(t, (uint64_t)round_idx);
            prep_tap_mix_u64(t, (uint64_t)p);
            prep_tap_mix_bytes(t, send_bufs[p], send_lens[p]);
            t->frames++;
        }
    }
    rc = t->inner->exchange(t->inner->impl, round_idx, self_idx, n,
                            send_mask, send_bufs, send_lens, recv_mask,
                            recv_bufs_out, recv_lens_out, bytes_sent_out,
                            bytes_recv_out);
    if (rc == 0) {
        for (p = 0U; p < n; p++) {
            if (p != self_idx &&
                (recv_mask == NULL || recv_mask[p] != 0U)) {
                prep_tap_mix_u64(t, 0x52454356ULL);
                prep_tap_mix_u64(t, (uint64_t)round_idx);
                prep_tap_mix_u64(t, (uint64_t)p);
                prep_tap_mix_bytes(t, recv_bufs_out[p], recv_lens_out[p]);
                t->frames++;
            }
        }
    }
    return rc;
}

static void run_prep_diff_case(size_t n, size_t t, size_t batch_B,
                               int open_mode,
                               const sieve_prep_verify_opts_t *vopts,
                               const sieve_prep_fault_t *fault,
                               uint64_t *rng)
{
    uint64_t rng_leg = *rng;
    uint64_t rng_opt = *rng;
    prep_test_env_t env_leg, env_opt;
    prep_wire_tap_t taps_leg[SHAMIR_MAX_PARTIES];
    prep_wire_tap_t taps_opt[SHAMIR_MAX_PARTIES];
    uint8_t sid[SIEVE_SID_BYTES];
    uint64_t bids[8];
    sieve_presig_bundle_t *bundles_leg =
        (sieve_presig_bundle_t *)sieve_alloc_aligned(
            n * batch_B * sizeof(sieve_presig_bundle_t));
    sieve_presig_bundle_t *bundles_opt =
        (sieve_presig_bundle_t *)sieve_alloc_aligned(
            n * batch_B * sizeof(sieve_presig_bundle_t));
    uint8_t ov_leg[8] = {0};
    uint8_t ov_opt[8] = {0};
    int rc_leg, rc_opt;
    size_t i, r;

    TEST_ASSERT(bundles_leg && bundles_opt && batch_B <= 8U,
                "alloc diff bundles");
    memset(bundles_leg, 0, n * batch_B * sizeof(sieve_presig_bundle_t));
    memset(bundles_opt, 0, n * batch_B * sizeof(sieve_presig_bundle_t));

    prep_env_init(&env_leg, n, t, &rng_leg);
    prep_env_init(&env_opt, n, t, &rng_opt);
    *rng = rng_opt;

    fill_bytes_det(sid, sizeof(sid), rng);
    for (i = 0U; i < batch_B; i++) {
        bids[i] = test_rng_next(rng);
    }

    for (i = 0U; i < n; i++) {
        taps_leg[i].inner = env_leg.parties[i].transport;
        taps_leg[i].h1 = 14695981039346656037ULL;
        taps_leg[i].h2 = 0x6A09E667F3BCC908ULL;
        taps_leg[i].frames = 0ULL;
        taps_leg[i].transport.impl = &taps_leg[i];
        taps_leg[i].transport.exchange = prep_tap_exchange;
        env_leg.parties[i].transport = &taps_leg[i].transport;

        taps_opt[i].inner = env_opt.parties[i].transport;
        taps_opt[i].h1 = 14695981039346656037ULL;
        taps_opt[i].h2 = 0x6A09E667F3BCC908ULL;
        taps_opt[i].frames = 0ULL;
        taps_opt[i].transport.impl = &taps_opt[i];
        taps_opt[i].transport.exchange = prep_tap_exchange;
        env_opt.parties[i].transport = &taps_opt[i].transport;
    }

    mpc_set_verify_legacy(1);
    rc_leg = sieve_prep_batch_sim_opts(
        env_leg.sim, env_leg.parties, env_leg.keys, n, sid, bids, batch_B,
        SIEVE_MODE_ABORT, t, open_mode, vopts, bundles_leg, ov_leg, fault);

    mpc_set_verify_legacy(0);
    rc_opt = sieve_prep_batch_sim_opts(
        env_opt.sim, env_opt.parties, env_opt.keys, n, sid, bids, batch_B,
        SIEVE_MODE_ABORT, t, open_mode, vopts, bundles_opt, ov_opt, fault);

    TEST_ASSERT(rc_leg == rc_opt,
                "prep legacy vs opt return code matches");
    TEST_ASSERT(
        rc_opt == ((fault == NULL) ? SIEVE_PREP_OK : SIEVE_PREP_ABORT),
        "prep differential expected accept/reject");

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(env_leg.parties[i].rounds_executed ==
                        env_opt.parties[i].rounds_executed,
                    "prep legacy vs opt round count matches");
        TEST_ASSERT(env_leg.parties[i].total_bytes_sent ==
                        env_opt.parties[i].total_bytes_sent,
                    "prep legacy vs opt total_bytes_sent matches");
        TEST_ASSERT(env_leg.parties[i].total_bytes_recv ==
                        env_opt.parties[i].total_bytes_recv,
                    "prep legacy vs opt total_bytes_recv matches");
        for (r = 0U; r < env_opt.parties[i].rounds_executed; r++) {
            TEST_ASSERT(env_leg.parties[i].round_bytes_sent[r] ==
                            env_opt.parties[i].round_bytes_sent[r],
                        "prep legacy vs opt per-round bytes match");
        }
        TEST_ASSERT(env_leg.parties[i].last_verify_fail_mask ==
                        env_opt.parties[i].last_verify_fail_mask,
                    "prep legacy vs opt verify fail mask matches");
        TEST_ASSERT(taps_leg[i].frames == taps_opt[i].frames &&
                        taps_leg[i].h1 == taps_opt[i].h1 &&
                        taps_leg[i].h2 == taps_opt[i].h2,
                    "prep legacy vs opt wire transcript is bit-identical");
        TEST_ASSERT(
            memcmp(&env_leg.parties[i].rng, &env_opt.parties[i].rng,
                   sizeof(mpc_rng_t)) == 0,
            "prep legacy vs opt party RNG state matches");
    }

    if (fault == NULL) {
        TEST_ASSERT(memcmp(ov_leg, ov_opt, batch_B) == 0,
                    "prep legacy vs opt overflow flags match");
        TEST_ASSERT(
            memcmp(bundles_leg, bundles_opt,
                   n * batch_B * sizeof(sieve_presig_bundle_t)) == 0,
            "prep legacy vs opt presignature bundles are bit-identical");
    }

    prep_env_free(&env_leg);
    prep_env_free(&env_opt);
    free(bundles_leg);
    free(bundles_opt);
}

static void test_verify_differential_vs_legacy(uint64_t *rng)
{
    sieve_prep_verify_opts_t vopts_l2;
    sieve_prep_fault_t fault;

    memset(&vopts_l2, 0, sizeof(vopts_l2));
    vopts_l2.kappa1 = 256U;
    vopts_l2.kappa2 = 256U;
    vopts_l2.target_levels = 2U;

    /* Honest random batches: n = 3 and n = 7, both L_red = 1 and L_red
     * = 2.
     */
    run_prep_diff_case(3U, 1U, 2U, SIEVE_PREP_OPEN_DIRECT, NULL, NULL,
                       rng);
    run_prep_diff_case(3U, 1U, 2U, SIEVE_PREP_OPEN_DIRECT, &vopts_l2, NULL,
                       rng);
    run_prep_diff_case(7U, 3U, 2U, SIEVE_PREP_OPEN_BATCHED, NULL, NULL,
                       rng);
    run_prep_diff_case(7U, 3U, 2U, SIEVE_PREP_OPEN_BATCHED, &vopts_l2,
                       NULL, rng);

    /* Corrupted Batch 1 and Mode V transcripts: identical abort & wire. */
    memset(&fault, 0, sizeof(fault));
    fault.kind = SIEVE_PREP_FAULT_BATCH1_GATE;
    fault.target_party = 0U;
    fault.gate_index = 9876U;
    fault.delta = 5U;
    run_prep_diff_case(3U, 1U, 1U, SIEVE_PREP_OPEN_DIRECT, NULL, &fault,
                       rng);
    run_prep_diff_case(7U, 3U, 1U, SIEVE_PREP_OPEN_BATCHED, &vopts_l2,
                       &fault, rng);

    fault.kind = SIEVE_PREP_FAULT_COMPACT_SCALAR;
    fault.gate_index = 17U;
    fault.delta = 11U;
    run_prep_diff_case(3U, 1U, 1U, SIEVE_PREP_OPEN_DIRECT, &vopts_l2,
                       &fault, rng);
}

int main(void)
{
    uint64_t rng =
        0x51E7E99000000000ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf("test_prep_%d (backend=%s):\n", MLD_CONFIG_PARAMETER_SET,
           sieve_backend_name(sieve_get_backend()));

    test_math_primitives(&rng);
    test_step1_bits_y_w(3U, 1U, &rng);
    test_step1_bits_y_w(5U, 1U, &rng);
    test_step1_bits_y_w(5U, 2U, &rng);
    test_step1_bits_y_w(7U, 3U, &rng);
    printf("  Step 1 (bits, y, w = A*y): PASS\n");

    test_step2_decomp(3U, 1U, 1U, &rng);
    test_step2_decomp(5U, 1U, 2U, &rng);
    test_step2_decomp(7U, 3U, 3U, &rng);
    printf("  Step 2 (CommitMask, LTBits, G, w1, w0, packed w1): PASS\n");

    test_step3_flags(3U, 1U, &rng);
    test_step3_flags(5U, 2U, &rng);
    test_step3_flags(7U, 3U, &rng);
    printf("  Step 3 (Sklansky y-flags, w0-flags, eps, Vp): PASS\n");

    test_step4_compaction_and_gates(3U, 1U, SIEVE_PREP_OPEN_DIRECT, &rng);
    test_step4_compaction_and_gates(5U, 1U, SIEVE_PREP_OPEN_DIRECT, &rng);
    test_step4_compaction_and_gates(5U, 2U, SIEVE_PREP_OPEN_BATCHED, &rng);
    test_step4_compaction_and_gates(7U, 3U, SIEVE_PREP_OPEN_BATCHED, &rng);
    printf(
        "  Step 4 (compaction, slot rows, gates, 29/34 rounds): PASS\n");

    /* Step 5: end-to-end distributed batches + unmodified online signing
     * for n = 3, 5, 7 (plus n = 5, t = 1 with d_w1 = 2*t) and fault tests.
     */
    test_online_signing_for_quorum(3U, 1U, 1U, 3U, &rng);
    test_online_signing_for_quorum(5U, 2U, 2U, 3U, &rng);
    test_online_signing_for_quorum(7U, 3U, 3U, 3U, &rng);
    test_online_signing_for_quorum(5U, 1U, 2U, 2U, &rng);
    test_fault_injection_aborts(3U, 1U, &rng);
    test_fault_injection_aborts(5U, 2U, &rng);
    test_fault_injection_aborts(7U, 3U, &rng);
    test_multilevel_verifier_opts(&rng);
    test_verify_differential_vs_legacy(&rng);
    printf(
        "  Step 5 (bundles, online verify, 0 overflow, fault abort, "
        "L_red=2/3, legacy diff): PASS\n");

    printf("test_prep_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
