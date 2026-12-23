/*
 * Simulator and multi-process TCP tests for dealer-free distributed key
 * generation and exact key import across ML-DSA-44, ML-DSA-65, and
 * ML-DSA-87:
 *   1. Full pipeline (keygen -> prep -> sign) verified by mldsa-native.
 *   2. Reconstructed (s1, s2) uniformity chi-square sanity on [-eta, eta].
 *   3. Exact import of mldsa-native keys (identical pk bytes + signing).
 *   4. Abort tests on out-of-range shares, wrong-degree shares, mismatched
 *      public keys, inconsistent seeds, and multiplication faults.
 *   5. Real multi-process TCP tests for keygen, import, full signing
 *      pipeline, and malicious import aborts at n = 3, 5, 7.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "net/net.h"
#include "prep/prep.h"
#include "test_util.h"

static int32_t fq_to_centered_kg(uint32_t u)
{
    if (u > (FQ_Q - 1U) / 2U) {
        return (int32_t)u - (int32_t)FQ_Q;
    }
    return (int32_t)u;
}

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

typedef struct {
    size_t n;
    size_t t;
    uint8_t party_ids[SHAMIR_MAX_PARTIES];
    mpc_sim_shared_t *sim;
    mpc_sim_endpoint_t *eps;
    mpc_party_t *parties;
} kg_sim_env_t;

static void kg_sim_env_init(kg_sim_env_t *env, size_t n, size_t t,
                            uint64_t *rng)
{
    size_t i;

    memset(env, 0, sizeof(*env));
    env->n = n;
    env->t = t;
    env->eps = (mpc_sim_endpoint_t *)calloc(n, sizeof(mpc_sim_endpoint_t));
    env->parties = (mpc_party_t *)calloc(n, sizeof(mpc_party_t));
    TEST_ASSERT(env->eps != NULL && env->parties != NULL,
                "alloc kg_sim_env");

    for (i = 0U; i < n; i++) {
        env->party_ids[i] = (uint8_t)(i + 1U);
    }
    TEST_ASSERT(mpc_sim_init(&env->sim, env->eps, n, 16384U, 0) == MPC_OK,
                "mpc_sim_init");

    for (i = 0U; i < n; i++) {
        uint8_t pseed[32];
        fill_det_bytes(pseed, sizeof(pseed), rng);
        TEST_ASSERT(mpc_party_init_bench_seed(
                        &env->parties[i], n, t, i, env->party_ids,
                        &env->eps[i].transport, pseed) == MPC_OK,
                    "mpc_party_init_bench_seed");
    }
}

static void kg_sim_env_free(kg_sim_env_t *env)
{
    size_t i;
    for (i = 0U; i < env->n; i++) {
        mpc_party_free(&env->parties[i]);
    }
    mpc_sim_free(env->sim);
    free(env->eps);
    free(env->parties);
}

/*
 * Reconstruct s1 and s2 from party shares, check degree-t consistency and
 * range [-eta, eta], and verify that pk == (rho, Power2Round(A*s1 +
 * s2).t1) and tr == SHAKE256(pk).
 */
static void verify_reconstructed_key(const sieve_party_key_t *keys,
                                     size_t n, int32_t *s1_out,
                                     int32_t *s2_out)
{
    const uint32_t *ptrs[SHAMIR_MAX_PARTIES] = {NULL};
    uint32_t s1_rec[SIEVE_Z];
    uint32_t s2_rec[SIEVE_W];
    uint8_t pk_chk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t tr_chk[MLDSA_TRBYTES];
    mld_polyvecl s1_hat;
    mld_polymat mat;
    size_t i;
    unsigned int l, k, j;

    for (i = 0U; i < n; i++) {
        ptrs[i] = keys[i].s1_share;
    }
    TEST_ASSERT(shamir_reconstruct_checked(s1_rec, &keys[0].parity_t, ptrs,
                                           SIEVE_Z) == 0,
                "s1 shares consistent at degree t");

    for (i = 0U; i < n; i++) {
        ptrs[i] = keys[i].s2_share;
    }
    TEST_ASSERT(shamir_reconstruct_checked(s2_rec, &keys[0].parity_t, ptrs,
                                           SIEVE_W) == 0,
                "s2 shares consistent at degree t");

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t idx = (size_t)l * MLDSA_N + j;
            int32_t c = fq_to_centered_kg(s1_rec[idx]);
            TEST_ASSERT(
                c >= -(int32_t)MLDSA_ETA && c <= (int32_t)MLDSA_ETA,
                "s1 coeff in [-eta, eta]");
            s1_hat.vec[l].coeffs[j] = c;
            if (s1_out != NULL) {
                s1_out[idx] = c;
            }
        }
    }
    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            size_t idx = (size_t)k * MLDSA_N + j;
            int32_t c = fq_to_centered_kg(s2_rec[idx]);
            TEST_ASSERT(
                c >= -(int32_t)MLDSA_ETA && c <= (int32_t)MLDSA_ETA,
                "s2 coeff in [-eta, eta]");
            if (s2_out != NULL) {
                s2_out[idx] = c;
            }
        }
    }

    memcpy(pk_chk, keys[0].pk, MLDSA_SEEDBYTES);
    mld_polyvec_matrix_expand(&mat, keys[0].pk);
    mld_polyvecl_ntt(&s1_hat);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_poly t_row;
        mld_poly t1k;
        mld_polyvecl_pointwise_acc_montgomery(&t_row, &mat.vec[k],
                                              &s1_hat);
        mld_poly_reduce(&t_row);
        mld_poly_invntt_tomont(&t_row);
        for (j = 0U; j < MLDSA_N; j++) {
            t_row.coeffs[j] +=
                fq_to_centered_kg(s2_rec[(size_t)k * MLDSA_N + j]);
        }
        mld_poly_reduce(&t_row);
        mld_poly_caddq(&t_row);
        mld_poly_power2round(&t1k, &t_row, &t_row);
        mld_polyt1_pack(pk_chk + MLDSA_PK_T1_OFFSET +
                            (size_t)k * MLDSA_POLYT1_PACKEDBYTES,
                        &t1k);
    }

    TEST_ASSERT(
        memcmp(pk_chk, keys[0].pk, MLDSA_CRYPTO_PUBLICKEYBYTES) == 0,
        "reconstructed pk matches FIPS 204 packing");
    mld_shake256(tr_chk, MLDSA_TRBYTES, keys[0].pk,
                 MLDSA_CRYPTO_PUBLICKEYBYTES);
    TEST_ASSERT(memcmp(tr_chk, keys[0].tr, MLDSA_TRBYTES) == 0,
                "tr == SHAKE256(pk)");
}

/*
 * Run distributed preprocessing + 3-round online signing on `keys[0..n-1]`
 * until `target_sigs` valid signatures are produced, verifying each with
 * `mld_sign_verify` against `verify_pk`.
 */
static void verify_pipeline_signing_sim(
    kg_sim_env_t *env, const sieve_party_key_t *keys,
    const uint8_t verify_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    size_t target_sigs, uint64_t *rng)
{
    size_t n = env->n;
    size_t t = env->t;
    size_t batch_B = SIEVE_PREP_DEFAULT_B;
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n * batch_B, sizeof(*bundles));
    sieve_presig_bundle_t *cur =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*cur));
    uint8_t *ov = (uint8_t *)calloc(batch_B, sizeof(uint8_t));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    uint8_t *sigs = (uint8_t *)malloc(n * MLDSA_CRYPTO_BYTES);
    int outcomes[SHAMIR_MAX_PARTIES];
    sim_net_t onet;
    uint8_t sid[SIEVE_SID_BYTES];
    uint64_t bids[32];
    uint64_t next_bid = 1ULL;
    uint64_t pid = 1ULL;
    size_t accepted = 0U;
    size_t safety = 0U;
    size_t i, m;

    TEST_ASSERT(bundles && cur && ov && states && sigs,
                "alloc pipeline buffers");
    memset(states, 0, n * sizeof(*states));
    TEST_ASSERT(sim_net_init(&onet, n, SIEVE_R1_MSG_BYTES + 64U,
                             SIEVE_R2_MSG_BYTES + 64U,
                             SIEVE_R3_MSG_BYTES + 64U) == 0,
                "sim_net_init");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "sieve_online_state_init");
    }

    fill_det_bytes(sid, sizeof(sid), rng);

    while (accepted < target_sigs) {
        TEST_ASSERT(safety++ < 32U, "pipeline signing converged");
        for (m = 0U; m < batch_B; m++) {
            bids[m] = next_bid++;
        }
        TEST_ASSERT(
            sieve_prep_batch_sim(env->sim, env->parties, keys, n, sid,
                                 bids, batch_B, t, SIEVE_PREP_OPEN_AUTO,
                                 bundles, ov) == SIEVE_PREP_OK,
            "sieve_prep_batch_sim on generated/imported key");

        for (m = 0U; m < batch_B && accepted < target_sigs; m++) {
            uint8_t msg[48];
            uint8_t mu[MLDSA_CRHBYTES];
            int rc;

            if (ov[m] != 0U) {
                continue;
            }
            fill_det_bytes(msg, sizeof(msg), rng);
            TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                         NULL, 0U) == 0,
                        "sieve_compute_mu");

            for (i = 0U; i < n; i++) {
                cur[i] = bundles[i * batch_B + m];
            }
            rc = sieve_online_run_sim(&onet, states, keys, cur, n, sid,
                                      pid++, mu, outcomes, sigs);
            TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                        "online run did not abort");
            if (rc == SIEVE_SIGN_ACCEPT) {
                TEST_ASSERT(mld_sign_verify(sigs, msg, sizeof(msg), NULL,
                                            0U, verify_pk, NULL) == 0,
                            "mld_sign_verify accepted signature");
                for (i = 1U; i < n; i++) {
                    TEST_ASSERT(
                        memcmp(sigs + i * MLDSA_CRYPTO_BYTES, sigs,
                               MLDSA_CRYPTO_BYTES) == 0,
                        "all parties produced identical signature");
                }
                accepted++;
            }
        }
    }

    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
    }
    sim_net_free(&onet);
    free(sigs);
    free(states);
    free(ov);
    free(cur);
    free(bundles);
}

/*
 * Test 1: Simulator keygen -> prep -> sign for a given (n, t).
 */
static void test_sim_keygen_pipeline(size_t n, size_t t, uint64_t *rng)
{
    kg_sim_env_t env;
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    size_t i, v_reps;

    TEST_ASSERT(keys != NULL, "alloc keys");
    memset(keys, 0, n * sizeof(*keys));
    kg_sim_env_init(&env, n, t, rng);

    for (v_reps = 1U; v_reps <= 2U; v_reps++) {
        fill_det_bytes(sid, sizeof(sid), rng);
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(mpc_party_set_verify_reps(&env.parties[i],
                                                  v_reps) == MPC_OK,
                        "set verify_reps on keygen party");
            mpc_party_reset_stats(&env.parties[i]);
        }
        TEST_ASSERT(sieve_keygen_sim(env.sim, env.parties, n, sid, keys,
                                     packed_t0) == SIEVE_PREP_OK,
                    "sieve_keygen_sim succeeded");

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(env.parties[i].rounds_executed == 15U,
                        "keygen executes exact 15 rounds");
            TEST_ASSERT(env.parties[i].last_verify_fail_mask == 0ULL &&
                            env.parties[i].last_degcheck_fail_mask == 0ULL,
                        "honest keygen has zero fail masks");
        }

        verify_reconstructed_key(keys, n, NULL, NULL);
        if (v_reps == 2U) {
            verify_pipeline_signing_sim(&env, keys, keys[0].pk, 2U, rng);
        }

        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
    }
    free(keys);
    kg_sim_env_free(&env);
}

/*
 * Test 2: Chi-square uniformity sanity check on reconstructed (s1, s2)
 * across multiple generated keys on [-eta, eta].
 */
static void test_sim_keygen_distribution(uint64_t *rng)
{
    const size_t num_keys = 8U;
    const size_t n = 3U;
    const size_t t = 1U;
    const size_t num_bins = 2U * MLDSA_ETA + 1U;
    size_t counts[9] = {0};
    size_t rho_ones = 0U;
    kg_sim_env_t env;
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    int32_t s1_rec[SIEVE_Z];
    int32_t s2_rec[SIEVE_W];
    double expected, chi_sq = 0.0, max_chi;
    size_t k_idx, idx, b;

    TEST_ASSERT(keys != NULL, "alloc keys for chi-square");
    memset(keys, 0, n * sizeof(*keys));
    kg_sim_env_init(&env, n, t, rng);

    for (k_idx = 0U; k_idx < num_keys; k_idx++) {
        uint8_t sid[SIEVE_SID_BYTES];
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_keygen_sim(env.sim, env.parties, n, sid, keys,
                                     NULL) == SIEVE_PREP_OK,
                    "keygen for distribution test");
        verify_reconstructed_key(keys, n, s1_rec, s2_rec);

        for (idx = 0U; idx < SIEVE_Z; idx++) {
            counts[(size_t)(s1_rec[idx] + (int32_t)MLDSA_ETA)]++;
        }
        for (idx = 0U; idx < SIEVE_W; idx++) {
            counts[(size_t)(s2_rec[idx] + (int32_t)MLDSA_ETA)]++;
        }
        for (idx = 0U; idx < MLDSA_SEEDBYTES; idx++) {
            uint8_t byte_v = keys[0].pk[idx];
            for (b = 0U; b < 8U; b++) {
                rho_ones += (size_t)(((unsigned int)byte_v >> b) & 1U);
            }
        }
        for (idx = 0U; idx < n; idx++) {
            sieve_party_key_free(&keys[idx]);
        }
    }

    expected = (double)(num_keys * SIEVE_PREP_D) / (double)num_bins;
    for (b = 0U; b < num_bins; b++) {
        double diff = (double)counts[b] - expected;
        TEST_ASSERT(counts[b] > 0U, "every [-eta, eta] bin observed");
        chi_sq += (diff * diff) / expected;
    }

    /* Critical threshold at p = 10^-4: df = 4 -> 23.5, df = 8 -> 31.8. */
    max_chi = (MLDSA_ETA == 2) ? 23.5 : 31.8;
    printf("    chi-square (df=%zu, N=%zu): %.3f (limit %.1f)\n",
           num_bins - 1U, num_keys * SIEVE_PREP_D, chi_sq, max_chi);
    TEST_ASSERT(chi_sq < max_chi,
                "reconstructed (s1, s2) matches uniform on [-eta, eta]");

    /* Seed bit balance sanity across 8 * 256 = 2048 bits (mean 1024, sd
     * 22.6). */
    TEST_ASSERT(rho_ones >= 880U && rho_ones <= 1168U,
                "generated rho seed bits balanced");

    free(keys);
    kg_sim_env_free(&env);
}

/*
 * Test 3: Simulator exact import of an mldsa-native keypair + signing.
 */
static void test_sim_import_and_aborts(size_t n, size_t t, uint64_t *rng)
{
    kg_sim_env_t env;
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    uint8_t kg_seed[MLDSA_SEEDBYTES];
    uint8_t orig_pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t orig_sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    uint8_t sid[SIEVE_SID_BYTES];
    size_t imp_idx = n - 1U;
    size_t i;

    TEST_ASSERT(keys != NULL, "alloc keys for import");
    memset(keys, 0, n * sizeof(*keys));
    kg_sim_env_init(&env, n, t, rng);

    fill_det_bytes(kg_seed, sizeof(kg_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);
    TEST_ASSERT(
        mld_sign_keypair_internal(orig_pk, orig_sk, kg_seed, NULL) == 0,
        "mld_sign_keypair_internal");

    for (i = 0U; i < n; i++) {
        mpc_party_reset_stats(&env.parties[i]);
    }
    TEST_ASSERT(
        sieve_import_sim(env.sim, env.parties, n, sid, imp_idx, orig_sk,
                         orig_pk, keys, packed_t0) == SIEVE_PREP_OK,
        "sieve_import_sim succeeded");

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(env.parties[i].rounds_executed == 14U,
                    "import executes exact 14 rounds");
        TEST_ASSERT(
            memcmp(keys[i].pk, orig_pk, MLDSA_CRYPTO_PUBLICKEYBYTES) == 0,
            "imported pk identical to mldsa-native pk");
        TEST_ASSERT(memcmp(keys[i].tr, orig_sk + MLDSA_SK_TR_OFFSET,
                           MLDSA_TRBYTES) == 0,
                    "imported tr identical to mldsa-native tr");
    }
    TEST_ASSERT(memcmp(packed_t0, orig_sk + MLDSA_SK_T0_OFFSET,
                       MLDSA_SK_T0_BYTES) == 0,
                "imported packed t0 identical to mldsa-native sk.t0");

    verify_reconstructed_key(keys, n, NULL, NULL);
    verify_pipeline_signing_sim(&env, keys, orig_pk, 2U, rng);

    for (i = 0U; i < n; i++) {
        sieve_party_key_free(&keys[i]);
    }

    /* Negative 1: out-of-range share (+eta + 1) -> must abort. */
    {
        sieve_import_fault_t fault;
        memset(&fault, 0, sizeof(fault));
        fault.kind = SIEVE_IMPORT_FAULT_OUT_OF_RANGE;
        fault.coord_index = 5U;
        fault.bad_coeff = (int32_t)MLDSA_ETA + 1;
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid, 0U,
                                        orig_sk, NULL, keys, NULL,
                                        &fault) == SIEVE_PREP_ABORT,
                    "out-of-range +eta+1 share must abort import");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(keys[i].s1_share[0] == 0U && keys[i].pk[0] == 0U,
                        "aborted import leaves zeroed key");
        }

        /* Also test negative out-of-range (-eta - 1) in s2 region. */
        fault.coord_index = SIEVE_Z + 11U;
        fault.bad_coeff = -((int32_t)MLDSA_ETA + 1);
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid, 0U,
                                        orig_sk, NULL, keys, NULL,
                                        &fault) == SIEVE_PREP_ABORT,
                    "out-of-range -eta-1 share must abort import");
    }

    /* Negative 2: wrong-degree share (degree t + 1) -> must abort. */
    {
        sieve_import_fault_t fault;
        memset(&fault, 0, sizeof(fault));
        fault.kind = SIEVE_IMPORT_FAULT_BAD_DEGREE;
        fault.coord_index = 42U;
        fault.delta = 7U;
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid, 0U,
                                        orig_sk, NULL, keys, NULL,
                                        &fault) == SIEVE_PREP_ABORT,
                    "degree-(t+1) share must abort import");
    }

    /* Negative 3: corrupted t1 in pk_claim -> must abort at t1 check. */
    {
        sieve_import_fault_t fault;
        memset(&fault, 0, sizeof(fault));
        fault.kind = SIEVE_IMPORT_FAULT_BAD_PK;
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid, 0U,
                                        orig_sk, NULL, keys, NULL,
                                        &fault) == SIEVE_PREP_ABORT,
                    "corrupted t1 in imported pk must abort");
    }

    /* Negative 4: inconsistent seed sent to peers -> must abort at R2 tag.
     */
    {
        sieve_import_fault_t fault;
        memset(&fault, 0, sizeof(fault));
        fault.kind = SIEVE_IMPORT_FAULT_INCONSISTENT_SEED;
        fill_det_bytes(sid, sizeof(sid), rng);
        TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid, 0U,
                                        orig_sk, NULL, keys, NULL,
                                        &fault) == SIEVE_PREP_ABORT,
                    "inconsistent seed across peers must abort");
    }

    /* Also verify honest import with r = 1 executes in exact 14 rounds. */
    {
        uint8_t sid_r1[SIEVE_SID_BYTES];
        fill_det_bytes(sid_r1, sizeof(sid_r1), rng);
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                mpc_party_set_verify_reps(&env.parties[i], 1U) == MPC_OK,
                "set verify_reps=1 on import party");
            mpc_party_reset_stats(&env.parties[i]);
        }
        TEST_ASSERT(sieve_import_sim(env.sim, env.parties, n, sid_r1,
                                     imp_idx, orig_sk, orig_pk, keys,
                                     packed_t0) == SIEVE_PREP_OK,
                    "sieve_import_sim r=1 succeeded");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(env.parties[i].rounds_executed == 14U,
                        "import r=1 executes exact 14 rounds");
            sieve_party_key_free(&keys[i]);
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                mpc_party_set_verify_reps(
                    &env.parties[i], MPC_DEFAULT_VERIFY_REPS) == MPC_OK,
                "restore default verify_reps on import party");
        }
    }

    /* Negative 5..8 across both r = 1 and r = 2: every verification and
     * coalesced degree-check instance rejects injected errors. */
    {
        size_t v_reps;
        for (v_reps = 1U; v_reps <= 2U; v_reps++) {
            uint64_t exp_mask = (1ULL << v_reps) - 1ULL;
            sieve_import_fault_t fault;
            sieve_keygen_fault_t kg_fault;

            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    mpc_party_set_verify_reps(&env.parties[i], v_reps) ==
                        MPC_OK,
                    "set verify_reps for keygen/import fault test");
            }

            /* 5a. Import multiplication gate error -> Freeze rejects in
             * every instance. */
            memset(&fault, 0, sizeof(fault));
            fault.kind = SIEVE_IMPORT_FAULT_MUL_GATE;
            fault.coord_index = 19U;
            fault.delta = 123U;
            fill_det_bytes(sid, sizeof(sid), rng);
            TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid,
                                            0U, orig_sk, NULL, keys, NULL,
                                            &fault) == SIEVE_PREP_ABORT,
                        "import batch mul fault must abort");
            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    env.parties[i].last_verify_fail_mask == exp_mask,
                    "every import verifier instance rejects mul error");
            }

            /* 5b. Import batch dealing degree error -> coalesced degree
             * check rejects in every instance. */
            memset(&fault, 0, sizeof(fault));
            fault.kind = SIEVE_IMPORT_FAULT_BATCH_DEGREE;
            fault.delta = 37U;
            fill_det_bytes(sid, sizeof(sid), rng);
            TEST_ASSERT(sieve_import_sim_ex(env.sim, env.parties, n, sid,
                                            0U, orig_sk, NULL, keys, NULL,
                                            &fault) == SIEVE_PREP_ABORT,
                        "import batch dealing degree fault must abort");
            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    env.parties[i].last_degcheck_fail_mask == exp_mask,
                    "every import degree-check instance rejects bad deal");
            }

            /* 6a. Keygen multiplication gate error -> Freeze rejects in
             * every instance. */
            memset(&kg_fault, 0, sizeof(kg_fault));
            kg_fault.kind = SIEVE_KEYGEN_FAULT_MUL_GATE;
            kg_fault.gate_index = 33U;
            kg_fault.delta = 99U;
            fill_det_bytes(sid, sizeof(sid), rng);
            TEST_ASSERT(
                sieve_keygen_sim_ex(env.sim, env.parties, n, sid, keys,
                                    NULL, &kg_fault) == SIEVE_PREP_ABORT,
                "keygen batch mul fault must abort");
            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    env.parties[i].last_verify_fail_mask == exp_mask,
                    "every keygen verifier instance rejects mul error");
            }

            /* 6b. Keygen batch dealing degree error -> coalesced degree
             * check rejects in every instance. */
            memset(&kg_fault, 0, sizeof(kg_fault));
            kg_fault.kind = SIEVE_KEYGEN_FAULT_DEAL_DEGREE;
            kg_fault.delta = 51U;
            fill_det_bytes(sid, sizeof(sid), rng);
            TEST_ASSERT(
                sieve_keygen_sim_ex(env.sim, env.parties, n, sid, keys,
                                    NULL, &kg_fault) == SIEVE_PREP_ABORT,
                "keygen batch dealing degree fault must abort");
            for (i = 0U; i < n; i++) {
                TEST_ASSERT(
                    env.parties[i].last_degcheck_fail_mask == exp_mask,
                    "every keygen degree-check instance rejects bad deal");
            }
        }
    }

    free(keys);
    kg_sim_env_free(&env);
}

/* -------------------------------------------------------------------------
 */
/* Multi-process TCP tests (keygen -> prep -> sign, import, and aborts) */
/* -------------------------------------------------------------------------
 */

typedef enum {
    TCP_CASE_KEYGEN_PIPELINE = 0,
    TCP_CASE_IMPORT_PIPELINE = 1,
    TCP_CASE_IMPORT_BAD_RANGE = 2,
    TCP_CASE_IMPORT_BAD_DEGREE = 3
} tcp_case_t;

static void pick_loopback_ports(uint16_t *ports, size_t count)
{
    int fds[16];
    size_t i;

    TEST_ASSERT(count <= 16U, "port count <= 16");
    for (i = 0U; i < count; i++) {
        struct sockaddr_in sin;
        socklen_t slen = (socklen_t)sizeof(sin);
        int one = 1;
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        TEST_ASSERT(fd >= 0, "socket");
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        TEST_ASSERT(bind(fd, (struct sockaddr *)&sin, slen) == 0, "bind");
        TEST_ASSERT(getsockname(fd, (struct sockaddr *)&sin, &slen) == 0,
                    "getsockname");
        ports[i] = ntohs(sin.sin_port);
        fds[i] = fd;
    }
    for (i = 0U; i < count; i++) {
        close(fds[i]);
    }
}

static int run_tcp_online_signing(
    net_ctx_t *net, mpc_party_t *mpc_party, mpc_net_adapter_t *adapter,
    const sieve_party_key_t *key, const uint8_t sid_base[SIEVE_SID_BYTES],
    const uint8_t verify_pk[MLDSA_CRYPTO_PUBLICKEYBYTES])
{
    size_t n = key->n;
    size_t t = key->t;
    size_t K = SIEVE_PREP_DEFAULT_B;
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(K, sizeof(*bundles));
    uint8_t *ov = (uint8_t *)calloc(K, sizeof(uint8_t));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(K * sizeof(*states));
    uint8_t *tx_r1 = (uint8_t *)malloc(K * SIEVE_R1_MSG_BYTES);
    uint8_t *tx_r2 = (uint8_t *)malloc(K * SIEVE_R2_MSG_BYTES);
    uint8_t *tx_r3 = (uint8_t *)malloc(K * SIEVE_R3_MSG_BYTES);
    uint64_t bids[32];
    uint64_t batch_seq = 0ULL;
    uint64_t base_pid = 1ULL;
    static const uint8_t msg[32] = "SIEVE-TCP-KEYGEN-IMPORT-TEST-01";
    uint8_t mu[MLDSA_CRHBYTES];
    uint8_t sig[MLDSA_CRYPTO_BYTES];
    size_t k_idx, i;
    int got_sig = 0;
    int rc = 1;

    if (!bundles || !ov || !states || !tx_r1 || !tx_r2 || !tx_r3) {
        goto done;
    }
    memset(states, 0, K * sizeof(*states));
    for (k_idx = 0U; k_idx < K; k_idx++) {
        if (sieve_online_state_init(&states[k_idx], n) != 0) {
            goto done;
        }
    }
    if (sieve_compute_mu(mu, key->tr, msg, sizeof(msg), NULL, 0U) != 0) {
        goto done;
    }

    while (!got_sig && batch_seq < 16ULL) {
        const uint8_t *rx_ptrs[NET_MAX_PEERS];
        size_t rx_lens[NET_MAX_PEERS];
        const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
        size_t att_lens[SHAMIR_MAX_PARTIES];
        size_t ready = 0U;
        net_round_tag_t tag;

        for (k_idx = 0U; k_idx < K; k_idx++) {
            bids[k_idx] = batch_seq * (uint64_t)K + (uint64_t)k_idx + 1ULL;
        }
        adapter->session_id = 0x5052455000000000ULL | batch_seq;
        adapter->attempt_id = (uint32_t)batch_seq;
        batch_seq++;

        if (sieve_prep_batch_party(mpc_party, key, sid_base, bids, K, t,
                                   SIEVE_PREP_OPEN_AUTO, bundles,
                                   ov) != SIEVE_PREP_OK) {
            goto done;
        }

        for (k_idx = 0U; k_idx < K; k_idx++) {
            if (ov[k_idx] == 0U && bundles[k_idx].consumed == 0) {
                if (ready != k_idx) {
                    bundles[ready] = bundles[k_idx];
                }
                ready++;
            }
        }
        if (ready == 0U) {
            continue;
        }

        for (k_idx = 0U; k_idx < ready; k_idx++) {
            if (sieve_online_round1_send(
                    &states[k_idx], key, &bundles[k_idx], sid_base,
                    base_pid + (uint64_t)k_idx, mu,
                    tx_r1 + k_idx * SIEVE_R1_MSG_BYTES) != 0) {
                goto done;
            }
        }
        tag.session_id = 0x5349474E00000000ULL | batch_seq;
        tag.attempt_id = (uint32_t)base_pid;
        tag.round_id = 1U;
        if (net_round_broadcast(net, &tag, NULL, tx_r1,
                                ready * SIEVE_R1_MSG_BYTES, NULL, rx_ptrs,
                                rx_lens, NULL) != 0) {
            goto done;
        }
        for (k_idx = 0U; k_idx < ready; k_idx++) {
            for (i = 0U; i < n; i++) {
                att_ptrs[i] = rx_ptrs[i] + k_idx * SIEVE_R1_MSG_BYTES;
                att_lens[i] = SIEVE_R1_MSG_BYTES;
            }
            if (sieve_online_round1_recv(&states[k_idx], key, att_ptrs,
                                         att_lens) != 0) {
                goto done;
            }
            if (sieve_online_round2_send(
                    &states[k_idx], &bundles[k_idx],
                    tx_r2 + k_idx * SIEVE_R2_MSG_BYTES) != 0) {
                goto done;
            }
        }

        tag.round_id = 2U;
        if (net_round_broadcast(net, &tag, NULL, tx_r2,
                                ready * SIEVE_R2_MSG_BYTES, NULL, rx_ptrs,
                                rx_lens, NULL) != 0) {
            goto done;
        }
        for (k_idx = 0U; k_idx < ready; k_idx++) {
            for (i = 0U; i < n; i++) {
                att_ptrs[i] = rx_ptrs[i] + k_idx * SIEVE_R2_MSG_BYTES;
                att_lens[i] = SIEVE_R2_MSG_BYTES;
            }
            if (sieve_online_round2_recv(&states[k_idx], key,
                                         &bundles[k_idx], att_ptrs,
                                         att_lens) != 0) {
                goto done;
            }
            if (sieve_online_round3_send(
                    &states[k_idx], tx_r3 + k_idx * SIEVE_R3_MSG_BYTES) !=
                0) {
                goto done;
            }
        }

        tag.round_id = 3U;
        if (net_round_broadcast(net, &tag, NULL, tx_r3,
                                ready * SIEVE_R3_MSG_BYTES, NULL, rx_ptrs,
                                rx_lens, NULL) != 0) {
            goto done;
        }
        for (k_idx = 0U; k_idx < ready; k_idx++) {
            int s_rc;
            for (i = 0U; i < n; i++) {
                att_ptrs[i] = rx_ptrs[i] + k_idx * SIEVE_R3_MSG_BYTES;
                att_lens[i] = SIEVE_R3_MSG_BYTES;
            }
            s_rc = sieve_online_round3_recv(&states[k_idx], key, att_ptrs,
                                            att_lens, sig);
            if (s_rc == SIEVE_SIGN_ABORT) {
                goto done;
            }
            if (s_rc == SIEVE_SIGN_ACCEPT) {
                if (mld_sign_verify(sig, msg, sizeof(msg), NULL, 0U,
                                    verify_pk, NULL) != 0) {
                    goto done;
                }
                got_sig = 1;
                break;
            }
        }
        base_pid += (uint64_t)ready;
    }

    if (got_sig) {
        rc = 0;
    }

done:
    if (states != NULL) {
        for (k_idx = 0U; k_idx < K; k_idx++) {
            sieve_online_state_free(&states[k_idx]);
        }
    }
    free(tx_r3);
    free(tx_r2);
    free(tx_r1);
    free(states);
    free(ov);
    free(bundles);
    return rc;
}

static int tcp_party_child(
    const char *cfg_path, size_t self_idx, size_t n, size_t t,
    tcp_case_t tc, const uint8_t sid[SIEVE_SID_BYTES],
    const uint8_t orig_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    const uint8_t orig_sk[MLDSA_CRYPTO_SECRETKEYBYTES])
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    mpc_net_adapter_t adapter;
    mpc_party_t mpc_party;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t pseed[32];
    sieve_party_key_t *key = NULL;
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    size_t i;
    int rc = 1;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.io_timeout_ms = 15000U;
    if (net_init_mesh(&net, &cfg, cfg.peers[self_idx].party_id, &opts) !=
        0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }

    for (i = 0U; i < n; i++) {
        parties[i] = cfg.peers[i].party_id;
    }
    for (i = 0U; i < 32U; i++) {
        pseed[i] = (uint8_t)(self_idx * 53U + i * 19U + (size_t)tc * 7U +
                             (size_t)MLD_CONFIG_PARAMETER_SET);
    }

    if (mpc_net_adapter_init(&adapter, &net, 0x4B47544350000000ULL, 0U) !=
            MPC_OK ||
        mpc_party_init_bench_seed(&mpc_party, n, t, self_idx, parties,
                                  &adapter.transport, pseed) != MPC_OK) {
        net_free(&net);
        return 5;
    }

    key = (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*key));
    if (key == NULL) {
        mpc_party_free(&mpc_party);
        net_free(&net);
        return 6;
    }
    memset(key, 0, sizeof(*key));

    if (tc == TCP_CASE_KEYGEN_PIPELINE) {
        if (sieve_keygen_party(&mpc_party, sid, key, packed_t0) !=
                SIEVE_PREP_OK ||
            mpc_party.rounds_executed != 15U) {
            goto cleanup;
        }
        if (run_tcp_online_signing(&net, &mpc_party, &adapter, key, sid,
                                   key->pk) != 0) {
            goto cleanup;
        }
        if (net_barrier(&net, 2ULL) != 0) {
            goto cleanup;
        }
        rc = 0;
    } else if (tc == TCP_CASE_IMPORT_PIPELINE) {
        const uint8_t *my_sk = (self_idx == 0U) ? orig_sk : NULL;
        if (sieve_import_party(&mpc_party, sid, 0U, my_sk, orig_pk, key,
                               packed_t0) != SIEVE_PREP_OK ||
            mpc_party.rounds_executed != 14U ||
            memcmp(key->pk, orig_pk, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0 ||
            memcmp(packed_t0, orig_sk + MLDSA_SK_T0_OFFSET,
                   MLDSA_SK_T0_BYTES) != 0) {
            goto cleanup;
        }
        if (run_tcp_online_signing(&net, &mpc_party, &adapter, key, sid,
                                   orig_pk) != 0) {
            goto cleanup;
        }
        if (net_barrier(&net, 2ULL) != 0) {
            goto cleanup;
        }
        rc = 0;
    } else if (tc == TCP_CASE_IMPORT_BAD_RANGE ||
               tc == TCP_CASE_IMPORT_BAD_DEGREE) {
        sieve_import_fault_t fault;
        const uint8_t *my_sk = (self_idx == 0U) ? orig_sk : NULL;
        int imp_rc;

        memset(&fault, 0, sizeof(fault));
        if (tc == TCP_CASE_IMPORT_BAD_RANGE) {
            fault.kind = SIEVE_IMPORT_FAULT_OUT_OF_RANGE;
            fault.coord_index = 9U;
            fault.bad_coeff = (int32_t)MLDSA_ETA + 1;
        } else {
            fault.kind = SIEVE_IMPORT_FAULT_BAD_DEGREE;
            fault.coord_index = 14U;
            fault.delta = 3U;
        }
        imp_rc = sieve_import_party_ex(&mpc_party, sid, 0U, my_sk, NULL,
                                       key, packed_t0, &fault);
        if (imp_rc == SIEVE_PREP_ABORT) {
            rc = 0;
        }
    }

cleanup:
    sieve_party_key_free(key);
    free(key);
    mpc_party_free(&mpc_party);
    net_free(&net);
    return rc;
}

static void run_tcp_case(size_t n, size_t t, tcp_case_t tc, uint64_t *rng)
{
    uint16_t ports[16];
    pid_t pids[16];
    char cfg_path[128];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t kg_seed[MLDSA_SEEDBYTES];
    uint8_t orig_pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t orig_sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    FILE *fp;
    size_t i;

    fill_det_bytes(sid, sizeof(sid), rng);
    fill_det_bytes(kg_seed, sizeof(kg_seed), rng);
    TEST_ASSERT(
        mld_sign_keypair_internal(orig_pk, orig_sk, kg_seed, NULL) == 0,
        "mld_sign_keypair_internal for TCP test");

    pick_loopback_ports(ports, n);
    snprintf(cfg_path, sizeof(cfg_path), "test_kg_tcp_%d_%zu_%d_%ld.tmp",
             MLD_CONFIG_PARAMETER_SET, n, (int)tc, (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write temp TCP config");
    for (i = 0U; i < n; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    fflush(stdout);
    fflush(stderr);
    for (i = 0U; i < n; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork TCP party");
        if (pid == 0) {
            int code = tcp_party_child(cfg_path, i, n, t, tc, sid, orig_pk,
                                       orig_sk);
            _exit(code);
        }
        pids[i] = pid;
    }

    for (i = 0U; i < n; i++) {
        int status = 0;
        pid_t w = waitpid(pids[i], &status, 0);
        TEST_ASSERT(w == pids[i], "waitpid TCP party");
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            (void)unlink(cfg_path);
            fprintf(stderr,
                    "TCP party %zu failed (case=%d, n=%zu, status=%d)\n",
                    i, (int)tc, n,
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            exit(1);
        }
    }
    (void)unlink(cfg_path);
}

int main(void)
{
    static const size_t ns[3] = {3U, 5U, 7U};
    uint64_t rng =
        0x4B47494D50540000ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;
    size_t idx;

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf("test_keygen_%d (backend=%s):\n", MLD_CONFIG_PARAMETER_SET,
           sieve_backend_name(sieve_get_backend()));

    for (idx = 0U; idx < 3U; idx++) {
        size_t n = ns[idx];
        size_t t = (n - 1U) / 2U;
        test_sim_keygen_pipeline(n, t, &rng);
        test_sim_import_and_aborts(n, t, &rng);
    }
    /* Also verify non-maximal threshold (n = 5, t = 1). */
    test_sim_keygen_pipeline(5U, 1U, &rng);
    printf(
        "  Simulator keygen, import, signing, and aborts (n=3,5,7): "
        "PASS\n");

    test_sim_keygen_distribution(&rng);
    printf("  Uniformity chi-square check on [-eta, eta]: PASS\n");

    for (idx = 0U; idx < 3U; idx++) {
        size_t n = ns[idx];
        size_t t = (n - 1U) / 2U;
        run_tcp_case(n, t, TCP_CASE_KEYGEN_PIPELINE, &rng);
        run_tcp_case(n, t, TCP_CASE_IMPORT_PIPELINE, &rng);
        run_tcp_case(n, t, TCP_CASE_IMPORT_BAD_RANGE, &rng);
        run_tcp_case(n, t, TCP_CASE_IMPORT_BAD_DEGREE, &rng);
    }
    printf(
        "  Multi-process TCP keygen, import, signing, and aborts "
        "(n=3,5,7): PASS\n");

    printf("test_keygen_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
