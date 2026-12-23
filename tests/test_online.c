/*
 * End-to-end correctness, FIPS 204 distribution, rejection equivalence,
 * share-corruption abort, and parallel-batch tests for the Sieve threshold
 * ML-DSA online protocol.
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "protocol/protocol.h"
#include "test_util.h"

#define ATTEMPTS_PER_N 300U
#define PARALLEL_K 8U
#define PARALLEL_BATCHES 100U

static double expected_accept_rate(void)
{
#if MLD_CONFIG_PARAMETER_SET == 44
    return 0.235;
#elif MLD_CONFIG_PARAMETER_SET == 65
    return 0.195;
#else
    return 0.260;
#endif
}

static double expected_k8_rate(void)
{
    double p = expected_accept_rate();
    double q = 1.0 - p;
    double q2 = q * q;
    double q4 = q2 * q2;
    double q8 = q4 * q4;
    return 1.0 - q8;
}

static void fill_deterministic_bytes(uint8_t *out, size_t len,
                                     uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

/*
 * Verify backend equivalence (REF vs AVX2 vs AVX512 vs NEON) and Round 3
 * degree-2t consistency checking when n > 2*t + 1 (n = 5, t = 1).
 */
static void test_backends_and_r3_check(uint64_t *rng)
{
    static const sieve_backend_t all_be[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t n = 5U;
    const size_t t = 1U;
    uint8_t parties[5] = {1U, 2U, 3U, 4U, 5U};
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    int outcomes[5];

    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sieve_presig_bundle_t *base_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*base_bundles));
    sieve_presig_bundle_t *work_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*work_bundles));
    uint8_t *sigs_ref = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *sigs_cur = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    sim_net_t net;
    size_t i, b_idx;
    int rc_ref = SIEVE_SIGN_REJECT;

    TEST_ASSERT(dealer && keys && states && base_bundles && work_bundles &&
                    sigs_ref && sigs_cur,
                "alloc backend/r3 test");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "init state");
    }
    TEST_ASSERT(sim_net_init(&net, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "init net");

    fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
    fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
    fill_deterministic_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                                    share_seed) == 0,
                "keygen n=5,t=1");

    /* Find an accepted presignature under SIEVE_BACKEND_REF, then replay
     * the exact same presignature across all available SIMD backends. */
    sieve_set_backend(SIEVE_BACKEND_REF);
    for (i = 0U; i < 60U; i++) {
        fill_deterministic_bytes(mu, sizeof(mu), rng);
        TEST_ASSERT(
            sieve_dealer_presign(dealer, base_bundles, t, NULL) == 0,
            "presign ref");
        memcpy(work_bundles, base_bundles, n * sizeof(*base_bundles));
        rc_ref =
            sieve_online_run_sim(&net, states, keys, work_bundles, n, sid,
                                 500ULL + i, mu, outcomes, sigs_ref);
        if (rc_ref == SIEVE_SIGN_ACCEPT) {
            uint64_t winning_pid = 500ULL + i;
            for (b_idx = 1U; b_idx < 4U; b_idx++) {
                int rc_cur;
                if (!sieve_backend_available(all_be[b_idx])) {
                    continue;
                }
                sieve_set_backend(all_be[b_idx]);
                memcpy(work_bundles, base_bundles,
                       n * sizeof(*base_bundles));
                rc_cur = sieve_online_run_sim(
                    &net, states, keys, work_bundles, n, sid, winning_pid,
                    mu, outcomes, sigs_cur);
                TEST_ASSERT(rc_cur == SIEVE_SIGN_ACCEPT,
                            "SIMD backend agrees on acceptance");
                TEST_ASSERT(
                    memcmp(sigs_ref, sigs_cur, MLDSA_CRYPTO_BYTES) == 0,
                    "SIMD backend produces identical signature");
            }
            break;
        }
    }
    TEST_ASSERT(rc_ref == SIEVE_SIGN_ACCEPT, "found accepted attempt");
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    /* Corrupt a Round 3 degree-2t share when n = 5 > 2*t + 1 = 3 -> abort.
     */
    memcpy(work_bundles, base_bundles, n * sizeof(*base_bundles));
    TEST_ASSERT(sim_net_corrupt_share(&net, 2U, 4U, -1, 0U, SIEVE_Z, 13U,
                                      42U) == 0,
                "set r3 share corrupt");
    TEST_ASSERT(sieve_online_run_sim(&net, states, keys, work_bundles, n,
                                     sid, 999ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "corrupted R3 degree-2t share must abort when n > 2t + 1");

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(sigs_cur);
    free(sigs_ref);
    free(work_bundles);
    free(base_bundles);
    free(states);
    free(keys);
    free(dealer);
}

/*
 * Test n parties with threshold t = (n - 1) / 2 over ATTEMPTS_PER_N
 * attempts:
 *   1. Exact wire byte counts per peer per round.
 *   2. Exact agreement between reconstructed C == 0 and dealer plaintext
 *      FIPS 204 rejection check on every attempt.
 *   3. Every accepted signature verifies under both verify_extmu and
 * verify, and all n parties output identical signatures.
 *   4. Empirical acceptance rate matches FIPS 204 within statistical
 * bounds.
 */
static void test_honest_attempts_for_n(size_t n, uint64_t *rng)
{
    size_t t = (n - 1U) / 2U;
    uint8_t parties[7];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];

    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    sieve_dealer_attempt_debug_t *dbg =
        (sieve_dealer_attempt_debug_t *)sieve_alloc_aligned(sizeof(*dbg));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    int outcomes[7];
    sim_net_t net;

    size_t accepts = 0U;
    size_t secret_accepts = 0U;
    size_t i, att;

    TEST_ASSERT(dealer && keys && states && bundles && dbg && sigs,
                "alloc honest test structures");

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "online state init");
    }
    TEST_ASSERT(sim_net_init(&net, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "sim_net_init");

    fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
    fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
    fill_deterministic_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                                    share_seed) == 0,
                "sieve_dealer_keygen");

    for (att = 0U; att < ATTEMPTS_PER_N; att++) {
        uint8_t msg[48];
        uint8_t mu[MLDSA_CRHBYTES];
        uint32_t c_shares[7];
        const uint32_t *c_ptrs[7];
        uint32_t c_recon = 0U;
        int plain_secret_acc = 0;
        int plain_full_acc = 0;
        int rc;

        fill_deterministic_bytes(msg, sizeof(msg), rng);
        TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                     NULL, 0U) == 0,
                    "sieve_compute_mu");

        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, dbg) == 0,
                    "sieve_dealer_presign");

        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  (uint64_t)att, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "honest attempt must not abort");

        /* Check exact wire byte counts per peer and per party. */
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(net.bytes_per_peer[i][0] == SIEVE_R1_MSG_BYTES,
                        "round 1 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][1] == SIEVE_R2_MSG_BYTES,
                        "round 2 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][2] == SIEVE_R3_MSG_BYTES,
                        "round 3 bytes per peer");
            TEST_ASSERT(net.bytes_sent[i][0] ==
                            (uint64_t)(n - 1U) * SIEVE_R1_MSG_BYTES,
                        "round 1 total bytes sent");
        }

        /* Reconstruct failure count C (in test only) and compare with
         * dealer plaintext FIPS 204 rejection check on (y, c). */
        for (i = 0U; i < n; i++) {
            c_shares[i] = states[i].c_fail_share;
            c_ptrs[i] = &c_shares[i];
        }
        TEST_ASSERT(shamir_reconstruct_checked(&c_recon, &keys[0].parity_t,
                                               c_ptrs, 1U) == 0,
                    "reconstruct C in test");
        TEST_ASSERT(c_recon <= SIEVE_SLOTS, "C in [0, L]");

        sieve_dealer_check_rejection_plain(dealer, dbg, &states[0].c_poly,
                                           &plain_secret_acc,
                                           &plain_full_acc);

        TEST_ASSERT(
            ((c_recon == 0U) ? 1 : 0) == plain_secret_acc,
            "C == 0 agrees with plaintext FIPS 204 rejection check");
        TEST_ASSERT(((rc == SIEVE_SIGN_ACCEPT) ? 1 : 0) == plain_full_acc,
                    "attempt outcome agrees with full plaintext FIPS 204");

        if (c_recon == 0U) {
            secret_accepts++;
        }

        if (rc == SIEVE_SIGN_ACCEPT) {
            accepts++;
            TEST_ASSERT(
                mld_sign_verify_extmu(sigs, mu, keys[0].pk, NULL) == 0,
                "mld_sign_verify_extmu");
            TEST_ASSERT(mld_sign_verify(sigs, msg, sizeof(msg), NULL, 0U,
                                        keys[0].pk, NULL) == 0,
                        "mld_sign_verify");
            for (i = 1U; i < n; i++) {
                TEST_ASSERT(
                    memcmp(sigs, sigs + i * (size_t)MLDSA_CRYPTO_BYTES,
                           MLDSA_CRYPTO_BYTES) == 0,
                    "all parties output identical signature");
            }
        }
    }

    {
        double rate = (double)accepts / (double)ATTEMPTS_PER_N;
        double exp_rate = expected_accept_rate();
        double diff =
            (rate > exp_rate) ? (rate - exp_rate) : (exp_rate - rate);
        printf(
            "  [ML-DSA-%d, n=%zu, t=%zu] accepts=%zu/%u (%.3f, "
            "secret=%zu, exp=%.3f, discards=%" PRIu64 ")\n",
            MLD_CONFIG_PARAMETER_SET, n, t, accepts, ATTEMPTS_PER_N, rate,
            secret_accepts, exp_rate, dealer->total_discards);
        TEST_ASSERT(
            diff < 0.085,
            "empirical acceptance rate within statistical tolerance");
    }

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(sigs);
    free(dbg);
    free(bundles);
    free(states);
    free(keys);
    free(dealer);
}

/*
 * Verify abort detection on:
 *   - Round 1 corrupted degree-t packed w1 share (broadcast and targeted).
 *   - Round 2 corrupted degree-t slot share u_j (broadcast and targeted).
 *   - Round 1 tag mismatch and dropped message.
 *   - Consumed presignature reuse.
 *   - Configurable d_w1 = 2*t mode (honest runs succeed; corruption aborts
 *     when n > 2*t + 1).
 */
static void test_abort_and_dw1_modes(uint64_t *rng)
{
    static const size_t ns[3] = {3U, 5U, 7U};
    size_t n_idx;

    for (n_idx = 0U; n_idx < 3U; n_idx++) {
        size_t n = ns[n_idx];
        size_t t = (n - 1U) / 2U;
        uint8_t parties[7];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[7];

        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        sieve_presig_bundle_t *bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net;
        size_t i;
        int rc;

        TEST_ASSERT(dealer && keys && states && bundles && sigs,
                    "alloc abort test");
        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "init state");
        }
        TEST_ASSERT(
            sim_net_init(&net, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                         SIEVE_R3_MSG_BYTES) == 0,
            "init net");

        fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
        fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
        fill_deterministic_bytes(sid, sizeof(sid), rng);
        fill_deterministic_bytes(mu, sizeof(mu), rng);

        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t,
                                        key_seed, share_seed) == 0,
                    "keygen abort test");

        /* 1. Corrupt party (n - 1)'s Round 1 degree-t w1 share to all
         * peers. */
        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                    "presign r1 broadcast corrupt");
        TEST_ASSERT(
            sim_net_corrupt_share(&net, 0U, n - 1U, -1, SIEVE_TAG_BYTES,
                                  SIEVE_W1_PACKED_LEN, 7U, 12345U) == 0,
            "set r1 share corrupt");
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  100ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT,
                    "corrupted R1 degree-t w1 share must abort");

        /* 2. Corrupt party 0's Round 1 w1 share to a single peer (party
         * 1). */
        sim_net_clear_corrupt(&net);
        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                    "presign r1 targeted corrupt");
        TEST_ASSERT(
            sim_net_corrupt_share(&net, 0U, 0U, 1, SIEVE_TAG_BYTES,
                                  SIEVE_W1_PACKED_LEN, 0U, 1U) == 0,
            "set r1 targeted share corrupt");
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  101ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT,
                    "targeted R1 degree-t w1 share error must abort");

        /* 3. Corrupt party (n - 1)'s Round 2 degree-t slot share u_j. */
        sim_net_clear_corrupt(&net);
        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                    "presign r2 broadcast corrupt");
        TEST_ASSERT(
            sim_net_corrupt_share(&net, 1U, n - 1U, -1, 0U, SIEVE_SLOTS,
                                  SIEVE_SLOTS / 2U, FQ_Q - 7U) == 0,
            "set r2 share corrupt");
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  102ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT,
                    "corrupted R2 degree-t slot share must abort");

        /* 4. Corrupt Round 1 clear tag byte. */
        sim_net_clear_corrupt(&net);
        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                    "presign tag corrupt");
        TEST_ASSERT(sim_net_corrupt_byte(&net, 0U, 1U, 0, SIEVE_SID_BYTES,
                                         0x01U) == 0,
                    "set tag byte corrupt");
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  103ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT, "R1 tag mismatch must abort");

        /* 5. Drop a Round 2 message. */
        sim_net_clear_corrupt(&net);
        TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                    "presign drop");
        TEST_ASSERT(sim_net_corrupt_drop(&net, 1U, 0U, 2) == 0,
                    "set r2 drop");
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  104ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT,
                    "dropped R2 message must abort");

        /* 6. Reusing an already-consumed presignature must abort
         * immediately. */
        sim_net_clear_corrupt(&net);
        rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                  105ULL, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT,
                    "reusing consumed presignature must abort");

        /* 7. Test configurable d_w1 = 2*t mode across 20 attempts until an
         * acceptance occurs and verifies cleanly. */
        {
            size_t d2t_att;
            size_t d2t_acc = 0U;
            for (d2t_att = 0U; d2t_att < 30U; d2t_att++) {
                fill_deterministic_bytes(mu, sizeof(mu), rng);
                TEST_ASSERT(sieve_dealer_presign(dealer, bundles, 2U * t,
                                                 NULL) == 0,
                            "presign d_w1=2t");
                rc = sieve_online_run_sim(&net, states, keys, bundles, n,
                                          sid, 200ULL + d2t_att, mu,
                                          outcomes, sigs);
                TEST_ASSERT(
                    rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "d_w1=2t honest run");
                if (rc == SIEVE_SIGN_ACCEPT) {
                    d2t_acc++;
                    TEST_ASSERT(mld_sign_verify_extmu(sigs, mu, keys[0].pk,
                                                      NULL) == 0,
                                "d_w1=2t verify_extmu");
                }
            }
            TEST_ASSERT(d2t_acc > 0U, "at least one d_w1=2t signature");
        }

        sim_net_free(&net);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(sigs);
        free(bundles);
        free(states);
        free(keys);
        free(dealer);
    }
}

/*
 * Run PARALLEL_BATCHES batches of K = 8 parallel attempts on the same
 * message per batch (n = 3, t = 1), verifying every winning signature and
 * reporting the empirical batch success rate.
 */
static void test_parallel_k_attempts(uint64_t *rng)
{
    const size_t n = 3U;
    const size_t t = 1U;
    uint8_t parties[3] = {1U, 2U, 3U};
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];

    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    int outcomes[3];
    sim_net_t net;
    size_t batch_successes = 0U;
    size_t b, k_idx, i;

    TEST_ASSERT(dealer && keys && states && bundles && sigs,
                "alloc parallel test");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "parallel state init");
    }
    TEST_ASSERT(sim_net_init(&net, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "parallel net init");

    fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
    fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
    fill_deterministic_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                                    share_seed) == 0,
                "parallel keygen");

    for (b = 0U; b < PARALLEL_BATCHES; b++) {
        uint8_t msg[32];
        uint8_t mu[MLDSA_CRHBYTES];
        uint8_t winning_sig[MLDSA_CRYPTO_BYTES];
        int got_sig = 0;

        fill_deterministic_bytes(msg, sizeof(msg), rng);
        TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                     NULL, 0U) == 0,
                    "parallel compute_mu");

        for (k_idx = 0U; k_idx < PARALLEL_K; k_idx++) {
            uint64_t pid = (uint64_t)(b * PARALLEL_K + k_idx);
            int rc;
            TEST_ASSERT(
                sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                "parallel presign");
            rc = sieve_online_run_sim(&net, states, keys, bundles, n, sid,
                                      pid, mu, outcomes, sigs);
            TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                        "parallel attempt status");
            if (rc == SIEVE_SIGN_ACCEPT && !got_sig) {
                memcpy(winning_sig, sigs, MLDSA_CRYPTO_BYTES);
                got_sig = 1;
            }
        }

        if (got_sig) {
            batch_successes++;
            TEST_ASSERT(mld_sign_verify_extmu(winning_sig, mu, keys[0].pk,
                                              NULL) == 0,
                        "parallel winning verify_extmu");
        }
    }

    printf(
        "  [ML-DSA-%d, K=%u parallel] batch_success=%zu/%u (%.3f, "
        "exp=%.3f)\n",
        MLD_CONFIG_PARAMETER_SET, PARALLEL_K, batch_successes,
        PARALLEL_BATCHES,
        (double)batch_successes / (double)PARALLEL_BATCHES,
        expected_k8_rate());
    TEST_ASSERT(batch_successes >= 65U,
                "K=8 batch success probability sanity check");

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(sigs);
    free(bundles);
    free(states);
    free(keys);
    free(dealer);
}

/*
 * Verify root-of-unity Shamir evaluation mode (`SHAMIR_POINTS_NTT`) end to
 * end across small and large party counts (including punctured-NTT fast
 * path at n = 31) and across all available SIMD backends.
 */
static void test_ntt_points_online(uint64_t *rng)
{
    static const size_t ns[3] = {3U, 5U, 31U};
    static const sieve_backend_t all_be[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    size_t idx;

    for (idx = 0U; idx < 3U; idx++) {
        size_t n = ns[idx];
        size_t t = (n - 1U) / 2U;
        uint8_t parties[31];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t msg[32];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[31];

        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        sieve_presig_bundle_t *base_bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*base_bundles));
        sieve_presig_bundle_t *work_bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*work_bundles));
        uint8_t *sigs_ref =
            (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        uint8_t *sigs_cur =
            (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net;
        size_t i, b_idx;
        int rc_ref = SIEVE_SIGN_REJECT;

        TEST_ASSERT(dealer && keys && states && base_bundles &&
                        work_bundles && sigs_ref && sigs_cur,
                    "alloc ntt online test");
        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "ntt state init");
        }
        TEST_ASSERT(
            sim_net_init(&net, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                         SIEVE_R3_MSG_BYTES) == 0,
            "ntt net init");

        fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
        fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
        fill_deterministic_bytes(sid, sizeof(sid), rng);

        TEST_ASSERT(
            sieve_dealer_keygen_ex(dealer, keys, parties, n, t, key_seed,
                                   share_seed, SHAMIR_POINTS_NTT) == 0,
            "ntt keygen_ex");

        sieve_set_backend(SIEVE_BACKEND_REF);
        for (i = 0U; i < 60U; i++) {
            fill_deterministic_bytes(msg, sizeof(msg), rng);
            TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                         NULL, 0U) == 0,
                        "ntt compute_mu");
            TEST_ASSERT(
                sieve_dealer_presign(dealer, base_bundles, t, NULL) == 0,
                "ntt presign");
            memcpy(work_bundles, base_bundles, n * sizeof(*base_bundles));
            rc_ref = sieve_online_run_sim(&net, states, keys, work_bundles,
                                          n, sid, 800ULL + i, mu, outcomes,
                                          sigs_ref);
            TEST_ASSERT(
                rc_ref == SIEVE_SIGN_ACCEPT || rc_ref == SIEVE_SIGN_REJECT,
                "ntt honest run");
            if (rc_ref == SIEVE_SIGN_ACCEPT) {
                uint64_t winning_pid = 800ULL + i;
                TEST_ASSERT(mld_sign_verify_extmu(sigs_ref, mu, keys[0].pk,
                                                  NULL) == 0,
                            "ntt verify_extmu");
                TEST_ASSERT(
                    mld_sign_verify(sigs_ref, msg, sizeof(msg), NULL, 0U,
                                    keys[0].pk, NULL) == 0,
                    "ntt verify");
                for (b_idx = 1U; b_idx < 4U; b_idx++) {
                    int rc_cur;
                    if (!sieve_backend_available(all_be[b_idx])) {
                        continue;
                    }
                    sieve_set_backend(all_be[b_idx]);
                    memcpy(work_bundles, base_bundles,
                           n * sizeof(*base_bundles));
                    rc_cur = sieve_online_run_sim(
                        &net, states, keys, work_bundles, n, sid,
                        winning_pid, mu, outcomes, sigs_cur);
                    TEST_ASSERT(rc_cur == SIEVE_SIGN_ACCEPT,
                                "ntt SIMD backend agrees on acceptance");
                    TEST_ASSERT(memcmp(sigs_ref, sigs_cur,
                                       MLDSA_CRYPTO_BYTES) == 0,
                                "ntt SIMD backend identical signature");
                }
                break;
            }
        }
        TEST_ASSERT(rc_ref == SIEVE_SIGN_ACCEPT,
                    "ntt found accepted attempt");
        sieve_set_backend(SIEVE_BACKEND_AUTO);

        /* Corrupt a Round 1 share and verify abort in NTT mode. */
        memcpy(work_bundles, base_bundles, n * sizeof(*base_bundles));
        TEST_ASSERT(
            sim_net_corrupt_share(&net, 0U, n - 1U, -1, SIEVE_TAG_BYTES,
                                  SIEVE_W1_PACKED_LEN, 3U, 99U) == 0,
            "ntt r1 corrupt");
        TEST_ASSERT(sieve_online_run_sim(&net, states, keys, work_bundles,
                                         n, sid, 999ULL, mu, outcomes,
                                         sigs_cur) == SIEVE_SIGN_ABORT,
                    "ntt corrupted R1 share must abort");

        sim_net_free(&net);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(sigs_cur);
        free(sigs_ref);
        free(work_bundles);
        free(base_bundles);
        free(states);
        free(keys);
        free(dealer);
    }
}

static int all_zero_bytes(const void *ptr, size_t len)
{
    const uint8_t *p = (const uint8_t *)ptr;
    size_t i;
    for (i = 0U; i < len; i++) {
        if (p[i] != 0U) {
            return 0;
        }
    }
    return 1;
}

static void test_erasure_after_use_and_abort(uint64_t *rng)
{
    const size_t n = 3U;
    const size_t t = 1U;
    uint8_t parties[3] = {1U, 2U, 3U};
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    uint8_t msg[24];
    int outcomes[3];
    uint8_t sigs[3 * MLDSA_CRYPTO_BYTES];
    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    sim_net_t net;
    size_t i;

    TEST_ASSERT(dealer != NULL && keys != NULL && bundles != NULL &&
                    states != NULL,
                "erasure test alloc");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "erasure state init");
    }
    TEST_ASSERT(sim_net_init(&net, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "erasure net init");

    fill_deterministic_bytes(key_seed, sizeof(key_seed), rng);
    fill_deterministic_bytes(share_seed, sizeof(share_seed), rng);
    fill_deterministic_bytes(sid, sizeof(sid), rng);
    fill_deterministic_bytes(msg, sizeof(msg), rng);
    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                                    share_seed) == 0,
                "erasure keygen");
    TEST_ASSERT(
        sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL, 0U) == 0,
        "erasure compute_mu");

    /* Completed attempt wipes bundle shares and state attempt secrets. */
    TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                "erasure presign 1");
    (void)sieve_online_run_sim(&net, states, keys, bundles, n, sid, 1ULL,
                               mu, outcomes, sigs);
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(bundles[i].consumed == SIEVE_BUNDLE_CONSUMED,
                    "used bundle marked consumed");
        TEST_ASSERT(all_zero_bytes(bundles[i].y_share,
                                   sizeof(bundles[i].y_share)) &&
                        all_zero_bytes(bundles[i].G_share,
                                       sizeof(bundles[i].G_share)) &&
                        all_zero_bytes(bundles[i].H_share,
                                       sizeof(bundles[i].H_share)) &&
                        all_zero_bytes(bundles[i].u_mask_share,
                                       sizeof(bundles[i].u_mask_share)) &&
                        all_zero_bytes(bundles[i].zero_2t_share,
                                       sizeof(bundles[i].zero_2t_share)),
                    "used bundle mask/key-derived shares wiped");
        TEST_ASSERT(
            all_zero_bytes(states[i].rs_seed, sizeof(states[i].rs_seed)) &&
                all_zero_bytes(states[i].z_share,
                               sizeof(states[i].z_share)) &&
                all_zero_bytes(states[i].release_share,
                               sizeof(states[i].release_share)),
            "finished state shares wiped");
    }

    /* Aborted attempt in Round 2 also wipes bundle shares and state. */
    TEST_ASSERT(sieve_dealer_presign(dealer, bundles, t, NULL) == 0,
                "erasure presign 2");
    TEST_ASSERT(sim_net_corrupt_share(&net, 1U, 2U, -1, 0U, SIEVE_SLOTS,
                                      0U, 13U) == 0,
                "erasure r2 corrupt");
    TEST_ASSERT(
        sieve_online_run_sim(&net, states, keys, bundles, n, sid, 2ULL, mu,
                             outcomes, sigs) == SIEVE_SIGN_ABORT,
        "erasure r2 abort");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(bundles[i].consumed == SIEVE_BUNDLE_CONSUMED,
                    "aborted bundle stays consumed");
        TEST_ASSERT(all_zero_bytes(bundles[i].y_share,
                                   sizeof(bundles[i].y_share)) &&
                        all_zero_bytes(bundles[i].G_share,
                                       sizeof(bundles[i].G_share)) &&
                        all_zero_bytes(bundles[i].u_mask_share,
                                       sizeof(bundles[i].u_mask_share)),
                    "aborted bundle shares wiped");
        TEST_ASSERT(
            all_zero_bytes(states[i].z_share, sizeof(states[i].z_share)) &&
                all_zero_bytes(states[i].release_share,
                               sizeof(states[i].release_share)) &&
                all_zero_bytes(states[i].u_slot_share,
                               sizeof(states[i].u_slot_share)),
            "aborted state shares wiped");
    }

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
        TEST_ASSERT(
            all_zero_bytes(keys[i].s1_share, sizeof(keys[i].s1_share)) &&
                all_zero_bytes(keys[i].s2_share, sizeof(keys[i].s2_share)),
            "freed party key shares wiped");
    }
    sieve_dealer_free(dealer);
    TEST_ASSERT(all_zero_bytes(dealer->sk, sizeof(dealer->sk)) &&
                    all_zero_bytes(dealer->master_seed,
                                   sizeof(dealer->master_seed)),
                "freed dealer secrets wiped");
    sieve_presig_bundles_free(bundles, n);
    free(states);
    free(keys);
    free(dealer);
}

int main(void)
{
    static const size_t ns[3] = {3U, 5U, 7U};
    uint64_t rng =
        0x51E7E00000000000ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;
    size_t idx;

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf("test_online_%d (backend=%s):\n", MLD_CONFIG_PARAMETER_SET,
           sieve_backend_name(sieve_get_backend()));

    for (idx = 0U; idx < 3U; idx++) {
        test_honest_attempts_for_n(ns[idx], &rng);
    }
    test_abort_and_dw1_modes(&rng);
    test_backends_and_r3_check(&rng);
    test_ntt_points_online(&rng);
    test_parallel_k_attempts(&rng);
    test_erasure_after_use_and_abort(&rng);

    printf("test_online_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
