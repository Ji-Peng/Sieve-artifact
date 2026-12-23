#define _POSIX_C_SOURCE 200809L
/*
 * Unit, differential, wire-byte, and malicious-abort tests for the
 * Quorus 2.0 four-round threshold ML-DSA online baseline.
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "baselines/quorus2/q2_online.h"
#include "test_util.h"

#define Q2_TEST_ATTEMPTS 80U

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

/*
 * Test subgroup discrete-log tables, Q_5 interpolation, and exhaustive
 * LTBitsLocal / LTBits identities (Procedures 2 and 3).
 */
static void test_primitives(uint64_t *rng)
{
    uint32_t g;
    uint32_t cur = 1U;
    size_t b, t_blk, r_blk, s, it;

    q2_init_tables();
    g = q2_subgroup_generator();
    TEST_ASSERT(g > 1U && g < FQ_Q, "valid subgroup generator");

    for (b = 0U; b < Q2_DELTA; b++) {
        int exp = q2_discrete_log(cur);
        TEST_ASSERT(exp == (int)b, "dlog matches exponent in [0, delta)");
        if (b > 0U) {
            TEST_ASSERT(cur != 1U,
                        "generator order is not smaller than delta");
        }
        cur = fq_mul(cur, g);
    }
    TEST_ASSERT(cur == 1U, "g^delta == 1 mod q");

    /* Elements outside <g> must fail discrete log. */
    TEST_ASSERT(q2_discrete_log(0U) == -1, "0 is not in <g>");
    TEST_ASSERT(q2_discrete_log(FQ_Q) == -1, "q is out of range");
    TEST_ASSERT(q2_discrete_log(10U) == -1,
                "primitive root 10 has order q-1 > delta");

    /* Exhaustive check of Q_5(s) = 1{s >= 16} for s = 0..23. */
    for (s = 0U; s <= Q2_SCORE_DEG; s++) {
        uint32_t exp_val = (s >= Q2_SCORE_THRESHOLD) ? 1U : 0U;
        TEST_ASSERT(q2_eval_q5_plain((uint32_t)s) == exp_val,
                    "Q_5(s) == 1{s >= 16}");
    }

    /* Exhaustive check of Procedure 3 (LTBitsLocal) on 5-bit and 4-bit
     * blocks. */
    for (t_blk = 0U; t_blk < 32U; t_blk++) {
        for (r_blk = 0U; r_blk < 32U; r_blk++) {
            uint32_t mono[31];
            uint32_t L_val = 0U, E_val = 0U;
            uint32_t sub;
            for (sub = 1U; sub <= 31U; sub++) {
                mono[sub - 1U] =
                    (((uint32_t)r_blk & sub) == sub) ? 1U : 0U;
            }
            q2_ltbits_local(5U, (uint32_t)t_blk, mono, &L_val, &E_val);
            TEST_ASSERT(L_val == ((t_blk < r_blk) ? 1U : 0U),
                        "5-bit LTBitsLocal L");
            TEST_ASSERT(E_val == ((t_blk == r_blk) ? 1U : 0U),
                        "5-bit LTBitsLocal E");
            TEST_ASSERT(fq_mul(L_val, E_val) == 0U, "L * E == 0");
        }
    }

    for (t_blk = 0U; t_blk < 16U; t_blk++) {
        for (r_blk = 0U; r_blk < 16U; r_blk++) {
            uint32_t mono[15];
            uint32_t L_val = 0U, E_val = 0U;
            uint32_t sub;
            for (sub = 1U; sub <= 15U; sub++) {
                mono[sub - 1U] =
                    (((uint32_t)r_blk & sub) == sub) ? 1U : 0U;
            }
            q2_ltbits_local(4U, (uint32_t)t_blk, mono, &L_val, &E_val);
            TEST_ASSERT(L_val == ((t_blk < r_blk) ? 1U : 0U),
                        "4-bit LTBitsLocal L");
            TEST_ASSERT(E_val == ((t_blk == r_blk) ? 1U : 0U),
                        "4-bit LTBitsLocal E");
        }
    }

    /* Test Shamir-shared LTBits over n = 5, t = 2 on 200 edge & random
     * pairs. */
    {
        const size_t n = 5U, t = 2U;
        uint8_t parties[5] = {1U, 2U, 3U, 4U, 5U};
        shamir_parity_t par;
        TEST_ASSERT(shamir_parity_init(&par, parties, n, t) == 0,
                    "parity init");

        for (it = 0U; it < 200U; it++) {
            static const size_t widths[5] = {5U, 5U, 5U, 4U, 4U};
            static const size_t shifts[5] = {18U, 13U, 8U, 4U, 0U};
            uint32_t T_val = (it == 0U)   ? 0U
                             : (it == 1U) ? (FQ_Q - 1U)
                                          : test_rand_fq_edge(rng);
            uint32_t r_val = (it == 2U) ? T_val : test_rand_fq_edge(rng);
            uint32_t theta = test_rand_fq(rng);
            uint32_t mono_plain[Q2_MONO_PER_MASK];
            uint32_t pow_plain[Q2_SCORE_DEG];
            uint32_t mono_sh[5][Q2_MONO_PER_MASK];
            uint32_t pow_sh[5][Q2_SCORE_DEG];
            uint32_t *m_ptrs[5], *p_ptrs[5];
            uint32_t l1_sh[5], u_sh[5], out_sh[5];
            const uint32_t *u_cptrs[5], *o_cptrs[5];
            uint32_t u_open = 0U, out_recon = 0U;
            uint8_t s1[32], s2[32];
            size_t pos = 0U, bi, i;
            uint32_t p_cur = theta;

            for (bi = 0U; bi < 5U; bi++) {
                uint32_t bm = ((uint32_t)1U << widths[bi]) - 1U;
                uint32_t rb = (r_val >> shifts[bi]) & bm;
                uint32_t sub;
                for (sub = 1U; sub <= bm; sub++) {
                    mono_plain[pos++] = ((rb & sub) == sub) ? 1U : 0U;
                }
            }
            for (bi = 0U; bi < Q2_SCORE_DEG; bi++) {
                pow_plain[bi] = p_cur;
                p_cur = fq_mul(p_cur, theta);
            }
            for (i = 0U; i < n; i++) {
                m_ptrs[i] = mono_sh[i];
                p_ptrs[i] = pow_sh[i];
            }
            fill_det_bytes(s1, sizeof(s1), rng);
            fill_det_bytes(s2, sizeof(s2), rng);
            TEST_ASSERT(shamir_share_gen(m_ptrs, mono_plain, parties, n, t,
                                         Q2_MONO_PER_MASK, s1) == 0,
                        "share mono");
            TEST_ASSERT(shamir_share_gen(p_ptrs, pow_plain, parties, n, t,
                                         Q2_SCORE_DEG, s2) == 0,
                        "share pow");

            for (i = 0U; i < n; i++) {
                q2_ltbits_prepare(T_val, mono_sh[i], pow_sh[i][0],
                                  &l1_sh[i], &u_sh[i]);
                u_cptrs[i] = &u_sh[i];
            }
            TEST_ASSERT(shamir_reconstruct_checked(&u_open, &par, u_cptrs,
                                                   1U) == 0,
                        "open masked score");

            for (i = 0U; i < n; i++) {
                out_sh[i] = q2_ltbits_eval(u_open, l1_sh[i], pow_sh[i]);
                o_cptrs[i] = &out_sh[i];
            }
            TEST_ASSERT(shamir_reconstruct_checked(&out_recon, &par,
                                                   o_cptrs, 1U) == 0,
                        "reconstruct LTBits output");
            TEST_ASSERT(out_recon == ((T_val < r_val) ? 1U : 0U),
                        "LTBits matches 1{T < r}");
        }
        shamir_parity_free(&par);
    }
}

/*
 * Test exact wire byte formula (92*D + 768 bits), plaintext FIPS 204
 * rejection decision agreement, mldsa-native verification, and bundle
 * wire serialization for quorum size `n` and evaluation point mode `pm`.
 */
static void test_quorum_end_to_end(size_t n, shamir_point_mode_t pm,
                                   size_t num_attempts, uint64_t *rng)
{
    size_t t = (n - 1U) / 2U;
    uint8_t parties[16];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t q2_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];

    sieve_dealer_t *s_dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*s_dealer));
    q2_dealer_t *q_dealer =
        (q2_dealer_t *)sieve_alloc_aligned(sizeof(*q_dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    q2_key_ext_t *exts =
        (q2_key_ext_t *)sieve_alloc_aligned(n * sizeof(*exts));
    q2_online_state_t *states =
        (q2_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    q2_attempt_bundle_t *bundles =
        (q2_attempt_bundle_t *)calloc(n, sizeof(*bundles));
    sieve_dealer_attempt_debug_t *dbg =
        (sieve_dealer_attempt_debug_t *)sieve_alloc_aligned(sizeof(*dbg));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *wire_buf = (uint8_t *)malloc(Q2_BUNDLE_WIRE_BYTES);
    int outcomes[16];
    sim_net_t net;
    size_t accepts = 0U;
    size_t i, att;

    TEST_ASSERT(s_dealer && q_dealer && keys && exts && states &&
                    bundles && dbg && sigs && wire_buf,
                "alloc quorum structures");

    /* Exact Table 3 formula check: 92*D + 768 bits == 8 *
     * Q2_TOTAL_PEER_BYTES. */
    TEST_ASSERT((92ULL * (uint64_t)Q2_D + 768ULL) ==
                    8ULL * (uint64_t)Q2_TOTAL_PEER_BYTES,
                "exact 92D + 768 bit count");

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
        TEST_ASSERT(q2_online_state_init(&states[i], n) == 0,
                    "q2_online_state_init");
    }
    TEST_ASSERT(sim_net_init(&net, n, Q2_R1_MSG_BYTES, Q2_R3_MSG_BYTES,
                             Q2_R4_MSG_BYTES) == 0,
                "sim_net_init");

    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(q2_seed, sizeof(q2_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen_ex(s_dealer, keys, parties, n, t,
                                       key_seed, share_seed, pm) == 0,
                "sieve_dealer_keygen_ex");
    for (i = 0U; i < n; i++) {
        q2_key_ext_init(&exts[i], &keys[i]);
    }
    TEST_ASSERT(q2_dealer_init(q_dealer, parties, n, t, pm, keys[0].pk,
                               q2_seed) == 0,
                "q2_dealer_init");

    for (att = 0U; att < num_attempts; att++) {
        uint8_t msg[48];
        uint8_t mu[MLDSA_CRHBYTES];
        uint32_t sig_sh[16];
        const uint32_t *sig_ptrs[16];
        uint32_t sigma_recon = 0U;
        int plain_secret_acc = 0;
        int plain_full_acc = 0;
        int rc;

        fill_det_bytes(msg, sizeof(msg), rng);
        TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                     NULL, 0U) == 0,
                    "sieve_compute_mu");
        TEST_ASSERT(q2_dealer_presign(q_dealer, bundles, dbg) == 0,
                    "q2_dealer_presign");

        /* Exercise wire pack/unpack round-trip on the first attempt. */
        if (att == 0U) {
            q2_attempt_bundle_t *unpacked =
                (q2_attempt_bundle_t *)calloc(1U, sizeof(*unpacked));
            TEST_ASSERT(unpacked != NULL, "alloc unpacked");
            q2_bundle_pack_wire(wire_buf, &bundles[n - 1U]);
            TEST_ASSERT(q2_bundle_unpack_wire(unpacked, &keys[n - 1U],
                                              wire_buf) == 0,
                        "q2_bundle_unpack_wire");
            test_assert_vec_eq(unpacked->w_share, bundles[n - 1U].w_share,
                               Q2_W, "unpacked w_share");
            test_assert_vec_eq(unpacked->r_share, bundles[n - 1U].r_share,
                               Q2_D, "unpacked r_share");
            bundles[n - 1U] = *unpacked;
            free(unpacked);
        }

        rc = q2_online_run_sim(&net, states, keys, exts, bundles, n, sid,
                               (uint64_t)att, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "honest attempt must not abort");

        for (i = 0U; i < n; i++) {
            uint64_t peer_tot =
                net.bytes_per_peer[i][0] + net.bytes_per_peer[i][1] +
                net.bytes_per_peer[i][2] + net.bytes_per_peer[i][3];
            TEST_ASSERT(net.bytes_per_peer[i][0] == Q2_R1_MSG_BYTES,
                        "R1 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][1] == Q2_R2_MSG_BYTES,
                        "R2 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][2] == Q2_R3_MSG_BYTES,
                        "R3 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][3] == Q2_R4_MSG_BYTES,
                        "R4 bytes per peer");
            TEST_ASSERT(peer_tot * 8ULL == 92ULL * (uint64_t)Q2_D + 768ULL,
                        "peer bits match 92D + 768");
            sig_sh[i] = states[i].sigma_share;
            sig_ptrs[i] = &sig_sh[i];
        }

        TEST_ASSERT(
            shamir_reconstruct_checked(&sigma_recon, &keys[0].parity_t,
                                       sig_ptrs, 1U) == 0,
            "reconstruct sigma in test");
        TEST_ASSERT(sigma_recon <= Q2_D, "sigma in [0, D]");

        sieve_dealer_check_rejection_plain(
            s_dealer, dbg, &states[0].c_poly, &plain_secret_acc,
            &plain_full_acc);
        TEST_ASSERT(
            ((sigma_recon == 0U) ? 1 : 0) == plain_secret_acc,
            "sigma == 0 agrees with plaintext FIPS 204 secret checks");
        TEST_ASSERT(((rc == SIEVE_SIGN_ACCEPT) ? 1 : 0) == plain_full_acc,
                    "outcome agrees with full plaintext FIPS 204 check");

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

    printf(
        "  [Q2 ML-DSA-%d, n=%2zu, t=%zu, %s] accepts=%zu/%zu "
        "bytes/peer=%zu (%llu bits)\n",
        MLD_CONFIG_PARAMETER_SET, n, t,
        (pm == SHAMIR_POINTS_NTT) ? "ntt" : "seq", accepts, num_attempts,
        (size_t)Q2_TOTAL_PEER_BYTES,
        (unsigned long long)(8ULL * (uint64_t)Q2_TOTAL_PEER_BYTES));
    TEST_ASSERT(accepts > 0U, "at least one accepted signature");

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        q2_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    q2_dealer_free(q_dealer);
    sieve_dealer_free(s_dealer);
    free(wire_buf);
    free(sigs);
    free(dbg);
    free(bundles);
    free(states);
    free(exts);
    free(keys);
    free(q_dealer);
    free(s_dealer);
}

/*
 * Test SIMD backend equivalence and malicious-security abort triggers.
 */
static void test_backends_and_aborts(uint64_t *rng)
{
    static const sieve_backend_t all_be[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    const size_t n = 5U, t = 2U;
    uint8_t parties[5] = {1U, 2U, 3U, 4U, 5U};
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t q2_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    int outcomes[5];

    sieve_dealer_t *s_dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*s_dealer));
    q2_dealer_t *q_dealer =
        (q2_dealer_t *)sieve_alloc_aligned(sizeof(*q_dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    q2_key_ext_t *exts =
        (q2_key_ext_t *)sieve_alloc_aligned(n * sizeof(*exts));
    q2_online_state_t *states =
        (q2_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    q2_attempt_bundle_t *base_b =
        (q2_attempt_bundle_t *)calloc(n, sizeof(*base_b));
    q2_attempt_bundle_t *work_b =
        (q2_attempt_bundle_t *)calloc(n, sizeof(*work_b));
    uint8_t *sigs_ref = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *sigs_cur = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    sim_net_t net;
    size_t i, b_idx;
    uint64_t winning_ssid = 0ULL;
    int found_acc = 0;

    TEST_ASSERT(s_dealer && q_dealer && keys && exts && states && base_b &&
                    work_b && sigs_ref && sigs_cur,
                "alloc abort test");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(q2_online_state_init(&states[i], n) == 0,
                    "state init");
    }
    TEST_ASSERT(sim_net_init(&net, n, Q2_R1_MSG_BYTES, Q2_R3_MSG_BYTES,
                             Q2_R4_MSG_BYTES) == 0,
                "sim_net_init");

    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(q2_seed, sizeof(q2_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(s_dealer, keys, parties, n, t,
                                    key_seed, share_seed) == 0,
                "keygen");
    for (i = 0U; i < n; i++) {
        q2_key_ext_init(&exts[i], &keys[i]);
    }
    TEST_ASSERT(q2_dealer_init(q_dealer, parties, n, t, SHAMIR_POINTS_SEQ,
                               keys[0].pk, q2_seed) == 0,
                "q2_dealer_init");

    sieve_set_backend(SIEVE_BACKEND_REF);
    for (i = 0U; i < 60U; i++) {
        int rc_ref;
        fill_det_bytes(mu, sizeof(mu), rng);
        TEST_ASSERT(q2_dealer_presign(q_dealer, base_b, NULL) == 0,
                    "presign");
        memcpy(work_b, base_b, n * sizeof(*base_b));
        TEST_ASSERT(setenv("Q2_LEGACY", "1", 1) == 0, "select legacy");
        rc_ref =
            q2_online_run_sim(&net, states, keys, exts, work_b, n, sid,
                              100ULL + i, mu, outcomes, sigs_ref);
        {
            uint8_t *wire[4];
            size_t lens[4][25];
            uint8_t present[4][25];
            uint32_t sigma[5];
            int previous[5];
            size_t round, slot;
            int rc_opt;
            TEST_ASSERT(n == 5U, "wire snapshot dimensions");
            for (round = 0; round < 4; round++) {
                size_t bytes = net.round_cap[round] * n * n;
                wire[round] = malloc(bytes);
                TEST_ASSERT(wire[round] != NULL,
                            "wire snapshot allocation");
                memcpy(wire[round], net.round_buf[round], bytes);
                memcpy(lens[round], net.round_len[round],
                       n * n * sizeof(size_t));
                memcpy(present[round], net.round_present[round], n * n);
            }
            for (slot = 0; slot < n; slot++) {
                sigma[slot] = states[slot].sigma_share;
                previous[slot] = outcomes[slot];
            }
            TEST_ASSERT(unsetenv("Q2_LEGACY") == 0, "select optimized");
            memcpy(work_b, base_b, n * sizeof(*base_b));
            rc_opt =
                q2_online_run_sim(&net, states, keys, exts, work_b, n, sid,
                                  100ULL + i, mu, outcomes, sigs_cur);
            TEST_ASSERT(rc_opt == rc_ref, "legacy and optimized result");
            for (slot = 0; slot < n; slot++) {
                TEST_ASSERT(sigma[slot] == states[slot].sigma_share &&
                                previous[slot] == outcomes[slot],
                            "legacy and optimized shares and decisions");
            }
            for (round = 0; round < 4; round++) {
                for (slot = 0; slot < n * n; slot++) {
                    TEST_ASSERT(present[round][slot] ==
                                        net.round_present[round][slot] &&
                                    lens[round][slot] ==
                                        net.round_len[round][slot],
                                "legacy and optimized message lengths");
                    if (present[round][slot]) {
                        TEST_ASSERT(memcmp(wire[round] +
                                               slot * net.round_cap[round],
                                           net.round_buf[round] +
                                               slot * net.round_cap[round],
                                           lens[round][slot]) == 0,
                                    "legacy and optimized wire bytes");
                    }
                }
                free(wire[round]);
            }
            if (rc_ref == SIEVE_SIGN_ACCEPT) {
                TEST_ASSERT(memcmp(sigs_ref, sigs_cur,
                                   n * (size_t)MLDSA_CRYPTO_BYTES) == 0,
                            "legacy and optimized signatures");
            }
        }
        if (rc_ref == SIEVE_SIGN_ACCEPT) {
            found_acc = 1;
            winning_ssid = 100ULL + i;
            for (b_idx = 1U; b_idx < 4U; b_idx++) {
                int rc_cur;
                if (!sieve_backend_available(all_be[b_idx])) {
                    continue;
                }
                sieve_set_backend(all_be[b_idx]);
                memcpy(work_b, base_b, n * sizeof(*base_b));
                rc_cur = q2_online_run_sim(&net, states, keys, exts,
                                           work_b, n, sid, winning_ssid,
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
    TEST_ASSERT(found_acc == 1, "found accepting attempt");
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    /* 1. Consumed bundle reuse must abort immediately. */
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 900ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "reusing consumed bundle must abort");

    /* 2. Tag byte corruption in Round 1 must abort. */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(sim_net_corrupt_byte(&net, 0U, 1U, -1, 5U, 0x01U) == 0,
                "set tag corrupt");
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 901ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "tag mismatch must abort");

    /* 3. Degree-t share corruption in Round 1, Round 2, and Round 3 must
     * abort. */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(sim_net_corrupt_share(&net, 0U, 2U, -1, Q2_TAG_BYTES, Q2_W,
                                      7U, 19U) == 0,
                "set R1 share corrupt");
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 902ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "corrupted R1 G share must abort");

    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(
        sim_net_corrupt_share(&net, 1U, 3U, -1, 0U, Q2_D, 11U, 23U) == 0,
        "set R2 share corrupt");
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 903ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "corrupted R2 xhat share must abort");

    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(sim_net_corrupt_share(&net, 2U, 4U, -1, 0U, 2U * Q2_D, 17U,
                                      29U) == 0,
                "set R3 share corrupt");
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 904ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "corrupted R3 score share must abort");

    /* 4. Consistent non-subgroup G_v in Round 1 must fail dlog and abort.
     */
    sim_net_clear_corrupt(&net);
    memcpy(work_b, base_b, n * sizeof(*base_b));
    for (i = 0U; i < n; i++) {
        work_b[i].G_share[0] = fq_mul(work_b[i].G_share[0], 10U);
    }
    TEST_ASSERT(
        q2_online_run_sim(&net, states, keys, exts, work_b, n, sid, 905ULL,
                          mu, outcomes, sigs_cur) == SIEVE_SIGN_ABORT,
        "G_v outside <g> must abort");

    /* 5. Corrupted Round 4 degree-2t share from sender 1 on an accepting
     * attempt causes every honest recipient (i != 1) to reject in Post. */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(
        sim_net_corrupt_share(&net, 3U, 1U, -1, 0U, Q2_Z, 3U, 12345U) == 0,
        "set R4 share corrupt");
    (void)q2_online_run_sim(&net, states, keys, exts, work_b, n, sid,
                            winning_ssid, mu, outcomes, sigs_cur);
    for (i = 0U; i < n; i++) {
        if (i != 1U) {
            TEST_ASSERT(
                outcomes[i] == SIEVE_SIGN_REJECT,
                "honest recipient rejects corrupted R4 vector in Post");
        }
    }

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        q2_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    q2_dealer_free(q_dealer);
    sieve_dealer_free(s_dealer);
    free(sigs_cur);
    free(sigs_ref);
    free(work_b);
    free(base_b);
    free(states);
    free(exts);
    free(keys);
    free(q_dealer);
    free(s_dealer);
}

int main(void)
{
    uint64_t rng =
        0x5132544553543031ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;

    printf("=== test_quorus2 (ML-DSA-%d) ===\n", MLD_CONFIG_PARAMETER_SET);
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    test_primitives(&rng);
    test_quorum_end_to_end(3U, SHAMIR_POINTS_SEQ, Q2_TEST_ATTEMPTS, &rng);
    test_quorum_end_to_end(5U, SHAMIR_POINTS_SEQ, 30U, &rng);
    test_quorum_end_to_end(7U, SHAMIR_POINTS_SEQ, 30U, &rng);
    test_quorum_end_to_end(3U, SHAMIR_POINTS_NTT, 30U, &rng);
    test_quorum_end_to_end(7U, SHAMIR_POINTS_NTT, 30U, &rng);
    test_quorum_end_to_end(15U, SHAMIR_POINTS_NTT, 16U, &rng);
    test_backends_and_aborts(&rng);

    printf("PASS: test_quorus2_%d\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
