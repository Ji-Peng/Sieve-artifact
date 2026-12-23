#define _POSIX_C_SOURCE 200809L
/*
 * Unit, Lemma 58 lookup, end-to-end differential, wire-byte, and
 * malicious-abort tests for the Quorus 2.0 three-round virtual-lookup
 * threshold ML-DSA online variant (ePrint 2026/3044, Appendix J).
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "baselines/quorus2/q2lut_online.h"
#include "test_util.h"

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

static int32_t abs_i32_val(int32_t x)
{
    return (x < 0) ? -x : x;
}

static uint32_t mod_q_i64(int64_t x)
{
    int64_t r = x % (int64_t)FQ_Q;
    if (r < 0) {
        r += (int64_t)FQ_Q;
    }
    return (uint32_t)r;
}

static int32_t rand_range_i32(uint64_t *rng, int32_t lo, int32_t hi)
{
    uint64_t span = (uint64_t)((int64_t)hi - (int64_t)lo + 1LL);
    uint64_t v = test_rng_next(rng) % span;
    return (int32_t)((int64_t)lo + (int64_t)v);
}

/*
 * Direct naive reference of Procedure 27 step 3 / eq. (55):
 * sum_{k=0..2*beta} chi_{addr((j_open - k) mod q)} mod q.
 */
static uint32_t naive_eval_window(uint32_t j_open,
                                  const uint32_t chi_cells[Q2LUT_CELLS])
{
    uint32_t acc = 0U;
    uint32_t k;

    for (k = 0U; k <= 2U * (uint32_t)MLDSA_BETA; k++) {
        uint32_t j_k = (j_open >= k) ? (j_open - k) : (j_open + FQ_Q - k);
        acc = fq_add(acc, chi_cells[q2lut_addr(j_k)]);
    }
    return acc;
}

/*
 * Verify that the contiguous wrapping window sum matches the naive
 * term-by-term definition across all wrap-around boundaries (around 0,
 * 2*beta, nu, and q - 1) and under worst-case share magnitudes (every cell
 * equal to q - 1).
 */
static void test_window_sum_kernel(uint64_t *rng)
{
    uint32_t chi_rand[Q2LUT_CELLS];
    uint32_t chi_max[Q2LUT_CELLS];
    size_t i;
    uint32_t j_val;

    for (i = 0U; i < Q2LUT_CELLS; i++) {
        chi_rand[i] = test_rand_fq(rng);
        chi_max[i] = FQ_Q - 1U;
    }

    for (j_val = 0U; j_val <= 2U * Q2LUT_NU + 8U; j_val++) {
        TEST_ASSERT(q2lut_eval_window(j_val, chi_rand) ==
                        naive_eval_window(j_val, chi_rand),
                    "window sum matches naive near 0 and nu");
        TEST_ASSERT(q2lut_eval_window(j_val, chi_max) ==
                        naive_eval_window(j_val, chi_max),
                    "max-share window sum matches naive near 0");
    }

    for (j_val = FQ_Q - 2U * Q2LUT_NU - 8U; j_val < FQ_Q; j_val++) {
        TEST_ASSERT(q2lut_eval_window(j_val, chi_rand) ==
                        naive_eval_window(j_val, chi_rand),
                    "window sum matches naive near q - 1");
        TEST_ASSERT(q2lut_eval_window(j_val, chi_max) ==
                        naive_eval_window(j_val, chi_max),
                    "max-share window sum matches naive near q - 1");
    }

    for (i = 0U; i < 400U; i++) {
        j_val = test_rand_fq(rng);
        TEST_ASSERT(q2lut_eval_window(j_val, chi_rand) ==
                        naive_eval_window(j_val, chi_rand),
                    "window sum matches naive on random J");
    }
}

/*
 * Test 1 (Lemma 58 check): for bounds B_z = gamma1 - beta and
 * B_w = gamma2 - beta, verify across boundary and random x values covering
 * all three flag cases (phi_- = 1, phi = 0, phi_+ = 1), all xi in
 * [-beta, beta], and boundary + random starting points r (including
 * r = q - 1, r = 0, and values near q - 1 and nu) that the plaintext
 * lookup bit equals 1{|x + xi| >= Bbar}.
 */
static void test_lemma58_bound(int32_t b_bar, uint64_t *rng)
{
    const int32_t beta = (int32_t)MLDSA_BETA;
    const int32_t edge = b_bar - beta;
    const int32_t x_max = b_bar + beta;
    int32_t x_list[84];
    uint32_t r_list[32];
    uint32_t chi[Q2LUT_CELLS];
    size_t nx = 0U;
    size_t nr = 0U;
    size_t ix, ir, k;
    uint32_t seen_cases = 0U;

    /* Boundary values across all three flag cases. */
    x_list[nx++] = -x_max;
    x_list[nx++] = -x_max + 1;
    x_list[nx++] = -b_bar - 1;
    x_list[nx++] = -b_bar;
    x_list[nx++] = -b_bar + 1;
    x_list[nx++] = -edge - 1;
    x_list[nx++] = -edge;
    x_list[nx++] = -edge + 1;
    x_list[nx++] = -1;
    x_list[nx++] = 0;
    x_list[nx++] = 1;
    x_list[nx++] = edge - 1;
    x_list[nx++] = edge;
    x_list[nx++] = edge + 1;
    x_list[nx++] = b_bar - 1;
    x_list[nx++] = b_bar;
    x_list[nx++] = b_bar + 1;
    x_list[nx++] = x_max - 1;
    x_list[nx++] = x_max;

    /* Random samples inside each of the three flag cases. */
    for (k = 0U; k < 20U; k++) {
        x_list[nx++] = rand_range_i32(rng, -x_max, -edge);
        x_list[nx++] = rand_range_i32(rng, -edge + 1, edge - 1);
        x_list[nx++] = rand_range_i32(rng, edge, x_max);
    }

    /* Boundary starting points r including q - 1, 0, near q - 1, and nu.
     */
    r_list[nr++] = 0U;
    r_list[nr++] = 1U;
    r_list[nr++] = 2U;
    r_list[nr++] = 2U * (uint32_t)MLDSA_BETA - 1U;
    r_list[nr++] = 2U * (uint32_t)MLDSA_BETA;
    r_list[nr++] = 2U * (uint32_t)MLDSA_BETA + 1U;
    r_list[nr++] = Q2LUT_NU - 1U;
    r_list[nr++] = Q2LUT_NU;
    r_list[nr++] = Q2LUT_NU + 1U;
    r_list[nr++] = FQ_Q - 1U;
    r_list[nr++] = FQ_Q - 2U;
    r_list[nr++] = FQ_Q - 3U;
    r_list[nr++] = FQ_Q - 2U * (uint32_t)MLDSA_BETA;
    r_list[nr++] = FQ_Q - 2U * (uint32_t)MLDSA_BETA - 1U;
    r_list[nr++] = FQ_Q - Q2LUT_NU;
    r_list[nr++] = FQ_Q - Q2LUT_NU - 1U;
    while (nr < 32U) {
        r_list[nr++] = test_rand_fq(rng);
    }

    for (ir = 0U; ir < nr; ir++) {
        uint32_t r_val = r_list[ir];
        uint32_t cell_sum = 0U;

        q2lut_build_cells_plain(chi, r_val);
        for (k = 0U; k < Q2LUT_CELLS; k++) {
            TEST_ASSERT(chi[k] == 0U || chi[k] == 1U, "binary cell");
            cell_sum += chi[k];
        }
        TEST_ASSERT(cell_sum == 1U, "exactly one cell is 1");
        if (r_val == FQ_Q - 1U) {
            TEST_ASSERT(chi[Q2LUT_STAR_IDX] == 1U,
                        "r == q - 1 maps to STAR cell");
        } else {
            TEST_ASSERT(chi[r_val & (Q2LUT_NU - 1U)] == 1U,
                        "r < q - 1 maps to r mod nu");
        }

        for (ix = 0U; ix < nx; ix++) {
            int32_t x = x_list[ix];
            uint32_t phi_p = 0U, phi_m = 0U, phi = 0U;
            int32_t sh_x = q2lut_shift(x, b_bar);
            int32_t xi;

            q2lut_edge_flags(x, b_bar, &phi_p, &phi_m, &phi);
            TEST_ASSERT(phi <= 1U && phi == phi_p + phi_m,
                        "at most one edge flag is set");
            if (phi_p == 1U) {
                seen_cases |= 1U;
                TEST_ASSERT(sh_x == x - b_bar, "upper shift x - Bbar");
            } else if (phi_m == 1U) {
                seen_cases |= 2U;
                TEST_ASSERT(sh_x == x + b_bar + 2 * beta,
                            "lower shift x + Bbar + 2*beta");
            } else {
                seen_cases |= 4U;
                TEST_ASSERT(sh_x == -(beta + 1),
                            "interior shift -(beta + 1)");
            }

            for (xi = -beta; xi <= beta; xi++) {
                int32_t xi_hat = xi + sh_x;
                uint32_t j_open =
                    mod_q_i64((int64_t)r_val + (int64_t)xi_hat);
                uint32_t got = q2lut_eval_window(j_open, chi);
                uint32_t exp_pos =
                    (xi_hat >= 0 && xi_hat <= 2 * beta) ? 1U : 0U;
                uint32_t exp_norm =
                    (abs_i32_val(x + xi) >= b_bar) ? 1U : 0U;

                TEST_ASSERT(xi_hat >= -2 * beta - 1 && xi_hat <= 4 * beta,
                            "xi_hat range [-2*beta - 1, 4*beta]");
                TEST_ASSERT(exp_pos == exp_norm,
                            "position check matches norm test");
                TEST_ASSERT(
                    got == exp_norm,
                    "Lemma 58 lookup bit matches 1{|x + xi| >= Bbar}");
            }
        }
    }
    TEST_ASSERT(seen_cases == 7U, "covered all three flag cases");
}

/*
 * Test 3: Exact wire sizes per round per peer and Table 27 cross-check at
 * n = 3 (0.024 / 0.033 / 0.044 MB sent per party per attempt).
 */
static void test_wire_sizes_and_table27(void)
{
    uint64_t n3_party_bytes = 2ULL * (uint64_t)Q2LUT_TOTAL_PEER_BYTES;
    uint64_t n3_rounded_kb = (n3_party_bytes + 500ULL) / 1000ULL;
    uint64_t exp_table27_kb;

#if MLD_CONFIG_PARAMETER_SET == 44
    exp_table27_kb = 24ULL;
#elif MLD_CONFIG_PARAMETER_SET == 65
    exp_table27_kb = 33ULL;
#else
    exp_table27_kb = 44ULL;
#endif

    TEST_ASSERT(Q2LUT_R1_MSG_BYTES == Q2_R1_MSG_BYTES,
                "Round 1 wire bytes equal quorus2 Round 1");
    TEST_ASSERT(Q2LUT_R2_MSG_BYTES == (((23U * Q2_D) + 7U) / 8U),
                "Round 2 wire bytes equal ceil(23 * D / 8)");
    TEST_ASSERT(Q2LUT_R3_MSG_BYTES == Q2_R4_MSG_BYTES,
                "Round 3 wire bytes equal quorus2 Round 4");
    TEST_ASSERT(8ULL * (uint64_t)Q2LUT_TOTAL_PEER_BYTES ==
                    46ULL * (uint64_t)Q2_D + 768ULL,
                "total per-peer bits equal 46*D + 768");
    TEST_ASSERT(n3_rounded_kb == exp_table27_kb,
                "n = 3 per-party total matches Appendix J Table 27");

    printf(
        "  [Q2LUT ML-DSA-%d wire] R1=%zu B, R2=%zu B, R3=%zu B | "
        "per-peer=%zu B (%.3f KB) | n=3 per-party=%" PRIu64
        " B (%.6f MB, Table 27: 0.%03" PRIu64 " MB) | bundle=%zu B\n",
        MLD_CONFIG_PARAMETER_SET, (size_t)Q2LUT_R1_MSG_BYTES,
        (size_t)Q2LUT_R2_MSG_BYTES, (size_t)Q2LUT_R3_MSG_BYTES,
        (size_t)Q2LUT_TOTAL_PEER_BYTES,
        (double)Q2LUT_TOTAL_PEER_BYTES / 1000.0, n3_party_bytes,
        (double)n3_party_bytes / 1000000.0, exp_table27_kb,
        (size_t)Q2LUT_BUNDLE_WIRE_BYTES);
}

/*
 * Test 2 & 3: Shared end-to-end execution across quorum size `n` and point
 * mode `pm`: verifies exact round wire sizes, sigma == 0 agreement with
 * plaintext FIPS 204 norm checks, mldsa-native signature verification,
 * bundle pack/unpack round-trip, and expected FIPS 204 rejection rate.
 */
static void test_quorum_end_to_end(size_t n, shamir_point_mode_t pm,
                                   size_t num_attempts,
                                   int check_rejection_band, uint64_t *rng)
{
    size_t t = (n - 1U) / 2U;
    uint8_t parties[16];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t lut_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];

    sieve_dealer_t *s_dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*s_dealer));
    q2lut_dealer_t *l_dealer =
        (q2lut_dealer_t *)sieve_alloc_aligned(sizeof(*l_dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    q2_key_ext_t *exts =
        (q2_key_ext_t *)sieve_alloc_aligned(n * sizeof(*exts));
    q2lut_online_state_t *states =
        (q2lut_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    q2lut_attempt_bundle_t *bundles =
        (q2lut_attempt_bundle_t *)calloc(n, sizeof(*bundles));
    sieve_dealer_attempt_debug_t *dbg =
        (sieve_dealer_attempt_debug_t *)sieve_alloc_aligned(sizeof(*dbg));
    uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *wire_buf = (uint8_t *)malloc(Q2LUT_BUNDLE_WIRE_BYTES);
    int outcomes[16];
    sim_net_t net;
    size_t accepts = 0U;
    size_t i, att;

    TEST_ASSERT(s_dealer && l_dealer && keys && exts && states &&
                    bundles && dbg && sigs && wire_buf,
                "alloc q2lut quorum structures");

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
        TEST_ASSERT(q2lut_online_state_init(&states[i], n) == 0,
                    "q2lut_online_state_init");
    }
    TEST_ASSERT(sim_net_init(&net, n, Q2LUT_R1_MSG_BYTES,
                             Q2LUT_R2_MSG_BYTES, Q2LUT_R3_MSG_BYTES) == 0,
                "sim_net_init");

    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(lut_seed, sizeof(lut_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen_ex(s_dealer, keys, parties, n, t,
                                       key_seed, share_seed, pm) == 0,
                "sieve_dealer_keygen_ex");
    for (i = 0U; i < n; i++) {
        q2_key_ext_init(&exts[i], &keys[i]);
    }
    TEST_ASSERT(q2lut_dealer_init(l_dealer, parties, n, t, pm, keys[0].pk,
                                  lut_seed) == 0,
                "q2lut_dealer_init");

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
        TEST_ASSERT(q2lut_dealer_presign(l_dealer, bundles, dbg) == 0,
                    "q2lut_dealer_presign");

        /* Exercise wire pack/unpack round-trip on the first attempt. */
        if (att == 0U) {
            q2lut_attempt_bundle_t *unpacked =
                (q2lut_attempt_bundle_t *)calloc(1U, sizeof(*unpacked));
            TEST_ASSERT(unpacked != NULL, "alloc unpacked q2lut bundle");
            q2lut_bundle_pack_wire(wire_buf, &bundles[n - 1U]);
            TEST_ASSERT(q2lut_bundle_unpack_wire(unpacked, &keys[n - 1U],
                                                 wire_buf) == 0,
                        "q2lut_bundle_unpack_wire");
            test_assert_vec_eq(unpacked->y_share, bundles[n - 1U].y_share,
                               Q2_Z, "unpacked y_share");
            test_assert_vec_eq(unpacked->G_share, bundles[n - 1U].G_share,
                               Q2_W, "unpacked G_share");
            test_assert_vec_eq(unpacked->rtilde_share,
                               bundles[n - 1U].rtilde_share, Q2_D,
                               "unpacked rtilde_share");
            test_assert_vec_eq(unpacked->phi_w_share,
                               bundles[n - 1U].phi_w_share, Q2_W,
                               "unpacked phi_w_share");
            test_assert_vec_eq(
                unpacked->chi_share, bundles[n - 1U].chi_share,
                (size_t)Q2_D * Q2LUT_CELLS, "unpacked chi_share");
            test_assert_vec_eq(unpacked->rho_share,
                               bundles[n - 1U].rho_share, Q2_Z,
                               "unpacked rho_share");
            test_assert_vec_eq(unpacked->zero_2t_share,
                               bundles[n - 1U].zero_2t_share, Q2_Z,
                               "unpacked zero_2t_share");
            bundles[n - 1U] = *unpacked;
            free(unpacked);
        }

        rc = q2lut_online_run_sim(&net, states, keys, exts, bundles, n,
                                  sid, (uint64_t)att, mu, outcomes, sigs);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "honest attempt must not abort");

        for (i = 0U; i < n; i++) {
            uint64_t peer_tot = net.bytes_per_peer[i][0] +
                                net.bytes_per_peer[i][1] +
                                net.bytes_per_peer[i][2];
            uint64_t party_tot = net.bytes_sent[i][0] +
                                 net.bytes_sent[i][1] +
                                 net.bytes_sent[i][2];
            TEST_ASSERT(net.bytes_per_peer[i][0] == Q2LUT_R1_MSG_BYTES,
                        "R1 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][1] == Q2LUT_R2_MSG_BYTES,
                        "R2 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][2] == Q2LUT_R3_MSG_BYTES,
                        "R3 bytes per peer");
            TEST_ASSERT(net.bytes_per_peer[i][3] == 0U &&
                            net.bytes_sent[i][3] == 0U,
                        "strictly 3 online rounds");
            TEST_ASSERT(peer_tot == Q2LUT_TOTAL_PEER_BYTES,
                        "total bytes per peer");
            TEST_ASSERT(party_tot == (n - 1U) * Q2LUT_TOTAL_PEER_BYTES,
                        "total bytes sent per party");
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

    {
        double rej_rate = 1.0 - ((double)accepts / (double)num_attempts);
        printf(
            "  [Q2LUT ML-DSA-%d, n=%2zu, t=%zu, %s] accepts=%zu/%zu "
            "(rej=%.1f%%) bytes/peer=%zu bytes/party=%zu\n",
            MLD_CONFIG_PARAMETER_SET, n, t,
            (pm == SHAMIR_POINTS_NTT) ? "ntt" : "seq", accepts,
            num_attempts, 100.0 * rej_rate, (size_t)Q2LUT_TOTAL_PEER_BYTES,
            (n - 1U) * (size_t)Q2LUT_TOTAL_PEER_BYTES);
        TEST_ASSERT(accepts > 0U, "at least one accepted signature");
        if (check_rejection_band) {
            TEST_ASSERT(rej_rate >= 0.55 && rej_rate <= 0.93,
                        "rejection rate in expected FIPS 204 band");
        }
    }

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        q2lut_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    q2lut_dealer_free(l_dealer);
    sieve_dealer_free(s_dealer);
    free(wire_buf);
    free(sigs);
    free(dbg);
    free(bundles);
    free(states);
    free(exts);
    free(keys);
    free(l_dealer);
    free(s_dealer);
}

/*
 * Test SIMD backend equivalence and malicious-security abort / rejection
 * triggers across all three rounds.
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
    uint8_t lut_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    int outcomes[5];

    sieve_dealer_t *s_dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*s_dealer));
    q2lut_dealer_t *l_dealer =
        (q2lut_dealer_t *)sieve_alloc_aligned(sizeof(*l_dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    q2_key_ext_t *exts =
        (q2_key_ext_t *)sieve_alloc_aligned(n * sizeof(*exts));
    q2lut_online_state_t *states =
        (q2lut_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    q2lut_attempt_bundle_t *base_b =
        (q2lut_attempt_bundle_t *)calloc(n, sizeof(*base_b));
    q2lut_attempt_bundle_t *work_b =
        (q2lut_attempt_bundle_t *)calloc(n, sizeof(*work_b));
    uint8_t *sigs_ref = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *sigs_cur = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    sim_net_t net;
    size_t i, b_idx;
    uint64_t winning_ssid = 0ULL;
    int found_acc = 0;

    TEST_ASSERT(s_dealer && l_dealer && keys && exts && states && base_b &&
                    work_b && sigs_ref && sigs_cur,
                "alloc q2lut abort test");
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(q2lut_online_state_init(&states[i], n) == 0,
                    "state init");
    }
    TEST_ASSERT(sim_net_init(&net, n, Q2LUT_R1_MSG_BYTES,
                             Q2LUT_R2_MSG_BYTES, Q2LUT_R3_MSG_BYTES) == 0,
                "sim_net_init");

    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(lut_seed, sizeof(lut_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(s_dealer, keys, parties, n, t,
                                    key_seed, share_seed) == 0,
                "keygen");
    for (i = 0U; i < n; i++) {
        q2_key_ext_init(&exts[i], &keys[i]);
    }
    TEST_ASSERT(
        q2lut_dealer_init(l_dealer, parties, n, t, SHAMIR_POINTS_SEQ,
                          keys[0].pk, lut_seed) == 0,
        "q2lut_dealer_init");

    sieve_set_backend(SIEVE_BACKEND_REF);
    for (i = 0U; i < 80U; i++) {
        int rc_ref;
        fill_det_bytes(mu, sizeof(mu), rng);
        TEST_ASSERT(q2lut_dealer_presign(l_dealer, base_b, NULL) == 0,
                    "presign");
        memcpy(work_b, base_b, n * sizeof(*base_b));
        rc_ref =
            q2lut_online_run_sim(&net, states, keys, exts, work_b, n, sid,
                                 100ULL + i, mu, outcomes, sigs_ref);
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
                rc_cur = q2lut_online_run_sim(&net, states, keys, exts,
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
    TEST_ASSERT(q2lut_online_run_sim(&net, states, keys, exts, work_b, n,
                                     sid, 900ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "reusing consumed bundle must abort");

    /* 2. Tag byte corruption in Round 1 must abort. */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(sim_net_corrupt_byte(&net, 0U, 1U, -1, 5U, 0x01U) == 0,
                "set tag corrupt");
    TEST_ASSERT(q2lut_online_run_sim(&net, states, keys, exts, work_b, n,
                                     sid, 901ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "tag mismatch must abort");

    /* 3. Degree-t share corruption in Round 1 and Round 2 must abort. */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(sim_net_corrupt_share(&net, 0U, 2U, -1, Q2_TAG_BYTES, Q2_W,
                                      7U, 19U) == 0,
                "set R1 share corrupt");
    TEST_ASSERT(q2lut_online_run_sim(&net, states, keys, exts, work_b, n,
                                     sid, 902ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "corrupted R1 G share must abort");

    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(
        sim_net_corrupt_share(&net, 1U, 3U, -1, 0U, Q2_D, 11U, 23U) == 0,
        "set R2 share corrupt");
    TEST_ASSERT(q2lut_online_run_sim(&net, states, keys, exts, work_b, n,
                                     sid, 903ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "corrupted R2 lookup index share must abort");

    /* 4. Consistent non-subgroup G_v in Round 1 must fail dlog and abort.
     */
    sim_net_clear_corrupt(&net);
    memcpy(work_b, base_b, n * sizeof(*base_b));
    for (i = 0U; i < n; i++) {
        work_b[i].G_share[0] = fq_mul(work_b[i].G_share[0], 10U);
    }
    TEST_ASSERT(q2lut_online_run_sim(&net, states, keys, exts, work_b, n,
                                     sid, 904ULL, mu, outcomes,
                                     sigs_cur) == SIEVE_SIGN_ABORT,
                "G_v outside <g> must abort");

    /*
     * 5. Corrupted Round 3 degree-2t share from sender 1 on an accepting
     * attempt causes every honest recipient (i != 1) to reject in Post.
     */
    memcpy(work_b, base_b, n * sizeof(*base_b));
    TEST_ASSERT(
        sim_net_corrupt_share(&net, 2U, 1U, -1, 0U, Q2_Z, 3U, 12345U) == 0,
        "set R3 share corrupt");
    (void)q2lut_online_run_sim(&net, states, keys, exts, work_b, n, sid,
                               winning_ssid, mu, outcomes, sigs_cur);
    for (i = 0U; i < n; i++) {
        if (i != 1U) {
            TEST_ASSERT(
                outcomes[i] == SIEVE_SIGN_REJECT,
                "honest recipient rejects corrupted R3 vector in Post");
        }
    }

    sim_net_free(&net);
    for (i = 0U; i < n; i++) {
        q2lut_online_state_free(&states[i]);
        sieve_party_key_free(&keys[i]);
    }
    q2lut_dealer_free(l_dealer);
    sieve_dealer_free(s_dealer);
    free(sigs_cur);
    free(sigs_ref);
    free(work_b);
    free(base_b);
    free(states);
    free(exts);
    free(keys);
    free(l_dealer);
    free(s_dealer);
}

int main(void)
{
    uint64_t rng =
        0x51324C5554545331ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;

    printf("=== test_quorus2lut (ML-DSA-%d) ===\n",
           MLD_CONFIG_PARAMETER_SET);
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    test_window_sum_kernel(&rng);
    test_lemma58_bound((int32_t)(MLDSA_GAMMA1 - MLDSA_BETA), &rng);
    test_lemma58_bound((int32_t)(MLDSA_GAMMA2 - MLDSA_BETA), &rng);
    test_wire_sizes_and_table27();

    test_quorum_end_to_end(3U, SHAMIR_POINTS_SEQ, 160U, 1, &rng);
    test_quorum_end_to_end(7U, SHAMIR_POINTS_SEQ, 80U, 1, &rng);
    test_quorum_end_to_end(3U, SHAMIR_POINTS_NTT, 40U, 0, &rng);
    test_quorum_end_to_end(7U, SHAMIR_POINTS_NTT, 40U, 0, &rng);
    test_backends_and_aborts(&rng);

    printf("PASS: test_quorus2lut_%d\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
