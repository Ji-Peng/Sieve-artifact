/*
 * Correctness, fault-tolerance, exact blame-set identification, abort-mode
 * equivalence, distributed-preprocessing integration, and per-round
 * communication/cycle benchmarks for robust online modes A3 (n >= 4*t + 1,
 * 3 rounds) and B5 (n >= 3*t + 1, 5 rounds).
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prep/prep.h"
#include "protocol/protocol.h"
#include "test_util.h"

#define EQUIV_ATTEMPTS 40U
#define RANDOM_STRESS_TRIALS 18U
#define BENCH_SAMPLES 9
#define BENCH_ITERS 40

typedef struct {
    size_t n;
    size_t t;
} quorum_spec_t;

static inline uint64_t read_cycles_robust(void)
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

static inline void robust_compiler_barrier(const void *p)
{
    __asm__ volatile("" : : "r"(p) : "memory");
}

static int cmp_u64_robust(const void *a, const void *b)
{
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

static void sample_corrupt_slots(size_t *out_slots, size_t n, size_t k,
                                 uint64_t *rng)
{
    size_t pool[32];
    size_t i;

    for (i = 0U; i < n; i++) {
        pool[i] = i;
    }
    for (i = 0U; i < k; i++) {
        size_t pick = i + (size_t)(test_rng_next(rng) % (uint64_t)(n - i));
        size_t tmp = pool[i];
        pool[i] = pool[pick];
        pool[pick] = tmp;
        out_slots[i] = pool[i];
    }
}

/*
 * Return payload layout (byte offset and number of 23-bit F_q elements)
 * for share-carrying rounds in Mode A3 or Mode B5.
 */
static void round_share_layout(sieve_online_mode_t mode, size_t round,
                               size_t *offset_out, size_t *elems_out)
{
    if (mode == SIEVE_MODE_ROBUST_A3) {
        if (round == 0U) {
            *offset_out = SIEVE_TAG_BYTES;
            *elems_out = SIEVE_W1_PACKED_LEN;
        } else if (round == 1U) {
            *offset_out = 0U;
            *elems_out = SIEVE_SLOTS;
        } else {
            *offset_out = 0U;
            *elems_out = SIEVE_Z;
        }
        return;
    }

    if (round == 0U) {
        *offset_out = 0U;
        *elems_out = 0U;
    } else if (round == 1U) {
        *offset_out = 0U;
        *elems_out = SIEVE_W1_PACKED_LEN;
    } else if (round == 2U) {
        *offset_out = 0U;
        *elems_out = SIEVE_SLOTS;
    } else if (round == 3U) {
        *offset_out = 0U;
        *elems_out = 1U;
    } else {
        *offset_out = 0U;
        *elems_out = SIEVE_Z;
    }
}

/*
 * Assert that every honest party's local blame masks and party-ID lists
 * match the exact ground-truth per-link fault matrices (`exp_wrong`,
 * `exp_omit`, `exp_diff`), that no honest party is ever accused, and that
 * the union of identified wrong-share senders across honest parties equals
 * the exact set of parties that sent at least one wrong share to an honest
 * party.
 */
static void verify_blame_exact(size_t n, const uint8_t *parties,
                               const uint8_t *honest_mask,
                               const sieve_blame_t *blames,
                               const uint8_t *exp_wrong,
                               const uint8_t *exp_omit,
                               const uint8_t *exp_diff,
                               const char *ctx_label)
{
    uint8_t union_got_wrong[16] = {0};
    uint8_t union_exp_wrong[16] = {0};
    size_t h, k;

    for (h = 0U; h < n; h++) {
        size_t cnt_w = 0U, cnt_o = 0U, cnt_d = 0U, cnt_a = 0U;
        if (!honest_mask[h]) {
            continue;
        }

        for (k = 0U; k < n; k++) {
            uint8_t ew = exp_wrong[h * 16U + k];
            uint8_t eo = exp_omit[h * 16U + k];
            uint8_t ed = exp_diff[h * 16U + k];
            uint8_t ea = (uint8_t)(ew | eo | ed);

            if (honest_mask[k]) {
                TEST_ASSERT(blames[h].wrong_mask[k] == 0U &&
                                blames[h].omit_mask[k] == 0U &&
                                blames[h].diff_mask[k] == 0U &&
                                blames[h].any_mask[k] == 0U,
                            ctx_label);
            }

            TEST_ASSERT((blames[h].wrong_mask[k] != 0U) == (ew != 0U),
                        ctx_label);
            TEST_ASSERT((blames[h].omit_mask[k] != 0U) == (eo != 0U),
                        ctx_label);
            TEST_ASSERT((blames[h].diff_mask[k] != 0U) == (ed != 0U),
                        ctx_label);
            TEST_ASSERT((blames[h].any_mask[k] != 0U) == (ea != 0U),
                        ctx_label);

            if (ew) {
                TEST_ASSERT(blames[h].wrong_parties[cnt_w] == parties[k],
                            ctx_label);
                cnt_w++;
                union_exp_wrong[k] = 1U;
            }
            if (eo) {
                TEST_ASSERT(blames[h].omit_parties[cnt_o] == parties[k],
                            ctx_label);
                cnt_o++;
            }
            if (ed) {
                TEST_ASSERT(blames[h].diff_parties[cnt_d] == parties[k],
                            ctx_label);
                cnt_d++;
            }
            if (ea) {
                TEST_ASSERT(blames[h].any_parties[cnt_a] == parties[k],
                            ctx_label);
                cnt_a++;
            }
            if (blames[h].wrong_mask[k]) {
                union_got_wrong[k] = 1U;
            }
        }

        TEST_ASSERT(blames[h].num_wrong == cnt_w, ctx_label);
        TEST_ASSERT(blames[h].num_omit == cnt_o, ctx_label);
        TEST_ASSERT(blames[h].num_diff == cnt_d, ctx_label);
        TEST_ASSERT(blames[h].num_any == cnt_a, ctx_label);
    }

    for (k = 0U; k < n; k++) {
        TEST_ASSERT(union_got_wrong[k] == union_exp_wrong[k], ctx_label);
    }
}

static int run_mode_sim(sieve_online_mode_t mode, sim_net_t *net,
                        sieve_online_state_t *states,
                        const sieve_party_key_t *keys,
                        sieve_presig_bundle_t *bundles, size_t n,
                        const uint8_t sid[SIEVE_SID_BYTES], uint64_t pid,
                        const uint8_t mu[MLDSA_CRHBYTES],
                        const uint8_t *honest_mask, int *outcomes,
                        uint8_t *sigs_out, sieve_blame_t *blames_out)
{
    if (mode == SIEVE_MODE_ROBUST_A3) {
        return sieve_online_a3_run_sim(net, states, keys, bundles, n, sid,
                                       pid, mu, honest_mask, outcomes,
                                       sigs_out, blames_out);
    }
    return sieve_online_b5_run_sim(net, states, keys, bundles, n, sid, pid,
                                   mu, honest_mask, outcomes, sigs_out,
                                   blames_out);
}

/*
 * Verify for one quorum `(mode, n, t)`:
 *   1. Fault-free execution across EQUIV_ATTEMPTS attempts produces the
 *      exact same outcomes and signatures as Abort mode, matches plaintext
 *      FIPS 204 rejection checks, has empty blame sets, and sends exact
 *      expected wire bytes per peer in every round.
 *   2. Under up to `t` corrupt parties injecting random share errors,
 *      single-coordinate share errors, targeted errors to proper subsets
 * of honest parties, Round-1 tag errors, withheld messages, and mixed
 *      multi-round faults (tested on both accepted and rejected attempts),
 *      every honest party outputs the exact valid signature or FIPS
 *      rejection, honest outputs agree, and blame sets match the exact
 *      corrupted senders with zero honest parties accused.
 *   3. Exceeding `t` corrupted shares (`t + 1` corrupt parties) aborts
 *      cleanly without producing an invalid signature.
 */
static void test_robust_quorum(sieve_online_mode_t mode, size_t n,
                               size_t t, uint64_t *rng)
{
    const size_t num_rounds = (mode == SIEVE_MODE_ROBUST_A3) ? 3U : 5U;
    const size_t d_w1_rob = (mode == SIEVE_MODE_ROBUST_A3) ? (2U * t) : t;
    uint8_t parties[16];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];

    sieve_dealer_t *dealer_abort =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer_abort));
    sieve_dealer_t *dealer_rob =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer_rob));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_party_key_t *keys_abort =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys_abort));
    sieve_online_state_t *states_abort =
        (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                    sizeof(*states_abort));
    sieve_online_state_t *states_rob =
        (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                    sizeof(*states_rob));
    sieve_presig_bundle_t *bundles_abort =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles_abort));
    sieve_presig_bundle_t *bundles_rob =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles_rob));
    sieve_presig_bundle_t *saved_acc_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*saved_acc_bundles));
    sieve_presig_bundle_t *saved_rej_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*saved_rej_bundles));
    sieve_presig_bundle_t *work_bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*work_bundles));
    sieve_dealer_attempt_debug_t *dbg =
        (sieve_dealer_attempt_debug_t *)sieve_alloc_aligned(sizeof(*dbg));
    uint8_t *sigs_abort =
        (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    uint8_t *sigs_rob = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
    int outcomes_abort[16];
    int outcomes_rob[16];
    sieve_blame_t blames[16];
    sim_net_t net_abort;
    sim_net_t net_rob;

    uint8_t saved_acc_msg[48];
    uint8_t saved_acc_mu[MLDSA_CRHBYTES];
    uint8_t saved_acc_sig[MLDSA_CRYPTO_BYTES];
    uint64_t saved_acc_pid = 0ULL;
    int have_acc = 0;

    uint8_t saved_rej_mu[MLDSA_CRHBYTES];
    uint64_t saved_rej_pid = 0ULL;
    int have_rej = 0;

    size_t accepts = 0U;
    size_t i, att;

    TEST_ASSERT(dealer_abort && dealer_rob && keys && keys_abort &&
                    states_abort && states_rob && bundles_abort &&
                    bundles_rob && saved_acc_bundles &&
                    saved_rej_bundles && work_bundles && dbg &&
                    sigs_abort && sigs_rob,
                "alloc test_robust_quorum");

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
        TEST_ASSERT(sieve_online_state_init(&states_abort[i], n) == 0,
                    "init abort state");
        TEST_ASSERT(sieve_online_state_init(&states_rob[i], n) == 0,
                    "init robust state");
    }
    TEST_ASSERT(sim_net_init(&net_abort, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "init net_abort");
    TEST_ASSERT(sim_net_init(&net_rob, n, SIEVE_R1_MSG_BYTES,
                             SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES) == 0,
                "init net_rob");

    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);

    TEST_ASSERT(sieve_dealer_keygen(dealer_abort, keys_abort, parties, n,
                                    t, key_seed, share_seed) == 0,
                "dealer_keygen abort");
    TEST_ASSERT(sieve_dealer_keygen(dealer_rob, keys, parties, n, t,
                                    key_seed, share_seed) == 0,
                "dealer_keygen robust");

    /* 1. Fault-free equivalence with Abort mode + wire byte verification
     */
    for (att = 0U; (!have_acc || !have_rej || att < EQUIV_ATTEMPTS);
         att++) {
        uint8_t msg[48];
        uint8_t mu[MLDSA_CRHBYTES];
        uint8_t all_honest[16];
        uint8_t zero_mat[16][16];
        int plain_sec = 0, plain_full = 0;
        int rc_ab, rc_rb;
        uint64_t pid = 1000ULL + (uint64_t)att;

        TEST_ASSERT(att < 200U, "found both accepted and rejected runs");

        fill_det_bytes(msg, sizeof(msg), rng);
        TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                     NULL, 0U) == 0,
                    "compute_mu");

        TEST_ASSERT(
            sieve_dealer_presign(dealer_abort, bundles_abort, t, dbg) == 0,
            "presign abort");
        TEST_ASSERT(sieve_dealer_presign_mode(dealer_rob, bundles_rob,
                                              mode, d_w1_rob, NULL) == 0,
                    "presign robust");

        if (!have_acc || !have_rej) {
            memcpy(work_bundles, bundles_rob, n * sizeof(*bundles_rob));
        }

        rc_ab = sieve_online_run_sim(&net_abort, states_abort, keys_abort,
                                     bundles_abort, n, sid, pid, mu,
                                     outcomes_abort, sigs_abort);
        rc_rb = run_mode_sim(mode, &net_rob, states_rob, keys, bundles_rob,
                             n, sid, pid, mu, NULL, outcomes_rob, sigs_rob,
                             blames);

        TEST_ASSERT(
            rc_ab == SIEVE_SIGN_ACCEPT || rc_ab == SIEVE_SIGN_REJECT,
            "abort honest run");
        TEST_ASSERT(rc_rb == rc_ab,
                    "robust outcome equals abort mode outcome");

        sieve_dealer_check_rejection_plain(dealer_abort, dbg,
                                           &states_rob[0].c_poly,
                                           &plain_sec, &plain_full);
        TEST_ASSERT(((rc_rb == SIEVE_SIGN_ACCEPT) ? 1 : 0) == plain_full,
                    "robust outcome agrees with plaintext FIPS 204");

        for (i = 0U; i < n; i++) {
            all_honest[i] = 1U;
            if (mode == SIEVE_MODE_ROBUST_A3) {
                TEST_ASSERT(
                    net_rob.bytes_per_peer[i][0] == SIEVE_R1_MSG_BYTES &&
                        net_rob.bytes_per_peer[i][1] ==
                            SIEVE_R2_MSG_BYTES &&
                        net_rob.bytes_per_peer[i][2] == SIEVE_R3_MSG_BYTES,
                    "A3 wire bytes per peer");
            } else {
                TEST_ASSERT(net_rob.bytes_per_peer[i][0] ==
                                    SIEVE_B5_R1_MSG_BYTES &&
                                net_rob.bytes_per_peer[i][1] ==
                                    SIEVE_B5_R2_MSG_BYTES &&
                                net_rob.bytes_per_peer[i][2] ==
                                    SIEVE_B5_R3_MSG_BYTES &&
                                net_rob.bytes_per_peer[i][3] ==
                                    SIEVE_B5_R4_MSG_BYTES &&
                                net_rob.bytes_per_peer[i][4] ==
                                    SIEVE_B5_R5_MSG_BYTES,
                            "B5 wire bytes per peer");
            }
        }

        memset(zero_mat, 0, sizeof(zero_mat));
        verify_blame_exact(n, parties, all_honest, blames, &zero_mat[0][0],
                           &zero_mat[0][0], &zero_mat[0][0],
                           "no-fault run must have empty blame sets");

        if (rc_rb == SIEVE_SIGN_ACCEPT) {
            accepts++;
            TEST_ASSERT(
                memcmp(sigs_rob, sigs_abort, MLDSA_CRYPTO_BYTES) == 0,
                "robust signature equals abort mode signature");
            TEST_ASSERT(mld_sign_verify(sigs_rob, msg, sizeof(msg), NULL,
                                        0U, keys[0].pk, NULL) == 0,
                        "mld_sign_verify on robust signature");
            TEST_ASSERT(
                mld_sign_verify_extmu(sigs_rob, mu, keys[0].pk, NULL) == 0,
                "mld_sign_verify_extmu on robust signature");
            if (!have_acc) {
                memcpy(saved_acc_bundles, work_bundles,
                       n * sizeof(*work_bundles));
                memcpy(saved_acc_msg, msg, sizeof(msg));
                memcpy(saved_acc_mu, mu, sizeof(mu));
                memcpy(saved_acc_sig, sigs_rob, MLDSA_CRYPTO_BYTES);
                saved_acc_pid = pid;
                have_acc = 1;
            }
        } else if (!have_rej) {
            memcpy(saved_rej_bundles, work_bundles,
                   n * sizeof(*work_bundles));
            memcpy(saved_rej_mu, mu, sizeof(mu));
            saved_rej_pid = pid;
            have_rej = 1;
        }
    }

    /* 2. Systematic + randomized fault-injection on BOTH accept & reject
     */
    {
        int case_kind;
        for (case_kind = 0; case_kind < 2; case_kind++) {
            const int is_acc_case = (case_kind == 0);
            const int exp_rc =
                is_acc_case ? SIEVE_SIGN_ACCEPT : SIEVE_SIGN_REJECT;
            const sieve_presig_bundle_t *base_b =
                is_acc_case ? saved_acc_bundles : saved_rej_bundles;
            const uint8_t *mu_use =
                is_acc_case ? saved_acc_mu : saved_rej_mu;
            const uint64_t pid_use =
                is_acc_case ? saved_acc_pid : saved_rej_pid;
            size_t nb, r_idx, trial;

            /* 2a. Broadcast random wrong shares & single-coord errors per
             * round for 1..t corrupt parties. */
            for (nb = 1U; nb <= t; nb++) {
                for (r_idx = 0U; r_idx < num_rounds; r_idx++) {
                    size_t bad_slots[4];
                    uint8_t honest_mask[16];
                    uint8_t exp_w[16][16];
                    uint8_t exp_o[16][16];
                    uint8_t exp_d[16][16];
                    size_t pay_off = 0U, pay_el = 0U;
                    size_t b, h;
                    int rc;

                    sample_corrupt_slots(bad_slots, n, nb, rng);
                    for (i = 0U; i < n; i++) {
                        honest_mask[i] = 1U;
                    }
                    for (b = 0U; b < nb; b++) {
                        honest_mask[bad_slots[b]] = 0U;
                    }

                    round_share_layout(mode, r_idx, &pay_off, &pay_el);
                    sim_net_clear_corrupt(&net_rob);
                    memset(exp_w, 0, sizeof(exp_w));
                    memset(exp_o, 0, sizeof(exp_o));
                    memset(exp_d, 0, sizeof(exp_d));

                    for (b = 0U; b < nb; b++) {
                        sim_corrupt_rule_t rule;
                        memset(&rule, 0, sizeof(rule));
                        rule.round = r_idx;
                        rule.sender_idx = bad_slots[b];
                        rule.target_idx = -1;
                        if (pay_el > 0U) {
                            /* Alternate full random share vectors and
                             * single-coordinate errors. */
                            if (((b + r_idx) & 1U) == 0U) {
                                rule.kind = SIM_CORRUPT_RANDOM_SHARES;
                                rule.payload_offset = pay_off;
                                rule.num_elems = pay_el;
                                rule.index = b;
                                rule.delta =
                                    1U + (uint32_t)(test_rng_next(rng) &
                                                    0xFFFFU);
                            } else {
                                rule.kind = SIM_CORRUPT_ADD_SHARE;
                                rule.payload_offset = pay_off;
                                rule.num_elems = pay_el;
                                rule.index =
                                    (size_t)(test_rng_next(rng) % pay_el);
                                rule.delta =
                                    1U + (test_rand_fq(rng) % (FQ_Q - 1U));
                            }
                            for (h = 0U; h < n; h++) {
                                if (honest_mask[h]) {
                                    exp_w[h][bad_slots[b]] = 1U;
                                }
                            }
                        } else {
                            /* B5 Round 1 carries clear tags only. */
                            rule.kind = SIM_CORRUPT_XOR_BYTE;
                            rule.index = (size_t)(test_rng_next(rng) %
                                                  SIEVE_TAG_BYTES);
                            rule.delta = 0x5AU;
                            for (h = 0U; h < n; h++) {
                                if (honest_mask[h]) {
                                    exp_d[h][bad_slots[b]] = 1U;
                                }
                            }
                        }
                        TEST_ASSERT(
                            sim_net_add_corrupt(&net_rob, &rule) == 0,
                            "add broadcast fault rule");
                    }

                    memcpy(work_bundles, base_b, n * sizeof(*base_b));
                    rc = run_mode_sim(mode, &net_rob, states_rob, keys,
                                      work_bundles, n, sid, pid_use,
                                      mu_use, honest_mask, outcomes_rob,
                                      sigs_rob, blames);
                    TEST_ASSERT(rc == exp_rc,
                                "broadcast wrong shares outcome");
                    if (is_acc_case) {
                        for (h = 0U; h < n; h++) {
                            if (honest_mask[h]) {
                                const uint8_t *sh =
                                    sigs_rob +
                                    h * (size_t)MLDSA_CRYPTO_BYTES;
                                TEST_ASSERT(
                                    memcmp(sh, saved_acc_sig,
                                           MLDSA_CRYPTO_BYTES) == 0,
                                    "signature matches fault-free run");
                                TEST_ASSERT(
                                    mld_sign_verify(sh, saved_acc_msg,
                                                    sizeof(saved_acc_msg),
                                                    NULL, 0U, keys[h].pk,
                                                    NULL) == 0,
                                    "signature verifies under broadcast "
                                    "faults");
                            }
                        }
                    }
                    verify_blame_exact(n, parties, honest_mask, blames,
                                       &exp_w[0][0], &exp_o[0][0],
                                       &exp_d[0][0],
                                       "broadcast wrong shares blame");
                }
            }

            /* 2b. Targeted errors to proper subsets of honest parties
             * across share rounds. */
            for (r_idx = (mode == SIEVE_MODE_ROBUST_B5 ? 1U : 0U);
                 r_idx < num_rounds; r_idx++) {
                size_t bad_slots[4];
                uint8_t honest_mask[16];
                size_t honest_list[16];
                size_t h_cnt = 0U;
                uint8_t exp_w[16][16];
                uint8_t exp_o[16][16];
                uint8_t exp_d[16][16];
                size_t pay_off = 0U, pay_el = 0U;
                size_t b, u;
                int rc;

                sample_corrupt_slots(bad_slots, n, t, rng);
                for (i = 0U; i < n; i++) {
                    honest_mask[i] = 1U;
                }
                for (b = 0U; b < t; b++) {
                    honest_mask[bad_slots[b]] = 0U;
                }
                for (i = 0U; i < n; i++) {
                    if (honest_mask[i]) {
                        honest_list[h_cnt++] = i;
                    }
                }

                round_share_layout(mode, r_idx, &pay_off, &pay_el);
                sim_net_clear_corrupt(&net_rob);
                memset(exp_w, 0, sizeof(exp_w));
                memset(exp_o, 0, sizeof(exp_o));
                memset(exp_d, 0, sizeof(exp_d));

                for (b = 0U; b < t; b++) {
                    /* Target a non-empty proper subset of honest parties.
                     */
                    size_t sub_sz =
                        1U + (size_t)(test_rng_next(rng) % (h_cnt - 1U));
                    for (u = 0U; u < sub_sz; u++) {
                        size_t target_h =
                            honest_list[(b * 2U + u + r_idx) % h_cnt];
                        sim_corrupt_rule_t rule;
                        memset(&rule, 0, sizeof(rule));
                        rule.kind = SIM_CORRUPT_RANDOM_SHARES;
                        rule.round = r_idx;
                        rule.sender_idx = bad_slots[b];
                        rule.target_idx = (int)target_h;
                        rule.payload_offset = pay_off;
                        rule.num_elems = pay_el;
                        rule.index = u;
                        rule.delta =
                            1U + (uint32_t)(test_rng_next(rng) & 0xFFFFFU);
                        TEST_ASSERT(
                            sim_net_add_corrupt(&net_rob, &rule) == 0,
                            "add targeted fault rule");
                        exp_w[target_h][bad_slots[b]] = 1U;
                    }
                }

                memcpy(work_bundles, base_b, n * sizeof(*base_b));
                rc = run_mode_sim(mode, &net_rob, states_rob, keys,
                                  work_bundles, n, sid, pid_use, mu_use,
                                  honest_mask, outcomes_rob, sigs_rob,
                                  blames);
                TEST_ASSERT(rc == exp_rc,
                            "targeted subset errors outcome");
                if (is_acc_case) {
                    for (u = 0U; u < h_cnt; u++) {
                        const uint8_t *sh =
                            sigs_rob +
                            honest_list[u] * (size_t)MLDSA_CRYPTO_BYTES;
                        TEST_ASSERT(memcmp(sh, saved_acc_sig,
                                           MLDSA_CRYPTO_BYTES) == 0,
                                    "targeted subset signature match");
                    }
                }
                verify_blame_exact(n, parties, honest_mask, blames,
                                   &exp_w[0][0], &exp_o[0][0],
                                   &exp_d[0][0],
                                   "targeted subset exact local blame");
            }

            /* 2c. Withheld messages (erasures) in each round for 1..t
             * corrupt parties. */
            for (nb = 1U; nb <= t; nb++) {
                for (r_idx = 0U; r_idx < num_rounds; r_idx++) {
                    size_t bad_slots[4];
                    uint8_t honest_mask[16];
                    uint8_t exp_w[16][16];
                    uint8_t exp_o[16][16];
                    uint8_t exp_d[16][16];
                    size_t b, h;
                    int rc;

                    sample_corrupt_slots(bad_slots, n, nb, rng);
                    for (i = 0U; i < n; i++) {
                        honest_mask[i] = 1U;
                    }
                    for (b = 0U; b < nb; b++) {
                        honest_mask[bad_slots[b]] = 0U;
                    }

                    sim_net_clear_corrupt(&net_rob);
                    memset(exp_w, 0, sizeof(exp_w));
                    memset(exp_o, 0, sizeof(exp_o));
                    memset(exp_d, 0, sizeof(exp_d));

                    for (b = 0U; b < nb; b++) {
                        sim_corrupt_rule_t rule;
                        memset(&rule, 0, sizeof(rule));
                        rule.kind = SIM_CORRUPT_DROP;
                        rule.round = r_idx;
                        rule.sender_idx = bad_slots[b];
                        rule.target_idx = -1;
                        TEST_ASSERT(
                            sim_net_add_corrupt(&net_rob, &rule) == 0,
                            "add drop rule");
                        for (h = 0U; h < n; h++) {
                            if (honest_mask[h]) {
                                exp_o[h][bad_slots[b]] = 1U;
                            }
                        }
                    }

                    memcpy(work_bundles, base_b, n * sizeof(*base_b));
                    rc = run_mode_sim(mode, &net_rob, states_rob, keys,
                                      work_bundles, n, sid, pid_use,
                                      mu_use, honest_mask, outcomes_rob,
                                      sigs_rob, blames);
                    TEST_ASSERT(rc == exp_rc, "withheld messages outcome");
                    verify_blame_exact(n, parties, honest_mask, blames,
                                       &exp_w[0][0], &exp_o[0][0],
                                       &exp_d[0][0],
                                       "withheld messages blame");
                }
            }

            /* 2d. Randomized multi-round mixed faults (simultaneous random
             * wrong shares, targeted wrong shares, Round-1 wrong tags, and
             * withheld messages across up to t corrupt parties). */
            for (trial = 0U; trial < RANDOM_STRESS_TRIALS; trial++) {
                size_t bad_slots[4];
                uint8_t honest_mask[16];
                size_t honest_list[16];
                size_t h_cnt = 0U;
                uint8_t exp_w[16][16];
                uint8_t exp_o[16][16];
                uint8_t exp_d[16][16];
                size_t b, u;
                int rc;

                nb = 1U + (trial % t);

                sample_corrupt_slots(bad_slots, n, nb, rng);
                for (i = 0U; i < n; i++) {
                    honest_mask[i] = 1U;
                }
                for (b = 0U; b < nb; b++) {
                    honest_mask[bad_slots[b]] = 0U;
                }
                for (i = 0U; i < n; i++) {
                    if (honest_mask[i]) {
                        honest_list[h_cnt++] = i;
                    }
                }

                sim_net_clear_corrupt(&net_rob);
                memset(exp_w, 0, sizeof(exp_w));
                memset(exp_o, 0, sizeof(exp_o));
                memset(exp_d, 0, sizeof(exp_d));

                for (b = 0U; b < nb; b++) {
                    size_t sb = bad_slots[b];
                    for (r_idx = 0U; r_idx < num_rounds; r_idx++) {
                        size_t pay_off = 0U, pay_el = 0U;
                        uint64_t act = test_rng_next(rng) % 5ULL;

                        round_share_layout(mode, r_idx, &pay_off, &pay_el);
                        if (act == 0ULL) {
                            /* Honest behavior in this round. */
                            continue;
                        }
                        if (act == 1ULL) {
                            /* Withhold message from a subset or all peers.
                             */
                            for (u = 0U; u < h_cnt; u++) {
                                if (((test_rng_next(rng) + u) & 1ULL) ==
                                    0ULL) {
                                    size_t th = honest_list[u];
                                    sim_corrupt_rule_t rule;
                                    memset(&rule, 0, sizeof(rule));
                                    rule.kind = SIM_CORRUPT_DROP;
                                    rule.round = r_idx;
                                    rule.sender_idx = sb;
                                    rule.target_idx = (int)th;
                                    TEST_ASSERT(sim_net_add_corrupt(
                                                    &net_rob, &rule) == 0,
                                                "stress drop");
                                    exp_o[th][sb] = 1U;
                                }
                            }
                        } else if (r_idx == 0U && act == 2ULL) {
                            /* Corrupt Round-1 tag byte to targeted honest
                             * peers (keeps valid w1 share in A3). */
                            size_t th =
                                honest_list[test_rng_next(rng) % h_cnt];
                            sim_corrupt_rule_t rule;
                            memset(&rule, 0, sizeof(rule));
                            rule.kind = SIM_CORRUPT_XOR_BYTE;
                            rule.round = 0U;
                            rule.sender_idx = sb;
                            rule.target_idx = (int)th;
                            rule.index = (size_t)(test_rng_next(rng) %
                                                  SIEVE_TAG_BYTES);
                            rule.delta = 0x33U;
                            TEST_ASSERT(
                                sim_net_add_corrupt(&net_rob, &rule) == 0,
                                "stress tag diff");
                            exp_d[th][sb] = 1U;
                        } else if (pay_el > 0U) {
                            /*Targeted or broadcast random wrong shares. */
                            int broadcast_err = (act == 3ULL) ? 1 : 0;
                            if (broadcast_err) {
                                sim_corrupt_rule_t rule;
                                memset(&rule, 0, sizeof(rule));
                                rule.kind = SIM_CORRUPT_RANDOM_SHARES;
                                rule.round = r_idx;
                                rule.sender_idx = sb;
                                rule.target_idx = -1;
                                rule.payload_offset = pay_off;
                                rule.num_elems = pay_el;
                                rule.index = trial;
                                rule.delta =
                                    1U + (uint32_t)(test_rng_next(rng) &
                                                    0xFFFFFU);
                                TEST_ASSERT(sim_net_add_corrupt(
                                                &net_rob, &rule) == 0,
                                            "stress random broadcast");
                                for (u = 0U; u < h_cnt; u++) {
                                    exp_w[honest_list[u]][sb] = 1U;
                                }
                            } else {
                                size_t th =
                                    honest_list[test_rng_next(rng) %
                                                h_cnt];
                                sim_corrupt_rule_t rule;
                                memset(&rule, 0, sizeof(rule));
                                rule.kind = SIM_CORRUPT_RANDOM_SHARES;
                                rule.round = r_idx;
                                rule.sender_idx = sb;
                                rule.target_idx = (int)th;
                                rule.payload_offset = pay_off;
                                rule.num_elems = pay_el;
                                rule.index = trial;
                                rule.delta =
                                    1U + (uint32_t)(test_rng_next(rng) &
                                                    0xFFFFFU);
                                TEST_ASSERT(sim_net_add_corrupt(
                                                &net_rob, &rule) == 0,
                                            "stress random targeted");
                                exp_w[th][sb] = 1U;
                            }
                        }
                    }
                }

                memcpy(work_bundles, base_b, n * sizeof(*base_b));
                rc = run_mode_sim(mode, &net_rob, states_rob, keys,
                                  work_bundles, n, sid, pid_use, mu_use,
                                  honest_mask, outcomes_rob, sigs_rob,
                                  blames);
                TEST_ASSERT(rc == exp_rc, "stress mixed faults outcome");
                if (is_acc_case) {
                    for (u = 0U; u < h_cnt; u++) {
                        const uint8_t *sh =
                            sigs_rob +
                            honest_list[u] * (size_t)MLDSA_CRYPTO_BYTES;
                        TEST_ASSERT(memcmp(sh, saved_acc_sig,
                                           MLDSA_CRYPTO_BYTES) == 0,
                                    "stress mixed faults signature match");
                    }
                }
                verify_blame_exact(n, parties, honest_mask, blames,
                                   &exp_w[0][0], &exp_o[0][0],
                                   &exp_d[0][0],
                                   "stress mixed faults exact blame");
            }
        }
    }

    /* 3. Boundary checks: consumed reuse & > t corrupt shares abort
     * cleanly
     */
    sim_net_clear_corrupt(&net_rob);
    TEST_ASSERT(
        run_mode_sim(mode, &net_rob, states_rob, keys, work_bundles, n,
                     sid, saved_acc_pid, saved_acc_mu, NULL, outcomes_rob,
                     sigs_rob, blames) == SIEVE_SIGN_ABORT,
        "consumed bundle reuse must abort");
    TEST_ASSERT(blames[0].num_any == 0U,
                "consumed reuse abort has empty blame sets");

    {
        /* Corrupt t + 1 parties on the slot round -> must abort cleanly.
         */
        size_t slot_round = (mode == SIEVE_MODE_ROBUST_A3) ? 1U : 2U;
        size_t b;
        uint8_t honest_mask[16];
        sim_net_clear_corrupt(&net_rob);
        for (i = 0U; i < n; i++) {
            honest_mask[i] = (i >= t + 1U) ? 1U : 0U;
        }
        for (b = 0U; b < t + 1U; b++) {
            sim_corrupt_rule_t rule;
            memset(&rule, 0, sizeof(rule));
            rule.kind = SIM_CORRUPT_DROP;
            rule.round = slot_round;
            rule.sender_idx = b;
            rule.target_idx = -1;
            TEST_ASSERT(sim_net_add_corrupt(&net_rob, &rule) == 0,
                        "add >t drop rule");
        }
        memcpy(work_bundles, saved_acc_bundles,
               n * sizeof(*saved_acc_bundles));
        TEST_ASSERT(run_mode_sim(mode, &net_rob, states_rob, keys,
                                 work_bundles, n, sid, saved_acc_pid,
                                 saved_acc_mu, honest_mask, outcomes_rob,
                                 sigs_rob, blames) == SIEVE_SIGN_ABORT,
                    "> t omissions must abort");
    }

    printf(
        "  [%s, ML-DSA-%d, n=%2zu, t=%zu] equiv+faults PASS "
        "(accepts=%zu)\n",
        (mode == SIEVE_MODE_ROBUST_A3) ? "A3" : "B5",
        MLD_CONFIG_PARAMETER_SET, n, t, accepts);

    sim_net_free(&net_rob);
    sim_net_free(&net_abort);
    for (i = 0U; i < n; i++) {
        sieve_online_state_free(&states_rob[i]);
        sieve_online_state_free(&states_abort[i]);
        sieve_party_key_free(&keys[i]);
        sieve_party_key_free(&keys_abort[i]);
    }
    sieve_dealer_free(dealer_rob);
    sieve_dealer_free(dealer_abort);
    free(sigs_rob);
    free(sigs_abort);
    free(dbg);
    free(work_bundles);
    free(saved_rej_bundles);
    free(saved_acc_bundles);
    free(bundles_rob);
    free(bundles_abort);
    free(states_rob);
    free(states_abort);
    free(keys_abort);
    free(keys);
    free(dealer_rob);
    free(dealer_abort);
}

/*
 * Verify root-of-unity Shamir evaluation points (`SHAMIR_POINTS_NTT`) and
 * SIMD backend equivalence (`REF`, `AVX2`, `AVX512`, `NEON`) under active
 * share faults in both Mode A3 (n = 5, t = 1) and Mode B5 (n = 7, t = 2).
 */
static void test_ntt_points_and_backends(uint64_t *rng)
{
    static const sieve_backend_t backends[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    size_t mode_idx;

    for (mode_idx = 0U; mode_idx < 2U; mode_idx++) {
        sieve_online_mode_t mode =
            (mode_idx == 0U) ? SIEVE_MODE_ROBUST_A3 : SIEVE_MODE_ROBUST_B5;
        size_t n = (mode == SIEVE_MODE_ROBUST_A3) ? 5U : 7U;
        size_t t = (mode == SIEVE_MODE_ROBUST_A3) ? 1U : 2U;
        size_t d_w1 = (mode == SIEVE_MODE_ROBUST_A3) ? (2U * t) : t;
        size_t rel_round = (mode == SIEVE_MODE_ROBUST_A3) ? 2U : 4U;
        uint8_t parties[8];
        uint8_t honest_mask[8];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t msg[32];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[8];
        sieve_blame_t blames[8];

        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        sieve_presig_bundle_t *base_b =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*base_b));
        sieve_presig_bundle_t *work_b =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*work_b));
        uint8_t *sigs_ref =
            (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        uint8_t *sigs_cur =
            (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net;
        size_t i, b_idx;
        int got_acc = 0;

        TEST_ASSERT(dealer && keys && states && base_b && work_b &&
                        sigs_ref && sigs_cur,
                    "alloc ntt/backend test");

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            honest_mask[i] = (i < n - t) ? 1U : 0U;
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "init state ntt");
        }
        TEST_ASSERT(
            sim_net_init(&net, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                         SIEVE_R3_MSG_BYTES) == 0,
            "init net ntt");

        fill_det_bytes(key_seed, sizeof(key_seed), rng);
        fill_det_bytes(share_seed, sizeof(share_seed), rng);
        fill_det_bytes(sid, sizeof(sid), rng);

        TEST_ASSERT(
            sieve_dealer_keygen_ex(dealer, keys, parties, n, t, key_seed,
                                   share_seed, SHAMIR_POINTS_NTT) == 0,
            "ntt keygen_ex");

        for (i = 0U; i < t; i++) {
            sim_corrupt_rule_t rule;
            memset(&rule, 0, sizeof(rule));
            rule.kind = SIM_CORRUPT_RANDOM_SHARES;
            rule.round = rel_round;
            rule.sender_idx = n - 1U - i;
            rule.target_idx = -1;
            rule.payload_offset = 0U;
            rule.num_elems = SIEVE_Z;
            rule.index = i;
            rule.delta = 777U + (uint32_t)i;
            TEST_ASSERT(sim_net_add_corrupt(&net, &rule) == 0,
                        "add ntt release fault");
        }

        sieve_set_backend(SIEVE_BACKEND_REF);
        for (i = 0U; i < 60U; i++) {
            uint64_t pid = 4000ULL + (uint64_t)i;
            int rc;
            fill_det_bytes(msg, sizeof(msg), rng);
            TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg),
                                         NULL, 0U) == 0,
                        "ntt compute_mu");
            TEST_ASSERT(sieve_dealer_presign_mode(dealer, base_b, mode,
                                                  d_w1, NULL) == 0,
                        "ntt presign_mode");
            memcpy(work_b, base_b, n * sizeof(*base_b));
            rc =
                run_mode_sim(mode, &net, states, keys, work_b, n, sid, pid,
                             mu, honest_mask, outcomes, sigs_ref, blames);
            TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                        "ntt robust run status");
            TEST_ASSERT(
                blames[0].num_wrong == t && blames[0].num_omit == 0U,
                "ntt blame count");
            if (rc == SIEVE_SIGN_ACCEPT) {
                got_acc = 1;
                TEST_ASSERT(
                    mld_sign_verify(sigs_ref, msg, sizeof(msg), NULL, 0U,
                                    keys[0].pk, NULL) == 0,
                    "ntt mld_sign_verify");
                for (b_idx = 1U; b_idx < 4U; b_idx++) {
                    int rc_be;
                    if (!sieve_backend_available(backends[b_idx])) {
                        continue;
                    }
                    sieve_set_backend(backends[b_idx]);
                    memcpy(work_b, base_b, n * sizeof(*base_b));
                    rc_be = run_mode_sim(mode, &net, states, keys, work_b,
                                         n, sid, pid, mu, honest_mask,
                                         outcomes, sigs_cur, blames);
                    TEST_ASSERT(rc_be == SIEVE_SIGN_ACCEPT,
                                "backend agrees on robust accept");
                    TEST_ASSERT(memcmp(sigs_ref, sigs_cur,
                                       MLDSA_CRYPTO_BYTES) == 0,
                                "backend produces identical signature");
                }
                break;
            }
        }
        TEST_ASSERT(got_acc == 1, "ntt robust found accepted signature");
        sieve_set_backend(SIEVE_BACKEND_AUTO);

        sim_net_free(&net);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(sigs_cur);
        free(sigs_ref);
        free(work_b);
        free(base_b);
        free(states);
        free(keys);
        free(dealer);
    }
}

/*
 * Verify distributed preprocessing (`sieve_prep_batch_sim_mode`) for both
 * `SIEVE_MODE_ROBUST_A3` (n = 5, t = 1) and `SIEVE_MODE_ROBUST_B5`
 * (n = 4, t = 1 and n = 7, t = 2):
 *   - Checks degree-t consistency and algebraic correctness
 *     `theta_u == theta * u_mask (mod q)` on every generated B5 bundle.
 *   - Runs online Mode A3 and Mode B5 with `t` faulty parties on the
 *     distributed bundles until a valid signature is produced and
 * verified.
 */
static void test_distributed_prep_robust_modes(uint64_t *rng)
{
    typedef struct {
        sieve_online_mode_t mode;
        size_t n;
        size_t t;
    } prep_case_t;

    static const prep_case_t cases[3] = {{SIEVE_MODE_ROBUST_A3, 5U, 1U},
                                         {SIEVE_MODE_ROBUST_B5, 4U, 1U},
                                         {SIEVE_MODE_ROBUST_B5, 7U, 2U}};
    const size_t batch_B = 8U;
    size_t c_idx;

    for (c_idx = 0U; c_idx < 3U; c_idx++) {
        sieve_online_mode_t mode = cases[c_idx].mode;
        size_t n = cases[c_idx].n;
        size_t t = cases[c_idx].t;
        uint8_t parties[8];
        uint8_t honest_mask[8];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint64_t bids[8];
        uint8_t ov[8];

        mpc_sim_shared_t *sim = NULL;
        mpc_sim_endpoint_t endpoints[8];
        mpc_party_t mpc_parties[8];
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        sieve_presig_bundle_t *all_bundles =
            (sieve_presig_bundle_t *)calloc(n * batch_B,
                                            sizeof(*all_bundles));
        sieve_presig_bundle_t *step_bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*step_bundles));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        int outcomes[8];
        sieve_blame_t blames[8];
        sim_net_t onet;
        size_t i, m, b_iter;
        int got_sig = 0;

        TEST_ASSERT(dealer && keys && states && all_bundles &&
                        step_bundles && sigs,
                    "alloc prep_robust test");
        TEST_ASSERT(mpc_sim_init(&sim, endpoints, n, 4096U, 0) == MPC_OK,
                    "mpc_sim_init");

        fill_det_bytes(key_seed, sizeof(key_seed), rng);
        fill_det_bytes(share_seed, sizeof(share_seed), rng);
        fill_det_bytes(sid, sizeof(sid), rng);

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            honest_mask[i] = (i < n - t) ? 1U : 0U;
        }
        for (i = 0U; i < n; i++) {
            uint8_t pseed[32];
            fill_det_bytes(pseed, sizeof(pseed), rng);
            TEST_ASSERT(mpc_party_init_bench_seed(
                            &mpc_parties[i], n, t, i, parties,
                            &endpoints[i].transport, pseed) == MPC_OK,
                        "mpc_party_init_bench_seed");
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "online_state_init");
        }
        TEST_ASSERT(
            sim_net_init(&onet, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                         SIEVE_R3_MSG_BYTES) == 0,
            "onet init");
        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t,
                                        key_seed, share_seed) == 0,
                    "dealer keygen for prep_robust");

        /* Configure `t` online corrupt parties sending wrong shares. */
        for (i = 0U; i < t; i++) {
            sim_corrupt_rule_t rule;
            memset(&rule, 0, sizeof(rule));
            rule.kind = SIM_CORRUPT_RANDOM_SHARES;
            rule.round = (mode == SIEVE_MODE_ROBUST_A3) ? 1U : 3U;
            rule.sender_idx = n - 1U - i;
            rule.target_idx = -1;
            rule.payload_offset = 0U;
            rule.num_elems =
                (mode == SIEVE_MODE_ROBUST_A3) ? SIEVE_SLOTS : 1U;
            rule.index = i;
            rule.delta = 5000U + (uint32_t)i;
            TEST_ASSERT(sim_net_add_corrupt(&onet, &rule) == 0,
                        "add online fault on prep bundle");
        }

        for (b_iter = 0U; b_iter < 4U && !got_sig; b_iter++) {
            for (m = 0U; m < batch_B; m++) {
                bids[m] = (uint64_t)(b_iter * batch_B + m + 1U);
            }
            TEST_ASSERT(sieve_prep_batch_sim_mode(
                            sim, mpc_parties, keys, n, sid, bids, batch_B,
                            mode, 0U, SIEVE_PREP_OPEN_AUTO, all_bundles,
                            ov, NULL) == SIEVE_PREP_OK,
                        "sieve_prep_batch_sim_mode");

            for (m = 0U; m < batch_B; m++) {
                uint8_t msg[32];
                uint8_t mu[MLDSA_CRHBYTES];
                int rc;

                if (ov[m] != 0U) {
                    continue;
                }
                for (i = 0U; i < n; i++) {
                    step_bundles[i] = all_bundles[i * batch_B + m];
                }

                if (mode == SIEVE_MODE_ROBUST_B5) {
                    const uint32_t *th_ptrs[8];
                    const uint32_t *u_ptrs[8];
                    const uint32_t *pi_ptrs[8];
                    uint32_t th_open = 0U;
                    uint32_t u_open[SIEVE_Z];
                    uint32_t pi_open[SIEVE_Z];
                    size_t v;

                    for (i = 0U; i < n; i++) {
                        TEST_ASSERT(step_bundles[i].has_b5 == 1 &&
                                        step_bundles[i].d_w1 == t,
                                    "B5 prep bundle metadata");
                        th_ptrs[i] = &step_bundles[i].theta_share;
                        u_ptrs[i] = step_bundles[i].u_mask_share;
                        pi_ptrs[i] = step_bundles[i].theta_u_share;
                    }
                    TEST_ASSERT(
                        shamir_reconstruct_checked(
                            &th_open, &keys[0].parity_t, th_ptrs, 1U) == 0,
                        "prep theta_share degree-t consistent");
                    TEST_ASSERT(shamir_reconstruct_checked(
                                    u_open, &keys[0].parity_t, u_ptrs,
                                    SIEVE_Z) == 0,
                                "prep u_mask_share degree-t consistent");
                    TEST_ASSERT(shamir_reconstruct_checked(
                                    pi_open, &keys[0].parity_t, pi_ptrs,
                                    SIEVE_Z) == 0,
                                "prep theta_u_share degree-t consistent");
                    for (v = 0U; v < SIEVE_Z; v++) {
                        TEST_ASSERT(
                            pi_open[v] == fq_mul(th_open, u_open[v]),
                            "prep theta_u == theta * u_mask");
                    }
                } else {
                    const uint32_t *w_ptrs[8];
                    const uint32_t *z_ptrs[8];
                    uint32_t z_open[SIEVE_Z];
                    size_t v;

                    for (i = 0U; i < n; i++) {
                        TEST_ASSERT(step_bundles[i].has_b5 == 0 &&
                                        step_bundles[i].d_w1 == 2U * t,
                                    "A3 prep bundle metadata");
                        w_ptrs[i] = step_bundles[i].w1_share;
                        z_ptrs[i] = step_bundles[i].zero_2t_share;
                    }
                    TEST_ASSERT(
                        shamir_check_consistent(&keys[0].parity_2t, w_ptrs,
                                                SIEVE_W) == 1,
                        "A3 prep w1_share degree-2t consistent");
                    TEST_ASSERT(shamir_reconstruct_checked(
                                    z_open, &keys[0].parity_2t, z_ptrs,
                                    SIEVE_Z) == 0,
                                "A3 prep zero_2t_share degree-2t");
                    for (v = 0U; v < SIEVE_Z; v++) {
                        TEST_ASSERT(z_open[v] == 0U, "zero_2t == 0");
                    }
                }

                fill_det_bytes(msg, sizeof(msg), rng);
                TEST_ASSERT(sieve_compute_mu(mu, keys[0].tr, msg,
                                             sizeof(msg), NULL, 0U) == 0,
                            "prep online compute_mu");

                rc = run_mode_sim(mode, &onet, states, keys, step_bundles,
                                  n, sid, bids[m], mu, honest_mask,
                                  outcomes, sigs, blames);
                TEST_ASSERT(
                    rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "online execution on distributed prep bundle");
                TEST_ASSERT(blames[0].num_wrong == t &&
                                blames[0].num_omit == 0U &&
                                blames[0].num_diff == 0U,
                            "exact fault identification on prep bundle");
                if (rc == SIEVE_SIGN_ACCEPT) {
                    TEST_ASSERT(
                        mld_sign_verify(sigs, msg, sizeof(msg), NULL, 0U,
                                        keys[0].pk, NULL) == 0,
                        "mld_sign_verify on prep+robust sig");
                    got_sig = 1;
                    break;
                }
            }
        }
        TEST_ASSERT(got_sig == 1,
                    "obtained verified signature from distributed prep");
        printf(
            "  [prep+%s, ML-DSA-%d, n=%zu, t=%zu] distributed prep + "
            "faulty online PASS\n",
            (mode == SIEVE_MODE_ROBUST_A3) ? "A3" : "B5",
            MLD_CONFIG_PARAMETER_SET, n, t);

        sim_net_free(&onet);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
            mpc_party_free(&mpc_parties[i]);
        }
        sieve_dealer_free(dealer);
        mpc_sim_free(sim);
        free(sigs);
        free(step_bundles);
        free(all_bundles);
        free(states);
        free(keys);
        free(dealer);
    }
}

/*
 * Benchmark local CPU cycles per round and exact online bytes per peer for
 * Abort mode versus Mode A3 (n = 5, 9, 13) and Mode B5 (n = 4, 7, 10).
 */
static void bench_robust_vs_abort(void)
{
    static const quorum_spec_t a3_qs[3] = {{5U, 1U}, {9U, 2U}, {13U, 3U}};
    static const quorum_spec_t b5_qs[3] = {{4U, 1U}, {7U, 2U}, {10U, 3U}};
    size_t q_idx;

    printf(
        "  [bench ML-DSA-%d] Online bytes/peer & median local cycles "
        "(Abort vs A3 / B5):\n",
        MLD_CONFIG_PARAMETER_SET);

    /* Mode A3 vs Abort at n = 5, 9, 13 */
    for (q_idx = 0U; q_idx < 3U; q_idx++) {
        size_t n = a3_qs[q_idx].n;
        size_t t = a3_qs[q_idx].t;
        uint8_t parties[16];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[16];

        sieve_dealer_t *d_ab =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_ab));
        sieve_dealer_t *d_a3 =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_a3));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *st_ab =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_ab));
        sieve_online_state_t *st_a3 =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_a3));
        sieve_presig_bundle_t *b_ab =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_ab));
        sieve_presig_bundle_t *b_a3 =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_a3));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net_ab, net_a3;

        const uint8_t *ab_p[3][16];
        size_t ab_l[3][16];
        const uint8_t *a3_p[3][16];
        size_t a3_l[3][16];
        uint8_t r1_m[SIEVE_R1_MSG_BYTES];
        uint8_t r2_m[SIEVE_R2_MSG_BYTES];
        uint8_t r3_m[SIEVE_R3_MSG_BYTES];
        uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

        uint64_t cyc_ab[3][BENCH_SAMPLES];
        uint64_t cyc_a3[3][BENCH_SAMPLES];
        uint64_t pid = 1ULL;
        size_t i, s;
        int it;

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            (void)sieve_online_state_init(&st_ab[i], n);
            (void)sieve_online_state_init(&st_a3[i], n);
        }
        (void)sim_net_init(&net_ab, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        (void)sim_net_init(&net_a3, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        memset(key_seed, 0x21, sizeof(key_seed));
        memset(share_seed, 0x42, sizeof(share_seed));
        memset(sid, 0x63, sizeof(sid));
        (void)sieve_dealer_keygen(d_ab, keys, parties, n, t, key_seed,
                                  share_seed);
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        (void)sieve_dealer_keygen(d_a3, keys, parties, n, t, key_seed,
                                  share_seed);

        for (;;) {
            sieve_presig_bundle_t saved_ab, saved_a3;
            uint8_t msg[16] = {0};
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(
                d_a3, b_a3, SIEVE_MODE_ROBUST_A3, 2U * t, NULL);
            saved_ab = b_ab[0];
            saved_a3 = b_a3[0];
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_ACCEPT &&
                sieve_online_a3_run_sim(&net_a3, st_a3, keys, b_a3, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_ACCEPT) {
                b_ab[0] = saved_ab;
                b_a3[0] = saved_a3;
                break;
            }
            pid++;
        }

        for (i = 0U; i < n; i++) {
            size_t r;
            for (r = 0U; r < 3U; r++) {
                ab_p[r][i] = sim_net_recv(&net_ab, r, i, 0U, &ab_l[r][i]);
                a3_p[r][i] = sim_net_recv(&net_a3, r, i, 0U, &a3_l[r][i]);
            }
        }

        for (s = 0U; s < BENCH_SAMPLES; s++) {
            uint64_t c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                b_ab[0].consumed = 0;
                (void)sieve_online_round1_send(
                    &st_ab[0], &keys[0], &b_ab[0], sid, pid, mu, r1_m);
                (void)sieve_online_round1_recv(&st_ab[0], &keys[0],
                                               ab_p[0], ab_l[0]);
                robust_compiler_barrier(st_ab[0].c_tilde);
            }
            cyc_ab[0][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_ab[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_round2_send(&st_ab[0], &b_ab[0], r2_m);
                (void)sieve_online_round2_recv(&st_ab[0], &keys[0],
                                               &b_ab[0], ab_p[1], ab_l[1]);
                robust_compiler_barrier(st_ab[0].release_share);
            }
            cyc_ab[1][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], r3_m);
                (void)sieve_online_round3_recv(&st_ab[0], &keys[0],
                                               ab_p[2], ab_l[2], sig_buf);
                robust_compiler_barrier(sig_buf);
            }
            cyc_ab[2][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                b_a3[0].consumed = 0;
                (void)sieve_online_a3_round1_send(
                    &st_a3[0], &keys[0], &b_a3[0], sid, pid, mu, r1_m);
                (void)sieve_online_a3_round1_recv(&st_a3[0], &keys[0],
                                                  a3_p[0], a3_l[0]);
                robust_compiler_barrier(st_a3[0].c_tilde);
            }
            cyc_a3[0][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_a3[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_a3_round2_send(&st_a3[0], &b_a3[0],
                                                  r2_m);
                (void)sieve_online_a3_round2_recv(
                    &st_a3[0], &keys[0], &b_a3[0], a3_p[1], a3_l[1]);
                robust_compiler_barrier(st_a3[0].release_share);
            }
            cyc_a3[1][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_a3[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_a3_round3_send(&st_a3[0], r3_m);
                (void)sieve_online_a3_round3_recv(
                    &st_a3[0], &keys[0], a3_p[2], a3_l[2], sig_buf);
                robust_compiler_barrier(sig_buf);
            }
            cyc_a3[2][s] = (read_cycles_robust() - c0) / BENCH_ITERS;
        }

        for (i = 0U; i < 3U; i++) {
            qsort(cyc_ab[i], BENCH_SAMPLES, sizeof(uint64_t),
                  cmp_u64_robust);
            qsort(cyc_a3[i], BENCH_SAMPLES, sizeof(uint64_t),
                  cmp_u64_robust);
        }

        printf("    n=%2zu (t=%zu) Abort: B/peer=%4" PRIu64 "+%3" PRIu64
               "+%4" PRIu64 "=%4" PRIu64 " | cyc R1=%6" PRIu64
               " R2=%6" PRIu64 " R3=%6" PRIu64 " (tot=%6" PRIu64 ")\n",
               n, t, net_ab.bytes_per_peer[0][0],
               net_ab.bytes_per_peer[0][1], net_ab.bytes_per_peer[0][2],
               net_ab.bytes_per_peer[0][0] + net_ab.bytes_per_peer[0][1] +
                   net_ab.bytes_per_peer[0][2],
               cyc_ab[0][BENCH_SAMPLES / 2], cyc_ab[1][BENCH_SAMPLES / 2],
               cyc_ab[2][BENCH_SAMPLES / 2],
               cyc_ab[0][BENCH_SAMPLES / 2] +
                   cyc_ab[1][BENCH_SAMPLES / 2] +
                   cyc_ab[2][BENCH_SAMPLES / 2]);
        printf("    n=%2zu (t=%zu) A3   : B/peer=%4" PRIu64 "+%3" PRIu64
               "+%4" PRIu64 "=%4" PRIu64 " | cyc R1=%6" PRIu64
               " R2=%6" PRIu64 " R3=%6" PRIu64 " (tot=%6" PRIu64 ")\n",
               n, t, net_a3.bytes_per_peer[0][0],
               net_a3.bytes_per_peer[0][1], net_a3.bytes_per_peer[0][2],
               net_a3.bytes_per_peer[0][0] + net_a3.bytes_per_peer[0][1] +
                   net_a3.bytes_per_peer[0][2],
               cyc_a3[0][BENCH_SAMPLES / 2], cyc_a3[1][BENCH_SAMPLES / 2],
               cyc_a3[2][BENCH_SAMPLES / 2],
               cyc_a3[0][BENCH_SAMPLES / 2] +
                   cyc_a3[1][BENCH_SAMPLES / 2] +
                   cyc_a3[2][BENCH_SAMPLES / 2]);

        sim_net_free(&net_a3);
        sim_net_free(&net_ab);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&st_a3[i]);
            sieve_online_state_free(&st_ab[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(d_a3);
        sieve_dealer_free(d_ab);
        free(sigs);
        free(b_a3);
        free(b_ab);
        free(st_a3);
        free(st_ab);
        free(keys);
        free(d_a3);
        free(d_ab);
    }

    /* Mode B5 vs Abort at n = 4, 7, 10 */
    for (q_idx = 0U; q_idx < 3U; q_idx++) {
        size_t n = b5_qs[q_idx].n;
        size_t t = b5_qs[q_idx].t;
        uint8_t parties[16];
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid[SIEVE_SID_BYTES];
        uint8_t mu[MLDSA_CRHBYTES];
        int outcomes[16];

        sieve_dealer_t *d_ab =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_ab));
        sieve_dealer_t *d_b5 =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*d_b5));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *st_ab =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_ab));
        sieve_online_state_t *st_b5 =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*st_b5));
        sieve_presig_bundle_t *b_ab =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_ab));
        sieve_presig_bundle_t *b_b5 =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*b_b5));
        uint8_t *sigs = (uint8_t *)malloc(n * (size_t)MLDSA_CRYPTO_BYTES);
        sim_net_t net_ab, net_b5;

        const uint8_t *ab_p[3][16];
        size_t ab_l[3][16];
        const uint8_t *b5_p[5][16];
        size_t b5_l[5][16];
        uint8_t r1_ab[SIEVE_R1_MSG_BYTES];
        uint8_t b5_r1[SIEVE_B5_R1_MSG_BYTES];
        uint8_t b5_r2[SIEVE_B5_R2_MSG_BYTES];
        uint8_t b5_r3[SIEVE_B5_R3_MSG_BYTES];
        uint8_t b5_r4[SIEVE_B5_R4_MSG_BYTES];
        uint8_t b5_r5[SIEVE_B5_R5_MSG_BYTES];
        uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

        uint64_t cyc_ab[3][BENCH_SAMPLES];
        uint64_t cyc_b5[5][BENCH_SAMPLES];
        uint64_t pid = 1ULL;
        size_t i, s;
        int it;

        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
            (void)sieve_online_state_init(&st_ab[i], n);
            (void)sieve_online_state_init(&st_b5[i], n);
        }
        (void)sim_net_init(&net_ab, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        (void)sim_net_init(&net_b5, n, SIEVE_R1_MSG_BYTES,
                           SIEVE_R2_MSG_BYTES, SIEVE_R3_MSG_BYTES);
        memset(key_seed, 0x31, sizeof(key_seed));
        memset(share_seed, 0x52, sizeof(share_seed));
        memset(sid, 0x73, sizeof(sid));
        (void)sieve_dealer_keygen(d_ab, keys, parties, n, t, key_seed,
                                  share_seed);
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        (void)sieve_dealer_keygen(d_b5, keys, parties, n, t, key_seed,
                                  share_seed);

        for (;;) {
            sieve_presig_bundle_t saved_ab, saved_b5;
            uint8_t msg[16] = {0};
            msg[0] = (uint8_t)(pid & 0xFFU);
            msg[1] = (uint8_t)((pid >> 8U) & 0xFFU);
            (void)sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL,
                                   0U);
            (void)sieve_dealer_presign(d_ab, b_ab, t, NULL);
            (void)sieve_dealer_presign_mode(d_b5, b_b5,
                                            SIEVE_MODE_ROBUST_B5, t, NULL);
            saved_ab = b_ab[0];
            saved_b5 = b_b5[0];
            if (sieve_online_run_sim(&net_ab, st_ab, keys, b_ab, n, sid,
                                     pid, mu, outcomes,
                                     sigs) == SIEVE_SIGN_ACCEPT &&
                sieve_online_b5_run_sim(&net_b5, st_b5, keys, b_b5, n, sid,
                                        pid, mu, NULL, outcomes, sigs,
                                        NULL) == SIEVE_SIGN_ACCEPT) {
                b_ab[0] = saved_ab;
                b_b5[0] = saved_b5;
                break;
            }
            pid++;
        }

        for (i = 0U; i < n; i++) {
            size_t r;
            for (r = 0U; r < 3U; r++) {
                ab_p[r][i] = sim_net_recv(&net_ab, r, i, 0U, &ab_l[r][i]);
            }
            for (r = 0U; r < 5U; r++) {
                b5_p[r][i] = sim_net_recv(&net_b5, r, i, 0U, &b5_l[r][i]);
            }
        }

        for (s = 0U; s < BENCH_SAMPLES; s++) {
            uint64_t c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                b_ab[0].consumed = 0;
                (void)sieve_online_round1_send(
                    &st_ab[0], &keys[0], &b_ab[0], sid, pid, mu, r1_ab);
                (void)sieve_online_round1_recv(&st_ab[0], &keys[0],
                                               ab_p[0], ab_l[0]);
                robust_compiler_barrier(st_ab[0].c_tilde);
            }
            cyc_ab[0][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_ab[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_round2_send(&st_ab[0], &b_ab[0], b5_r3);
                (void)sieve_online_round2_recv(&st_ab[0], &keys[0],
                                               &b_ab[0], ab_p[1], ab_l[1]);
                robust_compiler_barrier(st_ab[0].release_share);
            }
            cyc_ab[1][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_ab[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_round3_send(&st_ab[0], b5_r5);
                (void)sieve_online_round3_recv(&st_ab[0], &keys[0],
                                               ab_p[2], ab_l[2], sig_buf);
                robust_compiler_barrier(sig_buf);
            }
            cyc_ab[2][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                b_b5[0].consumed = 0;
                (void)sieve_online_b5_round1_send(
                    &st_b5[0], &keys[0], &b_b5[0], sid, pid, mu, b5_r1);
                (void)sieve_online_b5_round1_recv(&st_b5[0], &keys[0],
                                                  b5_p[0], b5_l[0]);
                robust_compiler_barrier(&st_b5[0].phase);
            }
            cyc_b5[0][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_b5[0].phase = SIEVE_PHASE_R1_DONE;
                (void)sieve_online_b5_round2_send(&st_b5[0], &b_b5[0],
                                                  b5_r2);
                (void)sieve_online_b5_round2_recv(&st_b5[0], &keys[0],
                                                  b5_p[1], b5_l[1]);
                robust_compiler_barrier(st_b5[0].c_tilde);
            }
            cyc_b5[1][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_b5[0].phase = SIEVE_PHASE_R2_DONE;
                (void)sieve_online_b5_round3_send(&st_b5[0], &b_b5[0],
                                                  b5_r3);
                (void)sieve_online_b5_round3_recv(
                    &st_b5[0], &keys[0], &b_b5[0], b5_p[2], b5_l[2]);
                robust_compiler_barrier(st_b5[0].z_share);
            }
            cyc_b5[2][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_b5[0].phase = SIEVE_PHASE_R3_DONE;
                (void)sieve_online_b5_round4_send(&st_b5[0], &b_b5[0],
                                                  b5_r4);
                (void)sieve_online_b5_round4_recv(&st_b5[0], &keys[0],
                                                  b5_p[3], b5_l[3]);
                robust_compiler_barrier(&st_b5[0].d_open);
            }
            cyc_b5[3][s] = (read_cycles_robust() - c0) / BENCH_ITERS;

            c0 = read_cycles_robust();
            for (it = 0; it < BENCH_ITERS; it++) {
                st_b5[0].phase = SIEVE_PHASE_R4_DONE;
                (void)sieve_online_b5_round5_send(&st_b5[0], &b_b5[0],
                                                  b5_r5);
                (void)sieve_online_b5_round5_recv(
                    &st_b5[0], &keys[0], b5_p[4], b5_l[4], sig_buf);
                robust_compiler_barrier(sig_buf);
            }
            cyc_b5[4][s] = (read_cycles_robust() - c0) / BENCH_ITERS;
        }

        for (i = 0U; i < 3U; i++) {
            qsort(cyc_ab[i], BENCH_SAMPLES, sizeof(uint64_t),
                  cmp_u64_robust);
        }
        for (i = 0U; i < 5U; i++) {
            qsort(cyc_b5[i], BENCH_SAMPLES, sizeof(uint64_t),
                  cmp_u64_robust);
        }

        printf("    n=%2zu (t=%zu) Abort: B/peer=%4" PRIu64 "+%3" PRIu64
               "+%4" PRIu64 "=%4" PRIu64 " | cyc R1=%6" PRIu64
               " R2=%6" PRIu64 " R3=%6" PRIu64 " (tot=%6" PRIu64 ")\n",
               n, t, net_ab.bytes_per_peer[0][0],
               net_ab.bytes_per_peer[0][1], net_ab.bytes_per_peer[0][2],
               net_ab.bytes_per_peer[0][0] + net_ab.bytes_per_peer[0][1] +
                   net_ab.bytes_per_peer[0][2],
               cyc_ab[0][BENCH_SAMPLES / 2], cyc_ab[1][BENCH_SAMPLES / 2],
               cyc_ab[2][BENCH_SAMPLES / 2],
               cyc_ab[0][BENCH_SAMPLES / 2] +
                   cyc_ab[1][BENCH_SAMPLES / 2] +
                   cyc_ab[2][BENCH_SAMPLES / 2]);
        printf(
            "    n=%2zu (t=%zu) B5   : B/peer=%3" PRIu64 "+%3" PRIu64
            "+%3" PRIu64 "+%" PRIu64 "+%4" PRIu64 "=%4" PRIu64
            " | cyc R1=%5" PRIu64 " R2=%6" PRIu64 " R3=%6" PRIu64
            " R4=%5" PRIu64 " R5=%6" PRIu64 " (tot=%6" PRIu64 ")\n",
            n, t, net_b5.bytes_per_peer[0][0], net_b5.bytes_per_peer[0][1],
            net_b5.bytes_per_peer[0][2], net_b5.bytes_per_peer[0][3],
            net_b5.bytes_per_peer[0][4],
            net_b5.bytes_per_peer[0][0] + net_b5.bytes_per_peer[0][1] +
                net_b5.bytes_per_peer[0][2] + net_b5.bytes_per_peer[0][3] +
                net_b5.bytes_per_peer[0][4],
            cyc_b5[0][BENCH_SAMPLES / 2], cyc_b5[1][BENCH_SAMPLES / 2],
            cyc_b5[2][BENCH_SAMPLES / 2], cyc_b5[3][BENCH_SAMPLES / 2],
            cyc_b5[4][BENCH_SAMPLES / 2],
            cyc_b5[0][BENCH_SAMPLES / 2] + cyc_b5[1][BENCH_SAMPLES / 2] +
                cyc_b5[2][BENCH_SAMPLES / 2] +
                cyc_b5[3][BENCH_SAMPLES / 2] +
                cyc_b5[4][BENCH_SAMPLES / 2]);

        sim_net_free(&net_b5);
        sim_net_free(&net_ab);
        for (i = 0U; i < n; i++) {
            sieve_online_state_free(&st_b5[i]);
            sieve_online_state_free(&st_ab[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(d_b5);
        sieve_dealer_free(d_ab);
        free(sigs);
        free(b_b5);
        free(b_ab);
        free(st_b5);
        free(st_ab);
        free(keys);
        free(d_b5);
        free(d_ab);
    }
}

/*
 * Context binding in Mode B5 (n = 4, t = 1). Party 0 runs one pid twice,
 * on two messages, with its presignature restored in between (rollback).
 * In the second run it receives the genuine Round-2 packet that party 1
 * sent in the first run. The digest differs from that of party 0's passing
 * tag, so the slot is bot and party 1 is in Diff (not Wrong, not Omit).
 * With every other peer silent, party 0 holds only its own share, aborts,
 * and sends no Round-3 share.
 */
static void test_b5_context_binding(uint64_t *rng)
{
    enum { CB_N = 4, CB_T = 1 };
    const size_t n = CB_N, t = CB_T;
    const uint64_t pid = 7700ULL;
    uint8_t parties[CB_N];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t msg[2][48];
    uint8_t mu[2][MLDSA_CRHBYTES];
    uint8_t r1[2][CB_N][SIEVE_B5_R1_MSG_BYTES];
    uint8_t r2[2][CB_N][SIEVE_B5_R2_MSG_BYTES];
    uint8_t r3[SIEVE_B5_R3_MSG_BYTES];
    const uint8_t *ptrs[CB_N];
    size_t lens[CB_N];
    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_online_state_t *st =
        (sieve_online_state_t *)sieve_alloc_aligned(3U * n * sizeof(*st));
    sieve_presig_bundle_t *saved =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*saved));
    sieve_presig_bundle_t *work =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*work));
    size_t run, i;

    TEST_ASSERT(dealer && keys && st && saved && work,
                "alloc context binding");
    /* 2 * lambda bits of digest per parameter set. */
    TEST_ASSERT(
        SIEVE_B5_DIGEST_BYTES == (MLD_CONFIG_PARAMETER_SET == 44   ? 32U
                                  : MLD_CONFIG_PARAMETER_SET == 65 ? 48U
                                                                   : 64U),
        "B5 digest size");
    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
    }
    for (i = 0U; i < 3U * n; i++) {
        TEST_ASSERT(sieve_online_state_init(&st[i], n) == 0,
                    "init context-binding state");
    }
    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    fill_det_bytes(sid, sizeof(sid), rng);
    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                                    share_seed) == 0,
                "context-binding keygen");
    TEST_ASSERT(sieve_dealer_presign_mode(
                    dealer, saved, SIEVE_MODE_ROBUST_B5, t, NULL) == 0,
                "context-binding presign");
    for (run = 0U; run < 2U; run++) {
        fill_det_bytes(msg[run], sizeof(msg[run]), rng);
        TEST_ASSERT(sieve_compute_mu(mu[run], keys[0].tr, msg[run],
                                     sizeof(msg[run]), NULL, 0U) == 0,
                    "context-binding mu");
    }

    /* Run 0 on mu[0] and run 1 on mu[1], same sid and pid, each from the
     * restored bundles, through Round-2 send. */
    for (run = 0U; run < 2U; run++) {
        sieve_online_state_t *s = st + run * n;
        memcpy(work, saved, n * sizeof(*saved));
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_b5_round1_send(&s[i], &keys[i], &work[i], sid,
                                            pid, mu[run], r1[run][i]) == 0,
                "context-binding R1 send");
            ptrs[i] = r1[run][i];
            lens[i] = SIEVE_B5_R1_MSG_BYTES;
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round1_recv(&s[i], &keys[i], ptrs,
                                                    lens) == 0,
                        "context-binding R1 recv");
            TEST_ASSERT(sieve_online_b5_round2_send(&s[i], &work[i],
                                                    r2[run][i]) == 0,
                        "context-binding R2 send");
        }
        /* Only the digest binds the packet to its run: the w1 shares of
         * the restored bundle are the same in both runs. */
        if (run == 1U) {
            TEST_ASSERT(memcmp(r2[0][1], r2[1][1], SIEVE_R1_W1_BYTES) == 0,
                        "restored bundle repeats the w1 share");
            TEST_ASSERT(memcmp(r2[0][1] + SIEVE_R1_W1_BYTES,
                               r2[1][1] + SIEVE_R1_W1_BYTES,
                               SIEVE_B5_DIGEST_BYTES) != 0,
                        "digests of the two runs differ");
        }
    }

    /* Full delivery with the stale packet in slot 1. */
    {
        sieve_online_state_t *s = st + n;
        const sieve_blame_t *bl = &s[0].blame;
        for (i = 0U; i < n; i++) {
            ptrs[i] = (i == 1U) ? r2[0][1] : r2[1][i];
            lens[i] = SIEVE_B5_R2_MSG_BYTES;
        }
        TEST_ASSERT(
            sieve_online_b5_round2_recv(&s[0], &keys[0], ptrs, lens) == 0,
            "stale packet: decode from the fresh shares");
        TEST_ASSERT(s[0].recv_ptrs[1] == NULL, "stale share is bot");
        TEST_ASSERT(bl->diff_mask[1] == 1U && bl->wrong_mask[1] == 0U &&
                        bl->omit_mask[1] == 0U && bl->num_diff == 1U &&
                        bl->num_wrong == 0U && bl->num_omit == 0U &&
                        bl->diff_parties[0] == parties[1],
                    "stale sender is in Diff only");
        for (i = 1U; i < n; i++) {
            ptrs[i] = r2[1][i];
        }
        TEST_ASSERT(
            sieve_online_b5_round2_recv(&s[2], &keys[2], ptrs, lens) == 0,
            "fresh decode at party 2");
        TEST_ASSERT(
            memcmp(&s[0].c_poly, &s[2].c_poly, sizeof(s[0].c_poly)) == 0,
            "challenge of run 1 at party 0");
        TEST_ASSERT(sieve_online_b5_round3_send(&s[0], &work[0], r3) == 0,
                    "Round-3 send after rejecting the stale share");
        TEST_ASSERT(memcmp(r3 + SIEVE_R2_MSG_BYTES, s[0].tag_digest,
                           SIEVE_B5_DIGEST_BYTES) == 0 &&
                        memcmp(r3 + SIEVE_R2_MSG_BYTES,
                               r2[1][0] + SIEVE_R1_W1_BYTES,
                               SIEVE_B5_DIGEST_BYTES) == 0,
                    "Round-3 packet carries the run-1 digest");
    }

    /* Rollback attack shape: only the own share and the stale one arrive.
     * Party 0 must abort instead of decoding with the stale share. */
    {
        sieve_online_state_t *s = st + 2U * n;
        memcpy(work, saved, n * sizeof(*saved));
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_b5_round1_send(&s[i], &keys[i], &work[i], sid,
                                            pid, mu[1], r1[1][i]) == 0,
                "attack R1 send");
            ptrs[i] = r1[1][i];
            lens[i] = SIEVE_B5_R1_MSG_BYTES;
        }
        TEST_ASSERT(
            sieve_online_b5_round1_recv(&s[0], &keys[0], ptrs, lens) == 0,
            "attack R1 recv");
        TEST_ASSERT(
            sieve_online_b5_round2_send(&s[0], &work[0], r2[1][0]) == 0,
            "attack R2 send");
        for (i = 0U; i < n; i++) {
            ptrs[i] = (i == 0U) ? r2[1][0] : (i == 1U) ? r2[0][1] : NULL;
            lens[i] = (ptrs[i] != NULL) ? SIEVE_B5_R2_MSG_BYTES : 0U;
        }
        TEST_ASSERT(sieve_online_b5_round2_recv(&s[0], &keys[0], ptrs,
                                                lens) == SIEVE_SIGN_ABORT,
                    "own share plus stale share must abort");
        TEST_ASSERT(s[0].phase == SIEVE_PHASE_ABORTED &&
                        s[0].blame.diff_mask[1] == 1U &&
                        s[0].blame.wrong_mask[1] == 0U,
                    "attack: stale sender in Diff, attempt aborted");
        TEST_ASSERT(sieve_online_b5_round3_send(&s[0], &work[0], r3) ==
                        SIEVE_SIGN_ABORT,
                    "no Round-3 share after the stale packet");
    }

    printf("  [B5, ML-DSA-%d, n=4, t=1] context binding PASS\n",
           MLD_CONFIG_PARAMETER_SET);
    for (i = 0U; i < 3U * n; i++) {
        sieve_online_state_free(&st[i]);
    }
    for (i = 0U; i < n; i++) {
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(work);
    free(saved);
    free(st);
    free(keys);
    free(dealer);
}

int main(void)
{
    static const quorum_spec_t a3_quorums[3] = {
        {5U, 1U}, {9U, 2U}, {13U, 3U}};
    static const quorum_spec_t b5_quorums[3] = {
        {4U, 1U}, {7U, 2U}, {10U, 3U}};
    uint64_t rng =
        0x524F425553543031ULL ^ (uint64_t)MLD_CONFIG_PARAMETER_SET;
    size_t i;

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    printf("test_robust_%d (backend=%s):\n", MLD_CONFIG_PARAMETER_SET,
           sieve_backend_name(sieve_get_backend()));

    for (i = 0U; i < 3U; i++) {
        test_robust_quorum(SIEVE_MODE_ROBUST_A3, a3_quorums[i].n,
                           a3_quorums[i].t, &rng);
    }
    for (i = 0U; i < 3U; i++) {
        test_robust_quorum(SIEVE_MODE_ROBUST_B5, b5_quorums[i].n,
                           b5_quorums[i].t, &rng);
    }
    test_b5_context_binding(&rng);
    test_ntt_points_and_backends(&rng);
    test_distributed_prep_robust_modes(&rng);
    bench_robust_vs_abort();

    printf("test_robust_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
