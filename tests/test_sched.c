/*
 * Tests for scheduling profiles and the shared Round-1 wave header:
 *   1. profile construction, parsing and closed-form expectations;
 *   2. wire format: shared-header and per-attempt Round 1 give identical
 *      outcomes and signatures, exact byte counts, and every started
 *      presignature is consumed;
 *   3. tag binding: a peer whose header (sid, mu, wave, first index,
 *      count) or pid differs makes the affected attempts fail in abort
 *      mode and is blamed as a different tag in modes A3 and B5;
 *   4. a short request simulation: the winner is the accepted attempt with
 *      the lowest index and the mean number of attempts per signature
 *      matches the closed form.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "protocol/protocol.h"
#include "protocol/sched.h"
#include "test_util.h"

#define WAVE_K 4U
#define SIM_REQUESTS 300U

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

static double closed_form(const uint32_t *k, size_t m, double p)
{
    double reach = 1.0, acc = 0.0;
    size_t w;
    for (w = 0U; w + 1U < m; w++) {
        acc += reach * (double)k[w];
        reach *= pow(1.0 - p, (double)k[w]);
    }
    return acc + reach * (double)k[m - 1U] /
                     (1.0 - pow(1.0 - p, (double)k[m - 1U]));
}

static void test_profiles(void)
{
    sieve_sched_profile_t pr;
    const double p = sieve_sched_default_accept_p();
    const uint32_t kb = sieve_sched_default_k();
    uint32_t eco[2];

    TEST_ASSERT(sieve_sched_profile_named(&pr, "balanced", 0U) == 0 &&
                    pr.num_waves == 1U && pr.k[0] == kb,
                "balanced profile");
    TEST_ASSERT(fabs(sieve_sched_expected_attempts(&pr, p) -
                     (double)kb / (1.0 - pow(1.0 - p, (double)kb))) < 1e-9,
                "balanced closed form K / (1 - (1-p)^K)");
    TEST_ASSERT(sieve_sched_wave_size(&pr, 5U) == kb, "last wave repeats");

    TEST_ASSERT(sieve_sched_profile_named(&pr, "economy", 0U) == 0 &&
                    pr.num_waves == 2U && pr.k[1] == kb,
                "economy profile");
    eco[0] = pr.k[0];
    eco[1] = pr.k[1];
    TEST_ASSERT(fabs(sieve_sched_expected_attempts(&pr, p) -
                     closed_form(eco, 2U, p)) < 1e-9,
                "economy closed form");
#if MLD_CONFIG_PARAMETER_SET == 44
    TEST_ASSERT(
        eco[0] == 3U &&
            fabs(sieve_sched_expected_attempts(&pr, p) - 7.479) < 5e-3,
        "economy ML-DSA-44: 7.479 attempts per signature");
#elif MLD_CONFIG_PARAMETER_SET == 65
    TEST_ASSERT(
        eco[0] == 4U &&
            fabs(sieve_sched_expected_attempts(&pr, p) - 9.078) < 5e-3,
        "economy ML-DSA-65: 9.078 attempts per signature");
#else
    TEST_ASSERT(
        eco[0] == 3U &&
            fabs(sieve_sched_expected_attempts(&pr, p) - 6.599) < 5e-3,
        "economy ML-DSA-87: 6.599 attempts per signature");
#endif
    TEST_ASSERT(sieve_sched_first_index(&pr, 0U) == 0U &&
                    sieve_sched_first_index(&pr, 1U) == eco[0] &&
                    sieve_sched_first_index(&pr, 3U) == eco[0] + 2U * kb,
                "first attempt index of each wave");
    TEST_ASSERT(sieve_sched_profile_named(&pr, "economy", 7U) == 0 &&
                    pr.k[1] == 7U,
                "economy with explicit K");

    TEST_ASSERT(
        sieve_sched_profile_named(&pr, "tail", 0U) == 0 &&
            pr.num_waves == 1U &&
            sieve_sched_done_within(&pr, p, 1U) > 0.95,
        "tail profile: first wave succeeds with probability > 0.95");
    TEST_ASSERT(sieve_sched_profile_named(&pr, "fastest", 0U) != 0,
                "unknown profile rejected");

    TEST_ASSERT(sieve_sched_profile_parse(&pr, "2,5,8") == 0 &&
                    pr.num_waves == 3U && pr.k[2] == 8U &&
                    sieve_sched_wave_size(&pr, 9U) == 8U &&
                    strcmp(pr.name, "waves:2-5-8") == 0,
                "explicit wave list");
    TEST_ASSERT(sieve_sched_profile_parse(&pr, "0") != 0 &&
                    sieve_sched_profile_parse(&pr, "3,") != 0 &&
                    sieve_sched_profile_parse(&pr, "3;9") != 0 &&
                    sieve_sched_profile_parse(&pr, "") != 0 &&
                    sieve_sched_profile_parse(&pr, "65") != 0,
                "malformed wave lists rejected");
    printf("  profiles and closed forms: OK\n");
}

static void test_req_id_encoding(void)
{
    static const char *const names[SIEVE_SCHED_NUM_BUILTIN_PROFILES] = {
        "balanced", "economy", "tail"};
    uint8_t idx = 0xAAU;
    uint8_t b;
    sieve_sched_profile_t pr, dec_pr;
    uint8_t id[SIEVE_REQ_ID_BYTES];
    uint8_t fresh[SIEVE_REQ_ID_FRESH_BYTES];
    uint64_t dec_start = 0ULL;
    uint32_t dec_mcap = 0U;
    uint8_t dec_idx = 0xAAU;
    const uint64_t t_start = 0x1122334455667788ULL;
    size_t i;

    for (i = 0U; i < SIEVE_REQ_ID_FRESH_BYTES; i++) {
        fresh[i] = (uint8_t)(0xA0U + i);
    }

    for (b = 0U; b < SIEVE_SCHED_NUM_BUILTIN_PROFILES; b++) {
        uint64_t start = 0x0102030405060708ULL + (uint64_t)b * 1000ULL;
        uint32_t m_cap = 12U + (uint32_t)b * 7U;
        TEST_ASSERT(sieve_sched_profile_named(&pr, names[b], 0U) == 0,
                    "named built-in profile");
        TEST_ASSERT(sieve_sched_profile_index(&pr, &idx) == 0 && idx == b,
                    "built-in profile index");
        TEST_ASSERT(sieve_sched_profile_by_index(&dec_pr, b) == 0 &&
                        dec_pr.num_waves == pr.num_waves &&
                        memcmp(dec_pr.k, pr.k,
                               pr.num_waves * sizeof(pr.k[0])) == 0,
                    "profile_by_index round trip");
        TEST_ASSERT(
            sieve_sched_req_id_encode(id, start, m_cap, b, t_start, fresh) ==
                0,
            "req_id_encode");
        /* Fixed-width LE layout: start[0..7], m_cap[8..11], idx[12],
         * t_start[13..20], fresh[21..31]. */
        TEST_ASSERT(
            id[0] == (uint8_t)(start & 0xFFU) &&
                id[7] == (uint8_t)((start >> 56) & 0xFFU) &&
                id[8] == (uint8_t)(m_cap & 0xFFU) && id[12] == b &&
                id[13] == (uint8_t)(t_start & 0xFFU) &&
                id[20] == (uint8_t)((t_start >> 56) & 0xFFU) &&
                memcmp(id + 21U, fresh, SIEVE_REQ_ID_FRESH_BYTES) == 0,
            "req_id wire layout");
        TEST_ASSERT(
            sieve_sched_req_id_decode(id, &dec_start, &dec_mcap, &dec_idx,
                                      &dec_pr) == 0 &&
                dec_start == start && dec_mcap == m_cap && dec_idx == b &&
                dec_pr.max_attempts == (uint64_t)m_cap &&
                dec_pr.num_waves == pr.num_waves &&
                memcmp(dec_pr.k, pr.k, pr.num_waves * sizeof(pr.k[0])) ==
                    0,
            "req_id_decode round trip");
    }

    /* Custom profiles are not in the built-in table. */
    TEST_ASSERT(sieve_sched_profile_parse(&pr, "1,9") == 0 &&
                    sieve_sched_profile_index(&pr, &idx) != 0,
                "custom wave list rejected from built-in table");
    TEST_ASSERT(sieve_sched_profile_named(&pr, "balanced", 3U) == 0 &&
                    sieve_sched_profile_index(&pr, &idx) != 0,
                "custom K rejected from built-in table");
    TEST_ASSERT(sieve_sched_profile_by_index(
                    &dec_pr, SIEVE_SCHED_NUM_BUILTIN_PROFILES) != 0 &&
                    sieve_sched_profile_by_index(
                        &dec_pr, SIEVE_SCHED_PROF_CUSTOM) != 0,
                "out-of-range profile index rejected");
    TEST_ASSERT(
        sieve_sched_req_id_encode(id, 0ULL, 0U, 0U, t_start, fresh) != 0 &&
            sieve_sched_req_id_encode(id, 0ULL, 10U, 7U, t_start, fresh) !=
                0,
        "invalid req_id_encode rejected");
    /* Custom sentinel encodes, decodes header, refuses prof_out. */
    TEST_ASSERT(
        sieve_sched_req_id_encode(id, 42ULL, 10U, SIEVE_SCHED_PROF_CUSTOM,
                                  t_start, fresh) == 0 &&
            sieve_sched_req_id_decode(id, &dec_start, &dec_mcap, &dec_idx,
                                      NULL) == 0 &&
            dec_start == 42ULL && dec_mcap == 10U &&
            dec_idx == SIEVE_SCHED_PROF_CUSTOM &&
            sieve_sched_req_id_decode(id, NULL, NULL, NULL, &dec_pr) != 0,
        "custom sentinel req_id decode");
    printf("  request id fixed-width encoding: OK\n");
}

typedef struct {
    size_t n, t, count;
    sieve_online_mode_t mode;
    sieve_dealer_t *dealer;
    sieve_party_key_t *keys;
    sieve_online_state_t *states;   /* [party][k] */
    sieve_presig_bundle_t *bundles; /* [party][k] */
    sieve_presig_bundle_t *one;
} wave_fixture_t;

static void fixture_init(wave_fixture_t *fx, size_t n, size_t t,
                         size_t count, sieve_online_mode_t mode,
                         uint64_t *rng)
{
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    size_t i;

    memset(fx, 0, sizeof(*fx));
    fx->n = n;
    fx->t = t;
    fx->count = count;
    fx->mode = mode;
    fx->dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*fx->dealer));
    fx->keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*fx->keys));
    fx->states = (sieve_online_state_t *)sieve_alloc_aligned(
        n * count * sizeof(*fx->states));
    fx->bundles =
        (sieve_presig_bundle_t *)calloc(n * count, sizeof(*fx->bundles));
    fx->one = (sieve_presig_bundle_t *)calloc(n, sizeof(*fx->one));
    TEST_ASSERT(
        fx->dealer && fx->keys && fx->states && fx->bundles && fx->one,
        "alloc wave fixture");
    memset(fx->states, 0, n * count * sizeof(*fx->states));
    for (i = 0U; i < n * count; i++) {
        TEST_ASSERT(sieve_online_state_init(&fx->states[i], n) == 0,
                    "init state");
    }
    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
    }
    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    TEST_ASSERT(sieve_dealer_keygen(fx->dealer, fx->keys, parties, n, t,
                                    key_seed, share_seed) == 0,
                "dealer keygen");
}

static void fixture_presign(wave_fixture_t *fx)
{
    size_t i, k;
    for (k = 0U; k < fx->count; k++) {
        TEST_ASSERT(sieve_dealer_presign_mode(fx->dealer, fx->one,
                                              fx->mode, 0U, NULL) == 0,
                    "presign");
        for (i = 0U; i < fx->n; i++) {
            fx->bundles[i * fx->count + k] = fx->one[i];
        }
    }
}

static void fixture_free(wave_fixture_t *fx)
{
    size_t i;
    for (i = 0U; i < fx->n * fx->count; i++) {
        sieve_online_state_free(&fx->states[i]);
    }
    for (i = 0U; i < fx->n; i++) {
        sieve_party_key_free(&fx->keys[i]);
    }
    sieve_dealer_free(fx->dealer);
    free(fx->dealer);
    free(fx->keys);
    free(fx->states);
    free(fx->bundles);
    free(fx->one);
}

static void make_hdr(sieve_wave_hdr_t *hdr, const sieve_party_key_t *key,
                     uint32_t wave, uint32_t first_idx, uint64_t *rng)
{
    uint8_t msg[32];
    fill_det_bytes(hdr->sid, sizeof(hdr->sid), rng);
    fill_det_bytes(msg, sizeof(msg), rng);
    TEST_ASSERT(sieve_compute_mu(hdr->mu, key->tr, msg, sizeof(msg), NULL,
                                 0U) == 0,
                "compute mu");
    hdr->wave = wave;
    hdr->first_idx = first_idx;
}

static void test_wave_wire(uint64_t *rng)
{
    const size_t n = 3U, t = 1U, count = WAVE_K;
    wave_fixture_t fx;
    sieve_presig_bundle_t *saved;
    sieve_wave_hdr_t hdr;
    uint64_t pids[WAVE_K];
    uint8_t sig_a[MLDSA_CRYPTO_BYTES], sig_b[MLDSA_CRYPTO_BYTES];
    uint8_t probe[SIEVE_R1_MSG_BYTES * WAVE_K + SIEVE_WAVE_HDR_BYTES];
    size_t i, k, trial, winners = 0U;

    fixture_init(&fx, n, t, count, SIEVE_MODE_ABORT, rng);
    saved = (sieve_presig_bundle_t *)calloc(n * count, sizeof(*saved));
    TEST_ASSERT(saved != NULL, "alloc saved bundles");

    TEST_ASSERT(
        sieve_wave_r1_bytes(SIEVE_MODE_ABORT, count) ==
                SIEVE_WAVE_HDR_BYTES +
                    count * (SIEVE_PID_BYTES + SIEVE_R1_W1_BYTES) &&
            sieve_wave_r1_bytes(SIEVE_MODE_ROBUST_A3, count) ==
                sieve_wave_r1_bytes(SIEVE_MODE_ABORT, count) &&
            sieve_wave_r1_bytes(SIEVE_MODE_ROBUST_B5, count) ==
                SIEVE_WAVE_HDR_BYTES + count * SIEVE_PID_BYTES &&
            SIEVE_WAVE_HDR_BYTES == 108U,
        "shared-header Round-1 lengths");

    for (trial = 0U; trial < 12U; trial++) {
        sieve_wave_result_t ra, rb;
        fixture_presign(&fx);
        memcpy(saved, fx.bundles, n * count * sizeof(*saved));
        make_hdr(&hdr, &fx.keys[0], 1U, 7U, rng);
        for (k = 0U; k < count; k++) {
            pids[k] = 9000ULL + trial * count + k;
        }
        TEST_ASSERT(
            sieve_wave_run_sim(fx.states, fx.keys, fx.bundles, n, count,
                               &hdr, pids, 1, &ra, sig_a) == 0 &&
                !ra.any_abort,
            "shared-header wave runs");
        for (i = 0U; i < n * count; i++) {
            TEST_ASSERT(fx.bundles[i].consumed == 1,
                        "every started presignature is consumed");
        }
        TEST_ASSERT(sieve_wave_round1_send(SIEVE_MODE_ABORT, fx.states,
                                           &fx.keys[0], fx.bundles, count,
                                           &hdr, pids, probe) != 0,
                    "a consumed presignature cannot start again");
        memcpy(fx.bundles, saved, n * count * sizeof(*saved));
        TEST_ASSERT(
            sieve_wave_run_sim(fx.states, fx.keys, fx.bundles, n, count,
                               &hdr, pids, 0, &rb, sig_b) == 0 &&
                !rb.any_abort,
            "per-attempt wave runs");
        TEST_ASSERT(
            ra.winner == rb.winner && ra.accepted_mask == rb.accepted_mask,
            "same outcomes with either Round-1 encoding");
        TEST_ASSERT(
            ra.r1_bytes ==
                    (uint64_t)(n - 1U) *
                        sieve_wave_r1_bytes(SIEVE_MODE_ABORT, count) &&
                rb.r1_bytes ==
                    (uint64_t)(n - 1U) * count * SIEVE_R1_MSG_BYTES &&
                ra.r2_bytes == rb.r2_bytes && ra.r3_bytes == rb.r3_bytes,
            "byte counts per round");
        if (ra.winner >= 0) {
            winners++;
            TEST_ASSERT(memcmp(sig_a, sig_b, MLDSA_CRYPTO_BYTES) == 0,
                        "same signature with either encoding");
            TEST_ASSERT(mld_sign_verify_extmu(sig_a, hdr.mu, fx.keys[0].pk,
                                              NULL) == 0,
                        "wave signature verifies");
            TEST_ASSERT((ra.accepted_mask &
                         ((1ULL << (unsigned)ra.winner) - 1ULL)) == 0ULL,
                        "winner is the lowest accepted index");
            TEST_ASSERT(fx.states[(size_t)ra.winner].attempt_idx ==
                                7U + (uint32_t)ra.winner &&
                            fx.states[0].wave == 1U,
                        "attempt index and wave recorded in the state");
        }
    }
    TEST_ASSERT(winners > 0U, "some wave produced a signature");
    printf(
        "  wave wire format: OK (%zu/12 waves signed, R1 %zu vs %zu B "
        "per peer)\n",
        winners, sieve_wave_r1_bytes(SIEVE_MODE_ABORT, count),
        (size_t)(count * SIEVE_R1_MSG_BYTES));
    free(saved);
    fixture_free(&fx);
}

/* Build the Round-1 wave messages of all parties into `bufs`. */
static void wave_send_all(wave_fixture_t *fx, const sieve_wave_hdr_t *hdr,
                          const uint64_t *pids, uint8_t *bufs,
                          size_t stride)
{
    size_t i;
    for (i = 0U; i < fx->n; i++) {
        TEST_ASSERT(sieve_wave_round1_send(
                        fx->mode, &fx->states[i * fx->count], &fx->keys[i],
                        &fx->bundles[i * fx->count], fx->count, hdr, pids,
                        bufs + i * stride) == 0,
                    "wave round-1 send");
    }
}

/*
 * Party 0 receives the wave after one field of party `bad`'s message is
 * changed; returns the per-attempt results in `rc`.
 */
static void wave_recv_tampered(wave_fixture_t *fx, const uint8_t *bufs,
                               size_t stride, size_t bad, size_t offset,
                               int drop, int *rc)
{
    const uint8_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t lens[SHAMIR_MAX_PARTIES];
    uint8_t *copy = (uint8_t *)malloc(stride);
    const size_t len = sieve_wave_r1_bytes(fx->mode, fx->count);
    size_t i;

    TEST_ASSERT(copy != NULL, "alloc tamper copy");
    memcpy(copy, bufs + bad * stride, len);
    copy[offset] ^= 0x01U;
    for (i = 0U; i < fx->n; i++) {
        ptrs[i] = (i == bad) ? copy : bufs + i * stride;
        lens[i] = (i == bad && drop) ? len - 1U : len;
    }
    (void)sieve_wave_round1_recv(fx->mode, &fx->states[0], &fx->keys[0],
                                 fx->count, ptrs, lens, rc);
    free(copy);
}

static void test_wave_binding(sieve_online_mode_t mode, size_t n, size_t t,
                              uint64_t *rng)
{
    const size_t count = WAVE_K;
    const size_t stride =
        SIEVE_R1_MSG_BYTES * WAVE_K + SIEVE_WAVE_HDR_BYTES;
    const size_t att_len = (mode == SIEVE_MODE_ROBUST_B5)
                               ? SIEVE_WAVE_B5_R1_ATT_BYTES
                               : SIEVE_WAVE_R1_ATT_BYTES;
    /* Offsets of sid, mu, wave, first index, count, and pid of attempt 2.
     */
    const size_t offs[6] = {3U,
                            SIEVE_SID_BYTES + 5U,
                            SIEVE_SID_BYTES + MLDSA_CRHBYTES,
                            SIEVE_SID_BYTES + MLDSA_CRHBYTES + 4U,
                            SIEVE_SID_BYTES + MLDSA_CRHBYTES + 8U,
                            SIEVE_WAVE_HDR_BYTES + 2U * att_len + 5U};
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pids[WAVE_K];
    uint8_t *bufs;
    int rc[WAVE_K];
    size_t f, k;
    const size_t bad = n - 1U;

    fixture_init(&fx, n, t, count, mode, rng);
    bufs = (uint8_t *)malloc(n * stride);
    TEST_ASSERT(bufs != NULL, "alloc wave buffers");
    for (f = 0U; f < 7U; f++) {
        fixture_presign(&fx);
        make_hdr(&hdr, &fx.keys[0], 2U, 11U, rng);
        for (k = 0U; k < count; k++) {
            pids[k] = 500ULL + 10ULL * f + k;
        }
        wave_send_all(&fx, &hdr, pids, bufs, stride);
        /* f < 6: one field changed; f == 6: truncated message. */
        wave_recv_tampered(&fx, bufs, stride, bad, (f < 6U) ? offs[f] : 0U,
                           f == 6U, rc);
        for (k = 0U; k < count; k++) {
            const int affected = (f != 5U) || (k == 2U);
            /* A count that disagrees with the length makes the packet
             * malformed; a pid that names no local attempt leaves that
             * attempt without an entry: both are omissions. */
            const int omitted = (f == 4U) || (f == 6U) || (f == 5U);
            if (mode == SIEVE_MODE_ABORT) {
                TEST_ASSERT((rc[k] != 0) == affected,
                            "abort mode: exactly the attempts whose tag "
                            "differs abort");
            } else {
                const sieve_blame_t *bl = &fx.states[k].blame;
                TEST_ASSERT(rc[k] == 0,
                            "robust mode: n - t matching tags suffice");
                if (omitted) {
                    TEST_ASSERT(bl->omit_mask[bad] ==
                                        (uint8_t)(affected ? 1U : 0U) &&
                                    bl->diff_mask[bad] == 0U,
                                "malformed packet or missing pid entry is "
                                "an omission");
                } else {
                    TEST_ASSERT(bl->diff_mask[bad] ==
                                        (uint8_t)(affected ? 1U : 0U) &&
                                    bl->omit_mask[bad] == 0U,
                                "changed tag field is blamed as a "
                                "different tag");
                }
            }
        }
    }
    printf(
        "  tag binding (%s, n=%zu, t=%zu): sid, mu, wave, first index, "
        "count, pid and length all bound: OK\n",
        (mode == SIEVE_MODE_ABORT)       ? "abort"
        : (mode == SIEVE_MODE_ROBUST_A3) ? "A3"
                                         : "B5",
        n, t);
    free(bufs);
    fixture_free(&fx);
}

/* Unit tests of the selection rule, the attempt budget and the 32-bit
 * guards. */
static void test_select_and_budget(uint64_t *rng)
{
    static const int all_rej[4] = {0, 0, 0, 0};
    static const int acc_late[4] = {0, 0, 1, 1};
    static const int abort_first[4] = {0, -1, 1, 0};
    static const int abort_after[4] = {1, -1, 0, 0};
    sieve_sched_profile_t pr;
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pids[WAVE_K];
    uint8_t buf[SIEVE_R1_MSG_BYTES * WAVE_K + SIEVE_WAVE_HDR_BYTES];
    size_t k;

    TEST_ASSERT(sieve_sched_select(all_rej, 4U) == SIEVE_SCHED_SEL_NEXT,
                "all rejected: next wave");
    TEST_ASSERT(sieve_sched_select(acc_late, 4U) == 2,
                "lowest accepted index");
    TEST_ASSERT(
        sieve_sched_select(abort_first, 4U) == SIEVE_SCHED_SEL_ABORT,
        "an abort before any acceptance fails the request");
    TEST_ASSERT(sieve_sched_select(abort_after, 4U) == 0,
                "an abort after the selected attempt is irrelevant");

    TEST_ASSERT(sieve_sched_profile_named(&pr, "economy", 0U) == 0 &&
                    pr.max_attempts == SIEVE_SCHED_DEFAULT_MAX_ATTEMPTS,
                "default attempt budget");
    pr.max_attempts = (uint64_t)pr.k[0] + 2U * pr.k[1] + 1U;
    TEST_ASSERT(sieve_sched_max_waves(&pr) == 4U,
                "budget: waves whose first index is below the budget");
    TEST_ASSERT(fabs(sieve_sched_exhaust_prob(&pr, 0.25) -
                     pow(0.75, (double)(pr.k[0] + 3U * pr.k[1]))) < 1e-12,
                "exhaustion probability (1-p)^{s_W}");

    /* Regression: the exhaustion probability at the default budget is
     * far below 2^-53 and must not round to zero. */
    {
        sieve_sched_profile_t d;
        double e, logsum = 0.0;
        size_t w;
        TEST_ASSERT(sieve_sched_profile_named(&d, "economy", 0U) == 0,
                    "economy");
        for (w = 0U; w < sieve_sched_max_waves(&d); w++) {
            logsum += (double)sieve_sched_wave_size(&d, w) * log(0.8);
        }
        e = sieve_sched_exhaust_prob(&d, 0.2);
        TEST_ASSERT(e > 0.0 && fabs(log(e) - logsum) < 1e-9,
                    "exhaustion probability below 2^-53 is not zero");
    }
    /* Leader status byte: only 0 and 1 are valid; 2..254 and 0xFF are
     * aborts. */
    {
        unsigned v;
        TEST_ASSERT(
            sieve_sched_status_decode(0U) == SIEVE_SCHED_ST_CONT &&
                sieve_sched_status_decode(1U) == SIEVE_SCHED_ST_DONE,
            "valid status bytes");
        for (v = 2U; v < 256U; v++) {
            TEST_ASSERT(sieve_sched_status_decode((uint8_t)v) ==
                            SIEVE_SCHED_ST_ABORT,
                        "malformed status byte is an abort");
        }
    }

    fixture_init(&fx, 3U, 1U, WAVE_K, SIEVE_MODE_ABORT, rng);
    fixture_presign(&fx);
    make_hdr(&hdr, &fx.keys[0], 0U, UINT32_MAX - 2U, rng);
    for (k = 0U; k < WAVE_K; k++) {
        pids[k] = 70ULL + k;
    }
    TEST_ASSERT(
        sieve_wave_round1_send(SIEVE_MODE_ABORT, fx.states, &fx.keys[0],
                               fx.bundles, WAVE_K, &hdr, pids, buf) != 0,
        "attempt indices beyond 32 bits are refused");
    fixture_free(&fx);
    printf("  selection rule, attempt budget, 32-bit guards: OK\n");
}

/*
 * Per-pid demultiplexing of a peer's wave packet: reordered entries,
 * duplicated pids and a local attempt state whose (sid, mu) differs from
 * the wave.
 */
static void test_wave_demux(sieve_online_mode_t mode, size_t n, size_t t,
                            uint64_t *rng)
{
    const size_t count = WAVE_K;
    const size_t stride =
        SIEVE_R1_MSG_BYTES * WAVE_K + SIEVE_WAVE_HDR_BYTES;
    const size_t att_len = (mode == SIEVE_MODE_ROBUST_B5)
                               ? SIEVE_WAVE_B5_R1_ATT_BYTES
                               : SIEVE_WAVE_R1_ATT_BYTES;
    const size_t len = sieve_wave_r1_bytes(mode, count);
    const size_t bad = n - 1U;
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pids[WAVE_K];
    uint8_t *bufs = (uint8_t *)malloc(n * stride);
    uint8_t *copy = (uint8_t *)malloc(stride);
    uint8_t *tmp = (uint8_t *)malloc(att_len);
    const uint8_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t lens[SHAMIR_MAX_PARTIES];
    int rc[WAVE_K];
    size_t c, i, k;

    TEST_ASSERT(bufs && copy && tmp, "alloc demux buffers");
    fixture_init(&fx, n, t, count, mode, rng);
    for (c = 0U; c < 3U; c++) {
        fixture_presign(&fx);
        make_hdr(&hdr, &fx.keys[0], 1U, 4U, rng);
        for (k = 0U; k < count; k++) {
            pids[k] = 800ULL + 10ULL * c + k;
        }
        wave_send_all(&fx, &hdr, pids, bufs, stride);
        memcpy(copy, bufs + bad * stride, len);
        if (c == 0U) {
            /* Swap entries 1 and 2: each pid is found, at the wrong
             * index. */
            memcpy(tmp, copy + SIEVE_WAVE_HDR_BYTES + att_len, att_len);
            memcpy(copy + SIEVE_WAVE_HDR_BYTES + att_len,
                   copy + SIEVE_WAVE_HDR_BYTES + 2U * att_len, att_len);
            memcpy(copy + SIEVE_WAVE_HDR_BYTES + 2U * att_len, tmp,
                   att_len);
        } else if (c == 1U) {
            /* Entry 3 repeats the pid of entry 0. */
            memcpy(copy + SIEVE_WAVE_HDR_BYTES + 3U * att_len,
                   copy + SIEVE_WAVE_HDR_BYTES, SIEVE_PID_BYTES);
        } else {
            /* The local state of attempt 1 carries another mu. */
            fx.states[1].mu[0] ^= 0x01U;
        }
        for (i = 0U; i < n; i++) {
            ptrs[i] = (i == bad) ? copy : bufs + i * stride;
            lens[i] = len;
        }
        (void)sieve_wave_round1_recv(mode, &fx.states[0], &fx.keys[0],
                                     count, ptrs, lens, rc);
        for (k = 0U; k < count; k++) {
            const sieve_blame_t *bl = &fx.states[k].blame;
            if (c == 0U) {
                const int hit = (k == 1U || k == 2U);
                if (mode == SIEVE_MODE_ABORT) {
                    TEST_ASSERT((rc[k] != 0) == hit,
                                "swapped entries: exactly those abort");
                } else {
                    TEST_ASSERT(rc[k] == 0 &&
                                    bl->diff_mask[bad] ==
                                        (uint8_t)(hit ? 1U : 0U) &&
                                    bl->omit_mask[bad] == 0U,
                                "swapped entries are different tags");
                }
            } else if (c == 1U) {
                const int hit = (k == 0U || k == 3U);
                if (mode == SIEVE_MODE_ABORT) {
                    TEST_ASSERT((rc[k] != 0) == hit,
                                "duplicated pid: both pids fail");
                } else {
                    TEST_ASSERT(rc[k] == 0 &&
                                    bl->omit_mask[bad] ==
                                        (uint8_t)(hit ? 1U : 0U) &&
                                    bl->diff_mask[bad] == 0U,
                                "duplicated pid is malformed, missing pid "
                                "is omitted");
                }
            } else if (mode == SIEVE_MODE_ABORT) {
                TEST_ASSERT((rc[k] != 0) == (k == 1U),
                            "a local state outside the wave fails");
            }
        }
    }
    printf("  per-pid demultiplexing (%s): OK\n",
           (mode == SIEVE_MODE_ABORT)       ? "abort"
           : (mode == SIEVE_MODE_ROBUST_A3) ? "A3"
                                            : "B5");
    free(bufs);
    free(copy);
    free(tmp);
    fixture_free(&fx);
}

/*
 * Regression: an attempt that aborts at every party before a later
 * attempt accepts fails the request; the later acceptance is not
 * selected.
 */
static void test_abort_before_accept(uint64_t *rng)
{
    const size_t n = 3U, t = 1U, count = WAVE_K;
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pids[WAVE_K];
    uint8_t sig[MLDSA_CRYPTO_BYTES];
    size_t trial, k, hits = 0U;

    fixture_init(&fx, n, t, count, SIEVE_MODE_ABORT, rng);
    for (trial = 0U; trial < 40U && hits < 3U; trial++) {
        sieve_wave_result_t res;
        fixture_presign(&fx);
        /* Party n-1 holds an inconsistent w1 share for attempt 0, so the
         * Round-1 check of attempt 0 fails at every party. */
        fx.bundles[(n - 1U) * count + 0U].w1_share[0] ^= 1U;
        make_hdr(&hdr, &fx.keys[0], 0U, 0U, rng);
        for (k = 0U; k < count; k++) {
            pids[k] = 3000ULL + trial * count + k;
        }
        TEST_ASSERT(
            sieve_wave_run_sim(fx.states, fx.keys, fx.bundles, n, count,
                               &hdr, pids, 1, &res, sig) == 0,
            "wave runs");
        TEST_ASSERT(res.any_abort && res.request_abort &&
                        res.winner == -1 &&
                        (res.accepted_mask & 1ULL) == 0,
                    "abort of attempt 0 fails the request");
        if (res.accepted_mask != 0ULL) {
            hits++;
        }
    }
    TEST_ASSERT(hits > 0U, "a later attempt accepted in some trial");
    printf(
        "  abort before acceptance fails the request (%zu trials with "
        "a later acceptance): OK\n",
        hits);
    fixture_free(&fx);
}

/*
 * Robust mode: an aborted attempt's slice in a concatenated round carries
 * the erasure marker 0xFF.., which receivers record as an omission; a
 * zero slice would be decoded as a wrong share and blame an honest party.
 */
static void test_erasure_marker(uint64_t *rng)
{
    const size_t n = 5U, t = 1U, count = 1U;
    const size_t bad = n - 1U;
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pid;
    uint8_t *r1 = (uint8_t *)malloc(n * SIEVE_R1_MSG_BYTES * 2U);
    uint8_t r2[5][SIEVE_R2_MSG_BYTES];
    const uint8_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t lens[SHAMIR_MAX_PARTIES];
    size_t c, i;
    const size_t stride = SIEVE_R1_MSG_BYTES * 2U;

    TEST_ASSERT(r1 != NULL, "alloc");
    fixture_init(&fx, n, t, count, SIEVE_MODE_ROBUST_A3, rng);
    for (c = 0U; c < 2U; c++) {
        const sieve_blame_t *bl;
        fixture_presign(&fx);
        make_hdr(&hdr, &fx.keys[0], 0U, 0U, rng);
        pid = 9100ULL + c;
        wave_send_all(&fx, &hdr, &pid, r1, stride);
        for (i = 0U; i < n; i++) {
            ptrs[i] = r1 + i * stride;
            lens[i] = sieve_wave_r1_bytes(SIEVE_MODE_ROBUST_A3, count);
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_wave_round1_recv(
                            SIEVE_MODE_ROBUST_A3, &fx.states[i],
                            &fx.keys[i], count, ptrs, lens, NULL) == 0,
                        "A3 round 1");
            TEST_ASSERT(sieve_online_a3_round2_send(
                            &fx.states[i], &fx.bundles[i], r2[i]) == 0,
                        "A3 round-2 send");
        }
        /* Party `bad` aborted the attempt: c = 0 uses the marker, c = 1
         * a zero slice. */
        memset(r2[bad], (c == 0U) ? 0xFF : 0x00, SIEVE_R2_MSG_BYTES);
        for (i = 0U; i < n; i++) {
            ptrs[i] = r2[i];
            lens[i] = SIEVE_R2_MSG_BYTES;
        }
        TEST_ASSERT(
            sieve_online_a3_round2_recv(&fx.states[0], &fx.keys[0],
                                        &fx.bundles[0], ptrs, lens) == 0,
            "A3 round 2 decodes with one bad slice");
        bl = &fx.states[0].blame;
        if (c == 0U) {
            TEST_ASSERT(
                bl->omit_mask[bad] == 1U && bl->wrong_mask[bad] == 0U,
                "erasure marker is an omission");
        } else {
            TEST_ASSERT(bl->wrong_mask[bad] == 1U,
                        "a zero slice would be blamed as a wrong share");
        }
    }
    printf("  erasure marker in robust rounds: OK\n");
    free(r1);
    fixture_free(&fx);
}

static void test_request_sim(uint64_t *rng)
{
    const size_t n = 3U, t = 1U;
    sieve_sched_profile_t pr;
    wave_fixture_t fx;
    const double p = sieve_sched_default_accept_p();
    double sum = 0.0, sq = 0.0, mean, se, expect;
    uint64_t pid = 1ULL;
    size_t r, k, kmax;

    TEST_ASSERT(sieve_sched_profile_named(&pr, "economy", 0U) == 0,
                "economy profile");
    kmax = sieve_sched_max_wave_size(&pr);
    fixture_init(&fx, n, t, kmax, SIEVE_MODE_ABORT, rng);
    for (r = 0U; r < SIM_REQUESTS; r++) {
        sieve_wave_hdr_t hdr;
        uint8_t sig[MLDSA_CRYPTO_BYTES];
        size_t w = 0U;
        double attempts = 0.0;
        int done = 0;

        make_hdr(&hdr, &fx.keys[0], 0U, 0U, rng);
        while (!done) {
            const size_t kw = sieve_sched_wave_size(&pr, w);
            uint64_t pids[SIEVE_SCHED_MAX_K];
            sieve_wave_result_t res;
            size_t i;

            TEST_ASSERT(w < 200U, "request terminates");
            fx.count = kw;
            fixture_presign(&fx);
            for (k = 0U; k < kw; k++) {
                pids[k] = pid++;
            }
            hdr.wave = (uint32_t)w;
            hdr.first_idx = (uint32_t)sieve_sched_first_index(&pr, w);
            TEST_ASSERT(
                sieve_wave_run_sim(fx.states, fx.keys, fx.bundles, n, kw,
                                   &hdr, pids, 1, &res, sig) == 0 &&
                    !res.any_abort,
                "wave runs");
            for (i = 0U; i < n * kw; i++) {
                TEST_ASSERT(fx.bundles[i].consumed == 1,
                            "started attempts consumed");
            }
            attempts += (double)kw;
            if (res.winner >= 0) {
                TEST_ASSERT(
                    (res.accepted_mask &
                     ((1ULL << (unsigned)res.winner) - 1ULL)) == 0ULL,
                    "lowest accepted index wins");
                TEST_ASSERT(mld_sign_verify_extmu(
                                sig, hdr.mu, fx.keys[0].pk, NULL) == 0,
                            "request signature verifies");
                done = 1;
            }
            w++;
        }
        sum += attempts;
        sq += attempts * attempts;
    }
    fx.count = kmax;
    mean = sum / (double)SIM_REQUESTS;
    se = sqrt((sq / (double)SIM_REQUESTS - mean * mean) /
              (double)(SIM_REQUESTS - 1U));
    expect = sieve_sched_expected_attempts(&pr, p);
    printf(
        "  economy, %u requests: %.3f attempts per signature (closed "
        "form %.3f, %.2f standard errors)\n",
        SIM_REQUESTS, mean, expect, (mean - expect) / se);
    TEST_ASSERT(fabs(mean - expect) <= 5.0 * se,
                "attempts per signature within 5 standard errors");
    fixture_free(&fx);
}

static void test_noticed_round1(sieve_online_mode_t mode, size_t n,
                                uint64_t *rng)
{
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pid = 31U;
    const uint8_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t lens[SHAMIR_MAX_PARTIES];
    size_t stride = sieve_wave_r1_bytes(mode, 1U);
    uint8_t *buf = malloc(n * stride);
    int rc;
    size_t i;
    TEST_ASSERT(buf != NULL, "notice fixture buffer");
    fixture_init(&fx, n, 1U, 1U, mode, rng);
    fixture_presign(&fx);
    make_hdr(&hdr, &fx.keys[0], 0U, 0U, rng);
    wave_send_all(&fx, &hdr, &pid, buf, stride);
    for (i = 0U; i < n; i++) {
        ptrs[i] = buf + i * stride;
        lens[i] = stride;
    }
    TEST_ASSERT(sieve_online_notice_peer(&fx.states[0], 1U) == 0,
                "mark noticed peer");
    (void)sieve_wave_round1_recv(mode, fx.states, &fx.keys[0], 1U, ptrs,
                                 lens, &rc);
    if (mode == SIEVE_MODE_ABORT) {
        TEST_ASSERT(rc == SIEVE_SIGN_ABORT, "noticed abort mode erasure");
        TEST_ASSERT(fx.states[0].blame.any_mask[1] == 0U,
                    "noticed peer not blamed");
    } else {
        TEST_ASSERT(rc == 0, "robust mode accepts noticed erasure");
        TEST_ASSERT(fx.states[0].blame.omit_mask[1] == 1U,
                    "robust mode records noticed erasure");
    }
    fixture_free(&fx);
    free(buf);
}

static void test_noticed_robust_output(sieve_online_mode_t mode, size_t n,
                                       uint64_t *rng)
{
    wave_fixture_t fx;
    sieve_wave_hdr_t hdr;
    uint64_t pid = 33U;
    const uint8_t *ptrs[SHAMIR_MAX_PARTIES];
    size_t lens[SHAMIR_MAX_PARTIES];
    uint8_t sigs[SHAMIR_MAX_PARTIES][MLDSA_CRYPTO_BYTES];
    int outcomes[SHAMIR_MAX_PARTIES];
    size_t stride = sieve_wave_r1_bytes(mode, 1U);
    size_t i, round, rounds = mode == SIEVE_MODE_ROBUST_A3 ? 3U : 5U;
    uint8_t *buf;
    if (stride < SIEVE_R3_MSG_BYTES) {
        stride = SIEVE_R3_MSG_BYTES;
    }
    if (stride < SIEVE_B5_R2_MSG_BYTES) {
        stride = SIEVE_B5_R2_MSG_BYTES;
    }
    if (stride < SIEVE_B5_R5_MSG_BYTES) {
        stride = SIEVE_B5_R5_MSG_BYTES;
    }
    buf = malloc(n * stride);
    TEST_ASSERT(buf != NULL, "robust notice buffers");
    fixture_init(&fx, n, 1U, 1U, mode, rng);
    fixture_presign(&fx);
    make_hdr(&hdr, &fx.keys[0], 0U, 0U, rng);
    wave_send_all(&fx, &hdr, &pid, buf, stride);
    for (i = 0U; i < n; i++) {
        ptrs[i] = buf + i * stride;
        lens[i] = sieve_wave_r1_bytes(mode, 1U);
    }
    TEST_ASSERT(sieve_online_notice_peer(&fx.states[0], 1U) == 0,
                "mark robust noticed peer");
    for (i = 0U; i < n; i++) {
        int rc;
        (void)sieve_wave_round1_recv(mode, &fx.states[i], &fx.keys[i], 1U,
                                     ptrs, lens, &rc);
        TEST_ASSERT(rc == 0, "robust round one");
    }
    for (round = 2U; round <= rounds; round++) {
        size_t len;
        if (mode == SIEVE_MODE_ROBUST_A3) {
            len = round == 2U ? SIEVE_R2_MSG_BYTES : SIEVE_R3_MSG_BYTES;
        } else {
            const size_t sizes[] = {0U,
                                    0U,
                                    SIEVE_B5_R2_MSG_BYTES,
                                    SIEVE_B5_R3_MSG_BYTES,
                                    SIEVE_B5_R4_MSG_BYTES,
                                    SIEVE_B5_R5_MSG_BYTES};
            len = sizes[round];
        }
        for (i = 0U; i < n; i++) {
            int rc;
            if (mode == SIEVE_MODE_ROBUST_A3) {
                rc = round == 2U ? sieve_online_a3_round2_send(
                                       &fx.states[i], &fx.bundles[i],
                                       buf + i * stride)
                                 : sieve_online_a3_round3_send(
                                       &fx.states[i], buf + i * stride);
            } else if (round == 2U) {
                rc = sieve_online_b5_round2_send(
                    &fx.states[i], &fx.bundles[i], buf + i * stride);
            } else if (round == 3U) {
                rc = sieve_online_b5_round3_send(
                    &fx.states[i], &fx.bundles[i], buf + i * stride);
            } else if (round == 4U) {
                rc = sieve_online_b5_round4_send(
                    &fx.states[i], &fx.bundles[i], buf + i * stride);
            } else {
                rc = sieve_online_b5_round5_send(
                    &fx.states[i], &fx.bundles[i], buf + i * stride);
            }
            TEST_ASSERT(rc == 0, "robust round send");
            ptrs[i] = buf + i * stride;
            lens[i] = len;
        }
        for (i = 0U; i < n; i++) {
            int rc;
            if (mode == SIEVE_MODE_ROBUST_A3) {
                rc = round == 2U ? sieve_online_a3_round2_recv(
                                       &fx.states[i], &fx.keys[i],
                                       &fx.bundles[i], ptrs, lens)
                                 : sieve_online_a3_round3_recv(
                                       &fx.states[i], &fx.keys[i], ptrs,
                                       lens, sigs[i]);
            } else if (round == 2U) {
                rc = sieve_online_b5_round2_recv(&fx.states[i],
                                                 &fx.keys[i], ptrs, lens);
            } else if (round == 3U) {
                rc = sieve_online_b5_round3_recv(
                    &fx.states[i], &fx.keys[i], &fx.bundles[i], ptrs,
                    lens);
            } else if (round == 4U) {
                rc = sieve_online_b5_round4_recv(&fx.states[i],
                                                 &fx.keys[i], ptrs, lens);
            } else {
                rc = sieve_online_b5_round5_recv(
                    &fx.states[i], &fx.keys[i], ptrs, lens, sigs[i]);
            }
            TEST_ASSERT(rc != SIEVE_SIGN_ABORT, "noticed robust output");
            outcomes[i] = rc;
        }
    }
    TEST_ASSERT(outcomes[0] == outcomes[2], "robust outcome agreement");
    if (outcomes[0] == SIEVE_SIGN_ACCEPT) {
        TEST_ASSERT(memcmp(sigs[0], sigs[2], MLDSA_CRYPTO_BYTES) == 0,
                    "robust signature agreement");
    }
    TEST_ASSERT(fx.states[0].blame.omit_mask[1], "noticed sender omitted");
    fixture_free(&fx);
    free(buf);
}

int main(void)
{
    uint64_t rng = 0x5C4ED01EULL + (uint64_t)MLD_CONFIG_PARAMETER_SET;

    printf("test_sched (ML-DSA-%d)\n", MLD_CONFIG_PARAMETER_SET);
    test_profiles();
    test_req_id_encoding();
    test_noticed_round1(SIEVE_MODE_ABORT, 3U, &rng);
    test_noticed_round1(SIEVE_MODE_ROBUST_A3, 5U, &rng);
    test_noticed_round1(SIEVE_MODE_ROBUST_B5, 4U, &rng);
    test_noticed_robust_output(SIEVE_MODE_ROBUST_A3, 5U, &rng);
    test_noticed_robust_output(SIEVE_MODE_ROBUST_B5, 4U, &rng);
    test_wave_wire(&rng);
    test_wave_binding(SIEVE_MODE_ABORT, 3U, 1U, &rng);
    test_wave_binding(SIEVE_MODE_ROBUST_A3, 5U, 1U, &rng);
    test_wave_binding(SIEVE_MODE_ROBUST_B5, 4U, 1U, &rng);
    test_select_and_budget(&rng);
    test_wave_demux(SIEVE_MODE_ABORT, 3U, 1U, &rng);
    test_wave_demux(SIEVE_MODE_ROBUST_A3, 5U, 1U, &rng);
    test_wave_demux(SIEVE_MODE_ROBUST_B5, 4U, 1U, &rng);
    test_abort_before_accept(&rng);
    test_erasure_marker(&rng);
    test_request_sim(&rng);
    printf("test_sched: PASS\n");
    return 0;
}
