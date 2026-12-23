/*
 * Waves of online signing attempts with a shared Round-1 header, and an
 * in-process abort-mode driver for one wave.
 *
 * The shared header changes only the encoding of Round 1: the tag of
 * every attempt is the tuple (sid, pid, mu, wave, index, count), and two
 * tags are equal exactly when all fields are equal. The receive path
 * rebuilds, per attempt and peer, a stand-alone Round-1 message whose tag
 * part equals the local tag exactly when the peer's header and pid match,
 * and then runs the unchanged per-attempt check of the mode.
 */

#include <stdlib.h>
#include <string.h>

#include "protocol/protocol.h"
#include "protocol/sched.h"
#include "sieve_wipe.h"

static void wave_store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void wave_store_le64(uint8_t out[8], uint64_t v)
{
    size_t i;
    for (i = 0U; i < 8U; i++) {
        out[i] = (uint8_t)((v >> (8U * i)) & 0xFFU);
    }
}

static size_t wave_att_bytes(sieve_online_mode_t mode)
{
    return (mode == SIEVE_MODE_ROBUST_B5) ? SIEVE_WAVE_B5_R1_ATT_BYTES
                                          : SIEVE_WAVE_R1_ATT_BYTES;
}

/* Stand-alone Round-1 message length of one attempt. */
static size_t wave_single_bytes(sieve_online_mode_t mode)
{
    return (mode == SIEVE_MODE_ROBUST_B5) ? SIEVE_B5_R1_MSG_BYTES
                                          : SIEVE_R1_MSG_BYTES;
}

static int wave_mode_valid(sieve_online_mode_t mode)
{
    return mode == SIEVE_MODE_ABORT || mode == SIEVE_MODE_ROBUST_A3 ||
           mode == SIEVE_MODE_ROBUST_B5;
}

size_t sieve_wave_r1_bytes(sieve_online_mode_t mode, size_t count)
{
    if (!wave_mode_valid(mode) || count == 0U) {
        return 0U;
    }
    return SIEVE_WAVE_HDR_BYTES + count * wave_att_bytes(mode);
}

static void wave_encode_hdr(uint8_t out[SIEVE_WAVE_HDR_BYTES],
                            const uint8_t sid[SIEVE_SID_BYTES],
                            const uint8_t mu[MLDSA_CRHBYTES],
                            uint32_t wave, uint32_t first_idx,
                            uint32_t count)
{
    memcpy(out, sid, SIEVE_SID_BYTES);
    memcpy(out + SIEVE_SID_BYTES, mu, MLDSA_CRHBYTES);
    wave_store_le32(out + SIEVE_SID_BYTES + MLDSA_CRHBYTES, wave);
    wave_store_le32(out + SIEVE_SID_BYTES + MLDSA_CRHBYTES + 4U,
                    first_idx);
    wave_store_le32(out + SIEVE_SID_BYTES + MLDSA_CRHBYTES + 8U, count);
}

static int wave_single_send(sieve_online_mode_t mode,
                            sieve_online_state_t *state,
                            const sieve_party_key_t *key,
                            sieve_presig_bundle_t *bundle,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            uint8_t *out)
{
    switch (mode) {
        case SIEVE_MODE_ABORT:
            return sieve_online_round1_send(state, key, bundle, sid, pid,
                                            mu, out);
        case SIEVE_MODE_ROBUST_A3:
            return sieve_online_a3_round1_send(state, key, bundle, sid,
                                               pid, mu, out);
        case SIEVE_MODE_ROBUST_B5:
            return sieve_online_b5_round1_send(state, key, bundle, sid,
                                               pid, mu, out);
        default:
            return SIEVE_SIGN_ABORT;
    }
}

static int wave_single_recv(sieve_online_mode_t mode,
                            sieve_online_state_t *state,
                            const sieve_party_key_t *key,
                            const uint8_t *const *peer_msgs,
                            const size_t *peer_lens)
{
    switch (mode) {
        case SIEVE_MODE_ABORT:
            return sieve_online_round1_recv(state, key, peer_msgs,
                                            peer_lens);
        case SIEVE_MODE_ROBUST_A3:
            return sieve_online_a3_round1_recv(state, key, peer_msgs,
                                               peer_lens);
        case SIEVE_MODE_ROBUST_B5:
            return sieve_online_b5_round1_recv(state, key, peer_msgs,
                                               peer_lens);
        default:
            return SIEVE_SIGN_ABORT;
    }
}

int sieve_wave_round1_send(sieve_online_mode_t mode,
                           sieve_online_state_t *states,
                           const sieve_party_key_t *key,
                           sieve_presig_bundle_t *bundles, size_t count,
                           const sieve_wave_hdr_t *hdr,
                           const uint64_t *pids, uint8_t *msg_out)
{
    uint8_t single[SIEVE_R1_MSG_BYTES];
    const size_t att_len = wave_att_bytes(mode);
    size_t k;

    if (!wave_mode_valid(mode) || states == NULL || key == NULL ||
        bundles == NULL || count == 0U || hdr == NULL || pids == NULL ||
        msg_out == NULL || count > (size_t)UINT32_MAX ||
        (uint64_t)hdr->first_idx + (uint64_t)count >
            (uint64_t)UINT32_MAX) {
        return SIEVE_SIGN_ABORT;
    }

    /* Consume every presignature of the wave before any byte is written.
     */
    for (k = 0U; k < count; k++) {
        uint8_t *att = msg_out + SIEVE_WAVE_HDR_BYTES + k * att_len;
        if (wave_single_send(mode, &states[k], key, &bundles[k], hdr->sid,
                             pids[k], hdr->mu, single) != 0) {
            size_t j;
            sieve_wipe(single, sizeof(single));
            for (j = 0U; j < k; j++) {
                sieve_presig_bundle_wipe(&bundles[j]);
                sieve_online_state_wipe_attempt(&states[j]);
                states[j].phase = SIEVE_PHASE_ABORTED;
            }
            return SIEVE_SIGN_ABORT;
        }
        states[k].wave = hdr->wave;
        states[k].attempt_idx = hdr->first_idx + (uint32_t)k;
        wave_store_le64(att, pids[k]);
        memcpy(att + SIEVE_PID_BYTES, single + SIEVE_TAG_BYTES,
               att_len - SIEVE_PID_BYTES);
    }
    sieve_wipe(single, sizeof(single));
    wave_encode_hdr(msg_out, hdr->sid, hdr->mu, hdr->wave, hdr->first_idx,
                    (uint32_t)count);
    return 0;
}

static uint32_t wave_load_le32(const uint8_t in[4])
{
    return (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
}

/* Largest wave a received header may announce. */
#define WAVE_MAX_PEER_COUNT 4096U

int sieve_wave_round1_recv(sieve_online_mode_t mode,
                           sieve_online_state_t *states,
                           const sieve_party_key_t *key, size_t count,
                           const uint8_t *const *peer_msgs,
                           const size_t *peer_lens, int *rc_out)
{
    /* Parsed header of each peer: count (0 if unparseable), wave and
     * first index; sid and mu are compared in place. */
    uint32_t p_count[SHAMIR_MAX_PARTIES];
    uint32_t p_wave[SHAMIR_MAX_PARTIES];
    uint32_t p_first[SHAMIR_MAX_PARTIES];
    const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
    size_t att_lens[SHAMIR_MAX_PARTIES];
    uint8_t *scratch;
    size_t att_len, single_len, n, i, k;
    int all_ok = 1;

    if (!wave_mode_valid(mode) || states == NULL || key == NULL ||
        count == 0U || count > (size_t)UINT32_MAX || peer_msgs == NULL ||
        peer_lens == NULL || key->n == 0U || key->n > SHAMIR_MAX_PARTIES) {
        return SIEVE_SIGN_ABORT;
    }
    n = key->n;
    att_len = wave_att_bytes(mode);
    single_len = wave_single_bytes(mode);

    scratch = (uint8_t *)malloc(n * single_len);
    if (scratch == NULL) {
        for (k = 0U; k < count; k++) {
            states[k].phase = SIEVE_PHASE_ABORTED;
            if (rc_out != NULL) {
                rc_out[k] = SIEVE_SIGN_ABORT;
            }
        }
        return SIEVE_SIGN_ABORT;
    }

    /*
     * Parse each peer's wave packet. A packet whose length does not match
     * the count it announces, or whose indices overflow 32 bits, is
     * malformed for every pid it might carry.
     */
    for (i = 0U; i < n; i++) {
        const uint8_t *m = peer_msgs[i];
        const uint8_t *f =
            (m != NULL) ? m + SIEVE_SID_BYTES + MLDSA_CRHBYTES : NULL;
        uint32_t cnt;
        p_count[i] = 0U;
        if (m == NULL || peer_lens[i] < SIEVE_WAVE_HDR_BYTES) {
            continue;
        }
        cnt = wave_load_le32(f + 8U);
        if (cnt == 0U || cnt > WAVE_MAX_PEER_COUNT ||
            peer_lens[i] != SIEVE_WAVE_HDR_BYTES + (size_t)cnt * att_len) {
            continue;
        }
        p_wave[i] = wave_load_le32(f);
        p_first[i] = wave_load_le32(f + 4U);
        if ((uint64_t)p_first[i] + (uint64_t)cnt > (uint64_t)UINT32_MAX) {
            continue;
        }
        p_count[i] = cnt;
    }

    for (k = 0U; k < count; k++) {
        int rc;
        const uint8_t *own_tag = states[k].tag;
        /* The local attempts of one wave share sid, mu and the wave, and
         * have consecutive indices. */
        const int pos_ok =
            (memcmp(states[k].tag, states[0].tag, SIEVE_SID_BYTES) == 0 &&
             memcmp(states[k].mu, states[0].mu, MLDSA_CRHBYTES) == 0 &&
             states[k].wave == states[0].wave &&
             (uint64_t)states[k].attempt_idx ==
                 (uint64_t)states[0].attempt_idx + (uint64_t)k);
        const uint64_t own_idx = (uint64_t)states[k].attempt_idx;

        for (i = 0U; i < n; i++) {
            uint8_t *dst = scratch + i * single_len;
            const uint8_t *m = peer_msgs[i];
            const uint8_t *hit = NULL;
            size_t hit_j = 0U, hits = 0U, j;
            int equal;

            att_ptrs[i] = NULL;
            att_lens[i] = 0U;
            if (p_count[i] == 0U) {
                continue;
            }
            /* Demultiplex by pid: the entry of the peer that names this
             * attempt's pid. No entry: missing; two entries: malformed. */
            for (j = 0U; j < p_count[i]; j++) {
                const uint8_t *e = m + SIEVE_WAVE_HDR_BYTES + j * att_len;
                if (memcmp(e, own_tag + SIEVE_SID_BYTES,
                           SIEVE_PID_BYTES) == 0) {
                    if (hits == 0U) {
                        hit = e;
                        hit_j = j;
                    }
                    hits++;
                }
            }
            if (hits != 1U) {
                continue;
            }
            /* Tag equality is equality of the tuple (sid, pid, mu, wave,
             * index, count). */
            equal = pos_ok && memcmp(m, own_tag, SIEVE_SID_BYTES) == 0 &&
                    memcmp(m + SIEVE_SID_BYTES, states[k].mu,
                           MLDSA_CRHBYTES) == 0 &&
                    p_wave[i] == states[k].wave &&
                    (size_t)p_count[i] == count &&
                    (uint64_t)p_first[i] + (uint64_t)hit_j == own_idx;
            memcpy(dst, own_tag, SIEVE_TAG_BYTES);
            if (!equal) {
                /* Some field of the tuple differs: mark the tag as
                 * different from the local one. */
                dst[0] ^= 0x01U;
            }
            memcpy(dst + SIEVE_TAG_BYTES, hit + SIEVE_PID_BYTES,
                   att_len - SIEVE_PID_BYTES);
            att_ptrs[i] = dst;
            att_lens[i] = single_len;
        }
        rc = wave_single_recv(mode, &states[k], key, att_ptrs, att_lens);
        if (rc_out != NULL) {
            rc_out[k] = rc;
        }
        if (rc != 0) {
            all_ok = 0;
        }
    }
    free(scratch);
    return all_ok ? 0 : SIEVE_SIGN_ABORT;
}

int sieve_wave_run_sim(sieve_online_state_t *states,
                       const sieve_party_key_t *keys,
                       sieve_presig_bundle_t *bundles, size_t n,
                       size_t count, const sieve_wave_hdr_t *hdr,
                       const uint64_t *pids, int shared_header,
                       sieve_wave_result_t *res,
                       uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    const size_t r1_len =
        shared_header ? sieve_wave_r1_bytes(SIEVE_MODE_ABORT, count)
                      : count * SIEVE_R1_MSG_BYTES;
    const size_t r2_len = count * SIEVE_R2_MSG_BYTES;
    const size_t r3_len = count * SIEVE_R3_MSG_BYTES;
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t *tx = NULL;
    uint8_t *sigs = NULL;
    int *winner = NULL;
    int *alive = NULL;
    size_t i, s, k;
    int rc = SIEVE_SIGN_ABORT;

    if (states == NULL || keys == NULL || bundles == NULL || n == 0U ||
        n > SHAMIR_MAX_PARTIES || count == 0U || count > 64U ||
        hdr == NULL || pids == NULL || res == NULL || sig_out == NULL) {
        return SIEVE_SIGN_ABORT;
    }
    memset(res, 0, sizeof(*res));
    res->winner = -1;

    tx = (uint8_t *)malloc(n * r3_len);
    sigs = (uint8_t *)malloc(n * count * (size_t)MLDSA_CRYPTO_BYTES);
    winner = (int *)malloc(n * sizeof(int));
    alive = (int *)malloc(n * count * sizeof(int));
    if (tx == NULL || sigs == NULL || winner == NULL || alive == NULL ||
        r1_len > r3_len || r2_len > r3_len) {
        goto done;
    }
    for (i = 0U; i < n * count; i++) {
        alive[i] = 1;
    }

#define WAVE_ST(i, k) (&states[(i)*count + (k)])
#define WAVE_BU(i, k) (&bundles[(i)*count + (k)])

    /* Round 1. */
    for (i = 0U; i < n; i++) {
        uint8_t *out = tx + i * r3_len;
        if (shared_header) {
            if (sieve_wave_round1_send(SIEVE_MODE_ABORT, WAVE_ST(i, 0U),
                                       &keys[i], WAVE_BU(i, 0U), count,
                                       hdr, pids, out) != 0) {
                goto done;
            }
        } else {
            for (k = 0U; k < count; k++) {
                if (sieve_online_round1_send(
                        WAVE_ST(i, k), &keys[i], WAVE_BU(i, k), hdr->sid,
                        pids[k], hdr->mu,
                        out + k * SIEVE_R1_MSG_BYTES) != 0) {
                    goto done;
                }
            }
        }
    }
    res->r1_bytes = (uint64_t)(n - 1U) * r1_len;
    for (i = 0U; i < n; i++) {
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = tx + s * r3_len;
            peer_lens[s] = r1_len;
        }
        if (shared_header) {
            int rcs[64];
            (void)sieve_wave_round1_recv(SIEVE_MODE_ABORT, WAVE_ST(i, 0U),
                                         &keys[i], count, peer_msgs,
                                         peer_lens, rcs);
            for (k = 0U; k < count; k++) {
                if (rcs[k] != 0) {
                    alive[i * count + k] = 0;
                    res->any_abort = 1;
                }
            }
        } else {
            for (k = 0U; k < count; k++) {
                const uint8_t *ap[SHAMIR_MAX_PARTIES];
                size_t al[SHAMIR_MAX_PARTIES];
                for (s = 0U; s < n; s++) {
                    ap[s] = peer_msgs[s] + k * SIEVE_R1_MSG_BYTES;
                    al[s] = SIEVE_R1_MSG_BYTES;
                }
                if (sieve_online_round1_recv(WAVE_ST(i, k), &keys[i], ap,
                                             al) != 0) {
                    alive[i * count + k] = 0;
                    res->any_abort = 1;
                }
            }
        }
    }

    /* Round 2. */
    for (i = 0U; i < n; i++) {
        for (k = 0U; k < count; k++) {
            uint8_t *out = tx + i * r3_len + k * SIEVE_R2_MSG_BYTES;
            if (!alive[i * count + k] ||
                sieve_online_round2_send(WAVE_ST(i, k), WAVE_BU(i, k),
                                         out) != 0) {
                alive[i * count + k] = 0;
                /* Erasure marker: 0xFF.. is not a valid packed F_q
                 * vector, so receivers read the slice as missing. */
                memset(out, 0xFF, SIEVE_R2_MSG_BYTES);
            }
        }
    }
    res->r2_bytes = (uint64_t)(n - 1U) * r2_len;
    for (i = 0U; i < n; i++) {
        for (k = 0U; k < count; k++) {
            if (!alive[i * count + k]) {
                continue;
            }
            for (s = 0U; s < n; s++) {
                peer_msgs[s] = tx + s * r3_len + k * SIEVE_R2_MSG_BYTES;
                peer_lens[s] = SIEVE_R2_MSG_BYTES;
            }
            if (sieve_online_round2_recv(WAVE_ST(i, k), &keys[i],
                                         WAVE_BU(i, k), peer_msgs,
                                         peer_lens) != 0) {
                alive[i * count + k] = 0;
                res->any_abort = 1;
            }
        }
    }

    /* Round 3: every party evaluates every attempt, then selects the
     * accepted attempt with the lowest index. */
    for (i = 0U; i < n; i++) {
        for (k = 0U; k < count; k++) {
            uint8_t *out = tx + i * r3_len + k * SIEVE_R3_MSG_BYTES;
            if (!alive[i * count + k] ||
                sieve_online_round3_send(WAVE_ST(i, k), out) != 0) {
                alive[i * count + k] = 0;
                memset(out, 0xFF, SIEVE_R3_MSG_BYTES);
            }
        }
    }
    res->r3_bytes = (uint64_t)(n - 1U) * r3_len;
    for (i = 0U; i < n; i++) {
        int outc[64];
        for (k = 0U; k < count; k++) {
            int r3;
            outc[k] = SIEVE_SCHED_OUT_ABORT;
            if (!alive[i * count + k]) {
                continue;
            }
            for (s = 0U; s < n; s++) {
                peer_msgs[s] = tx + s * r3_len + k * SIEVE_R3_MSG_BYTES;
                peer_lens[s] = SIEVE_R3_MSG_BYTES;
            }
            r3 = sieve_online_round3_recv(
                WAVE_ST(i, k), &keys[i], peer_msgs, peer_lens,
                sigs + (i * count + k) * (size_t)MLDSA_CRYPTO_BYTES);
            if (r3 == SIEVE_SIGN_ABORT) {
                res->any_abort = 1;
                continue;
            }
            outc[k] = (r3 == SIEVE_SIGN_ACCEPT) ? SIEVE_SCHED_OUT_ACCEPT
                                                : SIEVE_SCHED_OUT_REJECT;
            if (r3 == SIEVE_SIGN_ACCEPT && i == 0U) {
                res->accepted_mask |= (1ULL << k);
            }
        }
        /* Selection rule of the wave: the first attempt that did not
         * reject decides; an abort there ends the request without a
         * signature, also if a later attempt accepted. */
        winner[i] = sieve_sched_select(outc, count);
        if (winner[i] == SIEVE_SCHED_SEL_ABORT) {
            res->request_abort = 1;
        }
    }

    /* The wave has a winner only if every party selected the same attempt
     * and the same signature. */
    res->winner = (winner[0] >= 0) ? winner[0] : -1;
    for (i = 1U; i < n && res->winner >= 0; i++) {
        if (winner[i] != res->winner ||
            memcmp(sigs + (i * count + (size_t)winner[i]) *
                              (size_t)MLDSA_CRYPTO_BYTES,
                   sigs + (size_t)winner[0] * (size_t)MLDSA_CRYPTO_BYTES,
                   MLDSA_CRYPTO_BYTES) != 0) {
            res->winner = -1;
            res->any_abort = 1;
        }
    }
    if (res->winner >= 0) {
        memcpy(sig_out,
               sigs + (size_t)res->winner * (size_t)MLDSA_CRYPTO_BYTES,
               MLDSA_CRYPTO_BYTES);
    }
    rc = 0;

#undef WAVE_ST
#undef WAVE_BU

done:
    for (i = 0U; i < n * count; i++) {
        if (bundles[i].consumed != SIEVE_BUNDLE_UNCONSUMED) {
            sieve_presig_bundle_wipe(&bundles[i]);
        }
        sieve_online_state_wipe_attempt(&states[i]);
    }
    if (tx != NULL) {
        sieve_wipe(tx, n * r3_len);
    }
    free(alive);
    free(winner);
    free(sigs);
    free(tx);
    return rc;
}
