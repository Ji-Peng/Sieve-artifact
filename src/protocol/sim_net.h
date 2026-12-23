/*
 * In-process synchronous point-to-point network simulator for threshold
 * ML-DSA online signing rounds.
 *
 * Buffers messages per round between n parties, tracks bytes sent per
 * party and per peer in each round, and supports optional message
 * corruption (adding a field offset to a 23-bit packed share coordinate,
 * flipping a header byte, or dropping a message) for abort-detection
 * testing.
 */

#ifndef SIEVE_SIM_NET_H
#define SIEVE_SIM_NET_H

#include <stddef.h>
#include <stdint.h>

#include "shamir/shamir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIM_NET_NUM_ROUNDS 5U
#define SIM_NET_MAX_CORRUPT_RULES 128U

typedef enum {
    SIM_CORRUPT_NONE = 0,
    SIM_CORRUPT_ADD_SHARE = 1,
    SIM_CORRUPT_XOR_BYTE = 2,
    SIM_CORRUPT_DROP = 3,
    SIM_CORRUPT_RANDOM_SHARES = 4
} sim_corrupt_kind_t;

typedef struct {
    sim_corrupt_kind_t kind;
    size_t round;
    size_t sender_idx;
    /* Recipient index to corrupt, or -1 to corrupt messages to all peers.
     */
    int target_idx;
    /* Byte offset of the 23-bit packed F_q vector inside the round
     * message. */
    size_t payload_offset;
    /* Total F_q elements in the 23-bit packed payload. */
    size_t num_elems;
    /* Element index (for ADD_SHARE) or byte index (for XOR_BYTE). */
    size_t index;
    /* Non-zero F_q error added mod q (ADD_SHARE), XOR mask (XOR_BYTE), or
     * PRNG seed tag (RANDOM_SHARES). */
    uint32_t delta;
} sim_corrupt_rule_t;

typedef struct {
    size_t n;
    size_t round_cap[SIM_NET_NUM_ROUNDS];
    uint8_t *round_buf[SIM_NET_NUM_ROUNDS];
    size_t *round_len[SIM_NET_NUM_ROUNDS];
    uint8_t *round_present[SIM_NET_NUM_ROUNDS];
    uint64_t bytes_sent[SHAMIR_MAX_PARTIES][SIM_NET_NUM_ROUNDS];
    uint64_t bytes_per_peer[SHAMIR_MAX_PARTIES][SIM_NET_NUM_ROUNDS];
    size_t num_corrupt;
    sim_corrupt_rule_t corrupt_rules[SIM_NET_MAX_CORRUPT_RULES];
} sim_net_t;

/*
 * Allocate per-round message buffers for `n` parties with maximum message
 * capacities `cap_r1`, `cap_r2`, `cap_r3` bytes. Returns 0 on success, -1
 * on invalid arguments or allocation failure.
 */
int sim_net_init(sim_net_t *net, size_t n, size_t cap_r1, size_t cap_r2,
                 size_t cap_r3);

/*
 * Release all heap memory owned by `net`.
 */
void sim_net_free(sim_net_t *net);

/*
 * Clear all buffered messages, byte counters, and active corruption rules.
 */
void sim_net_reset(sim_net_t *net);

/*
 * Clear buffered messages and byte counters while preserving any
 * configured corruption rule, or clear only the corruption rule via
 * sim_net_clear_corrupt.
 */
void sim_net_clear_messages(sim_net_t *net);
void sim_net_clear_corrupt(sim_net_t *net);

/*
 * Configure an additive F_q share corruption in `round` (0, 1, or 2) on
 * messages sent by `sender_idx` to `target_idx` (-1 for all peers !=
 * sender). Adds `delta_fq` (mod q) to coordinate `elem_idx` of the
 * `num_elems`-element 23-bit packed vector starting at `payload_offset`.
 */
int sim_net_corrupt_share(sim_net_t *net, size_t round, size_t sender_idx,
                          int target_idx, size_t payload_offset,
                          size_t num_elems, size_t elem_idx,
                          uint32_t delta_fq);

/*
 * Configure a raw byte XOR corruption at `byte_idx` in `round` (0, 1, or
 * 2) on messages sent by `sender_idx` to `target_idx` (-1 for all peers).
 */
int sim_net_corrupt_byte(sim_net_t *net, size_t round, size_t sender_idx,
                         int target_idx, size_t byte_idx,
                         uint8_t xor_mask);

/*
 * Drop the message sent by `sender_idx` to `target_idx` (-1 for all peers)
 * in `round` (0, 1, or 2).
 */
int sim_net_corrupt_drop(sim_net_t *net, size_t round, size_t sender_idx,
                         int target_idx);

/*
 * Append a corruption rule to `net->corrupt_rules` (supports up to
 * SIM_NET_MAX_CORRUPT_RULES concurrent multi-party, multi-round, and
 * targeted-recipient fault rules). Returns 0 on success, -1 on invalid
 * rule or full rule table.
 */
int sim_net_add_corrupt(sim_net_t *net, const sim_corrupt_rule_t *rule);

/*
 * Ensure `round` has capacity of at least `min_cap` bytes per peer link,
 * reallocating and preserving buffered frames if needed.
 * Returns 0 on success, -1 on invalid arguments or allocation failure.
 */
int sim_net_ensure_cap(sim_net_t *net, size_t round, size_t min_cap);

/*
 * Send a point-to-point payload `msg[0..len-1]` from `sender_idx` to
 * `dst_idx` in `round` (0, 1, or 2). Loopback (`dst_idx == sender_idx`)
 * stores an uncorrupted copy without incrementing `bytes_sent`. Outgoing
 * peer copies apply any matching corruption rule and update byte counters.
 * Returns 0 on success, -1 on invalid arguments or allocation failure.
 */
int sim_net_send(sim_net_t *net, size_t round, size_t sender_idx,
                 size_t dst_idx, const uint8_t *msg, size_t len);

/*
 * Broadcast `msg[0..len-1]` from `sender_idx` in `round` (0, 1, or 2) to
 * all n - 1 peers (and store `sender_idx`'s own uncorrupted local copy at
 * slot [sender_idx -> sender_idx] without counting loopback bytes).
 * Applies any matching corruption rule to outgoing peer copies.
 * Returns 0 on success, -1 on invalid arguments.
 */
int sim_net_broadcast(sim_net_t *net, size_t round, size_t sender_idx,
                      const uint8_t *msg, size_t len);

/*
 * Retrieve a read-only pointer to the message delivered from `sender_idx`
 * to `receiver_idx` in `round` (0, 1, or 2). Writes its byte length into
 * `*len_out`. Returns NULL if no message was delivered.
 */
const uint8_t *sim_net_recv(const sim_net_t *net, size_t round,
                            size_t sender_idx, size_t receiver_idx,
                            size_t *len_out);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_SIM_NET_H */
