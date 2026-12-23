#ifndef SIEVE_NET_NOTICE_H
#define SIEVE_NET_NOTICE_H

#include <stddef.h>
#include <stdint.h>

#define SIEVE_NOTICE_BYTES 77U
#define SIEVE_NOTICE_ATTEMPT 0U
#define SIEVE_NOTICE_REQUEST 1U
#define SIEVE_NOTICE_BARE 2U
#define SIEVE_NOTICE_ROUND_TAG 65534U
/* Largest number of rounds of one attempt (Mode B5). */
#define SIEVE_NOTICE_MAX_ROUNDS 5U

/*
 * Content of an abort notice: the sender's own slots in one scope are
 * erased from `first_round` on. The sender is the authenticated peer of
 * the connection the notice arrives on; the notice names no other party.
 */
typedef struct {
    uint8_t scope;
    uint8_t context[32];
    uint8_t label[32];
    uint32_t wave;
    uint32_t index;
    uint8_t first_round;
} sieve_notice_t;

int sieve_notice_encode(uint8_t out[SIEVE_NOTICE_BYTES],
                        const sieve_notice_t *n, uint8_t last_round);
int sieve_notice_decode(sieve_notice_t *n, const uint8_t *buf, size_t len,
                        uint8_t last_round);

/*
 * Receiver's schedule of one request: for wave `wave`, the request-level
 * index of its first attempt, its number of attempts and the number of
 * rounds of each attempt. Returns 0, or -1 if the request has no such
 * wave.
 */
typedef int (*sieve_notice_sched_fn)(void *arg, uint32_t wave,
                                     uint32_t *first, uint32_t *count,
                                     uint8_t *rounds);

typedef struct {
    size_t peer;
    uint32_t wave;
    uint32_t index;
    uint8_t first_round;
} sieve_notice_entry_t;

/*
 * Receiver-owned notice registry, bound to one service context. A notice
 * is valid only if it matches the receiver's own state: its context, the
 * label of the request the receiver is serving, and a wave and attempt
 * index of the receiver's schedule with a first round inside the
 * attempt. Request notices must start at a wave >= 1, the first wave a
 * party can skip. Bare attempt scopes are not admitted, since the
 * registry serves scheduled requests only. Invalid notices are ignored:
 * they erase nothing and exonerate nobody.
 *
 * Coverage is queried only for slots that are still undecided, so a
 * recorded notice erases exactly the slots that were undecided when it
 * arrived, including slots of waves that start later.
 */
typedef struct {
    uint8_t context[32];
    size_t n;
    int active;
    uint8_t label[32];
    sieve_notice_sched_fn sched;
    void *sched_arg;
    /* Lowest wave covered by a request notice, per peer (UINT32_MAX:
     * none). */
    uint32_t req_from[256];
    /* First round of the recorded attempt notice of (peer, index), 0 if
     * none: a dense table of n * max_index bytes, so that lookups and
     * duplicate checks cost O(1) whatever a flooding peer sends. */
    uint32_t max_index;
    uint8_t *att_first;
    /* Recorded (peer, index) pairs, to clear the table per request. */
    sieve_notice_entry_t *entries;
    size_t num_entries;
    size_t cap_entries;
    uint64_t recorded;
    uint64_t ignored;
} sieve_notice_reg_t;

/* Attempt indices of a request are below `max_index`. Returns 0, or -1
 * on allocation failure. */
int sieve_notice_reg_init(sieve_notice_reg_t *reg, size_t n,
                          const uint8_t context[32], uint32_t max_index,
                          sieve_notice_sched_fn sched, void *sched_arg);
void sieve_notice_reg_free(sieve_notice_reg_t *reg);
/* Start serving the request labelled `label`; earlier records end. */
void sieve_notice_reg_begin(sieve_notice_reg_t *reg,
                            const uint8_t label[32]);
/* Stop serving the current request; later notices for it are ignored. */
void sieve_notice_reg_end(sieve_notice_reg_t *reg);
/* Validate and record a notice from `peer`. Returns 1 if recorded, 0 if
 * ignored, -1 on allocation failure. */
int sieve_notice_reg_receive(sieve_notice_reg_t *reg, size_t peer,
                             const uint8_t *buf, size_t len);
/* 1 if a recorded notice of `peer` covers attempt `index` of `wave` in
 * round `round` (rounds count from 1). */
int sieve_notice_reg_attempt_covered(const sieve_notice_reg_t *reg,
                                     size_t peer, uint32_t wave,
                                     uint32_t index, uint8_t round);
/* 1 if a recorded request notice of `peer` covers `wave`. */
int sieve_notice_reg_wave_covered(const sieve_notice_reg_t *reg,
                                  size_t peer, uint32_t wave);
#endif
