/*
 * Scheduling profiles for online signing.
 *
 * A signing request is served by waves of attempts. Wave w (0-based)
 * starts K_w fresh presignatures in parallel; they run through the online
 * rounds together. The attempts of a request are numbered in the agreed
 * order: wave 0 holds indices 0 .. K_0 - 1, wave 1 the next K_1 indices,
 * and so on. The signature of the request is the full success with the
 * lowest index, never the attempt that finishes first. A wave is started
 * only if every attempt of all earlier waves rejected; every attempt that
 * sent Round 1 is consumed, and presignatures of waves that are never
 * started stay in the pool.
 *
 * A profile lists the wave sizes K_0, ..., K_{m-1}; waves beyond the list
 * repeat the last entry. Named profiles:
 *   - balanced: K every wave (K = 9 / 11 / 8 for ML-DSA-44 / 65 / 87),
 *   - economy:  K_0 = 3 / 4 / 3, then K every wave,
 *   - tail:     12 / 14 / 11 every wave.
 */

#ifndef SIEVE_SCHED_H
#define SIEVE_SCHED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIEVE_SCHED_MAX_WAVES 16U
#define SIEVE_SCHED_MAX_K 64U
#define SIEVE_SCHED_NAME_LEN 64U
/* Default attempt budget of one request: (1 - p)^512 < 2^-146 for
 * p >= 0.18. */
#define SIEVE_SCHED_DEFAULT_MAX_ATTEMPTS 512U

/*
 * Built-in wave profile indices for the compiled parameter set.
 * Each index maps injectively to a fixed public wave profile:
 *   0: balanced (9 / 11 / 8)
 *   1: economy  (3,9 / 4,11 / 3,8)
 *   2: tail     (12 / 14 / 11)
 * 0xFF marks a custom profile (disallowed in agreed Mode A3).
 */
#define SIEVE_SCHED_PROF_BALANCED 0U
#define SIEVE_SCHED_PROF_ECONOMY 1U
#define SIEVE_SCHED_PROF_TAIL 2U
#define SIEVE_SCHED_NUM_BUILTIN_PROFILES 3U
#define SIEVE_SCHED_PROF_CUSTOM 0xFFU

/*
 * Fixed-width 256-bit (32-byte) agreed request identifier layout:
 *   bytes  0.. 7 ( 64 bits, little-endian): alloc_start (first pool pid)
 *   bytes  8..11 ( 32 bits, little-endian): max_attempts (M_cap)
 *   byte  12     (  8 bits):                profile_idx (table index)
 *   bytes 13..20 ( 64 bits, little-endian): t_start (agreed start T_0)
 *   bytes 21..31 ( 88 bits):                fresh request bits
 *
 * With a built-in profile_idx (< SIEVE_SCHED_NUM_BUILTIN_PROFILES), the
 * identifier determines the contiguous allocation map
 * p(a) = alloc_start + a (0 <= a < off_{w_last}), every wave width K_w and
 * the start time injectively, without relying on hash collision
 * resistance.
 */
#define SIEVE_REQ_ID_BYTES 32U
#define SIEVE_REQ_ID_FRESH_BYTES 11U

typedef struct {
    size_t num_waves;
    uint32_t k[SIEVE_SCHED_MAX_WAVES];
    char name[SIEVE_SCHED_NAME_LEN];
    /* Attempt budget M_cap of one request: waves are started only while
     * their first index is below it, so a request uses at most the waves
     * w < sieve_sched_max_waves(); then it fails without a signature. */
    uint64_t max_attempts;
} sieve_sched_profile_t;

/* Per-attempt outcome codes for sieve_sched_select. */
#define SIEVE_SCHED_OUT_REJECT 0
#define SIEVE_SCHED_OUT_ACCEPT 1
#define SIEVE_SCHED_OUT_ABORT (-1)
/* Results of sieve_sched_select besides an index. */
#define SIEVE_SCHED_SEL_NEXT (-2)
#define SIEVE_SCHED_SEL_ABORT (-1)

/*
 * Selection rule at the end of a wave of `count` attempts in index order:
 * let b be the first attempt whose outcome is not a rejection. Returns b
 * if it accepted (the request's signature), SIEVE_SCHED_SEL_ABORT if it
 * aborted (the request fails, even if a later attempt accepted), and
 * SIEVE_SCHED_SEL_NEXT if every attempt rejected (start the next wave).
 */
int sieve_sched_select(const int *outcomes, size_t count);

/* Leader-only release: wave status byte sent by the leader after Round 3
 * (0: every attempt rejected, continue; 1: signature, done; 0xFF:
 * abort). sieve_sched_status_decode maps 0 and 1 to themselves and every
 * other byte, including malformed values 2..254, to SIEVE_SCHED_ST_ABORT.
 */
#define SIEVE_SCHED_ST_CONT 0
#define SIEVE_SCHED_ST_DONE 1
#define SIEVE_SCHED_ST_ABORT (-1)
int sieve_sched_status_decode(uint8_t status);

/* Number of waves a request may start under the attempt budget: the
 * smallest W with sum_{v < W} K_v >= max_attempts. */
size_t sieve_sched_max_waves(const sieve_sched_profile_t *prof);

/* Probability that a request exhausts its budget, prod_{v < W} (1-p)^K_v
 * with W = sieve_sched_max_waves(). */
double sieve_sched_exhaust_prob(const sieve_sched_profile_t *prof,
                                double p);

/* Default balanced wave size of the compiled parameter set. */
uint32_t sieve_sched_default_k(void);

/*
 * Probability that one attempt yields a full FIPS 204 success (both norm
 * checks, the hint checks and verification) for the compiled parameter
 * set: 0.2327 / 0.1953 / 0.2580.
 */
double sieve_sched_default_accept_p(void);

/*
 * Build a named profile ("balanced", "economy", "tail"). `k_balanced` is
 * the wave size of the balanced profile and of the later waves of the
 * economy profile; 0 selects sieve_sched_default_k(). Returns 0 on
 * success, -1 for an unknown name.
 */
int sieve_sched_profile_named(sieve_sched_profile_t *prof,
                              const char *name, uint32_t k_balanced);

/*
 * Parse an explicit wave list "K0,K1,...,K{m-1}" (1 <= m <=
 * SIEVE_SCHED_MAX_WAVES, 1 <= K_w <= SIEVE_SCHED_MAX_K). Returns 0 on
 * success, -1 on a malformed list.
 */
int sieve_sched_profile_parse(sieve_sched_profile_t *prof,
                              const char *list);

/*
 * Look up `prof` in the built-in profile table for the compiled parameter
 * set. Writes the table index to `*idx_out` and returns 0 on match, or
 * returns -1 if `prof` is not a built-in profile.
 */
int sieve_sched_profile_index(const sieve_sched_profile_t *prof,
                              uint8_t *idx_out);

/*
 * Populate `prof` with the built-in profile at `idx`
 * (< SIEVE_SCHED_NUM_BUILTIN_PROFILES). Returns 0 on success, -1 if `idx`
 * is out of range.
 */
int sieve_sched_profile_by_index(sieve_sched_profile_t *prof, uint8_t idx);

/*
 * Encode the 32-byte agreed request identifier from its fixed-width
 * fields: 64-bit little-endian `alloc_start`, 32-bit little-endian
 * `max_attempts` (1 <= max_attempts < 2^32), 8-bit `profile_idx`, 64-bit
 * little-endian `t_start`, and 11-byte (88-bit) `fresh`. Returns 0 on success, -1 on invalid inputs.
 */
int sieve_sched_req_id_encode(
    uint8_t id_out[SIEVE_REQ_ID_BYTES], uint64_t alloc_start,
    uint32_t max_attempts, uint8_t profile_idx, uint64_t t_start,
    const uint8_t fresh[SIEVE_REQ_ID_FRESH_BYTES]);

/*
 * Decode the fixed-width fields from a 32-byte agreed request identifier.
 * Any output pointer may be NULL. If `prof_out` is non-NULL, decodes the
 * built-in profile at `profile_idx` (and sets `prof_out->max_attempts`)
 * and returns -1 if `profile_idx` is not in the built-in table.
 * Returns 0 on success, -1 on invalid inputs (including max_attempts ==
 * 0).
 */
int sieve_sched_req_id_decode(const uint8_t id[SIEVE_REQ_ID_BYTES],
                              uint64_t *alloc_start_out,
                              uint32_t *max_attempts_out,
                              uint8_t *profile_idx_out,
                              sieve_sched_profile_t *prof_out);

/* Wave size K_w of wave `w` (the last entry repeats). */
uint32_t sieve_sched_wave_size(const sieve_sched_profile_t *prof,
                               size_t w);

/* Largest wave size of the profile. */
uint32_t sieve_sched_max_wave_size(const sieve_sched_profile_t *prof);

/* Index of the first attempt of wave `w` (sum of K_v over v < w). */
uint64_t sieve_sched_first_index(const sieve_sched_profile_t *prof,
                                 size_t w);

/*
 * Closed forms for independent attempts with success probability p:
 * expected attempts consumed per signature, expected waves per
 * signature, and the probability that the signature is found within the
 * first `w` waves. With f_v = (1 - p)^{K_v} and the last entry K repeating
 * (f = (1 - p)^K),
 *   E[attempts] = sum_{w < m-1} K_w prod_{v < w} f_v
 *                 + prod_{v < m-1} f_v * K / (1 - f),
 *   E[waves]    = sum_{w < m-1} prod_{v < w} f_v
 *                 + prod_{v < m-1} f_v / (1 - f).
 */
double sieve_sched_expected_attempts(const sieve_sched_profile_t *prof,
                                     double p);
double sieve_sched_expected_waves(const sieve_sched_profile_t *prof,
                                  double p);
double sieve_sched_done_within(const sieve_sched_profile_t *prof, double p,
                               size_t w);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_SCHED_H */
