/*
 * Sieve threshold ML-DSA online signing protocol and trusted-dealer
 * presignature generator.
 *
 * Parameterized at compile time by MLD_CONFIG_PARAMETER_SET in {44, 65,
 * 87}.
 */

#ifndef SIEVE_PROTOCOL_H
#define SIEVE_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#include "fips202/fips202.h"
#include "fq/fq.h"
#include "gate/gate.h"
#include "pack/pack.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "poly_kl.h"
#include "polyvec.h"
#include "polyvec_lazy.h"
#include "protocol/sim_net.h"
#include "rounding.h"
#include "shamir/shamir.h"
#include "sign.h"
#include "sparse/sparse.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Compaction pool size L per parameter set (overflow probability <=
 * 2^-128). */
#if MLD_CONFIG_PARAMETER_SET == 44
#    define SIEVE_SLOTS 47U
#    define SIEVE_DELTA 44U
#    define SIEVE_W1_PACKED_LEN 256U
#elif MLD_CONFIG_PARAMETER_SET == 65
#    define SIEVE_SLOTS 49U
#    define SIEVE_DELTA 16U
#    define SIEVE_W1_PACKED_LEN 308U
#elif MLD_CONFIG_PARAMETER_SET == 87
#    define SIEVE_SLOTS 46U
#    define SIEVE_DELTA 16U
#    define SIEVE_W1_PACKED_LEN 410U
#else
#    error "MLD_CONFIG_PARAMETER_SET must be 44, 65, or 87"
#endif

#define SIEVE_W ((size_t)(MLDSA_K * MLDSA_N))
#define SIEVE_Z ((size_t)(MLDSA_L * MLDSA_N))
#define SIEVE_GATE_DEG ((size_t)(4 * MLDSA_BETA))
#define SIEVE_GATE_TABLE_LEN ((SIEVE_GATE_DEG + 1U) * (size_t)SIEVE_SLOTS)

/* Clear round-1 tag layout: sid (32 B) || pid (8 B LE) || mu (64 B) = 104
 * B. */
#define SIEVE_SID_BYTES 32U
#define SIEVE_PID_BYTES 8U
#define SIEVE_TAG_BYTES \
    (SIEVE_SID_BYTES + SIEVE_PID_BYTES + MLDSA_CRHBYTES)

/* Exact wire byte lengths per peer for abort mode and robust mode A3
 * (rounds 1, 2, and 3) and robust mode B5 (rounds 1 through 5). */
#define SIEVE_R1_W1_BYTES (((23U * SIEVE_W1_PACKED_LEN) + 7U) / 8U)
#define SIEVE_R1_MSG_BYTES (SIEVE_TAG_BYTES + SIEVE_R1_W1_BYTES)
#define SIEVE_R2_MSG_BYTES (((23U * SIEVE_SLOTS) + 7U) / 8U)
#define SIEVE_R3_MSG_BYTES (((23U * SIEVE_Z) + 7U) / 8U)

/*
 * Shared Round-1 wave header. All attempts of one wave carry the same
 * (sid, mu); the header carries them once, followed by the wave index, the
 * index of the first attempt of the wave in the agreed attempt order and
 * the number of attempts:
 *   sid (32 B) || mu (64 B) || wave (4 B LE) || first index (4 B LE) ||
 *   count (4 B LE) = 108 B.
 * Attempt k of the wave then sends only pid (8 B LE) and, in abort mode
 * and mode A3, its packed w1 share. The tag of attempt k is the tuple
 * (sid, pid, mu, wave, first index + k, count); the quorum is fixed by
 * the key record.
 */
#define SIEVE_WAVE_HDR_BYTES (SIEVE_SID_BYTES + MLDSA_CRHBYTES + 12U)
#define SIEVE_WAVE_R1_ATT_BYTES (SIEVE_PID_BYTES + SIEVE_R1_W1_BYTES)
#define SIEVE_WAVE_B5_R1_ATT_BYTES SIEVE_PID_BYTES

/*
 * Mode B5: every packet of rounds >= 2 ends with a digest of the passing
 * Round-1 tag, of 2 * lambda bits (32, 48, 64 bytes for ML-DSA-44, -65,
 * -87). Abort-mode and A3 sizes carry no digest.
 */
#if MLD_CONFIG_PARAMETER_SET == 44
#    define SIEVE_B5_DIGEST_BYTES 32U
#elif MLD_CONFIG_PARAMETER_SET == 65
#    define SIEVE_B5_DIGEST_BYTES 48U
#elif MLD_CONFIG_PARAMETER_SET == 87
#    define SIEVE_B5_DIGEST_BYTES 64U
#endif
#define SIEVE_B5_R1_MSG_BYTES SIEVE_TAG_BYTES
#define SIEVE_B5_R2_MSG_BYTES (SIEVE_R1_W1_BYTES + SIEVE_B5_DIGEST_BYTES)
#define SIEVE_B5_R3_MSG_BYTES (SIEVE_R2_MSG_BYTES + SIEVE_B5_DIGEST_BYTES)
#define SIEVE_B5_R4_MSG_BYTES (3U + SIEVE_B5_DIGEST_BYTES)
#define SIEVE_B5_R5_MSG_BYTES (SIEVE_R3_MSG_BYTES + SIEVE_B5_DIGEST_BYTES)

/* Online protocol execution mode. */
typedef enum {
    SIEVE_MODE_ABORT = 0,
    SIEVE_MODE_ROBUST_A3 = 1,
    SIEVE_MODE_ROBUST_B5 = 2
} sieve_online_mode_t;

/* Attempt outcome codes returned by the online signing state machine. */
#define SIEVE_SIGN_ACCEPT 1
#define SIEVE_SIGN_REJECT 0
#define SIEVE_SIGN_ABORT (-1)

/*
 * Local blame sets accumulated by one party during a robust signing
 * attempt:
 *   - `wrong`: peers whose present share differed from the decoded
 *     polynomial in at least one coordinate.
 *   - `omit`: peers whose round message was missing or malformed.
 *   - `diff`: peers whose present Round-1 tag differed from the local tag.
 *   - `any`: union `wrong U omit U diff` of all peers that deviated on the
 *     point-to-point channel to this party.
 * Masks are indexed by 0-based quorum slot `0 .. n-1`; party-ID arrays
 * list `key->parties[slot]` in ascending slot order.
 */
typedef struct {
    uint8_t wrong_mask[SHAMIR_MAX_PARTIES];
    uint8_t omit_mask[SHAMIR_MAX_PARTIES];
    uint8_t diff_mask[SHAMIR_MAX_PARTIES];
    uint8_t any_mask[SHAMIR_MAX_PARTIES];
    size_t num_wrong;
    uint8_t wrong_parties[SHAMIR_MAX_PARTIES];
    size_t num_omit;
    uint8_t omit_parties[SHAMIR_MAX_PARTIES];
    size_t num_diff;
    uint8_t diff_parties[SHAMIR_MAX_PARTIES];
    size_t num_any;
    uint8_t any_parties[SHAMIR_MAX_PARTIES];
} sieve_blame_t;

/*
 * Per-party long-term key record produced by key generation.
 * Must be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    size_t party_idx;
    uint8_t party_id;
    size_t n;
    size_t t;
    shamir_point_mode_t point_mode;
    uint8_t parties[SHAMIR_MAX_PARTIES];

    shamir_parity_t parity_t;
    shamir_parity_t parity_2t;

    uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t tr[MLDSA_TRBYTES];

    mld_polymat mat;
    mld_polyveck t1_shifted_hat;
    mld_sk_t0hat t0hat;

    uint32_t s1_share[SIEVE_Z];
    uint32_t s2_share[SIEVE_W];
    mld_polyvecl s1hat_share;
} sieve_party_key_t;

/* Lifecycle states of `sieve_presig_bundle_t::consumed`. */
#define SIEVE_BUNDLE_UNCONSUMED 0
#define SIEVE_BUNDLE_CONSUMED 1
#define SIEVE_BUNDLE_RESERVED 2

/*
 * Per-party one-time presignature bundle for a single signing attempt.
 *
 * Layout conventions:
 *   - G_share has shape [256][SIEVE_SLOTS] (row-major, slots contiguous).
 *   - H_share has shape [SIEVE_GATE_DEG + 1][SIEVE_SLOTS] (slots
 * contiguous).
 */
typedef struct {
    int consumed;
    int has_b5;
    size_t d_w1;
    uint32_t y_share[SIEVE_Z];
    uint32_t w1_share[SIEVE_W];
    uint32_t a_share[SIEVE_SLOTS];
    uint32_t G_share[MLDSA_N * SIEVE_SLOTS];
    uint32_t xi_share[SIEVE_SLOTS];
    uint32_t H_share[SIEVE_GATE_TABLE_LEN];
    uint32_t u_mask_share[SIEVE_Z];
    uint32_t zero_2t_share[SIEVE_Z];
    uint32_t theta_share;
    uint32_t theta_u_share[SIEVE_Z];
} sieve_presig_bundle_t;

/*
 * Trusted-dealer context holding the full secret key and Vandermonde
 * tables for generating party key records and presignature bundles. Must
 * be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    size_t n;
    size_t t;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint64_t attempt_counter;
    uint64_t total_discards;

    uint8_t master_seed[32];
    uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    uint8_t rho[MLDSA_SEEDBYTES];
    uint8_t tr[MLDSA_TRBYTES];

    mld_polymat mat;
    mld_polyvecl s1_plain;
    mld_polyveck s2_plain;
    mld_sk_s1hat s1hat;
    mld_sk_s2hat s2hat;
    mld_sk_t0hat t0hat;
    mld_polyveck t1_shifted_hat;

    /* Vandermonde powers: vdm[i][r] = (alpha[i])^r mod q for r <= 2*t.
     */
    shamir_point_mode_t point_mode;
    size_t ntt_n;
    int is_full_ntt;
    uint32_t alpha[SHAMIR_MAX_PARTIES];
    uint16_t ntt_bitrev[256];
    uint32_t ntt_fwd_tw_mont[256];
    uint32_t vdm[SHAMIR_MAX_PARTIES][SHAMIR_MAX_PARTIES];
} sieve_dealer_t;

/*
 * Optional test-only plaintext witness kept by the dealer to cross-check
 * the online rejection decision against plaintext FIPS 204.
 */
typedef struct {
    mld_yvec y;
    mld_polyveck w;
    mld_polyveck w1;
    mld_polyveck w0;
    size_t at_risk_count;
    uint64_t discards_before_accept;
} sieve_dealer_attempt_debug_t;

typedef enum {
    SIEVE_PHASE_INIT = 0,
    SIEVE_PHASE_R1_SENT = 1,
    SIEVE_PHASE_R1_DONE = 2,
    SIEVE_PHASE_R2_SENT = 3,
    SIEVE_PHASE_R2_DONE = 4,
    SIEVE_PHASE_R3_SENT = 5,
    SIEVE_PHASE_FINISHED = 6,
    SIEVE_PHASE_ABORTED = 7,
    SIEVE_PHASE_R3_DONE = 8,
    SIEVE_PHASE_R4_SENT = 9,
    SIEVE_PHASE_R4_DONE = 10,
    SIEVE_PHASE_R5_SENT = 11
} sieve_online_phase_t;

/*
 * Per-party state machine for one online signing attempt.
 * Must be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    sieve_online_phase_t phase;
    sieve_online_mode_t mode;
    size_t n;
    size_t d_w1;

    uint8_t tag[SIEVE_TAG_BYTES];
    uint8_t tag_digest[SIEVE_B5_DIGEST_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    /* Position in the agreed attempt order of the request (shared-header
     * Round 1 only; both zero for a stand-alone attempt). */
    uint32_t wave;
    uint32_t attempt_idx;
    uint8_t w1_encoded[MLDSA_K * MLDSA_POLYW1_PACKEDBYTES];
    uint8_t c_tilde[MLDSA_CTILDEBYTES];
    uint8_t rs_seed[32];
    uint8_t rs_prf_key[32];
    int rs_prf_ready;

    mld_polyveck w1;
    mld_poly c_poly;
    mld_poly chat;
    sparse_challenge_t sc;

    uint32_t u_slot_share[SIEVE_SLOTS];
    uint32_t c_fail_share;
    uint32_t d_open_share;
    uint32_t d_open;
    uint32_t z_share[SIEVE_Z];
    uint32_t release_share[SIEVE_Z];

    sieve_blame_t blame;
    /* Slots covered by a notice in this attempt. */
    uint8_t noticed_mask[SHAMIR_MAX_PARTIES];

    /* Preallocated scratch buffer of n * SIEVE_Z F_q elements for
     * openings. */
    uint32_t *recv_buf;
    const uint32_t *recv_ptrs[SHAMIR_MAX_PARTIES];
} sieve_online_state_t;

/* 64-byte aligned heap allocator matching mldsa-native alignment rules. */
void *sieve_alloc_aligned(size_t size);

/*
 * Compute external message representative mu = SHAKE256(tr || 0x00 ||
 * ctx_len
 * || ctx || msg, 64) following FIPS 204 Algorithm 2 and Algorithm 7.
 * Returns 0 on success, -1 if ctx_len > 255 or pointers are invalid.
 */
int sieve_compute_mu(uint8_t mu[MLDSA_CRHBYTES],
                     const uint8_t tr[MLDSA_TRBYTES], const uint8_t *msg,
                     size_t msg_len, const uint8_t *ctx, size_t ctx_len);

/*
 * Trusted-dealer key generation: derives an ML-DSA keypair from
 * `key_seed`, expands (A, s1, s2, t0, t1), Shamir-shares s1 and s2 over
 * F_q with degree `t` among `parties[0..n-1]` using randomness derived
 * from `share_seed`, and populates `party_keys[0..n-1]`. Requires 1 <= n
 * <= 255 and 2*t + 1 <= n. Returns 0 on success, -1 on error.
 */
/*
 * Trusted-dealer key generation with selectable Shamir evaluation-point
 * mapping (`SHAMIR_POINTS_SEQ` or `SHAMIR_POINTS_NTT`).
 */
int sieve_dealer_keygen_ex(sieve_dealer_t *dealer,
                           sieve_party_key_t *party_keys,
                           const uint8_t *parties, size_t n, size_t t,
                           const uint8_t key_seed[MLDSA_SEEDBYTES],
                           const uint8_t share_seed[32],
                           shamir_point_mode_t point_mode);

int sieve_dealer_keygen(sieve_dealer_t *dealer,
                        sieve_party_key_t *party_keys,
                        const uint8_t *parties, size_t n, size_t t,
                        const uint8_t key_seed[MLDSA_SEEDBYTES],
                        const uint8_t share_seed[32]);

void sieve_dealer_free(sieve_dealer_t *dealer);
void sieve_party_key_free(sieve_party_key_t *key);
void sieve_presig_bundle_wipe(sieve_presig_bundle_t *bundle);
/* Nonzero once `sieve_presig_bundle_wipe` has run on `bundle`. */
int sieve_presig_bundle_is_wiped(const sieve_presig_bundle_t *bundle);
void sieve_presig_bundles_free(sieve_presig_bundle_t *bundles,
                               size_t count);

/*
 * Generate one non-overflowed attempt's presignature bundles for all `n`
 * parties. `d_w1` must be `dealer->t` (default) or `2 * dealer->t`.
 * Any overflowed candidate (more than SIEVE_SLOTS at-risk coefficients) is
 * discarded and resampled, incrementing `dealer->total_discards`.
 * If `dbg_out` is non-NULL, writes the plaintext attempt witness for
 * tests. Returns 0 on success, -1 on invalid arguments or allocation
 * failure.
 */
int sieve_dealer_presign(sieve_dealer_t *dealer,
                         sieve_presig_bundle_t *bundles, size_t d_w1,
                         sieve_dealer_attempt_debug_t *dbg_out);

/*
 * Mode-aware trusted-dealer presignature bundle generator:
 *   - `SIEVE_MODE_ABORT`: requires `n >= 2*t + 1` and `d_w1` in `{t, 2*t}`
 *     (or `0` for default `t`); populates degree-2t zero mask shares.
 *   - `SIEVE_MODE_ROBUST_A3`: requires `n >= 4*t + 1` and `d_w1` in
 *     `{0, 2*t}`; shares `w1` at degree `2*t` and populates degree-2t zero
 *     mask shares.
 *   - `SIEVE_MODE_ROBUST_B5`: requires `n >= 3*t + 1` and `d_w1` in
 *     `{0, t}`; shares `w1` at degree `t` and populates degree-t shares of
 *     uniform `theta` and `theta * u_mask` (`has_b5 = 1`).
 */
int sieve_dealer_presign_mode(sieve_dealer_t *dealer,
                              sieve_presig_bundle_t *bundles,
                              sieve_online_mode_t mode, size_t d_w1,
                              sieve_dealer_attempt_debug_t *dbg_out);

/*
 * Test-only plaintext FIPS 204 rejection check on `(dbg->y, c_poly)` under
 * `dealer`'s secret key:
 *   - Writes 1 to `*secret_accept_out` iff ||y + c*s1||_inf < gamma1 -
 * beta and ||LowBits(w - c*s2)||_inf < gamma2 - beta (0 otherwise).
 *   - Writes 1 to `*full_accept_out` iff secret_accept holds AND
 *     ||c*t0||_inf < gamma2 and weight(MakeHint) <= omega (0 otherwise).
 */
void sieve_dealer_check_rejection_plain(
    const sieve_dealer_t *dealer, const sieve_dealer_attempt_debug_t *dbg,
    const mld_poly *c_poly, int *secret_accept_out, int *full_accept_out);

/* Per-party online state lifecycle. */
int sieve_online_state_init(sieve_online_state_t *state, size_t n);
/* Mark an authenticated peer's slots as erased from the current round on.
 */
int sieve_online_notice_peer(sieve_online_state_t *state, size_t peer);
void sieve_online_state_wipe_attempt(sieve_online_state_t *state);
void sieve_online_state_free(sieve_online_state_t *state);

/*
 * Round 1 send: consume `bundle`, form clear tag = (sid, pid, mu),
 * base-delta pack w1 shares, and write SIEVE_R1_MSG_BYTES bytes to
 * `msg_out`. Returns 0 on success, SIEVE_SIGN_ABORT if `bundle` was
 * already consumed or arguments are invalid.
 */
/*
 * Hint the presignature material that rounds 2 and 3 read (slot shares,
 * the gate table and the release masks) into the cache. Callers issue it
 * before blocking on the Round-1 exchange so the memory traffic overlaps
 * the network wait. No effect on any output. Off unless
 * SIEVE_PRESIG_PREFETCH=1 (no measured gain).
 */
void sieve_presig_prefetch(const sieve_presig_bundle_t *bundle);

int sieve_online_round1_send(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             sieve_presig_bundle_t *bundle,
                             const uint8_t sid[SIEVE_SID_BYTES],
                             uint64_t pid,
                             const uint8_t mu[MLDSA_CRHBYTES],
                             uint8_t msg_out[SIEVE_R1_MSG_BYTES]);

/*
 * Round 1 receive: verify that all `n` received messages have length
 * SIEVE_R1_MSG_BYTES and matching tags, reconstruct packed w1 with degree
 * `state->d_w1` consistency checking, unpack w1, encode w1Encode(w1), and
 * derive c_tilde = H(mu || w1Encode(w1)) and c = SampleInBall(c_tilde).
 * Returns 0 on success, SIEVE_SIGN_ABORT on any mismatch or check failure.
 */
int sieve_online_round1_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens);

/*
 * Round 2 send: compute slot opening shares u_j = a_j + <c, g_j> + xi_j
 * using sparse inner products and serialize into SIEVE_R2_MSG_BYTES bytes.
 * Returns 0 on success, SIEVE_SIGN_ABORT on invalid state.
 */
int sieve_online_round2_send(sieve_online_state_t *state,
                             const sieve_presig_bundle_t *bundle,
                             uint8_t msg_out[SIEVE_R2_MSG_BYTES]);

/*
 * Round 2 receive: reconstruct u_j (j = 0..L-1) with degree-t consistency
 * checking, evaluate fail_j = H_j(u_j) via slot-parallel Horner,
 * accumulate C = sum_j fail_j, compute z = y + c * s1 via NTT, and form
 * the degree-2t release share z + C * u_mask + zero_2t. Returns 0 on
 * success, SIEVE_SIGN_ABORT on any check failure.
 */
int sieve_online_round2_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const sieve_presig_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens);

/*
 * Round 3 send: 23-bit serialize the degree-2t release share into
 * SIEVE_R3_MSG_BYTES bytes. Returns 0 on success, SIEVE_SIGN_ABORT on
 * error.
 */
int sieve_online_round3_send(sieve_online_state_t *state,
                             uint8_t msg_out[SIEVE_R3_MSG_BYTES]);

/*
 * Round 3 receive and public post-processing: reconstruct z' from all `n`
 * shares by degree-2t interpolation (checked when n > 2*t + 1), run FIPS
 * 204 norm and hint checks, assemble (c_tilde, z', h), and verify the
 * resulting signature with mld_sign_verify_extmu. Returns
 * SIEVE_SIGN_ACCEPT (1), SIEVE_SIGN_REJECT (0), or SIEVE_SIGN_ABORT (-1).
 */
int sieve_online_round3_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens,
                             uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

/*
 * Execute all 3 rounds of one signing attempt across `n` parties over
 * `net`. Stores each party's outcome in `outcomes[0..n-1]` and each
 * accepting party's signature in `sigs_out[i * MLDSA_CRYPTO_BYTES]`.
 * Returns SIEVE_SIGN_ACCEPT if all parties accept, SIEVE_SIGN_REJECT if
 * all parties reject, or SIEVE_SIGN_ABORT if any party aborts or
 * disagrees.
 */
int sieve_online_run_sim(sim_net_t *net, sieve_online_state_t *states,
                         const sieve_party_key_t *keys,
                         sieve_presig_bundle_t *bundles, size_t n,
                         const uint8_t sid[SIEVE_SID_BYTES], uint64_t pid,
                         const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                         uint8_t *sigs_out);

/* -------------------------------------------------------------------------
 */
/* Robust Mode A3 (n >= 4*t + 1, 3 rounds, degree-2t w1 and release) */
/* -------------------------------------------------------------------------
 */

int sieve_online_a3_round1_send(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                sieve_presig_bundle_t *bundle,
                                const uint8_t sid[SIEVE_SID_BYTES],
                                uint64_t pid,
                                const uint8_t mu[MLDSA_CRHBYTES],
                                uint8_t msg_out[SIEVE_R1_MSG_BYTES]);

int sieve_online_a3_round1_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_a3_round2_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_R2_MSG_BYTES]);

int sieve_online_a3_round2_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const sieve_presig_bundle_t *bundle,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_a3_round3_send(sieve_online_state_t *state,
                                uint8_t msg_out[SIEVE_R3_MSG_BYTES]);

int sieve_online_a3_round3_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens,
                                uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

/*
 * Execute all 3 rounds of robust Mode A3 over `net`.
 * If `honest_mask != NULL`, slots with `honest_mask[i] == 0` do not run
 * the honest state machine (allowing completely silent or custom-injected
 * corrupt parties) and output agreement is checked across honest parties.
 * Copies each honest party's accumulated blame sets to `blames_out[i]`
 * when `blames_out != NULL`.
 */
int sieve_online_a3_run_sim(sim_net_t *net, sieve_online_state_t *states,
                            const sieve_party_key_t *keys,
                            sieve_presig_bundle_t *bundles, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            const uint8_t *honest_mask, int *outcomes,
                            uint8_t *sigs_out, sieve_blame_t *blames_out);

/* -------------------------------------------------------------------------
 */
/* Robust Mode B5 (n >= 3*t + 1, 5 rounds, degree-t openings + d = C-theta)
 */
/* -------------------------------------------------------------------------
 */

int sieve_online_b5_round1_send(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                sieve_presig_bundle_t *bundle,
                                const uint8_t sid[SIEVE_SID_BYTES],
                                uint64_t pid,
                                const uint8_t mu[MLDSA_CRHBYTES],
                                uint8_t msg_out[SIEVE_B5_R1_MSG_BYTES]);

int sieve_online_b5_round1_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_b5_round2_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R2_MSG_BYTES]);

int sieve_online_b5_round2_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_b5_round3_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R3_MSG_BYTES]);

int sieve_online_b5_round3_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const sieve_presig_bundle_t *bundle,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_b5_round4_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R4_MSG_BYTES]);

int sieve_online_b5_round4_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens);

int sieve_online_b5_round5_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R5_MSG_BYTES]);

int sieve_online_b5_round5_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens,
                                uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

/*
 * Execute all 5 rounds of robust Mode B5 over `net`.
 * Semantics of `honest_mask`, `outcomes`, `sigs_out`, and `blames_out`
 * match `sieve_online_a3_run_sim`.
 */
int sieve_online_b5_run_sim(sim_net_t *net, sieve_online_state_t *states,
                            const sieve_party_key_t *keys,
                            sieve_presig_bundle_t *bundles, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            const uint8_t *honest_mask, int *outcomes,
                            uint8_t *sigs_out, sieve_blame_t *blames_out);

/* -------------------------------------------------------------------------
 */
/* Waves of attempts with a shared Round-1 header */
/* -------------------------------------------------------------------------
 */

/* Wave descriptor shared by all attempts of one wave. */
typedef struct {
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    uint32_t wave;
    uint32_t first_idx;
} sieve_wave_hdr_t;

/* Per-peer Round-1 message length of a wave of `count` attempts. */
size_t sieve_wave_r1_bytes(sieve_online_mode_t mode, size_t count);

/*
 * Round 1 send for a wave of `count` attempts (abort mode, A3 or B5):
 * consumes `bundles[0 .. count-1]` before writing anything, forms the tag
 * (sid, pid_k, mu, wave, first_idx + k) of every attempt in `states[k]`,
 * and writes the shared header followed by (pid_k, share_k) for k = 0 ..
 * count-1 into `msg_out` (sieve_wave_r1_bytes(mode, count) bytes).
 * Returns 0 on success, SIEVE_SIGN_ABORT on invalid arguments or if any
 * bundle is consumed or of the wrong mode (bundles before the failing one
 * stay consumed).
 */
int sieve_wave_round1_send(sieve_online_mode_t mode,
                           sieve_online_state_t *states,
                           const sieve_party_key_t *key,
                           sieve_presig_bundle_t *bundles, size_t count,
                           const sieve_wave_hdr_t *hdr,
                           const uint64_t *pids, uint8_t *msg_out);

/*
 * Round 1 receive for a wave: a peer message of the wrong length is
 * malformed for every attempt; otherwise the tag of attempt k from that
 * peer equals the local tag exactly when the header (sid, mu, wave, first
 * index, count) and pid_k equal the local ones. Each attempt then runs the
 * Round-1 check of its mode on the share of every peer. Writes the
 * per-attempt result (0 or SIEVE_SIGN_ABORT) to `rc_out[k]` when non-NULL.
 * Returns 0 if every attempt passed, SIEVE_SIGN_ABORT otherwise.
 */
int sieve_wave_round1_recv(sieve_online_mode_t mode,
                           sieve_online_state_t *states,
                           const sieve_party_key_t *key, size_t count,
                           const uint8_t *const *peer_msgs,
                           const size_t *peer_lens, int *rc_out);

/* Outcome of one wave in the in-process abort-mode simulator. */
typedef struct {
    /* Index k selected by every party by sieve_sched_select (the first
     * attempt that did not reject, if it accepted), or -1 if every
     * attempt rejected, some party's first non-rejection was an abort, or
     * the parties disagree. */
    int winner;
    /* Some party's first non-rejection was an abort (request fails). */
    int request_abort;
    /* Bit k set if attempt k was accepted by party 0. */
    uint64_t accepted_mask;
    int any_abort;
    /* Bytes sent by party 0 to all peers in each round. */
    uint64_t r1_bytes;
    uint64_t r2_bytes;
    uint64_t r3_bytes;
} sieve_wave_result_t;

/*
 * Run one abort-mode wave of `count` attempts in process for all `n`
 * parties with all-to-all rounds. `states` and `bundles` are indexed
 * [party * count + k]. `shared_header` selects the shared Round-1 header
 * (1) or one full tag per attempt (0, the stand-alone format). Every party
 * selects the accepted attempt with the lowest index; `sig_out` receives
 * party 0's signature of the winner. Returns 0 if the wave ran (with or
 * without a winner), SIEVE_SIGN_ABORT on argument or allocation errors.
 */
int sieve_wave_run_sim(sieve_online_state_t *states,
                       const sieve_party_key_t *keys,
                       sieve_presig_bundle_t *bundles, size_t n,
                       size_t count, const sieve_wave_hdr_t *hdr,
                       const uint64_t *pids, int shared_header,
                       sieve_wave_result_t *res,
                       uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_PROTOCOL_H */
