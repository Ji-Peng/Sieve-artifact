/*
 * Baseline implementation of the Quorus 2.0 four-round threshold ML-DSA
 * online signing protocol (ePrint 2026/3044, Section 5, Protocol 4 and
 * Procedures 1-3) with trusted-dealer preprocessing bundles.
 *
 * Parameterized at compile time by MLD_CONFIG_PARAMETER_SET in {44, 65,
 * 87}.
 */

#ifndef SIEVE_Q2_ONLINE_H
#define SIEVE_Q2_ONLINE_H

#include <stddef.h>
#include <stdint.h>

#include "protocol/protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Dimensions per signing attempt: W = 256*k, Z = 256*l, D = W + Z. */
#define Q2_W SIEVE_W
#define Q2_Z SIEVE_Z
#define Q2_D (Q2_W + Q2_Z)
#define Q2_DELTA SIEVE_DELTA

/* Five-block comparison partition (5, 5, 5, 4, 4) of 23-bit masks:
 *   - 23 bit shares + (3 * 26 + 2 * 11) = 100 block monomials = 123
 * shares.
 *   - Score polynomial degree d_5 = 23, threshold = 16. */
#define Q2_NUM_BLOCKS 5U
#define Q2_MASK_BITS 23U
#define Q2_BLOCK_MONOMIALS 100U
#define Q2_MONO_PER_MASK (Q2_MASK_BITS + Q2_BLOCK_MONOMIALS)
#define Q2_SCORE_DEG 23U
#define Q2_SCORE_THRESHOLD 16U

/* Round-1 tag layout matching Table 3 (768 bits = 96 bytes):
 * sid_tag (24 B) || ssid (8 B LE) || mu (64 B) = 96 B. */
#define Q2_SID_TAG_BYTES 24U
#define Q2_SSID_BYTES 8U
#define Q2_TAG_BYTES (Q2_SID_TAG_BYTES + Q2_SSID_BYTES + MLDSA_CRHBYTES)

/* Exact per-peer wire byte lengths per online round (Table 3):
 *   Round 1: 768-bit tag + W field elements (G = g^{w1})
 *   Round 2: D field elements (masked norm-check inputs)
 *   Round 3: 2*D field elements (two masked bounded scores per norm test)
 *   Round 4: Z field elements (degree-2t conditional release z +
 * sigma*rho) Total bits per peer per attempt = 92*D + 768 (exact byte
 * multiple). */
#define Q2_R1_G_BYTES (((23U * Q2_W) + 7U) / 8U)
#define Q2_R1_MSG_BYTES (Q2_TAG_BYTES + Q2_R1_G_BYTES)
#define Q2_R2_MSG_BYTES (((23U * Q2_D) + 7U) / 8U)
#define Q2_R3_MSG_BYTES (((23U * 2U * Q2_D) + 7U) / 8U)
#define Q2_R4_MSG_BYTES (((23U * Q2_Z) + 7U) / 8U)
#define Q2_TOTAL_PEER_BYTES \
    (Q2_R1_MSG_BYTES + Q2_R2_MSG_BYTES + Q2_R3_MSG_BYTES + Q2_R4_MSG_BYTES)

/* Total F_q share elements serialized in one party's attempt bundle:
 *   y (Z) + G (W) + mono (123*D) + pow1 (23*D) + pow2 (23*D)
 *   + rho (Z) + zero_2t (Z).
 * Note: w = A*y and r = sum_i 2^i r_i are reconstructed deterministically
 * by linear operations on y_share and the singleton bit shares. */
#define Q2_BUNDLE_WIRE_ELEMS                                       \
    (Q2_Z + Q2_W + (Q2_MONO_PER_MASK + 2U * Q2_SCORE_DEG) * Q2_D + \
     2U * Q2_Z)
#define Q2_BUNDLE_WIRE_BYTES (((23U * Q2_BUNDLE_WIRE_ELEMS) + 7U) / 8U)

/* Precomputed NTT representation of a party's s2 (error e) share.
 * Must be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    mld_polyveck s2hat_share;
} q2_key_ext_t;

/*
 * Per-party one-time Quorus 2.0 online correlation bundle for one attempt
 * (Definition 2 and Functionality 2):
 *   - y_share[Z], w_share[W], G_share[W] with w = A*y and G_v = g^{w1_v}.
 *   - Per norm-checked coefficient d in [0, D):
 *       r_share[d] = sum_{i=0..22} 2^i r_{d,i} mod q,
 *       mono_share[d * 123 .. (d + 1) * 123 - 1] storing the non-empty
 *       subset products of each block I_1..I_5 (31 + 31 + 31 + 15 + 15 =
 *       23 bits + 100 block monomials),
 *       pow1_share[d * 23 ..], pow2_share[d * 23 ..] storing degree-t
 * shares of (theta^1, ..., theta^23) for the two GTEC comparison
 * endpoints.
 *   - rho_share[Z] (degree-t release mask) and zero_2t_share[Z] (degree-2t
 *     zero sharing).
 */
typedef struct {
    int consumed;
    uint32_t y_share[Q2_Z];
    uint32_t w_share[Q2_W];
    uint32_t G_share[Q2_W];
    uint32_t r_share[Q2_D];
    uint32_t mono_share[Q2_D * Q2_MONO_PER_MASK];
    uint32_t mono_tiled[Q2_D * Q2_MONO_PER_MASK];
    uint32_t pow1_share[Q2_D * Q2_SCORE_DEG];
    uint32_t pow2_share[Q2_D * Q2_SCORE_DEG];
    /* Tiled coefficient shares of Q(V - theta), excluding its public lead.
     */
    uint32_t coeff1_share[Q2_D * Q2_SCORE_DEG];
    uint32_t coeff2_share[Q2_D * Q2_SCORE_DEG];
    uint32_t rho_share[Q2_Z];
    uint32_t zero_2t_share[Q2_Z];
} q2_attempt_bundle_t;

/*
 * Trusted-dealer context for generating Quorus 2.0 online attempt bundles.
 * Depends only on public matrix A (from pk) and quorum Shamir parameters.
 * Must be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    size_t n;
    size_t t;
    shamir_point_mode_t point_mode;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint64_t attempt_counter;
    uint8_t master_seed[32];

    mld_polymat mat;

    size_t ntt_n;
    int is_full_ntt;
    uint32_t alpha[SHAMIR_MAX_PARTIES];
    uint16_t ntt_bitrev[256];
    uint32_t ntt_fwd_tw_mont[256];
    uint32_t vdm[SHAMIR_MAX_PARTIES][SHAMIR_MAX_PARTIES];

    uint32_t *poly_ws;
    size_t poly_ws_elems;
    uint32_t *plain_mono;
    uint32_t *plain_pow;
} q2_dealer_t;

typedef enum {
    Q2_PHASE_INIT = 0,
    Q2_PHASE_R1_SENT = 1,
    Q2_PHASE_R1_DONE = 2,
    Q2_PHASE_R2_SENT = 3,
    Q2_PHASE_R2_DONE = 4,
    Q2_PHASE_R3_SENT = 5,
    Q2_PHASE_R3_DONE = 6,
    Q2_PHASE_R4_SENT = 7,
    Q2_PHASE_FINISHED = 8,
    Q2_PHASE_ABORTED = 9
} q2_online_phase_t;

/*
 * Per-party state machine for one Quorus 2.0 online signing attempt.
 * Must be 64-byte aligned when heap-allocated (use sieve_alloc_aligned).
 */
typedef struct {
    q2_online_phase_t phase;
    size_t n;

    uint8_t tag[Q2_TAG_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    uint8_t w1_encoded[MLDSA_K * MLDSA_POLYW1_PACKEDBYTES];
    uint8_t c_tilde[MLDSA_CTILDEBYTES];

    mld_polyveck w1;
    mld_poly c_poly;
    mld_poly chat;
    sparse_challenge_t sc;

    uint32_t z_share[Q2_Z];
    uint32_t xhat_share[Q2_D];
    uint8_t b3_pub[Q2_D];
    uint32_t l1_ep1_share[Q2_D];
    uint32_t l1_ep2_share[Q2_D];
    uint32_t u_score_share[2U * Q2_D];
    uint32_t sigma_share;
    uint32_t release_share[Q2_Z];

    uint32_t *recv_buf;
    const uint32_t *recv_ptrs[SHAMIR_MAX_PARTIES];
} q2_online_state_t;

/* Precompute public subgroup, multilinear block, and polynomial tables. */
void q2_init_tables(void);

/* Return the canonical subgroup generator g of multiplicative order delta.
 */
uint32_t q2_subgroup_generator(void);

/* Solve g^b == G (mod q) for b in [0, delta), or return -1 if G not in
 * <g>. */
int q2_discrete_log(uint32_t G_elem);

/*
 * Procedure 3 (LTBitsLocal): local block comparison on a b-bit block
 * (b in {4, 5}) given public block integer t_blk in [0, 2^b) and the
 * (2^b - 1) non-empty subset product shares r_blk_shares[0 .. 2^b - 2]
 * ordered by bitmask 1 .. 2^b - 1. Writes degree-t shares of
 * L = 1{t_blk < r_blk} and E = 1{t_blk == r_blk}.
 */
void q2_ltbits_local(size_t width, uint32_t t_blk,
                     const uint32_t *r_blk_shares, uint32_t *L_share_out,
                     uint32_t *E_share_out);

/*
 * Procedure 2 steps 1-2 (LTBits score preparation): evaluate all 5 blocks
 * of public 23-bit value T against the 123 bit/monomial shares mono_123,
 * writing [[L_1]] and the masked bounded score share [[S_5]] +
 * [[theta^1]].
 */
void q2_ltbits_prepare(uint32_t T_val,
                       const uint32_t mono_123[Q2_MONO_PER_MASK],
                       uint32_t theta1_share, uint32_t *l1_share_out,
                       uint32_t *u_score_share_out);

/*
 * Procedure 2 steps 4-5 (LTBits polynomial evaluation): given public
 * opened masked score u_open = (S_5 + theta) mod q, [[L_1]], and
 * power-tuple shares pow_shares[0..22] = ([[theta^1]], ..., [[theta^23]]),
 * return degree-t share of 1{T < r} = L_1 + Q_5(u_open - theta).
 */
uint32_t q2_ltbits_eval(uint32_t u_open, uint32_t l1_share,
                        const uint32_t pow_shares[Q2_SCORE_DEG]);

/* Evaluate public interpolation polynomial Q_5(s) mod q (test helper). */
uint32_t q2_eval_q5_plain(uint32_t s);

/* Precompute NTT of key->s2_share for online c * [[e]] evaluation. */
void q2_key_ext_init(q2_key_ext_t *ext, const sieve_party_key_t *key);

/* Initialize and release Quorus 2.0 trusted-dealer context. */
int q2_dealer_init(q2_dealer_t *dealer, const uint8_t *parties, size_t n,
                   size_t t, shamir_point_mode_t point_mode,
                   const uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
                   const uint8_t master_seed[32]);
void q2_dealer_free(q2_dealer_t *dealer);

/*
 * Generate one Quorus 2.0 attempt's online correlation bundles across all
 * n parties. When dbg_out != NULL, records plaintext (y, w, w1, w0) for
 * differential verification against sieve_dealer_check_rejection_plain.
 */
int q2_dealer_presign(q2_dealer_t *dealer, q2_attempt_bundle_t *bundles,
                      sieve_dealer_attempt_debug_t *dbg_out);

/* Pack and unpack one party's attempt bundle (recomputes w_share &
 * r_share). */
void q2_bundle_pack_wire(uint8_t out[Q2_BUNDLE_WIRE_BYTES],
                         const q2_attempt_bundle_t *bundle);
int q2_bundle_unpack_wire(q2_attempt_bundle_t *bundle,
                          const sieve_party_key_t *key,
                          const uint8_t in[Q2_BUNDLE_WIRE_BYTES]);

/* Per-party online state lifecycle. */
int q2_online_state_init(q2_online_state_t *state, size_t n);
void q2_online_state_free(q2_online_state_t *state);

/* Four-round Quorus 2.0 online signing state machine (Protocol 4). */
int q2_online_round1_send(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          q2_attempt_bundle_t *bundle,
                          const uint8_t sid[SIEVE_SID_BYTES],
                          uint64_t ssid, const uint8_t mu[MLDSA_CRHBYTES],
                          uint8_t msg_out[Q2_R1_MSG_BYTES]);

int q2_online_round1_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_key_ext_t *key_ext,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens);

int q2_online_round2_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R2_MSG_BYTES]);

int q2_online_round2_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens);

int q2_online_round3_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R3_MSG_BYTES]);

int q2_online_round3_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const q2_attempt_bundle_t *bundle,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens);

int q2_online_round4_send(q2_online_state_t *state,
                          uint8_t msg_out[Q2_R4_MSG_BYTES]);

int q2_online_round4_recv(q2_online_state_t *state,
                          const sieve_party_key_t *key,
                          const uint8_t *const *peer_msgs,
                          const size_t *peer_lens,
                          uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

/* Execute all 4 rounds of one signing attempt over sim_net_t. */
int q2_online_run_sim(sim_net_t *net, q2_online_state_t *states,
                      const sieve_party_key_t *keys,
                      const q2_key_ext_t *key_exts,
                      q2_attempt_bundle_t *bundles, size_t n,
                      const uint8_t sid[SIEVE_SID_BYTES], uint64_t ssid,
                      const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                      uint8_t *sigs_out);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_Q2_ONLINE_H */
