/*
 * Baseline implementation of the Quorus 2.0 three-round virtual-lookup
 * threshold ML-DSA online signing variant (ePrint 2026/3044, Appendix J,
 * Procedure 27 and Protocol 28) with trusted-dealer preprocessing bundles.
 *
 * Parameterized at compile time by MLD_CONFIG_PARAMETER_SET in {44, 65,
 * 87}.
 */

#ifndef SIEVE_Q2LUT_ONLINE_H
#define SIEVE_Q2LUT_ONLINE_H

#include <stddef.h>
#include <stdint.h>

#include "baselines/quorus2/q2_online.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Virtual lookup table cell count per norm test (Appendix J, eq. (56)):
 * nu is the smallest power of two dividing q - 1 = 2^13 * 1023 that
 * exceeds 4 * beta + 1 (313, 785, and 481 for ML-DSA-44, -65, and -87).
 * Each table holds nu residue cells (0 .. nu - 1) plus one wrap-around
 * cell at index Q2LUT_STAR_IDX = nu for residue q - 1.
 */
#if MLD_CONFIG_PARAMETER_SET == 65
#    define Q2LUT_NU 1024U
#else
#    define Q2LUT_NU 512U
#endif

#define Q2LUT_STAR_IDX Q2LUT_NU
#define Q2LUT_CELLS (Q2LUT_NU + 1U)
#define Q2LUT_WINDOW_LEN (2U * (uint32_t)MLDSA_BETA + 1U)

/*
 * Exact per-peer wire byte lengths per online round (Protocol 28 and
 * Section J.3):
 *   Round 1: 768-bit tag + W field elements (G = g^{w1})
 *   Round 2: D field elements (masked lookup indices J_1, ..., J_D)
 *   Round 3: Z field elements (degree-2t conditional release z +
 * sigma*rho) Total bits per peer per attempt = 46 * D + 768 (exact byte
 * multiple).
 */
#define Q2LUT_R1_MSG_BYTES Q2_R1_MSG_BYTES
#define Q2LUT_R2_MSG_BYTES Q2_R2_MSG_BYTES
#define Q2LUT_R3_MSG_BYTES Q2_R4_MSG_BYTES
#define Q2LUT_TOTAL_PEER_BYTES \
    (Q2LUT_R1_MSG_BYTES + Q2LUT_R2_MSG_BYTES + Q2LUT_R3_MSG_BYTES)

/*
 * Total F_q share elements serialized in one party's attempt bundle:
 *   y (Z) + G (W) + rtilde (D) + phi_w (W) + chi (D * (nu + 1))
 *   + rho (Z) + zero_2t (Z).
 */
#define Q2LUT_BUNDLE_WIRE_ELEMS \
    (Q2_Z + Q2_W + Q2_D + Q2_W + (size_t)Q2_D * Q2LUT_CELLS + 2U * Q2_Z)
#define Q2LUT_BUNDLE_WIRE_BYTES \
    (((23U * Q2LUT_BUNDLE_WIRE_ELEMS) + 7U) / 8U)

/*
 * Per-party one-time Quorus 2.0 virtual-lookup bundle for one attempt
 * (Appendix J.1, eqs. (57)-(58)):
 *   - y_share[Z], G_share[W] with G_v = g^{w1_v}.
 *   - rtilde_share[0 .. Z - 1]: degree-t shares of r_j + sh(y_j) mod q
 *     for bound B_z = gamma1 - beta.
 *   - rtilde_share[Z .. D - 1]: degree-t shares of preliminary masks
 *     r_{Z+j} + sh(w0_j) + 2*gamma2*w1_j*phi_j mod q for bound
 *     B_w = gamma2 - beta.
 *   - phi_w_share[0 .. W - 1]: degree-t shares of edge flags phi_j of
 *     w0_j for bound B_w.
 *   - chi_share[d * (nu + 1) .. (d + 1) * (nu + 1) - 1]: degree-t shares
 *     of the one-hot cells (chi_0, ..., chi_{nu-1}, chi_star) at
 * addr(r_d).
 *   - rho_share[Z] (degree-t release mask) and zero_2t_share[Z] (degree-2t
 *     zero sharing).
 */
typedef struct {
    int consumed;
    uint32_t y_share[Q2_Z];
    uint32_t G_share[Q2_W];
    uint32_t rtilde_share[Q2_D];
    uint32_t phi_w_share[Q2_W];
    uint32_t chi_share[(size_t)Q2_D * Q2LUT_CELLS];
    uint32_t rho_share[Q2_Z];
    uint32_t zero_2t_share[Q2_Z];
} q2lut_attempt_bundle_t;

/*
 * Trusted-dealer context for generating Quorus 2.0 virtual-lookup attempt
 * bundles. Must be 64-byte aligned when heap-allocated
 * (use sieve_alloc_aligned).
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
    uint32_t *plain_chi;
} q2lut_dealer_t;

typedef enum {
    Q2LUT_PHASE_INIT = 0,
    Q2LUT_PHASE_R1_SENT = 1,
    Q2LUT_PHASE_R1_DONE = 2,
    Q2LUT_PHASE_R2_SENT = 3,
    Q2LUT_PHASE_R2_DONE = 4,
    Q2LUT_PHASE_R3_SENT = 5,
    Q2LUT_PHASE_FINISHED = 6,
    Q2LUT_PHASE_ABORTED = 7
} q2lut_online_phase_t;

/*
 * Per-party state machine for one Quorus 2.0 virtual-lookup online signing
 * attempt (Protocol 28). Must be 64-byte aligned when heap-allocated
 * (use sieve_alloc_aligned).
 */
typedef struct {
    q2lut_online_phase_t phase;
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
    uint32_t j_idx_share[Q2_D];
    uint32_t sigma_share;
    uint32_t release_share[Q2_Z];

    uint32_t *recv_buf;
    const uint32_t *recv_ptrs[SHAMIR_MAX_PARTIES];
} q2lut_online_state_t;

/*
 * Equation (52): edge flags phi_plus = 1{x >= b_bar - beta},
 * phi_minus = 1{x <= -(b_bar - beta)}, and phi = phi_plus + phi_minus.
 */
void q2lut_edge_flags(int32_t x, int32_t b_bar, uint32_t *phi_plus_out,
                      uint32_t *phi_minus_out, uint32_t *phi_out);

/*
 * Equation (53): signed shift sh(x) for base value x and norm bound b_bar.
 */
int32_t q2lut_shift(int32_t x, int32_t b_bar);

/*
 * Equation (56): cell address addr(j_res) in {0, ..., nu - 1, STAR} for a
 * canonical residue j_res in [0, q).
 */
size_t q2lut_addr(uint32_t j_res);

/*
 * Equation (56): write the one-hot cell vector chi_0..chi_{nu-1}, chi_star
 * of starting point r_val in [0, q).
 */
void q2lut_build_cells_plain(uint32_t chi_out[Q2LUT_CELLS],
                             uint32_t r_val);

/*
 * Procedure 27 step 3 / Lemma 58: evaluate the cyclic window sum
 * sum_{k=0..2*beta} chi_{addr((j_open - k) mod q)} mod q over canonical
 * cell shares (or plaintext cells) chi_cells[0 .. nu].
 */
uint32_t q2lut_eval_window(uint32_t j_open,
                           const uint32_t chi_cells[Q2LUT_CELLS]);

/* Initialize and release Quorus 2.0 virtual-lookup trusted-dealer context.
 */
int q2lut_dealer_init(q2lut_dealer_t *dealer, const uint8_t *parties,
                      size_t n, size_t t, shamir_point_mode_t point_mode,
                      const uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
                      const uint8_t master_seed[32]);
void q2lut_dealer_free(q2lut_dealer_t *dealer);

/*
 * Generate one attempt's virtual-lookup bundles across all n parties.
 * When dbg_out != NULL, records plaintext (y, w, w1, w0) for differential
 * verification against sieve_dealer_check_rejection_plain.
 */
int q2lut_dealer_presign(q2lut_dealer_t *dealer,
                         q2lut_attempt_bundle_t *bundles,
                         sieve_dealer_attempt_debug_t *dbg_out);

/* Pack and unpack one party's virtual-lookup attempt bundle (23-bit F_q).
 */
void q2lut_bundle_pack_wire(uint8_t out[Q2LUT_BUNDLE_WIRE_BYTES],
                            const q2lut_attempt_bundle_t *bundle);
int q2lut_bundle_unpack_wire(q2lut_attempt_bundle_t *bundle,
                             const sieve_party_key_t *key,
                             const uint8_t in[Q2LUT_BUNDLE_WIRE_BYTES]);

/* Per-party online state lifecycle. */
int q2lut_online_state_init(q2lut_online_state_t *state, size_t n);
void q2lut_online_state_free(q2lut_online_state_t *state);

/* Three-round Quorus 2.0 virtual-lookup online state machine (Protocol
 * 28). */
int q2lut_online_round1_send(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             q2lut_attempt_bundle_t *bundle,
                             const uint8_t sid[SIEVE_SID_BYTES],
                             uint64_t ssid,
                             const uint8_t mu[MLDSA_CRHBYTES],
                             uint8_t msg_out[Q2LUT_R1_MSG_BYTES]);

int q2lut_online_round1_recv(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             const q2_key_ext_t *key_ext,
                             const q2lut_attempt_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens);

int q2lut_online_round2_send(q2lut_online_state_t *state,
                             uint8_t msg_out[Q2LUT_R2_MSG_BYTES]);

int q2lut_online_round2_recv(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             const q2lut_attempt_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens);

int q2lut_online_round3_send(q2lut_online_state_t *state,
                             uint8_t msg_out[Q2LUT_R3_MSG_BYTES]);

int q2lut_online_round3_recv(q2lut_online_state_t *state,
                             const sieve_party_key_t *key,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens,
                             uint8_t sig_out[MLDSA_CRYPTO_BYTES]);

/* Execute all 3 rounds of one signing attempt over sim_net_t. */
int q2lut_online_run_sim(sim_net_t *net, q2lut_online_state_t *states,
                         const sieve_party_key_t *keys,
                         const q2_key_ext_t *key_exts,
                         q2lut_attempt_bundle_t *bundles, size_t n,
                         const uint8_t sid[SIEVE_SID_BYTES], uint64_t ssid,
                         const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                         uint8_t *sigs_out);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_Q2LUT_ONLINE_H */
