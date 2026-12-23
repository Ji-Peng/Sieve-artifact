/*
 * Distributed presignature generation for threshold ML-DSA over F_q
 * (q = 8380417 = 2^23 - 2^13 + 1) with batched extension-field
 * verification over F_{q^4} = F_q[X] / (X^4 - 5).
 *
 * Generates batches of B one-time presignature bundles matching the exact
 * share layout consumed by `src/protocol/online.c`, supporting any quorum
 * size n >= 2*t + 1 (t >= 1, n <= 255) and any static corruption count
 * t_corrupt <= t, in 29 rounds (direct openings) or 34 rounds (two-round
 * block-compressed openings and coordinator-assisted scalar openings).
 */

#ifndef SIEVE_PREP_H
#define SIEVE_PREP_H

#include <stddef.h>
#include <stdint.h>

#include "mpc/mpc.h"
#include "protocol/protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

#if MLD_CONFIG_PARAMETER_SET == 44
#    define SIEVE_PREP_DEFAULT_B 9U
#    define SIEVE_PREP_POOL_U 160U
#    define SIEVE_PREP_BY 18U
#elif MLD_CONFIG_PARAMETER_SET == 65
#    define SIEVE_PREP_DEFAULT_B 11U
#    define SIEVE_PREP_POOL_U 224U
#    define SIEVE_PREP_BY 20U
#elif MLD_CONFIG_PARAMETER_SET == 87
#    define SIEVE_PREP_DEFAULT_B 8U
#    define SIEVE_PREP_POOL_U 288U
#    define SIEVE_PREP_BY 20U
#else
#    error "MLD_CONFIG_PARAMETER_SET must be 44, 65, or 87"
#endif

#define SIEVE_PREP_D (SIEVE_Z + SIEVE_W)

#define SIEVE_PREP_OK 0
#define SIEVE_PREP_ABORT (-1)

typedef enum {
    SIEVE_PREP_OPEN_AUTO = 0,
    SIEVE_PREP_OPEN_DIRECT = 1,
    SIEVE_PREP_OPEN_BATCHED = 2
} sieve_prep_open_mode_t;

/*
 * Optional test-only fault-injection descriptor for verifying that
 * additive multiplication errors in either verified batch cause an
 * unconditional batch abort before any bundle is output.
 */
typedef enum {
    SIEVE_PREP_FAULT_NONE = 0,
    SIEVE_PREP_FAULT_BATCH1_GATE = 1,
    SIEVE_PREP_FAULT_COMPACT_SCALAR = 2,
    SIEVE_PREP_FAULT_DEAL_DEGREE = 3
} sieve_prep_fault_kind_t;

typedef struct {
    sieve_prep_fault_kind_t kind;
    size_t target_party;
    size_t gate_index;
    uint32_t delta;
} sieve_prep_fault_t;

/*
 * Compute the minimal candidate pool size N >= needed such that
 * Pr[Binomial(N, p_accept) < needed] <= 2^{-tail_u}.
 */
size_t sieve_prep_pool_size(size_t needed, double p_accept,
                            uint32_t tail_u);

/*
 * Test whether `v` in [0, q) is a square in F_q and compute its canonical
 * square root in [0, (q - 1) / 2]. Sets `*is_square_out = 1` and returns
 * the canonical root if `v` is a quadratic residue (or 0), else sets
 * `*is_square_out = 0` and returns 0.
 */
uint32_t sieve_prep_sqrt_canon(uint32_t v, int *is_square_out);

/*
 * Canonical 256-point negacyclic NTT and inverse NTT over R_q =
 * F_q[X] / (X^256 + 1) with inputs and outputs in [0, q), satisfying
 * invntt256(ntt256(a) .* ntt256(b)) == a * b mod (X^256 + 1, q) under
 * standard F_q multiplication.
 */
void sieve_prep_ntt256(uint32_t out[MLDSA_N], const uint32_t in[MLDSA_N]);
void sieve_prep_invntt256(uint32_t out[MLDSA_N],
                          const uint32_t in[MLDSA_N]);

/*
 * Step 1 validation entry point (in-process simulator):
 * Generates random bits by squaring across `n` parties, rejects zero-root
 * groups, forms uniform masks `y` on [-gamma1 + 1, gamma1]^Z, and computes
 * `[w] = A * [y]` locally via NTT for `batch_B` attempts, verifying the
 * multiplication batch before outputting shares.
 * `y_shares_out` has shape `[n][batch_B * SIEVE_Z]` and `w_shares_out` has
 * shape `[n][batch_B * SIEVE_W]`.
 */
int sieve_prep_step1_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, uint32_t *y_shares_out,
                         uint32_t *w_shares_out);

/*
 * Step 2 validation entry point (in-process simulator):
 * Generates random bits, full-range commitment masks with 100 block
 * monomials and group factors F = g^{-r}, F' = F*rho, degree-23 and
 * degree-(delta - 1) power tuples, runs LTBits wrap-bit comparisons, and
 * computes shares of G = g^{w1}, [w1], [w0], and base-delta packed [w1]
 * across `batch_B` attempts.
 */
int sieve_prep_step2_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, size_t d_w1,
                         uint32_t *y_shares_out, uint32_t *w_shares_out,
                         uint32_t *g_shares_out, uint32_t *w1_shares_out,
                         uint32_t *w0_shares_out,
                         uint32_t *w1_packed_shares_out);

/*
 * Step 3 validation entry point (in-process simulator):
 * Evaluates depth-5 Sklansky prefix comparison circuits on nonce bits and
 * two threshold comparisons per commitment coefficient reusing the
 * commitment mask, producing shares of at-risk flags `f_iota`,
 * orientations `eps_iota`, and signed shifted values `Vp_iota` across all
 * `D = Z + W` coordinates for `batch_B` attempts.
 */
int sieve_prep_step3_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, uint32_t *y_shares_out,
                         uint32_t *w0_shares_out, uint32_t *f_shares_out,
                         uint32_t *eps_shares_out,
                         uint32_t *vp_shares_out);

/*
 * Step 4 validation entry point (in-process simulator):
 * Evaluates rank products, overflow comparison, degree-L indicator
 * polynomials, degree-2t masked-scalar compaction with batched
 * verification, negacyclic adjoint key-row assembly, and degree-4*beta
 * slot threshold gate conversion across `batch_B` attempts.
 */
int sieve_prep_step4_sim(mpc_sim_shared_t *sim, mpc_party_t *parties,
                         const sieve_party_key_t *keys, size_t n,
                         size_t batch_B, sieve_prep_open_mode_t open_mode,
                         uint32_t *y_shares_out, uint8_t *overflow_out,
                         uint32_t *a_shares_out, uint32_t *G_shares_out,
                         uint32_t *xi_shares_out, uint32_t *H_shares_out);

/*
 * Optional verifier configuration for distributed preprocessing.
 *   - `kappa1`: power-of-two coset-NTT block size in `[2, 4096]` for the
 *     first verification batch (`0` selects the automatic default).
 *   - `kappa2`: power-of-two coset-NTT block size in `[2, 4096]` for the
 *     second verification batch (`0` selects the automatic default).
 *   - `target_levels`: when non-zero and the corresponding `kappa` field
 * is `0`, chooses the communication-minimizing power-of-two block size in
 *     `[2, 4096]` that completes in at most `target_levels` reduction
 * stages (capped at `4096` if `vec_len > 4096^(target_levels + 1)`).
 */
typedef struct {
    size_t kappa1;
    size_t kappa2;
    size_t target_levels;
} sieve_prep_verify_opts_t;

/*
 * Select the coset-NTT block size `kappa` in `{2, 4, ..., 4096}` for a
 * transcript of length `vec_len`. Returns `0` if `explicit_kappa` is
 * non-zero and not a power of two in `[2, 4096]`.
 */
size_t sieve_prep_choose_verify_kappa(size_t vec_len,
                                      size_t explicit_kappa,
                                      size_t target_levels);

/*
 * Execute distributed presignature batch generation for one party `party`
 * holding `key` over `party->transport`.
 *
 *   - `sid`: 32-byte key session identifier.
 *   - `bid`: array of `batch_B` distinct attempt identifiers (`batch_B >=
 * 1`).
 *   - `d_w1`: commitment polynomial degree (`key->t` or `2 * key->t`, with
 *     `d_w1 + key->t < key->n` when `d_w1 > key->t`, or `2 * key->t <
 * key->n`).
 *   - `open_mode`: `SIEVE_PREP_OPEN_AUTO` (direct for n <= 3, batched for
 *     n > 3), `SIEVE_PREP_OPEN_DIRECT`, or `SIEVE_PREP_OPEN_BATCHED`.
 *   - `vopts`: optional verifier block-size / reduction-level overrides
 *     (`NULL` uses default single-stage auto-selection).
 *   - `bundles_out`: output array of `batch_B` presignature bundles for
 *     this party.
 *   - `overflow_out`: optional array of `batch_B` bytes set to 1 if
 * attempt `m` overflowed the L-slot pool (bundle marked consumed) or 0 if
 * ready.
 *   - `fault`: optional test-only fault descriptor (pass NULL in normal
 * use).
 *
 * Returns `SIEVE_PREP_OK` (0) on success, or `SIEVE_PREP_ABORT` (-1) on
 * any consistency, verification, or shortage failure (zeroing
 * `bundles_out`).
 */
int sieve_prep_batch_party_opts(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, sieve_online_mode_t online_mode, size_t d_w1,
    sieve_prep_open_mode_t open_mode,
    const sieve_prep_verify_opts_t *vopts,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out,
    const sieve_prep_fault_t *fault);

int sieve_prep_batch_party_mode(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, sieve_online_mode_t online_mode, size_t d_w1,
    sieve_prep_open_mode_t open_mode, sieve_presig_bundle_t *bundles_out,
    uint8_t *overflow_out, const sieve_prep_fault_t *fault);

int sieve_prep_batch_party_ex(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, size_t d_w1, sieve_prep_open_mode_t open_mode,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out,
    const sieve_prep_fault_t *fault);

static inline int sieve_prep_batch_party(
    mpc_party_t *party, const sieve_party_key_t *key,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, size_t d_w1, sieve_prep_open_mode_t open_mode,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out)
{
    return sieve_prep_batch_party_ex(party, key, sid, bid, batch_B, d_w1,
                                     open_mode, bundles_out, overflow_out,
                                     NULL);
}

int sieve_prep_batch_sim_opts(mpc_sim_shared_t *sim, mpc_party_t *parties,
                              const sieve_party_key_t *keys, size_t n,
                              const uint8_t sid[SIEVE_SID_BYTES],
                              const uint64_t *bid, size_t batch_B,
                              sieve_online_mode_t online_mode, size_t d_w1,
                              sieve_prep_open_mode_t open_mode,
                              const sieve_prep_verify_opts_t *vopts,
                              sieve_presig_bundle_t *bundles_out,
                              uint8_t *overflow_out,
                              const sieve_prep_fault_t *fault);

int sieve_prep_batch_sim_mode(mpc_sim_shared_t *sim, mpc_party_t *parties,
                              const sieve_party_key_t *keys, size_t n,
                              const uint8_t sid[SIEVE_SID_BYTES],
                              const uint64_t *bid, size_t batch_B,
                              sieve_online_mode_t online_mode, size_t d_w1,
                              sieve_prep_open_mode_t open_mode,
                              sieve_presig_bundle_t *bundles_out,
                              uint8_t *overflow_out,
                              const sieve_prep_fault_t *fault);

/*
 * Run `sieve_prep_batch_party_ex` concurrently across all `n` parties over
 * the in-process simulator `sim`. `bundles_out` has shape `[n][batch_B]`
 * (`bundles_out[i * batch_B + m]` is party `i`'s bundle for attempt `m`),
 * and `overflow_out` (if non-NULL) has length `batch_B`.
 */
int sieve_prep_batch_sim_ex(mpc_sim_shared_t *sim, mpc_party_t *parties,
                            const sieve_party_key_t *keys, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            const uint64_t *bid, size_t batch_B,
                            size_t d_w1, sieve_prep_open_mode_t open_mode,
                            sieve_presig_bundle_t *bundles_out,
                            uint8_t *overflow_out,
                            const sieve_prep_fault_t *fault);

static inline int sieve_prep_batch_sim(
    mpc_sim_shared_t *sim, mpc_party_t *parties,
    const sieve_party_key_t *keys, size_t n,
    const uint8_t sid[SIEVE_SID_BYTES], const uint64_t *bid,
    size_t batch_B, size_t d_w1, sieve_prep_open_mode_t open_mode,
    sieve_presig_bundle_t *bundles_out, uint8_t *overflow_out)
{
    return sieve_prep_batch_sim_ex(sim, parties, keys, n, sid, bid,
                                   batch_B, d_w1, open_mode, bundles_out,
                                   overflow_out, NULL);
}

/*
 * Optional test-only fault-injection descriptors for distributed key
 * generation and exact key import.
 */
typedef enum {
    SIEVE_KEYGEN_FAULT_NONE = 0,
    SIEVE_KEYGEN_FAULT_MUL_GATE = 1,
    SIEVE_KEYGEN_FAULT_DEAL_DEGREE = 2
} sieve_keygen_fault_kind_t;

typedef struct {
    sieve_keygen_fault_kind_t kind;
    size_t gate_index;
    uint32_t delta;
} sieve_keygen_fault_t;

typedef enum {
    SIEVE_IMPORT_FAULT_NONE = 0,
    SIEVE_IMPORT_FAULT_OUT_OF_RANGE = 1,
    SIEVE_IMPORT_FAULT_BAD_DEGREE = 2,
    SIEVE_IMPORT_FAULT_BAD_PK = 3,
    SIEVE_IMPORT_FAULT_INCONSISTENT_SEED = 4,
    SIEVE_IMPORT_FAULT_MUL_GATE = 5,
    SIEVE_IMPORT_FAULT_BATCH_DEGREE = 6
} sieve_import_fault_kind_t;

typedef struct {
    sieve_import_fault_kind_t kind;
    size_t coord_index;
    int32_t bad_coeff;
    uint32_t delta;
} sieve_import_fault_t;

/*
 * Execute dealer-free distributed ML-DSA key generation for one party
 * `party` over `party->transport` in 15 synchronous rounds:
 *   - Samples secret key coefficients `(s1, s2)` uniformly on `[-eta,
 * eta]` via verified rejection circuits on random-square bit groups and
 *     samples the 256-bit matrix seed `rho` from disjoint random-square
 *     bits opened only after batched multiplication verification over
 *     F_{q^4} accepts.
 *   - Opens `t = A * s1 + s2` with fresh degree-t zero re-randomization,
 *     applies `Power2Round(t)` to obtain `(t1, t0)`, packs `pk = (rho,
 * t1)` and optional `packed_t0_out` in standard FIPS 204 byte format, and
 *     populates `key_out` for preprocessing and online signing.
 *
 * Returns `SIEVE_PREP_OK` (0) on success, or `SIEVE_PREP_ABORT` (-1) on
 * any consistency, verification, or candidate-pool shortage failure
 * (zeroing `key_out`).
 */
int sieve_keygen_party_ex(mpc_party_t *party,
                          const uint8_t sid[SIEVE_SID_BYTES],
                          sieve_party_key_t *key_out,
                          uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
                          const sieve_keygen_fault_t *fault);

static inline int sieve_keygen_party(
    mpc_party_t *party, const uint8_t sid[SIEVE_SID_BYTES],
    sieve_party_key_t *key_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES])
{
    return sieve_keygen_party_ex(party, sid, key_out, packed_t0_out, NULL);
}

/*
 * Run `sieve_keygen_party_ex` concurrently across all `n` parties over the
 * in-process simulator `sim`. `keys_out` has length `n` (must be 64-byte
 * aligned via `sieve_alloc_aligned`), and optional `packed_t0_out`
 * receives the common FIPS 204 bit-packed `t0` bytes.
 */
int sieve_keygen_sim_ex(mpc_sim_shared_t *sim, mpc_party_t *parties,
                        size_t n, const uint8_t sid[SIEVE_SID_BYTES],
                        sieve_party_key_t *keys_out,
                        uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
                        const sieve_keygen_fault_t *fault);

static inline int sieve_keygen_sim(
    mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
    const uint8_t sid[SIEVE_SID_BYTES], sieve_party_key_t *keys_out,
    uint8_t packed_t0_out[MLDSA_SK_T0_BYTES])
{
    return sieve_keygen_sim_ex(sim, parties, n, sid, keys_out,
                               packed_t0_out, NULL);
}

/*
 * Execute exact distributed ML-DSA key import for one party `party` over
 * `party->transport` in 14 synchronous rounds:
 *   - Party `importer_idx` (`0 <= importer_idx < party->n`) holds an
 *     existing FIPS 204 secret key `importer_sk` (`NULL` on other parties)
 *     and deals degree-t Shamir shares of `(s1, s2)` together with the
 *     public key `(rho, t1)`.
 *   - If `expected_pk` is non-NULL, the party verifies that the imported
 *     public key matches `expected_pk` byte-for-byte.
 *   - All parties verify degree-t consistency and exact range membership
 *     `s_i in [-eta, eta]` by evaluating the vanishing polynomial
 *     `prod_{v=-eta}^{eta} (s_i - v) == 0` on verified power tuples, open
 *     `t = A * s1 + s2` re-randomized, check that `Power2Round(t)` matches
 *     the imported `t1`, and populate `key_out` and optional
 *     `packed_t0_out`.
 *
 * Returns `SIEVE_PREP_OK` (0) on success, or `SIEVE_PREP_ABORT` (-1) on
 * any degree, range, verification, or public-key mismatch (zeroing
 * `key_out`).
 */
int sieve_import_party_ex(
    mpc_party_t *party, const uint8_t sid[SIEVE_SID_BYTES],
    size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *key_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    const sieve_import_fault_t *fault);

static inline int sieve_import_party(
    mpc_party_t *party, const uint8_t sid[SIEVE_SID_BYTES],
    size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *key_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES])
{
    return sieve_import_party_ex(party, sid, importer_idx, importer_sk,
                                 expected_pk, key_out, packed_t0_out,
                                 NULL);
}

/*
 * Run `sieve_import_party_ex` concurrently across all `n` parties over the
 * in-process simulator `sim`, where only party `importer_idx` receives
 * `importer_sk`.
 */
int sieve_import_sim_ex(
    mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
    const uint8_t sid[SIEVE_SID_BYTES], size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *keys_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    const sieve_import_fault_t *fault);

static inline int sieve_import_sim(
    mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
    const uint8_t sid[SIEVE_SID_BYTES], size_t importer_idx,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES],
    const uint8_t expected_pk[MLDSA_CRYPTO_PUBLICKEYBYTES],
    sieve_party_key_t *keys_out, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES])
{
    return sieve_import_sim_ex(sim, parties, n, sid, importer_idx,
                               importer_sk, expected_pk, keys_out,
                               packed_t0_out, NULL);
}

/*
 * Local secret-share preprocessing and key-import step entry points for
 * direct unit and constant-time testing of the local phase computations.
 */
void sieve_prep_local_mask_normalize(
    uint32_t *m_all_out, uint8_t *zero_flag_out, uint32_t *blk_zero_out,
    uint32_t *blk_fac_out, const uint32_t *h_cand,
    const uint32_t *roots_cand, const uint32_t *inv_roots_cand,
    const uint32_t *raw_pairs, const uint32_t *raw_t34, size_t num_cands);

void sieve_prep_local_w_from_y(uint32_t w_share_out[SIEVE_W],
                               const sieve_party_key_t *key,
                               const uint32_t y_share[SIEVE_Z]);

void sieve_prep_local_ltbits_decomp(
    uint32_t *score_sh_out, uint32_t *lt_sh_out, uint32_t *w1_sh_out,
    uint32_t *w0_sh_out, uint32_t s_hat, uint32_t u_lt_open,
    uint32_t u_w_open, uint32_t sw_sh, const uint32_t mc[128],
    const uint32_t pow23_sh[23], const uint32_t poww_sh[SIEVE_DELTA - 1U]);

void sieve_prep_nonce_flags_counts(size_t *dn_per_cand_out,
                                   size_t *priv_per_cand_out);

int sieve_prep_local_nonce_flags(mpc_party_t *party, uint32_t *fm_out,
                                 uint32_t *fp_out, const uint32_t *h_y,
                                 const uint32_t *roots_y,
                                 const uint32_t *inv_roots_y, size_t cy,
                                 mpc_mask_pool_t *pool,
                                 const uint32_t *dn_r_pool,
                                 const uint32_t *dn_o_pool,
                                 mpc_transcript_t *tr);

int sieve_prep_local_compact_and_bundle(
    sieve_presig_bundle_t *bundle_out, uint32_t *omega_sh_out,
    const sieve_party_key_t *key, const uint32_t *u_rk,
    const uint32_t *pow_rk, const uint32_t *eps_sh, const uint32_t *vp_sh,
    const uint32_t *slot_masks_sh, const uint32_t *zero_2t_comp_sh,
    const uint32_t *slot_prods_sh, const uint32_t *omega_open,
    const uint32_t *pow_xi, const uint32_t *y_share,
    const uint32_t *w1_share, const uint32_t *u_mask_share,
    const uint32_t *zero_2t_share);

int sieve_kg_local_prepare_dealing(
    mpc_party_t *party, uint8_t pk_claim_out[MLDSA_CRYPTO_PUBLICKEYBYTES],
    uint32_t *all_shares_out,
    const uint8_t importer_sk[MLDSA_CRYPTO_SECRETKEYBYTES]);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_PREP_H */
