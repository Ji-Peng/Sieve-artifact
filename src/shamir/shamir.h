/*
 * Shamir secret sharing over F_q (evaluation points alpha_i in {1..255}):
 * Lagrange coefficients at 0, dual-code parity-check consistency
 * verification, checked reconstruction, random share generation, and
 * Reed-Solomon error location and correction via Gao's algorithm.
 */

#ifndef SIEVE_SHAMIR_H
#define SIEVE_SHAMIR_H

#include <stddef.h>
#include <stdint.h>

#include "fq/fq.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SHAMIR_MAX_PARTIES 255U

/*
 * Evaluation-point mapping mode for Shamir secret sharing over F_q:
 *   - SHAMIR_POINTS_SEQ: sequential points alpha_i = parties[i] in
 *     {1..255}.
 *   - SHAMIR_POINTS_NTT: roots of unity alpha_i = omega_N^{parties[i]}
 *     mod q, where N <= 256 is the smallest power of two strictly greater
 *     than max_i(parties[i]) and omega_N is the canonical primitive N-th
 *     root of unity derived from 10^((q - 1) / 8192) mod q. When n == N -
 * 1 (e.g., n in {3, 7, 15, 31, 63, 127, 255} with party IDs 1..N-1),
 *     consistency verification and secret interpolation reduce to a single
 *     punctured length-N inverse NTT.
 */
typedef enum {
    SHAMIR_POINTS_SEQ = 0,
    SHAMIR_POINTS_NTT = 1
} shamir_point_mode_t;

/*
 * Precomputed dual Reed-Solomon parity-check matrix, root-of-unity NTT
 * tables (when applicable), and reconstruction context for a fixed ordered
 * list of n parties and polynomial degree d.
 *
 * Dual code characterization:
 * Evaluations (y_0, ..., y_{n-1}) at distinct points alpha_0, ...,
 * alpha_{n-1} lie on a polynomial of degree <= d if and only if H * y == 0
 * (mod q), where H has (n - d - 1) rows and n columns forming a basis of
 * RS(n, d + 1)^perp. When point_mode == SHAMIR_POINTS_NTT and n == N - 1,
 * missing evaluation y(1) = -sum_{p=1}^{N-1} omega_N^p y(omega_N^p) mod q
 * completes the full N-point evaluation vector so one length-N INTT checks
 * degree <= d and recovers P(0) simultaneously in O(N log N) operations.
 */
typedef struct {
    size_t n;
    size_t d;
    size_t num_rows;
    shamir_point_mode_t point_mode;
    size_t ntt_n;
    int is_full_ntt;
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint32_t alpha[SHAMIR_MAX_PARTIES];
    uint32_t lambda_zero[SHAMIR_MAX_PARTIES];
    uint32_t ntt_inv_n_mont;
    uint32_t ntt_y0_weights[SHAMIR_MAX_PARTIES];
    uint16_t ntt_party_bitrev[SHAMIR_MAX_PARTIES];
    uint32_t *ntt_inv_tw_mont;
    uint32_t *H;
    uint32_t *H_mont;
} shamir_parity_t;

/*
 * Map party IDs parties[0..n-1] to distinct non-zero evaluation points
 * alpha_out[0..n-1] under `mode`. In SHAMIR_POINTS_NTT mode, `ntt_n_hint`
 * may specify an explicit power-of-two NTT order N in [2, 256] (with
 * N > max_i parties[i]), or 0 to select the smallest such power of two;
 * writes N (or 0 in SEQ mode) to `*ntt_n_out` when non-NULL.
 * Returns 0 on success, or -1 on invalid party IDs or mode.
 */
int shamir_eval_points(uint32_t *alpha_out, size_t *ntt_n_out,
                       const uint8_t *parties, size_t n,
                       shamir_point_mode_t mode, size_t ntt_n_hint);

/*
 * Compute Lagrange interpolation weights at x = 0 for k distinct non-zero
 * field elements alpha[0..k-1]:
 *   lambda[i] = prod_{j != i} (-alpha[j]) / (alpha[i] - alpha[j]) mod q.
 * Returns 0 on success, or -1 if k == 0, k > 255, or points are invalid.
 */
int shamir_lagrange_zero_points(uint32_t *lambda, const uint32_t *alpha,
                                size_t k);

/*
 * Compute Lagrange interpolation weights at x = 0 for k distinct non-zero
 * party IDs in parties[0..k-1] (sequential mode alpha_i = parties[i]):
 *   lambda[i] = prod_{j != i} (-parties[j]) / (parties[i] - parties[j])
 * mod q. Returns 0 on success, or -1 if k == 0, k > 255, or party IDs are
 * invalid or duplicated.
 */
int shamir_lagrange_zero(uint32_t *lambda, const uint8_t *parties,
                         size_t k);

/*
 * Reconstruct a length-m secret vector at x = 0 from k shares evaluated at
 * distinct non-zero field points alpha[0..k-1] without consistency
 * checking.
 */
int shamir_reconstruct_subset_points(uint32_t *out, const uint32_t *alpha,
                                     const uint32_t *const *shares,
                                     size_t k, size_t m);

/*
 * Reconstruct a length-m secret vector at x = 0 from k shares (where k >=
 * d + 1 for degree-d shares) without consistency checking.
 * Returns 0 on success, or -1 on invalid party subset.
 */
int shamir_reconstruct_subset(uint32_t *out, const uint8_t *parties,
                              const uint32_t *const *shares, size_t k,
                              size_t m);

/*
 * Initialize precomputed dual-code parity-check matrix ((n - d - 1) x n),
 * optional punctured-NTT tables, and degree-d Lagrange weights at 0 for
 * parties[0..n-1] (0 <= d < n <= 255) under `mode`.
 * Returns 0 on success, or -1 on invalid arguments or allocation failure.
 */
int shamir_parity_init_ex(shamir_parity_t *ctx, const uint8_t *parties,
                          size_t n, size_t d, shamir_point_mode_t mode);

/*
 * Initialize precomputed dual-code parity-check context using sequential
 * evaluation points alpha_i = parties[i] (SHAMIR_POINTS_SEQ).
 */
int shamir_parity_init(shamir_parity_t *ctx, const uint8_t *parties,
                       size_t n, size_t d);

/*
 * Release heap memory owned by `ctx`.
 */
void shamir_parity_free(shamir_parity_t *ctx);

/*
 * Check whether n share vectors shares[0..n-1] of length m all lie on
 * polynomials of degree <= ctx->d at ctx->parties[0..n-1].
 * Returns 1 if consistent, or 0 if any coordinate violates the degree
 * bound.
 */
int shamir_check_consistent(const shamir_parity_t *ctx,
                            const uint32_t *const *shares, size_t m);

int shamir_check_consistent_ref(const shamir_parity_t *ctx,
                                const uint32_t *const *shares, size_t m);

#if defined(__x86_64__) || defined(_M_X64)
int shamir_check_consistent_avx2(const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m);
int shamir_check_consistent_avx512(const shamir_parity_t *ctx,
                                   const uint32_t *const *shares,
                                   size_t m);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int shamir_check_consistent_neon(const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m);
#endif

/*
 * Punctured length-N inverse-NTT consistency check and optional secret
 * interpolation at x = 0 when `ctx->is_full_ntt != 0`. If `out != NULL`,
 * writes the reconstructed secret into `out[0..m-1]` on success.
 * Returns 0 if consistent, or -1 if inconsistent or invalid.
 */
int shamir_ntt_check_interp(uint32_t *out, const shamir_parity_t *ctx,
                            const uint32_t *const *shares, size_t m);
int shamir_ntt_check_interp_ref(uint32_t *out, const shamir_parity_t *ctx,
                                const uint32_t *const *shares, size_t m);
#if defined(__x86_64__) || defined(_M_X64)
int shamir_ntt_check_interp_avx2(uint32_t *out, const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m);
int shamir_ntt_check_interp_avx512(uint32_t *out,
                                   const shamir_parity_t *ctx,
                                   const uint32_t *const *shares,
                                   size_t m);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
int shamir_ntt_check_interp_neon(uint32_t *out, const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m);
#endif

/*
 * Verify consistency of all n shares via `ctx` and, if consistent,
 * reconstruct the length-m secret vector at x = 0 into `out`.
 * Returns 0 on success, or -1 if shares are inconsistent.
 */
int shamir_reconstruct_checked(uint32_t *out, const shamir_parity_t *ctx,
                               const uint32_t *const *shares, size_t m);

/*
 * Deterministic random Shamir share generator for tests under `mode`.
 */
int shamir_share_gen_ex(uint32_t *const *shares, const uint32_t *secret,
                        const uint8_t *parties, size_t n, size_t d,
                        size_t m, const uint8_t seed[32],
                        shamir_point_mode_t mode);

/*
 * Deterministic random Shamir share generator for tests: samples m random
 * degree-d polynomials over F_q with constant terms secret[0..m-1] from
 * `seed`, and writes evaluations at parties[i] into shares[i][0..m-1].
 * Returns 0 on success, or -1 on invalid parameters.
 */
int shamir_share_gen(uint32_t *const *shares, const uint32_t *secret,
                     const uint8_t *parties, size_t n, size_t d, size_t m,
                     const uint8_t seed[32]);

/*
 * Reed-Solomon error location and correction for n >= d + 2*e + 1:
 *   1. Combines all m coordinates into one scalar codeword using random
 *      F_q weights derived from `seed`.
 *   2. Runs Gao's O(n^2) Extended-Euclidean RS decoder to locate corrupted
 *      parties.
 *   3. Reconstructs `out[0..m-1]` from the remaining honest parties and
 *      re-checks full-vector degree-d consistency across all remaining
 *      shares.
 *   4. Writes the identified corrupted party IDs into `err_parties` and
 *      their count into `*num_err`.
 * Returns 0 on success, or -1 if decoding or consistency verification
 * fails (e.g., more than `e` corrupted shares).
 */
int shamir_reconstruct_rs(uint32_t *out, uint8_t *err_parties,
                          size_t *num_err, const uint8_t *parties,
                          const uint32_t *const *shares, size_t n,
                          size_t d, size_t e, size_t m,
                          const uint8_t seed[32]);

/*
 * Errors-and-erasures Reed-Solomon decoding over `ctx->alpha[0..n-1]` for
 * quorum corruption bound `t` with `n >= ctx->d + 2*t + 1`:
 *   1. Treats `shares[k] == NULL` (`0 <= k < ctx->n`) as an erasure. Let
 *      `f` be the number of erasures; returns -1 immediately if `f > t`.
 *   2. Applies Gao's RS decoder with error radius `e = t - f` on the
 *      `n - f` present shares (fast random-weight vector folding using
 *      `seed`, reusing `ctx` when `f == 0` and zero errors occur, with a
 *      deterministic coordinatewise fallback when `m > 1`).
 *   3. Writes the unique degree-`<= ctx->d` polynomial constant terms that
 *      agree with at least `n - t` slots into `out[0..m-1]`, writes the
 *      0-based slot indices `k` of present shares that differed from the
 *      decoded polynomial in at least one coordinate into
 *      `wrong_slots[0..*num_wrong - 1]` (capacity >= `ctx->n`), and
 *      returns 0.
 *   4. Returns -1 if no polynomial vector of degree `<= ctx->d` achieves
 *      agreement on at least `n - t` slots in every coordinate.
 */
int shamir_decode_rs(uint32_t *out, uint8_t *wrong_slots,
                     size_t *num_wrong, const shamir_parity_t *ctx,
                     size_t t, const uint32_t *const *shares, size_t m,
                     const uint8_t seed[32]);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_SHAMIR_H */
