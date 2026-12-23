/*
 * Polynomial threshold gates over F_q:
 *   1. Slot-parallel Horner evaluation of L shared degree-D polynomials at
 *      public openings u[0..L-1].
 *   2. Offline local conversion from power-tuple shares ([xi^0]..[xi^D])
 * and a public polynomial P(X) to coefficient shares of H(V) = P(V - xi).
 *   3. Public degree-(4*beta) threshold polynomial P_beta interpolating
 *      [x >= beta] over integer points x in [-beta, 3*beta] subset F_q,
 *      with cached tables for ML-DSA-44/65/87 (beta = 78, 196, 120).
 */

#ifndef SIEVE_GATE_H
#define SIEVE_GATE_H

#include <stddef.h>
#include <stdint.h>

#include "fq/fq.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GATE_MAX_DEGREE 1024U
#define GATE_MAX_SLOTS 64U

#define GATE_BETA_44 78U
#define GATE_BETA_65 196U
#define GATE_BETA_87 120U

/*
 * Evaluate L shared polynomials of degree D at public points u[0..L-1].
 *
 * Layout:
 * `H` has (D + 1) * L canonical elements in [0, q), stored
 * coefficient-major with the L slots contiguous: H[h * L + j] is the V^h
 * coefficient of slot j. Writes H_j(u[j]) mod q in [0, q) to out[j] for j
 * = 0..L-1.
 */
void gate_eval_horner(uint32_t *out, const uint32_t *H, const uint32_t *u,
                      size_t D, size_t L);

void gate_eval_horner_ref(uint32_t *out, const uint32_t *H,
                          const uint32_t *u, size_t D, size_t L);

#if defined(__x86_64__) || defined(_M_X64)
void gate_eval_horner_avx2(uint32_t *out, const uint32_t *H,
                           const uint32_t *u, size_t D, size_t L);
void gate_eval_horner_avx512(uint32_t *out, const uint32_t *H,
                             const uint32_t *u, size_t D, size_t L);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void gate_eval_horner_neon(uint32_t *out, const uint32_t *H,
                           const uint32_t *u, size_t D, size_t L);
#endif

/*
 * Offline local conversion of power-tuple shares into shifted-polynomial
 * shares H(V) = P(V - xi) for L slots and degree D (D <= GATE_MAX_DEGREE):
 *
 *   H[h * L + j] = sum_{k=h..D} P[k] * binom(k, h) * (-1)^{k - h}
 *                  * xi_powers[(k - h) * L + j]  (mod q).
 *
 * Layout:
 * Both `xi_powers` and `H` have (D + 1) * L elements in [0, q) with the L
 * slots contiguous: xi_powers[m * L + j] holds the share of xi_j^m.
 *
 * Cost:
 * Performs (D + 1) * (D + 2) / 2 scalar-row products of width L, i.e.,
 * O(D^2) field multiply-accumulates per slot (O(D^2 * L) total),
 * vectorized across the L slots with lazy 64-bit accumulation (at most
 * ceil((D+1)/256) modular reductions per output element). Returns 0 on
 * success, -1 if D > GATE_MAX_DEGREE or pointers are NULL.
 */
int gate_convert_powers(uint32_t *H, const uint32_t *P,
                        const uint32_t *xi_powers, size_t D, size_t L);

int gate_convert_powers_ref(uint32_t *H, const uint32_t *P,
                            const uint32_t *xi_powers, size_t D, size_t L);

#if defined(__x86_64__) || defined(_M_X64)
int gate_convert_powers_avx2(uint32_t *H, const uint32_t *P,
                             const uint32_t *xi_powers, size_t D,
                             size_t L);
int gate_convert_powers_avx512(uint32_t *H, const uint32_t *P,
                               const uint32_t *xi_powers, size_t D,
                               size_t L);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int gate_convert_powers_neon(uint32_t *H, const uint32_t *P,
                             const uint32_t *xi_powers, size_t D,
                             size_t L);
#endif

/*
 * Compute the canonical coefficients P[0 .. 4*beta] of the unique
 * polynomial P_beta(X) of degree <= 4*beta over F_q such that for every
 * integer x in [-beta, 3*beta]: P_beta(x mod q) = 1 if x >= beta, and 0 if
 * x < beta. Requires 4 * beta <= GATE_MAX_DEGREE. Returns 0 on success, -1
 * otherwise.
 */
int gate_threshold_poly(uint32_t *P, uint32_t beta);

/*
 * Precompute and cache P_beta tables for ML-DSA-44 (beta = 78),
 * ML-DSA-65 (beta = 196), and ML-DSA-87 (beta = 120). Safe to call
 * multiple times; also invoked lazily by gate_get_threshold_poly().
 */
void gate_init(void);

/*
 * Return a read-only pointer to the cached (4*beta + 1)-coefficient array
 * P_beta for beta in {78, 120, 196}, or NULL if `beta` is not one of the
 * three standard ML-DSA parameter values.
 */
const uint32_t *gate_get_threshold_poly(uint32_t beta);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_GATE_H */
