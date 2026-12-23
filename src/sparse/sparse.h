/*
 * Sparse FIPS 204 SampleInBall challenge inner products over F_q.
 *
 * Given a public sparse challenge c in {-1, 0, +1}^256 represented by
 * `tau` active positions pos[0..tau-1] in 0..255 and signs sign[0..tau-1]
 * in
 * {-1, +1}, and shared slot rows G of shape [256][L] (row-major, L slots
 * contiguous per polynomial index), computes:
 *   out[j] = (sum_{t=0..tau-1} sign[t] * G[pos[t] * L + j]) mod q  in [0,
 * q) for j = 0 .. L - 1.
 */

#ifndef SIEVE_SPARSE_H
#define SIEVE_SPARSE_H

#include <stddef.h>
#include <stdint.h>

#include "fq/fq.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARSE_RING_N 256U

typedef struct {
    size_t tau;
    uint8_t pos[SPARSE_RING_N];
    int8_t sign[SPARSE_RING_N];
} sparse_challenge_t;

/*
 * Encode a dense ternary polynomial c[0..255] with entries in {-1, 0, +1}
 * into sparse SampleInBall form. Returns 0 on success, or -1 if any entry
 * lies outside {-1, 0, +1}.
 */
int sparse_challenge_from_ternary(sparse_challenge_t *sc,
                                  const int32_t c[SPARSE_RING_N]);

/*
 * Encode a canonical F_q challenge c_fq[0..255] with entries in
 * {0, 1, q - 1} into sparse SampleInBall form. Returns 0 on success, or -1
 * if any entry is not in {0, 1, q - 1}.
 */
int sparse_challenge_from_fq(sparse_challenge_t *sc,
                             const uint32_t c_fq[SPARSE_RING_N]);

/*
 * Compute out[0..L-1] = <c, g_j> mod q in [0, q) for G of layout [256][L].
 */
void sparse_inner_product(uint32_t *out, const sparse_challenge_t *sc,
                          const uint32_t *G, size_t L);

void sparse_inner_product_ref(uint32_t *out, const sparse_challenge_t *sc,
                              const uint32_t *G, size_t L);

#if defined(__x86_64__) || defined(_M_X64)
void sparse_inner_product_avx2(uint32_t *out, const sparse_challenge_t *sc,
                               const uint32_t *G, size_t L);
void sparse_inner_product_avx512(uint32_t *out,
                                 const sparse_challenge_t *sc,
                                 const uint32_t *G, size_t L);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void sparse_inner_product_neon(uint32_t *out, const sparse_challenge_t *sc,
                               const uint32_t *G, size_t L);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_SPARSE_H */
