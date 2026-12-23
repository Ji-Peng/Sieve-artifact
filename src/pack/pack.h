/*
 * Base-delta w1 share packing/unpacking and 23-bit F_q byte serialization:
 *   1. Base-delta packing of w1 coefficient shares into F_q elements:
 *        - delta = 44 (ML-DSA-44): packs 4 shares per element (44^4 < q).
 *        - delta = 16 (ML-DSA-65/87): packs 5 shares per element (16^5 <
 * q). and base-delta unpacking after Shamir reconstruction.
 *   2. Bit-packed 23-bit little-endian byte serialization of canonical F_q
 *      vectors (8 elements <-> 23 bytes, ceil(23 * m / 8) bytes total).
 */

#ifndef SIEVE_PACK_H
#define SIEVE_PACK_H

#include <stddef.h>
#include <stdint.h>

#include "fq/fq.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PACK_DELTA_44 44U
#define PACK_DELTA_16 16U

/*
 * Return the number of F_q elements required to pack `n_coeffs` base-delta
 * w1 shares (ceil(n_coeffs / 4) for delta = 44, ceil(n_coeffs / 5) for
 * delta = 16), or 0 if `delta` is unsupported.
 */
static inline size_t pack_w1_packed_len(size_t n_coeffs, uint32_t delta)
{
    if (delta == PACK_DELTA_44) {
        return (n_coeffs + 3U) / 4U;
    }
    if (delta == PACK_DELTA_16) {
        return (n_coeffs + 4U) / 5U;
    }
    return 0U;
}

/*
 * Return the byte length required to 23-bit serialize `m` elements of F_q:
 * ceil(23 * m / 8).
 */
static inline size_t pack_fq_23_bytes(size_t m)
{
    return (23U * m + 7U) / 8U;
}

/*
 * Pack `n_coeffs` canonical F_q shares of w1 coefficients in base `delta`
 * (delta in {44, 16}) into pack_w1_packed_len(n_coeffs, delta) canonical
 * F_q elements in `out`. Trailing missing lanes in a partial final group
 * are zero-padded. Returns 0 on success, or -1 if `delta` is unsupported.
 */
int pack_w1_shares(uint32_t *out, const uint32_t *w1_shares,
                   size_t n_coeffs, uint32_t delta);
int pack_w1_shares_ref(uint32_t *out, const uint32_t *w1_shares,
                       size_t n_coeffs, uint32_t delta);

/*
 * Unpack `n_coeffs` reconstructed w1 coefficients in [0, delta) from
 * pack_w1_packed_len(n_coeffs, delta) reconstructed base-delta field
 * elements in `packed`. Returns 0 on success, or -1 if `delta` is
 * unsupported or any reconstructed element exceeds delta^m_pack - 1.
 */
int unpack_w1(uint32_t *w1_out, const uint32_t *packed, size_t n_coeffs,
              uint32_t delta);
int unpack_w1_ref(uint32_t *w1_out, const uint32_t *packed,
                  size_t n_coeffs, uint32_t delta);

/*
 * Serialize `m` canonical F_q elements in [0, q) into `out` as a
 * contiguous little-endian 23-bit bitstream of length pack_fq_23_bytes(m)
 * bytes. Any unused high bits in the final byte are zeroed.
 */
void pack_fq_23(uint8_t *out, const uint32_t *in, size_t m);
void pack_fq_23_ref(uint8_t *out, const uint32_t *in, size_t m);

/*
 * Deserialize `m` 23-bit values from `in` (length pack_fq_23_bytes(m)
 * bytes) into `out[0..m-1]`. Returns 0 if every unpacked element lies in
 * [0, q), or -1 if any unpacked 23-bit integer is >= q.
 */
int unpack_fq_23(uint32_t *out, const uint8_t *in, size_t m);

/*
 * out = sum_i coeffs[i] * unpack_fq_23(packed[i]) for k packed 23-bit
 * vectors of m elements, without materialising the unpacked vectors.
 * Validation as unpack_fq_23: bad[i] = 1 when vector i holds a value >= q
 * (bad may be NULL); returns -1 if any vector is invalid (out is then
 * unspecified), 0 otherwise. k <= 256.
 */
int fq_vec_lincomb_packed23(uint32_t *out, const uint32_t *coeffs,
                            const uint8_t *const *packed, size_t k,
                            size_t m, uint8_t *bad);
int fq_vec_lincomb_packed23_ref(uint32_t *out, const uint32_t *coeffs,
                                const uint8_t *const *packed, size_t k,
                                size_t m, uint8_t *bad);
#if defined(__x86_64__) || defined(_M_X64)
int fq_vec_lincomb_packed23_avx512(uint32_t *out, const uint32_t *coeffs,
                                   const uint8_t *const *packed, size_t k,
                                   size_t m, uint8_t *bad);
#endif
int unpack_fq_23_ref(uint32_t *out, const uint8_t *in, size_t m);

#if defined(__x86_64__) || defined(_M_X64)
int pack_w1_shares_avx2(uint32_t *out, const uint32_t *w1_shares,
                        size_t n_coeffs, uint32_t delta);
int unpack_w1_avx2(uint32_t *w1_out, const uint32_t *packed,
                   size_t n_coeffs, uint32_t delta);
void pack_fq_23_avx2(uint8_t *out, const uint32_t *in, size_t m);
int unpack_fq_23_avx2(uint32_t *out, const uint8_t *in, size_t m);

int pack_w1_shares_avx512(uint32_t *out, const uint32_t *w1_shares,
                          size_t n_coeffs, uint32_t delta);
int unpack_w1_avx512(uint32_t *w1_out, const uint32_t *packed,
                     size_t n_coeffs, uint32_t delta);
void pack_fq_23_avx512(uint8_t *out, const uint32_t *in, size_t m);
int unpack_fq_23_avx512(uint32_t *out, const uint8_t *in, size_t m);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int pack_w1_shares_neon(uint32_t *out, const uint32_t *w1_shares,
                        size_t n_coeffs, uint32_t delta);
int unpack_w1_neon(uint32_t *w1_out, const uint32_t *packed,
                   size_t n_coeffs, uint32_t delta);
void pack_fq_23_neon(uint8_t *out, const uint32_t *in, size_t m);
int unpack_fq_23_neon(uint32_t *out, const uint8_t *in, size_t m);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_PACK_H */
