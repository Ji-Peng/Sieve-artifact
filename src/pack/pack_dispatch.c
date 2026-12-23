/*
 * Runtime/compile-time dispatch wrappers for packing and byte
 * serialization.
 */

#include <stdlib.h>

#include "fq/fq.h"
#include "pack.h"
#include "sieve_profile.h"

int pack_w1_shares(uint32_t *out, const uint32_t *w1_shares,
                   size_t n_coeffs, uint32_t delta)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return pack_w1_shares_avx512(out, w1_shares, n_coeffs, delta);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return pack_w1_shares_avx2(out, w1_shares, n_coeffs, delta);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return pack_w1_shares_neon(out, w1_shares, n_coeffs, delta);
#endif
        default:
            return pack_w1_shares_ref(out, w1_shares, n_coeffs, delta);
    }
}

int unpack_w1(uint32_t *w1_out, const uint32_t *packed, size_t n_coeffs,
              uint32_t delta)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return unpack_w1_avx512(w1_out, packed, n_coeffs, delta);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return unpack_w1_avx2(w1_out, packed, n_coeffs, delta);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return unpack_w1_neon(w1_out, packed, n_coeffs, delta);
#endif
        default:
            return unpack_w1_ref(w1_out, packed, n_coeffs, delta);
    }
}

static void pack_fq_23_body(uint8_t *out, const uint32_t *in, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            pack_fq_23_avx512(out, in, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            pack_fq_23_avx2(out, in, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            pack_fq_23_neon(out, in, m);
            return;
#endif
        default:
            pack_fq_23_ref(out, in, m);
            return;
    }
}

void pack_fq_23(uint8_t *out, const uint32_t *in, size_t m)
{
    SPROF_XBEGIN(SPROF_X_PACK, sp_t0);
    pack_fq_23_body(out, in, m);
    SPROF_XEND(SPROF_X_PACK, sp_t0);
}

static int unpack_fq_23_body(uint32_t *out, const uint8_t *in, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return unpack_fq_23_avx512(out, in, m);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return unpack_fq_23_avx2(out, in, m);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return unpack_fq_23_neon(out, in, m);
#endif
        default:
            return unpack_fq_23_ref(out, in, m);
    }
}

int unpack_fq_23(uint32_t *out, const uint8_t *in, size_t m)
{
    SPROF_XBEGIN(SPROF_X_UNPACK, sp_t0);
    int sp_rc = unpack_fq_23_body(out, in, m);
    if (m % 8U != 0U &&
        (in[pack_fq_23_bytes(m) - 1U] >> ((23U * m) % 8U)) != 0U) {
        sp_rc = -1;
    }
    SPROF_XEND(SPROF_X_UNPACK, sp_t0);
    return sp_rc;
}

int fq_vec_lincomb_packed23_ref(uint32_t *out, const uint32_t *coeffs,
                                const uint8_t *const *packed, size_t k,
                                size_t m, uint8_t *bad)
{
    /* Column blocks keep the unpacked block of all k vectors in cache. */
    enum { BLK = 256 };
    uint32_t *buf = (uint32_t *)malloc(k * BLK * sizeof(uint32_t));
    const uint32_t *ptrs[256];
    size_t i, c0;
    uint32_t bad_any = 0U;
    if (k > 256U || (k > 0U && buf == NULL)) {
        free(buf);
        return -1;
    }
    for (i = 0U; i < k; i++) {
        ptrs[i] = buf + i * BLK;
        if (bad != NULL) {
            bad[i] = 0U;
        }
    }
    for (c0 = 0U; c0 < m; c0 += BLK) {
        size_t w = (m - c0 < BLK) ? (m - c0) : BLK;
        for (i = 0U; i < k; i++) {
            /* Blocks start at multiples of 256 elements = 736 bytes. */
            int urc = unpack_fq_23(buf + i * BLK,
                                   packed[i] + (c0 / 8U) * 23U, w);
            uint32_t b_i = (uint32_t)(-urc);
            if (bad != NULL) {
                bad[i] |= (uint8_t)b_i;
            }
            bad_any |= b_i;
        }
        fq_vec_lincomb(out + c0, coeffs, ptrs, k, w);
    }
    free(buf);
    return -(int)bad_any;
}

int fq_vec_lincomb_packed23(uint32_t *out, const uint32_t *coeffs,
                            const uint8_t *const *packed, size_t k,
                            size_t m, uint8_t *bad)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return fq_vec_lincomb_packed23_avx512(out, coeffs, packed, k,
                                                  m, bad);
#endif
        default:
            return fq_vec_lincomb_packed23_ref(out, coeffs, packed, k, m,
                                               bad);
    }
}
