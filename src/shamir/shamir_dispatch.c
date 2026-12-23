/*
 * Runtime/compile-time dispatch wrapper for Shamir consistency
 * verification.
 */

#include "shamir.h"

int shamir_ntt_check_interp(uint32_t *out, const shamir_parity_t *ctx,
                            const uint32_t *const *shares, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return shamir_ntt_check_interp_avx512(out, ctx, shares, m);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return shamir_ntt_check_interp_avx2(out, ctx, shares, m);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return shamir_ntt_check_interp_neon(out, ctx, shares, m);
#endif
        default:
            return shamir_ntt_check_interp_ref(out, ctx, shares, m);
    }
}

int shamir_check_consistent(const shamir_parity_t *ctx,
                            const uint32_t *const *shares, size_t m)
{
    if (ctx != NULL && ctx->is_full_ntt && ctx->num_rows > 0U &&
        ctx->ntt_n >= 16U) {
        return (shamir_ntt_check_interp(NULL, ctx, shares, m) == 0) ? 1
                                                                    : 0;
    }
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return shamir_check_consistent_avx512(ctx, shares, m);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return shamir_check_consistent_avx2(ctx, shares, m);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return shamir_check_consistent_neon(ctx, shares, m);
#endif
        default:
            return shamir_check_consistent_ref(ctx, shares, m);
    }
}
