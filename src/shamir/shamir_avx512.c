/*
 * x86-64 AVX-512 vectorized dual-code parity-check kernel (4-row register
 * blocking across 16-lane ZMM chunks with masked tail).
 */

#include "shamir.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m512i shamir_avx512_reduce64(__m512i acc_even,
                                             __m512i acc_odd,
                                             __m512i v_qinv, __m512i v_q)
{
    __m512i t_even = _mm512_mul_epi32(acc_even, v_qinv);
    __m512i t_odd = _mm512_mul_epi32(acc_odd, v_qinv);
    __m512i r_even =
        _mm512_sub_epi64(acc_even, _mm512_mul_epi32(t_even, v_q));
    __m512i r_odd =
        _mm512_sub_epi64(acc_odd, _mm512_mul_epi32(t_odd, v_q));
    __m512i r = _mm512_mask_blend_epi32(
        (__mmask16)0xAAAAU, _mm512_srli_epi64(r_even, 32), r_odd);
    __m512i mask = _mm512_srai_epi32(r, 31);
    return _mm512_add_epi32(r, _mm512_and_si512(mask, v_q));
}

int shamir_check_consistent_avx512(const shamir_parity_t *ctx,
                                   const uint32_t *const *shares, size_t m)
{
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __m512i v_bad = _mm512_setzero_si512();
    uint32_t bad_or;
    size_t n, num_rows, r, j, col;

    if (ctx == NULL || shares == NULL) {
        return 0;
    }
    if (ctx->num_rows == 0 || m == 0) {
        return 1;
    }

    n = ctx->n;
    num_rows = ctx->num_rows;

    for (j = 0; j < m; j += 16) {
        __mmask16 k_mask = (j + 16 <= m)
                               ? (__mmask16)0xFFFFU
                               : (__mmask16)((1U << (m - j)) - 1U);

        for (r = 0; r + 4 <= num_rows; r += 4) {
            const uint32_t *hm0 = ctx->H_mont + (r + 0U) * n;
            const uint32_t *hm1 = ctx->H_mont + (r + 1U) * n;
            const uint32_t *hm2 = ctx->H_mont + (r + 2U) * n;
            const uint32_t *hm3 = ctx->H_mont + (r + 3U) * n;
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();
            __m512i e1 = _mm512_setzero_si512();
            __m512i o1 = _mm512_setzero_si512();
            __m512i e2 = _mm512_setzero_si512();
            __m512i o2 = _mm512_setzero_si512();
            __m512i e3 = _mm512_setzero_si512();
            __m512i o3 = _mm512_setzero_si512();

            for (col = 0; col < n; col++) {
                uint32_t c0 = hm0[col];
                uint32_t c1 = hm1[col];
                uint32_t c2 = hm2[col];
                uint32_t c3 = hm3[col];
                __m512i s_even, s_odd;

                if ((c0 | c1 | c2 | c3) == 0U) {
                    continue;
                }
                s_even = _mm512_maskz_loadu_epi32(k_mask, shares[col] + j);
                s_odd = _mm512_srli_epi64(s_even, 32);

                if (c0 != 0U) {
                    __m512i vc = _mm512_set1_epi64((int64_t)c0);
                    e0 =
                        _mm512_add_epi64(e0, _mm512_mul_epu32(s_even, vc));
                    o0 = _mm512_add_epi64(o0, _mm512_mul_epu32(s_odd, vc));
                }
                if (c1 != 0U) {
                    __m512i vc = _mm512_set1_epi64((int64_t)c1);
                    e1 =
                        _mm512_add_epi64(e1, _mm512_mul_epu32(s_even, vc));
                    o1 = _mm512_add_epi64(o1, _mm512_mul_epu32(s_odd, vc));
                }
                if (c2 != 0U) {
                    __m512i vc = _mm512_set1_epi64((int64_t)c2);
                    e2 =
                        _mm512_add_epi64(e2, _mm512_mul_epu32(s_even, vc));
                    o2 = _mm512_add_epi64(o2, _mm512_mul_epu32(s_odd, vc));
                }
                if (c3 != 0U) {
                    __m512i vc = _mm512_set1_epi64((int64_t)c3);
                    e3 =
                        _mm512_add_epi64(e3, _mm512_mul_epu32(s_even, vc));
                    o3 = _mm512_add_epi64(o3, _mm512_mul_epu32(s_odd, vc));
                }
            }

            v_bad = _mm512_or_si512(
                v_bad, shamir_avx512_reduce64(e0, o0, v_qinv, v_q));
            v_bad = _mm512_or_si512(
                v_bad, shamir_avx512_reduce64(e1, o1, v_qinv, v_q));
            v_bad = _mm512_or_si512(
                v_bad, shamir_avx512_reduce64(e2, o2, v_qinv, v_q));
            v_bad = _mm512_or_si512(
                v_bad, shamir_avx512_reduce64(e3, o3, v_qinv, v_q));
        }

        for (; r < num_rows; r++) {
            const uint32_t *hm = ctx->H_mont + r * n;
            __m512i e0 = _mm512_setzero_si512();
            __m512i o0 = _mm512_setzero_si512();

            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                __m512i s, vc;
                if (c == 0U) {
                    continue;
                }
                s = _mm512_maskz_loadu_epi32(k_mask, shares[col] + j);
                vc = _mm512_set1_epi64((int64_t)c);
                e0 = _mm512_add_epi64(e0, _mm512_mul_epu32(s, vc));
                o0 = _mm512_add_epi64(
                    o0, _mm512_mul_epu32(_mm512_srli_epi64(s, 32), vc));
            }
            v_bad = _mm512_or_si512(
                v_bad, shamir_avx512_reduce64(e0, o0, v_qinv, v_q));
        }
    }

    bad_or = (uint32_t)_mm512_reduce_or_epi32(v_bad);
    return (bad_or == 0U) ? 1 : 0;
}

int shamir_ntt_check_interp_avx512(uint32_t *out,
                                   const shamir_parity_t *ctx,
                                   const uint32_t *const *shares, size_t m)
{
    _Alignas(64) uint32_t tile[256U * FQ_NTT_TILE_W];
    uint32_t y0_chunk[256];
    const uint32_t *sub_ptrs[SHAMIR_MAX_PARTIES];
    const __m512i v_qinv = _mm512_set1_epi32((int32_t)FQ_QINV);
    const __m512i v_q = _mm512_set1_epi32((int32_t)FQ_Q);
    __m512i v_inv_n;
    __m512i v_bad = _mm512_setzero_si512();
    uint32_t bad_or;
    size_t n, d, ntt_n, base, off, i, u;

    if (ctx == NULL || shares == NULL || !ctx->is_full_ntt ||
        ctx->ntt_inv_tw_mont == NULL) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }
    if (ctx->num_rows == 0U) {
        if (out != NULL) {
            fq_vec_lincomb_avx512(out, ctx->lambda_zero, shares,
                                  ctx->d + 1U, m);
        }
        return 0;
    }

    n = ctx->n;
    d = ctx->d;
    ntt_n = ctx->ntt_n;
    v_inv_n = _mm512_set1_epi64((int64_t)ctx->ntt_inv_n_mont);

    for (base = 0U; base < m; base += 256U) {
        size_t chunk = (m - base < 256U) ? (m - base) : 256U;

        for (i = 0U; i < n; i++) {
            sub_ptrs[i] = shares[i] + base;
        }
        fq_vec_lincomb_avx512(y0_chunk, ctx->ntt_y0_weights, sub_ptrs, n,
                              chunk);

        for (off = 0U; off < chunk; off += FQ_NTT_TILE_W) {
            size_t blk = (chunk - off < FQ_NTT_TILE_W) ? (chunk - off)
                                                       : FQ_NTT_TILE_W;
            __mmask16 k_mask = (blk == FQ_NTT_TILE_W)
                                   ? (__mmask16)0xFFFFU
                                   : (__mmask16)((1U << blk) - 1U);

            _mm512_store_si512((void *)tile, _mm512_maskz_loadu_epi32(
                                                 k_mask, y0_chunk + off));
            for (i = 0U; i < n; i++) {
                _mm512_store_si512(
                    (void *)(tile + (size_t)ctx->ntt_party_bitrev[i] *
                                        FQ_NTT_TILE_W),
                    _mm512_maskz_loadu_epi32(k_mask, sub_ptrs[i] + off));
            }

            fq_ntt_16_stages_avx512(tile, ntt_n, ctx->ntt_inv_tw_mont);

            for (u = d + 1U; u < ntt_n; u++) {
                v_bad = _mm512_or_si512(
                    v_bad, _mm512_load_si512(
                               (const void *)(tile + u * FQ_NTT_TILE_W)));
            }

            if (out != NULL) {
                __m512i c0 = _mm512_load_si512((const void *)tile);
                __m512i e0 = _mm512_mul_epu32(c0, v_inv_n);
                __m512i o0 =
                    _mm512_mul_epu32(_mm512_srli_epi64(c0, 32), v_inv_n);
                __m512i sc = shamir_avx512_reduce64(e0, o0, v_qinv, v_q);
                _mm512_mask_storeu_epi32(out + base + off, k_mask, sc);
            }
        }
    }

    bad_or = (uint32_t)_mm512_reduce_or_epi32(v_bad);
    if (bad_or != 0U) {
        if (out != NULL) {
            memset(out, 0, m * sizeof(uint32_t));
        }
        return -1;
    }
    return 0;
}

#endif /* __x86_64__ */
