/*
 * x86-64 AVX2 vectorized dual-code parity-check kernel (4-row register
 * blocking with lazy 64-bit Montgomery accumulation).
 */

#include "shamir.h"

#if defined(__x86_64__) || defined(_M_X64)

#    include <immintrin.h>
#    include <string.h>

static inline __m256i shamir_avx2_reduce64(__m256i acc_even,
                                           __m256i acc_odd, __m256i v_qinv,
                                           __m256i v_q)
{
    __m256i t_even = _mm256_mul_epi32(acc_even, v_qinv);
    __m256i t_odd = _mm256_mul_epi32(acc_odd, v_qinv);
    __m256i r_even =
        _mm256_sub_epi64(acc_even, _mm256_mul_epi32(t_even, v_q));
    __m256i r_odd =
        _mm256_sub_epi64(acc_odd, _mm256_mul_epi32(t_odd, v_q));
    __m256i r =
        _mm256_blend_epi32(_mm256_srli_epi64(r_even, 32), r_odd, 0xAA);
    __m256i mask = _mm256_srai_epi32(r, 31);
    return _mm256_add_epi32(r, _mm256_and_si256(mask, v_q));
}

int shamir_check_consistent_avx2(const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m)
{
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    __m256i v_bad = _mm256_setzero_si256();
    uint32_t bad_lanes[8];
    uint32_t bad_or = 0U;
    size_t n, num_rows, r, j, col;
    int lane;

    if (ctx == NULL || shares == NULL) {
        return 0;
    }
    if (ctx->num_rows == 0 || m == 0) {
        return 1;
    }

    n = ctx->n;
    num_rows = ctx->num_rows;

    for (j = 0; j + 8 <= m; j += 8) {
        for (r = 0; r + 4 <= num_rows; r += 4) {
            const uint32_t *hm0 = ctx->H_mont + (r + 0U) * n;
            const uint32_t *hm1 = ctx->H_mont + (r + 1U) * n;
            const uint32_t *hm2 = ctx->H_mont + (r + 2U) * n;
            const uint32_t *hm3 = ctx->H_mont + (r + 3U) * n;
            __m256i e0 = _mm256_setzero_si256();
            __m256i o0 = _mm256_setzero_si256();
            __m256i e1 = _mm256_setzero_si256();
            __m256i o1 = _mm256_setzero_si256();
            __m256i e2 = _mm256_setzero_si256();
            __m256i o2 = _mm256_setzero_si256();
            __m256i e3 = _mm256_setzero_si256();
            __m256i o3 = _mm256_setzero_si256();

            for (col = 0; col < n; col++) {
                uint32_t c0 = hm0[col];
                uint32_t c1 = hm1[col];
                uint32_t c2 = hm2[col];
                uint32_t c3 = hm3[col];
                __m256i s_even, s_odd;

                if ((c0 | c1 | c2 | c3) == 0U) {
                    continue;
                }
                s_even =
                    _mm256_loadu_si256((const __m256i *)(shares[col] + j));
                s_odd = _mm256_srli_epi64(s_even, 32);

                if (c0 != 0U) {
                    __m256i vc = _mm256_set1_epi64x((int64_t)c0);
                    e0 =
                        _mm256_add_epi64(e0, _mm256_mul_epu32(s_even, vc));
                    o0 = _mm256_add_epi64(o0, _mm256_mul_epu32(s_odd, vc));
                }
                if (c1 != 0U) {
                    __m256i vc = _mm256_set1_epi64x((int64_t)c1);
                    e1 =
                        _mm256_add_epi64(e1, _mm256_mul_epu32(s_even, vc));
                    o1 = _mm256_add_epi64(o1, _mm256_mul_epu32(s_odd, vc));
                }
                if (c2 != 0U) {
                    __m256i vc = _mm256_set1_epi64x((int64_t)c2);
                    e2 =
                        _mm256_add_epi64(e2, _mm256_mul_epu32(s_even, vc));
                    o2 = _mm256_add_epi64(o2, _mm256_mul_epu32(s_odd, vc));
                }
                if (c3 != 0U) {
                    __m256i vc = _mm256_set1_epi64x((int64_t)c3);
                    e3 =
                        _mm256_add_epi64(e3, _mm256_mul_epu32(s_even, vc));
                    o3 = _mm256_add_epi64(o3, _mm256_mul_epu32(s_odd, vc));
                }
            }

            v_bad = _mm256_or_si256(
                v_bad, shamir_avx2_reduce64(e0, o0, v_qinv, v_q));
            v_bad = _mm256_or_si256(
                v_bad, shamir_avx2_reduce64(e1, o1, v_qinv, v_q));
            v_bad = _mm256_or_si256(
                v_bad, shamir_avx2_reduce64(e2, o2, v_qinv, v_q));
            v_bad = _mm256_or_si256(
                v_bad, shamir_avx2_reduce64(e3, o3, v_qinv, v_q));
        }

        for (; r < num_rows; r++) {
            const uint32_t *hm = ctx->H_mont + r * n;
            __m256i e0 = _mm256_setzero_si256();
            __m256i o0 = _mm256_setzero_si256();

            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                __m256i s, vc;
                if (c == 0U) {
                    continue;
                }
                s = _mm256_loadu_si256((const __m256i *)(shares[col] + j));
                vc = _mm256_set1_epi64x((int64_t)c);
                e0 = _mm256_add_epi64(e0, _mm256_mul_epu32(s, vc));
                o0 = _mm256_add_epi64(
                    o0, _mm256_mul_epu32(_mm256_srli_epi64(s, 32), vc));
            }
            v_bad = _mm256_or_si256(
                v_bad, shamir_avx2_reduce64(e0, o0, v_qinv, v_q));
        }
    }

    _mm256_storeu_si256((__m256i *)bad_lanes, v_bad);
    for (lane = 0; lane < 8; lane++) {
        bad_or |= bad_lanes[lane];
    }

    for (; j < m; j++) {
        for (r = 0; r < num_rows; r++) {
            const uint32_t *hm = ctx->H_mont + r * n;
            int64_t acc = 0;
            for (col = 0; col < n; col++) {
                uint32_t c = hm[col];
                if (c != 0U) {
                    acc += (int64_t)c * (int64_t)shares[col][j];
                }
            }
            bad_or |= fq_montgomery_reduce_canon(acc);
        }
    }

    return (bad_or == 0U) ? 1 : 0;
}

int shamir_ntt_check_interp_avx2(uint32_t *out, const shamir_parity_t *ctx,
                                 const uint32_t *const *shares, size_t m)
{
    _Alignas(64) uint32_t tile[256U * FQ_NTT_TILE_W];
    uint32_t y0_chunk[256];
    const uint32_t *sub_ptrs[SHAMIR_MAX_PARTIES];
    const __m256i v_qinv = _mm256_set1_epi32((int32_t)FQ_QINV);
    const __m256i v_q = _mm256_set1_epi32((int32_t)FQ_Q);
    __m256i v_inv_n;
    __m256i v_bad = _mm256_setzero_si256();
    uint32_t bad_lanes[8];
    uint32_t bad_or = 0U;
    size_t n, d, ntt_n, base, off, i, u, lane;

    if (ctx == NULL || shares == NULL || !ctx->is_full_ntt ||
        ctx->ntt_inv_tw_mont == NULL) {
        return -1;
    }
    if (m == 0U) {
        return 0;
    }
    if (ctx->num_rows == 0U) {
        if (out != NULL) {
            fq_vec_lincomb_avx2(out, ctx->lambda_zero, shares, ctx->d + 1U,
                                m);
        }
        return 0;
    }

    n = ctx->n;
    d = ctx->d;
    ntt_n = ctx->ntt_n;
    v_inv_n = _mm256_set1_epi64x((int64_t)ctx->ntt_inv_n_mont);

    for (base = 0U; base < m; base += 256U) {
        size_t chunk = (m - base < 256U) ? (m - base) : 256U;

        for (i = 0U; i < n; i++) {
            sub_ptrs[i] = shares[i] + base;
        }
        fq_vec_lincomb_avx2(y0_chunk, ctx->ntt_y0_weights, sub_ptrs, n,
                            chunk);

        for (off = 0U; off < chunk; off += FQ_NTT_TILE_W) {
            size_t blk = (chunk - off < FQ_NTT_TILE_W) ? (chunk - off)
                                                       : FQ_NTT_TILE_W;

            if (blk == FQ_NTT_TILE_W) {
                _mm256_store_si256(
                    (__m256i *)tile,
                    _mm256_loadu_si256((const __m256i *)(y0_chunk + off)));
                _mm256_store_si256(
                    (__m256i *)(tile + 8U),
                    _mm256_loadu_si256(
                        (const __m256i *)(y0_chunk + off + 8U)));
                for (i = 0U; i < n; i++) {
                    uint32_t *dst_row =
                        tile +
                        (size_t)ctx->ntt_party_bitrev[i] * FQ_NTT_TILE_W;
                    const uint32_t *src_row = sub_ptrs[i] + off;
                    _mm256_store_si256(
                        (__m256i *)dst_row,
                        _mm256_loadu_si256((const __m256i *)src_row));
                    _mm256_store_si256(
                        (__m256i *)(dst_row + 8U),
                        _mm256_loadu_si256(
                            (const __m256i *)(src_row + 8U)));
                }
            } else {
                memset(tile, 0, ntt_n * FQ_NTT_TILE_W * sizeof(uint32_t));
                memcpy(tile, y0_chunk + off, blk * sizeof(uint32_t));
                for (i = 0U; i < n; i++) {
                    memcpy(tile + (size_t)ctx->ntt_party_bitrev[i] *
                                      FQ_NTT_TILE_W,
                           sub_ptrs[i] + off, blk * sizeof(uint32_t));
                }
            }

            fq_ntt_16_stages_avx2(tile, ntt_n, ctx->ntt_inv_tw_mont);

            for (u = d + 1U; u < ntt_n; u++) {
                const uint32_t *row = tile + u * FQ_NTT_TILE_W;
                v_bad = _mm256_or_si256(
                    v_bad, _mm256_load_si256((const __m256i *)row));
                v_bad = _mm256_or_si256(
                    v_bad, _mm256_load_si256((const __m256i *)(row + 8U)));
            }

            if (out != NULL) {
                __m256i c0 = _mm256_load_si256((const __m256i *)tile);
                __m256i c1 =
                    _mm256_load_si256((const __m256i *)(tile + 8U));
                __m256i sc0 = shamir_avx2_reduce64(
                    _mm256_mul_epu32(c0, v_inv_n),
                    _mm256_mul_epu32(_mm256_srli_epi64(c0, 32), v_inv_n),
                    v_qinv, v_q);
                __m256i sc1 = shamir_avx2_reduce64(
                    _mm256_mul_epu32(c1, v_inv_n),
                    _mm256_mul_epu32(_mm256_srli_epi64(c1, 32), v_inv_n),
                    v_qinv, v_q);
                if (blk == FQ_NTT_TILE_W) {
                    _mm256_storeu_si256((__m256i *)(out + base + off),
                                        sc0);
                    _mm256_storeu_si256((__m256i *)(out + base + off + 8U),
                                        sc1);
                } else {
                    uint32_t sc_tmp[16];
                    _mm256_storeu_si256((__m256i *)sc_tmp, sc0);
                    _mm256_storeu_si256((__m256i *)(sc_tmp + 8U), sc1);
                    for (lane = 0U; lane < blk; lane++) {
                        out[base + off + lane] = sc_tmp[lane];
                    }
                }
            }
        }
    }

    _mm256_storeu_si256((__m256i *)bad_lanes, v_bad);
    for (lane = 0U; lane < 8U; lane++) {
        bad_or |= bad_lanes[lane];
    }
    if (bad_or != 0U) {
        if (out != NULL) {
            memset(out, 0, m * sizeof(uint32_t));
        }
        return -1;
    }
    return 0;
}

#endif /* __x86_64__ */
