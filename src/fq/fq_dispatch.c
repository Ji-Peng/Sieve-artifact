/*
 * Runtime/compile-time dispatch wrappers for F_q vector kernels.
 */

#include <stdlib.h>

#include "fq.h"

void fq_vec_add(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_add_avx512(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_add_avx2(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_add_neon(out, a, b, m);
            return;
#endif
        default:
            fq_vec_add_ref(out, a, b, m);
            return;
    }
}

void fq_vec_sub(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_sub_avx512(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_sub_avx2(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_sub_neon(out, a, b, m);
            return;
#endif
        default:
            fq_vec_sub_ref(out, a, b, m);
            return;
    }
}

void fq_vec_mul(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_mul_avx512(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_mul_avx2(out, a, b, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_mul_neon(out, a, b, m);
            return;
#endif
        default:
            fq_vec_mul_ref(out, a, b, m);
            return;
    }
}

void fq_vec_axpy(uint32_t *y, uint32_t a, const uint32_t *x, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_axpy_avx512(y, a, x, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_axpy_avx2(y, a, x, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_axpy_neon(y, a, x, m);
            return;
#endif
        default:
            fq_vec_axpy_ref(y, a, x, m);
            return;
    }
}

void fq_vec_lincomb(uint32_t *out, const uint32_t *coeffs,
                    const uint32_t *const *vecs, size_t k, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_lincomb_avx512(out, coeffs, vecs, k, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_lincomb_avx2(out, coeffs, vecs, k, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_lincomb_neon(out, coeffs, vecs, k, m);
            return;
#endif
        default:
            fq_vec_lincomb_ref(out, coeffs, vecs, k, m);
            return;
    }
}

uint32_t fq_vec_dot(const uint32_t *a, const uint32_t *b, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            return fq_vec_dot_avx512(a, b, m);
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            return fq_vec_dot_avx2(a, b, m);
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            return fq_vec_dot_neon(a, b, m);
#endif
        default:
            return fq_vec_dot_ref(a, b, m);
    }
}

void fq_vec_dot4(uint32_t out[4], const uint32_t *const f_c[4],
                 const uint32_t *g_fq, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_dot4_avx512(out, f_c, g_fq, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_dot4_avx2(out, f_c, g_fq, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_dot4_neon(out, f_c, g_fq, m);
            return;
#endif
        default:
            fq_vec_dot4_ref(out, f_c, g_fq, m);
            return;
    }
}

void fq4_vec_dot_soa(uint32_t out[4], const uint32_t *const f_c[4],
                     const uint32_t *const g_c[4], size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_vec_dot_soa_avx512(out, f_c, g_c, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_vec_dot_soa_avx2(out, f_c, g_c, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_vec_dot_soa_neon(out, f_c, g_c, m);
            return;
#endif
        default:
            fq4_vec_dot_soa_ref(out, f_c, g_c, m);
            return;
    }
}

void fq4_pow_dot_fq(uint32_t out[4], const uint32_t start_pow[4],
                    const uint32_t step_coin[4], const uint32_t *vec,
                    size_t m, uint32_t next_pow_out[4])
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_pow_dot_fq_avx512(out, start_pow, step_coin, vec, m,
                                  next_pow_out);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_pow_dot_fq_avx2(out, start_pow, step_coin, vec, m,
                                next_pow_out);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_pow_dot_fq_neon(out, start_pow, step_coin, vec, m,
                                next_pow_out);
            return;
#endif
        default:
            fq4_pow_dot_fq_ref(out, start_pow, step_coin, vec, m,
                               next_pow_out);
            return;
    }
}

void fq4_delin_scalars(uint32_t *x_out[4], uint32_t z_out[4],
                       const uint32_t start_pow[4],
                       const uint32_t step_coin[4], const uint32_t *x_in,
                       const uint32_t *z_in, size_t m,
                       uint32_t next_pow_out[4])
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_delin_scalars_avx512(x_out, z_out, start_pow, step_coin,
                                     x_in, z_in, m, next_pow_out);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_delin_scalars_avx2(x_out, z_out, start_pow, step_coin,
                                   x_in, z_in, m, next_pow_out);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_delin_scalars_neon(x_out, z_out, start_pow, step_coin,
                                   x_in, z_in, m, next_pow_out);
            return;
#endif
        default:
            fq4_delin_scalars_ref(x_out, z_out, start_pow, step_coin, x_in,
                                  z_in, m, next_pow_out);
            return;
    }
}

void fq_ntt_16_stages(uint32_t *tile, size_t n_slots,
                      const uint32_t *twiddles_mont)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_ntt_16_stages_avx512(tile, n_slots, twiddles_mont);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_ntt_16_stages_avx2(tile, n_slots, twiddles_mont);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_ntt_16_stages_neon(tile, n_slots, twiddles_mont);
            return;
#endif
        default:
            fq_ntt_16_stages_ref(tile, n_slots, twiddles_mont);
            return;
    }
}

void fq_vec_pow_512_1023(uint32_t *r0_out, uint32_t *t0_out,
                         const uint32_t *v_in, size_t m)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_vec_pow_512_1023_avx512(r0_out, t0_out, v_in, m);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_vec_pow_512_1023_avx2(r0_out, t0_out, v_in, m);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_vec_pow_512_1023_neon(r0_out, t0_out, v_in, m);
            return;
#endif
        default:
            fq_vec_pow_512_1023_ref(r0_out, t0_out, v_in, m);
            return;
    }
}

void fq_ntt_16_scale_twist(uint32_t *coeffs_dst, size_t dst_stride,
                           uint32_t *twisted_br_out,
                           const uint32_t *intt_tile, size_t kappa,
                           size_t valid_w, uint32_t inv_kappa_mont,
                           const uint32_t *twist_mont,
                           const size_t *bitrev)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_ntt_16_scale_twist_avx512(
                coeffs_dst, dst_stride, twisted_br_out, intt_tile, kappa,
                valid_w, inv_kappa_mont, twist_mont, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_ntt_16_scale_twist_avx2(
                coeffs_dst, dst_stride, twisted_br_out, intt_tile, kappa,
                valid_w, inv_kappa_mont, twist_mont, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_ntt_16_scale_twist_neon(
                coeffs_dst, dst_stride, twisted_br_out, intt_tile, kappa,
                valid_w, inv_kappa_mont, twist_mont, bitrev);
            return;
#endif
        default:
            fq_ntt_16_scale_twist_ref(
                coeffs_dst, dst_stride, twisted_br_out, intt_tile, kappa,
                valid_w, inv_kappa_mont, twist_mont, bitrev);
            return;
    }
}

void fq4_tile16_acc_fq(uint64_t *acc_buf, const uint32_t *const tx[4],
                       const uint32_t *ty, size_t num_u, size_t valid_w)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_acc_fq_avx512(acc_buf, tx, ty, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_acc_fq_avx2(acc_buf, tx, ty, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_acc_fq_neon(acc_buf, tx, ty, num_u, valid_w);
            return;
#endif
        default:
            fq4_tile16_acc_fq_ref(acc_buf, tx, ty, num_u, valid_w);
            return;
    }
}

void fq4_tile16_flush(uint32_t *local_c_flat, uint64_t *acc_buf,
                      size_t num_u)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_flush_avx512(local_c_flat, acc_buf, num_u);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_flush_avx2(local_c_flat, acc_buf, num_u);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_flush_neon(local_c_flat, acc_buf, num_u);
            return;
#endif
        default:
            fq4_tile16_flush_ref(local_c_flat, acc_buf, num_u);
            return;
    }
}

void fq4_tile16_coset_acc(uint64_t *acc4, const uint32_t *const tx[4],
                          const uint32_t *ty, size_t num_u, size_t valid_w)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_coset_acc_avx512(acc4, tx, ty, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_coset_acc_avx2(acc4, tx, ty, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_coset_acc_neon(acc4, tx, ty, num_u, valid_w);
            return;
#endif
        default:
            fq4_tile16_coset_acc_ref(acc4, tx, ty, num_u, valid_w);
            return;
    }
}

void fq4_tile16_acc4_flush(uint32_t *dst_flat, uint64_t *acc4,
                           size_t num_u)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_acc4_flush_avx512(dst_flat, acc4, num_u);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_acc4_flush_avx2(dst_flat, acc4, num_u);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_acc4_flush_neon(dst_flat, acc4, num_u);
            return;
#endif
        default:
            fq4_tile16_acc4_flush_ref(dst_flat, acc4, num_u);
            return;
    }
}

void fq4_tile16_sub_scalar_acc(uint64_t *const *acc4_reps,
                               const uint32_t *const *r_lanes_reps,
                               size_t num_reps, const uint32_t *x_tile,
                               size_t x_stride, const uint32_t *y_tile,
                               size_t y_stride, size_t num_u,
                               size_t valid_w)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_sub_scalar_acc_avx512(
                acc4_reps, r_lanes_reps, num_reps, x_tile, x_stride,
                y_tile, y_stride, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_sub_scalar_acc_avx2(
                acc4_reps, r_lanes_reps, num_reps, x_tile, x_stride,
                y_tile, y_stride, num_u, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_sub_scalar_acc_neon(
                acc4_reps, r_lanes_reps, num_reps, x_tile, x_stride,
                y_tile, y_stride, num_u, valid_w);
            return;
#endif
        default:
            fq4_tile16_sub_scalar_acc_ref(
                acc4_reps, r_lanes_reps, num_reps, x_tile, x_stride,
                y_tile, y_stride, num_u, valid_w);
            return;
    }
}

void fq4_tile16_delin_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                         size_t x_stride, size_t full_rows, size_t valid_w,
                         const uint32_t r_lane_in[64],
                         const uint32_t step_rho[4], const size_t *bitrev)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_delin_br_avx512(twork_br, x_tile, x_stride,
                                       full_rows, valid_w, r_lane_in,
                                       step_rho, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_delin_br_avx2(twork_br, x_tile, x_stride, full_rows,
                                     valid_w, r_lane_in, step_rho, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_delin_br_neon(twork_br, x_tile, x_stride, full_rows,
                                     valid_w, r_lane_in, step_rho, bitrev);
            return;
#endif
        default:
            fq4_tile16_delin_br_ref(twork_br, x_tile, x_stride, full_rows,
                                    valid_w, r_lane_in, step_rho, bitrev);
            return;
    }
}

void fq4_tile16_rowscale_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                            size_t x_stride, size_t num_rows,
                            size_t valid_w, const uint8_t *row_uniform,
                            const uint32_t *row_rpow4,
                            const size_t *bitrev)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_rowscale_br_avx512(twork_br, x_tile, x_stride,
                                          num_rows, valid_w, row_uniform,
                                          row_rpow4, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_rowscale_br_avx2(twork_br, x_tile, x_stride,
                                        num_rows, valid_w, row_uniform,
                                        row_rpow4, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_rowscale_br_neon(twork_br, x_tile, x_stride,
                                        num_rows, valid_w, row_uniform,
                                        row_rpow4, bitrev);
            return;
#endif
        default:
            fq4_tile16_rowscale_br_ref(twork_br, x_tile, x_stride,
                                       num_rows, valid_w, row_uniform,
                                       row_rpow4, bitrev);
            return;
    }
}

void fq_tile16_fold_multi(uint32_t *const *outs, size_t out_offset,
                          const uint32_t *weights, size_t weight_stride,
                          size_t num_outs, const uint32_t *tile,
                          size_t tile_stride, size_t num_rows,
                          size_t valid_w)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq_tile16_fold_multi_avx512(outs, out_offset, weights,
                                        weight_stride, num_outs, tile,
                                        tile_stride, num_rows, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq_tile16_fold_multi_avx2(outs, out_offset, weights,
                                      weight_stride, num_outs, tile,
                                      tile_stride, num_rows, valid_w);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq_tile16_fold_multi_neon(outs, out_offset, weights,
                                      weight_stride, num_outs, tile,
                                      tile_stride, num_rows, valid_w);
            return;
#endif
        default:
            fq_tile16_fold_multi_ref(outs, out_offset, weights,
                                     weight_stride, num_outs, tile,
                                     tile_stride, num_rows, valid_w);
            return;
    }
}

void fq4_tile16_tabscale_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                            size_t x_stride, size_t num_rows,
                            size_t valid_w, const uint32_t *wtab,
                            const size_t *bitrev)
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_tile16_tabscale_br_avx512(twork_br, x_tile, x_stride,
                                          num_rows, valid_w, wtab, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_tile16_tabscale_br_avx2(twork_br, x_tile, x_stride,
                                        num_rows, valid_w, wtab, bitrev);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_tile16_tabscale_br_neon(twork_br, x_tile, x_stride,
                                        num_rows, valid_w, wtab, bitrev);
            return;
#endif
        default:
            fq4_tile16_tabscale_br_ref(twork_br, x_tile, x_stride,
                                       num_rows, valid_w, wtab, bitrev);
            return;
    }
}

void fq4_vec_mulc_add(uint32_t *dst, const uint32_t *src, size_t m,
                      const uint32_t cmat[16])
{
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            fq4_vec_mulc_add_avx512(dst, src, m, cmat);
            return;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            fq4_vec_mulc_add_avx2(dst, src, m, cmat);
            return;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            fq4_vec_mulc_add_neon(dst, src, m, cmat);
            return;
#endif
        default:
            fq4_vec_mulc_add_ref(dst, src, m, cmat);
            return;
    }
}

void fq_ntt_16_stages_twist(uint32_t *tile, size_t n_slots,
                            const uint32_t *twiddles_mont,
                            const fq_ntt_twist_t *tw)
{
    /* Each SIMD kernel returns nonzero when it does not handle the size
       (or the fused form is switched off); then the separate passes run.
       SIEVE_TWIST_PLAIN=1 always uses the separate passes. */
    static int plain = -1;
    if (plain < 0) {
        const char *env = getenv("SIEVE_TWIST_PLAIN");
        plain = (env != NULL && env[0] == '1') ? 1 : 0;
    }
    if (plain) {
        goto separate;
    }
    switch (sieve_get_backend()) {
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX512:
            if (fq_ntt_16_stages_twist_avx512(tile, n_slots, twiddles_mont,
                                              tw) == 0) {
                return;
            }
            break;
#endif
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
        case SIEVE_BACKEND_AVX2:
            if (fq_ntt_16_stages_twist_avx2(tile, n_slots, twiddles_mont,
                                            tw) == 0) {
                return;
            }
            break;
#endif
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        case SIEVE_BACKEND_NEON:
            if (fq_ntt_16_stages_twist_neon(tile, n_slots, twiddles_mont,
                                            tw) == 0) {
                return;
            }
            break;
#endif
        default:
            fq_ntt_16_stages_twist_ref(tile, n_slots, twiddles_mont, tw);
            return;
    }
separate:
    fq_ntt_16_stages(tile, n_slots, twiddles_mont);
    /*
     * With inverse factor R (Montgomery one) the combined constant of
     * fq_ntt_16_scale_twist is the row constant itself.
     */
    fq_ntt_16_scale_twist(NULL, 0U, tw->dst_br, tile, n_slots, tw->valid_w,
                          FQ_R_MOD_Q, tw->row_mont, tw->bitrev);
}
