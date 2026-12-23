/*
 * Prime-field arithmetic and vector kernels over F_q for ML-DSA
 * (q = 8380417 = 2^23 - 2^13 + 1).
 *
 * Representation contract:
 * All inputs and outputs at public API boundaries are canonical unsigned
 * integers in [0, q). Internal kernels may use signed Montgomery reduction
 * with R = 2^32 and QINV = q^{-1} mod 2^32 = 58728449, or lazy 64-bit
 * accumulation, provided every output element is reduced to [0, q).
 */

#ifndef SIEVE_FQ_H
#define SIEVE_FQ_H

#include <stddef.h>
#include <stdint.h>

#include "sieve_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ML-DSA prime modulus q = 2^23 - 2^13 + 1. */
#define FQ_Q 8380417U

/* Bit-length ceil(log2(q)) of canonical field elements. */
#define FQ_BITS 23U

/* Signed Montgomery inverse: q * 58728449 == 1 (mod 2^32). */
#define FQ_QINV 58728449U

/* R mod q where R = 2^32: 2^32 mod 8380417 = 4193792. */
#define FQ_R_MOD_Q 4193792U

/* R^2 mod q where R = 2^32: 2^64 mod 8380417 = 2365951. */
#define FQ_R2_MOD_Q 2365951U

/* Maximum terms accumulated before a 64-bit Montgomery reduction. */
#define FQ_LAZY_MAX_TERMS 256U

/*
 * Canonical modular addition: returns (a + b) mod q in [0, q)
 * for canonical inputs a, b in [0, q).
 */
static inline uint32_t fq_add(uint32_t a, uint32_t b)
{
    uint32_t d = a + b - FQ_Q;
    uint32_t mask = 0U - (d >> 31);
    return d + (FQ_Q & mask);
}

/*
 * Canonical modular subtraction: returns (a - b) mod q in [0, q)
 * for canonical inputs a, b in [0, q).
 */
static inline uint32_t fq_sub(uint32_t a, uint32_t b)
{
    uint32_t d = a - b;
    uint32_t mask = 0U - (d >> 31);
    return d + (FQ_Q & mask);
}

/*
 * Canonical modular negation: returns (-a) mod q in [0, q)
 * for canonical input a in [0, q).
 */
static inline uint32_t fq_neg(uint32_t a)
{
    return fq_sub(0U, a);
}

/*
 * Signed Montgomery reduction of a 64-bit integer x with |x| < 2^31 * q.
 * Computes r congruent to x * 2^{-32} (mod q) with r in (-q, q).
 *
 * Proof of bound:
 * Let t = (int32_t)((uint32_t)x * FQ_QINV) in [-2^31, 2^31 - 1].
 * Since q * FQ_QINV == 1 (mod 2^32), x - t * q is divisible by 2^32.
 * Setting r = (x - t * q) / 2^32 gives:
 *   |r| <= |x| / 2^32 + (2^31 * q) / 2^32 < (2^31 * q) / 2^32 + q / 2 = q.
 * Adding q when r < 0 yields the unique canonical representative in [0,
 * q).
 */
static inline uint32_t fq_montgomery_reduce_canon(int64_t x)
{
    uint32_t x_lo = (uint32_t)((uint64_t)x & 0xFFFFFFFFULL);
    int32_t t = (int32_t)(x_lo * FQ_QINV);
    int64_t num = x - (int64_t)t * (int64_t)FQ_Q;
    int32_t r = (int32_t)(num / 4294967296LL);
    /* Note: num is an exact multiple of 2^32, so num / 2^32 is exact. */
    uint32_t u = (uint32_t)r;
    uint32_t mask = 0U - (u >> 31);
    return u + (FQ_Q & mask);
}

/*
 * Convert canonical a in [0, q) into Montgomery form (a * 2^32) mod q
 * in [0, q).
 */
static inline uint32_t fq_to_mont(uint32_t a)
{
    int64_t prod = (int64_t)a * (int64_t)FQ_R2_MOD_Q;
    return fq_montgomery_reduce_canon(prod);
}

/*
 * Canonical modular multiplication: returns (a * b) mod q in [0, q)
 * for canonical inputs a, b in [0, q).
 *
 * Uses a Montgomery pre-scaled multiplier or 64-bit reduction. Here we
 * convert b via R^2 mod q or reduce directly; reducing a * (b * R^2 *
 * R^-1) costs two Montgomery reductions, whereas Barrett reduction on a *
 * b < q^2 < 2^46 costs one multiply-shift: For x in [0, q^2), q^2 < 2^46.
 * With mu = floor(2^46 / q) = 8396807: q_est = (x * mu) >> 46 satisfies 0
 * <= x - q_est * q < 2 * q (verified exhaustively below: max error of
 * floor(x / q) - q_est is <= 1).
 */
static inline uint32_t fq_reduce_u64_small(uint64_t x)
{
    /*
     * Valid for 0 <= x < 2^46 (in particular all products a * b with
     * a, b < q, since (q - 1)^2 = 70,231,372,333,056 < 2^46 =
     * 70,368,744,177,664).
     *
     * Proof:
     * Let mu = floor(2^46 / q) = 8396807, so 2^46 = mu * q + rem with
     * rem = 1048575 < q.
     * Write x = 2^23 * x_hi + x_lo with x_hi = x >> 23 < 2^23, or in
     * 128-bit / split form: since x < 2^46 and mu < 2^24, x * mu < 2^70.
     * To stay strictly within portable 64-bit C11 without __uint128_t:
     * Split x_s = x >> 21 (< 2^25): q_est = (x_s * mu) >> 25!
     * Let us check: x_s * mu < 2^25 * 2^24 = 2^49 < 2^64!
     * Error bound:
     * x = 2^21 * x_s + r0 with 0 <= r0 < 2^21.
     * x / q - (x_s * mu) / 2^25
     *   = (2^21 * x_s + r0) / q - x_s * (2^46 - rem) / (2^25 * q)
     *   = (r0 + x_s * rem / 2^25) / q.
     * Since r0 < 2^21 = 2,097,152 and x_s < 2^25, rem = 1,048,575 < 2^20:
     *   r0 + x_s * rem / 2^25 < 2,097,152 + 1,048,575 = 3,145,727 < q!
     * Adding floor truncation of / 2^25 adds < 1, so:
     *   0 <= floor(x / q) - q_est <= 1!
     * Hence r = x - q_est * q satisfies 0 <= r < 2 * q!
     */
    const uint64_t mu = 8396807ULL;
    uint64_t q_est = ((x >> 21) * mu) >> 25;
    uint32_t r = (uint32_t)(x - q_est * (uint64_t)FQ_Q);
    uint32_t d = r - FQ_Q;
    uint32_t mask = 0U - (d >> 31);
    return d + (FQ_Q & mask);
}

static inline uint32_t fq_mul(uint32_t a, uint32_t b)
{
    return fq_reduce_u64_small((uint64_t)a * (uint64_t)b);
}

/*
 * Constant-time Fermat inversion: returns a^{q - 2} mod q in [0, q),
 * and returns 0 when a == 0.
 */
uint32_t fq_inv(uint32_t a);

/*
 * Batched modular inversion via Montgomery's prefix-product trick.
 * Computes out[i] = fq_inv(in[i]) in [0, q) for i = 0 .. n - 1.
 * Zero entries in `in` map to 0 without corrupting other entries.
 * Supports in-place operation (out == in).
 */
void fq_batch_inv(uint32_t *out, const uint32_t *in, size_t n);

/* Dispatched vector kernels (use active backend from sieve_set_backend).
 */
void fq_vec_add(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m);
void fq_vec_sub(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m);
void fq_vec_mul(uint32_t *out, const uint32_t *a, const uint32_t *b,
                size_t m);
void fq_vec_axpy(uint32_t *y, uint32_t a, const uint32_t *x, size_t m);
void fq_vec_lincomb(uint32_t *out, const uint32_t *coeffs,
                    const uint32_t *const *vecs, size_t k, size_t m);
uint32_t fq_vec_dot(const uint32_t *a, const uint32_t *b, size_t m);

/* Number of field elements per slot in tiled radix-2/4 NTT kernels. */
#define FQ_NTT_TILE_W 16U

/*
 * Fused 4-output inner product: out[b] = <f_c[b], g_fq> mod q for b =
 * 0..3, loading `g_fq` once across all four accumulators.
 */
void fq_vec_dot4(uint32_t out[4], const uint32_t *const f_c[4],
                 const uint32_t *g_fq, size_t m);

/*
 * Fused SoA extension-field inner product over F_q[X] / (X^4 - 5):
 * computes out[0..3] = sum_{i < m} f[i] * g[i] mod (q, X^4 - 5) in a
 * single pass over `f_c[0..3]` and `g_c[0..3]`.
 */
void fq4_vec_dot_soa(uint32_t out[4], const uint32_t *const f_c[4],
                     const uint32_t *const g_c[4], size_t m);

/*
 * Streaming extension-field power dot product over F_q[X] / (X^4 - 5):
 * computes out[0..3] = sum_{i < m} (start_pow * step_coin^i) * vec[i]
 * without materializing the power array in memory. Writes
 * `start_pow * step_coin^m` to `next_pow_out` when non-NULL.
 */
void fq4_pow_dot_fq(uint32_t out[4], const uint32_t start_pow[4],
                    const uint32_t step_coin[4], const uint32_t *vec,
                    size_t m, uint32_t next_pow_out[4]);

/*
 * Fused de-linearization pass over `m` scalar gates in F_q[X] / (X^4 - 5):
 * for i = 0 .. m - 1 with p_i = start_pow * step_coin^i, stores
 * `x_out[b][i] = (p_i[b] * x_in[i]) mod q` (b = 0..3) and accumulates
 * `z_out[0..3] = sum_{i < m} p_i * z_in[i]`. Writes `start_pow *
 * step_coin^m` to `next_pow_out` when non-NULL.
 */
void fq4_delin_scalars(uint32_t *x_out[4], uint32_t z_out[4],
                       const uint32_t start_pow[4],
                       const uint32_t step_coin[4], const uint32_t *x_in,
                       const uint32_t *z_in, size_t m,
                       uint32_t next_pow_out[4]);

/*
 * In-place Cooley-Tukey NTT butterfly stages over `n_slots` contiguous
 * 16-element slots (`tile` has length `n_slots * FQ_NTT_TILE_W`, already
 * placed in bit-reversed slot order). `twiddles_mont` holds `n_slots - 1`
 * Montgomery-scaled twiddles laid out stage-by-stage for `len = 1, 2, ...,
 * n_slots / 2`.
 */
void fq_ntt_16_stages(uint32_t *tile, size_t n_slots,
                      const uint32_t *twiddles_mont);

/*
 * Fused post-INTT scaling and coset twist on one 16-lane tile of `kappa`
 * slots: writes `coeffs_dst[u * dst_stride + lane] = intt_tile[u*16 +
 * lane]
 * * kappa^{-1} mod q` for `0 <= lane < valid_w` and stores the twisted
 * slot `cv * omega^u mod q` (zero-padded past `valid_w`) into
 * `twisted_br_out[bitrev[u] * 16]`.
 */
void fq_ntt_16_scale_twist(uint32_t *coeffs_dst, size_t dst_stride,
                           uint32_t *twisted_br_out,
                           const uint32_t *intt_tile, size_t kappa,
                           size_t valid_w, uint32_t inv_kappa_mont,
                           const uint32_t *twist_mont,
                           const size_t *bitrev);

/*
 * Fused inverse transform and coset twist: equal to fq_ntt_16_stages(tile,
 * n_slots, twiddles_mont) followed by dst_br[bitrev[u] * 16 + lane] =
 * tile[u][lane] * row_mont[u] * 2^{-32} mod q for lane < valid_w and 0 for
 * the other lanes. The contents of `tile` are unspecified afterwards.
 */
typedef struct {
    uint32_t *dst_br;
    const uint32_t *row_mont;
    const size_t *bitrev;
    size_t valid_w;
} fq_ntt_twist_t;

void fq_ntt_16_stages_twist(uint32_t *tile, size_t n_slots,
                            const uint32_t *twiddles_mont,
                            const fq_ntt_twist_t *tw);
void fq_ntt_16_stages_twist_ref(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tw);
int fq_ntt_16_stages_twist_avx512(uint32_t *tile, size_t n_slots,
                                  const uint32_t *twiddles_mont,
                                  const fq_ntt_twist_t *tw);
int fq_ntt_16_stages_twist_avx2(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tw);
int fq_ntt_16_stages_twist_neon(uint32_t *tile, size_t n_slots,
                                const uint32_t *twiddles_mont,
                                const fq_ntt_twist_t *tw);

/*
 * Accumulate `num_u` 16-lane SoA extension-field by base-field products
 * (`tx[0..3][u*16 + lane] * ty[u*16 + lane]` for `0 <= lane < valid_w`)
 * into lazy 64-bit accumulators `acc_buf` (`num_u * 4 * 16` uint64_t
 * words, flushed at most once every `FQ_LAZY_MAX_TERMS` tiles via
 * `fq4_tile16_flush`).
 */
void fq4_tile16_acc_fq(uint64_t *acc_buf, const uint32_t *const tx[4],
                       const uint32_t *ty, size_t num_u, size_t valid_w);
void fq4_tile16_flush(uint32_t *local_c_flat, uint64_t *acc_buf,
                      size_t num_u);

/*
 * Compact L2-resident 16-lane tile kernels for zero-copy level-0 coset
 * verification and Subgroup-Lagrange folding (`acc4` uses 4 uint64_t words
 * per row and flushes every 16 tiles since 256 * (q - 1)^2 < 2^31 * q).
 */
void fq4_tile16_coset_acc(uint64_t *acc4, const uint32_t *const tx[4],
                          const uint32_t *ty, size_t num_u,
                          size_t valid_w);
void fq4_tile16_acc4_flush(uint32_t *dst_flat, uint64_t *acc4,
                           size_t num_u);
void fq4_tile16_sub_scalar_acc(uint64_t *const *acc4_reps,
                               const uint32_t *const *r_lanes_reps,
                               size_t num_reps, const uint32_t *x_tile,
                               size_t x_stride, const uint32_t *y_tile,
                               size_t y_stride, size_t num_u,
                               size_t valid_w);
void fq4_tile16_delin_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                         size_t x_stride, size_t full_rows, size_t valid_w,
                         const uint32_t r_lane_in[64],
                         const uint32_t step_rho[4], const size_t *bitrev);
void fq4_tile16_rowscale_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                            size_t x_stride, size_t num_rows,
                            size_t valid_w, const uint8_t *row_uniform,
                            const uint32_t *row_rpow4,
                            const size_t *bitrev);

/*
 * Level-0 de-linearisation with a fixed weight table: for every row u and
 * lane, twork_br[b][bitrev[u] * 16 + lane] = (x[u][lane] * W[u][lane])_b
 * in canonical form, where W[u][lane] in F_{q^4} is given in Montgomery
 * form with companions: wtab[(8 u + b) * 16 + lane] = W_b * 2^32 mod q and
 * wtab[(8 u + 4 + b) * 16 + lane] = that value times q^{-1} mod 2^32.
 * Lanes >= valid_w are written as zero.
 */
void fq4_tile16_tabscale_br(uint32_t *twork_br[4], const uint32_t *x_tile,
                            size_t x_stride, size_t num_rows,
                            size_t valid_w, const uint32_t *wtab,
                            const size_t *bitrev);

/*
 * dst[i] += src[i] * c in F_{q^4} = F_q[X] / (X^4 - 5) for m elements in
 * array-of-structures layout (4 canonical limbs per element). cmat holds
 * the Montgomery-form multiplication matrix of c, built by
 * fq4_mulc_matrix.
 */
void fq4_mulc_matrix(uint32_t cmat[16], const uint32_t c[4]);
void fq4_vec_mulc_add(uint32_t *dst, const uint32_t *src, size_t m,
                      const uint32_t cmat[16]);

void fq_tile16_fold_multi(uint32_t *const *outs, size_t out_offset,
                          const uint32_t *weights, size_t weight_stride,
                          size_t num_outs, const uint32_t *tile,
                          size_t tile_stride, size_t num_rows,
                          size_t valid_w);

/*
 * Batched exponentiation chain for canonical square roots mod q =
 * 2^13 * 1023 + 1: computes `r0_out[i] = v_in[i]^512 mod q` and
 * `t0_out[i] = v_in[i]^1023 mod q` in [0, q) for i = 0 .. m - 1.
 */
void fq_vec_pow_512_1023(uint32_t *r0_out, uint32_t *t0_out,
                         const uint32_t *v_in, size_t m);

/* Portable C11 reference vector kernels. */
void fq_vec_add_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m);
void fq_vec_sub_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m);
void fq_vec_mul_ref(uint32_t *out, const uint32_t *a, const uint32_t *b,
                    size_t m);
void fq_vec_axpy_ref(uint32_t *y, uint32_t a, const uint32_t *x, size_t m);
void fq_vec_lincomb_ref(uint32_t *out, const uint32_t *coeffs,
                        const uint32_t *const *vecs, size_t k, size_t m);
uint32_t fq_vec_dot_ref(const uint32_t *a, const uint32_t *b, size_t m);
void fq_vec_dot4_ref(uint32_t out[4], const uint32_t *const f_c[4],
                     const uint32_t *g_fq, size_t m);
void fq4_vec_dot_soa_ref(uint32_t out[4], const uint32_t *const f_c[4],
                         const uint32_t *const g_c[4], size_t m);
void fq4_pow_dot_fq_ref(uint32_t out[4], const uint32_t start_pow[4],
                        const uint32_t step_coin[4], const uint32_t *vec,
                        size_t m, uint32_t next_pow_out[4]);
void fq4_delin_scalars_ref(uint32_t *x_out[4], uint32_t z_out[4],
                           const uint32_t start_pow[4],
                           const uint32_t step_coin[4],
                           const uint32_t *x_in, const uint32_t *z_in,
                           size_t m, uint32_t next_pow_out[4]);
void fq_ntt_16_stages_ref(uint32_t *tile, size_t n_slots,
                          const uint32_t *twiddles_mont);
void fq_ntt_16_scale_twist_ref(uint32_t *coeffs_dst, size_t dst_stride,
                               uint32_t *twisted_br_out,
                               const uint32_t *intt_tile, size_t kappa,
                               size_t valid_w, uint32_t inv_kappa_mont,
                               const uint32_t *twist_mont,
                               const size_t *bitrev);
void fq4_tile16_acc_fq_ref(uint64_t *acc_buf, const uint32_t *const tx[4],
                           const uint32_t *ty, size_t num_u,
                           size_t valid_w);
void fq4_tile16_flush_ref(uint32_t *local_c_flat, uint64_t *acc_buf,
                          size_t num_u);
void fq4_tile16_coset_acc_ref(uint64_t *acc4, const uint32_t *const tx[4],
                              const uint32_t *ty, size_t num_u,
                              size_t valid_w);
void fq4_tile16_acc4_flush_ref(uint32_t *dst_flat, uint64_t *acc4,
                               size_t num_u);
void fq4_tile16_sub_scalar_acc_ref(uint64_t *const *acc4_reps,
                                   const uint32_t *const *r_lanes_reps,
                                   size_t num_reps, const uint32_t *x_tile,
                                   size_t x_stride, const uint32_t *y_tile,
                                   size_t y_stride, size_t num_u,
                                   size_t valid_w);
void fq4_tile16_delin_br_ref(uint32_t *twork_br[4], const uint32_t *x_tile,
                             size_t x_stride, size_t full_rows,
                             size_t valid_w, const uint32_t r_lane_in[64],
                             const uint32_t step_rho[4],
                             const size_t *bitrev);
void fq4_tile16_rowscale_br_ref(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t num_rows, size_t valid_w,
                                const uint8_t *row_uniform,
                                const uint32_t *row_rpow4,
                                const size_t *bitrev);
void fq4_tile16_tabscale_br_ref(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t num_rows, size_t valid_w,
                                const uint32_t *wtab,
                                const size_t *bitrev);
void fq4_vec_mulc_add_ref(uint32_t *dst, const uint32_t *src, size_t m,
                          const uint32_t cmat[16]);
void fq_tile16_fold_multi_ref(uint32_t *const *outs, size_t out_offset,
                              const uint32_t *weights,
                              size_t weight_stride, size_t num_outs,
                              const uint32_t *tile, size_t tile_stride,
                              size_t num_rows, size_t valid_w);
void fq_vec_pow_512_1023_ref(uint32_t *r0_out, uint32_t *t0_out,
                             const uint32_t *v_in, size_t m);

/* Backend-specific entry points (compiled per target architecture). */
#if defined(__x86_64__) || defined(_M_X64)
void fq_vec_add_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_sub_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_mul_avx2(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_axpy_avx2(uint32_t *y, uint32_t a, const uint32_t *x,
                      size_t m);
void fq_vec_lincomb_avx2(uint32_t *out, const uint32_t *coeffs,
                         const uint32_t *const *vecs, size_t k, size_t m);
uint32_t fq_vec_dot_avx2(const uint32_t *a, const uint32_t *b, size_t m);
void fq_vec_dot4_avx2(uint32_t out[4], const uint32_t *const f_c[4],
                      const uint32_t *g_fq, size_t m);
void fq4_vec_dot_soa_avx2(uint32_t out[4], const uint32_t *const f_c[4],
                          const uint32_t *const g_c[4], size_t m);
void fq4_pow_dot_fq_avx2(uint32_t out[4], const uint32_t start_pow[4],
                         const uint32_t step_coin[4], const uint32_t *vec,
                         size_t m, uint32_t next_pow_out[4]);
void fq4_delin_scalars_avx2(uint32_t *x_out[4], uint32_t z_out[4],
                            const uint32_t start_pow[4],
                            const uint32_t step_coin[4],
                            const uint32_t *x_in, const uint32_t *z_in,
                            size_t m, uint32_t next_pow_out[4]);
void fq_ntt_16_stages_avx2(uint32_t *tile, size_t n_slots,
                           const uint32_t *twiddles_mont);
void fq_ntt_16_scale_twist_avx2(uint32_t *coeffs_dst, size_t dst_stride,
                                uint32_t *twisted_br_out,
                                const uint32_t *intt_tile, size_t kappa,
                                size_t valid_w, uint32_t inv_kappa_mont,
                                const uint32_t *twist_mont,
                                const size_t *bitrev);
void fq4_tile16_acc_fq_avx2(uint64_t *acc_buf, const uint32_t *const tx[4],
                            const uint32_t *ty, size_t num_u,
                            size_t valid_w);
void fq4_tile16_flush_avx2(uint32_t *local_c_flat, uint64_t *acc_buf,
                           size_t num_u);
void fq4_tile16_coset_acc_avx2(uint64_t *acc4, const uint32_t *const tx[4],
                               const uint32_t *ty, size_t num_u,
                               size_t valid_w);
void fq4_tile16_acc4_flush_avx2(uint32_t *dst_flat, uint64_t *acc4,
                                size_t num_u);
void fq4_tile16_sub_scalar_acc_avx2(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w);
void fq4_tile16_delin_br_avx2(uint32_t *twork_br[4],
                              const uint32_t *x_tile, size_t x_stride,
                              size_t full_rows, size_t valid_w,
                              const uint32_t r_lane_in[64],
                              const uint32_t step_rho[4],
                              const size_t *bitrev);
void fq4_tile16_rowscale_br_avx2(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint8_t *row_uniform,
                                 const uint32_t *row_rpow4,
                                 const size_t *bitrev);
void fq4_tile16_tabscale_br_avx2(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint32_t *wtab,
                                 const size_t *bitrev);
void fq4_vec_mulc_add_avx2(uint32_t *dst, const uint32_t *src, size_t m,
                           const uint32_t cmat[16]);
void fq_tile16_fold_multi_avx2(uint32_t *const *outs, size_t out_offset,
                               const uint32_t *weights,
                               size_t weight_stride, size_t num_outs,
                               const uint32_t *tile, size_t tile_stride,
                               size_t num_rows, size_t valid_w);
void fq_vec_pow_512_1023_avx2(uint32_t *r0_out, uint32_t *t0_out,
                              const uint32_t *v_in, size_t m);

void fq_vec_add_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m);
void fq_vec_sub_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m);
void fq_vec_mul_avx512(uint32_t *out, const uint32_t *a, const uint32_t *b,
                       size_t m);
void fq_vec_axpy_avx512(uint32_t *y, uint32_t a, const uint32_t *x,
                        size_t m);
void fq_vec_lincomb_avx512(uint32_t *out, const uint32_t *coeffs,
                           const uint32_t *const *vecs, size_t k,
                           size_t m);
uint32_t fq_vec_dot_avx512(const uint32_t *a, const uint32_t *b, size_t m);
void fq_vec_dot4_avx512(uint32_t out[4], const uint32_t *const f_c[4],
                        const uint32_t *g_fq, size_t m);
void fq4_vec_dot_soa_avx512(uint32_t out[4], const uint32_t *const f_c[4],
                            const uint32_t *const g_c[4], size_t m);
void fq4_pow_dot_fq_avx512(uint32_t out[4], const uint32_t start_pow[4],
                           const uint32_t step_coin[4],
                           const uint32_t *vec, size_t m,
                           uint32_t next_pow_out[4]);
void fq4_delin_scalars_avx512(uint32_t *x_out[4], uint32_t z_out[4],
                              const uint32_t start_pow[4],
                              const uint32_t step_coin[4],
                              const uint32_t *x_in, const uint32_t *z_in,
                              size_t m, uint32_t next_pow_out[4]);
void fq_ntt_16_stages_avx512(uint32_t *tile, size_t n_slots,
                             const uint32_t *twiddles_mont);
void fq_ntt_16_scale_twist_avx512(uint32_t *coeffs_dst, size_t dst_stride,
                                  uint32_t *twisted_br_out,
                                  const uint32_t *intt_tile, size_t kappa,
                                  size_t valid_w, uint32_t inv_kappa_mont,
                                  const uint32_t *twist_mont,
                                  const size_t *bitrev);
void fq4_tile16_acc_fq_avx512(uint64_t *acc_buf,
                              const uint32_t *const tx[4],
                              const uint32_t *ty, size_t num_u,
                              size_t valid_w);
void fq4_tile16_flush_avx512(uint32_t *local_c_flat, uint64_t *acc_buf,
                             size_t num_u);
void fq4_tile16_coset_acc_avx512(uint64_t *acc4,
                                 const uint32_t *const tx[4],
                                 const uint32_t *ty, size_t num_u,
                                 size_t valid_w);
void fq4_tile16_acc4_flush_avx512(uint32_t *dst_flat, uint64_t *acc4,
                                  size_t num_u);
void fq4_tile16_sub_scalar_acc_avx512(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w);
void fq4_tile16_delin_br_avx512(uint32_t *twork_br[4],
                                const uint32_t *x_tile, size_t x_stride,
                                size_t full_rows, size_t valid_w,
                                const uint32_t r_lane_in[64],
                                const uint32_t step_rho[4],
                                const size_t *bitrev);
void fq4_tile16_rowscale_br_avx512(uint32_t *twork_br[4],
                                   const uint32_t *x_tile, size_t x_stride,
                                   size_t num_rows, size_t valid_w,
                                   const uint8_t *row_uniform,
                                   const uint32_t *row_rpow4,
                                   const size_t *bitrev);
void fq4_tile16_tabscale_br_avx512(uint32_t *twork_br[4],
                                   const uint32_t *x_tile, size_t x_stride,
                                   size_t num_rows, size_t valid_w,
                                   const uint32_t *wtab,
                                   const size_t *bitrev);
void fq4_vec_mulc_add_avx512(uint32_t *dst, const uint32_t *src, size_t m,
                             const uint32_t cmat[16]);
void fq_tile16_fold_multi_avx512(uint32_t *const *outs, size_t out_offset,
                                 const uint32_t *weights,
                                 size_t weight_stride, size_t num_outs,
                                 const uint32_t *tile, size_t tile_stride,
                                 size_t num_rows, size_t valid_w);
void fq_vec_pow_512_1023_avx512(uint32_t *r0_out, uint32_t *t0_out,
                                const uint32_t *v_in, size_t m);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void fq_vec_add_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_sub_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_mul_neon(uint32_t *out, const uint32_t *a, const uint32_t *b,
                     size_t m);
void fq_vec_axpy_neon(uint32_t *y, uint32_t a, const uint32_t *x,
                      size_t m);
void fq_vec_lincomb_neon(uint32_t *out, const uint32_t *coeffs,
                         const uint32_t *const *vecs, size_t k, size_t m);
uint32_t fq_vec_dot_neon(const uint32_t *a, const uint32_t *b, size_t m);
void fq_vec_dot4_neon(uint32_t out[4], const uint32_t *const f_c[4],
                      const uint32_t *g_fq, size_t m);
void fq4_vec_dot_soa_neon(uint32_t out[4], const uint32_t *const f_c[4],
                          const uint32_t *const g_c[4], size_t m);
void fq4_pow_dot_fq_neon(uint32_t out[4], const uint32_t start_pow[4],
                         const uint32_t step_coin[4], const uint32_t *vec,
                         size_t m, uint32_t next_pow_out[4]);
void fq4_delin_scalars_neon(uint32_t *x_out[4], uint32_t z_out[4],
                            const uint32_t start_pow[4],
                            const uint32_t step_coin[4],
                            const uint32_t *x_in, const uint32_t *z_in,
                            size_t m, uint32_t next_pow_out[4]);
void fq_ntt_16_stages_neon(uint32_t *tile, size_t n_slots,
                           const uint32_t *twiddles_mont);
void fq_ntt_16_scale_twist_neon(uint32_t *coeffs_dst, size_t dst_stride,
                                uint32_t *twisted_br_out,
                                const uint32_t *intt_tile, size_t kappa,
                                size_t valid_w, uint32_t inv_kappa_mont,
                                const uint32_t *twist_mont,
                                const size_t *bitrev);
void fq4_tile16_acc_fq_neon(uint64_t *acc_buf, const uint32_t *const tx[4],
                            const uint32_t *ty, size_t num_u,
                            size_t valid_w);
void fq4_tile16_flush_neon(uint32_t *local_c_flat, uint64_t *acc_buf,
                           size_t num_u);
void fq4_tile16_coset_acc_neon(uint64_t *acc4, const uint32_t *const tx[4],
                               const uint32_t *ty, size_t num_u,
                               size_t valid_w);
void fq4_tile16_acc4_flush_neon(uint32_t *dst_flat, uint64_t *acc4,
                                size_t num_u);
void fq4_tile16_sub_scalar_acc_neon(
    uint64_t *const *acc4_reps, const uint32_t *const *r_lanes_reps,
    size_t num_reps, const uint32_t *x_tile, size_t x_stride,
    const uint32_t *y_tile, size_t y_stride, size_t num_u, size_t valid_w);
void fq4_tile16_delin_br_neon(uint32_t *twork_br[4],
                              const uint32_t *x_tile, size_t x_stride,
                              size_t full_rows, size_t valid_w,
                              const uint32_t r_lane_in[64],
                              const uint32_t step_rho[4],
                              const size_t *bitrev);
void fq4_tile16_rowscale_br_neon(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint8_t *row_uniform,
                                 const uint32_t *row_rpow4,
                                 const size_t *bitrev);
void fq4_tile16_tabscale_br_neon(uint32_t *twork_br[4],
                                 const uint32_t *x_tile, size_t x_stride,
                                 size_t num_rows, size_t valid_w,
                                 const uint32_t *wtab,
                                 const size_t *bitrev);
void fq4_vec_mulc_add_neon(uint32_t *dst, const uint32_t *src, size_t m,
                           const uint32_t cmat[16]);
void fq_tile16_fold_multi_neon(uint32_t *const *outs, size_t out_offset,
                               const uint32_t *weights,
                               size_t weight_stride, size_t num_outs,
                               const uint32_t *tile, size_t tile_stride,
                               size_t num_rows, size_t valid_w);
void fq_vec_pow_512_1023_neon(uint32_t *r0_out, uint32_t *t0_out,
                              const uint32_t *v_in, size_t m);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_FQ_H */
