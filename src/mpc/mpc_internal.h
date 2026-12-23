/*
 * Internal helpers shared across `src/mpc/` translation units:
 *   - SoA extension-field inner products and polynomial evaluation over
 * F_{q^4}
 *   - Radix-2 coset NTT / INTT and barycentric Lagrange evaluation over
 * F_q
 *   - Party scratch buffer and dealt-sharing degree-check recording
 */

#ifndef SIEVE_MPC_INTERNAL_H
#define SIEVE_MPC_INTERNAL_H

#include "mpc/mpc.h"

/* Inner product <f, g> where f is in K^m (SoA) and g is in F_q^m. */
fq4_t fq4_soa_dot_fq(const uint32_t *const f_c[4], const uint32_t *g_fq,
                     size_t m);

/* Inner product <f, g> where both f and g are in K^m (SoA). */
fq4_t fq4_soa_dot_fq4(const uint32_t *const f_c[4],
                      const uint32_t *const g_c[4], size_t m);

/*
 * Check whether `kappa >= 2` is a power of two with `2 * kappa <= 8192`,
 * enabling radix-2 coset NTT interpolation over F_q.
 */
static inline int mpc_is_ntt_kappa(size_t kappa)
{
    return (kappa >= 2U) && (kappa <= 4096U) &&
           ((kappa & (kappa - 1U)) == 0U);
}

/*
 * Populate the `2 * kappa - 1` coset evaluation nodes:
 *   nodes[j]         = zeta^j         for 0 <= j < kappa,
 *   nodes[kappa + j] = omega * zeta^j for 0 <= j < kappa - 1,
 * where omega is the primitive (2 * kappa)-th root of unity derived from
 * MPC_OMEGA_8192 and zeta = omega^2.
 */
void fq_coset_nodes(uint32_t *nodes_out, uint32_t *eta_miss_out,
                    size_t kappa);

/*
 * Interpolate `kappa` blocks of length `vec_len` in `evals_in` at
 * `zeta^0 .. zeta^{kappa-1}` into polynomial coefficients `coeffs_out`
 * (via length-`kappa` INTT), and evaluate at `omega * zeta^0 ..
 * omega * zeta^{kappa-2}` into `ext_out` (via twisted length-`kappa` NTT).
 * Returns 0 on success, -1 on allocation failure.
 */
int fq_coset_interp_extrap(uint32_t *ext_out, uint32_t *coeffs_out,
                           const uint32_t *evals_in, size_t kappa,
                           size_t vec_len);

/*
 * Fused in-place coset reduction step for `mpc_verify`:
 *   - `x_io[0..3]` holds `kappa * m_next` elements (already zero-padded
 * past `m_cur`) and is overwritten in-place with the interpolated
 * polynomial coefficients `x_cfs[0..3]`.
 *   - When `y_is_fq != 0`, reads `y_fq_in[0..m_cur-1]` (implicitly
 * zero-padded to `kappa * m_next`) and writes polynomial coefficients to
 * `y_cfs_fq_out`
 *     (`kappa * m_next` elements).
 *   - When `y_is_fq == 0`, `y_io4[0..3]` holds `kappa * m_next` elements
 * and is overwritten in-place with `y_cfs4[0..3]`.
 *   - Simultaneously accumulates the `2 * (kappa - 1)` block inner
 * products `local_c[0 .. 2*kappa - 3]` in L2-resident 16-lane tiles
 * without ever allocating full-size `x_ext` or `y_ext` arrays.
 */
int mpc_coset_reduce_ip(fq4_t *local_c, uint32_t *x_io[4], int y_is_fq,
                        const uint32_t *y_fq_in, size_t m_cur,
                        uint32_t *y_cfs_fq_out, uint32_t *y_io4[4],
                        size_t kappa, size_t m_next);

/*
 * Zero-copy level-0 coset reduction and Subgroup-Lagrange folding directly
 * over base-field transcript vectors (`tr->x_vec`, `tr->y_vec`), avoiding
 * materialization of expanded extension-field `x_cur` or `y_cfs` arrays.
 */
/*
 * Worker threads used inside one party for independent verifier tiles:
 * SIEVE_PREP_THREADS (1 to MPC_MAX_PREP_THREADS, default 1). The results
 * do not depend on the value.
 */
#define MPC_MAX_PREP_THREADS 16U
size_t mpc_prep_threads(void);

int mpc_coset_reduce_lvl0(fq4_t *local_c, const fq4_t *r_coins,
                          size_t num_reps, const mpc_transcript_t *tr,
                          int is_tiled, size_t kappa, size_t m_cur,
                          size_t m_next);

int mpc_fold_lvl0_lagrange(uint32_t **x_next, uint32_t **y_next,
                           fq4_t *z_cur, const fq4_t *resh_c,
                           const fq4_t *r_coins, const fq4_t *s_coins,
                           size_t num_reps, const mpc_transcript_t *tr,
                           int is_tiled, size_t kappa, size_t m_cur,
                           size_t m_next);

/*
 * Paired sequential scalar extrapolation for the terminal verification
 * check: extrapolates both `a_in[0..h]` and `b_in[0..h]` to `h + 1 .. 2*h`
 * in one batched pass (using radix-2 Toeplitz NTT convolution when 32 < h
 * <= 4096).
 */
int fq4_seq_extrapolate_scalars_pair(fq4_t *a_ext, fq4_t *b_ext,
                                     const fq4_t *a_in, const fq4_t *b_in,
                                     size_t h);

/* De-interleave `src[0..count-1]` to `dst[king_off[g % n] + (g / n)]`
 * without integer division instructions. */
static inline void mpc_scatter_by_king(uint32_t *dst,
                                       const size_t *king_off,
                                       const uint32_t *src, size_t count,
                                       size_t n)
{
    size_t g = 0U, q = 0U, k;
    if (n == 3U) {
        uint32_t *d0 = dst + king_off[0];
        uint32_t *d1 = dst + king_off[1];
        uint32_t *d2 = dst + king_off[2];
        for (; g + 3U <= count; g += 3U, q++) {
            d0[q] = src[g + 0U];
            d1[q] = src[g + 1U];
            d2[q] = src[g + 2U];
        }
        if (g < count) {
            d0[q] = src[g++];
        }
        if (g < count) {
            d1[q] = src[g++];
        }
        return;
    }
    for (; g + n <= count; g += n, q++) {
        for (k = 0U; k < n; k++) {
            dst[king_off[k] + q] = src[g + k];
        }
    }
    for (k = 0U; g < count; g++, k++) {
        dst[king_off[k] + q] = src[g];
    }
}

/* Interleave `src[king_off[g % n] + (g / n)]` into `dst[0..count-1]`
 * without integer division instructions. */
static inline void mpc_gather_by_king(uint32_t *dst, const uint32_t *src,
                                      const size_t *king_off, size_t count,
                                      size_t n)
{
    size_t g = 0U, q = 0U, k;
    if (n == 3U) {
        const uint32_t *s0 = src + king_off[0];
        const uint32_t *s1 = src + king_off[1];
        const uint32_t *s2 = src + king_off[2];
        for (; g + 3U <= count; g += 3U, q++) {
            dst[g + 0U] = s0[q];
            dst[g + 1U] = s1[q];
            dst[g + 2U] = s2[q];
        }
        if (g < count) {
            dst[g++] = s0[q];
        }
        if (g < count) {
            dst[g++] = s1[q];
        }
        return;
    }
    for (; g + n <= count; g += n, q++) {
        for (k = 0U; k < n; k++) {
            dst[g + k] = src[king_off[k] + q];
        }
    }
    for (k = 0U; g < count; g++, k++) {
        dst[g] = src[king_off[k] + q];
    }
}

/*
 * Evaluate a polynomial of degree `deg_plus_1 - 1` with vector
 * coefficients `coeffs_c[0..3]` (each `[deg_plus_1][vec_len]` in K) at
 * point `s` in K, writing the resulting K-vector into
 * `out_c[0..3][0..vec_len-1]`.
 */
int fq4_eval_poly_vec(uint32_t *out_c[4],
                      const uint32_t *const coeffs_c[4], size_t deg_plus_1,
                      size_t vec_len, fq4_t s);

/*
 * Evaluate a polynomial of degree `deg_plus_1 - 1` with base-field vector
 * coefficients `coeffs_fq` (`[deg_plus_1][vec_len]` in F_q) at point `s`
 * in K, writing the resulting K-vector into `out_c[0..3][0..vec_len-1]`.
 */
int fq_eval_poly_vec_at_fq4(uint32_t *out_c[4], const uint32_t *coeffs_fq,
                            size_t deg_plus_1, size_t vec_len, fq4_t s);

/*
 * Evaluate the unique polynomial H(X) of degree <= 2*kappa - 2 satisfying
 * H(nodes[j]) = c_vals[j] (0 <= j < 2*kappa - 1) on the coset nodes of
 * `fq_coset_nodes` at `s` in K.
 */
fq4_t fq4_coset_bary_eval(const fq4_t *c_vals, size_t kappa, fq4_t s);

/*
 * Sequential integer-node (eta_j = j) interpolation/extrapolation helpers
 * used for non-power-of-two `kappa` and for the terminal degree-`h` check:
 *   - `fq_seq_extrapolate_vec`: given `r` blocks of length `vec_len` at
 *     nodes `0 .. r - 1`, extrapolate at nodes `r .. 2*r - 2` (`r - 1`
 * blocks).
 *   - `fq4_seq_eval_vec`: evaluate the degree-(r - 1) vector interpolant
 * on nodes `0 .. r - 1` at `s` in K.
 *   - `fq4_seq_extrapolate_scalars`: given `h + 1` scalars in K at nodes
 *     `0 .. h`, extrapolate at nodes `h + 1 .. 2*h` (`h` scalars).
 *   - `fq4_seq_eval_scalar`: evaluate the degree-`max_deg` scalar
 * interpolant on nodes `0 .. max_deg` at `s` in K.
 */
int fq_seq_extrapolate_vec(uint32_t *ext_out, const uint32_t *evals_in,
                           size_t r, size_t vec_len);
int fq4_seq_eval_vec(uint32_t *out_c[4], const uint32_t *const evals_c[4],
                     size_t r, size_t vec_len, fq4_t s);
int fq_seq_eval_vec_at_fq4(uint32_t *out_c[4], const uint32_t *evals_fq,
                           size_t r, size_t vec_len, fq4_t s);
int fq4_seq_extrapolate_scalars(fq4_t *ext_out, const fq4_t *in_vals,
                                size_t h);
int fq4_seq_eval_scalar(fq4_t *out, const fq4_t *vals, size_t max_deg,
                        fq4_t s);

/* Grow and return `party->tx_scratch` of at least `needed` bytes. */
uint8_t *mpc_party_tx_buf(mpc_party_t *party, size_t needed);

/* Record received dealer shares for batched degree/zero checking. */
int mpc_record_dealing(mpc_party_t *party, size_t deg, int is_zero,
                       size_t dealer_idx, const uint32_t *shares,
                       size_t count);

#endif /* SIEVE_MPC_INTERNAL_H */
