/*
 * Reference implementation of polynomial gate evaluation, offline
 * power-tuple conversion, and Lagrange interpolation of P_beta over F_q.
 */

#include <stdatomic.h>
#include <string.h>

#include "gate.h"

static uint32_t g_p_beta_44[4U * GATE_BETA_44 + 1U];
static uint32_t g_p_beta_65[4U * GATE_BETA_65 + 1U];
static uint32_t g_p_beta_87[4U * GATE_BETA_87 + 1U];
static _Atomic int g_gate_init_state = 0;

void gate_eval_horner_ref(uint32_t *out, const uint32_t *H,
                          const uint32_t *u, size_t D, size_t L)
{
    size_t j, step;

    if (L == 0) {
        return;
    }
    memcpy(out, H + D * L, L * sizeof(uint32_t));
    if (D == 0) {
        return;
    }

    for (j = 0; j < L; j++) {
        uint32_t u_mont = fq_to_mont(u[j]);
        uint32_t acc = out[j];
        for (step = D; step > 0; step--) {
            size_t h = step - 1U;
            uint32_t prod =
                fq_montgomery_reduce_canon((int64_t)acc * (int64_t)u_mont);
            acc = fq_add(prod, H[h * L + j]);
        }
        out[j] = acc;
    }
}

/*
 * Shared driver for offline conversion parameterized by a backend lincomb
 * function. Using k! and (k!)^{-1} in F_q (valid since D <= 1024 < q):
 *   P[h + m] * binom(h + m, h) * (-1)^m
 *     = (P[h + m] * (h + m)!) * (h!)^{-1} * ((-1)^m * (m!)^{-1})  (mod q).
 */
typedef void (*lincomb_fn_t)(uint32_t *out, const uint32_t *coeffs,
                             const uint32_t *const *vecs, size_t k,
                             size_t m);

static int convert_powers_with_lincomb(uint32_t *H, const uint32_t *P,
                                       const uint32_t *xi_powers, size_t D,
                                       size_t L, lincomb_fn_t lincomb_fn)
{
    uint32_t fact[GATE_MAX_DEGREE + 1U];
    uint32_t inv_fact[GATE_MAX_DEGREE + 1U];
    uint32_t scaled_p[GATE_MAX_DEGREE + 1U];
    uint32_t signed_inv_fact[GATE_MAX_DEGREE + 1U];
    uint32_t coeffs[GATE_MAX_DEGREE + 1U];
    const uint32_t *row_ptrs[GATE_MAX_DEGREE + 1U];
    size_t k, h, m_idx;

    if (H == NULL || P == NULL || xi_powers == NULL ||
        D > GATE_MAX_DEGREE) {
        return -1;
    }
    if (L == 0) {
        return 0;
    }

    fact[0] = 1U;
    for (k = 1; k <= D; k++) {
        fact[k] = fq_mul(fact[k - 1U], (uint32_t)k);
    }

    inv_fact[D] = fq_inv(fact[D]);
    for (k = D; k > 0; k--) {
        inv_fact[k - 1U] = fq_mul(inv_fact[k], (uint32_t)k);
    }

    for (k = 0; k <= D; k++) {
        scaled_p[k] = fq_mul(P[k], fact[k]);
        signed_inv_fact[k] =
            ((k & 1U) != 0U) ? fq_neg(inv_fact[k]) : inv_fact[k];
        row_ptrs[k] = xi_powers + k * L;
    }

    for (h = 0; h <= D; h++) {
        size_t num_terms = D - h + 1U;
        uint32_t inv_fh = inv_fact[h];
        for (m_idx = 0; m_idx < num_terms; m_idx++) {
            uint32_t t =
                fq_mul(scaled_p[h + m_idx], signed_inv_fact[m_idx]);
            coeffs[m_idx] = fq_mul(t, inv_fh);
        }
        lincomb_fn(H + h * L, coeffs, row_ptrs, num_terms, L);
    }
    return 0;
}

int gate_convert_powers_ref(uint32_t *H, const uint32_t *P,
                            const uint32_t *xi_powers, size_t D, size_t L)
{
    return convert_powers_with_lincomb(H, P, xi_powers, D, L,
                                       fq_vec_lincomb_ref);
}

#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
int gate_convert_powers_avx2(uint32_t *H, const uint32_t *P,
                             const uint32_t *xi_powers, size_t D, size_t L)
{
    return convert_powers_with_lincomb(H, P, xi_powers, D, L,
                                       fq_vec_lincomb_avx2);
}
#endif

#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
int gate_convert_powers_avx512(uint32_t *H, const uint32_t *P,
                               const uint32_t *xi_powers, size_t D,
                               size_t L)
{
    return convert_powers_with_lincomb(H, P, xi_powers, D, L,
                                       fq_vec_lincomb_avx512);
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int gate_convert_powers_neon(uint32_t *H, const uint32_t *P,
                             const uint32_t *xi_powers, size_t D, size_t L)
{
    return convert_powers_with_lincomb(H, P, xi_powers, D, L,
                                       fq_vec_lincomb_neon);
}
#endif

/*
 * Interpolate P_beta(X) of degree D = 4*beta on consecutive integers
 * x_i = -beta + i for i = 0 .. 4*beta:
 *   - For i < 2*beta (x_i < beta): y_i = 0.
 *   - For i >= 2*beta (x_i >= beta): y_i = 1.
 *
 * Because the nodes have unit spacing x_i - x_j = i - j, the barycentric
 * denominator at node i is simply:
 *   prod_{j != i} (x_i - x_j) = i! * (-1)^{D - i} * (D - i)!  (mod q).
 * Thus P_beta(X) = sum_{i = 2*beta}^D w_i * (M(X) / (X - x_i)),
 * where M(X) = prod_{i=0}^D (X - x_i) and w_i = (i! * (-1)^{D-i} *
 * (D-i)!)^-1.
 */
int gate_threshold_poly(uint32_t *P, uint32_t beta)
{
    size_t D = 4U * (size_t)beta;
    uint32_t master[GATE_MAX_DEGREE + 2U];
    uint32_t quot[GATE_MAX_DEGREE + 1U];
    uint32_t fact[GATE_MAX_DEGREE + 1U];
    uint32_t inv_fact[GATE_MAX_DEGREE + 1U];
    uint32_t nodes[GATE_MAX_DEGREE + 1U];
    size_t i, k;

    if (P == NULL || D > GATE_MAX_DEGREE) {
        return -1;
    }
    if (beta == 0U) {
        P[0] = 1U;
        return 0;
    }

    for (i = 0; i <= D; i++) {
        int32_t xi = -(int32_t)beta + (int32_t)i;
        nodes[i] =
            (xi < 0) ? (uint32_t)((int32_t)FQ_Q + xi) : (uint32_t)xi;
    }

    fact[0] = 1U;
    for (i = 1; i <= D; i++) {
        fact[i] = fq_mul(fact[i - 1U], (uint32_t)i);
    }
    inv_fact[D] = fq_inv(fact[D]);
    for (i = D; i > 0; i--) {
        inv_fact[i - 1U] = fq_mul(inv_fact[i], (uint32_t)i);
    }

    memset(master, 0, (D + 2U) * sizeof(uint32_t));
    master[0] = 1U;
    for (i = 0; i <= D; i++) {
        uint32_t neg_xi = fq_neg(nodes[i]);
        master[i + 1U] = master[i];
        for (k = i; k >= 1; k--) {
            master[k] = fq_add(master[k - 1U], fq_mul(neg_xi, master[k]));
        }
        master[0] = fq_mul(neg_xi, master[0]);
    }

    memset(P, 0, (D + 1U) * sizeof(uint32_t));
    for (i = 2U * (size_t)beta; i <= D; i++) {
        uint32_t xi = nodes[i];
        uint32_t wi = fq_mul(inv_fact[i], inv_fact[D - i]);
        if (((D - i) & 1U) != 0U) {
            wi = fq_neg(wi);
        }

        /* Synthetic division of master[0..D+1] by (X - xi). */
        quot[D] = master[D + 1U];
        for (k = D; k > 0; k--) {
            quot[k - 1U] = fq_add(master[k], fq_mul(xi, quot[k]));
        }
        for (k = 0; k <= D; k++) {
            P[k] = fq_add(P[k], fq_mul(wi, quot[k]));
        }
    }

    return 0;
}

void gate_init(void)
{
    int expected = 0;
    if (atomic_load_explicit(&g_gate_init_state, memory_order_acquire) ==
        2) {
        return;
    }
    if (atomic_compare_exchange_strong_explicit(
            &g_gate_init_state, &expected, 1, memory_order_acq_rel,
            memory_order_acquire)) {
        (void)gate_threshold_poly(g_p_beta_44, GATE_BETA_44);
        (void)gate_threshold_poly(g_p_beta_65, GATE_BETA_65);
        (void)gate_threshold_poly(g_p_beta_87, GATE_BETA_87);
        atomic_store_explicit(&g_gate_init_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_gate_init_state,
                                    memory_order_acquire) != 2) {
        }
    }
}

const uint32_t *gate_get_threshold_poly(uint32_t beta)
{
    gate_init();
    switch (beta) {
        case GATE_BETA_44:
            return g_p_beta_44;
        case GATE_BETA_65:
            return g_p_beta_65;
        case GATE_BETA_87:
            return g_p_beta_87;
        default:
            return NULL;
    }
}
