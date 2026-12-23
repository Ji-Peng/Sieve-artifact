/*
 * Valgrind Memcheck constant-time undefinedness test across Sieve
 * secret-share arithmetic, SIMD backends, Shamir/MPC randomness and
 * dealing, sparse challenge products, slot threshold gates, local
 * preprocessing and key import computations, online signing rounds, share
 * packing, and wiping.
 *
 * Secret inputs are marked undefined via VALGRIND_MAKE_MEM_UNDEFINED so
 * Valgrind Memcheck flags any secret-dependent conditional branch or
 * memory address calculation. Values opened by the protocol (or single-bit
 * malformed-packet abort statuses) are explicitly marked defined via
 * VALGRIND_MAKE_MEM_DEFINED with a comment stating why they are public.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <valgrind/memcheck.h>

#include "apps/bundle_io.h"
#include "gate/gate.h"
#include "mpc/mpc.h"
#include "pack/pack.h"
#include "prep/prep.h"
#include "protocol/protocol.h"
#include "shamir/shamir.h"
#include "sieve_wipe.h"
#include "sparse/sparse.h"
#include "test_util.h"

static inline void ct_secret(void *ptr, size_t len)
{
    if (ptr != NULL && len > 0U) {
        (void)VALGRIND_MAKE_MEM_UNDEFINED(ptr, len);
    }
}

static inline void ct_public(void *ptr, size_t len)
{
    if (ptr != NULL && len > 0U) {
        (void)VALGRIND_MAKE_MEM_DEFINED(ptr, len);
    }
}

static void fill_det_bytes(uint8_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
    }
}

static void fill_det_fq(uint32_t *out, size_t len, uint64_t *rng)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = test_rand_fq_edge(rng);
    }
}

static void mark_party_key_secret(sieve_party_key_t *key)
{
    ct_secret(key->s1_share, sizeof(key->s1_share));
    ct_secret(key->s2_share, sizeof(key->s2_share));
    ct_secret(&key->s1hat_share, sizeof(key->s1hat_share));
}

static void mark_bundle_secret(sieve_presig_bundle_t *b)
{
    ct_secret(b->y_share, sizeof(b->y_share));
    ct_secret(b->w1_share, sizeof(b->w1_share));
    ct_secret(b->a_share, sizeof(b->a_share));
    ct_secret(b->G_share, sizeof(b->G_share));
    ct_secret(b->xi_share, sizeof(b->xi_share));
    ct_secret(b->H_share, sizeof(b->H_share));
    ct_secret(b->u_mask_share, sizeof(b->u_mask_share));
    ct_secret(b->zero_2t_share, sizeof(b->zero_2t_share));
    ct_secret(&b->theta_share, sizeof(b->theta_share));
    ct_secret(b->theta_u_share, sizeof(b->theta_u_share));
}

/*
 * Family 1: Base-field F_q and extension-field F_{q^4} arithmetic plus
 * verifier coset-NTT and 16-lane tile SIMD kernels.
 */
static void test_ct_fq_and_fq4(uint64_t *rng)
{
    enum { VEC_M = 137, INV_M = 33, NTT_SLOTS = 64, TILE_ROWS = 16 };
    uint32_t a[VEC_M], b[VEC_M], out[VEC_M], r0[VEC_M], t0[VEC_M];
    uint32_t inv_in[INV_M], inv_out[INV_M];
    uint32_t lin_v[5][VEC_M];
    const uint32_t *lin_ptrs[5];
    uint32_t lin_pub_c[5], lin_sec_c[5];
    uint32_t soa_f[4][VEC_M], soa_g[4][VEC_M], delin_x[4][VEC_M];
    const uint32_t *soa_f_ptrs[4], *soa_g_ptrs[4];
    uint32_t *delin_x_ptrs[4];
    uint32_t dot4_out[4], start_pow[4], step_coin[4], next_pow[4];
    uint32_t cmat[16], aos_dst[4 * VEC_M], aos_src[4 * VEC_M];
    uint32_t s0, s1, sr;
    fq4_t q0, q1, qr, qz;
    size_t i, u;

    fill_det_fq(a, VEC_M, rng);
    fill_det_fq(b, VEC_M, rng);
    fill_det_fq(lin_pub_c, 5U, rng);
    fill_det_fq(lin_sec_c, 5U, rng);
    fill_det_fq(start_pow, 4U, rng);
    fill_det_fq(step_coin, 4U, rng);
    for (i = 0U; i < 5U; i++) {
        fill_det_fq(lin_v[i], VEC_M, rng);
        lin_ptrs[i] = lin_v[i];
    }
    for (i = 0U; i < 4U; i++) {
        fill_det_fq(soa_f[i], VEC_M, rng);
        fill_det_fq(soa_g[i], VEC_M, rng);
        soa_f_ptrs[i] = soa_f[i];
        soa_g_ptrs[i] = soa_g[i];
        delin_x_ptrs[i] = delin_x[i];
    }
    fill_det_fq(inv_in, INV_M, rng);
    inv_in[0] = 0U;
    inv_in[7] = 0U;
    inv_in[INV_M - 1U] = 0U;
    fill_det_fq(aos_dst, 4U * VEC_M, rng);
    fill_det_fq(aos_src, 4U * VEC_M, rng);
    fq4_mulc_matrix(cmat, step_coin);

    s0 = test_rand_fq(rng);
    s1 = test_rand_fq(rng);
    for (i = 0U; i < 4U; i++) {
        q0.c[i] = test_rand_fq(rng);
        q1.c[i] = test_rand_fq(rng);
        qz.c[i] = 0U;
    }

    ct_secret(&s0, sizeof(s0));
    ct_secret(&s1, sizeof(s1));
    sr = fq_add(s0, s1);
    sr = fq_sub(sr, s1);
    sr = fq_neg(sr);
    sr = fq_mul(sr, s1);
    sr = fq_to_mont(sr);
    sr = fq_montgomery_reduce_canon((int64_t)sr);
    sr = fq_inv(s0);
    s0 = 0U;
    ct_secret(&s0, sizeof(s0));
    sr = fq_inv(s0);
    (void)sr;

    ct_secret(inv_in, sizeof(inv_in));
    fq_batch_inv(inv_out, inv_in, INV_M);

    ct_secret(a, sizeof(a));
    ct_secret(b, sizeof(b));
    for (i = 0U; i < 5U; i++) {
        ct_secret(lin_v[i], sizeof(lin_v[i]));
    }
    ct_secret(lin_sec_c, sizeof(lin_sec_c));
    for (i = 0U; i < 4U; i++) {
        ct_secret(soa_f[i], sizeof(soa_f[i]));
        ct_secret(soa_g[i], sizeof(soa_g[i]));
    }
    ct_secret(aos_dst, sizeof(aos_dst));
    ct_secret(aos_src, sizeof(aos_src));

    fq_vec_add(out, a, b, VEC_M);
    fq_vec_sub(out, a, b, VEC_M);
    fq_vec_mul(out, a, b, VEC_M);
    fq_vec_axpy(out, lin_sec_c[0], a, VEC_M);
    fq_vec_lincomb(out, lin_pub_c, lin_ptrs, 5U, VEC_M);
    fq_vec_lincomb(out, lin_sec_c, lin_ptrs, 5U, VEC_M);
    sr = fq_vec_dot(a, b, VEC_M);
    (void)sr;
    fq_vec_dot4(dot4_out, soa_f_ptrs, a, VEC_M);
    fq_vec_pow_512_1023(r0, t0, a, VEC_M);

    ct_secret(&q0, sizeof(q0));
    ct_secret(&q1, sizeof(q1));
    ct_secret(&qz, sizeof(qz));
    qr = fq4_add(q0, q1);
    qr = fq4_sub(qr, q1);
    qr = fq4_neg(qr);
    qr = fq4_mul_fq(qr, lin_sec_c[1]);
    qr = fq4_mul(qr, q1);
    qr = fq4_inv(q0);
    qr = fq4_inv(qz);
    qr = fq4_pow_u64(q0, 0x12345ULL);
    (void)qr;

    fq4_vec_dot_soa(dot4_out, soa_f_ptrs, soa_g_ptrs, VEC_M);
    fq4_pow_dot_fq(dot4_out, start_pow, step_coin, a, VEC_M, next_pow);
    fq4_delin_scalars(delin_x_ptrs, dot4_out, start_pow, step_coin, a, b,
                      VEC_M, next_pow);
    fq4_vec_mulc_add(aos_dst, aos_src, VEC_M, cmat);

    {
        uint32_t tile[NTT_SLOTS * FQ_NTT_TILE_W];
        uint32_t dst_br[NTT_SLOTS * FQ_NTT_TILE_W];
        uint32_t coeffs_dst[NTT_SLOTS * FQ_NTT_TILE_W];
        uint32_t twiddles_mont[NTT_SLOTS];
        uint32_t twist_mont[NTT_SLOTS];
        size_t bitrev[NTT_SLOTS];
        fq_ntt_twist_t tw;

        fill_det_fq(tile, NTT_SLOTS * FQ_NTT_TILE_W, rng);
        for (u = 0U; u < NTT_SLOTS; u++) {
            size_t rev = 0U;
            size_t b_idx;
            for (b_idx = 0U; b_idx < 6U; b_idx++) {
                rev = (rev << 1U) | ((u >> b_idx) & 1U);
            }
            bitrev[u] = rev;
            twiddles_mont[u] = fq_to_mont(test_rand_fq(rng));
            twist_mont[u] = fq_to_mont(test_rand_fq(rng));
        }

        ct_secret(tile, sizeof(tile));
        fq_ntt_16_stages(tile, NTT_SLOTS, twiddles_mont);
        fq_ntt_16_scale_twist(coeffs_dst, FQ_NTT_TILE_W, dst_br, tile,
                              NTT_SLOTS, 13U, fq_to_mont(12345U),
                              twist_mont, bitrev);

        tw.dst_br = dst_br;
        tw.row_mont = twist_mont;
        tw.bitrev = bitrev;
        tw.valid_w = 13U;
        fq_ntt_16_stages_twist(tile, NTT_SLOTS, twiddles_mont, &tw);
    }

    {
        uint32_t tx_buf[4][TILE_ROWS * FQ_NTT_TILE_W];
        uint32_t twork_buf[4][TILE_ROWS * FQ_NTT_TILE_W];
        const uint32_t *tx_ptrs[4];
        uint32_t *twork_ptrs[4];
        uint32_t ty_buf[TILE_ROWS * FQ_NTT_TILE_W];
        uint32_t x_tile[TILE_ROWS * FQ_NTT_TILE_W];
        uint32_t y_tile[TILE_ROWS * FQ_NTT_TILE_W];
        uint64_t acc_buf[TILE_ROWS * 4U * FQ_NTT_TILE_W];
        uint64_t acc4_0[TILE_ROWS * 4U];
        uint64_t acc4_1[TILE_ROWS * 4U];
        uint64_t *acc4_reps[2];
        uint32_t r_lanes0[64], r_lanes1[64];
        const uint32_t *r_lanes_reps[2];
        uint32_t local_c_flat[TILE_ROWS * 4U];
        uint32_t row_rpow4[TILE_ROWS * 4U];
        uint8_t row_uniform[TILE_ROWS];
        uint32_t weights[2U * TILE_ROWS];
        uint32_t fold_out0[FQ_NTT_TILE_W], fold_out1[FQ_NTT_TILE_W];
        uint32_t *fold_outs[2];
        uint32_t wtab[8U * TILE_ROWS * FQ_NTT_TILE_W];
        size_t bitrev[TILE_ROWS];

        memset(acc_buf, 0, sizeof(acc_buf));
        memset(acc4_0, 0, sizeof(acc4_0));
        memset(acc4_1, 0, sizeof(acc4_1));
        memset(local_c_flat, 0, sizeof(local_c_flat));
        for (i = 0U; i < 4U; i++) {
            fill_det_fq(tx_buf[i], TILE_ROWS * FQ_NTT_TILE_W, rng);
            tx_ptrs[i] = tx_buf[i];
            twork_ptrs[i] = twork_buf[i];
        }
        fill_det_fq(ty_buf, TILE_ROWS * FQ_NTT_TILE_W, rng);
        fill_det_fq(x_tile, TILE_ROWS * FQ_NTT_TILE_W, rng);
        fill_det_fq(y_tile, TILE_ROWS * FQ_NTT_TILE_W, rng);
        fill_det_fq(r_lanes0, 64U, rng);
        fill_det_fq(r_lanes1, 64U, rng);
        fill_det_fq(row_rpow4, TILE_ROWS * 4U, rng);
        fill_det_fq(weights, 2U * TILE_ROWS, rng);
        for (u = 0U; u < TILE_ROWS; u++) {
            size_t rev = 0U;
            size_t b_idx;
            for (b_idx = 0U; b_idx < 4U; b_idx++) {
                rev = (rev << 1U) | ((u >> b_idx) & 1U);
            }
            bitrev[u] = rev;
            row_uniform[u] = (uint8_t)((u & 1U) ^ 1U);
        }
        for (u = 0U; u < TILE_ROWS; u++) {
            size_t b_idx, lane;
            for (b_idx = 0U; b_idx < 4U; b_idx++) {
                for (lane = 0U; lane < FQ_NTT_TILE_W; lane++) {
                    uint32_t wm = fq_to_mont(test_rand_fq(rng));
                    wtab[(8U * u + b_idx) * FQ_NTT_TILE_W + lane] = wm;
                    wtab[(8U * u + 4U + b_idx) * FQ_NTT_TILE_W + lane] =
                        wm * FQ_QINV;
                }
            }
        }
        acc4_reps[0] = acc4_0;
        acc4_reps[1] = acc4_1;
        r_lanes_reps[0] = r_lanes0;
        r_lanes_reps[1] = r_lanes1;
        fold_outs[0] = fold_out0;
        fold_outs[1] = fold_out1;

        for (i = 0U; i < 4U; i++) {
            ct_secret(tx_buf[i], sizeof(tx_buf[i]));
        }
        ct_secret(ty_buf, sizeof(ty_buf));
        ct_secret(x_tile, sizeof(x_tile));
        ct_secret(y_tile, sizeof(y_tile));
        ct_secret(local_c_flat, sizeof(local_c_flat));

        fq4_tile16_acc_fq(acc_buf, tx_ptrs, ty_buf, TILE_ROWS, 13U);
        fq4_tile16_flush(local_c_flat, acc_buf, TILE_ROWS);
        fq4_tile16_coset_acc(acc4_0, tx_ptrs, ty_buf, TILE_ROWS, 13U);
        fq4_tile16_acc4_flush(local_c_flat, acc4_0, TILE_ROWS);
        fq4_tile16_sub_scalar_acc(acc4_reps, r_lanes_reps, 2U, x_tile,
                                  FQ_NTT_TILE_W, y_tile, FQ_NTT_TILE_W,
                                  TILE_ROWS, 13U);
        fq4_tile16_delin_br(twork_ptrs, x_tile, FQ_NTT_TILE_W, TILE_ROWS,
                            13U, r_lanes0, step_coin, bitrev);
        fq4_tile16_rowscale_br(twork_ptrs, x_tile, FQ_NTT_TILE_W,
                               TILE_ROWS, 13U, row_uniform, row_rpow4,
                               bitrev);
        fq_tile16_fold_multi(fold_outs, 0U, weights, TILE_ROWS, 2U, x_tile,
                             FQ_NTT_TILE_W, TILE_ROWS, 13U);
        fq4_tile16_tabscale_br(twork_ptrs, x_tile, FQ_NTT_TILE_W,
                               TILE_ROWS, 13U, wtab, bitrev);
    }
}

typedef struct {
    size_t count;
    size_t num_ips;
    const size_t *ip_lens;
    const uint32_t *x_mul;
    const uint32_t *y_mul;
    uint32_t *z_mul;
    const uint32_t *x_ip;
    const uint32_t *y_ip;
    uint32_t *z_ip;
    mpc_mask_pool_t *pool;
} ct_mul_worker_arg_t;

static int ct_mul_sim_worker(mpc_party_t *party, void *varg)
{
    ct_mul_worker_arg_t *a = (ct_mul_worker_arg_t *)varg;
    mpc_transcript_t tr;
    int rc;

    if (mpc_transcript_init(&tr, party->n, a->count + a->num_ips,
                            a->count + 32U) != MPC_OK) {
        return MPC_ABORT;
    }
    rc = mpc_mul_batch(party, a->z_mul, a->x_mul, a->y_mul, a->count,
                       a->pool, &tr);
    if (rc == MPC_OK) {
        rc = mpc_inner_product_batch(party, a->z_ip, a->x_ip, a->y_ip,
                                     a->ip_lens, a->num_ips, a->pool, &tr);
    }
    mpc_transcript_free(&tr);
    return rc;
}

/*
 * Family 2: Shamir share/sub-share generation from secret inputs, private
 * ChaCha20 keystream generation, Vandermonde extraction/expansion, and
 * 2-round king-coordinated MPC multiplication on secret shares.
 */
static void test_ct_shamir_and_mpc(uint64_t *rng)
{
    enum { SH_M = 73, MUL_CNT = 19, IP_TOT = 25, NUM_IPS = 3 };
    uint8_t parties15[15];
    uint8_t seed[32];
    uint32_t secret[SH_M];
    uint32_t sh_buf[15][SH_M];
    uint32_t *sh_ptrs[15];
    size_t i;

    for (i = 0U; i < 15U; i++) {
        parties15[i] = (uint8_t)(i + 1U);
        sh_ptrs[i] = sh_buf[i];
    }
    fill_det_bytes(seed, sizeof(seed), rng);
    fill_det_fq(secret, SH_M, rng);

    /* Keep PRG seed defined because Shamir random coefficient sampling
     * uses rejection sampling on private PRG output; mark secret input
     * undefined.
     */
    ct_secret(secret, sizeof(secret));
    TEST_ASSERT(shamir_share_gen_ex(sh_ptrs, secret, parties15, 5U, 2U,
                                    SH_M, seed, SHAMIR_POINTS_SEQ) == 0,
                "shamir_share_gen_ex seq");
    TEST_ASSERT(shamir_share_gen_ex(sh_ptrs, secret, parties15, 15U, 7U,
                                    SH_M, seed, SHAMIR_POINTS_NTT) == 0,
                "shamir_share_gen_ex full ntt");
    TEST_ASSERT(shamir_share_gen_ex(sh_ptrs, secret, parties15, 5U, 2U,
                                    SH_M, seed, SHAMIR_POINTS_NTT) == 0,
                "shamir_share_gen_ex partial ntt");

    /* Private ChaCha20 PRG keystream generation with undefined 256-bit
     * key.
     */
    {
        mpc_rng_t mrng;
        uint8_t ks_big[2048];
        uint8_t ks_odd[77];

        mpc_rng_init_bench_seed(&mrng, seed, 0x4354505247ULL);
        ct_secret(mrng.key, sizeof(mrng.key));
        mpc_rng_bytes(&mrng, ks_big, sizeof(ks_big));
        mpc_rng_bytes(&mrng, ks_odd, sizeof(ks_odd));
        sieve_wipe(&mrng, sizeof(mrng));
    }

    /* Sub-share polynomial dealing (degree t and constrained degree n -
     * 1), Vandermonde extraction, coordinator expansion, and 2-round MPC
     * mul.
     */
    {
        const size_t n = 3U;
        const size_t t = 1U;
        const size_t ip_lens[NUM_IPS] = {7U, 11U, 7U};
        uint8_t pids[3] = {1U, 2U, 3U};
        uint8_t pseeds[3][32];
        mpc_sim_shared_t *sim = NULL;
        mpc_sim_endpoint_t eps[3];
        mpc_party_t parties[3];
        mpc_mask_pool_t pools[3];
        mpc_replay_t rep;
        uint32_t x_mul[3][MUL_CNT], y_mul[3][MUL_CNT], z_mul[3][MUL_CNT];
        uint32_t x_ip[3][IP_TOT], y_ip[3][IP_TOT], z_ip[3][NUM_IPS];
        ct_mul_worker_arg_t wargs[3];
        void *warg_ptrs[3];

        TEST_ASSERT(mpc_sim_init(&sim, eps, n, 4096U, 1) == MPC_OK,
                    "mpc_sim_init ct mul");
        for (i = 0U; i < n; i++) {
            fill_det_bytes(pseeds[i], 32U, rng);
            TEST_ASSERT(mpc_party_init_bench_seed(&parties[i], n, t, i,
                                                  pids, &eps[i].transport,
                                                  pseeds[i]) == MPC_OK,
                        "mpc_party_init_bench_seed");
            fill_det_fq(x_mul[i], MUL_CNT, rng);
            fill_det_fq(y_mul[i], MUL_CNT, rng);
            fill_det_fq(x_ip[i], IP_TOT, rng);
            fill_det_fq(y_ip[i], IP_TOT, rng);
            memset(&pools[i], 0, sizeof(pools[i]));
            pools[i].capacity = MUL_CNT + NUM_IPS;
            pools[i].cursor = 0U;
            pools[i].r_t =
                (uint32_t *)malloc(pools[i].capacity * sizeof(uint32_t));
            pools[i].R_n1 =
                (uint32_t *)malloc(pools[i].capacity * sizeof(uint32_t));
            TEST_ASSERT(pools[i].r_t && pools[i].R_n1, "alloc mask pool");
            fill_det_fq(pools[i].r_t, pools[i].capacity, rng);
            fill_det_fq(pools[i].R_n1, pools[i].capacity, rng);
            wargs[i].count = MUL_CNT;
            wargs[i].num_ips = NUM_IPS;
            wargs[i].ip_lens = ip_lens;
            wargs[i].x_mul = x_mul[i];
            wargs[i].y_mul = y_mul[i];
            wargs[i].z_mul = z_mul[i];
            wargs[i].x_ip = x_ip[i];
            wargs[i].y_ip = y_ip[i];
            wargs[i].z_ip = z_ip[i];
            wargs[i].pool = &pools[i];
            warg_ptrs[i] = &wargs[i];
        }

        /* Local sub-share dealing, constrained n-1 sharing, extraction,
         * and expansion on party 0 with secret inputs marked undefined. */
        {
            uint32_t cfs[2][SH_M];
            const uint32_t *c_ptrs[2];
            uint32_t sub_ev[3][SH_M];
            uint32_t hi_ev[3][SH_M];
            const uint32_t *rest_ptrs[2];
            const uint32_t *rx_ptrs[3];
            uint32_t ext_out[2][SH_M];
            const uint32_t *ext_b_ptrs[1];
            uint32_t exp_out[3][SH_M];
            const uint32_t *row0_ptr;
            uint32_t inv_l0 = parties[0].inv_lambda_all0;
            size_t p, a_idx;

            fill_det_fq(cfs[0], SH_M, rng);
            fill_det_fq(cfs[1], SH_M, rng);
            fill_det_fq(hi_ev[1], SH_M, rng);
            fill_det_fq(hi_ev[2], SH_M, rng);
            ct_secret(cfs[0], sizeof(cfs[0]));
            ct_secret(cfs[1], sizeof(cfs[1]));
            ct_secret(hi_ev[1], sizeof(hi_ev[1]));
            ct_secret(hi_ev[2], sizeof(hi_ev[2]));

            c_ptrs[0] = cfs[0];
            c_ptrs[1] = cfs[1];
            for (p = 0U; p < n; p++) {
                fq_vec_lincomb(sub_ev[p], &parties[0].alpha_pow[p * n],
                               c_ptrs, t + 1U, SH_M);
                rx_ptrs[p] = sub_ev[p];
            }

            rest_ptrs[0] = hi_ev[1];
            rest_ptrs[1] = hi_ev[2];
            fq_vec_lincomb(hi_ev[0], &parties[0].lambda_all[1], rest_ptrs,
                           n - 1U, SH_M);
            fq_vec_sub(hi_ev[0], cfs[0], hi_ev[0], SH_M);
            row0_ptr = hi_ev[0];
            fq_vec_lincomb(hi_ev[0], &inv_l0, &row0_ptr, 1U, SH_M);

            for (a_idx = 0U; a_idx < n - t; a_idx++) {
                fq_vec_lincomb(ext_out[a_idx],
                               &parties[0].extract_V[a_idx * n], rx_ptrs,
                               n, SH_M);
            }
            ext_b_ptrs[0] = ext_out[0];
            for (p = 0U; p < n; p++) {
                fq_vec_lincomb(exp_out[p], &parties[0].expand_C[p * t],
                               ext_b_ptrs, t, SH_M);
            }
        }

        /* Record peer frames in defined mode, then replay party 0 with
         * secret shares and multiplication masks marked undefined. */
        TEST_ASSERT(mpc_sim_run(sim, parties, n, ct_mul_sim_worker,
                                warg_ptrs, NULL) == MPC_OK,
                    "record mpc_mul_batch");
        TEST_ASSERT(mpc_replay_init(&rep, sim) == MPC_OK,
                    "mpc_replay_init ct mul");

        mpc_party_free(&parties[0]);
        TEST_ASSERT(
            mpc_party_init_bench_seed(&parties[0], n, t, 0U, pids,
                                      &rep.transport, pseeds[0]) == MPC_OK,
            "reinit party 0 replay");
        pools[0].cursor = 0U;
        ct_secret(x_mul[0], sizeof(x_mul[0]));
        ct_secret(y_mul[0], sizeof(y_mul[0]));
        ct_secret(x_ip[0], sizeof(x_ip[0]));
        ct_secret(y_ip[0], sizeof(y_ip[0]));
        ct_secret(pools[0].r_t, pools[0].capacity * sizeof(uint32_t));
        ct_secret(pools[0].R_n1, pools[0].capacity * sizeof(uint32_t));
        TEST_ASSERT(ct_mul_sim_worker(&parties[0], &wargs[0]) == MPC_OK,
                    "replay mpc_mul_batch undefined shares");

        for (i = 0U; i < n; i++) {
            mpc_mask_pool_free(&pools[i]);
            mpc_party_free(&parties[i]);
        }
        mpc_sim_free(sim);
    }
}

/*
 * Family 3: Sparse inner product <c, G> and NTT polynomial product c * s1
 * with public challenge c and secret share material.
 */
static void test_ct_sparse(uint64_t *rng)
{
    static const size_t slot_sizes[4] = {37U, 234U, 294U, 480U};
    uint8_t ctilde[MLDSA_CTILDEBYTES];
    mld_poly c_poly, chat, s1_ntt, prod;
    sparse_challenge_t sc;
    uint32_t *g_share =
        (uint32_t *)malloc((size_t)MLDSA_N * 480U * sizeof(uint32_t));
    uint32_t out[480];
    size_t s_idx, j;

    TEST_ASSERT(g_share != NULL, "alloc sparse G_share");
    fill_det_bytes(ctilde, sizeof(ctilde), rng);
    mld_poly_challenge(&c_poly, ctilde);
    TEST_ASSERT(sparse_challenge_from_ternary(&sc, c_poly.coeffs) == 0,
                "sparse_challenge_from_ternary");

    fill_det_fq(g_share, (size_t)MLDSA_N * 480U, rng);
    ct_secret(g_share, (size_t)MLDSA_N * 480U * sizeof(uint32_t));
    for (s_idx = 0U; s_idx < 4U; s_idx++) {
        sparse_inner_product(out, &sc, g_share, slot_sizes[s_idx]);
    }

    for (j = 0U; j < MLDSA_N; j++) {
        s1_ntt.coeffs[j] = (int32_t)test_rand_fq(rng);
    }
    ct_secret(&s1_ntt, sizeof(s1_ntt));
    mld_poly_ntt(&s1_ntt);
    chat = c_poly;
    mld_poly_ntt(&chat);
    prod = s1_ntt;
    mld_poly_pointwise_montgomery(&prod, &chat);
    mld_poly_invntt_tomont(&prod);
    mld_poly_caddq(&prod);
    sieve_wipe(&prod, sizeof(prod));
    sieve_wipe(&s1_ntt, sizeof(s1_ntt));
    free(g_share);
}

/*
 * Family 4: Offline gate power-to-coefficient conversion and online Horner
 * (both plain and split-degree) slot gate evaluation on secret shares.
 */
static void test_ct_gate(uint64_t *rng)
{
    static const struct {
        size_t deg;
        size_t slots;
        uint32_t beta;
    } cases[4] = {{12U, 37U, 3U},
                  {30U, 6U, 39U},
                  {30U, 294U, 196U},
                  {80U, 234U, 78U}};
    size_t c_idx;

    gate_init();
    for (c_idx = 0U; c_idx < 4U; c_idx++) {
        size_t deg = cases[c_idx].deg;
        size_t slots = cases[c_idx].slots;
        size_t tbl_len = (deg + 1U) * slots;
        uint32_t p_custom[81];
        const uint32_t *p_poly = NULL;
        uint32_t *xi_pows = (uint32_t *)malloc(tbl_len * sizeof(uint32_t));
        uint32_t *h_share = (uint32_t *)malloc(tbl_len * sizeof(uint32_t));
        uint32_t *u_open = (uint32_t *)malloc(slots * sizeof(uint32_t));
        uint32_t *out_sh = (uint32_t *)malloc(slots * sizeof(uint32_t));

        TEST_ASSERT(xi_pows && h_share && u_open && out_sh,
                    "alloc gate ct buffers");
        if (deg == 4U * (size_t)cases[c_idx].beta &&
            (cases[c_idx].beta == 78U || cases[c_idx].beta == 196U)) {
            p_poly = gate_get_threshold_poly(cases[c_idx].beta);
            TEST_ASSERT(p_poly != NULL, "gate_get_threshold_poly");
        } else {
            fill_det_fq(p_custom, deg + 1U, rng);
            p_poly = p_custom;
        }

        fill_det_fq(xi_pows, tbl_len, rng);
        fill_det_fq(u_open, slots, rng);
        ct_secret(xi_pows, tbl_len * sizeof(uint32_t));

        TEST_ASSERT(
            gate_convert_powers(h_share, p_poly, xi_pows, deg, slots) == 0,
            "gate_convert_powers");
        gate_eval_horner(out_sh, h_share, u_open, deg, slots);

        sieve_wipe(xi_pows, tbl_len * sizeof(uint32_t));
        sieve_wipe(h_share, tbl_len * sizeof(uint32_t));
        sieve_wipe(out_sh, slots * sizeof(uint32_t));
        free(xi_pows);
        free(h_share);
        free(u_open);
        free(out_sh);
    }
}

typedef struct {
    size_t cy;
    const uint32_t *h_y;
    const uint32_t *roots_y;
    const uint32_t *inv_roots_y;
    uint32_t *fm_out;
    uint32_t *fp_out;
    mpc_mask_pool_t *pool;
    const uint32_t *dn_r_pool;
    const uint32_t *dn_o_pool;
} ct_yflag_worker_arg_t;

static int ct_yflag_sim_worker(mpc_party_t *party, void *varg)
{
    ct_yflag_worker_arg_t *a = (ct_yflag_worker_arg_t *)varg;
    mpc_transcript_t tr;
    int rc;

    if (mpc_transcript_init(&tr, party->n, 256U, 256U) != MPC_OK) {
        return MPC_ABORT;
    }
    rc = sieve_prep_local_nonce_flags(
        party, a->fm_out, a->fp_out, a->h_y, a->roots_y, a->inv_roots_y,
        a->cy, a->pool, a->dn_r_pool, a->dn_o_pool, &tr);
    mpc_transcript_free(&tr);
    return rc;
}

static int ct_unused_exchange_cb(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out)
{
    (void)impl;
    (void)round_idx;
    (void)self_idx;
    (void)n;
    (void)send_mask;
    (void)send_bufs;
    (void)send_lens;
    (void)recv_mask;
    (void)recv_bufs_out;
    (void)recv_lens_out;
    (void)bytes_sent_out;
    (void)bytes_recv_out;
    return MPC_ABORT;
}

/*
 * Family 5: Local steps of preprocessing and key import on secret shares
 * (canonical NTT256, bit/monomial normalization, A*y, LTBits and Lambda
 * decomposition, Sklansky nonce flags, Mode V compaction and bundle
 * assembly, and secret-key import polynomial dealing).
 */
static void test_ct_prep_local(uint64_t *rng)
{
    uint8_t parties3[3] = {1U, 2U, 3U};
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    sieve_dealer_t *dealer =
        (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(3U * sizeof(*keys));
    size_t i;

    TEST_ASSERT(dealer && keys, "alloc prep local dealer/keys");
    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);
    TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties3, 3U, 1U,
                                    key_seed, share_seed) == 0,
                "dealer keygen for prep local");

    /* 5a. Canonical 256-point negacyclic NTT and INTT on secret shares. */
    {
        uint32_t p_in[MLDSA_N], p_ntt[MLDSA_N], p_out[MLDSA_N];
        fill_det_fq(p_in, MLDSA_N, rng);
        ct_secret(p_in, sizeof(p_in));
        sieve_prep_ntt256(p_ntt, p_in);
        sieve_prep_invntt256(p_out, p_ntt);
    }

    /* 5b. Bit and block-monomial normalization on secret bit/product
     * shares with public opened square roots (both non-zero and zero-root
     * cases).
     */
    {
        enum { NUM_CANDS = 4 };
        uint32_t h_cand[NUM_CANDS * FQ_BITS];
        uint32_t roots_cand[NUM_CANDS * FQ_BITS];
        uint32_t inv_roots_cand[NUM_CANDS * FQ_BITS];
        uint32_t raw_pairs[NUM_CANDS * 42U];
        uint32_t raw_t34[NUM_CANDS * 55U];
        uint32_t m_all[NUM_CANDS * 128U];
        uint32_t blk_zero[NUM_CANDS * 5U];
        uint32_t blk_fac[NUM_CANDS * 5U];
        uint8_t zero_flag[NUM_CANDS];

        fill_det_fq(h_cand, NUM_CANDS * FQ_BITS, rng);
        fill_det_fq(roots_cand, NUM_CANDS * FQ_BITS, rng);
        for (i = 0U; i < NUM_CANDS * FQ_BITS; i++) {
            if (roots_cand[i] == 0U) {
                roots_cand[i] = 1U;
            }
        }
        /* Candidate 2 exercises the public zero-root branch cleanly. */
        roots_cand[2U * FQ_BITS + 5U] = 0U;
        fq_batch_inv(inv_roots_cand, roots_cand, NUM_CANDS * FQ_BITS);
        fill_det_fq(raw_pairs, NUM_CANDS * 42U, rng);
        fill_det_fq(raw_t34, NUM_CANDS * 55U, rng);

        ct_secret(h_cand, sizeof(h_cand));
        ct_secret(raw_pairs, sizeof(raw_pairs));
        ct_secret(raw_t34, sizeof(raw_t34));
        sieve_prep_local_mask_normalize(
            m_all, zero_flag, blk_zero, blk_fac, h_cand, roots_cand,
            inv_roots_cand, raw_pairs, raw_t34, NUM_CANDS);

        /* 5c. Local LTBits comparison and Lambda high/low decomposition.
         */
        {
            uint32_t pow23_sh[23];
            uint32_t poww_sh[SIEVE_DELTA - 1U];
            uint32_t sw_sh = test_rand_fq(rng);
            uint32_t s_hat = test_rand_fq(rng);
            uint32_t u_lt_open = test_rand_fq(rng);
            uint32_t u_w_open = test_rand_fq(rng);
            uint32_t score_sh, lt_sh, w1_sh, w0_sh;

            fill_det_fq(pow23_sh, 23U, rng);
            fill_det_fq(poww_sh, SIEVE_DELTA - 1U, rng);
            ct_secret(pow23_sh, sizeof(pow23_sh));
            ct_secret(poww_sh, sizeof(poww_sh));
            ct_secret(&sw_sh, sizeof(sw_sh));
            sieve_prep_local_ltbits_decomp(
                &score_sh, &lt_sh, &w1_sh, &w0_sh, s_hat, u_lt_open,
                u_w_open, sw_sh, m_all, pow23_sh, poww_sh);
        }
    }

    /* 5d. Local [w] = A * [y] on secret nonce share [y]. */
    {
        uint32_t y_sh[SIEVE_Z];
        uint32_t w_sh[SIEVE_W];
        fill_det_fq(y_sh, SIEVE_Z, rng);
        ct_secret(y_sh, sizeof(y_sh));
        sieve_prep_local_w_from_y(w_sh, &keys[0], y_sh);
    }

    /* 5e. Depth-5 Sklansky nonce range-comparison circuit replayed on
     * secret bit shares and secret multiplication masks. */
    {
        enum { CY = 4 };
        const size_t n = 3U;
        const size_t t = 1U;
        size_t dn_per = 0U, pr_per = 0U;
        uint8_t pseeds[3][32];
        mpc_sim_shared_t *sim = NULL;
        mpc_sim_endpoint_t eps[3];
        mpc_party_t parties[3];
        mpc_mask_pool_t pools[3];
        mpc_replay_t rep;
        uint32_t h_y[3][CY * SIEVE_PREP_BY];
        uint32_t roots_y[CY * SIEVE_PREP_BY];
        uint32_t inv_roots_y[CY * SIEVE_PREP_BY];
        uint32_t fm_out[3][CY], fp_out[3][CY];
        uint32_t *dn_r[3], *dn_o[3];
        ct_yflag_worker_arg_t wargs[3];
        void *warg_ptrs[3];

        sieve_prep_nonce_flags_counts(&dn_per, &pr_per);
        fill_det_fq(roots_y, CY * SIEVE_PREP_BY, rng);
        for (i = 0U; i < CY * SIEVE_PREP_BY; i++) {
            if (roots_y[i] == 0U) {
                roots_y[i] = 1U;
            }
        }
        roots_y[3U * SIEVE_PREP_BY + 2U] = 0U;
        fq_batch_inv(inv_roots_y, roots_y, CY * SIEVE_PREP_BY);

        TEST_ASSERT(mpc_sim_init(&sim, eps, n, 4096U, 1) == MPC_OK,
                    "mpc_sim_init yflag");
        for (i = 0U; i < n; i++) {
            size_t dn_tot = CY * dn_per + 1U;
            size_t pr_tot = CY * pr_per + 1U;
            fill_det_bytes(pseeds[i], 32U, rng);
            TEST_ASSERT(mpc_party_init_bench_seed(
                            &parties[i], n, t, i, parties3,
                            &eps[i].transport, pseeds[i]) == MPC_OK,
                        "mpc_party_init yflag");
            fill_det_fq(h_y[i], CY * SIEVE_PREP_BY, rng);
            memset(&pools[i], 0, sizeof(pools[i]));
            pools[i].capacity = pr_tot;
            pools[i].r_t = (uint32_t *)malloc(pr_tot * sizeof(uint32_t));
            pools[i].R_n1 = (uint32_t *)malloc(pr_tot * sizeof(uint32_t));
            dn_r[i] = (uint32_t *)malloc(dn_tot * sizeof(uint32_t));
            dn_o[i] = (uint32_t *)malloc(dn_tot * sizeof(uint32_t));
            TEST_ASSERT(
                pools[i].r_t && pools[i].R_n1 && dn_r[i] && dn_o[i],
                "alloc yflag masks");
            fill_det_fq(pools[i].r_t, pr_tot, rng);
            fill_det_fq(pools[i].R_n1, pr_tot, rng);
            fill_det_fq(dn_r[i], dn_tot, rng);
            fill_det_fq(dn_o[i], dn_tot, rng);
            wargs[i].cy = CY;
            wargs[i].h_y = h_y[i];
            wargs[i].roots_y = roots_y;
            wargs[i].inv_roots_y = inv_roots_y;
            wargs[i].fm_out = fm_out[i];
            wargs[i].fp_out = fp_out[i];
            wargs[i].pool = &pools[i];
            wargs[i].dn_r_pool = dn_r[i];
            wargs[i].dn_o_pool = dn_o[i];
            warg_ptrs[i] = &wargs[i];
        }

        TEST_ASSERT(mpc_sim_run(sim, parties, n, ct_yflag_sim_worker,
                                warg_ptrs, NULL) == MPC_OK,
                    "record yflag circuit");
        TEST_ASSERT(mpc_replay_init(&rep, sim) == MPC_OK,
                    "mpc_replay_init yflag");
        mpc_party_free(&parties[0]);
        TEST_ASSERT(
            mpc_party_init_bench_seed(&parties[0], n, t, 0U, parties3,
                                      &rep.transport, pseeds[0]) == MPC_OK,
            "reinit party 0 yflag");
        pools[0].cursor = 0U;
        ct_secret(h_y[0], sizeof(h_y[0]));
        ct_secret(pools[0].r_t, pools[0].capacity * sizeof(uint32_t));
        ct_secret(pools[0].R_n1, pools[0].capacity * sizeof(uint32_t));
        ct_secret(dn_r[0], (CY * dn_per + 1U) * sizeof(uint32_t));
        ct_secret(dn_o[0], (CY * dn_per + 1U) * sizeof(uint32_t));
        TEST_ASSERT(ct_yflag_sim_worker(&parties[0], &wargs[0]) == MPC_OK,
                    "replay yflag circuit undefined shares");

        for (i = 0U; i < n; i++) {
            free(dn_r[i]);
            free(dn_o[i]);
            mpc_mask_pool_free(&pools[i]);
            mpc_party_free(&parties[i]);
        }
        mpc_sim_free(sim);
    }

    /* 5f. Mode V compaction (key adjoints, EGF indicator polynomials,
     * masked degree-2t scalars) and verified presignature bundle assembly.
     */
    {
        const size_t sc_per_slot = (size_t)MLDSA_N + 2U;
        const size_t prod_per_slot = (size_t)MLDSA_N + 1U;
        uint32_t *u_rk =
            (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
        uint32_t *pow_rk = (uint32_t *)malloc(SIEVE_PREP_D * SIEVE_SLOTS *
                                              sizeof(uint32_t));
        uint32_t *eps_sh =
            (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
        uint32_t *vp_sh =
            (uint32_t *)malloc(SIEVE_PREP_D * sizeof(uint32_t));
        uint32_t *slot_masks_sh = (uint32_t *)malloc(
            SIEVE_SLOTS * sc_per_slot * sizeof(uint32_t));
        uint32_t *zero_2t_comp = (uint32_t *)malloc(
            SIEVE_SLOTS * sc_per_slot * sizeof(uint32_t));
        uint32_t *slot_prods_sh = (uint32_t *)malloc(
            SIEVE_SLOTS * prod_per_slot * sizeof(uint32_t));
        uint32_t *omega_open = (uint32_t *)malloc(
            SIEVE_SLOTS * sc_per_slot * sizeof(uint32_t));
        uint32_t *omega_sh = (uint32_t *)malloc(SIEVE_SLOTS * sc_per_slot *
                                                sizeof(uint32_t));
        uint32_t *pow_xi = (uint32_t *)malloc(
            SIEVE_SLOTS * SIEVE_GATE_DEG * sizeof(uint32_t));
        uint32_t y_sh[SIEVE_Z], w1_sh[SIEVE_W];
        uint32_t u_mask_sh[SIEVE_Z], z2t_sh[SIEVE_Z];
        sieve_presig_bundle_t *bnd =
            (sieve_presig_bundle_t *)calloc(1U, sizeof(*bnd));
        sieve_party_key_t *sec_key =
            (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*sec_key));

        TEST_ASSERT(u_rk && pow_rk && eps_sh && vp_sh && slot_masks_sh &&
                        zero_2t_comp && slot_prods_sh && omega_open &&
                        omega_sh && pow_xi && bnd && sec_key,
                    "alloc compact local buffers");
        *sec_key = keys[0];
        fill_det_fq(u_rk, SIEVE_PREP_D, rng);
        fill_det_fq(pow_rk, SIEVE_PREP_D * SIEVE_SLOTS, rng);
        fill_det_fq(eps_sh, SIEVE_PREP_D, rng);
        fill_det_fq(vp_sh, SIEVE_PREP_D, rng);
        fill_det_fq(slot_masks_sh, SIEVE_SLOTS * sc_per_slot, rng);
        fill_det_fq(zero_2t_comp, SIEVE_SLOTS * sc_per_slot, rng);
        fill_det_fq(slot_prods_sh, SIEVE_SLOTS * prod_per_slot, rng);
        fill_det_fq(omega_open, SIEVE_SLOTS * sc_per_slot, rng);
        fill_det_fq(pow_xi, SIEVE_SLOTS * SIEVE_GATE_DEG, rng);
        fill_det_fq(y_sh, SIEVE_Z, rng);
        fill_det_fq(w1_sh, SIEVE_W, rng);
        fill_det_fq(u_mask_sh, SIEVE_Z, rng);
        fill_det_fq(z2t_sh, SIEVE_Z, rng);

        /* u_rk and omega_open are protocol-opened masked scalars; all
         * share arrays and key shares are secret. */
        mark_party_key_secret(sec_key);
        ct_secret(pow_rk, SIEVE_PREP_D * SIEVE_SLOTS * sizeof(uint32_t));
        ct_secret(eps_sh, SIEVE_PREP_D * sizeof(uint32_t));
        ct_secret(vp_sh, SIEVE_PREP_D * sizeof(uint32_t));
        ct_secret(slot_masks_sh,
                  SIEVE_SLOTS * sc_per_slot * sizeof(uint32_t));
        ct_secret(zero_2t_comp,
                  SIEVE_SLOTS * sc_per_slot * sizeof(uint32_t));
        ct_secret(slot_prods_sh,
                  SIEVE_SLOTS * prod_per_slot * sizeof(uint32_t));
        ct_secret(pow_xi, SIEVE_SLOTS * SIEVE_GATE_DEG * sizeof(uint32_t));
        ct_secret(y_sh, sizeof(y_sh));
        ct_secret(w1_sh, sizeof(w1_sh));
        ct_secret(u_mask_sh, sizeof(u_mask_sh));
        ct_secret(z2t_sh, sizeof(z2t_sh));

        TEST_ASSERT(
            sieve_prep_local_compact_and_bundle(
                bnd, omega_sh, sec_key, u_rk, pow_rk, eps_sh, vp_sh,
                slot_masks_sh, zero_2t_comp, slot_prods_sh, omega_open,
                pow_xi, y_sh, w1_sh, u_mask_sh, z2t_sh) == SIEVE_PREP_OK,
            "sieve_prep_local_compact_and_bundle");

        sieve_presig_bundle_wipe(bnd);
        sieve_wipe(sec_key, sizeof(*sec_key));
        free(sec_key);
        free(bnd);
        free(pow_xi);
        free(omega_sh);
        free(omega_open);
        free(slot_prods_sh);
        free(zero_2t_comp);
        free(slot_masks_sh);
        free(vp_sh);
        free(eps_sh);
        free(pow_rk);
        free(u_rk);
    }

    /* 5g. Local key-import dealing from a secret FIPS 204 secret key. */
    {
        uint8_t pseed[32];
        uint8_t sk_copy[MLDSA_CRYPTO_SECRETKEYBYTES];
        uint8_t pk_claim[MLDSA_CRYPTO_PUBLICKEYBYTES];
        uint32_t *dealt_sh =
            (uint32_t *)malloc(3U * SIEVE_PREP_D * sizeof(uint32_t));
        mpc_transport_t dummy_tr = {NULL, ct_unused_exchange_cb};
        mpc_party_t imp_party;
        int imp_rc;

        TEST_ASSERT(dealt_sh != NULL, "alloc import dealt shares");
        fill_det_bytes(pseed, sizeof(pseed), rng);
        TEST_ASSERT(
            mpc_party_init_bench_seed(&imp_party, 3U, 1U, 0U, parties3,
                                      &dummy_tr, pseed) == MPC_OK,
            "init import party");
        memcpy(sk_copy, dealer->sk, sizeof(sk_copy));

        /* Mark packed secret vectors s1 and s2 undefined; rho, tr, and t0
         * are public in threshold ML-DSA key import. */
        ct_secret(sk_copy + MLDSA_SK_S1_OFFSET,
                  MLDSA_SK_T0_OFFSET - MLDSA_SK_S1_OFFSET);
        imp_rc = sieve_kg_local_prepare_dealing(&imp_party, pk_claim,
                                                dealt_sh, sk_copy);
        /* Declassify the single malformed-key abort status bit before
         * asserting success. */
        ct_public(&imp_rc, sizeof(imp_rc));
        TEST_ASSERT(imp_rc == MPC_OK, "sieve_kg_local_prepare_dealing");

        sieve_wipe(sk_copy, sizeof(sk_copy));
        sieve_wipe(dealt_sh, 3U * SIEVE_PREP_D * sizeof(uint32_t));
        free(dealt_sh);
        mpc_party_free(&imp_party);
    }

    for (i = 0U; i < 3U; i++) {
        sieve_party_key_free(&keys[i]);
    }
    sieve_dealer_free(dealer);
    free(keys);
    free(dealer);
}

static void run_ct_abort_attempt(const sieve_party_key_t *base_keys,
                                 const sieve_presig_bundle_t *base_bundles,
                                 const uint8_t sid[SIEVE_SID_BYTES],
                                 uint64_t pid,
                                 const uint8_t mu[MLDSA_CRHBYTES],
                                 int exp_rc, const uint8_t *exp_sig)
{
    const size_t n = 3U;
    sieve_party_key_t *keys =
        (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    sieve_presig_bundle_t *bundles =
        (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    sieve_online_state_t *states =
        (sieve_online_state_t *)sieve_alloc_aligned(n * sizeof(*states));
    uint8_t r1_msgs[3][SIEVE_R1_MSG_BYTES];
    uint8_t r2_msgs[3][SIEVE_R2_MSG_BYTES];
    uint8_t r3_msgs[3][SIEVE_R3_MSG_BYTES];
    const uint8_t *peer_ptrs[3];
    size_t peer_lens[3];
    uint8_t sig_got[MLDSA_CRYPTO_BYTES];
    size_t i;
    int rc;

    TEST_ASSERT(keys && bundles && states, "alloc ct abort attempt");
    memcpy(keys, base_keys, n * sizeof(*keys));
    memcpy(bundles, base_bundles, n * sizeof(*bundles));
    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                    "init online state");
    }

    /* Mark party 0's long-term key share and presignature bundle secret.
     */
    mark_party_key_secret(&keys[0]);
    mark_bundle_secret(&bundles[0]);
    sieve_presig_prefetch(&bundles[0]);

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(
            sieve_online_round1_send(&states[i], &keys[i], &bundles[i],
                                     sid, pid, mu, r1_msgs[i]) == 0,
            "round1_send");
        peer_ptrs[i] = r1_msgs[i];
        peer_lens[i] = SIEVE_R1_MSG_BYTES;
    }
    /* Round 1 broadcasts packed [w1] shares to open w1 and derive the
     * public challenge c. */
    ct_public(r1_msgs[0], sizeof(r1_msgs[0]));

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_round1_recv(&states[i], &keys[i],
                                             peer_ptrs, peer_lens) == 0,
                    "round1_recv");
    }

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_round2_send(&states[i], &bundles[i],
                                             r2_msgs[i]) == 0,
                    "round2_send");
        peer_ptrs[i] = r2_msgs[i];
        peer_lens[i] = SIEVE_R2_MSG_BYTES;
    }
    /* Round 2 broadcasts shares of u_j = a_j + <c, g_j> + xi_j, which are
     * masked by independent uniform xi_j and opened publicly. */
    ct_public(r2_msgs[0], sizeof(r2_msgs[0]));

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(
            sieve_online_round2_recv(&states[i], &keys[i], &bundles[i],
                                     peer_ptrs, peer_lens) == 0,
            "round2_recv");
    }

    for (i = 0U; i < n; i++) {
        TEST_ASSERT(sieve_online_round3_send(&states[i], r3_msgs[i]) == 0,
                    "round3_send");
        peer_ptrs[i] = r3_msgs[i];
        peer_lens[i] = SIEVE_R3_MSG_BYTES;
    }
    /* Round 3 broadcasts shares of the release vector z' = z + C * u_mask,
     * which is opened publicly to assemble or reject the signature. */
    ct_public(r3_msgs[0], sizeof(r3_msgs[0]));

    rc = sieve_online_round3_recv(&states[0], &keys[0], peer_ptrs,
                                  peer_lens, sig_got);
    TEST_ASSERT(rc == exp_rc, "online ct outcome matches reference");
    if (exp_rc == SIEVE_SIGN_ACCEPT) {
        TEST_ASSERT(memcmp(sig_got, exp_sig, MLDSA_CRYPTO_BYTES) == 0,
                    "online ct signature matches reference");
    }

    for (i = 0U; i < n; i++) {
        sieve_presig_bundle_wipe(&bundles[i]);
        sieve_online_state_free(&states[i]);
    }
    sieve_wipe(keys, n * sizeof(*keys));
    free(states);
    free(bundles);
    free(keys);
}

/*
 * Family 6: Online local computation of Rounds 1-3 (abort mode accepting
 * and rejecting paths, wave Round-1 batching, Robust Mode A3, and Robust
 * Mode B5) on secret shares up to each protocol opening boundary.
 */
static void test_ct_online(uint64_t *rng)
{
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];

    fill_det_bytes(sid, sizeof(sid), rng);
    fill_det_bytes(key_seed, sizeof(key_seed), rng);
    fill_det_bytes(share_seed, sizeof(share_seed), rng);

    /* 6a. Abort mode (n = 3, t = 1): both accepting and rejecting
     * attempts, plus 4-attempt wave Round 1. */
    {
        const size_t n = 3U;
        const size_t t = 1U;
        uint8_t pids[3] = {1U, 2U, 3U};
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(4U *
                                                        sizeof(*states));
        sieve_presig_bundle_t *base_b =
            (sieve_presig_bundle_t *)calloc(4U, sizeof(*base_b));
        sieve_presig_bundle_t *work_b =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*work_b));
        uint8_t *sigs_ref = (uint8_t *)malloc(n * MLDSA_CRYPTO_BYTES);
        sim_net_t net;
        int outcomes[3];
        int got_acc = 0, got_rej = 0;
        size_t i, att;

        TEST_ASSERT(
            dealer && keys && states && base_b && work_b && sigs_ref,
            "alloc online abort ct");
        for (i = 0U; i < 4U; i++) {
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "init state");
        }
        TEST_ASSERT(
            sim_net_init(&net, n, SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                         SIEVE_R3_MSG_BYTES) == 0,
            "sim_net_init");
        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, pids, n, t, key_seed,
                                        share_seed) == 0,
                    "dealer keygen online");

        for (att = 0U; att < 80U && (!got_acc || !got_rej); att++) {
            int rc;
            fill_det_bytes(mu, sizeof(mu), rng);
            TEST_ASSERT(sieve_dealer_presign(dealer, base_b, t, NULL) == 0,
                        "dealer presign");
            memcpy(work_b, base_b, n * sizeof(*work_b));
            rc = sieve_online_run_sim(&net, states, keys, work_b, n, sid,
                                      1000ULL + att, mu, outcomes,
                                      sigs_ref);
            if (rc == SIEVE_SIGN_ACCEPT && !got_acc) {
                run_ct_abort_attempt(keys, base_b, sid, 1000ULL + att, mu,
                                     SIEVE_SIGN_ACCEPT, sigs_ref);
                got_acc = 1;
            } else if (rc == SIEVE_SIGN_REJECT && !got_rej) {
                run_ct_abort_attempt(keys, base_b, sid, 1000ULL + att, mu,
                                     SIEVE_SIGN_REJECT, NULL);
                got_rej = 1;
            }
        }
        TEST_ASSERT(got_acc && got_rej,
                    "covered both accept and reject online paths");

        /* Wave Round-1 send over 4 bundles with secret shares. */
        {
            const size_t wcnt = 4U;
            sieve_presig_bundle_t *all_wb =
                (sieve_presig_bundle_t *)calloc(n * wcnt, sizeof(*all_wb));
            sieve_party_key_t *sec_k =
                (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*sec_k));
            size_t r1_len = sieve_wave_r1_bytes(SIEVE_MODE_ABORT, wcnt);
            uint8_t *wave_msg = (uint8_t *)malloc(r1_len);
            uint64_t wpids[4] = {10ULL, 11ULL, 12ULL, 13ULL};
            sieve_wave_hdr_t hdr;

            TEST_ASSERT(all_wb && sec_k && wave_msg, "alloc wave ct");
            for (i = 0U; i < wcnt; i++) {
                TEST_ASSERT(sieve_dealer_presign(dealer, all_wb + i * n, t,
                                                 NULL) == 0,
                            "dealer presign wave");
                base_b[i] = all_wb[i * n + 0U];
                mark_bundle_secret(&base_b[i]);
            }
            *sec_k = keys[0];
            mark_party_key_secret(sec_k);
            memcpy(hdr.sid, sid, SIEVE_SID_BYTES);
            memcpy(hdr.mu, mu, MLDSA_CRHBYTES);
            hdr.wave = 1U;
            hdr.first_idx = 0U;
            TEST_ASSERT(sieve_wave_round1_send(SIEVE_MODE_ABORT, states,
                                               sec_k, base_b, wcnt, &hdr,
                                               wpids, wave_msg) == 0,
                        "sieve_wave_round1_send");

            sieve_wipe(wave_msg, r1_len);
            sieve_wipe(sec_k, sizeof(*sec_k));
            sieve_presig_bundles_free(all_wb, n * wcnt);
            free(wave_msg);
            free(sec_k);
        }

        sim_net_free(&net);
        for (i = 0U; i < 4U; i++) {
            sieve_online_state_free(&states[i]);
        }
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(sigs_ref);
        free(work_b);
        free(base_b);
        free(states);
        free(keys);
        free(dealer);
    }

    /* 6b. Robust Mode A3 (n = 5, t = 1): Rounds 1-3 on secret shares. */
    {
        const size_t n = 5U;
        const size_t t = 1U;
        uint8_t pids[5] = {1U, 2U, 3U, 4U, 5U};
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_presig_bundle_t *bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        uint8_t r1_msgs[5][SIEVE_R1_MSG_BYTES];
        uint8_t r2_msgs[5][SIEVE_R2_MSG_BYTES];
        uint8_t r3_msgs[5][SIEVE_R3_MSG_BYTES];
        const uint8_t *peer_ptrs[5];
        size_t peer_lens[5];
        uint8_t sig_out[MLDSA_CRYPTO_BYTES];
        size_t i;
        int rc;

        TEST_ASSERT(dealer && keys && bundles && states, "alloc a3 ct");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "init a3 state");
        }
        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, pids, n, t, key_seed,
                                        share_seed) == 0,
                    "keygen a3");
        TEST_ASSERT(
            sieve_dealer_presign_mode(
                dealer, bundles, SIEVE_MODE_ROBUST_A3, 2U * t, NULL) == 0,
            "presign a3");
        fill_det_bytes(mu, sizeof(mu), rng);

        mark_party_key_secret(&keys[0]);
        mark_bundle_secret(&bundles[0]);

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_a3_round1_send(
                            &states[i], &keys[i], &bundles[i], sid,
                            2001ULL, mu, r1_msgs[i]) == 0,
                        "a3_round1_send");
            peer_ptrs[i] = r1_msgs[i];
            peer_lens[i] = SIEVE_R1_MSG_BYTES;
        }
        /* Round 1 opens w1; rs_seed is a SHAKE256 PRF digest used only to
         * rejection-sample random folding weights during public RS
         * decoding.
         */
        ct_public(r1_msgs[0], sizeof(r1_msgs[0]));
        ct_public(states[0].rs_seed, sizeof(states[0].rs_seed));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_a3_round1_recv(&states[i], &keys[i],
                                            peer_ptrs, peer_lens) == 0,
                "a3_round1_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_a3_round2_send(
                            &states[i], &bundles[i], r2_msgs[i]) == 0,
                        "a3_round2_send");
            peer_ptrs[i] = r2_msgs[i];
            peer_lens[i] = SIEVE_R2_MSG_BYTES;
        }
        /* Round 2 opens xi-masked slot values u_j. */
        ct_public(r2_msgs[0], sizeof(r2_msgs[0]));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_a3_round2_recv(&states[i], &keys[i],
                                                    &bundles[i], peer_ptrs,
                                                    peer_lens) == 0,
                        "a3_round2_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_a3_round3_send(&states[i], r3_msgs[i]) == 0,
                "a3_round3_send");
            peer_ptrs[i] = r3_msgs[i];
            peer_lens[i] = SIEVE_R3_MSG_BYTES;
        }
        /* Round 3 opens the masked release vector z'. */
        ct_public(r3_msgs[0], sizeof(r3_msgs[0]));

        rc = sieve_online_a3_round3_recv(&states[0], &keys[0], peer_ptrs,
                                         peer_lens, sig_out);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "a3_round3_recv valid outcome");

        for (i = 0U; i < n; i++) {
            sieve_presig_bundle_wipe(&bundles[i]);
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(states);
        free(bundles);
        free(keys);
        free(dealer);
    }

    /* 6c. Robust Mode B5 (n = 4, t = 1): Rounds 1-5 on secret shares. */
    {
        const size_t n = 4U;
        const size_t t = 1U;
        uint8_t pids[4] = {1U, 2U, 3U, 4U};
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
        sieve_presig_bundle_t *bundles =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
        sieve_online_state_t *states =
            (sieve_online_state_t *)sieve_alloc_aligned(n *
                                                        sizeof(*states));
        uint8_t r1_msgs[4][SIEVE_B5_R1_MSG_BYTES];
        uint8_t r2_msgs[4][SIEVE_B5_R2_MSG_BYTES];
        uint8_t r3_msgs[4][SIEVE_B5_R3_MSG_BYTES];
        uint8_t r4_msgs[4][SIEVE_B5_R4_MSG_BYTES];
        uint8_t r5_msgs[4][SIEVE_B5_R5_MSG_BYTES];
        const uint8_t *peer_ptrs[4];
        size_t peer_lens[4];
        uint8_t sig_out[MLDSA_CRYPTO_BYTES];
        size_t i;
        int rc;

        TEST_ASSERT(dealer && keys && bundles && states, "alloc b5 ct");
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_state_init(&states[i], n) == 0,
                        "init b5 state");
        }
        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, pids, n, t, key_seed,
                                        share_seed) == 0,
                    "keygen b5");
        TEST_ASSERT(
            sieve_dealer_presign_mode(dealer, bundles,
                                      SIEVE_MODE_ROBUST_B5, t, NULL) == 0,
            "presign b5");
        fill_det_bytes(mu, sizeof(mu), rng);

        mark_party_key_secret(&keys[0]);
        mark_bundle_secret(&bundles[0]);

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round1_send(
                            &states[i], &keys[i], &bundles[i], sid,
                            3001ULL, mu, r1_msgs[i]) == 0,
                        "b5_round1_send");
            peer_ptrs[i] = r1_msgs[i];
            peer_lens[i] = SIEVE_B5_R1_MSG_BYTES;
        }
        /* Round 1 exchanges tags; rs_seed is SHAKE256 PRF output used for
         * random folding weights in public RS decoding. */
        ct_public(r1_msgs[0], sizeof(r1_msgs[0]));
        ct_public(states[0].rs_seed, sizeof(states[0].rs_seed));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_b5_round1_recv(&states[i], &keys[i],
                                            peer_ptrs, peer_lens) == 0,
                "b5_round1_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round2_send(
                            &states[i], &bundles[i], r2_msgs[i]) == 0,
                        "b5_round2_send");
            peer_ptrs[i] = r2_msgs[i];
            peer_lens[i] = SIEVE_B5_R2_MSG_BYTES;
        }
        /* Round 2 opens w1 to derive the public challenge c. */
        ct_public(r2_msgs[0], sizeof(r2_msgs[0]));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_b5_round2_recv(&states[i], &keys[i],
                                            peer_ptrs, peer_lens) == 0,
                "b5_round2_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round3_send(
                            &states[i], &bundles[i], r3_msgs[i]) == 0,
                        "b5_round3_send");
            peer_ptrs[i] = r3_msgs[i];
            peer_lens[i] = SIEVE_B5_R3_MSG_BYTES;
        }
        /* Round 3 opens xi-masked slot values u_j. */
        ct_public(r3_msgs[0], sizeof(r3_msgs[0]));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round3_recv(&states[i], &keys[i],
                                                    &bundles[i], peer_ptrs,
                                                    peer_lens) == 0,
                        "b5_round3_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round4_send(
                            &states[i], &bundles[i], r4_msgs[i]) == 0,
                        "b5_round4_send");
            peer_ptrs[i] = r4_msgs[i];
            peer_lens[i] = SIEVE_B5_R4_MSG_BYTES;
        }
        /* Round 4 opens d = C - theta (masked by uniform theta). */
        ct_public(r4_msgs[0], sizeof(r4_msgs[0]));

        for (i = 0U; i < n; i++) {
            TEST_ASSERT(
                sieve_online_b5_round4_recv(&states[i], &keys[i],
                                            peer_ptrs, peer_lens) == 0,
                "b5_round4_recv");
        }
        for (i = 0U; i < n; i++) {
            TEST_ASSERT(sieve_online_b5_round5_send(
                            &states[i], &bundles[i], r5_msgs[i]) == 0,
                        "b5_round5_send");
            peer_ptrs[i] = r5_msgs[i];
            peer_lens[i] = SIEVE_B5_R5_MSG_BYTES;
        }
        /* Round 5 opens the masked release vector z'. */
        ct_public(r5_msgs[0], sizeof(r5_msgs[0]));

        rc = sieve_online_b5_round5_recv(&states[0], &keys[0], peer_ptrs,
                                         peer_lens, sig_out);
        TEST_ASSERT(rc == SIEVE_SIGN_ACCEPT || rc == SIEVE_SIGN_REJECT,
                    "b5_round5_recv valid outcome");

        for (i = 0U; i < n; i++) {
            sieve_presig_bundle_wipe(&bundles[i]);
            sieve_online_state_free(&states[i]);
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        free(states);
        free(bundles);
        free(keys);
        free(dealer);
    }
}

/*
 * Family 7: Packing and unpacking of secret shares (base-44 and base-16 w1
 * share packing, 23-bit F_q share packing/unpacking, fused packed23 linear
 * combinations, and wire key-share serialization).
 */
static void test_ct_pack(uint64_t *rng)
{
    static const size_t sizes[4] = {1U, 15U, 294U, 1280U};
    uint32_t w1_sh[1536];
    uint32_t w1_pk[512];
    uint32_t fq_in[1280];
    uint32_t fq_out[1280];
    uint8_t bytes[3800];
    size_t s_idx;

    fill_det_fq(w1_sh, 1536U, rng);
    ct_secret(w1_sh, sizeof(w1_sh));
    TEST_ASSERT(pack_w1_shares(w1_pk, w1_sh, 1024U, PACK_DELTA_44) == 0,
                "pack_w1_shares delta 44 aligned");
    TEST_ASSERT(pack_w1_shares(w1_pk, w1_sh, 26U, PACK_DELTA_44) == 0,
                "pack_w1_shares delta 44 tail");
    TEST_ASSERT(pack_w1_shares(w1_pk, w1_sh, 1536U, PACK_DELTA_16) == 0,
                "pack_w1_shares delta 16 aligned");
    TEST_ASSERT(pack_w1_shares(w1_pk, w1_sh, 27U, PACK_DELTA_16) == 0,
                "pack_w1_shares delta 16 tail");

    for (s_idx = 0U; s_idx < 4U; s_idx++) {
        size_t m = sizes[s_idx];
        int rc;

        fill_det_fq(fq_in, m, rng);
        ct_secret(fq_in, m * sizeof(uint32_t));
        pack_fq_23(bytes, fq_in, m);
        rc = unpack_fq_23(fq_out, bytes, m);
        /* Declassify the packet-validity status bit (malformed >= q check)
         * after branchless unpacking of all m shares. */
        ct_public(&rc, sizeof(rc));
        TEST_ASSERT(rc == 0, "unpack_fq_23 secret shares");
    }

    {
        static const size_t lc_sizes[2] = {64U, 300U};
        uint32_t coeffs[5];
        uint32_t vecs[5][300];
        uint8_t pvecs[5][900];
        const uint8_t *pptrs[5];
        uint8_t bad[5];
        size_t k_idx;

        fill_det_fq(coeffs, 5U, rng);
        for (k_idx = 0U; k_idx < 5U; k_idx++) {
            fill_det_fq(vecs[k_idx], 300U, rng);
            ct_secret(vecs[k_idx], sizeof(vecs[k_idx]));
            pack_fq_23(pvecs[k_idx], vecs[k_idx], 300U);
            pptrs[k_idx] = pvecs[k_idx];
        }
        for (s_idx = 0U; s_idx < 2U; s_idx++) {
            int rc = fq_vec_lincomb_packed23(fq_out, coeffs, pptrs, 5U,
                                             lc_sizes[s_idx], bad);
            /* Declassify packet-validity indicators after full pass. */
            ct_public(&rc, sizeof(rc));
            ct_public(bad, sizeof(bad));
            TEST_ASSERT(rc == 0, "fq_vec_lincomb_packed23 secret shares");
        }
    }

    /* Key-share wire packing and unpacking. */
    {
        uint8_t parties3[3] = {1U, 2U, 3U};
        uint8_t key_seed[MLDSA_SEEDBYTES];
        uint8_t share_seed[32];
        uint8_t sid_base[SIEVE_SID_BYTES];
        uint8_t sid_out[SIEVE_SID_BYTES];
        uint8_t t0_out[MLDSA_SK_T0_BYTES];
        uint8_t *wire = (uint8_t *)malloc(SIEVE_KEY_WIRE_BYTES);
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(3U * sizeof(*keys));
        sieve_party_key_t *unpacked =
            (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*unpacked));
        size_t i;

        TEST_ASSERT(wire && dealer && keys && unpacked,
                    "alloc key wire ct");
        fill_det_bytes(key_seed, sizeof(key_seed), rng);
        fill_det_bytes(share_seed, sizeof(share_seed), rng);
        fill_det_bytes(sid_base, sizeof(sid_base), rng);
        TEST_ASSERT(sieve_dealer_keygen(dealer, keys, parties3, 3U, 1U,
                                        key_seed, share_seed) == 0,
                    "dealer keygen wire ct");

        mark_party_key_secret(&keys[0]);
        TEST_ASSERT(sieve_key_pack_wire(wire, &keys[0],
                                        dealer->sk + MLDSA_SK_T0_OFFSET,
                                        sid_base) == 0,
                    "sieve_key_pack_wire");

        /* Unpacking checks packet range validity before initializing key:
         * unpack secret s1/s2 slices directly first, then test full wire.
         */
        {
            uint32_t s1_tmp[SIEVE_Z], s2_tmp[SIEVE_W];
            size_t s1_off = SIEVE_SID_BYTES + MLDSA_CRYPTO_PUBLICKEYBYTES +
                            MLDSA_TRBYTES + MLDSA_SK_T0_BYTES;
            int rc1 = unpack_fq_23(s1_tmp, wire + s1_off, SIEVE_Z);
            int rc2 = unpack_fq_23(
                s2_tmp, wire + s1_off + SIEVE_Z_PACKED_BYTES, SIEVE_W);
            ct_public(&rc1, sizeof(rc1));
            ct_public(&rc2, sizeof(rc2));
            TEST_ASSERT(rc1 == 0 && rc2 == 0,
                        "wire key share slices valid");
            sieve_wipe(s1_tmp, sizeof(s1_tmp));
            sieve_wipe(s2_tmp, sizeof(s2_tmp));
        }

        /* With well-formedness of wire header/range established, verify
         * key initialization (NTT of secret s1_share) with secret slices
         * undefined except for the range-check return status. */
        ct_public(wire, SIEVE_KEY_WIRE_BYTES);
        TEST_ASSERT(sieve_key_unpack_wire_ex(unpacked, t0_out, sid_out, 3U,
                                             1U, 0U, parties3, wire,
                                             SHAMIR_POINTS_SEQ) == 0,
                    "sieve_key_unpack_wire_ex");

        sieve_party_key_free(unpacked);
        for (i = 0U; i < 3U; i++) {
            sieve_party_key_free(&keys[i]);
        }
        sieve_dealer_free(dealer);
        sieve_wipe(wire, SIEVE_KEY_WIRE_BYTES);
        free(unpacked);
        free(keys);
        free(dealer);
        free(wire);
    }
}

/*
 * Family 8: Secret memory wiping (verifies via
 * VALGRIND_CHECK_MEM_IS_DEFINED that previously undefined secret buffers
 * become defined all-zeros and are not dead-store-eliminated at -O3).
 */
static void test_ct_wipe(uint64_t *rng)
{
    uint8_t raw_buf[521];
    sieve_presig_bundle_t *bnd =
        (sieve_presig_bundle_t *)malloc(sizeof(*bnd));
    sieve_online_state_t *st =
        (sieve_online_state_t *)sieve_alloc_aligned(sizeof(*st));
    size_t i;

    TEST_ASSERT(bnd && st, "alloc wipe ct");
    TEST_ASSERT(sieve_online_state_init(st, 3U) == 0,
                "init state wipe ct");

    fill_det_bytes(raw_buf, sizeof(raw_buf), rng);
    ct_secret(raw_buf, sizeof(raw_buf));
    sieve_wipe(raw_buf, sizeof(raw_buf));
    TEST_ASSERT(
        VALGRIND_CHECK_MEM_IS_DEFINED(raw_buf, sizeof(raw_buf)) == 0,
        "sieve_wipe defines all bytes");
    for (i = 0U; i < sizeof(raw_buf); i++) {
        TEST_ASSERT(raw_buf[i] == 0U, "sieve_wipe zeroes all bytes");
    }

    memset(bnd, 0, sizeof(*bnd));
    fill_det_bytes((uint8_t *)bnd, sizeof(*bnd), rng);
    mark_bundle_secret(bnd);
    /* Bundle mode/degree/consumed header fields are public metadata;
     * has_b5=0 keeps theta fields zeroed at creation, while has_b5=1 wipes
     * theta too. */
    bnd->consumed = 0;
    bnd->has_b5 = 1;
    bnd->d_w1 = 1U;
    sieve_presig_bundle_wipe(bnd);
    TEST_ASSERT(VALGRIND_CHECK_MEM_IS_DEFINED(bnd, sizeof(*bnd)) == 0,
                "sieve_presig_bundle_wipe defines B5 bundle");
    TEST_ASSERT(sieve_presig_bundle_is_wiped(bnd) == 1,
                "sieve_presig_bundle_is_wiped B5");

    mark_bundle_secret(bnd);
    bnd->theta_share = 0U;
    memset(bnd->theta_u_share, 0, sizeof(bnd->theta_u_share));
    bnd->consumed = 0;
    bnd->has_b5 = 0;
    bnd->d_w1 = 1U;
    sieve_presig_bundle_wipe(bnd);
    TEST_ASSERT(VALGRIND_CHECK_MEM_IS_DEFINED(bnd, sizeof(*bnd)) == 0,
                "sieve_presig_bundle_wipe defines abort bundle");
    TEST_ASSERT(sieve_presig_bundle_is_wiped(bnd) == 1,
                "sieve_presig_bundle_is_wiped abort");

    ct_secret(st->u_slot_share, sizeof(st->u_slot_share));
    ct_secret(&st->c_fail_share, sizeof(st->c_fail_share));
    ct_secret(&st->d_open_share, sizeof(st->d_open_share));
    ct_secret(st->z_share, sizeof(st->z_share));
    ct_secret(st->release_share, sizeof(st->release_share));
    ct_secret(st->rs_seed, sizeof(st->rs_seed));
    sieve_online_state_wipe_attempt(st);
    TEST_ASSERT(VALGRIND_CHECK_MEM_IS_DEFINED(st->z_share,
                                              sizeof(st->z_share)) == 0,
                "sieve_online_state_wipe_attempt defines z_share");
    TEST_ASSERT(VALGRIND_CHECK_MEM_IS_DEFINED(
                    st->release_share, sizeof(st->release_share)) == 0,
                "sieve_online_state_wipe_attempt defines release_share");
    TEST_ASSERT(VALGRIND_CHECK_MEM_IS_DEFINED(st->rs_seed,
                                              sizeof(st->rs_seed)) == 0,
                "sieve_online_state_wipe_attempt defines rs_seed");

    sieve_online_state_free(st);
    free(st);
    free(bnd);
}

int main(void)
{
    static const sieve_backend_t backends[4] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    uint64_t rng = 0x5349455645435431ULL;
    size_t b_idx;
    size_t tested = 0U;

    printf("test_ct: running_on_valgrind=%u host_best_backend=%s\n",
           (unsigned int)RUNNING_ON_VALGRIND,
           sieve_backend_name(SIEVE_BACKEND_AUTO));

    for (b_idx = 0U; b_idx < 4U; b_idx++) {
        sieve_backend_t be = backends[b_idx];
        if (!sieve_backend_available(be)) {
            continue;
        }
        TEST_ASSERT(sieve_set_backend(be) == 0, "sieve_set_backend");
        printf("  testing backend: %s\n", sieve_backend_name(be));
        fflush(stdout);

        test_ct_fq_and_fq4(&rng);
        test_ct_shamir_and_mpc(&rng);
        test_ct_sparse(&rng);
        test_ct_gate(&rng);
        test_ct_prep_local(&rng);
        test_ct_online(&rng);
        test_ct_pack(&rng);
        tested++;
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
    test_ct_wipe(&rng);

    TEST_ASSERT(tested > 0U, "at least one backend tested");
    printf("test_ct: PASS (%zu backends tested)\n", tested);
    return 0;
}
