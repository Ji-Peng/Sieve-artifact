/*
 * Runtime and compile-time SIMD backend detection and selection.
 */

#include "sieve_simd.h"

#include <stdatomic.h>

#ifndef SIEVE_FORCE_BACKEND
#    define SIEVE_FORCE_BACKEND SIEVE_BACKEND_AUTO
#endif

static _Atomic int g_active_backend = (int)SIEVE_FORCE_BACKEND;

static int detect_avx2(void)
{
#if defined(SIEVE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#    if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#    else
    return 0;
#    endif
#else
    return 0;
#endif
}

static int detect_avx512(void)
{
#if defined(SIEVE_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
#    if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return 1;
    }
    return 0;
#    else
    return 0;
#    endif
#else
    return 0;
#endif
}

static int detect_neon(void)
{
#if defined(SIEVE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    return 1;
#else
    return 0;
#endif
}

int sieve_backend_available(sieve_backend_t backend)
{
    switch (backend) {
        case SIEVE_BACKEND_AUTO:
        case SIEVE_BACKEND_REF:
            return 1;
        case SIEVE_BACKEND_AVX2:
            return detect_avx2();
        case SIEVE_BACKEND_AVX512:
            return detect_avx512();
        case SIEVE_BACKEND_NEON:
            return detect_neon();
        default:
            return 0;
    }
}

sieve_backend_t sieve_best_backend(void)
{
    if (detect_avx512()) {
        return SIEVE_BACKEND_AVX512;
    }
    if (detect_avx2()) {
        return SIEVE_BACKEND_AVX2;
    }
    if (detect_neon()) {
        return SIEVE_BACKEND_NEON;
    }
    return SIEVE_BACKEND_REF;
}

sieve_backend_t sieve_get_backend(void)
{
    int cur =
        atomic_load_explicit(&g_active_backend, memory_order_relaxed);
    if (cur == (int)SIEVE_BACKEND_AUTO) {
        sieve_backend_t best = sieve_best_backend();
        atomic_store_explicit(&g_active_backend, (int)best,
                              memory_order_relaxed);
        return best;
    }
    return (sieve_backend_t)cur;
}

int sieve_set_backend(sieve_backend_t backend)
{
    if (!sieve_backend_available(backend)) {
        return -1;
    }
    if (backend == SIEVE_BACKEND_AUTO) {
        backend = sieve_best_backend();
    }
    atomic_store_explicit(&g_active_backend, (int)backend,
                          memory_order_relaxed);
    return 0;
}

const char *sieve_backend_name(sieve_backend_t backend)
{
    if (backend == SIEVE_BACKEND_AUTO) {
        backend = sieve_best_backend();
    }
    switch (backend) {
        case SIEVE_BACKEND_REF:
            return "ref";
        case SIEVE_BACKEND_AVX2:
            return "avx2";
        case SIEVE_BACKEND_AVX512:
            return "avx512";
        case SIEVE_BACKEND_NEON:
            return "neon";
        default:
            return "unknown";
    }
}

#ifdef SIEVE_PROFILE
#    include <stdio.h>
#    include <string.h>

#    include "sieve_profile.h"

_Thread_local uint64_t g_sieve_prof_cycles[SPROF_COUNT];
_Thread_local uint32_t g_sieve_prof_depth[SPROF_COUNT];

void sieve_prof_reset(void)
{
    memset(g_sieve_prof_cycles, 0, sizeof(g_sieve_prof_cycles));
}

void sieve_prof_print_prep(double divisor, double ghz)
{
    static const struct {
        sieve_prof_id_t id;
        const char *name;
    } prep_rows[] = {
        {SPROF_PREP_DEAL_GEN, "deal_gen (R1 RNG+eval+wire)"},
        {SPROF_PREP_DEAL_EXTRACT, "deal_extract (Vandermonde)"},
        {SPROF_PREP_STG1_MUL, "stg1_mul (squares+pairs+prods)"},
        {SPROF_PREP_DEGCHECK, "degcheck (F_q^4 dealt check)"},
        {SPROF_PREP_STG2_MUL, "stg2_mul (t34+sq_open+tuples)"},
        {SPROF_PREP_SQRT_CANON, "sqrt_canon (Tonelli-Shanks)"},
        {SPROF_PREP_SQRT_BINV, "sqrt_batch_inv"},
        {SPROF_PREP_CAND_NORM, "cand_normalize (monomials+y)"},
        {SPROF_PREP_STG345_MUL, "stg345_mul (cands+yplan+tup)"},
        {SPROF_PREP_VER1_TOTAL, "verify1_total (Freeze #1)"},
        {SPROF_PREP_POST_S1_AY, "post_s1 (flags + A*y + open)"},
        {SPROF_PREP_POST_S2_LT, "post_s2 (3*bw LTBits+Q5)"},
        {SPROF_PREP_POST_S34, "post_s34 (G_grp+rk+Lambda)"},
        {SPROF_PREP_IND_POLY, "ind_poly (binom+E_coeffs)"},
        {SPROF_PREP_IND_NTT, "ind_ntt (L*N_poly NTT256)"},
        {SPROF_PREP_MODEV_P5, "modev_p5 (local MAC + open)"},
        {SPROF_PREP_VER2_REC, "verify2_record (tr2 build)"},
        {SPROF_PREP_VER2_TOTAL, "verify2_total (Freeze #2)"},
        {SPROF_PREP_BND_INVNTT, "bundle_invntt (assemble+INTT)"},
        {SPROF_PREP_GATE_CONV, "gate_convert_powers"},
    };
    static const struct {
        sieve_prof_id_t id;
        const char *name;
    } ver_rows[] = {
        {SPROF_VER_DELIN, "ver.delin (r^a + digest + king)"},
        {SPROF_VER_NTT_EXTRAP, "ver.coset_ntt_extrap"},
        {SPROF_VER_BLOCK_IP, "ver.block_ip (fq4_soa_dot)"},
        {SPROF_VER_DIRECT_RESH, "ver.direct_ip_reshare"},
        {SPROF_VER_FOLD_EVAL, "ver.fold_eval_poly"},
        {SPROF_VER_TERMINAL, "ver.terminal_check"},
        {SPROF_VL0_Y, "  l0.y_transform (2 NTT/tile)"},
        {SPROF_VL0_XPREP, "  l0.x_delin_scatter"},
        {SPROF_VL0_XNTT, "  l0.x_transform (8 NTT/tile)"},
        {SPROF_VL0_ACC, "  l0.accumulate (sub+coset)"},
        {SPROF_VER_NTT_L1, "  l>=1 coset_ntt (inside above)"},
        {SPROF_VER_FOLD_L1, "  l>=1 fold (inside above)"},
    };
    static const struct {
        sieve_prof_id_t id;
        const char *name;
    } x_rows[] = {
        {SPROF_X_PRG, "x.prg (ChaCha20 F_q / bytes)"},
        {SPROF_X_PACK, "x.pack_fq_23"},
        {SPROF_X_UNPACK, "x.unpack_fq_23"},
        {SPROF_X_MUL, "x.mpc_mul (local, all calls)"},
        {SPROF_X_OPEN, "x.mpc_open (local, all calls)"},
        {SPROF_X_VERIFY, "x.mpc_verify (all calls)"},
    };
    double sum_mcyc = 0.0;
    size_t i;

    if (divisor <= 0.0) {
        divisor = 1.0;
    }
    if (ghz <= 0.0) {
        ghz = 3.6;
    }
    for (i = 0U; i < sizeof(prep_rows) / sizeof(prep_rows[0]); i++) {
        sum_mcyc +=
            ((double)g_sieve_prof_cycles[prep_rows[i].id] / divisor) / 1e6;
    }
    printf(
        "    --- Prep phase breakdown (sum=%.2f Mcyc = %.2f ms/att) ---\n",
        sum_mcyc, sum_mcyc / (ghz * 1e3) * 1e3);
    for (i = 0U; i < sizeof(prep_rows) / sizeof(prep_rows[0]); i++) {
        double mcyc =
            ((double)g_sieve_prof_cycles[prep_rows[i].id] / divisor) / 1e6;
        double ms = mcyc / ghz;
        double pct = (sum_mcyc > 0.0) ? (100.0 * mcyc / sum_mcyc) : 0.0;
        printf("      %-32s %7.2f Mcyc  %6.2f ms  (%5.1f%%)\n",
               prep_rows[i].name, mcyc, ms, pct);
    }
    printf("    --- Combined verify1+verify2 sub-phases ---\n");
    for (i = 0U; i < sizeof(ver_rows) / sizeof(ver_rows[0]); i++) {
        double mcyc =
            ((double)g_sieve_prof_cycles[ver_rows[i].id] / divisor) / 1e6;
        double ms = mcyc / ghz;
        double pct = (sum_mcyc > 0.0) ? (100.0 * mcyc / sum_mcyc) : 0.0;
        printf("      %-32s %7.2f Mcyc  %6.2f ms  (%5.1f%%)\n",
               ver_rows[i].name, mcyc, ms, pct);
    }
    printf(
        "    --- Cross-cutting kernel families (overlap the above) ---\n");
    for (i = 0U; i < sizeof(x_rows) / sizeof(x_rows[0]); i++) {
        double mcyc =
            ((double)g_sieve_prof_cycles[x_rows[i].id] / divisor) / 1e6;
        double ms = mcyc / ghz;
        double pct = (sum_mcyc > 0.0) ? (100.0 * mcyc / sum_mcyc) : 0.0;
        printf("      %-32s %7.2f Mcyc  %6.2f ms  (%5.1f%%)\n",
               x_rows[i].name, mcyc, ms, pct);
    }
}

void sieve_prof_print_online(double div_r1, double div_r2,
                             double div_r3_acc)
{
    printf("    [R1] send=%.0f  recon=%.0f  chal=%.0f cyc\n",
           (double)g_sieve_prof_cycles[SPROF_ONL_R1_SEND] / div_r1,
           (double)g_sieve_prof_cycles[SPROF_ONL_R1_RECON] / div_r1,
           (double)g_sieve_prof_cycles[SPROF_ONL_R1_CHAL] / div_r1);
    printf(
        "    [R2] send=%.0f  recon=%.0f  horner=%.0f  cs1+rel=%.0f cyc\n",
        (double)g_sieve_prof_cycles[SPROF_ONL_R2_SEND] / div_r2,
        (double)g_sieve_prof_cycles[SPROF_ONL_R2_RECON] / div_r2,
        (double)g_sieve_prof_cycles[SPROF_ONL_R2_HORNER] / div_r2,
        (double)g_sieve_prof_cycles[SPROF_ONL_R2_CS1_REL] / div_r2);
    printf(
        "    [R3acc] send=%.0f  recon=%.0f  znorm=%.0f  az+hint=%.0f  "
        "pack+ver=%.0f cyc\n",
        (double)g_sieve_prof_cycles[SPROF_ONL_R3_SEND] / div_r3_acc,
        (double)g_sieve_prof_cycles[SPROF_ONL_R3_RECON] / div_r3_acc,
        (double)g_sieve_prof_cycles[SPROF_ONL_R3_ZNORM] / div_r3_acc,
        (double)g_sieve_prof_cycles[SPROF_ONL_R3_AZ_HINT] / div_r3_acc,
        (double)g_sieve_prof_cycles[SPROF_ONL_R3_PACK_VER] / div_r3_acc);
}
#endif /* SIEVE_PROFILE */
