/*
 * Optional compile-time cycle-counter phase profiling (-DSIEVE_PROFILE=1).
 * Compiles to empty macros when SIEVE_PROFILE is not defined.
 */

#ifndef SIEVE_PROFILE_H
#define SIEVE_PROFILE_H

#include <stdint.h>

#ifdef SIEVE_PROFILE

typedef enum {
    SPROF_PREP_DEAL_GEN = 0,
    SPROF_PREP_DEAL_EXTRACT,
    SPROF_PREP_STG1_MUL,
    SPROF_PREP_DEGCHECK,
    SPROF_PREP_STG2_MUL,
    SPROF_PREP_SQRT_CANON,
    SPROF_PREP_SQRT_BINV,
    SPROF_PREP_CAND_NORM,
    SPROF_PREP_STG345_MUL,
    SPROF_PREP_VER1_TOTAL,
    SPROF_PREP_POST_S1_AY,
    SPROF_PREP_POST_S2_LT,
    SPROF_PREP_POST_S34,
    SPROF_PREP_IND_POLY,
    SPROF_PREP_IND_NTT,
    SPROF_PREP_MODEV_P5,
    SPROF_PREP_VER2_REC,
    SPROF_PREP_VER2_TOTAL,
    SPROF_PREP_BND_INVNTT,
    SPROF_PREP_GATE_CONV,
    SPROF_PREP_TRANSPORT_IO,

    /* Sub-phases inside mpc_verify_impl (summed across ver1 + ver2). */
    SPROF_VER_DELIN,
    SPROF_VER_NTT_EXTRAP,
    SPROF_VER_BLOCK_IP,
    SPROF_VER_DIRECT_RESH,
    SPROF_VER_FOLD_EVAL,
    SPROF_VER_TERMINAL,
    /* Level-0 coset extrapolation detail and level >= 1 split. */
    SPROF_VL0_Y,
    SPROF_VL0_XPREP,
    SPROF_VL0_XNTT,
    SPROF_VL0_ACC,
    SPROF_VER_NTT_L1,
    SPROF_VER_FOLD_L1,

    /* Online signing sub-phases. */
    SPROF_ONL_R1_SEND,
    SPROF_ONL_R1_RECON,
    SPROF_ONL_R1_CHAL,
    SPROF_ONL_R2_SEND,
    SPROF_ONL_R2_RECON,
    SPROF_ONL_R2_HORNER,
    SPROF_ONL_R2_CS1_REL,
    SPROF_ONL_R3_SEND,
    SPROF_ONL_R3_RECON,
    SPROF_ONL_R3_ZNORM,
    SPROF_ONL_R3_AZ_HINT,
    SPROF_ONL_R3_PACK_VER,

    /*
     * Cross-cutting counters: time spent inside a kernel family, wherever
     * it is called from. They overlap the phase counters above.
     */
    SPROF_X_PRG,
    SPROF_X_PACK,
    SPROF_X_UNPACK,
    SPROF_X_MUL,
    SPROF_X_OPEN,
    SPROF_X_VERIFY,

    SPROF_COUNT
} sieve_prof_id_t;

extern _Thread_local uint64_t g_sieve_prof_cycles[SPROF_COUNT];
extern _Thread_local uint32_t g_sieve_prof_depth[SPROF_COUNT];

static inline uint64_t sieve_prof_rdtsc(void)
{
#    if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi;
    __asm__ volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi)::"memory");
    return ((uint64_t)hi << 32U) | (uint64_t)lo;
#    elif defined(__aarch64__) || defined(_M_ARM64)
    uint64_t val;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(val)::"memory");
    return val;
#    else
    return 0ULL;
#    endif
}

static inline uint64_t sieve_prof_cpu_tsc(void)
{
    return sieve_prof_rdtsc() -
           g_sieve_prof_cycles[SPROF_PREP_TRANSPORT_IO];
}

void sieve_prof_reset(void);
void sieve_prof_print_prep(double divisor, double ghz);
void sieve_prof_print_online(double div_r1, double div_r2,
                             double div_r3_acc);

#    define SPROF_DECL(v) uint64_t v = sieve_prof_cpu_tsc()
#    define SPROF_START(v) ((v) = sieve_prof_cpu_tsc())
#    define SPROF_ACC(id, v)                           \
        do {                                           \
            uint64_t _now = sieve_prof_cpu_tsc();      \
            g_sieve_prof_cycles[(id)] += (_now - (v)); \
            (v) = _now;                                \
        } while (0)

/* Nesting-safe span: only the outermost begin/end pair of an id counts. */
#    define SPROF_XBEGIN(id, v)                         \
        uint64_t v = (g_sieve_prof_depth[(id)]++ == 0U) \
                         ? sieve_prof_cpu_tsc()         \
                         : 0ULL
#    define SPROF_XEND(id, v)                                            \
        do {                                                             \
            if (--g_sieve_prof_depth[(id)] == 0U) {                      \
                g_sieve_prof_cycles[(id)] += sieve_prof_cpu_tsc() - (v); \
            }                                                            \
        } while (0)

#else /* !SIEVE_PROFILE */

#    define SPROF_XBEGIN(id, v) int v = 0
#    define SPROF_XEND(id, v) ((void)(v))
#    define SPROF_DECL(v) int v = 0
#    define SPROF_START(v) ((void)(v))
#    define SPROF_ACC(id, v) ((void)(v))

#endif /* SIEVE_PROFILE */

#endif /* SIEVE_PROFILE_H */
