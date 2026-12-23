/*
 * Shared deterministic PRNG and assertion utilities for Sieve unit tests.
 */

#ifndef SIEVE_TEST_UTIL_H
#define SIEVE_TEST_UTIL_H

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fq/fq.h"

#define TEST_ASSERT(cond, msg)                                        \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, \
                    (msg));                                           \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static inline uint64_t test_rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint32_t test_rand_fq(uint64_t *state)
{
    const uint64_t lim = (UINT64_MAX / (uint64_t)FQ_Q) * (uint64_t)FQ_Q;
    uint64_t v;
    do {
        v = test_rng_next(state);
    } while (v >= lim);
    return (uint32_t)(v % (uint64_t)FQ_Q);
}

/* Biased edge-value generator hitting 0, 1, q - 2, q - 1 frequently. */
static inline uint32_t test_rand_fq_edge(uint64_t *state)
{
    uint64_t r = test_rng_next(state);
    switch (r & 7ULL) {
        case 0:
            return 0U;
        case 1:
            return 1U;
        case 2:
            return FQ_Q - 1U;
        case 3:
            return FQ_Q - 2U;
        default:
            return test_rand_fq(state);
    }
}

static inline void test_assert_vec_eq(const uint32_t *got,
                                      const uint32_t *exp, size_t m,
                                      const char *ctx)
{
    size_t i;
    for (i = 0; i < m; i++) {
        if (got[i] >= FQ_Q || got[i] != exp[i]) {
            fprintf(stderr,
                    "FAIL [%s]: mismatch at idx=%zu (m=%zu): got=%" PRIu32
                    " exp=%" PRIu32 "\n",
                    ctx, i, m, got[i], exp[i]);
            exit(1);
        }
    }
}

#endif /* SIEVE_TEST_UTIL_H */
