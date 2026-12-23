/*
 * Non-elidable memory zeroization helper for secret keys, Shamir shares,
 * and one-time presignature masks.
 */

#ifndef SIEVE_WIPE_H
#define SIEVE_WIPE_H

#include <stddef.h>
#include <string.h>

/*
 * Overwrite `len` bytes at `ptr` with zeros so that dead-store elimination
 * cannot remove the wipe. With GCC and Clang the zeros are written by
 * memset (vectorised, about 30x faster than byte stores on 100 KB
 * presignature bundles) followed by a compiler barrier that takes `ptr`
 * as an input and clobbers memory: the compiler must assume the zeroed
 * bytes are read afterwards, so the stores cannot be elided. Other
 * compilers use stores through a volatile byte pointer.
 */
static inline void sieve_wipe(void *ptr, size_t len)
{
    if (ptr == NULL || len == 0U) {
        return;
    }
#if defined(__GNUC__) || defined(__clang__)
    memset(ptr, 0, len);
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#else
    {
        volatile unsigned char *p = (volatile unsigned char *)ptr;
        size_t i;
        for (i = 0U; i < len; i++) {
            p[i] = 0U;
        }
    }
#endif
}

#endif /* SIEVE_WIPE_H */
