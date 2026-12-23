/*
 * Portable C11 reference implementation of base-delta w1 packing/unpacking
 * and 23-bit F_q byte serialization.
 */

#include <string.h>

#include "pack.h"

int pack_w1_shares_ref(uint32_t *out, const uint32_t *w1_shares,
                       size_t n_coeffs, uint32_t delta)
{
    size_t idx = 0;
    size_t g = 0;

    if (delta != PACK_DELTA_44 && delta != PACK_DELTA_16) {
        return -1;
    }
    if (n_coeffs == 0) {
        return 0;
    }
    if (out == NULL || w1_shares == NULL) {
        return -1;
    }

    if (delta == PACK_DELTA_44) {
        /*
         * Max unreduced sum: (1 + 44 + 1936 + 85184) * (q - 1)
         * = 730,478,960,640 < 2^40 < 2^46, within fq_reduce_u64_small.
         */
        for (; idx + 4 <= n_coeffs; idx += 4, g++) {
            uint64_t sum = (uint64_t)w1_shares[idx + 0] +
                           44ULL * (uint64_t)w1_shares[idx + 1] +
                           1936ULL * (uint64_t)w1_shares[idx + 2] +
                           85184ULL * (uint64_t)w1_shares[idx + 3];
            out[g] = fq_reduce_u64_small(sum);
        }
        if (idx < n_coeffs) {
            uint64_t sum = 0ULL;
            uint64_t mult = 1ULL;
            for (; idx < n_coeffs; idx++) {
                sum += mult * (uint64_t)w1_shares[idx];
                mult *= 44ULL;
            }
            out[g] = fq_reduce_u64_small(sum);
        }
    } else {
        /*
         * Max unreduced sum: (1 + 16 + 256 + 4096 + 65536) * (q - 1)
         * = 585,832,980,480 < 2^40 < 2^46, within fq_reduce_u64_small.
         */
        for (; idx + 5 <= n_coeffs; idx += 5, g++) {
            uint64_t sum = (uint64_t)w1_shares[idx + 0] +
                           ((uint64_t)w1_shares[idx + 1] << 4) +
                           ((uint64_t)w1_shares[idx + 2] << 8) +
                           ((uint64_t)w1_shares[idx + 3] << 12) +
                           ((uint64_t)w1_shares[idx + 4] << 16);
            out[g] = fq_reduce_u64_small(sum);
        }
        if (idx < n_coeffs) {
            uint64_t sum = 0ULL;
            unsigned int shift = 0U;
            for (; idx < n_coeffs; idx++, shift += 4U) {
                sum += (uint64_t)w1_shares[idx] << shift;
            }
            out[g] = fq_reduce_u64_small(sum);
        }
    }
    return 0;
}

int unpack_w1_ref(uint32_t *w1_out, const uint32_t *packed,
                  size_t n_coeffs, uint32_t delta)
{
    size_t idx = 0;
    size_t g = 0;

    if (delta != PACK_DELTA_44 && delta != PACK_DELTA_16) {
        return -1;
    }
    if (n_coeffs == 0) {
        return 0;
    }
    if (w1_out == NULL || packed == NULL) {
        return -1;
    }

    if (delta == PACK_DELTA_44) {
        const uint32_t limit = 44U * 44U * 44U * 44U;
        for (; idx + 4 <= n_coeffs; idx += 4, g++) {
            uint32_t p = packed[g];
            uint32_t q1, q2, q3;
            if (p >= limit) {
                return -1;
            }
            q1 = p / 44U;
            w1_out[idx + 0] = p - 44U * q1;
            q2 = q1 / 44U;
            w1_out[idx + 1] = q1 - 44U * q2;
            q3 = q2 / 44U;
            w1_out[idx + 2] = q2 - 44U * q3;
            w1_out[idx + 3] = q3;
        }
        if (idx < n_coeffs) {
            uint32_t p = packed[g];
            if (p >= limit) {
                return -1;
            }
            for (; idx < n_coeffs; idx++) {
                uint32_t qn = p / 44U;
                w1_out[idx] = p - 44U * qn;
                p = qn;
            }
            if (p != 0U) {
                return -1;
            }
        }
    } else {
        const uint32_t limit = 1U << 20;
        for (; idx + 5 <= n_coeffs; idx += 5, g++) {
            uint32_t p = packed[g];
            if (p >= limit) {
                return -1;
            }
            w1_out[idx + 0] = (p >> 0) & 0xFU;
            w1_out[idx + 1] = (p >> 4) & 0xFU;
            w1_out[idx + 2] = (p >> 8) & 0xFU;
            w1_out[idx + 3] = (p >> 12) & 0xFU;
            w1_out[idx + 4] = (p >> 16) & 0xFU;
        }
        if (idx < n_coeffs) {
            uint32_t p = packed[g];
            if (p >= limit) {
                return -1;
            }
            for (; idx < n_coeffs; idx++) {
                w1_out[idx] = p & 0xFU;
                p >>= 4;
            }
            if (p != 0U) {
                return -1;
            }
        }
    }
    return 0;
}

void pack_fq_23_ref(uint8_t *out, const uint32_t *in, size_t m)
{
    uint64_t bit_buf = 0ULL;
    unsigned int bits_in_buf = 0U;
    size_t out_pos = 0;
    size_t i;

    if (m == 0) {
        return;
    }

    for (i = 0; i < m; i++) {
        bit_buf |= ((uint64_t)(in[i] & 0x7FFFFFU)) << bits_in_buf;
        bits_in_buf += 23U;
        while (bits_in_buf >= 8U) {
            out[out_pos++] = (uint8_t)(bit_buf & 0xFFU);
            bit_buf >>= 8;
            bits_in_buf -= 8U;
        }
    }
    if (bits_in_buf > 0U) {
        out[out_pos] = (uint8_t)(bit_buf & 0xFFU);
    }
}

int unpack_fq_23_ref(uint32_t *out, const uint8_t *in, size_t m)
{
    uint64_t bit_buf = 0ULL;
    unsigned int bits_in_buf = 0U;
    size_t in_pos = 0;
    size_t total_bytes = pack_fq_23_bytes(m);
    uint32_t bad = 0U;
    size_t i;

    for (i = 0; i < m; i++) {
        uint32_t val;
        while (bits_in_buf < 23U && in_pos < total_bytes) {
            bit_buf |= ((uint64_t)in[in_pos++]) << bits_in_buf;
            bits_in_buf += 8U;
        }
        val = (uint32_t)(bit_buf & 0x7FFFFFU);
        bit_buf >>= 23;
        bits_in_buf -= 23U;
        out[i] = val;
        bad |= (FQ_Q - 1U - val) >> 31;
    }
    bad |= (uint32_t)(bit_buf != 0ULL);
    return -(int)bad;
}
