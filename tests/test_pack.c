/*
 * Differential, round-trip, and Shamir-homomorphism tests for src/pack/:
 * base-delta w1 share packing/unpacking and 23-bit F_q serialization.
 */

#include "pack/pack.h"
#include "shamir/shamir.h"
#include "test_util.h"

static void test_w1_pack_unpack(uint64_t *rng)
{
    static const uint32_t deltas[2] = {PACK_DELTA_44, PACK_DELTA_16};
    static const size_t sizes[] = {
        0,  1,  2,  3,  4,  5,  7,  8,  15, 16,  17,   31,   32,  33,
        39, 40, 41, 63, 64, 65, 79, 80, 81, 256, 1024, 1536, 2048};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};

    uint32_t shares[2048], packed_ref[512], packed_got[512];
    uint32_t w1_plain[2048], w1_got[2048];
    size_t d_idx, s_idx, b_idx, i;

    for (d_idx = 0; d_idx < 2; d_idx++) {
        uint32_t delta = deltas[d_idx];
        uint32_t lim =
            (delta == 44U) ? (44U * 44U * 44U * 44U) : (1U << 20);

        /* Worst-case all-(q - 1) share packing test. */
        for (i = 0; i < 2048; i++) {
            shares[i] = FQ_Q - 1U;
        }
        pack_w1_shares_ref(packed_ref, shares, 2048, delta);
        for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
             b_idx++) {
            size_t plen = pack_w1_packed_len(2048, delta);
            if (!sieve_backend_available(backends[b_idx])) {
                continue;
            }
            sieve_set_backend(backends[b_idx]);
            TEST_ASSERT(
                pack_w1_shares(packed_got, shares, 2048, delta) == 0,
                "pack_w1 max-edge");
            test_assert_vec_eq(packed_got, packed_ref, plen,
                               "pack_w1 max-edge eq");
        }

        for (s_idx = 0; s_idx < sizeof(sizes) / sizeof(sizes[0]);
             s_idx++) {
            size_t n_c = sizes[s_idx];
            size_t plen = pack_w1_packed_len(n_c, delta);

            for (i = 0; i < n_c; i++) {
                shares[i] = test_rand_fq_edge(rng);
                w1_plain[i] = (uint32_t)(test_rng_next(rng) % delta);
            }

            TEST_ASSERT(
                pack_w1_shares_ref(packed_ref, shares, n_c, delta) == 0,
                "pack_w1_shares_ref");
            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(packed_got, 0xEE, plen * sizeof(uint32_t));
                TEST_ASSERT(
                    pack_w1_shares(packed_got, shares, n_c, delta) == 0,
                    "pack_w1_shares");
                test_assert_vec_eq(packed_got, packed_ref, plen,
                                   "pack_w1_shares diff");
            }

            /* Direct pack of small w1_plain -> unpack round-trip across
             * SIMD. */
            pack_w1_shares_ref(packed_ref, w1_plain, n_c, delta);
            for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
                 b_idx++) {
                if (!sieve_backend_available(backends[b_idx])) {
                    continue;
                }
                sieve_set_backend(backends[b_idx]);
                memset(w1_got, 0xFF, n_c * sizeof(uint32_t));
                TEST_ASSERT(unpack_w1(w1_got, packed_ref, n_c, delta) == 0,
                            "unpack_w1 valid");
                test_assert_vec_eq(w1_got, w1_plain, n_c,
                                   "unpack_w1 round-trip");

                /* Out-of-range element must be rejected. */
                if (plen > 0) {
                    uint32_t saved = packed_ref[0];
                    packed_ref[0] = lim;
                    TEST_ASSERT(
                        unpack_w1(w1_got, packed_ref, n_c, delta) == -1,
                        "unpack_w1 rejects >= delta^m");
                    packed_ref[0] = saved;
                }
            }
        }
    }

    /* Full Shamir share -> pack_w1_shares -> reconstruct -> unpack_w1
     * flow. */
    {
        static const struct {
            uint32_t delta;
            size_t W;
        } params[3] = {{44U, 1024U}, {16U, 1536U}, {16U, 2048U}};
        uint8_t parties[7] = {1, 2, 3, 4, 5, 6, 7};
        uint32_t *w1_sh[7], *pk_sh[7];
        const uint32_t *pk_cptrs[7];
        uint8_t seed[32];
        shamir_parity_t parity;
        size_t p_i, k;

        for (p_i = 0; p_i < 7; p_i++) {
            w1_sh[p_i] = (uint32_t *)malloc(2048 * sizeof(uint32_t));
            pk_sh[p_i] = (uint32_t *)malloc(512 * sizeof(uint32_t));
            TEST_ASSERT(w1_sh[p_i] && pk_sh[p_i], "alloc w1 shamir");
            pk_cptrs[p_i] = pk_sh[p_i];
        }
        TEST_ASSERT(shamir_parity_init(&parity, parties, 7, 3) == 0,
                    "parity init");

        for (k = 0; k < 3; k++) {
            uint32_t delta = params[k].delta;
            size_t W = params[k].W;
            size_t plen = pack_w1_packed_len(W, delta);
            for (i = 0; i < W; i++) {
                w1_plain[i] = (uint32_t)(test_rng_next(rng) % delta);
            }
            for (i = 0; i < 32; i++) {
                seed[i] = (uint8_t)(test_rng_next(rng) & 0xFFU);
            }
            shamir_share_gen(w1_sh, w1_plain, parties, 7, 3, W, seed);
            for (p_i = 0; p_i < 7; p_i++) {
                TEST_ASSERT(
                    pack_w1_shares(pk_sh[p_i], w1_sh[p_i], W, delta) == 0,
                    "party pack_w1_shares");
            }
            TEST_ASSERT(shamir_reconstruct_checked(packed_got, &parity,
                                                   pk_cptrs, plen) == 0,
                        "reconstruct packed w1");
            TEST_ASSERT(unpack_w1(w1_got, packed_got, W, delta) == 0,
                        "unpack reconstructed w1");
            test_assert_vec_eq(w1_got, w1_plain, W,
                               "Shamir w1 pack/recon/unpack exact");
        }

        shamir_parity_free(&parity);
        for (p_i = 0; p_i < 7; p_i++) {
            free(w1_sh[p_i]);
            free(pk_sh[p_i]);
        }
    }
}

static void test_fq_23_serialization(uint64_t *rng)
{
    static const size_t sizes[] = {0,  1,  2,   3,   7,    8,   9,  15,
                                   16, 17, 23,  24,  31,   32,  33, 47,
                                   64, 65, 127, 256, 1024, 2048};
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};

    uint32_t in[2048], out_got[2048];
    uint8_t bytes_ref[6000], bytes_got[6000];
    size_t s_idx, b_idx, i;

    for (s_idx = 0; s_idx < sizeof(sizes) / sizeof(sizes[0]); s_idx++) {
        size_t m = sizes[s_idx];
        size_t nbytes = pack_fq_23_bytes(m);

        for (i = 0; i < m; i++) {
            in[i] = test_rand_fq_edge(rng);
        }

        /* Place sentinel byte right after nbytes to detect any buffer
         * overrun. */
        bytes_ref[nbytes] = 0xA5U;
        pack_fq_23_ref(bytes_ref, in, m);
        TEST_ASSERT(bytes_ref[nbytes] == 0xA5U, "ref no overrun");

        for (b_idx = 0; b_idx < sizeof(backends) / sizeof(backends[0]);
             b_idx++) {
            if (!sieve_backend_available(backends[b_idx])) {
                continue;
            }
            sieve_set_backend(backends[b_idx]);
            memset(bytes_got, 0x77, nbytes);
            bytes_got[nbytes] = 0x5AU;
            pack_fq_23(bytes_got, in, m);
            TEST_ASSERT(bytes_got[nbytes] == 0x5AU,
                        "simd pack23 no overrun");
            if (nbytes > 0) {
                TEST_ASSERT(memcmp(bytes_got, bytes_ref, nbytes) == 0,
                            "pack_fq_23 bit-identical");
            }

            memset(out_got, 0xFF, m * sizeof(uint32_t));
            TEST_ASSERT(unpack_fq_23(out_got, bytes_ref, m) == 0,
                        "unpack_fq_23 valid");
            test_assert_vec_eq(out_got, in, m, "unpack_fq_23 round-trip");

            if (m % 8U != 0U) {
                uint8_t bad_pad[6000];
                memcpy(bad_pad, bytes_ref, nbytes);
                bad_pad[nbytes - 1U] |= 0x80U;
                TEST_ASSERT(unpack_fq_23(out_got, bad_pad, m) == -1,
                            "unpack_fq_23 rejects nonzero padding");
                TEST_ASSERT(unpack_fq_23_ref(out_got, bad_pad, m) == -1,
                            "reference decoder rejects nonzero padding");
            }

            /* Setting all 23 bits of element 0 to 1 (0x7FFFFF >= q) fails.
             */
            if (m > 0) {
                uint8_t bad_b[6000];
                memcpy(bad_b, bytes_ref, nbytes);
                bad_b[0] = 0xFFU;
                bad_b[1] = 0xFFU;
                bad_b[2] |= 0x7FU;
                TEST_ASSERT(unpack_fq_23(out_got, bad_b, m) == -1,
                            "unpack_fq_23 rejects >= q");
            }
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);
}

/* Fused unpack + linear combination against unpack then fq_vec_lincomb. */
static void test_lincomb_packed(uint64_t *rng)
{
    static const sieve_backend_t backends[] = {
        SIEVE_BACKEND_REF, SIEVE_BACKEND_AVX2, SIEVE_BACKEND_AVX512,
        SIEVE_BACKEND_NEON};
    static const size_t ms[] = {64U, 1024U, 1280U, 1792U, 100U, 1U};
    static const size_t ks[] = {1U, 3U, 31U, 127U};
    size_t mi, ki, bi, i, j;
    for (mi = 0U; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
        for (ki = 0U; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
            size_t m = ms[mi], k = ks[ki];
            size_t nb = pack_fq_23_bytes(m) + 64U;
            uint32_t *vals = (uint32_t *)malloc(k * m * sizeof(uint32_t));
            uint8_t *pk = (uint8_t *)calloc(k, nb);
            uint32_t *ref = (uint32_t *)malloc(m * sizeof(uint32_t));
            uint32_t *got = (uint32_t *)malloc(m * sizeof(uint32_t));
            const uint32_t *vp[127];
            const uint8_t *pp[127];
            uint32_t co[127];
            uint8_t bad[127];
            int pass;
            TEST_ASSERT(vals && pk && ref && got, "lcp alloc");
            for (i = 0U; i < k; i++) {
                for (j = 0U; j < m; j++) {
                    vals[i * m + j] = test_rand_fq_edge(rng);
                }
                co[i] = test_rand_fq_edge(rng);
                pack_fq_23(pk + i * nb, vals + i * m, m);
                vp[i] = vals + i * m;
                pp[i] = pk + i * nb;
            }
            sieve_set_backend(SIEVE_BACKEND_REF);
            fq_vec_lincomb(ref, co, vp, k, m);
            for (pass = 0; pass < 2; pass++) {
                if (pass == 1) {
                    /* Corrupt one value of the last vector to q. */
                    uint32_t qv = FQ_Q;
                    vals[(k - 1U) * m + m / 2U] = qv;
                    pack_fq_23(pk + (k - 1U) * nb, vals + (k - 1U) * m, m);
                }
                for (bi = 0U; bi < sizeof(backends) / sizeof(backends[0]);
                     bi++) {
                    int rc;
                    if (!sieve_backend_available(backends[bi])) {
                        continue;
                    }
                    sieve_set_backend(backends[bi]);
                    memset(bad, 0xFF, sizeof(bad));
                    rc = fq_vec_lincomb_packed23(got, co, pp, k, m, bad);
                    if (pass == 0) {
                        TEST_ASSERT(rc == 0, "lincomb_packed23 rc");
                        test_assert_vec_eq(got, ref, m,
                                           "lincomb_packed23");
                        for (i = 0U; i < k; i++) {
                            TEST_ASSERT(bad[i] == 0U,
                                        "lincomb_packed23 ok");
                        }
                    } else {
                        TEST_ASSERT(rc != 0, "lincomb_packed23 bad rc");
                        TEST_ASSERT(bad[k - 1U] == 1U,
                                    "lincomb_packed23 bad flag");
                        for (i = 0U; i + 1U < k; i++) {
                            TEST_ASSERT(bad[i] == 0U,
                                        "lincomb_packed23 good flag");
                        }
                    }
                }
            }
            sieve_set_backend(SIEVE_BACKEND_AUTO);
            free(vals);
            free(pk);
            free(ref);
            free(got);
        }
    }
}

int main(void)
{
    uint64_t rng = 0x0F0E0D0C0B0A0908ULL;

    test_w1_pack_unpack(&rng);
    test_fq_23_serialization(&rng);
    test_lincomb_packed(&rng);

    printf("test_pack: PASS\n");
    return 0;
}
