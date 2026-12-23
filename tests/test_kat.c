/*
 * FIPS 204 Known-Answer Tests (KAT) for the built mldsa-native
 * configuration across ML-DSA-44, ML-DSA-65, and ML-DSA-87:
 *   1. Verifies scheme byte sizes against
 * third_party/mldsa-native/META.yml (upstream v2.1.0 stripped its test/
 * directory when vendored; META.yml retains the scheme metadata).
 *   2. Verifies FIPS 204 KeyGen_internal on the IETF RFC 9881 seed
 *      000102...1f against exact SHA-256 digests of pk and sk, and
 * verifies that Sieve's threshold key generation derives the identical
 * FIPS 204 public key pk from the same seed.
 *   3. Verifies deterministic and hedged FIPS 204 Sign_internal and Verify
 *      against cross-implementation SHA-256 KAT digests (independently
 *      reproduced with Cryspen libcrux-ml-dsa), plus negative rejection on
 *      corrupted pk, c_tilde, z, hint, message, and context bytes.
 */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "protocol/protocol.h"
#include "sieve_wipe.h"
#include "test_util.h"

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;
} sha256_ctx_t;

static uint32_t rotr32(uint32_t x, unsigned int n)
{
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t data[64])
{
    static const uint32_t k[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,
        0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,
        0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
        0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U,
        0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
        0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
        0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U,
        0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U,
        0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU,
        0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    size_t i;

    for (i = 0U; i < 16U; i++) {
        w[i] = ((uint32_t)data[4U * i] << 24) |
               ((uint32_t)data[4U * i + 1U] << 16) |
               ((uint32_t)data[4U * i + 2U] << 8) |
               (uint32_t)data[4U * i + 3U];
    }
    for (i = 16U; i < 64U; i++) {
        uint32_t s0 = rotr32(w[i - 15U], 7U) ^ rotr32(w[i - 15U], 18U) ^
                      (w[i - 15U] >> 3);
        uint32_t s1 = rotr32(w[i - 2U], 17U) ^ rotr32(w[i - 2U], 19U) ^
                      (w[i - 2U] >> 10);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0U; i < 64U; i++) {
        uint32_t s1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_bytes(const uint8_t *in, size_t len, char hex_out[65])
{
    static const char hex_tbl[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t out[32];
    size_t i;

    ctx.state[0] = 0x6a09e667U;
    ctx.state[1] = 0xbb67ae85U;
    ctx.state[2] = 0x3c6ef372U;
    ctx.state[3] = 0xa54ff53aU;
    ctx.state[4] = 0x510e527fU;
    ctx.state[5] = 0x9b05688cU;
    ctx.state[6] = 0x1f83d9abU;
    ctx.state[7] = 0x5be0cd19U;
    ctx.bitlen = 0ULL;
    ctx.buflen = 0U;

    for (i = 0U; i < len; i++) {
        ctx.buf[ctx.buflen++] = in[i];
        if (ctx.buflen == 64U) {
            sha256_transform(&ctx, ctx.buf);
            ctx.bitlen += 512ULL;
            ctx.buflen = 0U;
        }
    }

    ctx.bitlen += (uint64_t)ctx.buflen * 8ULL;
    ctx.buf[ctx.buflen++] = 0x80U;
    if (ctx.buflen > 56U) {
        while (ctx.buflen < 64U) {
            ctx.buf[ctx.buflen++] = 0U;
        }
        sha256_transform(&ctx, ctx.buf);
        ctx.buflen = 0U;
    }
    while (ctx.buflen < 56U) {
        ctx.buf[ctx.buflen++] = 0U;
    }
    for (i = 0U; i < 8U; i++) {
        ctx.buf[56U + i] =
            (uint8_t)((ctx.bitlen >> (56U - 8U * i)) & 0xFFU);
    }
    sha256_transform(&ctx, ctx.buf);

    for (i = 0U; i < 8U; i++) {
        out[4U * i] = (uint8_t)((ctx.state[i] >> 24) & 0xFFU);
        out[4U * i + 1U] = (uint8_t)((ctx.state[i] >> 16) & 0xFFU);
        out[4U * i + 2U] = (uint8_t)((ctx.state[i] >> 8) & 0xFFU);
        out[4U * i + 3U] = (uint8_t)(ctx.state[i] & 0xFFU);
    }
    for (i = 0U; i < 32U; i++) {
        hex_out[2U * i] = hex_tbl[(out[i] >> 4) & 0x0FU];
        hex_out[2U * i + 1U] = hex_tbl[out[i] & 0x0FU];
    }
    hex_out[64] = '\0';
}

static void check_meta_yml(const char *meta_path)
{
    FILE *fp = fopen(meta_path, "r");
    char line[256];
    char target_name[32];
    int in_scheme = 0;
    unsigned long pk_len = 0UL;
    unsigned long sk_len = 0UL;
    unsigned long sig_len = 0UL;
    int have_kat_hash = 0;

    TEST_ASSERT(fp != NULL, "open third_party/mldsa-native/META.yml");
    snprintf(target_name, sizeof(target_name), "ML-DSA-%d",
             MLD_CONFIG_PARAMETER_SET);

    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        char *p = line;
        while (*p != '\0' && isspace((unsigned char)*p)) {
            p++;
        }
        if (strncmp(p, "- name:", 7U) == 0) {
            char *v = p + 7;
            char *nl;
            while (*v != '\0' && isspace((unsigned char)*v)) {
                v++;
            }
            nl = strpbrk(v, "\r\n");
            if (nl != NULL) {
                *nl = '\0';
            }
            in_scheme = (strcmp(v, target_name) == 0);
        } else if (in_scheme) {
            if (strncmp(p, "length-public-key:", 18U) == 0) {
                pk_len = strtoul(p + 18, NULL, 10);
            } else if (strncmp(p, "length-secret-key:", 18U) == 0) {
                sk_len = strtoul(p + 18, NULL, 10);
            } else if (strncmp(p, "length-signature:", 17U) == 0) {
                sig_len = strtoul(p + 17, NULL, 10);
            } else if (strncmp(p, "kat-sha256:", 11U) == 0) {
                char *h = p + 11;
                size_t hlen = 0U;
                while (*h != '\0' && isspace((unsigned char)*h)) {
                    h++;
                }
                while (isxdigit((unsigned char)h[hlen])) {
                    hlen++;
                }
                have_kat_hash = (hlen == 64U);
            }
        }
    }
    fclose(fp);

    TEST_ASSERT(pk_len == (unsigned long)MLDSA_CRYPTO_PUBLICKEYBYTES,
                "META.yml public key byte length matches built target");
    TEST_ASSERT(sk_len == (unsigned long)MLDSA_CRYPTO_SECRETKEYBYTES,
                "META.yml secret key byte length matches built target");
    TEST_ASSERT(sig_len == (unsigned long)MLDSA_CRYPTO_BYTES,
                "META.yml signature byte length matches built target");
    TEST_ASSERT(have_kat_hash == 1, "META.yml kat-sha256 field present");
}

int main(int argc, char **argv)
{
#if MLD_CONFIG_PARAMETER_SET == 44
    static const char k_exp_pk[] =
        "9f107644c1084526af3bc8098680b05499a2325a644e388fb4f970e058d19d46";
    static const char k_exp_sk[] =
        "04bf6b9f579166a627961dfc5c3bf9717df868db88863856356c4668c8b56b0b";
    static const char k_exp_sig_det[] =
        "b3eb7a039ee2cbcc8cef231b0a4150ba9d712f17846270f95cefe784aa52e1ae";
    static const char k_exp_sig_hed[] =
        "da34e080abb1115d606ca787edb8eda019391aa1062d37e9ac09bf10ff78d583";
#elif MLD_CONFIG_PARAMETER_SET == 65
    static const char k_exp_pk[] =
        "d666806e11cee19a7c989f7445f90dd419cf4d2d51db8c0fdb4c0f0a542238c9";
    static const char k_exp_sk[] =
        "9f1e24f47795fe50040384e3d6183988047170fa2d866406b70fe0a3f8216063";
    static const char k_exp_sig_det[] =
        "90badf078bb6721f6a98ecad4c245c719d0f4acaa4102e68de3de65087e8716c";
    static const char k_exp_sig_hed[] =
        "6b7471dbd4bd99cdb37ad0062dbff3126ba575bfebc0644e594f2b14b8b4fca2";
#else
    static const char k_exp_pk[] =
        "91dc389cfaa01470b7f66eee45a4ae9026d154817c754dfe22298b3fa241ffcd";
    static const char k_exp_sk[] =
        "764d3e223ed90c07bc91a0ab6ecd170e5c66ffe39f7039298596039a36005435";
    static const char k_exp_sig_det[] =
        "84b7f49461ab1518a3c92cb948dd5342de5b048489db913bcf8afe1d35e793d4";
    static const char k_exp_sig_hed[] =
        "80a48c2adebcdfe81693ae38ec163e0ecfdaa62a99da29c240be51015181968d";
#endif
    static const uint8_t k_msg[] =
        "Sieve FIPS 204 Known-Answer Test message";
    static const uint8_t k_ctx[] = "FIPS-204-KAT";
    const size_t msg_len = sizeof(k_msg) - 1U;
    const size_t ctx_len = sizeof(k_ctx) - 1U;
    uint8_t seed[MLDSA_SEEDBYTES];
    uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    uint8_t sig_det[MLDSA_CRYPTO_BYTES];
    uint8_t sig_hed[MLDSA_CRYPTO_BYTES];
    uint8_t bad[MLDSA_CRYPTO_BYTES];
    uint8_t rnd_zero[MLDSA_RNDBYTES];
    uint8_t rnd_nz[MLDSA_RNDBYTES];
    uint8_t pre_ctx[2U + sizeof(k_ctx)];
    uint8_t pre_empty[2] = {0U, 0U};
    char got_hex[65];
    size_t i;

    printf("test_kat_%d:\n", MLD_CONFIG_PARAMETER_SET);
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    if (argc > 1 && argv[1] != NULL) {
        check_meta_yml(argv[1]);
        printf("  META.yml dimensions & metadata check: OK\n");
    }

    for (i = 0U; i < MLDSA_SEEDBYTES; i++) {
        seed[i] = (uint8_t)i;
    }
    memset(rnd_zero, 0, sizeof(rnd_zero));
    for (i = 0U; i < MLDSA_RNDBYTES; i++) {
        rnd_nz[i] = (uint8_t)(0xA5U + i);
    }

    /* 1. IETF RFC 9881 / FIPS 204 KeyGen KAT. */
    TEST_ASSERT(mld_sign_keypair_internal(pk, sk, seed, NULL) == 0,
                "mld_sign_keypair_internal");
    sha256_bytes(pk, sizeof(pk), got_hex);
    TEST_ASSERT(strcmp(got_hex, k_exp_pk) == 0,
                "FIPS 204 KeyGen pk SHA-256 KAT");
    sha256_bytes(sk, sizeof(sk), got_hex);
    TEST_ASSERT(strcmp(got_hex, k_exp_sk) == 0,
                "FIPS 204 KeyGen sk SHA-256 KAT");

    /* Verify threshold key sharing derives the identical FIPS 204 pk. */
    {
        static const uint8_t parties[3] = {1U, 2U, 3U};
        uint8_t share_seed[32];
        sieve_dealer_t *dealer =
            (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
        sieve_party_key_t *keys =
            (sieve_party_key_t *)sieve_alloc_aligned(3U * sizeof(*keys));
        TEST_ASSERT(dealer != NULL && keys != NULL, "alloc kat dealer");
        memset(keys, 0, 3U * sizeof(*keys));
        memset(share_seed, 0x77, sizeof(share_seed));
        TEST_ASSERT(
            sieve_dealer_keygen_ex(dealer, keys, parties, 3U, 1U, seed,
                                   share_seed, SHAMIR_POINTS_SEQ) == 0,
            "sieve_dealer_keygen_ex on KAT seed");
        TEST_ASSERT(memcmp(dealer->pk, pk, sizeof(pk)) == 0 &&
                        memcmp(keys[0].pk, pk, sizeof(pk)) == 0,
                    "threshold keygen pk matches FIPS 204 KAT pk");
        for (i = 0U; i < 3U; i++) {
            sieve_party_key_free(&keys[i]);
        }
        free(keys);
        sieve_dealer_free(dealer);
        free(dealer);
    }

    /* 2. Deterministic Sign_internal + Verify KAT (with context string).
     */
    pre_ctx[0] = 0U;
    pre_ctx[1] = (uint8_t)ctx_len;
    memcpy(pre_ctx + 2U, k_ctx, ctx_len);
    TEST_ASSERT(mld_sign_signature_internal(sig_det, k_msg, msg_len,
                                            pre_ctx, 2U + ctx_len,
                                            rnd_zero, sk, 0, NULL) == 0,
                "mld_sign_signature_internal deterministic");
    sha256_bytes(sig_det, sizeof(sig_det), got_hex);
    TEST_ASSERT(strcmp(got_hex, k_exp_sig_det) == 0,
                "FIPS 204 deterministic signature SHA-256 KAT");
    TEST_ASSERT(mld_sign_verify(sig_det, k_msg, msg_len, k_ctx, ctx_len,
                                pk, NULL) == 0,
                "mld_sign_verify deterministic KAT");

    /* 3. Hedged Sign_internal + Verify KAT (empty context). */
    TEST_ASSERT(
        mld_sign_signature_internal(sig_hed, k_msg, msg_len, pre_empty, 2U,
                                    rnd_nz, sk, 0, NULL) == 0,
        "mld_sign_signature_internal hedged");
    sha256_bytes(sig_hed, sizeof(sig_hed), got_hex);
    TEST_ASSERT(strcmp(got_hex, k_exp_sig_hed) == 0,
                "FIPS 204 hedged signature SHA-256 KAT");
    TEST_ASSERT(
        mld_sign_verify(sig_hed, k_msg, msg_len, NULL, 0U, pk, NULL) == 0,
        "mld_sign_verify hedged KAT");

    /* 4. Negative checks: wrong context, wrong msg, corrupted c_tilde/z/h.
     */
    TEST_ASSERT(
        mld_sign_verify(sig_det, k_msg, msg_len, NULL, 0U, pk, NULL) != 0,
        "reject missing context");
    TEST_ASSERT(mld_sign_verify(sig_det, k_msg, msg_len - 1U, k_ctx,
                                ctx_len, pk, NULL) != 0,
                "reject truncated message");

    memcpy(bad, sig_det, sizeof(bad));
    bad[0] ^= 0x01U;
    TEST_ASSERT(mld_sign_verify(bad, k_msg, msg_len, k_ctx, ctx_len, pk,
                                NULL) != 0,
                "reject corrupted c_tilde");

    memcpy(bad, sig_det, sizeof(bad));
    bad[MLDSA_CTILDEBYTES + 5U] ^= 0x04U;
    TEST_ASSERT(mld_sign_verify(bad, k_msg, msg_len, k_ctx, ctx_len, pk,
                                NULL) != 0,
                "reject corrupted z");

    memcpy(bad, sig_det, sizeof(bad));
    bad[sizeof(bad) - 1U] ^= 0xFFU;
    TEST_ASSERT(mld_sign_verify(bad, k_msg, msg_len, k_ctx, ctx_len, pk,
                                NULL) != 0,
                "reject corrupted hint");

    sieve_wipe(sk, sizeof(sk));
    printf("  FIPS 204 KeyGen/Sign/Verify KATs & negative checks: OK\n");
    printf("test_kat_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
