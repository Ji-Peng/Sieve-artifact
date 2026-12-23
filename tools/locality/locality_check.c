/*
 * Empirical validator for the rejection-sampling locality property of
 * ML-DSA (FIPS 204) across ML-DSA-44, ML-DSA-65, and ML-DSA-87.
 */

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fips202/fips202.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "poly_kl.h"
#include "polyvec.h"
#include "polyvec_lazy.h"
#include "rounding.h"
#include "sign.h"

#define DEFAULT_ATTEMPTS 20000ULL
#define KEY_ROTATION_INTERVAL 1000ULL

#define MAX_Z_COEFFS (MLDSA_L * MLDSA_N)
#define MAX_R_COEFFS (MLDSA_K * MLDSA_N)
#define MAX_TOTAL_COEFFS (MAX_Z_COEFFS + MAX_R_COEFFS)

static int32_t abs_i32(int32_t x)
{
    return (x < 0) ? -x : x;
}

static void *alloc_aligned(size_t size)
{
    const size_t align = 64U;
    size_t padded = ((size + align - 1U) / align) * align;
    return aligned_alloc(align, padded);
}

static int32_t mod_q_pos(int64_t a)
{
    int64_t r = a % (int64_t)MLDSA_Q;
    if (r < 0) {
        r += (int64_t)MLDSA_Q;
    }
    return (int32_t)r;
}

static int32_t mod_q_centered(int64_t a)
{
    int32_t r = mod_q_pos(a);
    if (r > (MLDSA_Q - 1) / 2) {
        r -= MLDSA_Q;
    }
    return r;
}

/*
 * Literal implementation of FIPS 204 Algorithm 36 (Decompose), including
 * the corner case r+ - r0 == q - 1.
 */
static void fips_decompose(int32_t r, int32_t *r1, int32_t *r0)
{
    int32_t rp = mod_q_pos((int64_t)r);
    int32_t two_gamma2 = 2 * MLDSA_GAMMA2;
    int32_t lo = rp % two_gamma2;
    if (lo > MLDSA_GAMMA2) {
        lo -= two_gamma2;
    }
    if (rp - lo == MLDSA_Q - 1) {
        *r1 = 0;
        *r0 = lo - 1;
    } else {
        *r1 = (rp - lo) / two_gamma2;
        *r0 = lo;
    }
}

static void store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void store_le64(uint8_t out[8], uint64_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
    out[4] = (uint8_t)((v >> 32) & 0xFFU);
    out[5] = (uint8_t)((v >> 40) & 0xFFU);
    out[6] = (uint8_t)((v >> 48) & 0xFFU);
    out[7] = (uint8_t)((v >> 56) & 0xFFU);
}

/*
 * Exhaustively verify that literal FIPS 204 Decompose matches
 * mld_decompose across all r in [0, q - 1], including the corner case r -
 * r0 = q - 1.
 */
static int verify_decompose_equivalence(void)
{
    int32_t r;
    int32_t f1, f0, m1, m0;

    for (r = 0; r < MLDSA_Q; r++) {
        fips_decompose(r, &f1, &f0);
        mld_decompose(&m0, &m1, r);
        if (f1 != m1 || f0 != m0) {
            fprintf(stderr,
                    "FATAL: Decompose mismatch at r=%" PRId32
                    ": fips=(%" PRId32 ",%" PRId32 ") mld=(%" PRId32
                    ",%" PRId32 ")\n",
                    r, f1, f0, m1, m0);
            return -1;
        }
    }

    fips_decompose(MLDSA_Q - MLDSA_GAMMA2, &f1, &f0);
    if (f1 != 0 || f0 != -MLDSA_GAMMA2) {
        fprintf(stderr,
                "FATAL: Decompose corner case q - gamma2 failed\n");
        return -1;
    }

    fips_decompose(MLDSA_Q - 1, &f1, &f0);
    if (f1 != 0 || f0 != -1) {
        fprintf(stderr, "FATAL: Decompose corner case q - 1 failed\n");
        return -1;
    }

    return 0;
}

static void derive_key_seed(uint8_t seed[MLDSA_SEEDBYTES],
                            uint64_t key_idx)
{
    uint8_t in[16 + 8 + 4];
    static const uint8_t tag[16] = {'M', 'L', 'D', 'S', 'A', '-',
                                    'L', 'O', 'C', '-', 'K', 'E',
                                    'Y', '-', '0', '1'};
    memcpy(in, tag, sizeof(tag));
    store_le64(in + 16, key_idx);
    store_le32(in + 24, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    mld_shake256(seed, MLDSA_SEEDBYTES, in, sizeof(in));
}

static void derive_attempt_seeds(uint8_t rhoprime[MLDSA_CRHBYTES],
                                 uint8_t mu[MLDSA_CRHBYTES],
                                 uint64_t attempt)
{
    uint8_t in[16 + 8 + 4];
    uint8_t out[2 * MLDSA_CRHBYTES];
    static const uint8_t tag[16] = {'M', 'L', 'D', 'S', 'A', '-',
                                    'L', 'O', 'C', '-', 'A', 'T',
                                    'T', '-', '0', '1'};
    memcpy(in, tag, sizeof(tag));
    store_le64(in + 16, attempt);
    store_le32(in + 24, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    mld_shake256(out, sizeof(out), in, sizeof(in));
    memcpy(rhoprime, out, MLDSA_CRHBYTES);
    memcpy(mu, out + MLDSA_CRHBYTES, MLDSA_CRHBYTES);
}

static void hash_challenge(
    uint8_t c_tilde[MLDSA_CTILDEBYTES], const uint8_t mu[MLDSA_CRHBYTES],
    const uint8_t w1_packed[MLDSA_K * MLDSA_POLYW1_PACKEDBYTES])
{
    mld_shake256ctx st;
    mld_shake256_init(&st);
    mld_shake256_absorb(&st, mu, MLDSA_CRHBYTES);
    mld_shake256_absorb(&st, w1_packed,
                        (size_t)(MLDSA_K * MLDSA_POLYW1_PACKEDBYTES));
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(c_tilde, MLDSA_CTILDEBYTES, &st);
    mld_shake256_release(&st);
}

/*
 * Pack hint bits into sig + MLDSA_SIG_H_OFFSET following FIPS 204
 * Algorithm 20 (HintBitPack). Caller ensures total weight <= MLDSA_OMEGA.
 */
static void pack_hint_bits(uint8_t sig[MLDSA_CRYPTO_BYTES],
                           const uint8_t h_bits[MLDSA_K * MLDSA_N])
{
    uint8_t *sig_h = sig + MLDSA_SIG_H_OFFSET;
    unsigned int k, j, idx;

    memset(sig_h, 0, MLDSA_POLYVECH_PACKEDBYTES);
    idx = 0;
    for (k = 0; k < MLDSA_K; k++) {
        for (j = 0; j < MLDSA_N; j++) {
            if (h_bits[k * MLDSA_N + j] != 0) {
                sig_h[idx] = (uint8_t)j;
                idx++;
            }
        }
        sig_h[MLDSA_OMEGA + k] = (uint8_t)idx;
    }
}

static void fprint_json_histogram(FILE *fp, const uint64_t *hist,
                                  unsigned int max_val)
{
    unsigned int i;
    fputc('[', fp);
    for (i = 0; i <= max_val; i++) {
        if (i > 0) {
            fputc(',', fp);
        }
        fprintf(fp, "%" PRIu64, hist[i]);
    }
    fputc(']', fp);
}

static int parse_u64(const char *s, int allow_zero, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;

    if (s == NULL || s[0] == '\0' || s[0] == '-') {
        return -1;
    }
    errno = 0;
    v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' ||
        (!allow_zero && v == 0)) {
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

int main(int argc, char **argv)
{
    uint64_t num_attempts = DEFAULT_ATTEMPTS;
    uint64_t first_key = 0ULL;
    uint64_t num_keys_arg = 0ULL;
    int has_keys_arg = 0;
    int has_attempts_arg = 0;
    const char *json_path = NULL;
    uint64_t start_attempt;
    uint64_t idx_att;
    uint64_t keypairs_generated = 0;

    uint64_t secret_accepts = 0;
    uint64_t full_accepts = 0;
    uint64_t disagreements = 0;
    uint64_t highbits_mismatches = 0;
    uint64_t slot_range_violations = 0;
    uint64_t verify_failures = 0;
    uint64_t public_hint_mismatches = 0;
    uint64_t make_hint_impl_mismatches = 0;
    uint64_t post_check_failures = 0;
    uint64_t ct0_failures = 0;
    uint64_t hint_weight_failures = 0;
    uint64_t empty_at_risk_count = 0;

    uint64_t sum_r_z = 0;
    uint64_t sum_r_r = 0;
    uint64_t sum_r_total = 0;
    unsigned int max_r_z = 0;
    unsigned int max_r_r = 0;
    unsigned int max_r_total = 0;

    static uint64_t hist_r_z[MAX_Z_COEFFS + 1];
    static uint64_t hist_r_r[MAX_R_COEFFS + 1];
    static uint64_t hist_r_total[MAX_TOTAL_COEFFS + 1];

    uint8_t pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[MLDSA_CRYPTO_SECRETKEYBYTES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t rho[MLDSA_SEEDBYTES];
    uint8_t tr[MLDSA_TRBYTES];
    uint8_t key_bytes[MLDSA_SEEDBYTES];

    uint8_t rhoprime[MLDSA_CRHBYTES];
    uint8_t mu[MLDSA_CRHBYTES];
    uint8_t w1_packed[MLDSA_K * MLDSA_POLYW1_PACKEDBYTES];
    uint8_t c_tilde[MLDSA_CTILDEBYTES];
    uint8_t sig[MLDSA_CRYPTO_BYTES];
    uint8_t h_fips[MLDSA_K * MLDSA_N];

    mld_polymat *mat = NULL;
    mld_sk_s1hat *s1hat = NULL;
    mld_sk_s2hat *s2hat = NULL;
    mld_sk_t0hat *t0hat = NULL;
    mld_polyveck *t1_shifted_hat = NULL;

    mld_yvec *y = NULL;
    mld_yvec_scratch *scratch_yvec = NULL;
    mld_polyveck *w = NULL;
    mld_polyveck *w1 = NULL;
    mld_polyveck *w0 = NULL;
    mld_polyveck *w_minus_cs2 = NULL;
    mld_polyveck *r1_vec = NULL;
    mld_polyvecl *cs1 = NULL;
    mld_polyvecl *z_vec = NULL;
    mld_polyvecl *z_hat = NULL;
    mld_polyveck *cs2 = NULL;
    mld_polyveck *ct0 = NULL;
    mld_poly c_poly;
    mld_poly chat;
    mld_poly az_k;
    mld_poly ct1d_k;

    int exit_code = EXIT_SUCCESS;

    {
        int ai = 1;
        while (ai < argc) {
            if (strcmp(argv[ai], "--json") == 0 && ai + 1 < argc) {
                json_path = argv[ai + 1];
                ai += 2;
            } else if (strcmp(argv[ai], "--first-key") == 0 &&
                       ai + 1 < argc) {
                if (parse_u64(argv[ai + 1], 1, &first_key) != 0) {
                    fprintf(stderr, "Error: invalid --first-key '%s'\n",
                            argv[ai + 1]);
                    return EXIT_FAILURE;
                }
                ai += 2;
            } else if (strcmp(argv[ai], "--keys") == 0 && ai + 1 < argc) {
                if (parse_u64(argv[ai + 1], 0, &num_keys_arg) != 0) {
                    fprintf(stderr, "Error: invalid --keys '%s'\n",
                            argv[ai + 1]);
                    return EXIT_FAILURE;
                }
                has_keys_arg = 1;
                ai += 2;
            } else if (argv[ai][0] != '-' && !has_attempts_arg) {
                if (parse_u64(argv[ai], 0, &num_attempts) != 0) {
                    fprintf(stderr, "Error: invalid num_attempts '%s'\n",
                            argv[ai]);
                    return EXIT_FAILURE;
                }
                has_attempts_arg = 1;
                ai++;
            } else {
                fprintf(stderr,
                        "Usage: %s [num_attempts] [--json <file>] "
                        "[--first-key <i>] [--keys <k>]\n",
                        argv[0]);
                return EXIT_FAILURE;
            }
        }
        if (has_keys_arg) {
            num_attempts = num_keys_arg * KEY_ROTATION_INTERVAL;
        }
        start_attempt = first_key * KEY_ROTATION_INTERVAL;
    }

    if (verify_decompose_equivalence() != 0) {
        return EXIT_FAILURE;
    }

    mat = (mld_polymat *)alloc_aligned(sizeof(*mat));
    s1hat = (mld_sk_s1hat *)alloc_aligned(sizeof(*s1hat));
    s2hat = (mld_sk_s2hat *)alloc_aligned(sizeof(*s2hat));
    t0hat = (mld_sk_t0hat *)alloc_aligned(sizeof(*t0hat));
    t1_shifted_hat =
        (mld_polyveck *)alloc_aligned(sizeof(*t1_shifted_hat));
    y = (mld_yvec *)alloc_aligned(sizeof(*y));
    scratch_yvec =
        (mld_yvec_scratch *)alloc_aligned(sizeof(*scratch_yvec));
    w = (mld_polyveck *)alloc_aligned(sizeof(*w));
    w1 = (mld_polyveck *)alloc_aligned(sizeof(*w1));
    w0 = (mld_polyveck *)alloc_aligned(sizeof(*w0));
    w_minus_cs2 = (mld_polyveck *)alloc_aligned(sizeof(*w_minus_cs2));
    r1_vec = (mld_polyveck *)alloc_aligned(sizeof(*r1_vec));
    cs1 = (mld_polyvecl *)alloc_aligned(sizeof(*cs1));
    z_vec = (mld_polyvecl *)alloc_aligned(sizeof(*z_vec));
    z_hat = (mld_polyvecl *)alloc_aligned(sizeof(*z_hat));
    cs2 = (mld_polyveck *)alloc_aligned(sizeof(*cs2));
    ct0 = (mld_polyveck *)alloc_aligned(sizeof(*ct0));

    if (!mat || !s1hat || !s2hat || !t0hat || !t1_shifted_hat || !y ||
        !scratch_yvec || !w || !w1 || !w0 || !w_minus_cs2 || !r1_vec ||
        !cs1 || !z_vec || !z_hat || !cs2 || !ct0) {
        fprintf(stderr, "FATAL: memory allocation failed\n");
        exit_code = EXIT_FAILURE;
        goto cleanup;
    }

    for (idx_att = 0; idx_att < num_attempts; idx_att++) {
        uint64_t attempt = start_attempt + idx_att;
        unsigned int l, k, j;
        int reject_z = 0;
        int reject_r0 = 0;
        int fips_accept = 0;
        int loc_reject = 0;
        int loc_accept = 0;
        unsigned int r_z_count = 0;
        unsigned int r_r_count = 0;
        unsigned int r_total_count = 0;

        /* Step a: rotate key pair every 1000 attempts and expand
         * internals. */
        if (idx_att == 0 || attempt % KEY_ROTATION_INTERVAL == 0) {
            uint64_t key_idx = attempt / KEY_ROTATION_INTERVAL;
            derive_key_seed(key_seed, key_idx);
            if (mld_sign_keypair_internal(pk, sk, key_seed, NULL) != 0) {
                fprintf(stderr,
                        "FATAL: keygen failed at key_idx=%" PRIu64 "\n",
                        key_idx);
                exit_code = EXIT_FAILURE;
                goto cleanup;
            }
            mld_unpack_sk(rho, tr, key_bytes, t0hat, s1hat, s2hat, sk);
            mld_polyvec_matrix_expand(mat, rho);
            for (k = 0; k < MLDSA_K; k++) {
                mld_unpack_pk_t1(&t1_shifted_hat->vec[k], pk, k);
                mld_poly_shiftl(&t1_shifted_hat->vec[k]);
                mld_poly_ntt(&t1_shifted_hat->vec[k]);
            }
            keypairs_generated++;
        }

        /* Step b: sample mask y in [-gamma1 + 1, gamma1] via SHAKE256. */
        derive_attempt_seeds(rhoprime, mu, attempt);
        mld_yvec_init(y, rhoprime, 0);
        for (l = 0; l < MLDSA_L; l++) {
            for (j = 0; j < MLDSA_N; j++) {
                int32_t yv = y->vec.vec[l].coeffs[j];
                if (yv < -(MLDSA_GAMMA1 - 1) || yv > MLDSA_GAMMA1) {
                    fprintf(stderr, "FATAL: y out of range\n");
                    exit_code = EXIT_FAILURE;
                    goto cleanup;
                }
            }
        }

        /* Step c: compute w = A*y and (w1, w0) = Decompose(w). */
        mld_polyvec_matrix_pointwise_montgomery_yvec(w, mat, y,
                                                     scratch_yvec);
        mld_polyveck_caddq(w);
        for (k = 0; k < MLDSA_K; k++) {
            for (j = 0; j < MLDSA_N; j++) {
                fips_decompose(w->vec[k].coeffs[j], &w1->vec[k].coeffs[j],
                               &w0->vec[k].coeffs[j]);
            }
            mld_polyw1_pack(w1_packed + k * MLDSA_POLYW1_PACKEDBYTES,
                            &w1->vec[k]);
        }

        /* Step d: c_tilde = H(mu || w1Encode(w1)), c =
         * SampleInBall(c_tilde). */
        hash_challenge(c_tilde, mu, w1_packed);
        mld_poly_challenge(&c_poly, c_tilde);
        chat = c_poly;
        mld_poly_ntt(&chat);

        /* Step e: FIPS rejection-sampling decision on z and
         * LowBits(w-cs2). */
        for (l = 0; l < MLDSA_L; l++) {
            mld_sk_s1hat_get_poly(&cs1->vec[l], s1hat, l);
            mld_poly_pointwise_montgomery(&cs1->vec[l], &chat);
            mld_poly_invntt_tomont(&cs1->vec[l]);
            for (j = 0; j < MLDSA_N; j++) {
                int32_t cs1_val = mod_q_centered(cs1->vec[l].coeffs[j]);
                int32_t z_val;
                if (abs_i32(cs1_val) > MLDSA_BETA) {
                    fprintf(stderr, "FATAL: |cs1| > beta\n");
                    exit_code = EXIT_FAILURE;
                    goto cleanup;
                }
                cs1->vec[l].coeffs[j] = cs1_val;
                z_val = y->vec.vec[l].coeffs[j] + cs1_val;
                z_vec->vec[l].coeffs[j] = z_val;
                if (abs_i32(z_val) >= MLDSA_GAMMA1 - MLDSA_BETA) {
                    reject_z = 1;
                }
            }
        }

        for (k = 0; k < MLDSA_K; k++) {
            mld_sk_s2hat_get_poly(&cs2->vec[k], s2hat, k);
            mld_poly_pointwise_montgomery(&cs2->vec[k], &chat);
            mld_poly_invntt_tomont(&cs2->vec[k]);
            for (j = 0; j < MLDSA_N; j++) {
                int32_t cs2_val = mod_q_centered(cs2->vec[k].coeffs[j]);
                int32_t diff_val;
                int32_t r1_val, r0_val;
                if (abs_i32(cs2_val) > MLDSA_BETA) {
                    fprintf(stderr, "FATAL: |cs2| > beta\n");
                    exit_code = EXIT_FAILURE;
                    goto cleanup;
                }
                cs2->vec[k].coeffs[j] = cs2_val;
                diff_val = mod_q_pos((int64_t)w->vec[k].coeffs[j] -
                                     (int64_t)cs2_val);
                w_minus_cs2->vec[k].coeffs[j] = diff_val;
                fips_decompose(diff_val, &r1_val, &r0_val);
                r1_vec->vec[k].coeffs[j] = r1_val;
                if (abs_i32(r0_val) >= MLDSA_GAMMA2 - MLDSA_BETA) {
                    reject_r0 = 1;
                }
            }
        }

        fips_accept = (!reject_z && !reject_r0);

        /* Step f: locality decision over at-risk sets R_z and R_r. */
        for (l = 0; l < MLDSA_L; l++) {
            for (j = 0; j < MLDSA_N; j++) {
                int32_t y_val = y->vec.vec[l].coeffs[j];
                int32_t ay = abs_i32(y_val);
                if (ay >= MLDSA_GAMMA1 - 2 * MLDSA_BETA) {
                    int32_t a_i = ay - (MLDSA_GAMMA1 - 2 * MLDSA_BETA);
                    int32_t e_i = (y_val > 0) ? 1 : -1;
                    int32_t x_i = a_i + e_i * cs1->vec[l].coeffs[j];
                    r_z_count++;
                    if (x_i < -MLDSA_BETA || x_i > 3 * MLDSA_BETA) {
                        slot_range_violations++;
                    }
                    if (x_i >= MLDSA_BETA) {
                        loc_reject = 1;
                    }
                }
            }
        }

        for (k = 0; k < MLDSA_K; k++) {
            for (j = 0; j < MLDSA_N; j++) {
                int32_t w0_val = w0->vec[k].coeffs[j];
                int32_t aw0 = abs_i32(w0_val);
                if (aw0 >= MLDSA_GAMMA2 - 2 * MLDSA_BETA) {
                    int32_t a_i = aw0 - (MLDSA_GAMMA2 - 2 * MLDSA_BETA);
                    int32_t e_i = (w0_val > 0) ? -1 : 1;
                    int32_t x_i = a_i + e_i * cs2->vec[k].coeffs[j];
                    r_r_count++;
                    if (x_i < -MLDSA_BETA || x_i > 3 * MLDSA_BETA) {
                        slot_range_violations++;
                    }
                    if (x_i >= MLDSA_BETA) {
                        loc_reject = 1;
                    }
                }
            }
        }

        loc_accept = !loc_reject;

        /* Update at-risk statistics. */
        r_total_count = r_z_count + r_r_count;
        hist_r_z[r_z_count]++;
        hist_r_r[r_r_count]++;
        hist_r_total[r_total_count]++;
        sum_r_z += r_z_count;
        sum_r_r += r_r_count;
        sum_r_total += r_total_count;
        if (r_z_count > max_r_z) {
            max_r_z = r_z_count;
        }
        if (r_r_count > max_r_r) {
            max_r_r = r_r_count;
        }
        if (r_total_count > max_r_total) {
            max_r_total = r_total_count;
        }
        if (r_total_count == 0) {
            empty_at_risk_count++;
        }

        /* Step g: check agreement, HighBits, public hints, and
         * verification. */
        if (fips_accept != loc_accept) {
            disagreements++;
        }

        if (fips_accept) {
            int ct0_ok = 1;
            int hint_weight_ok = 1;
            unsigned int h_weight = 0;

            secret_accepts++;

            /* Assert HighBits(w - c*s2) == w1. */
            for (k = 0; k < MLDSA_K; k++) {
                for (j = 0; j < MLDSA_N; j++) {
                    if (r1_vec->vec[k].coeffs[j] != w1->vec[k].coeffs[j]) {
                        highbits_mismatches++;
                    }
                }
            }

            /* Compute c*t0 and FIPS MakeHint(-c*t0, w - c*s2 + c*t0). */
            for (k = 0; k < MLDSA_K; k++) {
                mld_sk_t0hat_get_poly(&ct0->vec[k], t0hat, k);
                mld_poly_pointwise_montgomery(&ct0->vec[k], &chat);
                mld_poly_invntt_tomont(&ct0->vec[k]);
                for (j = 0; j < MLDSA_N; j++) {
                    int32_t ct0_val =
                        mod_q_centered(ct0->vec[k].coeffs[j]);
                    int32_t r_hint;
                    int32_t h_r1, h_r0;
                    uint8_t hb;

                    ct0->vec[k].coeffs[j] = ct0_val;
                    if (abs_i32(ct0_val) >= MLDSA_GAMMA2) {
                        ct0_ok = 0;
                    }
                    r_hint =
                        mod_q_pos((int64_t)w_minus_cs2->vec[k].coeffs[j] +
                                  (int64_t)ct0_val);
                    fips_decompose(r_hint, &h_r1, &h_r0);
                    hb = (h_r1 != r1_vec->vec[k].coeffs[j]) ? 1U : 0U;
                    h_fips[k * MLDSA_N + j] = hb;
                    h_weight += hb;
                }
            }

            /* Cross-check mld_make_hint when ||c*t0||_inf < gamma2. */
            if (ct0_ok) {
                for (k = 0; k < MLDSA_K; k++) {
                    for (j = 0; j < MLDSA_N; j++) {
                        int32_t a0 = w0->vec[k].coeffs[j] -
                                     cs2->vec[k].coeffs[j] +
                                     ct0->vec[k].coeffs[j];
                        unsigned int mh =
                            mld_make_hint(a0, w1->vec[k].coeffs[j]);
                        if (mh != (unsigned int)h_fips[k * MLDSA_N + j]) {
                            make_hint_impl_mismatches++;
                        }
                    }
                }
            }

            /* Check public hint h'_i = [HighBits(A*z - c*t1*2^d)_i !=
             * w1_i]. */
            *z_hat = *z_vec;
            mld_polyvecl_ntt(z_hat);
            for (k = 0; k < MLDSA_K; k++) {
                mld_polyvec_matrix_pointwise_montgomery_row(&az_k, mat,
                                                            z_hat, k);
                ct1d_k = t1_shifted_hat->vec[k];
                mld_poly_pointwise_montgomery(&ct1d_k, &chat);
                mld_poly_sub(&az_k, &ct1d_k);
                mld_poly_reduce(&az_k);
                mld_poly_invntt_tomont(&az_k);
                mld_poly_caddq(&az_k);
                for (j = 0; j < MLDSA_N; j++) {
                    int32_t pub_hi, pub_lo;
                    uint8_t h_pub;
                    fips_decompose(az_k.coeffs[j], &pub_hi, &pub_lo);
                    h_pub = (pub_hi != w1->vec[k].coeffs[j]) ? 1U : 0U;
                    if (h_pub != h_fips[k * MLDSA_N + j]) {
                        public_hint_mismatches++;
                    }
                }
            }

            if (h_weight > MLDSA_OMEGA) {
                hint_weight_ok = 0;
            }
            if (!ct0_ok) {
                ct0_failures++;
            }
            if (!hint_weight_ok) {
                hint_weight_failures++;
            }

            if (!ct0_ok || !hint_weight_ok) {
                post_check_failures++;
            } else {
                full_accepts++;
                mld_pack_sig_c(sig, c_tilde);
                for (l = 0; l < MLDSA_L; l++) {
                    mld_pack_sig_z(sig, &z_vec->vec[l], l);
                }
                pack_hint_bits(sig, h_fips);
                if (mld_sign_verify_extmu(sig, mu, pk, NULL) != 0) {
                    verify_failures++;
                }
            }
        }
    }

    /* Emit single machine-readable JSON summary line first. */
    {
        double dn = (double)num_attempts;
        double secret_accept_rate = (double)secret_accepts / dn;
        double full_accept_rate = (double)full_accepts / dn;
        double mean_r_z = (double)sum_r_z / dn;
        double mean_r_r = (double)sum_r_r / dn;
        double mean_r_total = (double)sum_r_total / dn;
        double empty_frac = (double)empty_at_risk_count / dn;

        FILE *outs[2];
        size_t n_outs = 1U;
        size_t oi;
        outs[0] = stdout;
        if (json_path != NULL && json_path[0] != '\0') {
            FILE *jfp = fopen(json_path, "w");
            if (jfp == NULL) {
                fprintf(stderr, "Error: cannot open JSON output '%s'\n",
                        json_path);
                exit_code = EXIT_FAILURE;
                goto cleanup;
            }
            outs[1] = jfp;
            n_outs = 2U;
        }
        for (oi = 0U; oi < n_outs; oi++) {
            FILE *fp = outs[oi];
            fprintf(
                fp,
                "{\"param_set\":%d,\"decompose_exhaustive_ok\":true,"
                "\"attempts\":%" PRIu64 ",\"keypairs\":%" PRIu64
                ",\"secret_accepts\":%" PRIu64
                ",\"secret_accept_rate\":%.6f,\"full_accepts\":%" PRIu64
                ",\"full_accept_rate\":%.6f,\"post_check_failures\":"
                "%" PRIu64 ",\"ct0_failures\":%" PRIu64
                ",\"hint_weight_failures\":%" PRIu64
                ",\"disagreements\":%" PRIu64
                ",\"highbits_mismatches\":%" PRIu64
                ",\"slot_range_violations\":%" PRIu64
                ",\"public_hint_mismatches\":%" PRIu64
                ",\"make_hint_impl_mismatches\":%" PRIu64
                ",\"verify_failures\":%" PRIu64
                ",\"empty_at_risk_count\":%" PRIu64
                ",\"empty_at_risk_fraction\":%.6f"
                ",\"mean_r_z\":%.6f,\"mean_r_r\":%.6f,\"mean_r_total\":%."
                "6f"
                ",\"max_r_z\":%u,\"max_r_r\":%u,\"max_r_total\":%u"
                ",\"hist_r_z\":",
                MLD_CONFIG_PARAMETER_SET, num_attempts, keypairs_generated,
                secret_accepts, secret_accept_rate, full_accepts,
                full_accept_rate, post_check_failures, ct0_failures,
                hint_weight_failures, disagreements, highbits_mismatches,
                slot_range_violations, public_hint_mismatches,
                make_hint_impl_mismatches, verify_failures,
                empty_at_risk_count, empty_frac, mean_r_z, mean_r_r,
                mean_r_total, max_r_z, max_r_r, max_r_total);
            fprint_json_histogram(fp, hist_r_z, max_r_z);
            fprintf(fp, ",\"hist_r_r\":");
            fprint_json_histogram(fp, hist_r_r, max_r_r);
            fprintf(fp, ",\"hist_r_total\":");
            fprint_json_histogram(fp, hist_r_total, max_r_total);
            fprintf(fp, "}\n");
            if (oi == 1U) {
                fclose(fp);
            }
        }

        /* Emit concise human-readable summary. */
        printf("ML-DSA-%d locality check (N=%" PRIu64 ", keys=%" PRIu64
               ")\n",
               MLD_CONFIG_PARAMETER_SET, num_attempts, keypairs_generated);
        printf("  secret accept : %" PRIu64 " / %" PRIu64
               " (%.4f), full accept : %" PRIu64 " / %" PRIu64 " (%.4f)\n",
               secret_accepts, num_attempts, secret_accept_rate,
               full_accepts, num_attempts, full_accept_rate);
        printf("  post-check    : %" PRIu64 " failed (ct0=%" PRIu64
               ", hint_weight=%" PRIu64 ")\n",
               post_check_failures, ct0_failures, hint_weight_failures);
        printf(
            "  at-risk slots : mean(|R_z|)=%.4f (max=%u), "
            "mean(|R_r|)=%.4f (max=%u), mean(total)=%.4f (max=%u)\n",
            mean_r_z, max_r_z, mean_r_r, max_r_r, mean_r_total,
            max_r_total);
        printf("  empty at-risk : %" PRIu64 " / %" PRIu64 " (%.4f)\n",
               empty_at_risk_count, num_attempts, empty_frac);
        printf("  checks        : disagreements=%" PRIu64
               ", highbits_err=%" PRIu64 ", slot_range_err=%" PRIu64
               ", pub_hint_err=%" PRIu64 ", verify_err=%" PRIu64 "\n",
               disagreements, highbits_mismatches, slot_range_violations,
               public_hint_mismatches, verify_failures);
    }

    if (disagreements != 0 || highbits_mismatches != 0 ||
        slot_range_violations != 0 || public_hint_mismatches != 0 ||
        make_hint_impl_mismatches != 0 || verify_failures != 0) {
        exit_code = EXIT_FAILURE;
    }

cleanup:
    free(ct0);
    free(cs2);
    free(z_hat);
    free(z_vec);
    free(cs1);
    free(r1_vec);
    free(w_minus_cs2);
    free(w0);
    free(w1);
    free(w);
    free(scratch_yvec);
    free(y);
    free(t1_shifted_hat);
    free(t0hat);
    free(s2hat);
    free(s1hat);
    free(mat);
    return exit_code;
}
