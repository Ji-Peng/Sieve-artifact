/*
 * Binary serialization of per-party key shares and one-time presignature
 * bundles between sieve_dealer and sieve_party.
 */

#ifndef SIEVE_BUNDLE_IO_H
#define SIEVE_BUNDLE_IO_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "protocol/journal.h"
#include "protocol/protocol.h"
#include "sieve_wipe.h"

#define SIEVE_BUNDLE_MAGIC "SVBD"
#define SIEVE_BUNDLE_VERSION 1U

#define SIEVE_Z_PACKED_BYTES (((23U * SIEVE_Z) + 7U) / 8U)
#define SIEVE_W_PACKED_BYTES (((23U * SIEVE_W) + 7U) / 8U)
#define SIEVE_SLOTS_PACKED_BYTES (((23U * SIEVE_SLOTS) + 7U) / 8U)
#define SIEVE_G_PACKED_BYTES \
    (((23U * (size_t)MLDSA_N * SIEVE_SLOTS) + 7U) / 8U)
#define SIEVE_H_PACKED_BYTES (((23U * SIEVE_GATE_TABLE_LEN) + 7U) / 8U)

#define SIEVE_KEY_WIRE_BYTES                                         \
    (SIEVE_SID_BYTES + MLDSA_CRYPTO_PUBLICKEYBYTES + MLDSA_TRBYTES + \
     MLDSA_SK_T0_BYTES + SIEVE_Z_PACKED_BYTES + SIEVE_W_PACKED_BYTES)

static inline FILE *bio_secret_create(const char *path)
{
    int fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    FILE *fp;
    if (fd < 0)
        return NULL;
    fp = fdopen(fd, "wb");
    if (fp == NULL) {
        close(fd);
        unlink(path);
    }
    return fp;
}

static inline FILE *bio_secret_temp(char *path)
{
    int fd = mkstemp(path);
    FILE *fp;
    if (fd < 0)
        return NULL;
    fp = fdopen(fd, "wb");
    if (fp == NULL) {
        close(fd);
        unlink(path);
    }
    return fp;
}

static inline int bio_secret_close(FILE *fp)
{
    int rc = fflush(fp);
    if (rc == 0)
        rc = fsync(fileno(fp));
    if (fclose(fp) != 0)
        rc = -1;
    return rc;
}

static inline void bio_store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static inline uint32_t bio_load_le32(const uint8_t in[4])
{
    return (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
}

static inline int bio_write_exact(FILE *fp, const void *buf, size_t len)
{
    if (len == 0U) {
        return 0;
    }
    return (fwrite(buf, 1U, len, fp) == len) ? 0 : -1;
}

static inline int bio_read_exact(FILE *fp, void *buf, size_t len)
{
    if (len == 0U) {
        return 0;
    }
    return (fread(buf, 1U, len, fp) == len) ? 0 : -1;
}

/*
 * Write the fixed header and long-term key share for one party to `fp`.
 * `packed_t0` points to `MLDSA_SK_T0_BYTES` bytes (`dealer->sk +
 * MLDSA_SK_T0_OFFSET`).
 */
static inline int sieve_bundle_write_header(
    FILE *fp, const sieve_party_key_t *key,
    const uint8_t packed_t0[MLDSA_SK_T0_BYTES],
    const uint8_t sid_base[SIEVE_SID_BYTES], uint32_t num_presigs)
{
    uint8_t hdr[32];
    uint8_t s1_buf[SIEVE_Z_PACKED_BYTES];
    uint8_t s2_buf[SIEVE_W_PACKED_BYTES];

    if (fp == NULL || key == NULL || packed_t0 == NULL ||
        sid_base == NULL) {
        return -1;
    }

    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, SIEVE_BUNDLE_MAGIC, 4U);
    bio_store_le32(hdr + 4U, SIEVE_BUNDLE_VERSION);
    bio_store_le32(hdr + 8U, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    bio_store_le32(hdr + 12U, (uint32_t)key->n);
    bio_store_le32(hdr + 16U, (uint32_t)key->t);
    bio_store_le32(hdr + 20U, (uint32_t)key->party_idx);
    hdr[24] = key->party_id;
    hdr[25] = (uint8_t)((key->point_mode == SHAMIR_POINTS_NTT) ? 1U : 0U);
    bio_store_le32(hdr + 28U, num_presigs);

    pack_fq_23(s1_buf, key->s1_share, SIEVE_Z);
    pack_fq_23(s2_buf, key->s2_share, SIEVE_W);

    if (bio_write_exact(fp, hdr, sizeof(hdr)) != 0 ||
        bio_write_exact(fp, sid_base, SIEVE_SID_BYTES) != 0 ||
        bio_write_exact(fp, key->parties, key->n) != 0 ||
        bio_write_exact(fp, key->pk, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0 ||
        bio_write_exact(fp, key->tr, MLDSA_TRBYTES) != 0 ||
        bio_write_exact(fp, packed_t0, MLDSA_SK_T0_BYTES) != 0 ||
        bio_write_exact(fp, s1_buf, sizeof(s1_buf)) != 0 ||
        bio_write_exact(fp, s2_buf, sizeof(s2_buf)) != 0) {
        sieve_wipe(s1_buf, sizeof(s1_buf));
        sieve_wipe(s2_buf, sizeof(s2_buf));
        return -1;
    }
    sieve_wipe(s1_buf, sizeof(s1_buf));
    sieve_wipe(s2_buf, sizeof(s2_buf));
    return 0;
}

/* Append one 23-bit-packed presignature bundle to `fp`. */
static inline int sieve_bundle_write_presig(FILE *fp,
                                            const sieve_presig_bundle_t *b)
{
    uint8_t meta[4];
    uint8_t z_buf[SIEVE_Z_PACKED_BYTES];
    uint8_t w_buf[SIEVE_W_PACKED_BYTES];
    uint8_t sl_buf[SIEVE_SLOTS_PACKED_BYTES];
    uint8_t *g_buf = NULL;
    uint8_t *h_buf = NULL;
    int rc = -1;

    if (fp == NULL || b == NULL) {
        return -1;
    }

    g_buf = (uint8_t *)malloc(SIEVE_G_PACKED_BYTES);
    h_buf = (uint8_t *)malloc(SIEVE_H_PACKED_BYTES);
    if (g_buf == NULL || h_buf == NULL) {
        goto cleanup;
    }

    bio_store_le32(meta,
                   (uint32_t)b->d_w1 | (b->has_b5 ? 0x80000000U : 0U));
    if (bio_write_exact(fp, meta, sizeof(meta)) != 0) {
        goto cleanup;
    }

    pack_fq_23(z_buf, b->y_share, SIEVE_Z);
    if (bio_write_exact(fp, z_buf, sizeof(z_buf)) != 0) {
        goto cleanup;
    }

    pack_fq_23(w_buf, b->w1_share, SIEVE_W);
    if (bio_write_exact(fp, w_buf, sizeof(w_buf)) != 0) {
        goto cleanup;
    }

    pack_fq_23(sl_buf, b->a_share, SIEVE_SLOTS);
    if (bio_write_exact(fp, sl_buf, sizeof(sl_buf)) != 0) {
        goto cleanup;
    }

    pack_fq_23(g_buf, b->G_share, (size_t)MLDSA_N * SIEVE_SLOTS);
    if (bio_write_exact(fp, g_buf, SIEVE_G_PACKED_BYTES) != 0) {
        goto cleanup;
    }

    pack_fq_23(sl_buf, b->xi_share, SIEVE_SLOTS);
    if (bio_write_exact(fp, sl_buf, sizeof(sl_buf)) != 0) {
        goto cleanup;
    }

    pack_fq_23(h_buf, b->H_share, SIEVE_GATE_TABLE_LEN);
    if (bio_write_exact(fp, h_buf, SIEVE_H_PACKED_BYTES) != 0) {
        goto cleanup;
    }

    pack_fq_23(z_buf, b->u_mask_share, SIEVE_Z);
    if (bio_write_exact(fp, z_buf, sizeof(z_buf)) != 0) {
        goto cleanup;
    }

    if (!b->has_b5) {
        pack_fq_23(z_buf, b->zero_2t_share, SIEVE_Z);
        if (bio_write_exact(fp, z_buf, sizeof(z_buf)) != 0) {
            goto cleanup;
        }
    } else {
        uint8_t th_buf[3];
        pack_fq_23(th_buf, &b->theta_share, 1U);
        pack_fq_23(z_buf, b->theta_u_share, SIEVE_Z);
        if (bio_write_exact(fp, th_buf, sizeof(th_buf)) != 0 ||
            bio_write_exact(fp, z_buf, sizeof(z_buf)) != 0) {
            sieve_wipe(th_buf, sizeof(th_buf));
            goto cleanup;
        }
        sieve_wipe(th_buf, sizeof(th_buf));
    }

    rc = 0;

cleanup:
    sieve_wipe(z_buf, sizeof(z_buf));
    sieve_wipe(w_buf, sizeof(w_buf));
    sieve_wipe(sl_buf, sizeof(sl_buf));
    if (h_buf != NULL) {
        sieve_wipe(h_buf, SIEVE_H_PACKED_BYTES);
        free(h_buf);
    }
    if (g_buf != NULL) {
        sieve_wipe(g_buf, SIEVE_G_PACKED_BYTES);
        free(g_buf);
    }
    return rc;
}

/*
 * Serialize one party's long-term key share and session seed into a
 * fixed-size byte buffer for networked key-share distribution.
 */
static inline int sieve_key_pack_wire(
    uint8_t out[SIEVE_KEY_WIRE_BYTES], const sieve_party_key_t *key,
    const uint8_t packed_t0[MLDSA_SK_T0_BYTES],
    const uint8_t sid_base[SIEVE_SID_BYTES])
{
    size_t off = 0U;

    if (out == NULL || key == NULL || packed_t0 == NULL ||
        sid_base == NULL) {
        return -1;
    }

    memcpy(out + off, sid_base, SIEVE_SID_BYTES);
    off += SIEVE_SID_BYTES;
    memcpy(out + off, key->pk, MLDSA_CRYPTO_PUBLICKEYBYTES);
    off += MLDSA_CRYPTO_PUBLICKEYBYTES;
    memcpy(out + off, key->tr, MLDSA_TRBYTES);
    off += MLDSA_TRBYTES;
    memcpy(out + off, packed_t0, MLDSA_SK_T0_BYTES);
    off += MLDSA_SK_T0_BYTES;
    pack_fq_23(out + off, key->s1_share, SIEVE_Z);
    off += SIEVE_Z_PACKED_BYTES;
    pack_fq_23(out + off, key->s2_share, SIEVE_W);
    return 0;
}

/*
 * Unpack a serialized long-term key share into `key` and initialize its
 * Shamir parity-check matrices and precomputed NTT tables.
 */
static inline int sieve_key_unpack_wire_ex(
    sieve_party_key_t *key, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    uint8_t sid_base_out[SIEVE_SID_BYTES], size_t n, size_t t,
    size_t party_idx, const uint8_t *parties,
    const uint8_t in[SIEVE_KEY_WIRE_BYTES], shamir_point_mode_t point_mode)
{
    uint8_t local_t0[MLDSA_SK_T0_BYTES];
    uint8_t *t0_dst = (packed_t0_out != NULL) ? packed_t0_out : local_t0;
    size_t off = 0U;
    unsigned int k, l, j;

    if (key == NULL || sid_base_out == NULL || parties == NULL ||
        in == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        2U * t + 1U > n || party_idx >= n || parties[party_idx] == 0U) {
        return -1;
    }

    memset(key, 0, sizeof(*key));
    key->n = n;
    key->t = t;
    key->party_idx = party_idx;
    key->party_id = parties[party_idx];
    key->point_mode = point_mode;
    memcpy(key->parties, parties, n);

    memcpy(sid_base_out, in + off, SIEVE_SID_BYTES);
    off += SIEVE_SID_BYTES;
    memcpy(key->pk, in + off, MLDSA_CRYPTO_PUBLICKEYBYTES);
    off += MLDSA_CRYPTO_PUBLICKEYBYTES;
    memcpy(key->tr, in + off, MLDSA_TRBYTES);
    off += MLDSA_TRBYTES;
    memcpy(t0_dst, in + off, MLDSA_SK_T0_BYTES);
    off += MLDSA_SK_T0_BYTES;

    if (unpack_fq_23(key->s1_share, in + off, SIEVE_Z) != 0) {
        sieve_party_key_free(key);
        return -1;
    }
    off += SIEVE_Z_PACKED_BYTES;
    if (unpack_fq_23(key->s2_share, in + off, SIEVE_W) != 0) {
        sieve_party_key_free(key);
        return -1;
    }

    if (shamir_parity_init_ex(&key->parity_t, key->parties, key->n, key->t,
                              point_mode) != 0 ||
        shamir_parity_init_ex(&key->parity_2t, key->parties, key->n,
                              2U * key->t, point_mode) != 0) {
        sieve_party_key_free(key);
        return -1;
    }

    mld_polyvec_matrix_expand(&key->mat, key->pk);
    for (k = 0U; k < MLDSA_K; k++) {
        mld_unpack_pk_t1(&key->t1_shifted_hat.vec[k], key->pk, k);
        mld_poly_shiftl(&key->t1_shifted_hat.vec[k]);
        mld_poly_ntt(&key->t1_shifted_hat.vec[k]);
    }
    mld_unpack_sk_t0hat(&key->t0hat, t0_dst);

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            key->s1hat_share.vec[l].coeffs[j] =
                (int32_t)key->s1_share[(size_t)l * MLDSA_N + j];
        }
    }
    mld_polyvecl_ntt(&key->s1hat_share);
    sieve_wipe(local_t0, sizeof(local_t0));
    return 0;
}

static inline int sieve_key_unpack_wire(
    sieve_party_key_t *key, uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    uint8_t sid_base_out[SIEVE_SID_BYTES], size_t n, size_t t,
    size_t party_idx, const uint8_t *parties,
    const uint8_t in[SIEVE_KEY_WIRE_BYTES])
{
    return sieve_key_unpack_wire_ex(key, packed_t0_out, sid_base_out, n, t,
                                    party_idx, parties, in,
                                    SHAMIR_POINTS_SEQ);
}

/*
 * Atomically write a party's key share and `num_presigs` presignature
 * bundles to `path` via a temporary file rename.
 */
static inline int sieve_bundle_save_file(
    const char *path, const sieve_party_key_t *key,
    const uint8_t packed_t0[MLDSA_SK_T0_BYTES],
    const uint8_t sid_base[SIEVE_SID_BYTES],
    const sieve_presig_bundle_t *presigs, size_t num_presigs)
{
    char tmp_path[1088];
    FILE *fp = NULL;
    size_t p;

    if (path == NULL || key == NULL || packed_t0 == NULL ||
        sid_base == NULL || (num_presigs > 0U && presigs == NULL) ||
        num_presigs > UINT32_MAX) {
        return -1;
    }
    if ((size_t)snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.XXXXXX",
                         path) >= sizeof(tmp_path)) {
        return -1;
    }

    fp = bio_secret_temp(tmp_path);
    if (fp == NULL) {
        return -1;
    }
    if (sieve_bundle_write_header(fp, key, packed_t0, sid_base,
                                  (uint32_t)num_presigs) != 0) {
        fclose(fp);
        (void)remove(tmp_path);
        return -1;
    }
    for (p = 0U; p < num_presigs; p++) {
        if (sieve_bundle_write_presig(fp, &presigs[p]) != 0) {
            fclose(fp);
            (void)remove(tmp_path);
            return -1;
        }
    }
    if (bio_secret_close(fp) != 0) {
        (void)remove(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        (void)remove(tmp_path);
        return -1;
    }
    return 0;
}

/*
 * Load a party's key share (and optionally raw `packed_t0_out`) plus all
 * stored presignature bundles from `path`. Allocates `*presigs_out`
 * (caller frees with `free(*presigs_out)`) and initializes `key` (caller
 * releases with `sieve_party_key_free(key)`).
 */
static inline int sieve_bundle_load_file_ex(
    const char *path, sieve_party_key_t *key,
    uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    uint8_t sid_base_out[SIEVE_SID_BYTES],
    sieve_presig_bundle_t **presigs_out, size_t *num_presigs_out)
{
    FILE *fp = NULL;
    uint8_t hdr[32];
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    uint8_t s1_buf[SIEVE_Z_PACKED_BYTES];
    uint8_t s2_buf[SIEVE_W_PACKED_BYTES];
    uint8_t z_buf[SIEVE_Z_PACKED_BYTES];
    uint8_t w_buf[SIEVE_W_PACKED_BYTES];
    uint8_t sl_buf[SIEVE_SLOTS_PACKED_BYTES];
    uint8_t *g_buf = NULL;
    uint8_t *h_buf = NULL;
    sieve_presig_bundle_t *bundles = NULL;
    uint32_t ver, param_set, n_u32, t_u32, idx_u32, count_u32 = 0U;
    unsigned int k, l, j;
    size_t p;
    int rc = -1;

    if (path == NULL || key == NULL || sid_base_out == NULL ||
        presigs_out == NULL || num_presigs_out == NULL) {
        return -1;
    }

    *presigs_out = NULL;
    *num_presigs_out = 0U;
    memset(key, 0, sizeof(*key));

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return -1;
    }

    if (bio_read_exact(fp, hdr, sizeof(hdr)) != 0 ||
        memcmp(hdr, SIEVE_BUNDLE_MAGIC, 4U) != 0) {
        goto cleanup;
    }

    ver = bio_load_le32(hdr + 4U);
    param_set = bio_load_le32(hdr + 8U);
    n_u32 = bio_load_le32(hdr + 12U);
    t_u32 = bio_load_le32(hdr + 16U);
    idx_u32 = bio_load_le32(hdr + 20U);
    count_u32 = bio_load_le32(hdr + 28U);

    if (ver != SIEVE_BUNDLE_VERSION ||
        param_set != (uint32_t)MLD_CONFIG_PARAMETER_SET || n_u32 == 0U ||
        n_u32 > SHAMIR_MAX_PARTIES || 2U * t_u32 + 1U > n_u32 ||
        idx_u32 >= n_u32 || hdr[24] == 0U) {
        goto cleanup;
    }

    key->n = (size_t)n_u32;
    key->t = (size_t)t_u32;
    key->party_idx = (size_t)idx_u32;
    key->party_id = hdr[24];
    key->point_mode =
        (hdr[25] == 1U) ? SHAMIR_POINTS_NTT : SHAMIR_POINTS_SEQ;

    if (bio_read_exact(fp, sid_base_out, SIEVE_SID_BYTES) != 0 ||
        bio_read_exact(fp, key->parties, key->n) != 0 ||
        bio_read_exact(fp, key->pk, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0 ||
        bio_read_exact(fp, key->tr, MLDSA_TRBYTES) != 0 ||
        bio_read_exact(fp, packed_t0, sizeof(packed_t0)) != 0 ||
        bio_read_exact(fp, s1_buf, sizeof(s1_buf)) != 0 ||
        bio_read_exact(fp, s2_buf, sizeof(s2_buf)) != 0) {
        goto cleanup;
    }

    if (key->parties[key->party_idx] != key->party_id ||
        unpack_fq_23(key->s1_share, s1_buf, SIEVE_Z) != 0 ||
        unpack_fq_23(key->s2_share, s2_buf, SIEVE_W) != 0) {
        goto cleanup;
    }

    if (shamir_parity_init_ex(&key->parity_t, key->parties, key->n, key->t,
                              key->point_mode) != 0 ||
        shamir_parity_init_ex(&key->parity_2t, key->parties, key->n,
                              2U * key->t, key->point_mode) != 0) {
        goto cleanup;
    }

    mld_polyvec_matrix_expand(&key->mat, key->pk);
    for (k = 0U; k < MLDSA_K; k++) {
        mld_unpack_pk_t1(&key->t1_shifted_hat.vec[k], key->pk, k);
        mld_poly_shiftl(&key->t1_shifted_hat.vec[k]);
        mld_poly_ntt(&key->t1_shifted_hat.vec[k]);
    }
    mld_unpack_sk_t0hat(&key->t0hat, packed_t0);
    if (packed_t0_out != NULL) {
        memcpy(packed_t0_out, packed_t0, MLDSA_SK_T0_BYTES);
    }

    for (l = 0U; l < MLDSA_L; l++) {
        for (j = 0U; j < MLDSA_N; j++) {
            key->s1hat_share.vec[l].coeffs[j] =
                (int32_t)key->s1_share[(size_t)l * MLDSA_N + j];
        }
    }
    mld_polyvecl_ntt(&key->s1hat_share);

    if (count_u32 > 0U) {
        bundles = (sieve_presig_bundle_t *)calloc((size_t)count_u32,
                                                  sizeof(*bundles));
        g_buf = (uint8_t *)malloc(SIEVE_G_PACKED_BYTES);
        h_buf = (uint8_t *)malloc(SIEVE_H_PACKED_BYTES);
        if (bundles == NULL || g_buf == NULL || h_buf == NULL) {
            goto cleanup;
        }
    }

    for (p = 0U; p < (size_t)count_u32; p++) {
        uint8_t meta[4];
        uint32_t raw_meta;
        uint32_t dw1;
        int has_b5;
        sieve_presig_bundle_t *b = &bundles[p];

        if (bio_read_exact(fp, meta, sizeof(meta)) != 0) {
            goto cleanup;
        }
        raw_meta = bio_load_le32(meta);
        has_b5 = ((raw_meta & 0x80000000U) != 0U) ? 1 : 0;
        dw1 = raw_meta & 0x7FFFFFFFU;
        if (dw1 != key->t && dw1 != 2U * key->t) {
            goto cleanup;
        }
        b->consumed = 0;
        b->has_b5 = has_b5;
        b->d_w1 = (size_t)dw1;

        if (bio_read_exact(fp, z_buf, sizeof(z_buf)) != 0 ||
            unpack_fq_23(b->y_share, z_buf, SIEVE_Z) != 0 ||
            bio_read_exact(fp, w_buf, sizeof(w_buf)) != 0 ||
            unpack_fq_23(b->w1_share, w_buf, SIEVE_W) != 0 ||
            bio_read_exact(fp, sl_buf, sizeof(sl_buf)) != 0 ||
            unpack_fq_23(b->a_share, sl_buf, SIEVE_SLOTS) != 0 ||
            bio_read_exact(fp, g_buf, SIEVE_G_PACKED_BYTES) != 0 ||
            unpack_fq_23(b->G_share, g_buf,
                         (size_t)MLDSA_N * SIEVE_SLOTS) != 0 ||
            bio_read_exact(fp, sl_buf, sizeof(sl_buf)) != 0 ||
            unpack_fq_23(b->xi_share, sl_buf, SIEVE_SLOTS) != 0 ||
            bio_read_exact(fp, h_buf, SIEVE_H_PACKED_BYTES) != 0 ||
            unpack_fq_23(b->H_share, h_buf, SIEVE_GATE_TABLE_LEN) != 0 ||
            bio_read_exact(fp, z_buf, sizeof(z_buf)) != 0 ||
            unpack_fq_23(b->u_mask_share, z_buf, SIEVE_Z) != 0) {
            goto cleanup;
        }
        if (!has_b5) {
            if (bio_read_exact(fp, z_buf, sizeof(z_buf)) != 0 ||
                unpack_fq_23(b->zero_2t_share, z_buf, SIEVE_Z) != 0) {
                goto cleanup;
            }
        } else {
            uint8_t th_buf[3];
            if (bio_read_exact(fp, th_buf, sizeof(th_buf)) != 0 ||
                unpack_fq_23(&b->theta_share, th_buf, 1U) != 0 ||
                bio_read_exact(fp, z_buf, sizeof(z_buf)) != 0 ||
                unpack_fq_23(b->theta_u_share, z_buf, SIEVE_Z) != 0) {
                sieve_wipe(th_buf, sizeof(th_buf));
                goto cleanup;
            }
            sieve_wipe(th_buf, sizeof(th_buf));
        }
    }

    *presigs_out = bundles;
    *num_presigs_out = (size_t)count_u32;
    bundles = NULL;
    rc = 0;

cleanup:
    sieve_wipe(packed_t0, sizeof(packed_t0));
    sieve_wipe(s1_buf, sizeof(s1_buf));
    sieve_wipe(s2_buf, sizeof(s2_buf));
    sieve_wipe(z_buf, sizeof(z_buf));
    sieve_wipe(w_buf, sizeof(w_buf));
    sieve_wipe(sl_buf, sizeof(sl_buf));
    if (h_buf != NULL) {
        sieve_wipe(h_buf, SIEVE_H_PACKED_BYTES);
        free(h_buf);
    }
    if (g_buf != NULL) {
        sieve_wipe(g_buf, SIEVE_G_PACKED_BYTES);
        free(g_buf);
    }
    sieve_presig_bundles_free(bundles, (size_t)count_u32);
    if (fp != NULL) {
        fclose(fp);
    }
    if (rc != 0) {
        sieve_party_key_free(key);
    }
    return rc;
}

static inline int sieve_bundle_load_file(
    const char *path, sieve_party_key_t *key,
    uint8_t sid_base_out[SIEVE_SID_BYTES],
    sieve_presig_bundle_t **presigs_out, size_t *num_presigs_out)
{
    return sieve_bundle_load_file_ex(path, key, NULL, sid_base_out,
                                     presigs_out, num_presigs_out);
}

/* Bind a bundle to exactly one journal path. Creating the sidecar is a
 * deliberate first-use action; an interrupted creation fails closed. */
static inline int bio_bundle_binding(const char *path, const char *journal,
                                     const uint8_t tr[MLDSA_TRBYTES],
                                     uint8_t digest[32], int first_use,
                                     int *created)
{
    char sidecar[4096];
    uint8_t buf[4096], stored[96];
    mld_shake256ctx ctx;
    FILE *fp;
    size_t n;
    int fd;
    *created = 0;
    if (snprintf(sidecar, sizeof(sidecar), "%s.journal-binding", path) >=
        (int)sizeof(sidecar))
        return -1;
    fp = fopen(path, "rb");
    if (fp == NULL)
        return -1;
    mld_shake256_init(&ctx);
    while ((n = fread(buf, 1, sizeof(buf), fp)) != 0)
        mld_shake256_absorb(&ctx, buf, n);
    if (ferror(fp)) {
        fclose(fp);
        mld_shake256_release(&ctx);
        return -1;
    }
    if (fclose(fp) != 0) {
        mld_shake256_release(&ctx);
        return -1;
    }
    mld_shake256_finalize(&ctx);
    mld_shake256_squeeze(digest, 32, &ctx);
    mld_shake256_release(&ctx);
    memcpy(stored, tr, 64);
    memcpy(stored + 64, digest, 32);
    fd = open(sidecar, O_RDONLY | O_NOFOLLOW);
    if (fd < 0 && errno == ENOENT && first_use) {
        if (access(journal, F_OK) == 0 || errno != ENOENT)
            return -1;
        fd = open(sidecar, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0)
            return -1;
        fp = fdopen(fd, "wb");
        if (fp == NULL) {
            close(fd);
            return -1;
        }
        if (bio_write_exact(fp, stored, sizeof(stored)) != 0 ||
            bio_write_exact(fp, journal, strlen(journal) + 1) != 0) {
            fclose(fp);
            return -1;
        }
        if (bio_secret_close(fp) != 0)
            return -1;
        {
            char *slash = strrchr(sidecar, '/');
            int dirfd;
            if (slash == NULL)
                dirfd = open(".", O_RDONLY | O_DIRECTORY);
            else if (slash == sidecar)
                dirfd = open("/", O_RDONLY | O_DIRECTORY);
            else {
                *slash = '\0';
                dirfd = open(sidecar, O_RDONLY | O_DIRECTORY);
            }
            if (dirfd < 0)
                return -1;
            if (fsync(dirfd) != 0) {
                close(dirfd);
                return -1;
            }
            close(dirfd);
        }
        *created = 1;
        return 0;
    }
    if (fd < 0)
        return -1;
    fp = fdopen(fd, "rb");
    if (fp == NULL) {
        close(fd);
        return -1;
    }
    n = strlen(journal) + 1;
    if (n > sizeof(buf) ||
        fread(buf, 1, sizeof(stored), fp) != sizeof(stored) ||
        memcmp(buf, stored, sizeof(stored)) != 0 ||
        fread(buf, 1, n, fp) != n || memcmp(buf, journal, n) != 0 ||
        fgetc(fp) != EOF || ferror(fp)) {
        fclose(fp);
        return -1;
    }
    return fclose(fp) == 0 ? 0 : -1;
}

/*
 * Load party key share and presignature pool from `path`, then open/replay
 * `journal_path` into `jrnl_out` and immediately mark every journaled ID
 * consumed (wiping its secret share material so abandoned reservations
 * stay burned). Fails closed (-1) if either the bundle file or the journal
 * is invalid or mismatched.
 */
static inline int sieve_bundle_load_file_journaled(
    const char *path, sieve_party_key_t *key,
    uint8_t packed_t0_out[MLDSA_SK_T0_BYTES],
    uint8_t sid_base_out[SIEVE_SID_BYTES],
    sieve_presig_bundle_t **presigs_out, size_t *num_presigs_out,
    sieve_journal_t *jrnl_out, const char *journal_path, int first_use)
{
    uint8_t digest[32];
    int created = 0;
    if (jrnl_out == NULL || journal_path == NULL) {
        return -1;
    }
    if (sieve_bundle_load_file_ex(path, key, packed_t0_out, sid_base_out,
                                  presigs_out, num_presigs_out) != 0) {
        return -1;
    }
    if (bio_bundle_binding(path, journal_path, key->tr, digest, first_use,
                           &created) != 0 ||
        sieve_journal_open_bound(
            jrnl_out, journal_path, (uint16_t)MLD_CONFIG_PARAMETER_SET,
            key->party_id, sid_base_out, key->tr, digest, created) != 0) {
        sieve_presig_bundles_free(*presigs_out, *num_presigs_out);
        *presigs_out = NULL;
        *num_presigs_out = 0U;
        if (packed_t0_out != NULL) {
            sieve_wipe(packed_t0_out, MLDSA_SK_T0_BYTES);
        }
        sieve_wipe(sid_base_out, SIEVE_SID_BYTES);
        sieve_party_key_free(key);
        return -1;
    }
    sieve_journal_apply_bundles(jrnl_out, *presigs_out, *num_presigs_out);
    return 0;
}

#endif /* SIEVE_BUNDLE_IO_H */
