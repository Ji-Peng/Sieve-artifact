/*
 * Trusted-dealer CLI utility for Sieve threshold ML-DSA.
 *
 * Generates threshold key shares and a pool of one-time presignature
 * bundles for `n` parties, writing `pk.bin` and `party_<id>.bin` into an
 * output directory.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bundle_io.h"
#include "mpc/mpc.h"
#include "net/net.h"
#include "protocol/protocol.h"
#include "sieve_wipe.h"

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -n <parties> [-t <threshold>] [-K <presigs>] "
            "[--out-dir <dir>] [--config <peers.conf>] [--d-w1 <deg>] "
#if defined(SIEVE_BENCH_SWITCHES)
            "[--seed <u64>] "
#endif
            "[--param <44|65|87>] [-q]\n",
            prog);
}

static int fill_os_random(uint8_t *buf, size_t len)
{
    return mpc_os_random(buf, len);
}

static void derive_seeded_bytes(uint8_t *out, size_t out_len,
                                uint64_t seed, uint8_t domain)
{
    uint8_t in[13];
    size_t i;
    for (i = 0U; i < 8U; i++) {
        in[i] = (uint8_t)((seed >> (8U * i)) & 0xFFU);
    }
    in[8] = domain;
    in[9] = (uint8_t)(MLD_CONFIG_PARAMETER_SET & 0xFF);
    in[10] = 'D';
    in[11] = 'L';
    in[12] = 'R';
    mld_shake256(out, out_len, in, sizeof(in));
}

int main(int argc, char **argv)
{
    size_t n = 0U;
    int have_t = 0;
    size_t t = 0U;
    int have_dw1 = 0;
    size_t d_w1 = 0U;
    uint32_t num_presigs = 16U;
    const char *out_dir = ".";
    const char *cfg_path = NULL;
    int have_seed = 0;
    uint64_t seed_val = 0ULL;
    int quiet = 0;

    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid_base[SIEVE_SID_BYTES];

    sieve_dealer_t *dealer = NULL;
    sieve_party_key_t *keys = NULL;
    sieve_presig_bundle_t *bundles = NULL;
    FILE **party_fps = NULL;
    char path_buf[1024];
    size_t i;
    uint32_t p;
    int argi;
    int exit_code = 1;

    for (argi = 1; argi < argc; argi++) {
        const char *a = argv[argi];
        if (strcmp(a, "-n") == 0 && argi + 1 < argc) {
            n = (size_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "-t") == 0 && argi + 1 < argc) {
            t = (size_t)strtoul(argv[++argi], NULL, 10);
            have_t = 1;
        } else if ((strcmp(a, "-K") == 0 || strcmp(a, "--presigs") == 0) &&
                   argi + 1 < argc) {
            num_presigs = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--out-dir") == 0 && argi + 1 < argc) {
            out_dir = argv[++argi];
        } else if (strcmp(a, "--config") == 0 && argi + 1 < argc) {
            cfg_path = argv[++argi];
        } else if (strcmp(a, "--d-w1") == 0 && argi + 1 < argc) {
            d_w1 = (size_t)strtoul(argv[++argi], NULL, 10);
            have_dw1 = 1;
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--seed") == 0 && argi + 1 < argc) {
            seed_val = (uint64_t)strtoull(argv[++argi], NULL, 0);
            have_seed = 1;
#endif
        } else if (strcmp(a, "--param") == 0 && argi + 1 < argc) {
            unsigned long param = strtoul(argv[++argi], NULL, 10);
            if (param != (unsigned long)MLD_CONFIG_PARAMETER_SET) {
                fprintf(stderr,
                        "sieve_dealer: binary built for ML-DSA-%d, got "
                        "--param %lu\n",
                        MLD_CONFIG_PARAMETER_SET, param);
                return 1;
            }
        } else if (strcmp(a, "-q") == 0 || strcmp(a, "--quiet") == 0) {
            quiet = 1;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (cfg_path != NULL) {
        net_config_t cfg;
        if (net_config_load(&cfg, cfg_path) != 0) {
            fprintf(stderr, "sieve_dealer: failed to load config %s\n",
                    cfg_path);
            return 1;
        }
        if (n != 0U && n != cfg.n) {
            fprintf(stderr,
                    "sieve_dealer: -n %zu mismatches config party count "
                    "%zu\n",
                    n, cfg.n);
            return 1;
        }
        n = cfg.n;
        for (i = 0U; i < n; i++) {
            parties[i] = cfg.peers[i].party_id;
        }
    } else {
        if (n == 0U || n > SHAMIR_MAX_PARTIES) {
            usage(argv[0]);
            return 1;
        }
        for (i = 0U; i < n; i++) {
            parties[i] = (uint8_t)(i + 1U);
        }
    }

    if (!have_t) {
        t = (n - 1U) / 2U;
    }
    if (2U * t + 1U > n) {
        fprintf(stderr, "sieve_dealer: invalid threshold 2*t + 1 > n\n");
        return 1;
    }
    if (!have_dw1) {
        d_w1 = t;
    }
    if (d_w1 != t && d_w1 != 2U * t) {
        fprintf(stderr, "sieve_dealer: --d-w1 must be t or 2*t\n");
        return 1;
    }

    if (have_seed) {
        derive_seeded_bytes(key_seed, sizeof(key_seed), seed_val, 1U);
        derive_seeded_bytes(share_seed, sizeof(share_seed), seed_val, 2U);
        derive_seeded_bytes(sid_base, sizeof(sid_base), seed_val, 3U);
    } else {
        if (fill_os_random(key_seed, sizeof(key_seed)) != 0 ||
            fill_os_random(share_seed, sizeof(share_seed)) != 0 ||
            fill_os_random(sid_base, sizeof(sid_base)) != 0) {
            fprintf(stderr,
                    "sieve_dealer: failed to read OS randomness\n");
            return 1;
        }
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);

    dealer = (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    keys = (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    bundles = (sieve_presig_bundle_t *)calloc(n, sizeof(*bundles));
    party_fps = (FILE **)calloc(n, sizeof(FILE *));
    if (dealer == NULL || keys == NULL || bundles == NULL ||
        party_fps == NULL) {
        fprintf(stderr, "sieve_dealer: out of memory\n");
        goto cleanup;
    }
    memset(keys, 0, n * sizeof(*keys));

    if (sieve_dealer_keygen(dealer, keys, parties, n, t, key_seed,
                            share_seed) != 0) {
        fprintf(stderr, "sieve_dealer: keygen failed\n");
        goto cleanup;
    }

    /* Write public key file pk.bin. */
    if ((size_t)snprintf(path_buf, sizeof(path_buf), "%s/pk.bin",
                         out_dir) >= sizeof(path_buf)) {
        fprintf(stderr, "sieve_dealer: output path too long\n");
        goto cleanup;
    }
    {
        FILE *pk_fp = fopen(path_buf, "wb");
        if (pk_fp == NULL ||
            bio_write_exact(pk_fp, dealer->pk,
                            MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
            if (pk_fp != NULL) {
                fclose(pk_fp);
            }
            fprintf(stderr, "sieve_dealer: failed writing %s\n", path_buf);
            goto cleanup;
        }
        fclose(pk_fp);
    }

    /* Open per-party bundle files and write headers + key shares. */
    for (i = 0U; i < n; i++) {
        if ((size_t)snprintf(path_buf, sizeof(path_buf), "%s/party_%u.bin",
                             out_dir, (unsigned int)parties[i]) >=
            sizeof(path_buf)) {
            fprintf(stderr, "sieve_dealer: output path too long\n");
            goto cleanup;
        }
        party_fps[i] = bio_secret_create(path_buf);
        if (party_fps[i] == NULL ||
            sieve_bundle_write_header(party_fps[i], &keys[i],
                                      dealer->sk + MLDSA_SK_T0_OFFSET,
                                      sid_base, num_presigs) != 0) {
            fprintf(stderr, "sieve_dealer: failed writing %s\n", path_buf);
            goto cleanup;
        }
    }

    /* Stream presignature generation directly to each party's bundle file.
     */
    for (p = 0U; p < num_presigs; p++) {
        if (sieve_dealer_presign(dealer, bundles, d_w1, NULL) != 0) {
            fprintf(stderr, "sieve_dealer: presign %" PRIu32 " failed\n",
                    p);
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            if (sieve_bundle_write_presig(party_fps[i], &bundles[i]) !=
                0) {
                fprintf(stderr,
                        "sieve_dealer: failed writing presig %" PRIu32
                        " for party %u\n",
                        p, (unsigned int)parties[i]);
                goto cleanup;
            }
        }
    }

    for (i = 0U; i < n; i++) {
        if (bio_secret_close(party_fps[i]) != 0) {
            party_fps[i] = NULL;
            fprintf(stderr, "sieve_dealer: fclose failed\n");
            goto cleanup;
        }
        party_fps[i] = NULL;
    }

    if (!quiet) {
        printf(
            "sieve_dealer_%d: wrote pk.bin and %zu party bundles "
            "(t=%zu, presigs=%" PRIu32 ", discards=%" PRIu64 ")\n",
            MLD_CONFIG_PARAMETER_SET, n, t, num_presigs,
            dealer->total_discards);
    }
    exit_code = 0;

cleanup:
    sieve_wipe(key_seed, sizeof(key_seed));
    sieve_wipe(share_seed, sizeof(share_seed));
    if (party_fps != NULL) {
        for (i = 0U; i < n; i++) {
            if (party_fps[i] != NULL) {
                fclose(party_fps[i]);
            }
        }
        free(party_fps);
    }
    if (keys != NULL) {
        for (i = 0U; i < n; i++) {
            sieve_party_key_free(&keys[i]);
        }
        free(keys);
    }
    if (dealer != NULL) {
        sieve_dealer_free(dealer);
        free(dealer);
    }
    sieve_presig_bundles_free(bundles, n);
    return exit_code;
}
