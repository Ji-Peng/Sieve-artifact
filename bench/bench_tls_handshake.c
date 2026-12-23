/*
 * Local microbenchmark measuring single-connection mutual TLS 1.3
 * handshake CPU time per side and wire bytes in both directions for
 * post-quantum (X25519MLKEM768 + ML-DSA-65) and classical (X25519 +
 * P-256) configurations built against the same OpenSSL 3.5 library.
 */

#define _POSIX_C_SOURCE 200809L

#include <openssl/bio.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/opensslv.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH_BIO_BUF_BYTES 65536U

static uint64_t thread_cpu_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va < vb) ? -1 : (va > vb) ? 1 : 0;
}

static double quantile_ms(const uint64_t *sorted, size_t n, double q)
{
    double pos;
    size_t lo, hi;
    double frac;

    if (n == 0U) {
        return 0.0;
    }
    pos = q * (double)(n - 1U);
    lo = (size_t)pos;
    hi = (lo + 1U < n) ? (lo + 1U) : lo;
    frac = pos - (double)lo;
    return ((double)sorted[lo] * (1.0 - frac) +
            (double)sorted[hi] * frac) /
           1e6;
}

static double mean_ms(const uint64_t *vals, size_t n)
{
    double sum = 0.0;
    size_t i;
    for (i = 0U; i < n; i++) {
        sum += (double)vals[i];
    }
    return (n > 0U) ? (sum / (double)n / 1e6) : 0.0;
}

static int add_ext(X509 *cert, X509 *issuer, int nid, const char *val)
{
    X509V3_CTX ctx;
    X509_EXTENSION *ext;

    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, (issuer != NULL) ? issuer : cert, cert, NULL,
                   NULL, 0);
    ext = X509V3_EXT_conf_nid(NULL, &ctx, nid, (char *)(uintptr_t)val);
    if (ext == NULL) {
        return -1;
    }
    if (X509_add_ext(cert, ext, -1) != 1) {
        X509_EXTENSION_free(ext);
        return -1;
    }
    X509_EXTENSION_free(ext);
    return 0;
}

static X509 *make_cert(EVP_PKEY *subj_key, const char *cn, const char *san,
                       EVP_PKEY *issuer_key, X509 *issuer_cert, int is_ca,
                       long serial)
{
    X509 *cert = X509_new();
    X509_NAME *name;
    const EVP_MD *md;

    if (cert == NULL) {
        return NULL;
    }
    if (X509_set_version(cert, 2L) != 1 ||
        ASN1_INTEGER_set(X509_get_serialNumber(cert), serial) != 1 ||
        X509_gmtime_adj(X509_getm_notBefore(cert), -60L) == NULL ||
        X509_gmtime_adj(X509_getm_notAfter(cert), 86400L) == NULL ||
        X509_set_pubkey(cert, subj_key) != 1) {
        X509_free(cert);
        return NULL;
    }
    name = X509_get_subject_name(cert);
    if (name == NULL || X509_NAME_add_entry_by_txt(
                            name, "CN", MBSTRING_ASC,
                            (const unsigned char *)cn, -1, -1, 0) != 1) {
        X509_free(cert);
        return NULL;
    }
    if (X509_set_issuer_name(cert, (issuer_cert != NULL)
                                       ? X509_get_subject_name(issuer_cert)
                                       : name) != 1) {
        X509_free(cert);
        return NULL;
    }
    if (add_ext(cert, issuer_cert, NID_basic_constraints,
                is_ca ? "critical,CA:TRUE" : "critical,CA:FALSE") != 0 ||
        add_ext(cert, issuer_cert, NID_key_usage,
                is_ca ? "critical,keyCertSign,cRLSign"
                      : "critical,digitalSignature") != 0) {
        X509_free(cert);
        return NULL;
    }
    if (!is_ca && san != NULL &&
        add_ext(cert, issuer_cert, NID_subject_alt_name, san) != 0) {
        X509_free(cert);
        return NULL;
    }
    md = EVP_PKEY_is_a(issuer_key, "ML-DSA-65") ? NULL : EVP_sha256();
    if (X509_sign(cert, issuer_key, md) == 0) {
        X509_free(cert);
        return NULL;
    }
    return cert;
}

static EVP_PKEY *gen_key(int use_mldsa)
{
    if (use_mldsa) {
        return EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-65");
    }
    return EVP_PKEY_Q_keygen(NULL, NULL, "EC", "P-256");
}

typedef struct {
    const char *label;
    int use_mldsa_cert;
    const char *groups;
    const char *sigalgs;
} bench_profile_t;

typedef struct {
    double cli_med_ms;
    double cli_mean_ms;
    double cli_p95_ms;
    double srv_med_ms;
    double srv_mean_ms;
    double srv_p95_ms;
    double tot_med_ms;
    uint64_t c2s_bytes;
    uint64_t s2c_bytes;
    char neg_group[64];
    char cli_peer_sig[64];
    char srv_peer_sig[64];
    char cipher[64];
} bench_result_t;

static int run_profile(const bench_profile_t *prof, size_t warmup,
                       size_t iters, bench_result_t *out)
{
    EVP_PKEY *ca_key = NULL;
    EVP_PKEY *srv_key = NULL;
    EVP_PKEY *cli_key = NULL;
    X509 *ca_cert = NULL;
    X509 *srv_cert = NULL;
    X509 *cli_cert = NULL;
    SSL_CTX *sctx = NULL;
    SSL_CTX *cctx = NULL;
    uint64_t *cli_ns = NULL;
    uint64_t *srv_ns = NULL;
    uint64_t *tot_ns = NULL;
    size_t i;
    int rc = -1;

    memset(out, 0, sizeof(*out));
    ca_key = gen_key(prof->use_mldsa_cert);
    srv_key = gen_key(prof->use_mldsa_cert);
    cli_key = gen_key(prof->use_mldsa_cert);
    if (ca_key == NULL || srv_key == NULL || cli_key == NULL) {
        goto cleanup;
    }
    ca_cert =
        make_cert(ca_key, "sieve-bench-ca", NULL, ca_key, NULL, 1, 1L);
    srv_cert = make_cert(srv_key, "party-2", "DNS:party-2", ca_key,
                         ca_cert, 0, 2L);
    cli_cert = make_cert(cli_key, "party-1", "DNS:party-1", ca_key,
                         ca_cert, 0, 3L);
    if (ca_cert == NULL || srv_cert == NULL || cli_cert == NULL) {
        goto cleanup;
    }

    sctx = SSL_CTX_new(TLS_server_method());
    cctx = SSL_CTX_new(TLS_client_method());
    if (sctx == NULL || cctx == NULL) {
        goto cleanup;
    }
    if (SSL_CTX_set_min_proto_version(sctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(sctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_min_proto_version(cctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(cctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_num_tickets(sctx, 0U) != 1) {
        goto cleanup;
    }
    if (prof->groups != NULL) {
        if (SSL_CTX_set1_groups_list(sctx, prof->groups) != 1 ||
            SSL_CTX_set1_groups_list(cctx, prof->groups) != 1) {
            goto cleanup;
        }
    }
    if (prof->sigalgs != NULL) {
        if (SSL_CTX_set1_sigalgs_list(sctx, prof->sigalgs) != 1 ||
            SSL_CTX_set1_sigalgs_list(cctx, prof->sigalgs) != 1 ||
            SSL_CTX_set1_client_sigalgs_list(sctx, prof->sigalgs) != 1 ||
            SSL_CTX_set1_client_sigalgs_list(cctx, prof->sigalgs) != 1) {
            goto cleanup;
        }
    }
    if (SSL_CTX_use_certificate(sctx, srv_cert) != 1 ||
        SSL_CTX_use_PrivateKey(sctx, srv_key) != 1 ||
        SSL_CTX_use_certificate(cctx, cli_cert) != 1 ||
        SSL_CTX_use_PrivateKey(cctx, cli_key) != 1 ||
        X509_STORE_add_cert(SSL_CTX_get_cert_store(sctx), ca_cert) != 1 ||
        X509_STORE_add_cert(SSL_CTX_get_cert_store(cctx), ca_cert) != 1) {
        goto cleanup;
    }
    SSL_CTX_set_verify(
        sctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, NULL);
    SSL_CTX_set_verify(cctx, SSL_VERIFY_PEER, NULL);

    cli_ns = (uint64_t *)calloc(iters, sizeof(*cli_ns));
    srv_ns = (uint64_t *)calloc(iters, sizeof(*srv_ns));
    tot_ns = (uint64_t *)calloc(iters, sizeof(*tot_ns));
    if (cli_ns == NULL || srv_ns == NULL || tot_ns == NULL) {
        goto cleanup;
    }

    for (i = 0U; i < warmup + iters; i++) {
        SSL *cssl = SSL_new(cctx);
        SSL *sssl = SSL_new(sctx);
        BIO *cbio = NULL;
        BIO *sbio = NULL;
        int c_done = 0;
        int s_done = 0;
        uint64_t c_cpu = 0ULL;
        uint64_t s_cpu = 0ULL;

        if (cssl == NULL || sssl == NULL ||
            BIO_new_bio_pair(&cbio, BENCH_BIO_BUF_BYTES, &sbio,
                             BENCH_BIO_BUF_BYTES) != 1) {
            SSL_free(cssl);
            SSL_free(sssl);
            BIO_free(cbio);
            BIO_free(sbio);
            goto cleanup;
        }
        SSL_set_bio(cssl, cbio, cbio);
        SSL_set_bio(sssl, sbio, sbio);

        while (!c_done || !s_done) {
            int progress = 0;
            if (!c_done) {
                uint64_t t0 = thread_cpu_ns();
                int r = SSL_connect(cssl);
                c_cpu += thread_cpu_ns() - t0;
                if (r == 1) {
                    c_done = 1;
                    progress = 1;
                } else {
                    int err = SSL_get_error(cssl, r);
                    if (err == SSL_ERROR_WANT_READ ||
                        err == SSL_ERROR_WANT_WRITE) {
                        progress = 1;
                    } else {
                        SSL_free(cssl);
                        SSL_free(sssl);
                        goto cleanup;
                    }
                }
            }
            if (!s_done) {
                uint64_t t0 = thread_cpu_ns();
                int r = SSL_accept(sssl);
                s_cpu += thread_cpu_ns() - t0;
                if (r == 1) {
                    s_done = 1;
                    progress = 1;
                } else {
                    int err = SSL_get_error(sssl, r);
                    if (err == SSL_ERROR_WANT_READ ||
                        err == SSL_ERROR_WANT_WRITE) {
                        progress = 1;
                    } else {
                        SSL_free(cssl);
                        SSL_free(sssl);
                        goto cleanup;
                    }
                }
            }
            if (!progress) {
                SSL_free(cssl);
                SSL_free(sssl);
                goto cleanup;
            }
        }

        if (SSL_get_verify_result(cssl) != X509_V_OK ||
            SSL_get_verify_result(sssl) != X509_V_OK ||
            BIO_ctrl_pending(cbio) != 0U || BIO_ctrl_pending(sbio) != 0U) {
            SSL_free(cssl);
            SSL_free(sssl);
            goto cleanup;
        }

        if (i == warmup) {
            long gid = SSL_get_negotiated_group(cssl);
            const char *gname =
                (gid > 0L) ? SSL_group_to_name(cssl, (int)gid) : "unknown";
            const char *csig = NULL;
            const char *ssig = NULL;
            const char *cname = SSL_get_cipher_name(cssl);
            (void)SSL_get0_peer_signature_name(cssl, &csig);
            (void)SSL_get0_peer_signature_name(sssl, &ssig);
            snprintf(out->neg_group, sizeof(out->neg_group), "%s",
                     (gname != NULL) ? gname : "unknown");
            snprintf(out->cli_peer_sig, sizeof(out->cli_peer_sig), "%s",
                     (csig != NULL) ? csig : "unknown");
            snprintf(out->srv_peer_sig, sizeof(out->srv_peer_sig), "%s",
                     (ssig != NULL) ? ssig : "unknown");
            snprintf(out->cipher, sizeof(out->cipher), "%s",
                     (cname != NULL) ? cname : "unknown");
            out->c2s_bytes = BIO_number_written(cbio);
            out->s2c_bytes = BIO_number_written(sbio);
        }
        if (i >= warmup) {
            size_t idx = i - warmup;
            cli_ns[idx] = c_cpu;
            srv_ns[idx] = s_cpu;
            tot_ns[idx] = c_cpu + s_cpu;
        }

        SSL_free(cssl);
        SSL_free(sssl);
    }

    qsort(cli_ns, iters, sizeof(*cli_ns), cmp_u64);
    qsort(srv_ns, iters, sizeof(*srv_ns), cmp_u64);
    qsort(tot_ns, iters, sizeof(*tot_ns), cmp_u64);

    out->cli_med_ms = quantile_ms(cli_ns, iters, 0.50);
    out->cli_p95_ms = quantile_ms(cli_ns, iters, 0.95);
    out->cli_mean_ms = mean_ms(cli_ns, iters);
    out->srv_med_ms = quantile_ms(srv_ns, iters, 0.50);
    out->srv_p95_ms = quantile_ms(srv_ns, iters, 0.95);
    out->srv_mean_ms = mean_ms(srv_ns, iters);
    out->tot_med_ms = quantile_ms(tot_ns, iters, 0.50);
    rc = 0;

cleanup:
    free(cli_ns);
    free(srv_ns);
    free(tot_ns);
    SSL_CTX_free(sctx);
    SSL_CTX_free(cctx);
    X509_free(ca_cert);
    X509_free(srv_cert);
    X509_free(cli_cert);
    EVP_PKEY_free(ca_key);
    EVP_PKEY_free(srv_key);
    EVP_PKEY_free(cli_key);
    return rc;
}

int main(int argc, char **argv)
{
    static const bench_profile_t profiles[] = {
        {"classical_x25519_p256", 0, "X25519:P-256:P-384:P-521", NULL},
        {"openssl35_default_p256", 0, NULL, NULL},
        {"pq_x25519mlkem768_mldsa65", 1, "X25519MLKEM768", "mldsa65"},
    };
    static const size_t mesh_ns[] = {3U, 31U, 127U};
    size_t iters = 500U;
    size_t warmup = 25U;
    int argi;
    size_t p;

    for (argi = 1; argi < argc; argi++) {
        if ((strcmp(argv[argi], "--iters") == 0 ||
             strcmp(argv[argi], "-n") == 0) &&
            argi + 1 < argc) {
            iters = (size_t)strtoull(argv[++argi], NULL, 10);
        } else if (strcmp(argv[argi], "--warmup") == 0 &&
                   argi + 1 < argc) {
            warmup = (size_t)strtoull(argv[++argi], NULL, 10);
        } else {
            fprintf(stderr, "Usage: %s [--iters <N>] [--warmup <W>]\n",
                    argv[0]);
            return 2;
        }
    }
    if (iters < 200U) {
        fprintf(stderr, "Error: --iters must be >= 200 (got %zu)\n",
                iters);
        return 2;
    }

    printf("OpenSSL: %s\n", OpenSSL_version(OPENSSL_VERSION));
    printf("Measured handshakes per profile: %zu (warmup: %zu)\n\n", iters,
           warmup);

    printf("%-26s %-16s %-16s %-10s %10s %10s %10s %10s %10s %10s\n",
           "profile", "group", "peer_sig(c/s)", "cipher", "cli_med_ms",
           "srv_med_ms", "tot_med_ms", "c2s_B", "s2c_B", "wire_B");

    for (p = 0U; p < sizeof(profiles) / sizeof(profiles[0]); p++) {
        bench_result_t res;
        char sigpair[132];
        size_t m;

        if (run_profile(&profiles[p], warmup, iters, &res) != 0) {
            fprintf(stderr, "Profile %s failed\n", profiles[p].label);
            ERR_print_errors_fp(stderr);
            return 1;
        }
        snprintf(sigpair, sizeof(sigpair), "%s/%s", res.cli_peer_sig,
                 res.srv_peer_sig);
        printf(
            "%-26s %-16s %-16s %-10s %10.3f %10.3f %10.3f %10llu %10llu "
            "%10llu\n",
            profiles[p].label, res.neg_group, sigpair, res.cipher,
            res.cli_med_ms, res.srv_med_ms, res.tot_med_ms,
            (unsigned long long)res.c2s_bytes,
            (unsigned long long)res.s2c_bytes,
            (unsigned long long)(res.c2s_bytes + res.s2c_bytes));
        printf(
            "  detail: cli mean=%.3f p95=%.3f ms | srv mean=%.3f p95=%.3f "
            "ms\n",
            res.cli_mean_ms, res.cli_p95_ms, res.srv_mean_ms,
            res.srv_p95_ms);
        for (m = 0U; m < sizeof(mesh_ns) / sizeof(mesh_ns[0]); m++) {
            size_t n = mesh_ns[m];
            double peers = (double)(n - 1U);
            double cpu_mid_ms =
                0.5 * peers * (res.cli_med_ms + res.srv_med_ms);
            double cpu_cli_ms = peers * res.cli_med_ms;
            double cpu_srv_ms = peers * res.srv_med_ms;
            double wire_kb =
                peers * (double)(res.c2s_bytes + res.s2c_bytes) / 1024.0;
            printf(
                "  mesh n=%3zu (%3zu peers/party): party_cpu_avg=%.2f ms "
                "(all-cli=%.2f, all-srv=%.2f ms), party_wire=%.1f KiB\n",
                n, n - 1U, cpu_mid_ms, cpu_cli_ms, cpu_srv_ms, wire_kb);
        }
    }
    return 0;
}
