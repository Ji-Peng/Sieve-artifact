/*
 * Non-blocking full-mesh TCP (and optional TLS 1.3) round-oriented
 * networking layer for threshold ML-DSA signing.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
/* ppoll (nanosecond poll timeout). */
#    define _GNU_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "net/net.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "net/notice.h"

#ifdef SIEVE_ENABLE_TLS
#    include <openssl/err.h>
#    include <openssl/evp.h>
#    include <openssl/opensslv.h>
#    include <openssl/pem.h>
#    include <openssl/ssl.h>
#    include <openssl/x509.h>
#    include <openssl/x509v3.h>
#    if OPENSSL_VERSION_NUMBER < 0x30500000L
#        error "SIEVE_ENABLE_TLS requires OpenSSL >= 3.5.0"
#    endif
#    define NET_TLS_PQ_GROUP "X25519MLKEM768"
#    define NET_TLS_PQ_SIGALG "mldsa65"
#    define NET_TLS_PQ_KEYALG "ML-DSA-65"
#endif

#define NET_HELLO_BYTES 8U
#define NET_PROTO_VER 1U
#define NET_FRAME_VER 1U
#define NET_FLAG_NODELAY 0x80U
#define NET_FLAG_TSTAMP 0x40U
/* The stamp is the egress queueing delay (departure minus hand-off time)
 * rather than an absolute departure time. */
#define NET_FLAG_RELSTAMP 0x20U
#define NET_FLAG_MASK \
    (NET_FLAG_NODELAY | NET_FLAG_TSTAMP | NET_FLAG_RELSTAMP)
#define NET_TSTAMP_BYTES 8U
#define NET_SOCK_BUF_BYTES (1024 * 1024)
#define NET_INITIAL_BUF_CAP 16384U
#define NET_RETRY_INTERVAL_NS (10ULL * 1000000ULL)

struct net_rx_frame {
    struct net_rx_frame *next;
    net_round_tag_t tag;
    size_t payload_len;
    /* Delivery time; provisional until `committed` is set. */
    uint64_t ready_ns;
    /* NIC model: emulated arrival at the receiver's interface. */
    uint64_t arrive_ns;
    uint64_t seq;
    uint8_t src_id;
    uint8_t committed;
    uint8_t data[];
};

static void store_le16(uint8_t out[2], uint16_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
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

static uint16_t load_le16(const uint8_t in[2])
{
    return (uint16_t)((uint16_t)in[0] | ((uint16_t)in[1] << 8));
}

static uint32_t load_le32(const uint8_t in[4])
{
    return (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
}

static uint64_t load_le64(const uint8_t in[8])
{
    return (uint64_t)in[0] | ((uint64_t)in[1] << 8) |
           ((uint64_t)in[2] << 16) | ((uint64_t)in[3] << 24) |
           ((uint64_t)in[4] << 32) | ((uint64_t)in[5] << 40) |
           ((uint64_t)in[6] << 48) | ((uint64_t)in[7] << 56);
}

/*
 * Process-wide I/O counters of the transport (cheap increments; read with
 * net_io_stats_get). They count system calls, time spent blocked in
 * poll/nanosleep and bytes copied by the framing layer.
 */
static net_io_stats_t g_net_io;

void net_io_stats_get(net_io_stats_t *out)
{
    *out = g_net_io;
}

void net_io_stats_reset(void)
{
    memset(&g_net_io, 0, sizeof(g_net_io));
}

uint64_t net_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int net_tls_supported(void)
{
#ifdef SIEVE_ENABLE_TLS
    return 1;
#else
    return 0;
#endif
}

#ifdef SIEVE_ENABLE_TLS
static int tls_cert_spki_sha256_x509(X509 *cert, uint8_t out_sha256[32])
{
    unsigned char *der = NULL;
    int der_len;
    X509_PUBKEY *pubkey;

    if (cert == NULL || out_sha256 == NULL) {
        return -1;
    }
    pubkey = X509_get_X509_PUBKEY(cert);
    if (pubkey == NULL) {
        return -1;
    }
    der_len = i2d_X509_PUBKEY(pubkey, &der);
    if (der_len <= 0 || der == NULL) {
        return -1;
    }
    if (EVP_Digest(der, (size_t)der_len, out_sha256, NULL, EVP_sha256(),
                   NULL) != 1) {
        OPENSSL_free(der);
        return -1;
    }
    OPENSSL_free(der);
    return 0;
}
#endif

int net_tls_cert_spki_sha256(const char *cert_pem_path,
                             uint8_t out_sha256[32])
{
#ifdef SIEVE_ENABLE_TLS
    FILE *fp;
    X509 *cert;
    int rc;

    if (cert_pem_path == NULL || out_sha256 == NULL) {
        return -1;
    }
    fp = fopen(cert_pem_path, "r");
    if (fp == NULL) {
        return -1;
    }
    cert = PEM_read_X509(fp, NULL, NULL, NULL);
    fclose(fp);
    if (cert == NULL) {
        ERR_clear_error();
        return -1;
    }
    rc = tls_cert_spki_sha256_x509(cert, out_sha256);
    X509_free(cert);
    return rc;
#else
    (void)cert_pem_path;
    (void)out_sha256;
    return -1;
#endif
}

const char *net_tls_peer_group_name(const net_ctx_t *net, size_t peer_idx)
{
#ifdef SIEVE_ENABLE_TLS
    SSL *ssl;
    long gid;

    if (net == NULL || !net->tls_active || peer_idx >= net->n ||
        peer_idx == net->self_idx || net->peers[peer_idx].ssl == NULL) {
        return NULL;
    }
    ssl = (SSL *)net->peers[peer_idx].ssl;
    gid = SSL_get_negotiated_group(ssl);
    if (gid <= 0L) {
        return NULL;
    }
    return SSL_group_to_name(ssl, (int)gid);
#else
    (void)net;
    (void)peer_idx;
    return NULL;
#endif
}

const char *net_tls_peer_sigalg_name(const net_ctx_t *net, size_t peer_idx)
{
#ifdef SIEVE_ENABLE_TLS
    SSL *ssl;
    const char *name = NULL;

    if (net == NULL || !net->tls_active || peer_idx >= net->n ||
        peer_idx == net->self_idx || net->peers[peer_idx].ssl == NULL) {
        return NULL;
    }
    ssl = (SSL *)net->peers[peer_idx].ssl;
    if (SSL_get0_peer_signature_name(ssl, &name) != 1) {
        return NULL;
    }
    return name;
#else
    (void)net;
    (void)peer_idx;
    return NULL;
#endif
}

void net_options_default(net_options_t *opts)
{
    if (opts == NULL) {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->default_delay_ms = 0U;
    opts->bandwidth_bps = 0ULL;
    opts->jitter_us = 0U;
    opts->jitter_ppm = 0U;
    opts->jitter_seed = 0ULL;
    opts->sender_clock = 0;
    opts->connect_timeout_ms = NET_DEFAULT_CONNECT_TIMEOUT_MS;
    opts->io_timeout_ms = NET_DEFAULT_IO_TIMEOUT_MS;
    opts->enable_tls = 0;
}

int net_config_find_party(const net_config_t *cfg, uint8_t party_id)
{
    size_t i;
    if (cfg == NULL || party_id == 0U) {
        return -1;
    }
    for (i = 0U; i < cfg->n; i++) {
        if (cfg->peers[i].party_id == party_id) {
            return (int)i;
        }
    }
    return -1;
}

typedef struct {
    uint8_t src_id;
    uint8_t dst_id;
    uint32_t delay_us;
} pending_delay_rule_t;

int net_config_load(net_config_t *cfg, const char *path)
{
    FILE *fp;
    char line[1024];
    pending_delay_rule_t *rules = NULL;
    size_t num_rules = 0U;
    size_t cap_rules = 0U;
    size_t r;

    if (cfg == NULL || path == NULL) {
        return -1;
    }
    memset(cfg, 0, sizeof(*cfg));

    fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }

    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        char *p = line;
        char *hash;
        char tok1[64];
        char tok2[NET_HOST_MAX];
        char tok3[64];
        char tok4[64];
        char extra[16];
        int nscan;

        hash = strchr(p, '#');
        if (hash != NULL) {
            *hash = '\0';
        }
        while (*p != '\0' && isspace((unsigned char)*p)) {
            p++;
        }
        if (*p == '\0') {
            continue;
        }

        nscan = sscanf(p, "%63s %255s %63s %63s %15s", tok1, tok2, tok3,
                       tok4, extra);
        if (strcmp(tok1, "delay") == 0) {
            char *end1 = NULL;
            char *end2 = NULL;
            char *end3 = NULL;
            unsigned long src_ul;
            unsigned long dst_ul;
            double ms_d;

            if (nscan != 4) {
                free(rules);
                fclose(fp);
                return -1;
            }
            src_ul = strtoul(tok2, &end1, 10);
            dst_ul = strtoul(tok3, &end2, 10);
            ms_d = strtod(tok4, &end3);
            if (*end1 != '\0' || *end2 != '\0' || *end3 != '\0' ||
                src_ul == 0UL || src_ul > 255UL || dst_ul == 0UL ||
                dst_ul > 255UL || !(ms_d >= 0.0) || ms_d > 3600000.0) {
                free(rules);
                fclose(fp);
                return -1;
            }
            if (num_rules == cap_rules) {
                size_t new_cap =
                    (cap_rules == 0U) ? 16U : (cap_rules * 2U);
                pending_delay_rule_t *grown =
                    (pending_delay_rule_t *)realloc(
                        rules, new_cap * sizeof(*rules));
                if (grown == NULL) {
                    free(rules);
                    fclose(fp);
                    return -1;
                }
                rules = grown;
                cap_rules = new_cap;
            }
            rules[num_rules].src_id = (uint8_t)src_ul;
            rules[num_rules].dst_id = (uint8_t)dst_ul;
            rules[num_rules].delay_us = (uint32_t)llround(ms_d * 1000.0);
            num_rules++;
        } else {
            char *end_id = NULL;
            char *end_port = NULL;
            unsigned long id_ul;
            unsigned long port_ul;

            if (nscan != 3 || cfg->n >= NET_MAX_PEERS) {
                free(rules);
                fclose(fp);
                return -1;
            }
            id_ul = strtoul(tok1, &end_id, 10);
            port_ul = strtoul(tok3, &end_port, 10);
            if (*end_id != '\0' || *end_port != '\0' || id_ul == 0UL ||
                id_ul > 255UL || port_ul == 0UL || port_ul > 65535UL ||
                tok2[0] == '\0') {
                free(rules);
                fclose(fp);
                return -1;
            }
            if (net_config_find_party(cfg, (uint8_t)id_ul) >= 0) {
                free(rules);
                fclose(fp);
                return -1;
            }

            cfg->peers[cfg->n].party_id = (uint8_t)id_ul;
            memcpy(cfg->peers[cfg->n].host, tok2, strlen(tok2) + 1U);
            cfg->peers[cfg->n].port = (uint16_t)port_ul;
            cfg->n++;
        }
    }

    fclose(fp);

    if (cfg->n == 0U) {
        free(rules);
        return -1;
    }

    for (r = 0U; r < num_rules; r++) {
        int s_idx = net_config_find_party(cfg, rules[r].src_id);
        int d_idx = net_config_find_party(cfg, rules[r].dst_id);
        if (s_idx < 0 || d_idx < 0) {
            free(rules);
            return -1;
        }
        cfg->link_delay_us[s_idx][d_idx] = rules[r].delay_us;
        cfg->has_link_delay[s_idx][d_idx] = 1U;
    }

    free(rules);
    return 0;
}

/* Split a CSV line in place into at most `max_fields` trimmed fields. */
static size_t split_csv(char *line, char **fields, size_t max_fields)
{
    size_t nf = 0U;
    char *p = line;
    for (;;) {
        char *end;
        char *comma = strchr(p, ',');
        if (comma != NULL) {
            *comma = '\0';
        }
        while (*p != '\0' && isspace((unsigned char)*p)) {
            p++;
        }
        end = p + strlen(p);
        while (end > p && isspace((unsigned char)end[-1])) {
            *--end = '\0';
        }
        if (nf == max_fields) {
            return max_fields + 1U;
        }
        fields[nf++] = p;
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
    return nf;
}

int net_config_apply_wan_matrix(net_config_t *cfg, const char *path,
                                size_t *region_out)
{
    FILE *fp;
    char line[4096];
    char names[NET_WAN_MAX_REGIONS][64];
    double rtt_ms[NET_WAN_MAX_REGIONS][NET_WAN_MAX_REGIONS];
    size_t num_regions = 0U;
    size_t rows = 0U;
    int have_header = 0;
    size_t i, j;

    if (cfg == NULL || path == NULL || cfg->n == 0U) {
        return -1;
    }
    fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        char *fields[NET_WAN_MAX_REGIONS + 2U];
        char *hash = strchr(line, '#');
        char *p = line;
        size_t nf;

        if (hash != NULL) {
            *hash = '\0';
        }
        while (*p != '\0' && isspace((unsigned char)*p)) {
            p++;
        }
        if (*p == '\0') {
            continue;
        }
        nf = split_csv(p, fields, NET_WAN_MAX_REGIONS + 1U);
        if (nf < 2U || nf > NET_WAN_MAX_REGIONS + 1U) {
            fclose(fp);
            return -1;
        }
        if (!have_header) {
            if (strcmp(fields[0], "region") != 0) {
                fclose(fp);
                return -1;
            }
            num_regions = nf - 1U;
            for (i = 0U; i < num_regions; i++) {
                size_t len = strlen(fields[i + 1U]);
                if (len == 0U || len >= sizeof(names[i])) {
                    fclose(fp);
                    return -1;
                }
                memcpy(names[i], fields[i + 1U], len + 1U);
            }
            have_header = 1;
            continue;
        }
        if (rows >= num_regions || nf != num_regions + 1U ||
            strcmp(fields[0], names[rows]) != 0) {
            fclose(fp);
            return -1;
        }
        for (j = 0U; j < num_regions; j++) {
            char *end = NULL;
            double v = strtod(fields[j + 1U], &end);
            if (end == fields[j + 1U] || *end != '\0' || !(v >= 0.0) ||
                v > 7200000.0) {
                fclose(fp);
                return -1;
            }
            rtt_ms[rows][j] = v;
        }
        rows++;
    }
    fclose(fp);

    if (!have_header || rows != num_regions) {
        return -1;
    }
    for (i = 0U; i < num_regions; i++) {
        for (j = 0U; j < i; j++) {
            if (fabs(rtt_ms[i][j] - rtt_ms[j][i]) > 1e-9) {
                return -1;
            }
        }
    }

    for (i = 0U; i < cfg->n; i++) {
        size_t ri = (size_t)(cfg->peers[i].party_id - 1U) % num_regions;
        if (region_out != NULL) {
            region_out[i] = ri;
        }
        for (j = 0U; j < cfg->n; j++) {
            size_t rj =
                (size_t)(cfg->peers[j].party_id - 1U) % num_regions;
            if (i == j) {
                cfg->link_delay_us[i][j] = 0U;
                cfg->has_link_delay[i][j] = 0U;
                continue;
            }
            cfg->link_delay_us[i][j] =
                (uint32_t)llround(rtt_ms[ri][rj] * 500.0);
            cfg->has_link_delay[i][j] = 1U;
        }
    }
    return (int)num_regions;
}

int net_config_is_loopback(const net_config_t *cfg)
{
    size_t i;
    if (cfg == NULL) {
        return 0;
    }
    for (i = 0U; i < cfg->n; i++) {
        const char *h = cfg->peers[i].host;
        if (strncmp(h, "127.", 4U) != 0 && strcmp(h, "localhost") != 0 &&
            strcmp(h, "::1") != 0) {
            return 0;
        }
    }
    return 1;
}

static uint64_t splitmix64_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Uniform double in (0, 1). */
static double rng_open01(uint64_t *state)
{
    return ((double)(splitmix64_next(state) >> 11) + 0.5) *
           (1.0 / 9007199254740992.0);
}

uint64_t net_ser_ns(uint64_t wire_bytes, uint64_t bps)
{
    if (bps == 0ULL) {
        return 0ULL;
    }
    return (wire_bytes * 8ULL * 1000000000ULL + bps - 1ULL) / bps;
}

uint64_t net_nic_egress_ns(net_nic_queue_t *q, uint64_t t_ns,
                           uint64_t wire_bytes)
{
    uint64_t start;
    if (q->bandwidth_bps == 0ULL) {
        return t_ns;
    }
    start = (t_ns > q->busy_until_ns) ? t_ns : q->busy_until_ns;
    q->busy_until_ns = start + net_ser_ns(wire_bytes, q->bandwidth_bps);
    return q->busy_until_ns;
}

uint64_t net_nic_ingress_ns(net_nic_queue_t *q, uint64_t arrive_ns,
                            uint64_t wire_bytes)
{
    uint64_t done;
    if (q->bandwidth_bps == 0ULL) {
        return arrive_ns;
    }
    done = q->busy_until_ns + net_ser_ns(wire_bytes, q->bandwidth_bps);
    if (arrive_ns > done) {
        done = arrive_ns;
    }
    q->busy_until_ns = done;
    return done;
}

/*
 * Egress queue shared by all meshes of one party (one file mapped by every
 * process of that party). Only the busy-until time is shared; each mesh
 * keeps its own rate. A zero-filled file is an idle queue and an unlocked
 * lock.
 *
 * The ingress queue stays per mesh. A frame is served by the receiver's
 * ingress queue only when its process reads the socket, so a shared
 * ingress queue would serve frames in the order busy processes happen to
 * poll rather than in arrival order. For traffic that every sender splits
 * evenly over its peers (all rounds of preprocessing), the shared egress
 * queues already cap the aggregate rate into each party at the interface
 * rate.
 */
typedef struct {
    _Atomic uint32_t lock;
    uint32_t reserved;
    uint64_t egress_busy_ns;
    uint64_t reserved_ns;
} net_nic_shared_t;

static void nic_shared_lock(net_nic_shared_t *sh)
{
    uint32_t expect = 0U;
    while (!atomic_compare_exchange_weak_explicit(&sh->lock, &expect, 1U,
                                                  memory_order_acquire,
                                                  memory_order_relaxed)) {
        expect = 0U;
        (void)sched_yield();
    }
}

static void nic_shared_unlock(net_nic_shared_t *sh)
{
    atomic_store_explicit(&sh->lock, 0U, memory_order_release);
}

static net_nic_shared_t *nic_shared_map(const char *path)
{
    int fd;
    void *p;
    struct stat stbuf;

    fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) {
        return NULL;
    }
    if (fstat(fd, &stbuf) != 0) {
        close(fd);
        return NULL;
    }
    /* Growing a file zero-fills it; never shrink a file in use. */
    if ((size_t)stbuf.st_size < sizeof(net_nic_shared_t) &&
        ftruncate(fd, (off_t)sizeof(net_nic_shared_t)) != 0) {
        close(fd);
        return NULL;
    }
    p = mmap(NULL, sizeof(net_nic_shared_t), PROT_READ | PROT_WRITE,
             MAP_SHARED, fd, 0);
    close(fd);
    return (p == MAP_FAILED) ? NULL : (net_nic_shared_t *)p;
}

/* Egress departure through the private or the shared egress queue. */
static uint64_t nic_egress(net_ctx_t *net, uint64_t t_ns,
                           uint64_t wire_bytes)
{
    net_nic_shared_t *sh = (net_nic_shared_t *)net->nic_shared;
    uint64_t depart;

    if (sh == NULL || net->egress.bandwidth_bps == 0ULL) {
        return net_nic_egress_ns(&net->egress, t_ns, wire_bytes);
    }
    nic_shared_lock(sh);
    net->egress.busy_until_ns = sh->egress_busy_ns;
    depart = net_nic_egress_ns(&net->egress, t_ns, wire_bytes);
    sh->egress_busy_ns = net->egress.busy_until_ns;
    nic_shared_unlock(sh);
    return depart;
}

void net_link_state_init(net_link_state_t *st, uint64_t seed,
                         uint8_t src_id, uint8_t dst_id)
{
    uint64_t mix;
    if (st == NULL) {
        return;
    }
    st->busy_until_ns = 0ULL;
    st->last_ready_ns = 0ULL;
    mix = seed ^ (((uint64_t)src_id << 8) | (uint64_t)dst_id) *
                     0xD1B54A32D192ED03ULL;
    st->rng_state = splitmix64_next(&mix);
}

uint64_t net_link_deliver_ns(const net_link_model_t *m,
                             net_link_state_t *st, uint64_t t_send_ns,
                             uint64_t wire_bytes)
{
    uint64_t start;
    uint64_t done;
    uint64_t prop = m->delay_ns;
    uint64_t ready;

    start =
        (t_send_ns > st->busy_until_ns) ? t_send_ns : st->busy_until_ns;
    done = start;
    if (m->bandwidth_bps > 0ULL) {
        done +=
            (wire_bytes * 8ULL * 1000000000ULL + m->bandwidth_bps - 1ULL) /
            m->bandwidth_bps;
    }
    st->busy_until_ns = done;

    if (m->jitter_ns > 0ULL) {
        /* Box-Muller transform: one standard normal sample. */
        double u1 = rng_open01(&st->rng_state);
        double u2 = rng_open01(&st->rng_state);
        double z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
        double d = (double)m->delay_ns + z * (double)m->jitter_ns;
        prop = (d <= 0.0) ? 0ULL : (uint64_t)llround(d);
    }

    ready = done + prop;
    if (ready < st->last_ready_ns) {
        ready = st->last_ready_ns;
    }
    st->last_ready_ns = ready;
    return ready;
}

static int set_nonblocking_and_opts(int fd, int is_peer_sock)
{
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) {
        return -1;
    }
    if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        return -1;
    }
    if (is_peer_sock) {
        int one = 1;
        int buf_sz = NET_SOCK_BUF_BYTES;
        if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one,
                       (socklen_t)sizeof(one)) != 0) {
            return -1;
        }
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz,
                         (socklen_t)sizeof(buf_sz));
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz,
                         (socklen_t)sizeof(buf_sz));
    }
    return 0;
}

static int create_listen_socket(const char *host, uint16_t port)
{
    char port_str[16];
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *rp;
    int lfd = -1;

    snprintf(port_str, sizeof(port_str), "%u", (unsigned int)port);
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(host, port_str, &hints, &res) != 0) {
        return -1;
    }

    for (rp = res; rp != NULL; rp = rp->ai_next) {
        int one = 1;
        lfd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (lfd < 0) {
            continue;
        }
        (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        if (set_nonblocking_and_opts(lfd, 0) == 0 &&
            bind(lfd, rp->ai_addr, rp->ai_addrlen) == 0 &&
            listen(lfd, 256) == 0) {
            break;
        }
        close(lfd);
        lfd = -1;
    }

    freeaddrinfo(res);
    return lfd;
}

/*
 * Start a non-blocking TCP connect to host:port.
 * Returns >= 0 fd on immediate or in-progress connection (*connected_out =
 * 1 if immediately connected, 0 if EINPROGRESS), or -1 on immediate
 * failure.
 */
static int start_nonblocking_connect(const char *host, uint16_t port,
                                     int *connected_out)
{
    char port_str[16];
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *rp;
    int sfd = -1;

    *connected_out = 0;
    snprintf(port_str, sizeof(port_str), "%u", (unsigned int)port);
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    if (getaddrinfo(host, port_str, &hints, &res) != 0) {
        return -1;
    }

    for (rp = res; rp != NULL; rp = rp->ai_next) {
        int rc;
        sfd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (sfd < 0) {
            continue;
        }
        if (set_nonblocking_and_opts(sfd, 1) != 0) {
            close(sfd);
            sfd = -1;
            continue;
        }
        rc = connect(sfd, rp->ai_addr, rp->ai_addrlen);
        if (rc == 0) {
            *connected_out = 1;
            break;
        }
        if (errno == EINPROGRESS) {
            *connected_out = 0;
            break;
        }
        close(sfd);
        sfd = -1;
    }

    freeaddrinfo(res);
    return sfd;
}

#ifdef SIEVE_ENABLE_TLS
static X509 *tls_get_peer_cert(const SSL *ssl)
{
#    if OPENSSL_VERSION_NUMBER >= 0x30000000L
    return SSL_get1_peer_certificate(ssl);
#    else
    return SSL_get_peer_certificate(ssl);
#    endif
}

static int tls_hex_nibble(char c)
{
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (int)(c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (int)(c - 'A');
    }
    return -1;
}

static int tls_parse_hex32(const char *hex_in, uint8_t out[32])
{
    size_t i;

    if (hex_in == NULL || out == NULL) {
        return -1;
    }
    if (strncmp(hex_in, "sha256:", 7U) == 0 ||
        strncmp(hex_in, "SHA256:", 7U) == 0) {
        hex_in += 7;
    }
    for (i = 0U; i < 32U; i++) {
        int hi = tls_hex_nibble(hex_in[2U * i]);
        int lo = tls_hex_nibble(hex_in[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            return -1;
        }
        out[i] = (uint8_t)(((unsigned int)hi << 4) | (unsigned int)lo);
    }
    if (hex_in[64] != '\0') {
        return -1;
    }
    return 0;
}

static int tls_load_peers_file(net_ctx_t *net, const net_config_t *cfg,
                               const char *path)
{
    FILE *fp;
    char line[1024];
    uint8_t seen_id[256];
    uint8_t seen_spkis[256][32];
    size_t num_spkis = 0U;
    size_t i;

    if (net == NULL || cfg == NULL || path == NULL) {
        return -1;
    }
    memset(seen_id, 0, sizeof(seen_id));

    fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }

    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        char *p = line;
        char *hash_ch;
        char tok_id[64];
        char tok_hex[256];
        char extra[16];
        char *endp = NULL;
        unsigned long pid_ul;
        uint8_t spki[32];
        int p_idx;
        int nscan;
        size_t j;

        hash_ch = strchr(p, '#');
        if (hash_ch != NULL) {
            *hash_ch = '\0';
        }
        while (*p != '\0' && isspace((unsigned char)*p)) {
            p++;
        }
        if (*p == '\0') {
            continue;
        }
        nscan = sscanf(p, "%63s %255s %15s", tok_id, tok_hex, extra);
        if (nscan != 2) {
            fclose(fp);
            return -1;
        }
        errno = 0;
        pid_ul = strtoul(tok_id, &endp, 10);
        if (errno != 0 || endp == tok_id || *endp != '\0' ||
            pid_ul < 1UL || pid_ul > 255UL) {
            fclose(fp);
            return -1;
        }
        if (seen_id[pid_ul] != 0U) {
            fclose(fp);
            return -1;
        }
        if (tls_parse_hex32(tok_hex, spki) != 0) {
            fclose(fp);
            return -1;
        }
        for (j = 0U; j < num_spkis; j++) {
            if (memcmp(seen_spkis[j], spki, 32U) == 0) {
                fclose(fp);
                return -1;
            }
        }
        if (num_spkis >= 256U) {
            fclose(fp);
            return -1;
        }
        seen_id[pid_ul] = 1U;
        memcpy(seen_spkis[num_spkis], spki, 32U);
        num_spkis++;

        p_idx = net_config_find_party(cfg, (uint8_t)pid_ul);
        if (p_idx >= 0) {
            if ((size_t)p_idx != net->self_idx &&
                memcmp(spki, net->tls_self_spki, 32U) == 0) {
                fclose(fp);
                return -1;
            }
            memcpy(net->tls_peer_spki[p_idx], spki, 32U);
            net->tls_peer_spki_valid[p_idx] = 1U;
        }
    }
    fclose(fp);

    for (i = 0U; i < cfg->n; i++) {
        if (i != net->self_idx && net->tls_peer_spki_valid[i] == 0U) {
            return -1;
        }
    }
    return 0;
}

static int tls_asn1_equals_exact(const ASN1_STRING *str, const char *exp,
                                 size_t exp_len)
{
    const unsigned char *data;
    int len;

    if (str == NULL || exp == NULL) {
        return 0;
    }
    len = ASN1_STRING_length(str);
    data = ASN1_STRING_get0_data(str);
    if (len < 0 || (size_t)len != exp_len || data == NULL) {
        return 0;
    }
    return memcmp(data, exp, exp_len) == 0;
}

static int tls_cert_matches_party_id(X509 *cert, uint8_t expected_party_id)
{
    char expected[32];
    size_t exp_len;
    int crit = -1;
    GENERAL_NAMES *sans;
    int have_san = 0;
    int san_matched = 0;
    X509_NAME *subj;
    int cn_count = 0;
    int cn_matched = 0;
    int lastpos = -1;

    if (cert == NULL || expected_party_id == 0U) {
        return -1;
    }
    (void)snprintf(expected, sizeof(expected), "party-%u",
                   (unsigned int)expected_party_id);
    exp_len = strlen(expected);

    sans = (GENERAL_NAMES *)X509_get_ext_d2i(cert, NID_subject_alt_name,
                                             &crit, NULL);
    if (sans == NULL && crit != -1) {
        return -1;
    }
    if (sans != NULL) {
        int n_san = sk_GENERAL_NAME_num(sans);
        int k;
        have_san = 1;
        for (k = 0; k < n_san; k++) {
            const GENERAL_NAME *gen = sk_GENERAL_NAME_value(sans, k);
            if (gen != NULL && gen->type == GEN_DNS &&
                tls_asn1_equals_exact(gen->d.dNSName, expected, exp_len)) {
                san_matched = 1;
            }
        }
        GENERAL_NAMES_free(sans);
        if (!san_matched) {
            return -1;
        }
    }

    subj = X509_get_subject_name(cert);
    if (subj != NULL) {
        for (;;) {
            X509_NAME_ENTRY *ent;
            ASN1_STRING *val;
            unsigned char *utf8 = NULL;
            int ulen;

            lastpos =
                X509_NAME_get_index_by_NID(subj, NID_commonName, lastpos);
            if (lastpos < 0) {
                break;
            }
            cn_count++;
            if (cn_count > 1) {
                return -1;
            }
            ent = X509_NAME_get_entry(subj, lastpos);
            val = (ent != NULL) ? X509_NAME_ENTRY_get_data(ent) : NULL;
            if (val == NULL) {
                return -1;
            }
            ulen = ASN1_STRING_to_UTF8(&utf8, val);
            if (ulen < 0 || utf8 == NULL) {
                return -1;
            }
            if ((size_t)ulen == exp_len &&
                memcmp(utf8, expected, exp_len) == 0) {
                cn_matched = 1;
            }
            OPENSSL_free(utf8);
        }
    }

    if (have_san) {
        if (cn_count > 0 && !cn_matched) {
            return -1;
        }
        return 0;
    }
    return (cn_count == 1 && cn_matched) ? 0 : -1;
}

static int tls_pin_verify_cb(int preverify_ok, X509_STORE_CTX *x509_ctx)
{
    SSL *ssl;
    const net_ctx_t *net;
    X509 *cert;
    uint8_t spki[32];
    int depth;
    int err;
    int spki_known = 0;
    size_t j;

    if (x509_ctx == NULL) {
        return 0;
    }
    ssl = (SSL *)X509_STORE_CTX_get_ex_data(
        x509_ctx, SSL_get_ex_data_X509_STORE_CTX_idx());
    net = (ssl != NULL) ? (const net_ctx_t *)SSL_get_app_data(ssl) : NULL;
    if (net == NULL) {
        return 0;
    }
    depth = X509_STORE_CTX_get_error_depth(x509_ctx);
    if (depth != 0) {
        return 0;
    }
    cert = X509_STORE_CTX_get_current_cert(x509_ctx);
    if (cert == NULL) {
        return 0;
    }
    if (X509_cmp_current_time(X509_get0_notBefore(cert)) > 0 ||
        X509_cmp_current_time(X509_get0_notAfter(cert)) < 0) {
        return 0;
    }
    if (tls_cert_spki_sha256_x509(cert, spki) != 0) {
        return 0;
    }
    if (memcmp(spki, net->tls_self_spki, 32U) == 0) {
        return 0;
    }
    for (j = 0U; j < net->n; j++) {
        if (j != net->self_idx && net->tls_peer_spki_valid[j] != 0U &&
            memcmp(spki, net->tls_peer_spki[j], 32U) == 0) {
            spki_known = 1;
            break;
        }
    }
    if (!spki_known) {
        return 0;
    }
    if (preverify_ok == 1) {
        return 1;
    }
    err = X509_STORE_CTX_get_error(x509_ctx);
    if (err == X509_V_ERR_DEPTH_ZERO_SELF_SIGNED_CERT ||
        err == X509_V_ERR_SELF_SIGNED_CERT_IN_CHAIN ||
        err == X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY ||
        err == X509_V_ERR_UNABLE_TO_VERIFY_LEAF_SIGNATURE) {
        X509_STORE_CTX_set_error(x509_ctx, X509_V_OK);
        return 1;
    }
    return 0;
}

static int tls_verify_pq_params(SSL *ssl, int require_peer_sig)
{
    long gid;
    const char *gname;

    if (ssl == NULL) {
        return -1;
    }
    gid = SSL_get_negotiated_group(ssl);
    if (gid <= 0L) {
        return -1;
    }
    gname = SSL_group_to_name(ssl, (int)gid);
    if (gname == NULL || strcmp(gname, NET_TLS_PQ_GROUP) != 0) {
        return -1;
    }
    if (require_peer_sig) {
        const char *sname = NULL;
        if (SSL_get0_peer_signature_name(ssl, &sname) != 1 ||
            sname == NULL || strcmp(sname, NET_TLS_PQ_SIGALG) != 0) {
            return -1;
        }
    }
    return 0;
}

static int tls_verify_peer_identity(const net_ctx_t *net, const SSL *ssl,
                                    size_t peer_idx,
                                    uint8_t expected_party_id,
                                    uint8_t out_spki[32])
{
    X509 *peer_cert;
    EVP_PKEY *peer_pkey;
    uint8_t spki[32];
    size_t j;

    if (net == NULL || ssl == NULL || peer_idx >= net->n ||
        peer_idx == net->self_idx) {
        return -1;
    }
    if (net->tls_insecure_bench) {
        if (out_spki != NULL) {
            memset(out_spki, 0, 32U);
        }
        return 0;
    }
    if (SSL_get_verify_result(ssl) != X509_V_OK) {
        return -1;
    }
    peer_cert = tls_get_peer_cert(ssl);
    if (peer_cert == NULL) {
        return -1;
    }
    peer_pkey = X509_get0_pubkey(peer_cert);
    if (peer_pkey == NULL ||
        !EVP_PKEY_is_a(peer_pkey, NET_TLS_PQ_KEYALG)) {
        X509_free(peer_cert);
        return -1;
    }
    if (tls_cert_spki_sha256_x509(peer_cert, spki) != 0) {
        X509_free(peer_cert);
        return -1;
    }
    if (memcmp(spki, net->tls_self_spki, 32U) == 0) {
        X509_free(peer_cert);
        return -1;
    }
    for (j = 0U; j < net->n; j++) {
        if (j != peer_idx && net->tls_conn_spki_seen[j] != 0U &&
            memcmp(spki, net->tls_conn_spki[j], 32U) == 0) {
            X509_free(peer_cert);
            return -1;
        }
    }
    if (net->tls_has_ca &&
        tls_cert_matches_party_id(peer_cert, expected_party_id) != 0) {
        X509_free(peer_cert);
        return -1;
    }
    if (net->tls_has_pins &&
        (net->tls_peer_spki_valid[peer_idx] == 0U ||
         memcmp(spki, net->tls_peer_spki[peer_idx], 32U) != 0)) {
        X509_free(peer_cert);
        return -1;
    }
    X509_free(peer_cert);
    if (out_spki != NULL) {
        memcpy(out_spki, spki, 32U);
    }
    return 0;
}

static int init_tls_contexts(net_ctx_t *net, const net_config_t *cfg,
                             const net_options_t *opts)
{
    SSL_CTX *sctx = NULL;
    SSL_CTX *cctx = NULL;
    EVP_PKEY *ephem_key = NULL;
    X509 *ephem_cert = NULL;

    ERR_clear_error();
    net->tls_insecure_bench = (opts->tls_insecure_bench != 0) ? 1 : 0;
    net->tls_has_ca = (opts->tls_ca_file != NULL) ? 1 : 0;
    net->tls_has_pins = (opts->tls_peers_file != NULL) ? 1 : 0;

    if (!net->tls_insecure_bench) {
        if (opts->tls_cert_file == NULL || opts->tls_key_file == NULL ||
            (!net->tls_has_ca && !net->tls_has_pins)) {
            return -1;
        }
    }

    sctx = SSL_CTX_new(TLS_server_method());
    cctx = SSL_CTX_new(TLS_client_method());
    if (sctx == NULL || cctx == NULL) {
        goto fail;
    }

    if (SSL_CTX_set_min_proto_version(sctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(sctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_min_proto_version(cctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(cctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_num_tickets(sctx, 0U) != 1 ||
        SSL_CTX_set1_groups_list(sctx, NET_TLS_PQ_GROUP) != 1 ||
        SSL_CTX_set1_groups_list(cctx, NET_TLS_PQ_GROUP) != 1 ||
        SSL_CTX_set1_sigalgs_list(sctx, NET_TLS_PQ_SIGALG) != 1 ||
        SSL_CTX_set1_sigalgs_list(cctx, NET_TLS_PQ_SIGALG) != 1 ||
        SSL_CTX_set1_client_sigalgs_list(sctx, NET_TLS_PQ_SIGALG) != 1 ||
        SSL_CTX_set1_client_sigalgs_list(cctx, NET_TLS_PQ_SIGALG) != 1) {
        goto fail;
    }
    /* Frames may be appended to a send buffer whose write is pending. */
    (void)SSL_CTX_set_mode(sctx, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
    (void)SSL_CTX_set_mode(cctx, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);

    if (opts->tls_cert_file != NULL && opts->tls_key_file != NULL) {
        X509 *self_cert;
        if (SSL_CTX_use_certificate_file(sctx, opts->tls_cert_file,
                                         SSL_FILETYPE_PEM) != 1 ||
            SSL_CTX_use_PrivateKey_file(sctx, opts->tls_key_file,
                                        SSL_FILETYPE_PEM) != 1 ||
            SSL_CTX_check_private_key(sctx) != 1) {
            goto fail;
        }
        if (SSL_CTX_use_certificate_file(cctx, opts->tls_cert_file,
                                         SSL_FILETYPE_PEM) != 1 ||
            SSL_CTX_use_PrivateKey_file(cctx, opts->tls_key_file,
                                        SSL_FILETYPE_PEM) != 1 ||
            SSL_CTX_check_private_key(cctx) != 1) {
            goto fail;
        }
        self_cert = SSL_CTX_get0_certificate(sctx);
        if (self_cert == NULL || tls_cert_spki_sha256_x509(
                                     self_cert, net->tls_self_spki) != 0) {
            goto fail;
        }
    } else if (net->tls_insecure_bench) {
        /* Benchmark-only ephemeral ML-DSA-65 self-signed certificate. */
        ephem_key = EVP_PKEY_Q_keygen(NULL, NULL, NET_TLS_PQ_KEYALG);
        ephem_cert = X509_new();
        if (ephem_key == NULL || ephem_cert == NULL) {
            goto fail;
        }
        if (X509_set_version(ephem_cert, 2L) != 1 ||
            ASN1_INTEGER_set(X509_get_serialNumber(ephem_cert), 1L) != 1 ||
            X509_gmtime_adj(X509_getm_notBefore(ephem_cert), 0L) == NULL ||
            X509_gmtime_adj(X509_getm_notAfter(ephem_cert), 86400L) ==
                NULL ||
            X509_set_pubkey(ephem_cert, ephem_key) != 1 ||
            X509_sign(ephem_cert, ephem_key, NULL) == 0) {
            goto fail;
        }
        if (SSL_CTX_use_certificate(sctx, ephem_cert) != 1 ||
            SSL_CTX_use_PrivateKey(sctx, ephem_key) != 1 ||
            SSL_CTX_use_certificate(cctx, ephem_cert) != 1 ||
            SSL_CTX_use_PrivateKey(cctx, ephem_key) != 1) {
            goto fail;
        }
        X509_free(ephem_cert);
        EVP_PKEY_free(ephem_key);
        ephem_cert = NULL;
        ephem_key = NULL;
    } else {
        goto fail;
    }

    if (net->tls_has_pins) {
        if (tls_load_peers_file(net, cfg, opts->tls_peers_file) != 0) {
            goto fail;
        }
    }

    if (net->tls_insecure_bench) {
        SSL_CTX_set_verify(sctx, SSL_VERIFY_NONE, NULL);
        SSL_CTX_set_verify(cctx, SSL_VERIFY_NONE, NULL);
    } else if (net->tls_has_ca) {
        if (SSL_CTX_load_verify_locations(sctx, opts->tls_ca_file, NULL) !=
                1 ||
            SSL_CTX_load_verify_locations(cctx, opts->tls_ca_file, NULL) !=
                1) {
            goto fail;
        }
        SSL_CTX_set_verify(
            sctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, NULL);
        SSL_CTX_set_verify(cctx, SSL_VERIFY_PEER, NULL);
    } else {
        SSL_CTX_set_verify(
            sctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT,
            tls_pin_verify_cb);
        SSL_CTX_set_verify(cctx, SSL_VERIFY_PEER, tls_pin_verify_cb);
    }

    net->ssl_ctx_server = sctx;
    net->ssl_ctx_client = cctx;
    return 0;

fail:
    ERR_clear_error();
    if (ephem_cert != NULL) {
        X509_free(ephem_cert);
    }
    if (ephem_key != NULL) {
        EVP_PKEY_free(ephem_key);
    }
    if (sctx != NULL) {
        SSL_CTX_free(sctx);
    }
    if (cctx != NULL) {
        SSL_CTX_free(cctx);
    }
    return -1;
}
#endif

/*
 * Non-blocking transport write/read wrappers supporting plain TCP and TLS.
 * Return > 0 byte count on progress, 0 on EAGAIN/WANT_READ/WANT_WRITE
 * (setting *want_poll_out to POLLIN or POLLOUT), or -1 on EOF/error.
 */
static ssize_t io_write_nb(int fd, void *ssl_ptr, const uint8_t *buf,
                           size_t len, short *want_poll_out)
{
    *want_poll_out = 0;
    if (len == 0U) {
        return 0;
    }
#ifdef SIEVE_ENABLE_TLS
    if (ssl_ptr != NULL) {
        SSL *ssl = (SSL *)ssl_ptr;
        size_t written = 0U;
        int rc = SSL_write_ex(ssl, buf, len, &written);
        if (rc == 1) {
            return (ssize_t)written;
        }
        rc = SSL_get_error(ssl, rc);
        if (rc == SSL_ERROR_WANT_READ) {
            *want_poll_out = POLLIN;
            return 0;
        }
        if (rc == SSL_ERROR_WANT_WRITE) {
            *want_poll_out = POLLOUT;
            return 0;
        }
        return -1;
    }
#else
    (void)ssl_ptr;
#endif
    {
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        ssize_t nw = send(fd, buf, len, flags);
        g_net_io.send_calls++;
        if (nw > 0) {
            g_net_io.send_bytes += (uint64_t)nw;
            return nw;
        }
        if (nw < 0 &&
            (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            g_net_io.send_eagain++;
            *want_poll_out = POLLOUT;
            return 0;
        }
        return -1;
    }
}

static ssize_t io_read_nb(int fd, void *ssl_ptr, uint8_t *buf, size_t len,
                          short *want_poll_out)
{
    *want_poll_out = 0;
    if (len == 0U) {
        return 0;
    }
#ifdef SIEVE_ENABLE_TLS
    if (ssl_ptr != NULL) {
        SSL *ssl = (SSL *)ssl_ptr;
        size_t nread = 0U;
        int rc;
        errno = 0;
        rc = SSL_read_ex(ssl, buf, len, &nread);
        if (rc == 1) {
            return (ssize_t)nread;
        }
        rc = SSL_get_error(ssl, rc);
        if (rc == SSL_ERROR_WANT_READ) {
            *want_poll_out = POLLIN;
            return 0;
        }
        if (rc == SSL_ERROR_WANT_WRITE) {
            *want_poll_out = POLLOUT;
            return 0;
        }
        if (rc == SSL_ERROR_ZERO_RETURN ||
            (rc == SSL_ERROR_SYSCALL && errno == 0)) {
            return -2;
        }
        return -1;
    }
#else
    (void)ssl_ptr;
#endif
    {
        ssize_t nr = recv(fd, buf, len, 0);
        g_net_io.recv_calls++;
        if (nr > 0) {
            g_net_io.recv_bytes += (uint64_t)nr;
            return nr;
        }
        if (nr == 0) {
            return -2;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            g_net_io.recv_eagain++;
            *want_poll_out = POLLIN;
            return 0;
        }
        return -1;
    }
}

typedef enum {
    HS_OUT_UNUSED = 0,
    HS_OUT_IDLE = 1,
    HS_OUT_CONNECTING = 2,
    HS_OUT_TLS = 3,
    HS_OUT_SEND_HELLO = 4,
    HS_OUT_RECV_HELLO = 5,
    HS_OUT_DONE = 6
} hs_out_phase_t;

typedef struct {
    hs_out_phase_t phase;
    int fd;
    void *ssl;
    uint64_t next_retry_ns;
    short tls_want;
    uint8_t hello_tx[NET_HELLO_BYTES];
    uint8_t hello_rx[NET_HELLO_BYTES];
    size_t pos;
} hs_out_slot_t;

typedef enum {
    HS_IN_UNUSED = 0,
    HS_IN_TLS = 1,
    HS_IN_RECV_HELLO = 2,
    HS_IN_SEND_HELLO = 3
} hs_in_phase_t;

typedef struct {
    hs_in_phase_t phase;
    int fd;
    void *ssl;
    short tls_want;
    size_t peer_idx;
    uint8_t conn_spki[32];
    uint8_t hello_rx[NET_HELLO_BYTES];
    uint8_t hello_tx[NET_HELLO_BYTES];
    size_t pos;
} hs_in_slot_t;

static void make_hello(uint8_t out[NET_HELLO_BYTES], uint8_t src_id,
                       uint8_t dst_id)
{
    out[0] = (uint8_t)'S';
    out[1] = (uint8_t)'I';
    out[2] = (uint8_t)'E';
    out[3] = (uint8_t)'V';
    out[4] = NET_PROTO_VER;
    out[5] = src_id;
    out[6] = dst_id;
    out[7] = 0U;
}

static void close_hs_out(hs_out_slot_t *s, uint64_t retry_ns)
{
#ifdef SIEVE_ENABLE_TLS
    if (s->ssl != NULL) {
        SSL_free((SSL *)s->ssl);
        s->ssl = NULL;
    }
#endif
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
    s->phase = HS_OUT_IDLE;
    s->next_retry_ns = retry_ns;
    s->tls_want = 0;
    s->pos = 0U;
}

static void close_hs_in(hs_in_slot_t *s)
{
#ifdef SIEVE_ENABLE_TLS
    if (s->ssl != NULL) {
        SSL_free((SSL *)s->ssl);
        s->ssl = NULL;
    }
#endif
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
    memset(s, 0, sizeof(*s));
    s->fd = -1;
    s->phase = HS_IN_UNUSED;
}

static int alloc_peer_buffers(net_peer_conn_t *pc)
{
    pc->tx_buf = (uint8_t *)malloc(NET_INITIAL_BUF_CAP);
    pc->rx_raw = (uint8_t *)malloc(NET_INITIAL_BUF_CAP);
    if (pc->tx_buf == NULL || pc->rx_raw == NULL) {
        free(pc->tx_buf);
        free(pc->rx_raw);
        pc->tx_buf = NULL;
        pc->rx_raw = NULL;
        return -1;
    }
    pc->tx_cap = NET_INITIAL_BUF_CAP;
    pc->rx_cap = NET_INITIAL_BUF_CAP;
    pc->tx_pos = 0U;
    pc->tx_len = 0U;
    pc->rx_off = 0U;
    pc->rx_len = 0U;
    return 0;
}

int net_init_mesh(net_ctx_t *net, const net_config_t *cfg, uint8_t self_id,
                  const net_options_t *opts)
{
    net_options_t def_opts;
    const net_options_t *o;
    int self_idx_i;
    size_t i;
    size_t need_in = 0U;
    size_t need_out = 0U;
    size_t done_in = 0U;
    size_t done_out = 0U;
    hs_out_slot_t *out_slots = NULL;
    hs_in_slot_t *in_slots = NULL;
    struct pollfd *pfds = NULL;
    size_t max_in_slots;
    uint64_t deadline_ns;
    int rc = -1;

    if (net == NULL || cfg == NULL || cfg->n == 0U ||
        cfg->n > NET_MAX_PEERS) {
        return -1;
    }

    memset(net, 0, sizeof(*net));
    net->listen_fd = -1;
    for (i = 0U; i < NET_MAX_PEERS; i++) {
        net->peers[i].fd = -1;
    }

    self_idx_i = net_config_find_party(cfg, self_id);
    if (self_idx_i < 0) {
        return -1;
    }

    net_options_default(&def_opts);
    o = (opts != NULL) ? opts : &def_opts;

    if (o->enable_tls && !net_tls_supported()) {
        return -1;
    }

    (void)signal(SIGPIPE, SIG_IGN);

    net->n = cfg->n;
    net->self_idx = (size_t)self_idx_i;
    net->self_id = self_id;
    net->connect_timeout_ms = (o->connect_timeout_ms > 0U)
                                  ? o->connect_timeout_ms
                                  : NET_DEFAULT_CONNECT_TIMEOUT_MS;
    net->io_timeout_ms = (o->io_timeout_ms > 0U)
                             ? o->io_timeout_ms
                             : NET_DEFAULT_IO_TIMEOUT_MS;
    net->tls_active = (o->enable_tls != 0) ? 1 : 0;
    net->sender_clock = (o->sender_clock != 0) ? 1 : 0;
    net->emu_muted = 0;
    net->bw_model =
        (o->bw_model == NET_BW_LINK) ? NET_BW_LINK : NET_BW_NIC;
    net->egress.bandwidth_bps =
        (net->bw_model == NET_BW_NIC) ? o->bandwidth_bps : 0ULL;
    net->egress.busy_until_ns = 0ULL;
    net->ingress = net->egress;
    net->nic_shared = NULL;
    if (net->bw_model == NET_BW_NIC && o->nic_shared_path != NULL &&
        net->egress.bandwidth_bps > 0ULL) {
        if (!net->sender_clock) {
            return -1;
        }
        net->nic_shared = nic_shared_map(o->nic_shared_path);
        if (net->nic_shared == NULL) {
            return -1;
        }
    }
    net->ingress_pend = NULL;
    net->ingress_len = 0U;
    net->ingress_cap = 0U;
    net->ingress_seq = 0ULL;
    net->ingress_last_arrive_ns = 0ULL;
    net->ingress_late_frames = 0ULL;

    for (i = 0U; i < cfg->n; i++) {
        net->peers_info[i] = cfg->peers[i];
        net->peers[i].party_id = cfg->peers[i].party_id;
        memset(&net->peers[i].link, 0, sizeof(net->peers[i].link));
        if (i == net->self_idx) {
            continue;
        }
        if (cfg->has_link_delay[i][net->self_idx]) {
            net->peers[i].link.delay_ns =
                (uint64_t)cfg->link_delay_us[i][net->self_idx] * 1000ULL;
        } else {
            net->peers[i].link.delay_ns =
                (uint64_t)o->default_delay_ms * 1000000ULL;
        }
        /* With the NIC model the links only propagate; the interfaces
         * serialise. */
        net->peers[i].link.bandwidth_bps =
            (net->bw_model == NET_BW_LINK) ? o->bandwidth_bps : 0ULL;
        net->peers[i].link.jitter_ns =
            (uint64_t)o->jitter_us * 1000ULL +
            (net->peers[i].link.delay_ns * (uint64_t)o->jitter_ppm +
             500000ULL) /
                1000000ULL;
        net_link_state_init(&net->peers[i].link_state, o->jitter_seed,
                            cfg->peers[i].party_id, self_id);
        if (alloc_peer_buffers(&net->peers[i]) != 0) {
            net_free(net);
            return -1;
        }
        if (cfg->peers[i].party_id < self_id) {
            need_in++;
        } else {
            need_out++;
        }
    }

#ifdef SIEVE_ENABLE_TLS
    if (net->tls_active) {
        if (init_tls_contexts(net, cfg, o) != 0) {
            net_free(net);
            return -1;
        }
    }
#endif

    if (cfg->n == 1U) {
        return 0;
    }

    if (need_in > 0U) {
        net->listen_fd =
            create_listen_socket(cfg->peers[net->self_idx].host,
                                 cfg->peers[net->self_idx].port);
        if (net->listen_fd < 0) {
            net_free(net);
            return -1;
        }
    }

    max_in_slots = (need_in > 0U) ? (need_in * 2U + 8U) : 1U;
    out_slots = (hs_out_slot_t *)calloc(cfg->n, sizeof(*out_slots));
    in_slots = (hs_in_slot_t *)calloc(max_in_slots, sizeof(*in_slots));
    pfds =
        (struct pollfd *)calloc(1U + cfg->n + max_in_slots, sizeof(*pfds));
    if (out_slots == NULL || in_slots == NULL || pfds == NULL) {
        goto cleanup;
    }

    for (i = 0U; i < cfg->n; i++) {
        out_slots[i].fd = -1;
        if (i != net->self_idx && cfg->peers[i].party_id > self_id) {
            out_slots[i].phase = HS_OUT_IDLE;
            out_slots[i].next_retry_ns = 0ULL;
            make_hello(out_slots[i].hello_tx, self_id,
                       cfg->peers[i].party_id);
        }
    }
    for (i = 0U; i < max_in_slots; i++) {
        in_slots[i].fd = -1;
        in_slots[i].phase = HS_IN_UNUSED;
    }

    deadline_ns =
        net_now_ns() + (uint64_t)net->connect_timeout_ms * 1000000ULL;

    while (done_in < need_in || done_out < need_out) {
        uint64_t now = net_now_ns();
        uint64_t next_wake_ns = deadline_ns;
        size_t nfds = 0U;
        int listen_pfd_idx = -1;
        int out_pfd_idx[NET_MAX_PEERS];
        int timeout_ms;
        int prc;

        if (now >= deadline_ns) {
            goto cleanup;
        }

        /* Launch due outbound connection attempts. */
        for (i = 0U; i < cfg->n; i++) {
            out_pfd_idx[i] = -1;
            if (out_slots[i].phase == HS_OUT_IDLE) {
                if (now >= out_slots[i].next_retry_ns) {
                    int connected = 0;
                    int sfd = start_nonblocking_connect(cfg->peers[i].host,
                                                        cfg->peers[i].port,
                                                        &connected);
                    if (sfd < 0) {
                        out_slots[i].next_retry_ns =
                            now + NET_RETRY_INTERVAL_NS;
                        if (out_slots[i].next_retry_ns < next_wake_ns) {
                            next_wake_ns = out_slots[i].next_retry_ns;
                        }
                    } else {
                        out_slots[i].fd = sfd;
                        out_slots[i].pos = 0U;
                        if (!connected) {
                            out_slots[i].phase = HS_OUT_CONNECTING;
                        } else if (net->tls_active) {
#ifdef SIEVE_ENABLE_TLS
                            SSL *ssl =
                                SSL_new((SSL_CTX *)net->ssl_ctx_client);
                            if (ssl == NULL ||
                                SSL_set_app_data(ssl, net) != 1 ||
                                SSL_set_fd(ssl, sfd) != 1) {
                                if (ssl != NULL) {
                                    SSL_free(ssl);
                                }
                                close_hs_out(&out_slots[i],
                                             now + NET_RETRY_INTERVAL_NS);
                            } else {
                                out_slots[i].ssl = ssl;
                                out_slots[i].phase = HS_OUT_TLS;
                                out_slots[i].tls_want = POLLOUT;
                            }
#endif
                        } else {
                            out_slots[i].phase = HS_OUT_SEND_HELLO;
                        }
                    }
                } else if (out_slots[i].next_retry_ns < next_wake_ns) {
                    next_wake_ns = out_slots[i].next_retry_ns;
                }
            }
        }

        if (net->listen_fd >= 0 && done_in < need_in) {
            listen_pfd_idx = (int)nfds;
            pfds[nfds].fd = net->listen_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        for (i = 0U; i < cfg->n; i++) {
            short ev = 0;
            if (out_slots[i].fd < 0) {
                continue;
            }
            if (out_slots[i].phase == HS_OUT_CONNECTING ||
                out_slots[i].phase == HS_OUT_SEND_HELLO) {
                ev = POLLOUT;
            } else if (out_slots[i].phase == HS_OUT_RECV_HELLO) {
                ev = POLLIN;
            } else if (out_slots[i].phase == HS_OUT_TLS) {
                ev = (out_slots[i].tls_want != 0) ? out_slots[i].tls_want
                                                  : (POLLIN | POLLOUT);
            }
            if (ev != 0) {
                out_pfd_idx[i] = (int)nfds;
                pfds[nfds].fd = out_slots[i].fd;
                pfds[nfds].events = ev;
                pfds[nfds].revents = 0;
                nfds++;
            }
        }

        for (i = 0U; i < max_in_slots; i++) {
            short ev = 0;
            if (in_slots[i].phase == HS_IN_UNUSED || in_slots[i].fd < 0) {
                continue;
            }
            if (in_slots[i].phase == HS_IN_RECV_HELLO) {
                ev = POLLIN;
            } else if (in_slots[i].phase == HS_IN_SEND_HELLO) {
                ev = POLLOUT;
            } else if (in_slots[i].phase == HS_IN_TLS) {
                ev = (in_slots[i].tls_want != 0) ? in_slots[i].tls_want
                                                 : (POLLIN | POLLOUT);
            }
            pfds[nfds].fd = in_slots[i].fd;
            pfds[nfds].events = ev;
            pfds[nfds].revents = 0;
            nfds++;
        }

        now = net_now_ns();
        if (now >= next_wake_ns) {
            timeout_ms = 0;
        } else {
            uint64_t wait_ns = next_wake_ns - now;
            uint64_t wait_ms = (wait_ns + 999999ULL) / 1000000ULL;
            timeout_ms = (wait_ms > 50ULL) ? 50 : (int)wait_ms;
        }

        prc = poll(pfds, (nfds_t)nfds, timeout_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            goto cleanup;
        }

        now = net_now_ns();

        /* Accept new inbound sockets if available. */
        if (listen_pfd_idx >= 0 &&
            (pfds[listen_pfd_idx].revents & POLLIN) != 0) {
            for (;;) {
                int afd = accept(net->listen_fd, NULL, NULL);
                size_t slot_idx;
                if (afd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK ||
                        errno == EINTR) {
                        break;
                    }
                    goto cleanup;
                }
                if (set_nonblocking_and_opts(afd, 1) != 0) {
                    close(afd);
                    continue;
                }
                for (slot_idx = 0U; slot_idx < max_in_slots; slot_idx++) {
                    if (in_slots[slot_idx].phase == HS_IN_UNUSED) {
                        break;
                    }
                }
                if (slot_idx == max_in_slots) {
                    close(afd);
                    continue;
                }
                in_slots[slot_idx].fd = afd;
                in_slots[slot_idx].pos = 0U;
                if (net->tls_active) {
#ifdef SIEVE_ENABLE_TLS
                    SSL *ssl = SSL_new((SSL_CTX *)net->ssl_ctx_server);
                    if (ssl == NULL || SSL_set_app_data(ssl, net) != 1 ||
                        SSL_set_fd(ssl, afd) != 1) {
                        if (ssl != NULL) {
                            SSL_free(ssl);
                        }
                        close(afd);
                        in_slots[slot_idx].fd = -1;
                    } else {
                        in_slots[slot_idx].ssl = ssl;
                        in_slots[slot_idx].phase = HS_IN_TLS;
                        in_slots[slot_idx].tls_want = POLLIN;
                    }
#endif
                } else {
                    in_slots[slot_idx].phase = HS_IN_RECV_HELLO;
                }
            }
        }

        /* Drive outbound state machines. */
        for (i = 0U; i < cfg->n; i++) {
            hs_out_slot_t *s = &out_slots[i];
            int pidx = out_pfd_idx[i];
            short rev = (pidx >= 0) ? pfds[pidx].revents : 0;

            if (s->fd < 0) {
                continue;
            }
            if ((rev & (POLLERR | POLLHUP | POLLNVAL)) != 0 &&
                s->phase == HS_OUT_CONNECTING) {
                close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                continue;
            }

            if (s->phase == HS_OUT_CONNECTING && (rev & POLLOUT) != 0) {
                int so_err = 0;
                socklen_t slen = (socklen_t)sizeof(so_err);
                if (getsockopt(s->fd, SOL_SOCKET, SO_ERROR, &so_err,
                               &slen) != 0 ||
                    so_err != 0) {
                    close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                    continue;
                }
                if (net->tls_active) {
#ifdef SIEVE_ENABLE_TLS
                    SSL *ssl = SSL_new((SSL_CTX *)net->ssl_ctx_client);
                    if (ssl == NULL || SSL_set_app_data(ssl, net) != 1 ||
                        SSL_set_fd(ssl, s->fd) != 1) {
                        if (ssl != NULL) {
                            SSL_free(ssl);
                        }
                        close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                        continue;
                    }
                    s->ssl = ssl;
                    s->phase = HS_OUT_TLS;
                    s->tls_want = POLLOUT;
#endif
                } else {
                    s->phase = HS_OUT_SEND_HELLO;
                    s->pos = 0U;
                }
            }

#ifdef SIEVE_ENABLE_TLS
            if (s->phase == HS_OUT_TLS) {
                int trc = SSL_connect((SSL *)s->ssl);
                if (trc == 1) {
                    uint8_t out_spki[32];
                    if (tls_verify_pq_params((SSL *)s->ssl, 1) != 0 ||
                        tls_verify_peer_identity(net, (const SSL *)s->ssl,
                                                 i, cfg->peers[i].party_id,
                                                 out_spki) != 0) {
                        ERR_clear_error();
                        close_hs_out(s, 0ULL);
                        goto cleanup;
                    }
                    s->phase = HS_OUT_SEND_HELLO;
                    s->pos = 0U;
                } else {
                    int err = SSL_get_error((SSL *)s->ssl, trc);
                    if (err == SSL_ERROR_WANT_READ) {
                        s->tls_want = POLLIN;
                    } else if (err == SSL_ERROR_WANT_WRITE) {
                        s->tls_want = POLLOUT;
                    } else if (err == SSL_ERROR_SSL) {
                        ERR_clear_error();
                        close_hs_out(s, 0ULL);
                        goto cleanup;
                    } else {
                        ERR_clear_error();
                        close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                        continue;
                    }
                }
            }
#endif

            if (s->phase == HS_OUT_SEND_HELLO) {
                short want = 0;
                ssize_t nw =
                    io_write_nb(s->fd, s->ssl, s->hello_tx + s->pos,
                                NET_HELLO_BYTES - s->pos, &want);
                if (nw < 0) {
#ifdef SIEVE_ENABLE_TLS
                    ERR_clear_error();
#endif
                    close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                    continue;
                }
                s->pos += (size_t)nw;
                s->tls_want = want;
                if (s->pos == NET_HELLO_BYTES) {
                    s->phase = HS_OUT_RECV_HELLO;
                    s->pos = 0U;
                }
            }

            if (s->phase == HS_OUT_RECV_HELLO) {
                short want = 0;
                ssize_t nr =
                    io_read_nb(s->fd, s->ssl, s->hello_rx + s->pos,
                               NET_HELLO_BYTES - s->pos, &want);
                if (nr < 0) {
#ifdef SIEVE_ENABLE_TLS
                    if (net->tls_active && ERR_peek_error() != 0UL) {
                        ERR_clear_error();
                        close_hs_out(s, 0ULL);
                        goto cleanup;
                    }
                    ERR_clear_error();
#endif
                    close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                    continue;
                }
                s->pos += (size_t)nr;
                s->tls_want = want;
                if (s->pos == NET_HELLO_BYTES) {
                    if (memcmp(s->hello_rx, "SIEV", 4U) != 0 ||
                        s->hello_rx[4] != NET_PROTO_VER ||
                        s->hello_rx[5] != cfg->peers[i].party_id ||
                        s->hello_rx[6] != self_id) {
                        close_hs_out(s, now + NET_RETRY_INTERVAL_NS);
                        continue;
                    }
#ifdef SIEVE_ENABLE_TLS
                    if (net->tls_active) {
                        uint8_t out_spki[32];
                        if (tls_verify_peer_identity(
                                net, (const SSL *)s->ssl, i,
                                cfg->peers[i].party_id, out_spki) != 0) {
                            ERR_clear_error();
                            close_hs_out(s, 0ULL);
                            goto cleanup;
                        }
                        if (!net->tls_insecure_bench) {
                            memcpy(net->tls_conn_spki[i], out_spki, 32U);
                            net->tls_conn_spki_seen[i] = 1U;
                        }
                    }
#endif
                    net->peers[i].fd = s->fd;
                    net->peers[i].ssl = s->ssl;
                    s->fd = -1;
                    s->ssl = NULL;
                    s->phase = HS_OUT_DONE;
                    done_out++;
                }
            }
        }

        /* Drive inbound state machines. */
        for (i = 0U; i < max_in_slots; i++) {
            hs_in_slot_t *s = &in_slots[i];
            if (s->phase == HS_IN_UNUSED || s->fd < 0) {
                continue;
            }

#ifdef SIEVE_ENABLE_TLS
            if (s->phase == HS_IN_TLS) {
                int trc = SSL_accept((SSL *)s->ssl);
                if (trc == 1) {
                    if (tls_verify_pq_params((SSL *)s->ssl,
                                             !net->tls_insecure_bench) !=
                        0) {
                        ERR_clear_error();
                        close_hs_in(s);
                        continue;
                    }
                    if (!net->tls_insecure_bench) {
                        X509 *pc = tls_get_peer_cert((const SSL *)s->ssl);
                        if (pc == NULL ||
                            SSL_get_verify_result((const SSL *)s->ssl) !=
                                X509_V_OK) {
                            if (pc != NULL) {
                                X509_free(pc);
                            }
                            ERR_clear_error();
                            close_hs_in(s);
                            continue;
                        }
                        X509_free(pc);
                    }
                    s->phase = HS_IN_RECV_HELLO;
                    s->pos = 0U;
                } else {
                    int err = SSL_get_error((SSL *)s->ssl, trc);
                    if (err == SSL_ERROR_WANT_READ) {
                        s->tls_want = POLLIN;
                    } else if (err == SSL_ERROR_WANT_WRITE) {
                        s->tls_want = POLLOUT;
                    } else {
                        ERR_clear_error();
                        close_hs_in(s);
                        continue;
                    }
                }
            }
#endif

            if (s->phase == HS_IN_RECV_HELLO) {
                short want = 0;
                ssize_t nr =
                    io_read_nb(s->fd, s->ssl, s->hello_rx + s->pos,
                               NET_HELLO_BYTES - s->pos, &want);
                if (nr < 0) {
#ifdef SIEVE_ENABLE_TLS
                    ERR_clear_error();
#endif
                    close_hs_in(s);
                    continue;
                }
                s->pos += (size_t)nr;
                s->tls_want = want;
                if (s->pos == NET_HELLO_BYTES) {
                    uint8_t remote_id = s->hello_rx[5];
                    int p_idx = net_config_find_party(cfg, remote_id);
                    int dup_pending = 0;
                    size_t k_in;
                    if (memcmp(s->hello_rx, "SIEV", 4U) != 0 ||
                        s->hello_rx[4] != NET_PROTO_VER ||
                        s->hello_rx[6] != self_id || p_idx < 0 ||
                        remote_id >= self_id ||
                        net->peers[p_idx].fd >= 0) {
                        close_hs_in(s);
                        continue;
                    }
                    for (k_in = 0U; k_in < max_in_slots; k_in++) {
                        if (k_in != i &&
                            in_slots[k_in].phase == HS_IN_SEND_HELLO &&
                            in_slots[k_in].peer_idx == (size_t)p_idx) {
                            dup_pending = 1;
                            break;
                        }
                    }
                    if (dup_pending) {
                        close_hs_in(s);
                        continue;
                    }
#ifdef SIEVE_ENABLE_TLS
                    if (net->tls_active) {
                        if (tls_verify_peer_identity(
                                net, (const SSL *)s->ssl, (size_t)p_idx,
                                remote_id, s->conn_spki) != 0) {
                            ERR_clear_error();
                            close_hs_in(s);
                            continue;
                        }
                    }
#endif
                    s->peer_idx = (size_t)p_idx;
                    make_hello(s->hello_tx, self_id, remote_id);
                    s->pos = 0U;
                    s->phase = HS_IN_SEND_HELLO;
                }
            }

            if (s->phase == HS_IN_SEND_HELLO) {
                short want = 0;
                ssize_t nw =
                    io_write_nb(s->fd, s->ssl, s->hello_tx + s->pos,
                                NET_HELLO_BYTES - s->pos, &want);
                if (nw < 0) {
#ifdef SIEVE_ENABLE_TLS
                    ERR_clear_error();
#endif
                    close_hs_in(s);
                    continue;
                }
                s->pos += (size_t)nw;
                s->tls_want = want;
                if (s->pos == NET_HELLO_BYTES) {
                    if (net->peers[s->peer_idx].fd >= 0) {
                        close_hs_in(s);
                        continue;
                    }
#ifdef SIEVE_ENABLE_TLS
                    if (net->tls_active && !net->tls_insecure_bench) {
                        size_t j_chk;
                        int dup_spki = 0;
                        for (j_chk = 0U; j_chk < net->n; j_chk++) {
                            if (net->tls_conn_spki_seen[j_chk] != 0U &&
                                memcmp(s->conn_spki,
                                       net->tls_conn_spki[j_chk],
                                       32U) == 0) {
                                dup_spki = 1;
                                break;
                            }
                        }
                        if (dup_spki) {
                            close_hs_in(s);
                            continue;
                        }
                        memcpy(net->tls_conn_spki[s->peer_idx],
                               s->conn_spki, 32U);
                        net->tls_conn_spki_seen[s->peer_idx] = 1U;
                    }
#endif
                    net->peers[s->peer_idx].fd = s->fd;
                    net->peers[s->peer_idx].ssl = s->ssl;
                    s->fd = -1;
                    s->ssl = NULL;
                    s->phase = HS_IN_UNUSED;
                    done_in++;
                }
            }
        }
    }

    rc = 0;

cleanup:
    if (out_slots != NULL) {
        for (i = 0U; i < cfg->n; i++) {
            if (out_slots[i].fd >= 0 || out_slots[i].ssl != NULL) {
                close_hs_out(&out_slots[i], 0ULL);
            }
        }
        free(out_slots);
    }
    if (in_slots != NULL) {
        for (i = 0U; i < max_in_slots; i++) {
            if (in_slots[i].fd >= 0 || in_slots[i].ssl != NULL) {
                close_hs_in(&in_slots[i]);
            }
        }
        free(in_slots);
    }
    free(pfds);

    if (net->listen_fd >= 0) {
        close(net->listen_fd);
        net->listen_fd = -1;
    }

    if (rc != 0) {
        net_free(net);
    }
    return rc;
}

int net_set_peer_delay_ms(net_ctx_t *net, size_t peer_idx,
                          uint32_t delay_ms)
{
    if (net == NULL || peer_idx >= net->n || peer_idx == net->self_idx) {
        return -1;
    }
    net->peers[peer_idx].link.delay_ns = (uint64_t)delay_ms * 1000000ULL;
    return 0;
}

int net_set_peer_link(net_ctx_t *net, size_t peer_idx,
                      const net_link_model_t *link)
{
    if (net == NULL || link == NULL || peer_idx >= net->n ||
        peer_idx == net->self_idx) {
        return -1;
    }
    net->peers[peer_idx].link = *link;
    return 0;
}

void net_set_omit_faulty(net_ctx_t *net, int on)
{
    if (net != NULL) {
        net->omit_faulty = on;
    }
}

int net_peer_is_faulty(const net_ctx_t *net, size_t idx)
{
    if (net == NULL || idx >= NET_MAX_PEERS) {
        return 0;
    }
    return net->faulty[idx] != 0U;
}

net_fault_kind_t net_peer_fault_kind(const net_ctx_t *net, size_t idx)
{
    if (net == NULL || idx >= NET_MAX_PEERS) {
        return NET_FAULT_NONE;
    }
    if (net->last_fault_kind[idx] != 0U) {
        return (net_fault_kind_t)net->last_fault_kind[idx];
    }
    return (net_fault_kind_t)net->fault_kind[idx];
}

const char *net_fault_kind_name(net_fault_kind_t kind)
{
    switch (kind) {
        case NET_FAULT_TIMEOUT:
            return "timeout";
        case NET_FAULT_EOF:
            return "eof";
        case NET_FAULT_TAG:
            return "bad-tag";
        case NET_FAULT_IO:
            return "io-error";
        case NET_FAULT_NONE:
        default:
            return "none";
    }
}

void net_set_io_timeout_ms(net_ctx_t *net, uint32_t timeout_ms)
{
    if (net != NULL && timeout_ms > 0U) {
        net->io_timeout_ms = timeout_ms;
    }
}

uint32_t net_derive_round_timeout_ms(const net_ctx_t *net,
                                     size_t max_round_wire_bytes)
{
    uint64_t max_one_way_ns = 0ULL;
    uint64_t ser_bound_ns = 0ULL;
    uint64_t total_ns;
    uint64_t total_ms;
    size_t i;

    if (net == NULL || net->n <= 1U) {
        return 200U;
    }

    for (i = 0U; i < net->n; i++) {
        uint64_t d_ns;
        if (i == net->self_idx) {
            continue;
        }
        d_ns = net->peers[i].link.delay_ns +
               4ULL * net->peers[i].link.jitter_ns;
        if (d_ns > max_one_way_ns) {
            max_one_way_ns = d_ns;
        }
        if (net->bw_model == NET_BW_LINK &&
            net->peers[i].link.bandwidth_bps > 0ULL) {
            uint64_t s_ns =
                2ULL * net_ser_ns((uint64_t)max_round_wire_bytes,
                                  net->peers[i].link.bandwidth_bps);
            if (s_ns > ser_bound_ns) {
                ser_bound_ns = s_ns;
            }
        }
    }

    if (net->bw_model == NET_BW_NIC && net->egress.bandwidth_bps > 0ULL) {
        ser_bound_ns = 2ULL * (uint64_t)(net->n - 1U) *
                       net_ser_ns((uint64_t)max_round_wire_bytes,
                                  net->egress.bandwidth_bps);
    }

    total_ns = 2ULL * max_one_way_ns + ser_bound_ns + 200000000ULL;
    total_ms = (total_ns + 999999ULL) / 1000000ULL;
    if (total_ms > (uint64_t)UINT32_MAX) {
        return UINT32_MAX;
    }
    return (uint32_t)total_ms;
}

/*
 * Record fault `kind` on peer `i`. In omission mode, mark peer `i` faulty,
 * stop waiting for its frame and drop its pending output (returning 0 so
 * the round goes on). In abort mode, leave `last_fault_kind[i]` populated
 * for blame reporting and return -1 to abort the round.
 */
static int peer_fault(net_ctx_t *net, size_t i, uint8_t *need_rx,
                      net_fault_kind_t kind)
{
    if (i < NET_MAX_PEERS) {
        net->last_fault_kind[i] = (uint8_t)kind;
        if (net->fault_kind[i] == (uint8_t)NET_FAULT_NONE) {
            net->fault_kind[i] = (uint8_t)kind;
        }
    }
    if (!net->omit_faulty) {
        return -1;
    }
    net->faulty[i] = 1U;
    need_rx[i] = 0U;
    net->peers[i].tx_pos = net->peers[i].tx_len;
    return 0;
}

void net_set_emulation_muted(net_ctx_t *net, int muted)
{
    if (net != NULL) {
        net->emu_muted = (muted != 0) ? 1 : 0;
    }
}

void net_reset_counters(net_ctx_t *net)
{
    size_t i;
    if (net == NULL) {
        return;
    }
    net->total_payload_sent = 0ULL;
    net->total_wire_sent = 0ULL;
    net->total_payload_recv = 0ULL;
    net->total_wire_recv = 0ULL;
    memset(&net->last_round, 0, sizeof(net->last_round));
    for (i = 0U; i < NET_MAX_PEERS; i++) {
        net->peers[i].payload_bytes_sent = 0ULL;
        net->peers[i].wire_bytes_sent = 0ULL;
        net->peers[i].payload_bytes_recv = 0ULL;
        net->peers[i].wire_bytes_recv = 0ULL;
    }
}

void net_free(net_ctx_t *net)
{
    size_t i;

    if (net == NULL) {
        return;
    }
    if (net->listen_fd >= 0) {
        close(net->listen_fd);
        net->listen_fd = -1;
    }
    if (net->nic_shared != NULL) {
        (void)munmap(net->nic_shared, sizeof(net_nic_shared_t));
        net->nic_shared = NULL;
    }

    for (i = 0U; i < NET_MAX_PEERS; i++) {
        net_peer_conn_t *pc = &net->peers[i];
        net_rx_frame_t *cur;
#ifdef SIEVE_ENABLE_TLS
        if (pc->ssl != NULL) {
            (void)SSL_shutdown((SSL *)pc->ssl);
            SSL_free((SSL *)pc->ssl);
            pc->ssl = NULL;
        }
#endif
        if (pc->fd >= 0) {
            close(pc->fd);
            pc->fd = -1;
        }
        free(pc->tx_buf);
        free(pc->rx_raw);
        free(pc->delivered);
        cur = pc->rx_head;
        while (cur != NULL) {
            net_rx_frame_t *nxt = cur->next;
            free(cur);
            cur = nxt;
        }
        pc->rx_head = NULL;
        pc->rx_tail = NULL;
        pc->rx_queued = 0U;
        pc->delivered = NULL;
        pc->tx_buf = NULL;
        pc->rx_raw = NULL;
    }

    free(net->ingress_pend);
    net->ingress_pend = NULL;

#ifdef SIEVE_ENABLE_TLS
    if (net->ssl_ctx_server != NULL) {
        SSL_CTX_free((SSL_CTX *)net->ssl_ctx_server);
        net->ssl_ctx_server = NULL;
    }
    if (net->ssl_ctx_client != NULL) {
        SSL_CTX_free((SSL_CTX *)net->ssl_ctx_client);
        net->ssl_ctx_client = NULL;
    }
#endif

    memset(net, 0, sizeof(*net));
    net->listen_fd = -1;
    for (i = 0U; i < NET_MAX_PEERS; i++) {
        net->peers[i].fd = -1;
    }
}

static int queue_tx_frame(net_peer_conn_t *pc, uint8_t self_id,
                          const net_round_tag_t *tag,
                          const uint8_t *payload, size_t len,
                          uint8_t extra_flags, uint64_t stamp_ns)
{
    size_t frame_bytes;
    size_t stamp_bytes;
    uint8_t *dst;

    if (len > NET_MAX_PAYLOAD_BYTES) {
        return -1;
    }
    if (pc->tx_len - pc->tx_pos + NET_FRAME_HDR_BYTES + NET_TSTAMP_BYTES +
            len >
        NET_TX_QUOTA_BYTES) {
        return -2;
    }
    if (pc->tx_pos == pc->tx_len) {
        pc->tx_pos = 0U;
        pc->tx_len = 0U;
    } else if (pc->tx_pos > 0U) {
        g_net_io.move_bytes += (uint64_t)(pc->tx_len - pc->tx_pos);
        memmove(pc->tx_buf, pc->tx_buf + pc->tx_pos,
                pc->tx_len - pc->tx_pos);
        pc->tx_len -= pc->tx_pos;
        pc->tx_pos = 0U;
    }

    stamp_bytes =
        ((extra_flags & NET_FLAG_TSTAMP) != 0U) ? NET_TSTAMP_BYTES : 0U;
    frame_bytes = NET_FRAME_HDR_BYTES + stamp_bytes + len;
    if (pc->tx_len + frame_bytes > pc->tx_cap) {
        size_t new_cap = pc->tx_cap * 2U;
        uint8_t *grown;
        while (new_cap < pc->tx_len + frame_bytes) {
            new_cap *= 2U;
        }
        grown = (uint8_t *)realloc(pc->tx_buf, new_cap);
        if (grown == NULL) {
            return -1;
        }
        pc->tx_buf = grown;
        pc->tx_cap = new_cap;
    }

    dst = pc->tx_buf + pc->tx_len;
    store_le32(dst, (uint32_t)len);
    store_le64(dst + 4U, tag->session_id);
    store_le32(dst + 12U, tag->attempt_id);
    store_le16(dst + 16U, tag->round_id);
    dst[18] = self_id;
    dst[19] = (uint8_t)(NET_FRAME_VER | extra_flags);
    if (stamp_bytes > 0U) {
        store_le64(dst + NET_FRAME_HDR_BYTES, stamp_ns);
    }
    if (len > 0U && payload != NULL) {
        memcpy(dst + NET_FRAME_HDR_BYTES + stamp_bytes, payload, len);
        g_net_io.copy_bytes += (uint64_t)len;
    }
    pc->tx_len += frame_bytes;
    return 0;
}

static int flush_peer_tx(net_peer_conn_t *pc, short *want_poll_out);

void net_set_slot_ops(net_ctx_t *net, const net_slot_ops_t *ops)
{
    if (net == NULL) {
        return;
    }
    if (ops == NULL) {
        memset(&net->slot_ops, 0, sizeof(net->slot_ops));
        net->has_slot_ops = 0;
    } else {
        net->slot_ops = *ops;
        net->has_slot_ops = 1;
    }
}

int net_queue_notice(net_ctx_t *net, const net_round_tag_t *hint,
                     const uint8_t *payload, size_t len,
                     const uint8_t *mask)
{
    net_round_tag_t tag;
    uint64_t now;
    uint8_t flags = 0U;
    size_t k;
    if (net == NULL || hint == NULL || payload == NULL ||
        len != SIEVE_NOTICE_BYTES) {
        return -1;
    }
    if (net->emu_muted) {
        flags = NET_FLAG_NODELAY;
    } else if (net->bw_model == NET_BW_NIC) {
        flags = NET_FLAG_TSTAMP;
        if (!net->sender_clock) {
            flags = (uint8_t)(flags | NET_FLAG_RELSTAMP);
        }
    } else if (net->sender_clock) {
        flags = NET_FLAG_TSTAMP;
    }
    tag = *hint;
    tag.round_id = SIEVE_NOTICE_ROUND_TAG;
    now = net_now_ns();
    for (k = 1U; k < net->n; k++) {
        size_t i = (net->self_idx + k) % net->n;
        net_peer_conn_t *pc = &net->peers[i];
        uint64_t stamp = now;
        short want = 0;
        if ((mask != NULL && mask[i] == 0U) || pc->fd < 0 ||
            pc->tx_closed) {
            continue;
        }
        if (pc->tx_len - pc->tx_pos > NET_TX_ADMIT_BYTES) {
            /* The peer takes no bytes: it is not admitted more. */
            net->quota_drops++;
            continue;
        }
        if ((flags & NET_FLAG_NODELAY) == 0U &&
            net->bw_model == NET_BW_NIC) {
            uint64_t depart = nic_egress(
                net, now, (uint64_t)(NET_FRAME_HDR_BYTES + len));
            stamp = (flags & NET_FLAG_RELSTAMP) ? depart - now : depart;
        }
        {
            int qrc = queue_tx_frame(pc, net->self_id, &tag, payload, len,
                                     flags, stamp);
            if (qrc == -2) {
                net->quota_drops++;
                continue;
            }
            if (qrc != 0) {
                return -1;
            }
        }
        pc->payload_bytes_sent += (uint64_t)len;
        pc->wire_bytes_sent += (uint64_t)(NET_FRAME_HDR_BYTES + len);
        net->total_payload_sent += (uint64_t)len;
        net->notice_payload_sent += (uint64_t)len;
        net->notice_wire_sent += (uint64_t)(NET_FRAME_HDR_BYTES + len);
        net->total_wire_sent += (uint64_t)(NET_FRAME_HDR_BYTES + len);
        /* Write without waiting; a peer that cannot take the bytes now
         * gets them from the next exchange or net_flush. */
        if (flush_peer_tx(pc, &want) != 0) {
            pc->tx_closed = 1;
            pc->tx_pos = 0U;
            pc->tx_len = 0U;
        }
    }
    return 0;
}

void net_set_max_payload(net_ctx_t *net, size_t max_payload)
{
    if (net != NULL) {
        net->max_rx_payload = max_payload;
    }
}

void net_idle_until(net_ctx_t *net, uint64_t until_ns, uint64_t spin_ns)
{
    uint64_t now = net_now_ns();
    if (net != NULL && until_ns > now + spin_ns) {
        (void)net_flush(
            net, (uint32_t)((until_ns - now - spin_ns) / 1000000ULL));
    }
    now = net_now_ns();
    if (until_ns > now + spin_ns) {
        struct timespec req;
        uint64_t d = until_ns - now - spin_ns;
        req.tv_sec = (time_t)(d / 1000000000ULL);
        req.tv_nsec = (long)(d % 1000000000ULL);
        (void)nanosleep(&req, NULL);
    }
    /* Spin through the last stretch: a sleeping thread wakes late by a
     * scheduler-dependent amount, which would skew the parties' starts. */
    while (net_now_ns() < until_ns) {
    }
}

size_t net_tx_backlog(const net_ctx_t *net, size_t idx)
{
    if (net == NULL || idx >= NET_MAX_PEERS) {
        return 0U;
    }
    return net->peers[idx].tx_len - net->peers[idx].tx_pos;
}

int net_flush(net_ctx_t *net, uint32_t timeout_ms)
{
    uint64_t deadline;
    short want[NET_MAX_PEERS];
    if (net == NULL) {
        return -1;
    }
    memset(want, 0, sizeof(want));
    deadline = net_now_ns() + (uint64_t)timeout_ms * 1000000ULL;
    for (;;) {
        struct pollfd pfds[NET_MAX_PEERS];
        nfds_t nfds = 0U;
        size_t i;
        uint64_t now;
        for (i = 0U; i < net->n; i++) {
            net_peer_conn_t *pc = &net->peers[i];
            if (i == net->self_idx || pc->fd < 0 ||
                pc->tx_pos >= pc->tx_len) {
                continue;
            }
            if (flush_peer_tx(pc, &want[i]) != 0) {
                pc->tx_closed = 1;
                pc->tx_pos = 0U;
                pc->tx_len = 0U;
                continue;
            }
            if (pc->tx_pos < pc->tx_len) {
                pfds[nfds].fd = pc->fd;
                pfds[nfds].events = (want[i] != 0) ? want[i] : POLLOUT;
                pfds[nfds].revents = 0;
                nfds++;
            }
        }
        if (nfds == 0U) {
            return 0;
        }
        now = net_now_ns();
        if (now >= deadline) {
            return -1;
        }
        {
            uint64_t ms = (deadline - now + 999999ULL) / 1000000ULL;
            (void)poll(pfds, nfds, (ms > 1000ULL) ? 1000 : (int)ms);
        }
    }
}

/* Outcomes of scanning one peer's receive queue for a slot. */
#define SCAN_IDLE 0    /* nothing usable queued; wait for socket input */
#define SCAN_TIMED 1   /* a frame becomes deliverable later */
#define SCAN_DATA 2    /* the frame of the slot (returned in *hit_out) */
#define SCAN_NOTICED 3 /* a recorded notice erases the slot */
#define SCAN_TAG 4     /* legacy exchange: foreign frame at the head */
#define SCAN_HELD 5    /* a notice completed the held frame's slots */
#define SCAN_LOST 6    /* the slot's first frame was dropped: malformed */

static int tag_equal(const net_round_tag_t *a, const net_round_tag_t *b)
{
    return a->session_id == b->session_id &&
           a->attempt_id == b->attempt_id && a->round_id == b->round_id;
}

static void record_fault_kind(net_ctx_t *net, size_t i,
                              net_fault_kind_t kind)
{
    if (i < NET_MAX_PEERS) {
        net->last_fault_kind[i] = (uint8_t)kind;
        if (net->fault_kind[i] == (uint8_t)NET_FAULT_NONE) {
            net->fault_kind[i] = (uint8_t)kind;
        }
    }
}

/*
 * Fault of peer `i` during an exchange. Legacy exchanges apply
 * peer_fault. Per-slot exchanges only record the reason and stop using
 * the failed direction: a dead read side leaves the frames already
 * queued, and the slot is judged from them; a dead write side drops the
 * unsent bytes.
 */
static int round_fault(net_ctx_t *net, size_t i, uint8_t *need_rx,
                       net_fault_kind_t kind, int tx_side,
                       const uint8_t *slot_out)
{
    if (slot_out == NULL) {
        return peer_fault(net, i, need_rx, kind);
    }
    record_fault_kind(net, i, kind);
    if (tx_side) {
        net->peers[i].tx_closed = 1;
        net->peers[i].tx_pos = 0U;
        net->peers[i].tx_len = 0U;
    } else {
        net->peers[i].peer_eof = 1;
    }
    return 0;
}

static void free_held(net_rx_frame_t **held, size_t n)
{
    size_t i;
    for (i = 0U; i < n; i++) {
        free(held[i]);
        held[i] = NULL;
    }
}

/* Hand frame `f` (already unlinked) to the caller as peer `i`'s data. */
static void deliver_frame(net_ctx_t *net, net_peer_conn_t *pc, size_t i,
                          net_rx_frame_t *f, int count_bytes,
                          net_round_stats_t *st,
                          const uint8_t **recv_bufs_out,
                          size_t *recv_lens_out)
{
    (void)net;
    f->next = NULL;
    free(pc->delivered);
    pc->delivered = f;
    recv_bufs_out[i] = f->data;
    recv_lens_out[i] = f->payload_len;
    st->payload_bytes_recv += (uint64_t)f->payload_len;
    st->wire_bytes_recv +=
        (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len);
    if (count_bytes) {
        pc->payload_bytes_recv += (uint64_t)f->payload_len;
        pc->wire_bytes_recv +=
            (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len);
    }
}

/* 1 if the slot of `tag` from peer `pc` was recorded as lost. */
static int lost_slot(const net_peer_conn_t *pc, const net_round_tag_t *tag)
{
    size_t k;
    if (pc->lost_overflow) {
        return 1;
    }
    for (k = 0U; k < pc->n_lost; k++) {
        if (tag_equal(&pc->lost[k], tag)) {
            return 1;
        }
    }
    return 0;
}

static void lost_remove(net_peer_conn_t *pc, size_t k)
{
    pc->lost[k] = pc->lost[pc->n_lost - 1U];
    pc->n_lost--;
}

/* Forget lost slots that can no longer be read. */
static void lost_prune(net_ctx_t *net, size_t i)
{
    net_peer_conn_t *pc = &net->peers[i];
    const net_slot_ops_t *ops = &net->slot_ops;
    size_t k = 0U;
    if (ops->keep == NULL) {
        return;
    }
    while (k < pc->n_lost) {
        if (ops->keep(ops->arg, i, &pc->lost[k], 0U) == 0) {
            lost_remove(pc, k);
        } else {
            k++;
        }
    }
}

/*
 * Frame `f` of peer `pc`, queued behind `pc->rx_head`, is dropped although
 * its slot is still to be read. Unless an earlier queued frame holds that
 * slot (`f` is then a later message), the slot is recorded as lost.
 */
static void lost_record(net_peer_conn_t *pc, const net_rx_frame_t *f)
{
    const net_rx_frame_t *g;
    for (g = pc->rx_head; g != NULL && g != f; g = g->next) {
        if (tag_equal(&g->tag, &f->tag)) {
            return;
        }
    }
    if (lost_slot(pc, &f->tag)) {
        return;
    }
    if (pc->n_lost == NET_LOST_SLOTS) {
        pc->lost_overflow = 1;
        return;
    }
    pc->lost[pc->n_lost++] = f->tag;
}

/*
 * Scan peer `i`'s queue in stream order for the slot of `tag`. Notices
 * are dispatched as they are met, frames the application no longer reads
 * are freed, and in a per-slot exchange frames for later slots are
 * skipped. With a frame of the slot already held (`held`), further frames
 * of the slot are later messages and are dropped, and each notice may
 * complete the held frame.
 */
static int scan_peer_rx(net_ctx_t *net, size_t i,
                        const net_round_tag_t *tag, int slots,
                        uint64_t now, uint64_t *min_wait_ns,
                        net_rx_frame_t *held, uint32_t *notice_budget,
                        net_rx_frame_t **hit_out)
{
    net_peer_conn_t *pc = &net->peers[i];
    const net_slot_ops_t *ops = &net->slot_ops;
    net_rx_frame_t **link = &pc->rx_head;
    net_rx_frame_t *prev = NULL;
    size_t future = 0U;
    /*
     * Barrier frames bypass the link emulation and carry no slot, so a
     * barrier may take its frame past frames of the same peer that are
     * not yet due (for example a request notice still in emulated
     * flight). Those frames, and every frame behind them, stay queued in
     * order for the exchanges that read them.
     */
    const int barrier =
        (tag->attempt_id == UINT32_MAX && tag->round_id == UINT16_MAX);
    int passed_pending = 0;
    int kv = 1;

    if (pc->n_lost > 0U) {
        lost_prune(net, i);
    }
    if (slots && held == NULL) {
        size_t k;
        /* First arrival decides: a slot whose first frame was dropped
         * stays malformed, whatever came after it. */
        if (pc->lost_overflow) {
            return SCAN_LOST;
        }
        for (k = 0U; k < pc->n_lost; k++) {
            if (tag_equal(&pc->lost[k], tag)) {
                lost_remove(pc, k);
                return SCAN_LOST;
            }
        }
        if (ops->covered != NULL && ops->covered(ops->arg, i, tag)) {
            return SCAN_NOTICED;
        }
    }
    while (*link != NULL) {
        net_rx_frame_t *f = *link;
        const int is_notice = (f->tag.round_id == SIEVE_NOTICE_ROUND_TAG);
        const int match = tag_equal(&f->tag, tag);
        if (barrier && !match &&
            (passed_pending || !f->committed || now < f->ready_ns)) {
            passed_pending = 1;
            prev = f;
            link = &f->next;
            continue;
        }
        if (!f->committed || ((is_notice || (match && held == NULL)) &&
                              now < f->ready_ns)) {
            uint64_t rem = (f->ready_ns > now) ? f->ready_ns - now : 0ULL;
            if (rem < *min_wait_ns) {
                *min_wait_ns = rem;
            }
            return SCAN_TIMED;
        }
        if (is_notice) {
            *link = f->next;
            if (pc->rx_tail == f) {
                pc->rx_tail = prev;
            }
            pc->rx_queued -= sizeof(*f) + f->payload_len;
            pc->payload_bytes_recv += (uint64_t)f->payload_len;
            pc->wire_bytes_recv +=
                (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len);
            net->total_payload_recv += (uint64_t)f->payload_len;
            net->notice_payload_recv += (uint64_t)f->payload_len;
            net->notice_wire_recv +=
                (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len);
            net->total_wire_recv +=
                (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len);
            if (*notice_budget == 0U) {
                /* Beyond any honest sender's rate: dropped unread. */
                net->quota_drops++;
                free(f);
                continue;
            }
            (*notice_budget)--;
            if (ops->on_notice != NULL) {
                ops->on_notice(ops->arg, i, &f->tag, f->data,
                               f->payload_len);
            }
            free(f);
            if (slots && held != NULL) {
                if (ops->decided == NULL ||
                    ops->decided(ops->arg, i, tag, held->data,
                                 held->payload_len)) {
                    return SCAN_HELD;
                }
            } else if (slots && ops->covered != NULL &&
                       ops->covered(ops->arg, i, tag)) {
                return SCAN_NOTICED;
            }
            continue;
        }
        if ((match && held != NULL) ||
            (!match &&
             ((kv = (ops->keep != NULL)
                        ? ops->keep(ops->arg, i, &f->tag, f->payload_len)
                        : 1) <= 0 ||
              future >= NET_FUTURE_FRAMES))) {
            if (!match && kv != 0) {
                lost_record(pc, f);
            }
            *link = f->next;
            if (pc->rx_tail == f) {
                pc->rx_tail = prev;
            }
            pc->rx_queued -= sizeof(*f) + f->payload_len;
            free(f);
            net->dropped_frames++;
            continue;
        }
        if (match) {
            *link = f->next;
            if (pc->rx_tail == f) {
                pc->rx_tail = prev;
            }
            pc->rx_queued -= sizeof(*f) + f->payload_len;
            *hit_out = f;
            return SCAN_DATA;
        }
        /* A frame for another slot: skipped (at most NET_FUTURE_FRAMES
         * per peer, later ones are freed), in legacy exchanges too, so
         * that a frame no current exchange can have cannot fail one. */
        (void)slots;
        future++;
        prev = f;
        link = &f->next;
    }
    return SCAN_IDLE;
}

/* Insert `f` into the ingress queue, ordered by (arrive, sender, seq). */
static int ingress_insert(net_ctx_t *net, net_rx_frame_t *f)
{
    size_t pos;
    if (net->ingress_len == net->ingress_cap) {
        size_t new_cap =
            (net->ingress_cap == 0U) ? 64U : 2U * net->ingress_cap;
        net_rx_frame_t **grown = (net_rx_frame_t **)realloc(
            net->ingress_pend, new_cap * sizeof(*grown));
        if (grown == NULL) {
            return -1;
        }
        net->ingress_pend = grown;
        net->ingress_cap = new_cap;
    }
    if (f->arrive_ns < net->ingress_last_arrive_ns) {
        net->ingress_late_frames++;
    }
    pos = net->ingress_len;
    while (pos > 0U) {
        const net_rx_frame_t *g = net->ingress_pend[pos - 1U];
        if (g->arrive_ns < f->arrive_ns ||
            (g->arrive_ns == f->arrive_ns &&
             (g->src_id < f->src_id ||
              (g->src_id == f->src_id && g->seq < f->seq)))) {
            break;
        }
        net->ingress_pend[pos] = net->ingress_pend[pos - 1U];
        pos--;
    }
    net->ingress_pend[pos] = f;
    net->ingress_len++;
    return 0;
}

/*
 * Serve the ingress queue in arrival order: every pending frame gets its
 * (provisional) delivery time, and the frames at the head whose delivery
 * time is not after `now_ns` are committed and leave the queue. A frame
 * that arrives later from a socket can only delay frames still pending.
 */
static void ingress_advance(net_ctx_t *net, uint64_t now_ns)
{
    net_nic_queue_t q = net->ingress;
    size_t ncommit = 0U;
    int committing = 1;
    size_t k;

    for (k = 0U; k < net->ingress_len; k++) {
        net_rx_frame_t *f = net->ingress_pend[k];
        f->ready_ns = net_nic_ingress_ns(
            &q, f->arrive_ns,
            (uint64_t)(NET_FRAME_HDR_BYTES + f->payload_len));
        if (committing && f->ready_ns <= now_ns) {
            f->committed = 1U;
            net->ingress = q;
            net->ingress_last_arrive_ns = f->arrive_ns;
            ncommit++;
        } else {
            committing = 0;
        }
    }
    if (ncommit > 0U) {
        memmove(net->ingress_pend, net->ingress_pend + ncommit,
                (net->ingress_len - ncommit) * sizeof(*net->ingress_pend));
        net->ingress_len -= ncommit;
    }
}

/*
 * Parse any complete length-prefixed frames currently present in
 * `pc->rx_raw` and append them to `pc->rx_head / pc->rx_tail` stamped with
 * the delivery time of the emulated network. Per-link model: a frame
 * enters the link at the sender's stamp if it carries one (never later
 * than `arrival_ns`) and at `arrival_ns` otherwise. NIC model: the stamp
 * is the departure from the sender's egress queue (absolute, or relative
 * to `arrival_ns` with NET_FLAG_RELSTAMP); the frame then propagates over
 * the link and joins this party's ingress queue. Returns 0 on success, -1
 * on malformed frame or OOM.
 */
static int extract_rx_frames(net_ctx_t *net, net_peer_conn_t *pc,
                             uint64_t arrival_ns)
{
    while (pc->rx_len - pc->rx_off >= NET_FRAME_HDR_BYTES) {
        const uint8_t *hdr = pc->rx_raw + pc->rx_off;
        uint32_t plen = load_le32(hdr);
        uint8_t ver_byte = (uint8_t)(hdr[19] & (uint8_t)~NET_FLAG_MASK);
        int nodelay = ((hdr[19] & NET_FLAG_NODELAY) != 0U);
        size_t stamp_bytes =
            ((hdr[19] & NET_FLAG_TSTAMP) != 0U) ? NET_TSTAMP_BYTES : 0U;
        size_t total;
        net_rx_frame_t *frame;

        if (plen > NET_MAX_PAYLOAD_BYTES ||
            (net->max_rx_payload != 0U && plen > net->max_rx_payload) ||
            hdr[18] != pc->party_id || ver_byte != NET_FRAME_VER) {
            /* Checked on the header, before the body is buffered: the
             * peer's stream ends here. */
            return -1;
        }

        total = NET_FRAME_HDR_BYTES + stamp_bytes + (size_t)plen;
        if (pc->rx_cap < total) {
            size_t new_cap = pc->rx_cap * 2U;
            uint8_t *grown;
            if (pc->rx_off > 0U) {
                g_net_io.move_bytes += (uint64_t)(pc->rx_len - pc->rx_off);
                memmove(pc->rx_raw, pc->rx_raw + pc->rx_off,
                        pc->rx_len - pc->rx_off);
                pc->rx_len -= pc->rx_off;
                pc->rx_off = 0U;
            }
            while (new_cap < total) {
                new_cap *= 2U;
            }
            grown = (uint8_t *)realloc(pc->rx_raw, new_cap);
            if (grown == NULL) {
                return -1;
            }
            pc->rx_raw = grown;
            pc->rx_cap = new_cap;
            hdr = pc->rx_raw;
        }

        if (pc->rx_len - pc->rx_off < total) {
            break;
        }

        frame = (net_rx_frame_t *)malloc(sizeof(*frame) + (size_t)plen);
        if (frame == NULL) {
            return -1;
        }
        frame->next = NULL;
        frame->tag.session_id = load_le64(hdr + 4U);
        frame->tag.attempt_id = load_le32(hdr + 12U);
        frame->tag.round_id = load_le16(hdr + 16U);
        frame->payload_len = (size_t)plen;
        frame->arrive_ns = 0ULL;
        frame->seq = 0ULL;
        frame->src_id = pc->party_id;
        frame->committed = 1U;
        if (nodelay) {
            frame->ready_ns = arrival_ns;
        } else if (net->bw_model == NET_BW_NIC) {
            uint64_t depart = arrival_ns;
            if (stamp_bytes > 0U) {
                uint64_t s_ns = load_le64(hdr + NET_FRAME_HDR_BYTES);
                depart = ((hdr[19] & NET_FLAG_RELSTAMP) != 0U)
                             ? arrival_ns + s_ns
                             : s_ns;
            }
            frame->arrive_ns = net_link_deliver_ns(
                &pc->link, &pc->link_state, depart,
                (uint64_t)(NET_FRAME_HDR_BYTES + (size_t)plen));
            frame->ready_ns = frame->arrive_ns;
            frame->seq = net->ingress_seq++;
            frame->committed = 0U;
            if (ingress_insert(net, frame) != 0) {
                free(frame);
                return -1;
            }
        } else {
            uint64_t t_send = arrival_ns;
            if (stamp_bytes > 0U) {
                uint64_t s_ns = load_le64(hdr + NET_FRAME_HDR_BYTES);
                if (s_ns < t_send) {
                    t_send = s_ns;
                }
            }
            frame->ready_ns = net_link_deliver_ns(
                &pc->link, &pc->link_state, t_send,
                (uint64_t)(NET_FRAME_HDR_BYTES + (size_t)plen));
        }
        if (plen > 0U) {
            memcpy(frame->data, hdr + NET_FRAME_HDR_BYTES + stamp_bytes,
                   (size_t)plen);
        }

        if (pc->rx_tail != NULL) {
            pc->rx_tail->next = frame;
        } else {
            pc->rx_head = frame;
        }
        pc->rx_tail = frame;
        pc->rx_queued += sizeof(*frame) + (size_t)plen;
        pc->rx_off += total;
    }

    if (pc->rx_off == pc->rx_len) {
        pc->rx_off = 0U;
        pc->rx_len = 0U;
    } else if (pc->rx_off > 0U && pc->rx_cap - pc->rx_len < 4096U) {
        memmove(pc->rx_raw, pc->rx_raw + pc->rx_off,
                pc->rx_len - pc->rx_off);
        pc->rx_len -= pc->rx_off;
        pc->rx_off = 0U;
    }
    return 0;
}

/*
 * Write queued frames to `pc`. A peer that has closed its end (EPIPE or
 * ECONNRESET) is not a fault at this point: its frames for the current
 * round may already sit in our receive buffer, and a party that aborted
 * after sending them closes its sockets as a consequence of a fault
 * elsewhere. The unsent bytes are dropped, the socket stays readable, and
 * the round blames the peer only if the read side ends without the frame
 * it owes.
 */
static int flush_peer_tx(net_peer_conn_t *pc, short *want_poll_out)
{
    *want_poll_out = 0;
    if (pc->tx_closed) {
        pc->tx_pos = 0U;
        pc->tx_len = 0U;
        return 0;
    }
    while (pc->tx_pos < pc->tx_len) {
        ssize_t nw = io_write_nb(pc->fd, pc->ssl, pc->tx_buf + pc->tx_pos,
                                 pc->tx_len - pc->tx_pos, want_poll_out);
        if (nw < 0) {
            if (errno == EPIPE || errno == ECONNRESET) {
#ifdef SIEVE_ENABLE_TLS
                ERR_clear_error();
#endif
                *want_poll_out = 0;
                pc->tx_closed = 1;
                pc->tx_pos = 0U;
                pc->tx_len = 0U;
                return 0;
            }
            return -1;
        }
        if (nw == 0) {
            break;
        }
        pc->tx_pos += (size_t)nw;
    }
    if (pc->tx_pos == pc->tx_len) {
        pc->tx_pos = 0U;
        pc->tx_len = 0U;
    }
    return 0;
}

static int drain_peer_rx(net_ctx_t *net, net_peer_conn_t *pc,
                         short *want_poll_out)
{
    size_t budget = NET_RX_READ_BUDGET_BYTES;
    *want_poll_out = 0;
    if (pc->peer_eof) {
        return 0;
    }
    for (;;) {
        ssize_t nr;
        if (pc->rx_queued >= NET_RX_QUOTA_BYTES || budget == 0U) {
            /* Quota reached or this pass's share read: later passes
             * continue once frames leave the queue. */
            break;
        }
        if (pc->rx_len == pc->rx_cap) {
            if (pc->rx_off > 0U) {
                g_net_io.move_bytes += (uint64_t)(pc->rx_len - pc->rx_off);
                memmove(pc->rx_raw, pc->rx_raw + pc->rx_off,
                        pc->rx_len - pc->rx_off);
                pc->rx_len -= pc->rx_off;
                pc->rx_off = 0U;
            } else {
                size_t new_cap = pc->rx_cap * 2U;
                uint8_t *grown = (uint8_t *)realloc(pc->rx_raw, new_cap);
                if (grown == NULL) {
                    return -1;
                }
                pc->rx_raw = grown;
                pc->rx_cap = new_cap;
            }
        }
        nr = io_read_nb(pc->fd, pc->ssl, pc->rx_raw + pc->rx_len,
                        pc->rx_cap - pc->rx_len, want_poll_out);
        if (nr == -2) {
            pc->peer_eof = 1;
            if (pc->rx_len != pc->rx_off) {
                return -1;
            }
            break;
        }
        if (nr < 0) {
            if (errno == ECONNRESET || errno == EPIPE) {
                /*
                 * A reset ends the stream like an orderly close: the
                 * complete frames read before it stay delivered, and only
                 * a truncated frame is an error.
                 */
#ifdef SIEVE_ENABLE_TLS
                ERR_clear_error();
#endif
                pc->peer_eof = 1;
                if (pc->rx_len != pc->rx_off) {
                    return -1;
                }
                break;
            }
            return -1;
        }
        if (nr == 0) {
            break;
        }
        pc->rx_len += (size_t)nr;
        budget = ((size_t)nr < budget) ? budget - (size_t)nr : 0U;
        if (extract_rx_frames(net, pc, net_now_ns()) != 0) {
            return -1;
        }
    }
    return 0;
}

static int net_wait_plain(void)
{
    static int sel = -1;
    if (sel < 0) {
        const char *env = getenv("SIEVE_NET_WAIT_PLAIN");
        sel = (env != NULL && env[0] == '1') ? 1 : 0;
    }
    return sel;
}

/* poll with a nanosecond timeout (millisecond rounding up elsewhere). */
static int net_poll_ns(struct pollfd *pfds, nfds_t nfds, uint64_t wait_ns)
{
#if defined(__linux__)
    struct timespec ts;
    ts.tv_sec = (time_t)(wait_ns / 1000000000ULL);
    ts.tv_nsec = (long)(wait_ns % 1000000000ULL);
    return ppoll(pfds, nfds, &ts, NULL);
#else
    uint64_t ms = (wait_ns + 999999ULL) / 1000000ULL;
    return poll(pfds, nfds, (ms > (uint64_t)INT_MAX) ? INT_MAX : (int)ms);
#endif
}

static int round_exchange_internal(
    net_ctx_t *net, const net_round_tag_t *tag, const uint8_t *send_mask,
    const uint8_t *const *send_bufs, const size_t *send_lens,
    const uint8_t *recv_mask, const uint8_t **recv_bufs_out,
    size_t *recv_lens_out, uint8_t extra_flags, int count_bytes,
    uint8_t *slot_out, uint64_t abs_deadline_ns,
    net_round_stats_t *stats_out)
{
    uint64_t last_tx_progress;
#define SKIP_FAULTY(i) \
    (slot_out == NULL && net->omit_faulty && net->faulty[(i)] != 0U)
    net_rx_frame_t *held[NET_MAX_PEERS];
    uint32_t notice_budget[NET_MAX_PEERS];
    net_round_stats_t st;
    uint8_t need_rx[NET_MAX_PEERS];
    short tls_tx_want[NET_MAX_PEERS];
    short tls_rx_want[NET_MAX_PEERS];
    struct pollfd pfds[NET_MAX_PEERS];
    int pfd_map[NET_MAX_PEERS];
    uint64_t deadline_ns;
    int send_done_recorded = 0;
    size_t i;
    size_t k;

    if (net == NULL || tag == NULL) {
        return -1;
    }

    if ((extra_flags & NET_FLAG_NODELAY) == 0U) {
        if (net->emu_muted) {
            extra_flags = (uint8_t)(extra_flags | NET_FLAG_NODELAY);
        } else if (net->bw_model == NET_BW_NIC) {
            /* The stamp carries the egress departure time. */
            extra_flags = (uint8_t)(extra_flags | NET_FLAG_TSTAMP);
            if (!net->sender_clock) {
                extra_flags = (uint8_t)(extra_flags | NET_FLAG_RELSTAMP);
            }
        } else if (net->sender_clock) {
            extra_flags = (uint8_t)(extra_flags | NET_FLAG_TSTAMP);
        }
    }

    memset(&st, 0, sizeof(st));
    st.tag = *tag;
    st.start_ns = net_now_ns();
    deadline_ns =
        (abs_deadline_ns != 0ULL)
            ? abs_deadline_ns
            : st.start_ns + (uint64_t)net->io_timeout_ms * 1000000ULL;
    memset(held, 0, sizeof(held));
    for (i = 0U; i < NET_MAX_PEERS; i++) {
        notice_budget[i] = NET_NOTICE_BUDGET;
    }
    last_tx_progress = st.start_ns;
    if (slot_out != NULL) {
        memset(slot_out, NET_SLOT_UNDECIDED, net->n);
    }

    memset(need_rx, 0, sizeof(need_rx));
    memset(tls_tx_want, 0, sizeof(tls_tx_want));
    memset(tls_rx_want, 0, sizeof(tls_rx_want));
    memset(net->last_fault_kind, 0, sizeof(net->last_fault_kind));

    /*
     * Frames enter the egress queue in the order self + 1, self + 2, ...
     * (mod n), all handed over at `st.start_ns`.
     */
    for (k = 1U; k < net->n; k++) {
        int do_send;
        int do_recv;
        i = (net->self_idx + k) % net->n;
        do_send = (send_mask == NULL) ? 1 : (send_mask[i] != 0U);
        do_recv = (recv_mask == NULL) ? 1 : (recv_mask[i] != 0U);
        if (slot_out != NULL && net->peers[i].fd < 0) {
            /* No frame can arrive from this peer. */
            if (do_recv) {
                if (recv_bufs_out == NULL || recv_lens_out == NULL) {
                    return -1;
                }
                recv_bufs_out[i] = NULL;
                recv_lens_out[i] = 0U;
                slot_out[i] = NET_SLOT_MISSING;
            }
            continue;
        }
        if (slot_out == NULL && net->omit_faulty &&
            (net->faulty[i] != 0U || net->peers[i].fd < 0)) {
            net->faulty[i] = 1U;
            if (do_recv) {
                if (recv_bufs_out == NULL || recv_lens_out == NULL) {
                    return -1;
                }
                recv_bufs_out[i] = NULL;
                recv_lens_out[i] = 0U;
            }
            continue;
        }
        if (net->peers[i].fd < 0) {
            return -1;
        }

        if (do_send) {
            const uint8_t *pbuf =
                (send_bufs != NULL) ? send_bufs[i] : NULL;
            size_t plen = (send_lens != NULL) ? send_lens[i] : 0U;
            if (plen > 0U && pbuf == NULL) {
                return -1;
            }
            {
                uint64_t stamp = net_now_ns();
                if ((extra_flags & NET_FLAG_NODELAY) == 0U &&
                    net->bw_model == NET_BW_NIC) {
                    uint64_t depart =
                        nic_egress(net, st.start_ns,
                                   (uint64_t)(NET_FRAME_HDR_BYTES + plen));
                    stamp = ((extra_flags & NET_FLAG_RELSTAMP) != 0U)
                                ? depart - st.start_ns
                                : depart;
                }
                int qrc =
                    (slot_out != NULL &&
                     net->peers[i].tx_len - net->peers[i].tx_pos >
                         NET_TX_ADMIT_BYTES)
                        ? -2
                        : queue_tx_frame(&net->peers[i], net->self_id, tag,
                                         pbuf, plen, extra_flags, stamp);
                if (qrc == -2 && slot_out != NULL) {
                    /* The peer reads nothing: admit no more bytes. */
                    net->quota_drops++;
                    plen = 0U;
                    do_send = 0;
                } else if (qrc != 0) {
                    return -1;
                }
            }
            if (do_send) {
                st.payload_bytes_sent += (uint64_t)plen;
                st.wire_bytes_sent +=
                    (uint64_t)(NET_FRAME_HDR_BYTES + plen);
            }
            if (count_bytes && do_send) {
                net->peers[i].payload_bytes_sent += (uint64_t)plen;
                net->peers[i].wire_bytes_sent +=
                    (uint64_t)(NET_FRAME_HDR_BYTES + plen);
            }
        }

        if (do_recv) {
            if (recv_bufs_out == NULL || recv_lens_out == NULL) {
                return -1;
            }
            recv_bufs_out[i] = NULL;
            recv_lens_out[i] = 0U;
            need_rx[i] = 1U;
        }
    }

    /* Initial non-blocking write pass to get all frames onto the wire
     * ASAP. */
    for (i = 0U; i < net->n; i++) {
        if (i == net->self_idx) {
            continue;
        }
        if SKIP_FAULTY (i) {
            continue;
        }
        if (flush_peer_tx(&net->peers[i], &tls_tx_want[i]) != 0 &&
            round_fault(
                net, i, need_rx,
                net->peers[i].peer_eof ? NET_FAULT_EOF : NET_FAULT_IO, 1,
                slot_out) != 0) {
            return -1;
        }
    }
    /*
     * NIC model: read everything already waiting in the sockets before
     * the ingress queue serves frames, so that frames received while this
     * party was computing are ordered by arrival time.
     */
    if (net->bw_model == NET_BW_NIC) {
        for (i = 0U; i < net->n; i++) {
            if (i != net->self_idx && !SKIP_FAULTY(i) &&
                drain_peer_rx(net, &net->peers[i], &tls_rx_want[i]) != 0 &&
                round_fault(
                    net, i, need_rx,
                    net->peers[i].peer_eof ? NET_FAULT_EOF : NET_FAULT_IO,
                    0, slot_out) != 0) {
                return -1;
            }
        }
    }

    for (;;) {
        int all_sent = 1;
        int any_need_sock_rx = 0;
        int any_pending_rx = 0;
        uint64_t min_wait_ns = UINT64_MAX;
        uint64_t now = net_now_ns();
        size_t nfds = 0U;
        uint64_t wait_total_ns;
        int timeout_ms;
        int prc;
        int at_deadline = 0;

        if (now >= deadline_ns && slot_out != NULL) {
            /* Read what reached the sockets before the slots are judged.
             */
            at_deadline = 1;
            for (i = 0U; i < net->n; i++) {
                if (i != net->self_idx && need_rx[i] &&
                    drain_peer_rx(net, &net->peers[i], &tls_rx_want[i]) !=
                        0) {
                    (void)round_fault(net, i, need_rx, NET_FAULT_IO, 0,
                                      slot_out);
                }
            }
            /* Judge the frames just read against a fresh clock. */
            now = net_now_ns();
        } else if (now >= deadline_ns) {
            /* Record timeout blame on all peers still owing rx or tx. */
            for (i = 0U; i < net->n; i++) {
                if (i != net->self_idx && !SKIP_FAULTY(i) &&
                    (need_rx[i] != 0U ||
                     net->peers[i].tx_pos < net->peers[i].tx_len)) {
                    (void)peer_fault(net, i, need_rx, NET_FAULT_TIMEOUT);
                }
            }
            if (!net->omit_faulty) {
                return -1;
            }
            break;
        }
        if (net->bw_model == NET_BW_NIC) {
            ingress_advance(net, now);
        }

#ifdef SIEVE_ENABLE_TLS
        if (net->tls_active) {
            for (i = 0U; i < net->n; i++) {
                if (i != net->self_idx && net->peers[i].ssl != NULL &&
                    SSL_pending((SSL *)net->peers[i].ssl) > 0) {
                    if (drain_peer_rx(net, &net->peers[i],
                                      &tls_rx_want[i]) != 0 &&
                        round_fault(net, i, need_rx,
                                    net->peers[i].peer_eof ? NET_FAULT_EOF
                                                           : NET_FAULT_IO,
                                    0, slot_out) != 0) {
                        return -1;
                    }
                }
            }
        }
#endif

        for (i = 0U; i < net->n; i++) {
            net_peer_conn_t *pc = &net->peers[i];
            if (i == net->self_idx || SKIP_FAULTY(i)) {
                continue;
            }
            if (pc->tx_pos < pc->tx_len &&
                (slot_out == NULL ||
                 pc->tx_len - pc->tx_pos <= NET_TX_ADMIT_BYTES)) {
                all_sent = 0;
            }
            if (!need_rx[i]) {
                continue;
            }
            if (net->has_slot_ops || slot_out != NULL) {
                net_rx_frame_t *hit = NULL;
                int sr = scan_peer_rx(net, i, tag, slot_out != NULL, now,
                                      &min_wait_ns, held[i],
                                      &notice_budget[i], &hit);
                if (sr == SCAN_DATA && slot_out != NULL &&
                    net->slot_ops.decided != NULL &&
                    !net->slot_ops.decided(net->slot_ops.arg, i, tag,
                                           hit->data, hit->payload_len)) {
                    /* Some part of the frame waits for a notice. */
                    held[i] = hit;
                    sr = SCAN_IDLE;
                } else if (sr == SCAN_HELD) {
                    hit = held[i];
                    held[i] = NULL;
                    sr = SCAN_DATA;
                }
                if (sr == SCAN_DATA) {
                    deliver_frame(net, pc, i, hit, count_bytes, &st,
                                  recv_bufs_out, recv_lens_out);
                    need_rx[i] = 0U;
                    if (slot_out != NULL) {
                        slot_out[i] = NET_SLOT_DATA;
                    }
                } else if (sr == SCAN_NOTICED) {
                    need_rx[i] = 0U;
                    slot_out[i] = NET_SLOT_NOTICED;
                } else if (sr == SCAN_LOST) {
                    need_rx[i] = 0U;
                    slot_out[i] = NET_SLOT_MALFORMED;
                } else if (sr == SCAN_TAG) {
                    if (peer_fault(net, i, need_rx, NET_FAULT_TAG) != 0) {
                        free_held(held, net->n);
                        return -1;
                    }
                } else if (sr == SCAN_TIMED) {
                    any_pending_rx = 1;
                } else if (pc->peer_eof) {
                    if (slot_out == NULL) {
                        if (peer_fault(net, i, need_rx, NET_FAULT_EOF) !=
                            0) {
                            return -1;
                        }
                    } else if (held[i] != NULL) {
                        /* No notice can follow the end of the stream. */
                        deliver_frame(net, pc, i, held[i], count_bytes,
                                      &st, recv_bufs_out, recv_lens_out);
                        held[i] = NULL;
                        need_rx[i] = 0U;
                        slot_out[i] = NET_SLOT_DATA;
                    } else {
                        record_fault_kind(net, i, NET_FAULT_EOF);
                        need_rx[i] = 0U;
                        slot_out[i] = NET_SLOT_MISSING;
                    }
                } else {
                    any_need_sock_rx = 1;
                    any_pending_rx = 1;
                }
                continue;
            }
            if (pc->rx_head != NULL) {
                net_rx_frame_t *f = pc->rx_head;
                if (f->tag.session_id != tag->session_id ||
                    f->tag.attempt_id != tag->attempt_id ||
                    f->tag.round_id != tag->round_id) {
                    if (peer_fault(net, i, need_rx, NET_FAULT_TAG) != 0) {
                        return -1;
                    }
                    continue;
                }
                if (f->committed && now >= f->ready_ns) {
                    pc->rx_head = f->next;
                    pc->rx_queued -= sizeof(*f) + f->payload_len;
                    if (pc->rx_head == NULL) {
                        pc->rx_tail = NULL;
                    }
                    deliver_frame(net, pc, i, f, count_bytes, &st,
                                  recv_bufs_out, recv_lens_out);
                    need_rx[i] = 0U;
                } else {
                    uint64_t rem =
                        (f->ready_ns > now) ? f->ready_ns - now : 0ULL;
                    if (rem < min_wait_ns) {
                        min_wait_ns = rem;
                    }
                    any_pending_rx = 1;
                }
            } else {
                if (pc->peer_eof) {
                    if (peer_fault(net, i, need_rx, NET_FAULT_EOF) != 0) {
                        return -1;
                    }
                    continue;
                }
                any_need_sock_rx = 1;
                any_pending_rx = 1;
            }
        }

        if (at_deadline) {
            /* Slots still undecided after the final read are missing. */
            for (i = 0U; i < net->n; i++) {
                if (i == net->self_idx || !need_rx[i]) {
                    continue;
                }
                if (held[i] != NULL) {
                    deliver_frame(net, &net->peers[i], i, held[i],
                                  count_bytes, &st, recv_bufs_out,
                                  recv_lens_out);
                    held[i] = NULL;
                    slot_out[i] = NET_SLOT_DATA;
                } else {
                    record_fault_kind(net, i, NET_FAULT_TIMEOUT);
                    slot_out[i] = NET_SLOT_MISSING;
                }
                need_rx[i] = 0U;
            }
            break;
        }
        if (all_sent && !send_done_recorded) {
            st.send_done_ns = net_now_ns();
            send_done_recorded = 1;
        }

        /* A per-slot round ends once every slot it reads is decided and
         * its own frames are written, except to peers that take no bytes:
         * a peer above the admission bound, or one whose connection made
         * no progress for NET_TX_STALL_NS. Their bytes stay queued for
         * later exchanges, so such a peer delays only its own slots. */
        if (!any_pending_rx &&
            (all_sent || (slot_out != NULL &&
                          now - last_tx_progress > NET_TX_STALL_NS))) {
            break;
        }
        if (slot_out != NULL && !all_sent) {
            /* Wake up when the write-stall cutoff passes. Once it has
             * passed, the stalled peer no longer holds the round, so the
             * wait is bounded only by socket events, timed releases and
             * the deadline; clamping it here would busy-wait. */
            const uint64_t stall_end = last_tx_progress + NET_TX_STALL_NS;
            if (stall_end > now && stall_end - now + 1ULL < min_wait_ns) {
                min_wait_ns = stall_end - now + 1ULL;
            }
        }

        /*
         * Wait for socket events or the earliest emulated delivery time,
         * whichever comes first, never past the round deadline. With
         * ppoll the timeout has nanosecond resolution, so a timed release
         * fires on time and waiting costs one wakeup; the previous scheme
         * (5 ms sleep slices when only timed releases are pending, poll
         * with a millisecond timeout otherwise) is kept behind
         * SIEVE_NET_WAIT_PLAIN=1.
         */
        wait_total_ns = UINT64_MAX;
        if (!net_wait_plain()) {
            uint64_t rem_deadline = deadline_ns - now;
            wait_total_ns =
                (min_wait_ns < rem_deadline) ? min_wait_ns : rem_deadline;
            timeout_ms = 0;
        } else if (all_sent && !any_need_sock_rx &&
                   min_wait_ns != UINT64_MAX) {
            uint64_t sleep_ns =
                (min_wait_ns > 5000000ULL) ? 5000000ULL : min_wait_ns;
            struct timespec req;
            req.tv_sec = (time_t)(sleep_ns / 1000000000ULL);
            req.tv_nsec = (long)(sleep_ns % 1000000000ULL);
            {
                uint64_t t_s = net_now_ns();
                (void)nanosleep(&req, NULL);
                g_net_io.sleep_calls++;
                g_net_io.sleep_ns += net_now_ns() - t_s;
            }
            timeout_ms = 0;
        } else {
            uint64_t rem_deadline = deadline_ns - now;
            uint64_t wait_ns =
                (min_wait_ns < rem_deadline) ? min_wait_ns : rem_deadline;
            uint64_t wait_ms = (wait_ns + 999999ULL) / 1000000ULL;
            timeout_ms =
                (wait_ms > (uint64_t)INT_MAX) ? INT_MAX : (int)wait_ms;
        }

        for (i = 0U; i < net->n; i++) {
            net_peer_conn_t *pc = &net->peers[i];
            short ev = 0;
            pfd_map[i] = -1;
            if (i == net->self_idx || SKIP_FAULTY(i)) {
                continue;
            }
            if (!pc->peer_eof && pc->rx_queued < NET_RX_QUOTA_BYTES) {
                ev |= POLLIN;
            }
            if (pc->tx_pos < pc->tx_len) {
                ev |= (tls_tx_want[i] != 0) ? tls_tx_want[i] : POLLOUT;
            }
            if (tls_rx_want[i] != 0) {
                ev |= tls_rx_want[i];
            }
            if (ev == 0) {
                continue;
            }
            pfd_map[i] = (int)nfds;
            pfds[nfds].fd = pc->fd;
            pfds[nfds].events = ev;
            pfds[nfds].revents = 0;
            nfds++;
        }

        {
            uint64_t t_p = net_now_ns();
            if (wait_total_ns != UINT64_MAX) {
                prc = net_poll_ns(pfds, (nfds_t)nfds, wait_total_ns);
                timeout_ms = (wait_total_ns == 0ULL) ? 0 : 1;
            } else {
                prc = poll(pfds, (nfds_t)nfds, timeout_ms);
            }
            g_net_io.poll_ns += net_now_ns() - t_p;
            g_net_io.poll_calls++;
            if (timeout_ms == 0) {
                g_net_io.poll_zero++;
            }
            if (prc == 0) {
                g_net_io.poll_empty++;
            }
        }
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            free_held(held, net->n);
            return -1;
        }

        for (i = 0U; i < net->n; i++) {
            int idx = pfd_map[i];
            short rev;
            if (i == net->self_idx || idx < 0) {
                continue;
            }
            rev = pfds[idx].revents;
            if ((rev & POLLNVAL) != 0) {
                if (round_fault(net, i, need_rx, NET_FAULT_IO, 0,
                                slot_out) != 0 ||
                    round_fault(net, i, need_rx, NET_FAULT_IO, 1,
                                slot_out) != 0) {
                    return -1;
                }
                continue;
            }
            if ((rev & (POLLIN | POLLHUP | POLLERR)) != 0 ||
                (net->peers[i].tx_pos < net->peers[i].tx_len &&
                 tls_tx_want[i] == POLLIN)) {
                if (drain_peer_rx(net, &net->peers[i], &tls_rx_want[i]) !=
                        0 &&
                    round_fault(net, i, need_rx,
                                net->peers[i].peer_eof ? NET_FAULT_EOF
                                                       : NET_FAULT_IO,
                                0, slot_out) != 0) {
                    return -1;
                }
            }
            if (net->peers[i].tx_pos < net->peers[i].tx_len &&
                ((rev & POLLOUT) != 0 ||
                 (tls_tx_want[i] == POLLIN && (rev & POLLIN) != 0))) {
                const size_t before =
                    net->peers[i].tx_len - net->peers[i].tx_pos;
                if (flush_peer_tx(&net->peers[i], &tls_tx_want[i]) != 0 &&
                    round_fault(net, i, need_rx,
                                net->peers[i].peer_eof ? NET_FAULT_EOF
                                                       : NET_FAULT_IO,
                                1, slot_out) != 0) {
                    return -1;
                }
                if (net->peers[i].tx_len - net->peers[i].tx_pos < before) {
                    last_tx_progress = net_now_ns();
                }
            }
        }
    }

    st.end_ns = net_now_ns();
    if (!send_done_recorded) {
        st.send_done_ns = st.end_ns;
    }

    if (count_bytes) {
        net->total_payload_sent += st.payload_bytes_sent;
        net->total_wire_sent += st.wire_bytes_sent;
        net->total_payload_recv += st.payload_bytes_recv;
        net->total_wire_recv += st.wire_bytes_recv;
        net->last_round = st;
    }
    if (stats_out != NULL) {
        *stats_out = st;
    }
    return 0;
}
#undef SKIP_FAULTY

int net_round_exchange(net_ctx_t *net, const net_round_tag_t *tag,
                       const uint8_t *send_mask,
                       const uint8_t *const *send_bufs,
                       const size_t *send_lens, const uint8_t *recv_mask,
                       const uint8_t **recv_bufs_out,
                       size_t *recv_lens_out, net_round_stats_t *stats_out)
{
    return round_exchange_internal(
        net, tag, send_mask, send_bufs, send_lens, recv_mask,
        recv_bufs_out, recv_lens_out, 0U, 1, NULL, 0ULL, stats_out);
}

int net_round_exchange_slots(
    net_ctx_t *net, const net_round_tag_t *tag, uint64_t deadline_ns,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint8_t *slot_out, net_round_stats_t *stats_out)
{
    if (slot_out == NULL || recv_bufs_out == NULL ||
        recv_lens_out == NULL) {
        return -1;
    }
    return round_exchange_internal(net, tag, send_mask, send_bufs,
                                   send_lens, recv_mask, recv_bufs_out,
                                   recv_lens_out, 0U, 1, slot_out,
                                   deadline_ns, stats_out);
}

int net_round_broadcast_slots(
    net_ctx_t *net, const net_round_tag_t *tag, uint64_t deadline_ns,
    const uint8_t *send_mask, const uint8_t *send_buf, size_t send_len,
    const uint8_t *recv_mask, const uint8_t **recv_bufs_out,
    size_t *recv_lens_out, uint8_t *slot_out, net_round_stats_t *stats_out)
{
    const uint8_t *send_bufs[NET_MAX_PEERS];
    size_t send_lens[NET_MAX_PEERS];
    size_t i;
    int rc;

    if (net == NULL || tag == NULL) {
        return -1;
    }
    for (i = 0U; i < net->n; i++) {
        send_bufs[i] = send_buf;
        send_lens[i] = send_len;
    }
    rc = net_round_exchange_slots(
        net, tag, deadline_ns, send_mask, send_bufs, send_lens, recv_mask,
        recv_bufs_out, recv_lens_out, slot_out, stats_out);
    if (rc == 0 && (recv_mask == NULL || recv_mask[net->self_idx] != 0U)) {
        recv_bufs_out[net->self_idx] = send_buf;
        recv_lens_out[net->self_idx] = send_len;
        slot_out[net->self_idx] = NET_SLOT_DATA;
    }
    return rc;
}

int net_barrier(net_ctx_t *net, uint64_t barrier_id)
{
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    net_round_tag_t tag;

    if (net == NULL) {
        return -1;
    }
    if (net->n <= 1U) {
        return 0;
    }
    tag.session_id = barrier_id;
    tag.attempt_id = UINT32_MAX;
    tag.round_id = UINT16_MAX;
    return round_exchange_internal(net, &tag, NULL, NULL, NULL, NULL,
                                   rx_ptrs, rx_lens, NET_FLAG_NODELAY, 0,
                                   NULL, 0ULL, NULL);
}

int net_round_broadcast(net_ctx_t *net, const net_round_tag_t *tag,
                        const uint8_t *send_mask, const uint8_t *send_buf,
                        size_t send_len, const uint8_t *recv_mask,
                        const uint8_t **recv_bufs_out,
                        size_t *recv_lens_out,
                        net_round_stats_t *stats_out)
{
    const uint8_t *send_bufs[NET_MAX_PEERS];
    size_t send_lens[NET_MAX_PEERS];
    size_t i;
    int rc;

    if (net == NULL || tag == NULL) {
        return -1;
    }
    for (i = 0U; i < net->n; i++) {
        send_bufs[i] = send_buf;
        send_lens[i] = send_len;
    }

    rc = net_round_exchange(net, tag, send_mask, send_bufs, send_lens,
                            recv_mask, recv_bufs_out, recv_lens_out,
                            stats_out);
    if (rc == 0 && recv_bufs_out != NULL && recv_lens_out != NULL &&
        (recv_mask == NULL || recv_mask[net->self_idx] != 0U)) {
        recv_bufs_out[net->self_idx] = send_buf;
        recv_lens_out[net->self_idx] = send_len;
    }
    return rc;
}
