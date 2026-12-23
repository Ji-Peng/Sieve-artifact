/*
 * Real-socket fault-injection and per-round deadline tests across Abort
 * mode (n=3, t=1), Robust Mode A3 (n=5, t=1), and Robust Mode B5 (n=4,
 * t=1):
 *   1. Abrupt socket close before Round 1.
 *   2. Silent connected peer (stalls up to --round-timeout-ms, never 60
 * s).
 *   3. Malformed share (out-of-range 0xFF share payload).
 *   4. Wrong round tag (mismatched round_id in frame header).
 *   5. Straggler below the deadline (delayed peer < round_timeout_ms).
 *
 * Verifies that:
 *   - Robust modes A3 and B5 treat omitted/faulty peers via Reed-Solomon
 *     decoding, record blame on deviating peers (and zero blame on honest
 *     stragglers), and still produce valid FIPS 204 ML-DSA signatures.
 *   - Abort mode reports timeouts/closes/tag-mismatches/malformed-shares
 *     as aborts with blame on the faulty party, while succeeding when a
 *     straggler arrives before the per-round deadline.
 *   - Prints wall-clock time-to-output / time-to-abort for every scenario.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "mpc/mpc.h"
#include "net/net.h"
#include "protocol/protocol.h"
#include "sieve_wipe.h"
#include "test_util.h"

#define FAULT_WAVE_K 16U
#define FAULT_MAX_WAVES 4U
#define FAULT_POOL_LEN (FAULT_WAVE_K * FAULT_MAX_WAVES)
#define FAULT_ROUND_TIMEOUT_MS 160U
#define FAULT_STRAGGLER_DELAY_MS 45U

#define MAX_MSG_BYTES                             \
    ((SIEVE_R1_MSG_BYTES > SIEVE_B5_R5_MSG_BYTES) \
         ? SIEVE_R1_MSG_BYTES                     \
         : SIEVE_B5_R5_MSG_BYTES)

typedef enum {
    FAULT_ABRUPT_CLOSE = 0,
    FAULT_SILENT_PEER = 1,
    FAULT_MALFORMED_SHARE = 2,
    FAULT_WRONG_TAG = 3,
    FAULT_STRAGGLER_BELOW_DEADLINE = 4
} fault_scenario_t;

typedef struct {
    int outcome; /* 1 = signature output, -1 = abort */
    double elapsed_ms;
    uint8_t blamed_mask[SHAMIR_MAX_PARTIES];
    uint8_t sig[MLDSA_CRYPTO_BYTES];
} party_report_t;

static void sleep_ms(uint32_t ms)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000U);
    ts.tv_nsec = (long)(ms % 1000U) * 1000000L;
    (void)nanosleep(&ts, NULL);
}

/*
 * Free loopback ports below the usual ephemeral range (outgoing
 * connections of concurrently running tests draw their source ports from
 * that range), starting at a per-process offset; each is checked by
 * binding it.
 */
static void pick_ports(uint16_t *ports, size_t count)
{
    static unsigned int next = 0U;
    size_t got = 0U;
    unsigned int tries = 0U;

    TEST_ASSERT(count <= 16U, "port bound");
    if (next == 0U) {
        next = 20000U + ((unsigned int)getpid() * 7919U +
                         (unsigned int)time(NULL)) %
                            11000U;
    }
    while (got < count && tries < 4000U) {
        struct sockaddr_in sin;
        socklen_t slen = (socklen_t)sizeof(sin);
        int one = 1;
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        TEST_ASSERT(fd >= 0, "socket");
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = htons((uint16_t)next);
        if (bind(fd, (struct sockaddr *)&sin, slen) == 0) {
            ports[got++] = (uint16_t)next;
        }
        close(fd);
        next = (next + 1U >= 31000U) ? 20000U : next + 1U;
        tries++;
    }
    TEST_ASSERT(got == count, "free loopback ports");
}

static int write_exact_fd(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0U;
    while (off < len) {
        ssize_t nw = write(fd, p + off, len - off);
        if (nw > 0) {
            off += (size_t)nw;
            continue;
        }
        if (nw < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
    return 0;
}

static int read_exact_fd(int fd, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0U;
    while (off < len) {
        ssize_t nr = read(fd, p + off, len - off);
        if (nr > 0) {
            off += (size_t)nr;
            continue;
        }
        if (nr < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
    return 0;
}

static const char *mode_label(sieve_online_mode_t mode)
{
    if (mode == SIEVE_MODE_ROBUST_A3) {
        return "robust-A3";
    }
    if (mode == SIEVE_MODE_ROBUST_B5) {
        return "robust-B5";
    }
    return "abort";
}

static const char *fault_label(fault_scenario_t sc)
{
    switch (sc) {
        case FAULT_ABRUPT_CLOSE:
            return "abrupt-close";
        case FAULT_SILENT_PEER:
            return "silent-peer";
        case FAULT_MALFORMED_SHARE:
            return "malformed-share";
        case FAULT_WRONG_TAG:
            return "wrong-tag";
        case FAULT_STRAGGLER_BELOW_DEADLINE:
        default:
            return "straggler-below-deadline";
    }
}

static size_t round_msg_len(sieve_online_mode_t mode, size_t r_idx)
{
    if (mode == SIEVE_MODE_ROBUST_B5) {
        static const size_t b5_lens[5] = {
            SIEVE_B5_R1_MSG_BYTES, SIEVE_B5_R2_MSG_BYTES,
            SIEVE_B5_R3_MSG_BYTES, SIEVE_B5_R4_MSG_BYTES,
            SIEVE_B5_R5_MSG_BYTES};
        return b5_lens[r_idx];
    }
    if (r_idx == 0U) {
        return SIEVE_R1_MSG_BYTES;
    }
    if (r_idx == 1U) {
        return SIEVE_R2_MSG_BYTES;
    }
    return SIEVE_R3_MSG_BYTES;
}

static int proto_round_send(sieve_online_mode_t mode, size_t r_idx,
                            sieve_online_state_t *st,
                            const sieve_party_key_t *key,
                            sieve_presig_bundle_t *b,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            uint8_t *out)
{
    if (mode == SIEVE_MODE_ABORT) {
        if (r_idx == 0U) {
            return sieve_online_round1_send(st, key, b, sid, pid, mu, out);
        }
        if (r_idx == 1U) {
            return sieve_online_round2_send(st, b, out);
        }
        return sieve_online_round3_send(st, out);
    }
    if (mode == SIEVE_MODE_ROBUST_A3) {
        if (r_idx == 0U) {
            return sieve_online_a3_round1_send(st, key, b, sid, pid, mu,
                                               out);
        }
        if (r_idx == 1U) {
            return sieve_online_a3_round2_send(st, b, out);
        }
        return sieve_online_a3_round3_send(st, out);
    }
    switch (r_idx) {
        case 0U:
            return sieve_online_b5_round1_send(st, key, b, sid, pid, mu,
                                               out);
        case 1U:
            return sieve_online_b5_round2_send(st, b, out);
        case 2U:
            return sieve_online_b5_round3_send(st, b, out);
        case 3U:
            return sieve_online_b5_round4_send(st, b, out);
        default:
            return sieve_online_b5_round5_send(st, b, out);
    }
}

static int proto_round_recv(sieve_online_mode_t mode, size_t r_idx,
                            sieve_online_state_t *st,
                            const sieve_party_key_t *key,
                            const sieve_presig_bundle_t *b,
                            const uint8_t *const *ptrs, const size_t *lens,
                            uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    if (mode == SIEVE_MODE_ABORT) {
        if (r_idx == 0U) {
            return sieve_online_round1_recv(st, key, ptrs, lens);
        }
        if (r_idx == 1U) {
            return sieve_online_round2_recv(st, key, b, ptrs, lens);
        }
        return sieve_online_round3_recv(st, key, ptrs, lens, sig_out);
    }
    if (mode == SIEVE_MODE_ROBUST_A3) {
        if (r_idx == 0U) {
            return sieve_online_a3_round1_recv(st, key, ptrs, lens);
        }
        if (r_idx == 1U) {
            return sieve_online_a3_round2_recv(st, key, b, ptrs, lens);
        }
        return sieve_online_a3_round3_recv(st, key, ptrs, lens, sig_out);
    }
    switch (r_idx) {
        case 0U:
            return sieve_online_b5_round1_recv(st, key, ptrs, lens);
        case 1U:
            return sieve_online_b5_round2_recv(st, key, ptrs, lens);
        case 2U:
            return sieve_online_b5_round3_recv(st, key, b, ptrs, lens);
        case 3U:
            return sieve_online_b5_round4_recv(st, key, ptrs, lens);
        default:
            return sieve_online_b5_round5_recv(st, key, ptrs, lens,
                                               sig_out);
    }
}

static void test_derive_round_timeout(void)
{
    net_ctx_t net;

    memset(&net, 0, sizeof(net));
    net.n = 5U;
    net.self_idx = 0U;
    net.bw_model = NET_BW_NIC;

    /* Zero delay, unlimited bandwidth -> 200 ms base slack. */
    TEST_ASSERT(net_derive_round_timeout_ms(&net, 65536U) == 200U,
                "0 ms delay -> 200 ms round timeout");

    /* 40 ms max one-way delay -> 2 * 40 + 200 = 280 ms. */
    net.peers[1].link.delay_ns = 15ULL * 1000000ULL;
    net.peers[3].link.delay_ns = 40ULL * 1000000ULL;
    TEST_ASSERT(net_derive_round_timeout_ms(&net, 65536U) == 280U,
                "40 ms delay -> 280 ms round timeout");

    /* Add 100 Mbit/s NIC bandwidth on n=5 with 62500 B frames (5 ms ser,
     * 2 * (5 - 1) * 5 = 40 ms ser bound) -> 2 * 40 + 40 + 200 = 320 ms. */
    net.egress.bandwidth_bps = 100000000ULL;
    TEST_ASSERT(net_derive_round_timeout_ms(&net, 62500U) == 320U,
                "40 ms delay + 100 Mbit/s NIC -> 320 ms round timeout");

    printf("  derived per-round timeout formula (0ms/40ms/WAN+NIC): OK\n");
}

static int run_fault_child(const char *cfg_path, size_t self_idx,
                           const sieve_party_key_t *key,
                           sieve_presig_bundle_t *my_pool,
                           sieve_online_mode_t mode, fault_scenario_t sc,
                           const uint8_t sid[SIEVE_SID_BYTES],
                           const uint8_t mu[MLDSA_CRHBYTES], int report_fd)
{
    const size_t n = key->n;
    const size_t fault_idx = n - 1U;
    const int is_fault_peer = (self_idx == fault_idx);
    const size_t n_rounds = (mode == SIEVE_MODE_ROBUST_B5) ? 5U : 3U;
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    sieve_online_state_t *states = NULL;
    uint8_t *tx_buf = NULL;
    party_report_t rep;
    uint64_t t0_ns;
    size_t wave;
    size_t k;

    memset(&rep, 0, sizeof(rep));
    rep.outcome = -1;

    sleep_ms((uint32_t)(self_idx * 5U));
    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.connect_timeout_ms = 5000U;
    opts.io_timeout_ms = 5000U;
    if (net_init_mesh(&net, &cfg, key->party_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }

    /* Fault peer behaviours that disconnect or stall immediately. */
    if (is_fault_peer && sc == FAULT_ABRUPT_CLOSE) {
        net_free(&net);
        return 0;
    }
    if (is_fault_peer && sc == FAULT_SILENT_PEER) {
        sleep_ms(FAULT_ROUND_TIMEOUT_MS + 220U);
        net_free(&net);
        return 0;
    }

    states = (sieve_online_state_t *)sieve_alloc_aligned(FAULT_WAVE_K *
                                                         sizeof(*states));
    tx_buf = (uint8_t *)malloc((size_t)FAULT_WAVE_K * MAX_MSG_BYTES);
    if (states == NULL || tx_buf == NULL) {
        free(states);
        free(tx_buf);
        net_free(&net);
        return 5;
    }
    memset(states, 0, FAULT_WAVE_K * sizeof(*states));
    for (k = 0U; k < FAULT_WAVE_K; k++) {
        if (sieve_online_state_init(&states[k], n) != 0) {
            goto done;
        }
    }

    net_set_omit_faulty(&net, mode != SIEVE_MODE_ABORT);
    net_set_io_timeout_ms(&net, FAULT_ROUND_TIMEOUT_MS);
    t0_ns = net_now_ns();

    for (wave = 0U; wave < FAULT_MAX_WAVES && rep.outcome != 1; wave++) {
        size_t base = wave * FAULT_WAVE_K;
        int alive[FAULT_WAVE_K];
        size_t r_idx;

        for (k = 0U; k < FAULT_WAVE_K; k++) {
            alive[k] = 1;
        }

        for (r_idx = 0U; r_idx < n_rounds; r_idx++) {
            const size_t mlen = round_msg_len(mode, r_idx);
            const size_t blen = (size_t)FAULT_WAVE_K * mlen;
            const uint8_t *rx_ptrs[NET_MAX_PEERS];
            size_t rx_lens[NET_MAX_PEERS];
            const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
            size_t att_lens[SHAMIR_MAX_PARTIES];
            uint8_t spare_sig[MLDSA_CRYPTO_BYTES];
            net_round_tag_t tag;
            size_t i;

            for (k = 0U; k < FAULT_WAVE_K; k++) {
                if (!alive[k] ||
                    proto_round_send(mode, r_idx, &states[k], key,
                                     &my_pool[base + k], sid,
                                     (uint64_t)(base + k), mu,
                                     tx_buf + k * mlen) != 0) {
                    if (mode == SIEVE_MODE_ABORT) {
                        rep.outcome = -1;
                        goto record_time;
                    }
                    alive[k] = 0;
                    memset(tx_buf + k * mlen, 0xFF, mlen);
                }
            }

            /* Inject share corruption or straggler delay on fault peer. */
            if (is_fault_peer) {
                if (sc == FAULT_STRAGGLER_BELOW_DEADLINE && r_idx == 0U &&
                    wave == 0U) {
                    sleep_ms(FAULT_STRAGGLER_DELAY_MS);
                } else if (sc == FAULT_MALFORMED_SHARE) {
                    /* Corrupt the w1 share payload (R1 in abort/A3, R2 in
                     * B5) with out-of-range 0xFF bytes. */
                    if ((mode != SIEVE_MODE_ROBUST_B5 && r_idx == 0U) ||
                        (mode == SIEVE_MODE_ROBUST_B5 && r_idx == 1U)) {
                        size_t hdr_keep = (mode != SIEVE_MODE_ROBUST_B5)
                                              ? SIEVE_TAG_BYTES
                                              : 0U;
                        for (k = 0U; k < FAULT_WAVE_K; k++) {
                            memset(tx_buf + k * mlen + hdr_keep, 0xFF,
                                   mlen - hdr_keep);
                        }
                    }
                }
            }

            tag.session_id = 1ULL;
            tag.attempt_id = (uint32_t)wave;
            tag.round_id = (uint16_t)(r_idx + 1U);
            if (is_fault_peer && sc == FAULT_WRONG_TAG && r_idx == 0U) {
                tag.round_id = 77U;
            }

            if (net_round_broadcast(&net, &tag, NULL, tx_buf, blen, NULL,
                                    rx_ptrs, rx_lens, NULL) != 0) {
                for (i = 0U; i < n; i++) {
                    if (i != self_idx &&
                        net_peer_fault_kind(&net, i) != NET_FAULT_NONE) {
                        rep.blamed_mask[i] = 1U;
                    }
                }
                rep.outcome = -1;
                goto record_time;
            }

            if (is_fault_peer && sc == FAULT_WRONG_TAG) {
                /* Fault peer sent bad tag and stops. */
                net_free(&net);
                goto done;
            }

            for (i = 0U; i < n; i++) {
                if (mode == SIEVE_MODE_ABORT && rx_lens[i] != blen) {
                    rep.blamed_mask[i] = 1U;
                    rep.outcome = -1;
                    goto record_time;
                }
                if (net_peer_is_faulty(&net, i)) {
                    rep.blamed_mask[i] = 1U;
                }
            }

            for (k = 0U; k < FAULT_WAVE_K; k++) {
                int rc;
                if (!alive[k]) {
                    continue;
                }
                for (i = 0U; i < n; i++) {
                    int bad = (rx_ptrs[i] == NULL || rx_lens[i] != blen);
                    att_ptrs[i] = bad ? NULL : (rx_ptrs[i] + k * mlen);
                    att_lens[i] = bad ? 0U : mlen;
                }
                rc = proto_round_recv(
                    mode, r_idx, &states[k], key, &my_pool[base + k],
                    att_ptrs, att_lens,
                    (rep.outcome == 1) ? spare_sig : rep.sig);
                for (i = 0U; i < n; i++) {
                    rep.blamed_mask[i] |= states[k].blame.any_mask[i];
                }
                if (r_idx + 1U < n_rounds) {
                    if (rc != 0) {
                        if (mode == SIEVE_MODE_ABORT) {
                            rep.outcome = -1;
                            goto record_time;
                        }
                        alive[k] = 0;
                    }
                } else {
                    if (rc == SIEVE_SIGN_ABORT &&
                        mode == SIEVE_MODE_ABORT) {
                        rep.outcome = -1;
                        goto record_time;
                    }
                    if (rc == SIEVE_SIGN_ACCEPT && rep.outcome != 1) {
                        rep.outcome = 1;
                    }
                }
            }
        }
    }

record_time:
    rep.elapsed_ms = (double)(net_now_ns() - t0_ns) / 1e6;
    if (!is_fault_peer && report_fd >= 0) {
        (void)write_exact_fd(report_fd, &rep, sizeof(rep));
    }

done:
    if (states != NULL) {
        for (k = 0U; k < FAULT_WAVE_K; k++) {
            sieve_online_state_free(&states[k]);
        }
        free(states);
    }
    free(tx_buf);
    net_free(&net);
    return 0;
}

static void run_mode_fault_case(sieve_online_mode_t mode, size_t n,
                                size_t t, fault_scenario_t sc)
{
    uint8_t parties[SHAMIR_MAX_PARTIES];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t msg[32];
    uint8_t mu[MLDSA_CRHBYTES];
    sieve_dealer_t *dealer;
    sieve_party_key_t *keys;
    sieve_presig_bundle_t *all_p;
    uint16_t ports[8];
    char cfg_path[128];
    pid_t pids[8];
    int pipe_fds[2] = {-1, -1};
    FILE *fp;
    size_t i, m;
    size_t d_w1 = (mode == SIEVE_MODE_ROBUST_A3) ? (2U * t) : t;

    for (i = 0U; i < n; i++) {
        parties[i] = (uint8_t)(i + 1U);
    }
    memset(key_seed, (int)(0x21U + (unsigned int)mode), sizeof(key_seed));
    memset(share_seed, (int)(0x41U + (unsigned int)sc),
           sizeof(share_seed));
    memset(sid, 0x55, sizeof(sid));
    memset(msg, (int)(0x70U + (unsigned int)sc), sizeof(msg));

    dealer = (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    keys = (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    all_p = (sieve_presig_bundle_t *)calloc(n * FAULT_POOL_LEN,
                                            sizeof(*all_p));
    TEST_ASSERT(dealer != NULL && keys != NULL && all_p != NULL,
                "alloc fault fixtures");
    memset(keys, 0, n * sizeof(*keys));

    TEST_ASSERT(
        sieve_dealer_keygen_ex(dealer, keys, parties, n, t, key_seed,
                               share_seed, SHAMIR_POINTS_SEQ) == 0,
        "dealer keygen");
    TEST_ASSERT(
        sieve_compute_mu(mu, keys[0].tr, msg, sizeof(msg), NULL, 0U) == 0,
        "compute mu");

    {
        sieve_presig_bundle_t *step_b =
            (sieve_presig_bundle_t *)calloc(n, sizeof(*step_b));
        TEST_ASSERT(step_b != NULL, "alloc step_b");
        for (m = 0U; m < FAULT_POOL_LEN; m++) {
            TEST_ASSERT(sieve_dealer_presign_mode(dealer, step_b, mode,
                                                  d_w1, NULL) == 0,
                        "dealer presign mode");
            for (i = 0U; i < n; i++) {
                all_p[i * FAULT_POOL_LEN + m] = step_b[i];
            }
        }
        sieve_presig_bundles_free(step_b, n);
    }

    pick_ports(ports, n);
    snprintf(cfg_path, sizeof(cfg_path), "test_fault_cfg_%d_%ld.tmp",
             MLD_CONFIG_PARAMETER_SET, (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write fault peers.conf");
    for (i = 0U; i < n; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    TEST_ASSERT(pipe(pipe_fds) == 0, "pipe");
    fflush(stdout);

    for (i = 0U; i < n; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork fault child");
        if (pid == 0) {
            int wfd = (i == 0U) ? pipe_fds[1] : -1;
            int rc;
            close(pipe_fds[0]);
            if (wfd < 0) {
                close(pipe_fds[1]);
            }
            rc = run_fault_child(cfg_path, i, &keys[i],
                                 &all_p[i * FAULT_POOL_LEN], mode, sc, sid,
                                 mu, wfd);
            if (wfd >= 0) {
                close(wfd);
            }
            _exit(rc);
        }
        pids[i] = pid;
    }
    close(pipe_fds[1]);

    {
        party_report_t rep;
        memset(&rep, 0, sizeof(rep));
        TEST_ASSERT(read_exact_fd(pipe_fds[0], &rep, sizeof(rep)) == 0,
                    "read party 1 report");
        close(pipe_fds[0]);

        for (i = 0U; i < n; i++) {
            int st = 0;
            TEST_ASSERT(waitpid(pids[i], &st, 0) == pids[i], "waitpid");
            TEST_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0,
                        "fault child clean exit");
        }

        if (mode != SIEVE_MODE_ABORT ||
            sc == FAULT_STRAGGLER_BELOW_DEADLINE) {
            TEST_ASSERT(rep.outcome == 1,
                        "expected valid signature output");
            TEST_ASSERT(mld_sign_verify(rep.sig, msg, sizeof(msg), NULL,
                                        0U, dealer->pk, NULL) == 0,
                        "mld_sign_verify on fault-tolerant output");
            if (sc == FAULT_STRAGGLER_BELOW_DEADLINE) {
                for (i = 0U; i < n; i++) {
                    TEST_ASSERT(
                        rep.blamed_mask[i] == 0U,
                        "honest straggler below deadline unblamed");
                }
            } else {
                TEST_ASSERT(rep.blamed_mask[n - 1U] == 1U,
                            "robust mode blamed faulty peer");
                for (i = 0U; i + 1U < n; i++) {
                    TEST_ASSERT(rep.blamed_mask[i] == 0U,
                                "robust mode did not blame honest peer");
                }
            }
        } else {
            TEST_ASSERT(rep.outcome == -1, "abort mode reported abort");
            TEST_ASSERT(rep.blamed_mask[n - 1U] == 1U,
                        "abort mode blamed faulty peer");
            for (i = 0U; i + 1U < n; i++) {
                TEST_ASSERT(rep.blamed_mask[i] == 0U,
                            "abort mode did not blame honest peer");
            }
        }

        if (sc == FAULT_SILENT_PEER) {
            /* Must trigger near round_timeout_ms (160 ms), never 60 s. */
            TEST_ASSERT(rep.elapsed_ms >= 130.0 && rep.elapsed_ms < 2000.0,
                        "silent peer bounded by round_timeout_ms");
        }

        printf(
            "  [%-9s | %-24s] %s in %6.2f ms (blamed_party=%u)\n",
            mode_label(mode), fault_label(sc),
            (rep.outcome == 1) ? "OUTPUT" : "ABORT ", rep.elapsed_ms,
            rep.blamed_mask[n - 1U] ? (unsigned int)parties[n - 1U] : 0U);
    }

    (void)unlink(cfg_path);
    sieve_presig_bundles_free(all_p, n * FAULT_POOL_LEN);
    for (i = 0U; i < n; i++) {
        sieve_party_key_free(&keys[i]);
    }
    free(keys);
    sieve_dealer_free(dealer);
    free(dealer);
}

int main(void)
{
    static const fault_scenario_t scenarios[5] = {
        FAULT_ABRUPT_CLOSE, FAULT_SILENT_PEER, FAULT_MALFORMED_SHARE,
        FAULT_WRONG_TAG, FAULT_STRAGGLER_BELOW_DEADLINE};
    size_t s;

    /* A child that exits early must not kill the parent through a write
       to a closed pipe. */
    signal(SIGPIPE, SIG_IGN);
    printf("test_fault_net_%d (round_timeout_ms=%u, straggler_ms=%u):\n",
           MLD_CONFIG_PARAMETER_SET, FAULT_ROUND_TIMEOUT_MS,
           FAULT_STRAGGLER_DELAY_MS);
    sieve_set_backend(SIEVE_BACKEND_AUTO);

    test_derive_round_timeout();

    for (s = 0U; s < 5U; s++) {
        run_mode_fault_case(SIEVE_MODE_ABORT, 3U, 1U, scenarios[s]);
    }
    for (s = 0U; s < 5U; s++) {
        run_mode_fault_case(SIEVE_MODE_ROBUST_A3, 5U, 1U, scenarios[s]);
    }
    for (s = 0U; s < 5U; s++) {
        run_mode_fault_case(SIEVE_MODE_ROBUST_B5, 4U, 1U, scenarios[s]);
    }

    printf("test_fault_net_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
