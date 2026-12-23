/*
 * Unit and multi-process integration tests for the C11 networking layer
 * (`src/net/`): configuration parser, staggered full-mesh connection with
 * non-blocking retries, length-prefixed round broadcast and subset
 * exchange, byte/timestamp accounting, artificial per-link delay, the
 * WAN link model (bandwidth, jitter, FIFO order, round-trip-time matrix),
 * the per-party interface (NIC) queueing model against closed-form
 * delivery times, and optional TLS 1.3 transport.
 *
 * Real-socket timing checks are one-sided: a frame may never be delivered
 * before its model time, and may be late by at most the scheduling
 * tolerance (environment variable SIEVE_NET_TIMING_TOL_MS, default 3 ms).
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef SIEVE_ENABLE_TLS
#    include <openssl/evp.h>
#    include <openssl/pem.h>
#    include <openssl/ssl.h>
#    include <openssl/x509.h>
#    include <openssl/x509v3.h>
#endif

#include "net/net.h"
#include "net/notice.h"
#include "test_util.h"

static void sleep_ms(uint32_t ms)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000U);
    ts.tv_nsec = (long)(ms % 1000U) * 1000000L;
    (void)nanosleep(&ts, NULL);
}

static void pick_free_ports(uint16_t *ports, size_t count)
{
    int fds[16];
    size_t i;

    TEST_ASSERT(count <= 16U, "port count bound");
    for (i = 0U; i < count; i++) {
        struct sockaddr_in sin;
        socklen_t slen = (socklen_t)sizeof(sin);
        int one = 1;
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        TEST_ASSERT(fd >= 0, "socket for port reservation");
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        TEST_ASSERT(bind(fd, (struct sockaddr *)&sin, slen) == 0,
                    "bind ephemeral port");
        TEST_ASSERT(getsockname(fd, (struct sockaddr *)&sin, &slen) == 0,
                    "getsockname ephemeral port");
        ports[i] = ntohs(sin.sin_port);
        fds[i] = fd;
    }
    for (i = 0U; i < count; i++) {
        close(fds[i]);
    }
}

static void test_config_parser(void)
{
    char path[128];
    FILE *fp;
    net_config_t cfg;

    snprintf(path, sizeof(path), "test_net_cfg_%ld.tmp", (long)getpid());

    /* Valid config with comments, blank lines, and per-link delays. */
    fp = fopen(path, "w");
    TEST_ASSERT(fp != NULL, "open temp config");
    fprintf(fp, "# Peer configuration\n\n");
    fprintf(fp, "  1  127.0.0.1  21001  # leader\n");
    fprintf(fp, "2 127.0.0.1 21002\n");
    fprintf(fp, "5 localhost 21005\n");
    fprintf(fp, "delay 1 5 42\n");
    fprintf(fp, "delay 5 1 17\n");
    fprintf(fp, "delay 2 1 0.25\n");
    fclose(fp);

    TEST_ASSERT(net_config_load(&cfg, path) == 0, "load valid config");
    TEST_ASSERT(cfg.n == 3U, "parsed 3 peers");
    TEST_ASSERT(cfg.peers[0].party_id == 1U && cfg.peers[0].port == 21001U,
                "peer 0 fields");
    TEST_ASSERT(cfg.peers[2].party_id == 5U && cfg.peers[2].port == 21005U,
                "peer 2 fields");
    TEST_ASSERT(net_config_find_party(&cfg, 5U) == 2, "find party 5");
    TEST_ASSERT(net_config_find_party(&cfg, 9U) < 0, "missing party 9");
    TEST_ASSERT(cfg.has_link_delay[0][2] == 1U &&
                    cfg.link_delay_us[0][2] == 42000U,
                "link delay 1->5");
    TEST_ASSERT(cfg.has_link_delay[2][0] == 1U &&
                    cfg.link_delay_us[2][0] == 17000U,
                "link delay 5->1");
    TEST_ASSERT(cfg.link_delay_us[1][0] == 250U, "fractional link delay");

    /* Duplicate party ID must fail. */
    fp = fopen(path, "w");
    TEST_ASSERT(fp != NULL, "reopen temp config");
    fprintf(fp, "1 127.0.0.1 21001\n1 127.0.0.1 21002\n");
    fclose(fp);
    TEST_ASSERT(net_config_load(&cfg, path) != 0,
                "reject duplicate party_id");

    /* Out-of-range port must fail. */
    fp = fopen(path, "w");
    TEST_ASSERT(fp != NULL, "reopen temp config 2");
    fprintf(fp, "1 127.0.0.1 70000\n");
    fclose(fp);
    TEST_ASSERT(net_config_load(&cfg, path) != 0, "reject port > 65535");

    (void)unlink(path);
}

#define MS_NS 1000000ULL

/* Closed-form serialisation time of `bytes` at `bps`, rounded up. */
static uint64_t ser_ns(uint64_t bytes, uint64_t bps)
{
    return (bytes * 8ULL * 1000000000ULL + bps - 1ULL) / bps;
}

static void test_link_model(void)
{
    net_link_model_t m;
    net_link_state_t st;
    net_link_state_t st2;
    uint64_t t0 = 1000ULL * MS_NS;
    uint64_t prev = 0ULL;
    double sum = 0.0;
    double sum_sq = 0.0;
    size_t i;
    const size_t samples = 20000U;

    /* Burst of ten 125000-byte frames on 100 Mbit/s, 50 ms one way. */
    memset(&m, 0, sizeof(m));
    m.delay_ns = 50ULL * MS_NS;
    m.bandwidth_bps = 100000000ULL;
    net_link_state_init(&st, 1ULL, 1U, 2U);
    for (i = 0U; i < 10U; i++) {
        uint64_t r = net_link_deliver_ns(&m, &st, t0, 125000ULL);
        TEST_ASSERT(
            r == t0 + (uint64_t)(i + 1U) * 10ULL * MS_NS + 50ULL * MS_NS,
            "burst frame queues behind the previous one");
    }
    /* After the queue drains, a frame sees only its own serialisation. */
    TEST_ASSERT(
        net_link_deliver_ns(&m, &st, t0 + 500ULL * MS_NS, 1250ULL) ==
            t0 + 500ULL * MS_NS + 100000ULL + 50ULL * MS_NS,
        "idle link: serialisation plus propagation");
    /* A frame sent while the link is busy starts when it frees up. */
    net_link_state_init(&st, 1ULL, 1U, 2U);
    (void)net_link_deliver_ns(&m, &st, t0, 1250000ULL);
    TEST_ASSERT(
        net_link_deliver_ns(&m, &st, t0 + 40ULL * MS_NS, 125000ULL) ==
            t0 + 110ULL * MS_NS + 50ULL * MS_NS,
        "partially overlapping frame");

    /* Unlimited bandwidth, no jitter: pure propagation delay. */
    m.bandwidth_bps = 0ULL;
    net_link_state_init(&st, 1ULL, 1U, 2U);
    TEST_ASSERT(
        net_link_deliver_ns(&m, &st, t0, 1ULL << 26) == t0 + 50ULL * MS_NS,
        "unlimited bandwidth");

    /* Jitter: sparse frames show the configured mean and deviation. */
    m.delay_ns = 20ULL * MS_NS;
    m.jitter_ns = 5ULL * MS_NS;
    net_link_state_init(&st, 7ULL, 3U, 4U);
    for (i = 0U; i < samples; i++) {
        uint64_t ts = t0 + (uint64_t)i * 200ULL * MS_NS;
        double d =
            (double)(net_link_deliver_ns(&m, &st, ts, 100ULL) - ts) / 1e6;
        sum += d;
        sum_sq += d * d;
    }
    {
        double mean = sum / (double)samples;
        double sd = sqrt(sum_sq / (double)samples - mean * mean);
        TEST_ASSERT(fabs(mean - 20.0) < 0.2, "jitter mean");
        TEST_ASSERT(fabs(sd - 5.0) < 0.25, "jitter standard deviation");
    }

    /* Jitter on a dense burst never reorders; same seed, same times. */
    m.jitter_ns = 10ULL * MS_NS;
    m.bandwidth_bps = 1000000000ULL;
    net_link_state_init(&st, 9ULL, 5U, 6U);
    net_link_state_init(&st2, 9ULL, 5U, 6U);
    for (i = 0U; i < 5000U; i++) {
        uint64_t ts = t0 + (uint64_t)i * 100000ULL;
        uint64_t r = net_link_deliver_ns(&m, &st, ts, 1000ULL);
        TEST_ASSERT(r >= prev, "FIFO order under jitter");
        TEST_ASSERT(r == net_link_deliver_ns(&m, &st2, ts, 1000ULL),
                    "jitter is deterministic per seed");
        prev = r;
    }
    printf("  link model (burst, idle, overlap, jitter, FIFO): ok\n");
}

/*
 * One synchronous round under the NIC model, computed with the exported
 * queue functions: every sender s in `send` hands one frame of `bytes` to
 * each receiver r in `recv` (r != s) at t0[s], in the order s + 1, s + 2,
 * ... (mod n); link s -> r has one-way delay delay_ns[s][r]. Writes the
 * delivery time of the frame s -> r to out[s][r].
 */
#define SIM_MAX 128U
static uint64_t sim_delay[SIM_MAX][SIM_MAX];
static uint64_t sim_out[SIM_MAX][SIM_MAX];

static void sim_nic_round(size_t n, const uint8_t *send,
                          const uint8_t *recv, const uint64_t *t0,
                          uint64_t bytes, uint64_t bps)
{
    static uint64_t arr[SIM_MAX][SIM_MAX];
    size_t s, r, k;

    for (s = 0U; s < n; s++) {
        net_nic_queue_t eg = {bps, 0ULL};
        if (!send[s]) {
            continue;
        }
        for (k = 1U; k < n; k++) {
            r = (s + k) % n;
            if (recv[r]) {
                arr[s][r] =
                    net_nic_egress_ns(&eg, t0[s], bytes) + sim_delay[s][r];
            }
        }
    }
    for (r = 0U; r < n; r++) {
        net_nic_queue_t in = {bps, 0ULL};
        uint8_t done[SIM_MAX];
        if (!recv[r]) {
            continue;
        }
        memset(done, 0, sizeof(done));
        for (;;) {
            size_t best = SIZE_MAX;
            for (s = 0U; s < n; s++) {
                if (s != r && send[s] && !done[s] &&
                    (best == SIZE_MAX || arr[s][r] < arr[best][r])) {
                    best = s;
                }
            }
            if (best == SIZE_MAX) {
                break;
            }
            done[best] = 1U;
            sim_out[best][r] =
                net_nic_ingress_ns(&in, arr[best][r], bytes);
        }
    }
}

static void test_nic_model(void)
{
    const uint64_t t0 = 1000ULL * MS_NS;
    const uint64_t bps = 1000000000ULL;
    const uint64_t B = 125000ULL; /* 1 ms at 1 Gbit/s */
    net_nic_queue_t q;
    uint8_t send[SIM_MAX];
    uint8_t recv[SIM_MAX];
    uint64_t ts[SIM_MAX];
    size_t i, j, n;

    TEST_ASSERT(net_ser_ns(B, bps) == MS_NS, "serialisation time");
    TEST_ASSERT(net_ser_ns(1ULL, 3ULL) == 2666666667ULL,
                "serialisation rounds up");

    /* Egress: a burst to 8 peers leaves one serialisation apart. */
    q.bandwidth_bps = bps;
    q.busy_until_ns = 0ULL;
    for (i = 1U; i <= 8U; i++) {
        TEST_ASSERT(net_nic_egress_ns(&q, t0, B) == t0 + i * MS_NS,
                    "egress burst: k-th frame departs at t0 + k * B/R");
    }
    TEST_ASSERT(net_nic_egress_ns(&q, t0 + 100ULL * MS_NS, B) ==
                    t0 + 101ULL * MS_NS,
                "egress idle again");

    /* Ingress: 8 frames arriving together are received B/R apart; a
     * frame arriving after the queue drained is not delayed. */
    q.busy_until_ns = 0ULL;
    for (i = 1U; i <= 8U; i++) {
        TEST_ASSERT(net_nic_ingress_ns(&q, t0, B) ==
                        t0 + (uint64_t)(i - 1U) * MS_NS,
                    "ingress incast: k-th frame at a + (k - 1) * B/R");
    }
    TEST_ASSERT(net_nic_ingress_ns(&q, t0 + 50ULL * MS_NS, B) ==
                    t0 + 50ULL * MS_NS,
                "ingress idle again");
    /* A single flow is serialised once (egress), not twice. */
    {
        net_nic_queue_t eg = {bps, 0ULL};
        net_nic_queue_t in = {bps, 0ULL};
        for (i = 1U; i <= 5U; i++) {
            uint64_t a = net_nic_egress_ns(&eg, t0, B) + 20ULL * MS_NS;
            TEST_ASSERT(net_nic_ingress_ns(&in, a, B) ==
                            t0 + 20ULL * MS_NS + i * MS_NS,
                        "single flow: t0 + d + k * B/R");
        }
    }
    /* Zero bandwidth: no queueing at all. */
    q.bandwidth_bps = 0ULL;
    q.busy_until_ns = 0ULL;
    TEST_ASSERT(net_nic_egress_ns(&q, t0, 1ULL << 26) == t0 &&
                    net_nic_ingress_ns(&q, t0, 1ULL << 26) == t0,
                "unlimited interface");

    /* All-to-all among n = 127 parties with one-way delay d: with the
     * rotated egress order no ingress queue builds up, and the frame from
     * s to r = s + k arrives at t0 + k * B/R + d, so a round takes
     * (n - 1) * B/R + d. The per-link model would give B/R + d. */
    n = 127U;
    for (i = 0U; i < n; i++) {
        send[i] = 1U;
        recv[i] = 1U;
        ts[i] = t0;
        for (j = 0U; j < n; j++) {
            sim_delay[i][j] = 40ULL * MS_NS;
        }
    }
    sim_nic_round(n, send, recv, ts, B, bps);
    for (i = 0U; i < n; i++) {
        for (j = 1U; j < n; j++) {
            TEST_ASSERT(sim_out[i][(i + j) % n] ==
                            t0 + (uint64_t)j * MS_NS + 40ULL * MS_NS,
                        "all-to-all: t0 + k * B/R + d");
        }
    }

    /* Incast to a leader (party 0) over links with delays 1, 2, ..., m ms
     * and B/R = 2 ms: frame j arrives at t0 + 2 + j ms and is received at
     * t0 + 1 + 2j ms, since the ingress queue is the bottleneck. */
    n = 9U;
    memset(send, 0, sizeof(send));
    memset(recv, 0, sizeof(recv));
    recv[0] = 1U;
    for (i = 1U; i < n; i++) {
        send[i] = 1U;
        sim_delay[i][0] = (uint64_t)i * MS_NS;
    }
    sim_nic_round(n, send, recv, ts, 2U * B, bps);
    for (i = 1U; i < n; i++) {
        TEST_ASSERT(
            sim_out[i][0] == t0 + MS_NS + 2ULL * (uint64_t)i * MS_NS,
            "incast with staggered delays");
    }

    /* Fan-out from party 0 to m peers at distance 30 ms: k-th peer in
     * rotated order receives at t0 + k * B/R + 30 ms. */
    memset(send, 0, sizeof(send));
    memset(recv, 1, sizeof(recv));
    send[0] = 1U;
    for (i = 1U; i < n; i++) {
        sim_delay[0][i] = 30ULL * MS_NS;
    }
    sim_nic_round(n, send, recv, ts, B, bps);
    for (i = 1U; i < n; i++) {
        TEST_ASSERT(sim_out[0][i] == t0 + i * MS_NS + 30ULL * MS_NS,
                    "fan-out: t0 + k * B/R + d");
    }
    printf(
        "  NIC model (egress burst, incast, single flow, all-to-all "
        "n=127, staggered incast, fan-out): ok\n");
}

static double timing_tol_ms(void)
{
    const char *e = getenv("SIEVE_NET_TIMING_TOL_MS");
    double v = (e != NULL) ? strtod(e, NULL) : 0.0;
    return (v > 0.0) ? v : 3.0;
}

/* One-sided check of a measured delivery time against the model. */
static int timing_ok(uint64_t measured, uint64_t model, double *max_err)
{
    double err_ms = ((double)measured - (double)model) / 1e6;
    if (err_ms > *max_err) {
        *max_err = err_ms;
    }
    return err_ms >= -0.05 && err_ms <= timing_tol_ms();
}

static void test_wan_matrix(void)
{
    char cfg_path[128];
    char mat_path[128];
    FILE *fp;
    net_config_t cfg;
    size_t regions[NET_MAX_PEERS];
    size_t i;

    snprintf(cfg_path, sizeof(cfg_path), "test_net_wcfg_%ld.tmp",
             (long)getpid());
    snprintf(mat_path, sizeof(mat_path), "test_net_wmat_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "open wan peer config");
    for (i = 1U; i <= 7U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %zu\n", i, 22000U + i);
    }
    fprintf(fp, "delay 1 2 999\n");
    fclose(fp);

    fp = fopen(mat_path, "w");
    TEST_ASSERT(fp != NULL, "open wan matrix");
    fprintf(fp, "# three regions\nregion, a, b, c\n");
    fprintf(fp, "a, 1, 100, 61.5\nb, 100, 2, 80\nc, 61.5, 80, 3 # end\n");
    fclose(fp);

    TEST_ASSERT(net_config_load(&cfg, cfg_path) == 0, "load wan config");
    TEST_ASSERT(net_config_apply_wan_matrix(&cfg, mat_path, regions) == 3,
                "apply 3-region matrix");
    for (i = 0U; i < 7U; i++) {
        TEST_ASSERT(regions[i] == i % 3U, "round-robin region assignment");
    }
    TEST_ASSERT(cfg.link_delay_us[0][1] == 50000U, "a->b: 100/2 ms");
    TEST_ASSERT(cfg.link_delay_us[2][0] == 30750U, "c->a: 61.5/2 ms");
    TEST_ASSERT(cfg.link_delay_us[0][3] == 500U, "a->a: diagonal 1/2 ms");
    TEST_ASSERT(cfg.link_delay_us[4][1] == 1000U, "b->b: diagonal 2/2 ms");
    TEST_ASSERT(cfg.link_delay_us[5][4] == 40000U, "c->b: 80/2 ms");
    TEST_ASSERT(cfg.has_link_delay[6][6] == 0U, "no self link");
    TEST_ASSERT(net_config_is_loopback(&cfg) == 1, "loopback hosts");

    /* Asymmetric matrix and wrong row order are rejected. */
    fp = fopen(mat_path, "w");
    TEST_ASSERT(fp != NULL, "reopen wan matrix");
    fprintf(fp, "region,a,b\na,0,10\nb,11,0\n");
    fclose(fp);
    TEST_ASSERT(net_config_apply_wan_matrix(&cfg, mat_path, NULL) < 0,
                "reject asymmetric matrix");
    fp = fopen(mat_path, "w");
    TEST_ASSERT(fp != NULL, "reopen wan matrix 2");
    fprintf(fp, "region,a,b\nb,0,10\na,10,0\n");
    fclose(fp);
    TEST_ASSERT(net_config_apply_wan_matrix(&cfg, mat_path, NULL) < 0,
                "reject row order mismatch");

    (void)unlink(cfg_path);
    (void)unlink(mat_path);
    printf("  WAN matrix (round robin, halves, diagonal, checks): ok\n");
}

#define BURST_FRAMES 8U
#define BURST_PAYLOAD 62480U
#define BURST_DELAY_MS 30U
#define BURST_BPS 100000000ULL

/*
 * Party 1 sends a burst of frames to party 2 in back-to-back send-only
 * rounds; party 2 checks every delivery time against the closed-form
 * model computed from the send times carried in the payloads.
 */
static int child_burst_worker(const char *cfg_path, uint8_t self_id,
                              int bw_model)
{
    static uint8_t buf[BURST_PAYLOAD];
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t send_mask[NET_MAX_PEERS];
    uint8_t recv_mask[NET_MAX_PEERS];
    const uint8_t *send_bufs[NET_MAX_PEERS];
    size_t send_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    net_round_stats_t st;
    uint64_t busy = 0ULL;
    double max_err_ms = 0.0;
    size_t r;
    int rc = 0;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.default_delay_ms = BURST_DELAY_MS;
    opts.bandwidth_bps = BURST_BPS;
    opts.bw_model = bw_model;
    opts.sender_clock = 1;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }

    memset(send_mask, 0, sizeof(send_mask));
    memset(recv_mask, 0, sizeof(recv_mask));
    memset(send_bufs, 0, sizeof(send_bufs));
    memset(send_lens, 0, sizeof(send_lens));
    if (self_id == 1U) {
        send_mask[1] = 1U;
        send_bufs[1] = buf;
        send_lens[1] = sizeof(buf);
    } else {
        recv_mask[0] = 1U;
    }
    tag.session_id = 77ULL;
    tag.attempt_id = 0U;

    for (r = 0U; r < BURST_FRAMES; r++) {
        tag.round_id = (uint16_t)(r + 1U);
        if (self_id == 1U) {
            uint64_t now = net_now_ns();
            memcpy(buf, &now, sizeof(now));
            if (net_round_exchange(&net, &tag, send_mask, send_bufs,
                                   send_lens, recv_mask, rx_ptrs, rx_lens,
                                   NULL) != 0) {
                rc = 5;
                break;
            }
        } else {
            uint64_t t_send;
            uint64_t expect;
            double err_ms;
            if (net_round_exchange(&net, &tag, send_mask, send_bufs,
                                   send_lens, recv_mask, rx_ptrs, rx_lens,
                                   &st) != 0 ||
                rx_lens[0] != BURST_PAYLOAD) {
                rc = 6;
                break;
            }
            memcpy(&t_send, rx_ptrs[0], sizeof(t_send));
            busy = ((t_send > busy) ? t_send : busy) +
                   ser_ns(NET_FRAME_HDR_BYTES + BURST_PAYLOAD, BURST_BPS);
            expect = busy + (uint64_t)BURST_DELAY_MS * MS_NS;
            err_ms = ((double)st.end_ns - (double)expect) / 1e6;
            if (!timing_ok(st.end_ns, expect, &max_err_ms)) {
                fprintf(stderr, "burst frame %zu off by %.3f ms\n", r,
                        err_ms);
                rc = 7;
                break;
            }
        }
    }
    if (rc == 0 && self_id == 2U) {
        printf(
            "  socket burst (%s, %u x %u B, 100 Mbit/s, %u ms): max "
            "measured - model = %.3f ms\n",
            (bw_model == NET_BW_NIC) ? "nic" : "link", BURST_FRAMES,
            (unsigned int)(NET_FRAME_HDR_BYTES + BURST_PAYLOAD),
            BURST_DELAY_MS, max_err_ms);
        fflush(stdout);
    }
    if (rc == 0 && net_barrier(&net, 2ULL) != 0) {
        rc = 8;
    }
    net_free(&net);
    return rc;
}

static void run_burst_test(int bw_model)
{
    uint16_t ports[2];
    pid_t pids[2];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, 2U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_burst_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write burst config");
    for (i = 0U; i < 2U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    fflush(stdout);
    for (i = 0U; i < 2U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork burst process");
        if (pid == 0) {
            _exit(
                child_burst_worker(cfg_path, (uint8_t)(i + 1U), bw_model));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 2U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "burst worker exited cleanly");
    }
    (void)unlink(cfg_path);
}

#define NIC_N 6U
#define NIC_PAYLOAD 99980U /* 100000 wire bytes: 8 ms at 100 Mbit/s */
#define NIC_DELAY_MS 10U
#define NIC_BPS 100000000ULL

/*
 * NIC model over real sockets with n = 6 parties, uniform 10 ms links and
 * 8 ms serialisation per frame. Round 1: party 1 fans out to everyone.
 * Round 2: everyone else sends to party 1 (incast). Round 3: all-to-all.
 * Every frame carries its sender's hand-off time; each receiver checks the
 * end of the round against the model evaluated on those times. Under the
 * per-link model the incast and all-to-all rounds would end 40 ms earlier.
 */
static int child_nic_worker(const char *cfg_path, uint8_t self_id)
{
    static uint8_t buf[NIC_PAYLOAD];
    const uint64_t d = (uint64_t)NIC_DELAY_MS * MS_NS;
    const size_t n = NIC_N;
    const size_t me = (size_t)self_id - 1U;
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t send_mask[NET_MAX_PEERS];
    uint8_t recv_mask[NET_MAX_PEERS];
    const uint8_t *send_bufs[NET_MAX_PEERS];
    size_t send_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    net_round_stats_t st;
    double max_err_ms = -1e9;
    int round;
    int rc = 0;
    size_t i;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.default_delay_ms = NIC_DELAY_MS;
    opts.bandwidth_bps = NIC_BPS;
    opts.bw_model = NET_BW_NIC;
    opts.sender_clock = 1;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    for (i = 0U; i < n; i++) {
        send_bufs[i] = buf;
        send_lens[i] = sizeof(buf);
    }
    tag.session_id = 91ULL;
    tag.attempt_id = 0U;

    for (round = 1; round <= 3 && rc == 0; round++) {
        uint8_t snd[SIM_MAX];
        uint8_t rcv[SIM_MAX];
        uint64_t ts[SIM_MAX];
        uint64_t now;
        uint64_t expect = 0ULL;
        size_t s;

        if (net_barrier(&net, 10ULL + (uint64_t)(unsigned int)round) !=
            0) {
            rc = 4;
            break;
        }
        memset(snd, 0, sizeof(snd));
        memset(rcv, 0, sizeof(rcv));
        for (i = 0U; i < n; i++) {
            snd[i] = (uint8_t)((round == 1)   ? (i == 0U)
                               : (round == 2) ? (i != 0U)
                                              : 1);
            rcv[i] = (uint8_t)((round == 1)   ? (i != 0U)
                               : (round == 2) ? (i == 0U)
                                              : 1);
        }
        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        for (i = 0U; i < n; i++) {
            if (i != me) {
                send_mask[i] = (uint8_t)(snd[me] && rcv[i]);
                recv_mask[i] = (uint8_t)(rcv[me] && snd[i]);
            }
        }
        tag.round_id = (uint16_t)round;
        now = net_now_ns();
        memcpy(buf, &now, sizeof(now));
        if (net_round_exchange(&net, &tag, send_mask, send_bufs, send_lens,
                               recv_mask, rx_ptrs, rx_lens, &st) != 0) {
            rc = 5;
            break;
        }
        if (!rcv[me]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            ts[s] = 0ULL;
            if (s != me && snd[s]) {
                if (rx_lens[s] != NIC_PAYLOAD) {
                    rc = 6;
                    break;
                }
                memcpy(&ts[s], rx_ptrs[s], sizeof(ts[s]));
            }
            for (i = 0U; i < n; i++) {
                sim_delay[s][i] = d;
            }
        }
        if (rc != 0) {
            break;
        }
        sim_nic_round(n, snd, rcv, ts, NET_FRAME_HDR_BYTES + NIC_PAYLOAD,
                      NIC_BPS);
        for (s = 0U; s < n; s++) {
            if (s != me && snd[s] && sim_out[s][me] > expect) {
                expect = sim_out[s][me];
            }
        }
        if (!timing_ok(st.end_ns, expect, &max_err_ms)) {
            fprintf(stderr,
                    "nic round %d party %u: measured - model = %.3f ms "
                    "(model %.3f ms after hand-off)\n",
                    round, (unsigned int)self_id,
                    ((double)st.end_ns - (double)expect) / 1e6,
                    (double)(expect - ts[(me == 0U) ? 1U : 0U]) / 1e6);
            rc = 7;
            break;
        }
    }
    if (rc == 0 && net.ingress_late_frames != 0ULL) {
        rc = 8;
    }
    if (rc == 0 && self_id == 1U) {
        printf(
            "  socket NIC rounds (n=%zu, fan-out, incast, all-to-all, "
            "8 ms per frame, 10 ms links): max measured - model = "
            "%.3f ms (party 1)\n",
            n, max_err_ms);
        fflush(stdout);
    }
    if (rc == 0 && net_barrier(&net, 99ULL) != 0) {
        rc = 9;
    }
    net_free(&net);
    return rc;
}

static void run_nic_socket_test(void)
{
    uint16_t ports[NIC_N];
    pid_t pids[NIC_N];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, NIC_N);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_nic_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write nic config");
    for (i = 0U; i < NIC_N; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);
    fflush(stdout);
    for (i = 0U; i < NIC_N; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork nic process");
        if (pid == 0) {
            _exit(child_nic_worker(cfg_path, (uint8_t)(i + 1U)));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < NIC_N; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "nic worker exited cleanly");
    }
    (void)unlink(cfg_path);
}

static void count_notice(void *arg, size_t peer,
                         const net_round_tag_t *hint,
                         const uint8_t *payload, size_t len)
{
    size_t *count = arg;
    if (peer < NET_MAX_PEERS && hint->round_id == SIEVE_NOTICE_ROUND_TAG &&
        len == SIEVE_NOTICE_BYTES && payload[0] == 2U) {
        (*count)++;
    }
}

static int child_mesh_worker(const char *cfg_path, uint8_t self_id,
                             size_t self_idx, size_t n, int use_tls,
                             uint32_t delay_ms)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    uint8_t tx_buf[4096];
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    net_round_stats_t st;
    size_t i, j;
    size_t notice_count = 0U;
    uint8_t notice_payload[SIEVE_NOTICE_BYTES] = {2U};

    /* Stagger higher-ID listeners slightly to exercise connect retries. */
    sleep_ms((uint32_t)(self_idx * 15U));

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.default_delay_ms = delay_ms;
    opts.enable_tls = use_tls;
    opts.tls_insecure_bench = use_tls;

    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (use_tls) {
        for (i = 0U; i < n; i++) {
            const char *grp;
            if (i == net.self_idx) {
                continue;
            }
            grp = net_tls_peer_group_name(&net, i);
            if (grp == NULL || strcmp(grp, "X25519MLKEM768") != 0) {
                net_free(&net);
                return 16;
            }
            if (cfg.peers[i].party_id > self_id) {
                const char *sig = net_tls_peer_sigalg_name(&net, i);
                if (sig == NULL || strcmp(sig, "mldsa65") != 0) {
                    net_free(&net);
                    return 17;
                }
            }
        }
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }

    /* Round 1: all-to-all broadcast of 4096 bytes. */
    for (j = 0U; j < sizeof(tx_buf); j++) {
        tx_buf[j] = (uint8_t)(self_id * 37U + (uint8_t)j);
    }
    tag.session_id = 10ULL;
    tag.attempt_id = 3U;
    tag.round_id = 1U;
    {
        net_slot_ops_t ops;
        memset(&ops, 0, sizeof(ops));
        ops.on_notice = count_notice;
        ops.arg = &notice_count;
        net_set_slot_ops(&net, &ops);
    }
    if (net_queue_notice(&net, &tag, notice_payload,
                         sizeof(notice_payload), NULL) != 0) {
        net_free(&net);
        return 14;
    }

    if (net_round_broadcast(&net, &tag, NULL, tx_buf, sizeof(tx_buf), NULL,
                            rx_ptrs, rx_lens, &st) != 0) {
        net_free(&net);
        return 5;
    }

    if (notice_count != n - 1U) {
        net_free(&net);
        return 15;
    }
    if (st.payload_bytes_sent != (uint64_t)(n - 1U) * sizeof(tx_buf) ||
        st.wire_bytes_sent !=
            (uint64_t)(n - 1U) * (NET_FRAME_HDR_BYTES + sizeof(tx_buf)) ||
        st.end_ns < st.start_ns) {
        net_free(&net);
        return 6;
    }
    if (delay_ms > 0U) {
        uint64_t elapsed_ms = (st.end_ns - st.start_ns) / 1000000ULL;
        if (elapsed_ms + 5ULL < (uint64_t)delay_ms) {
            net_free(&net);
            return 7;
        }
    }

    for (i = 0U; i < n; i++) {
        uint8_t pid = cfg.peers[i].party_id;
        if (rx_lens[i] != sizeof(tx_buf) || rx_ptrs[i] == NULL) {
            net_free(&net);
            return 8;
        }
        for (j = 0U; j < sizeof(tx_buf); j++) {
            uint8_t exp = (uint8_t)(pid * 37U + (uint8_t)j);
            if (rx_ptrs[i][j] != exp) {
                net_free(&net);
                return 9;
            }
        }
    }

    /* Round 2: subset exchange (all non-leaders send 64 bytes only to peer
     * 0). */
    {
        uint8_t send_mask[NET_MAX_PEERS];
        uint8_t recv_mask[NET_MAX_PEERS];
        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        tag.round_id = 2U;

        if (self_idx == 0U) {
            for (i = 1U; i < n; i++) {
                recv_mask[i] = 1U;
            }
            if (net_round_broadcast(&net, &tag, send_mask, NULL, 0U,
                                    recv_mask, rx_ptrs, rx_lens,
                                    &st) != 0 ||
                st.payload_bytes_sent != 0ULL) {
                net_free(&net);
                return 10;
            }
            for (i = 1U; i < n; i++) {
                if (rx_lens[i] != 64U ||
                    rx_ptrs[i][0] != cfg.peers[i].party_id) {
                    net_free(&net);
                    return 11;
                }
            }
        } else {
            uint8_t sub_msg[64];
            memset(sub_msg, (int)self_id, sizeof(sub_msg));
            send_mask[0] = 1U;
            if (net_round_broadcast(&net, &tag, send_mask, sub_msg,
                                    sizeof(sub_msg), recv_mask, NULL, NULL,
                                    &st) != 0 ||
                st.payload_bytes_sent != 64ULL) {
                net_free(&net);
                return 12;
            }
        }
    }

    if (net_barrier(&net, 2ULL) != 0) {
        net_free(&net);
        return 13;
    }

    net_free(&net);
    return 0;
}

static void run_mesh_test(size_t n, int use_tls, uint32_t delay_ms)
{
    uint16_t ports[8];
    pid_t pids[8];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    TEST_ASSERT(n <= 8U, "n <= 8");
    pick_free_ports(ports, n);

    snprintf(cfg_path, sizeof(cfg_path), "test_net_mesh_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write mesh config");
    for (i = 0U; i < n; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    fflush(stdout);
    for (i = 0U; i < n; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork party process");
        if (pid == 0) {
            int rc = child_mesh_worker(cfg_path, (uint8_t)(i + 1U), i, n,
                                       use_tls, delay_ms);
            _exit(rc);
        }
        pids[i] = pid;
    }

    for (i = 0U; i < n; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "mesh worker exited cleanly");
    }

    (void)unlink(cfg_path);
}

/*
 * Omission mode: party 3 either closes its connection after the barrier
 * (behaviour 0) or sends a frame with a wrong round tag (behaviour 1).
 * Parties 1 and 2 must finish the round, see party 3 as silent and marked
 * faulty, and complete a second round and a barrier between themselves.
 */
static int child_omit_worker(const char *cfg_path, uint8_t self_id,
                             size_t self_idx, int behaviour)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    uint8_t tx[256];
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    int r;

    sleep_ms((uint32_t)(self_idx * 15U));
    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.io_timeout_ms = 3000U;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    memset(tx, (int)self_id, sizeof(tx));
    tag.session_id = 20ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    if (self_idx == 2U) {
        if (behaviour == 1) {
            tag.round_id = 99U;
            (void)net_round_broadcast(&net, &tag, NULL, tx, sizeof(tx),
                                      NULL, rx_ptrs, rx_lens, NULL);
        }
        net_free(&net);
        return 0;
    }
    net_set_omit_faulty(&net, 1);
    for (r = 1; r <= 2; r++) {
        size_t other = 1U - self_idx;
        tag.round_id = (uint16_t)r;
        if (net_round_broadcast(&net, &tag, NULL, tx, sizeof(tx), NULL,
                                rx_ptrs, rx_lens, NULL) != 0) {
            net_free(&net);
            return 5;
        }
        if (rx_ptrs[2] != NULL || rx_lens[2] != 0U ||
            !net_peer_is_faulty(&net, 2U) ||
            rx_lens[other] != sizeof(tx) ||
            rx_ptrs[other][0] != cfg.peers[other].party_id ||
            net_peer_is_faulty(&net, other)) {
            net_free(&net);
            return 6;
        }
    }
    if (net_barrier(&net, 2ULL) != 0) {
        net_free(&net);
        return 7;
    }
    net_free(&net);
    return 0;
}

static void run_omit_test(int behaviour)
{
    uint16_t ports[3];
    pid_t pids[3];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, 3U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_omit_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write omit config");
    for (i = 0U; i < 3U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);
    fflush(stdout);
    for (i = 0U; i < 3U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork omit process");
        if (pid == 0) {
            _exit(child_omit_worker(cfg_path, (uint8_t)(i + 1U), i,
                                    behaviour));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 3U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "omission-mode worker exited cleanly");
    }
    (void)unlink(cfg_path);
}

/*
 * Abort-mode blame after a cascade of closes. Party 3 closes its
 * connections right after the barrier. Party 2 runs the round, sends its
 * frame, sees party 3's end of stream, aborts and closes. Party 1 enters
 * the round only after both have exited, so its sockets hold party 2's
 * complete frame followed by the close, and party 3's close alone.
 * Party 1 must blame party 3 only: party 2 delivered its message for the
 * round, and its later close (a FIN, or a reset once party 1 writes to
 * the closed socket) is a consequence, not a fault of its own.
 *   variant 0: party 1 enters the round directly (the reset is seen on
 *              the read side, after party 2's frame);
 *   variant 1: party 1 first writes to party 2 in a send-only round, so
 *              its round write to party 2 fails with a reset.
 */
static int child_blame_worker(const char *cfg_path, uint8_t self_id,
                              size_t self_idx, int variant, int go_fd)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    uint8_t tx[256];
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    net_round_tag_t tag;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.io_timeout_ms = 5000U;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    if (self_idx == 2U) {
        net_free(&net);
        return 0;
    }
    memset(tx, (int)self_id, sizeof(tx));
    tag.session_id = 30ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    if (self_idx == 1U) {
        /* Honest party: the round fails on party 3, then it aborts. */
        int rc = net_round_broadcast(&net, &tag, NULL, tx, sizeof(tx),
                                     NULL, rx_ptrs, rx_lens, NULL);
        int ok =
            (rc != 0 && net_peer_fault_kind(&net, 2U) != NET_FAULT_NONE);
        net_free(&net);
        return ok ? 0 : 5;
    }
    {
        /* Party 1: wait until parties 2 and 3 have exited. */
        char c;
        if (read(go_fd, &c, 1U) != 1) {
            net_free(&net);
            return 6;
        }
    }
    if (variant == 1) {
        uint8_t send_mask[NET_MAX_PEERS];
        uint8_t recv_mask[NET_MAX_PEERS];
        const uint8_t *bufs[NET_MAX_PEERS];
        size_t lens[NET_MAX_PEERS];
        net_round_tag_t pre = tag;
        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        memset(bufs, 0, sizeof(bufs));
        memset(lens, 0, sizeof(lens));
        send_mask[1] = 1U;
        bufs[1] = tx;
        lens[1] = sizeof(tx);
        pre.round_id = 9U;
        (void)net_round_exchange(&net, &pre, send_mask, bufs, lens,
                                 recv_mask, rx_ptrs, rx_lens, NULL);
        sleep_ms(20U);
    }
    if (net_round_broadcast(&net, &tag, NULL, tx, sizeof(tx), NULL,
                            rx_ptrs, rx_lens, NULL) == 0) {
        net_free(&net);
        return 7;
    }
    if (net_peer_fault_kind(&net, 2U) == NET_FAULT_NONE) {
        net_free(&net);
        return 8;
    }
    if (net_peer_fault_kind(&net, 1U) != NET_FAULT_NONE) {
        net_free(&net);
        return 9;
    }
    net_free(&net);
    return 0;
}

static void run_blame_test(int variant, int iters)
{
    int it;
    for (it = 0; it < iters; it++) {
        uint16_t ports[3];
        pid_t pids[3];
        int go[2];
        char cfg_path[128];
        FILE *fp;
        size_t i;
        int st0 = 0;

        pick_free_ports(ports, 3U);
        snprintf(cfg_path, sizeof(cfg_path), "test_net_blame_%ld.tmp",
                 (long)getpid());
        fp = fopen(cfg_path, "w");
        TEST_ASSERT(fp != NULL, "write blame config");
        for (i = 0U; i < 3U; i++) {
            fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U,
                    (unsigned int)ports[i]);
        }
        fclose(fp);
        TEST_ASSERT(pipe(go) == 0, "blame pipe");
        fflush(stdout);
        for (i = 0U; i < 3U; i++) {
            pid_t pid = fork();
            TEST_ASSERT(pid >= 0, "fork blame process");
            if (pid == 0) {
                close(go[1]);
                _exit(child_blame_worker(cfg_path, (uint8_t)(i + 1U), i,
                                         variant, go[0]));
            }
            pids[i] = pid;
        }
        close(go[0]);
        for (i = 1U; i < 3U; i++) {
            int status = 0;
            TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i],
                        "waitpid");
            TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                        "blame: honest and faulty peers exited cleanly");
        }
        TEST_ASSERT(write(go[1], "x", 1U) == 1, "release party 1");
        close(go[1]);
        TEST_ASSERT(waitpid(pids[0], &st0, 0) == pids[0], "waitpid");
        if (!WIFEXITED(st0) || WEXITSTATUS(st0) != 0) {
            fprintf(stderr,
                    "blame variant %d iteration %d: party 1 rc=%d\n",
                    variant, it, WIFEXITED(st0) ? WEXITSTATUS(st0) : -1);
        }
        TEST_ASSERT(WIFEXITED(st0) && WEXITSTATUS(st0) == 0,
                    "abort mode blames only the peer that failed first");
        (void)unlink(cfg_path);
    }
}

#ifdef SIEVE_ENABLE_TLS
static int add_x509_ext(X509 *cert, X509 *issuer, int nid, const char *val)
{
    X509_EXTENSION *ext;
    X509V3_CTX ctx;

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

static X509 *make_test_cert(EVP_PKEY *subj_key, const char *cn,
                            const char *san_spec, EVP_PKEY *issuer_key,
                            X509 *issuer_cert, int is_ca, long serial)
{
    X509 *cert = X509_new();
    X509_NAME *name;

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
    if (add_x509_ext(cert, issuer_cert, NID_basic_constraints,
                     is_ca ? "critical,CA:TRUE" : "critical,CA:FALSE") !=
            0 ||
        add_x509_ext(cert, issuer_cert, NID_key_usage,
                     is_ca ? "critical,keyCertSign,cRLSign"
                           : "critical,digitalSignature") != 0) {
        X509_free(cert);
        return NULL;
    }
    if (!is_ca && san_spec != NULL &&
        add_x509_ext(cert, issuer_cert, NID_subject_alt_name, san_spec) !=
            0) {
        X509_free(cert);
        return NULL;
    }
    {
        const EVP_MD *md =
            EVP_PKEY_is_a(issuer_key, "ML-DSA-65") ? NULL : EVP_sha256();
        if (X509_sign(cert, issuer_key, md) == 0) {
            X509_free(cert);
            return NULL;
        }
    }
    return cert;
}

static void write_cert_key_pem(const char *cert_path, const char *key_path,
                               X509 *cert, EVP_PKEY *key)
{
    FILE *fp;

    if (cert_path != NULL && cert != NULL) {
        fp = fopen(cert_path, "w");
        TEST_ASSERT(fp != NULL, "open cert pem");
        TEST_ASSERT(PEM_write_X509(fp, cert) == 1, "write cert pem");
        fclose(fp);
    }
    if (key_path != NULL && key != NULL) {
        fp = fopen(key_path, "w");
        TEST_ASSERT(fp != NULL, "open key pem");
        TEST_ASSERT(
            PEM_write_PrivateKey(fp, key, NULL, NULL, 0, NULL, NULL) == 1,
            "write key pem");
        fclose(fp);
    }
}

static void format_hex32(char out[65], const uint8_t in[32])
{
    static const char hex[] = "0123456789abcdef";
    size_t i;
    for (i = 0U; i < 32U; i++) {
        out[2U * i] = hex[(in[i] >> 4) & 0x0FU];
        out[2U * i + 1U] = hex[in[i] & 0x0FU];
    }
    out[64] = '\0';
}

typedef struct {
    uint8_t self_id;
    int enable_tls;
    const char *cert_file;
    const char *key_file;
    const char *ca_file;
    const char *peers_file;
    uint32_t connect_timeout_ms;
} tls_worker_spec_t;

static int child_tls_worker(const char *cfg_path, size_t stagger_idx,
                            const tls_worker_spec_t *spec)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    uint8_t tx[256];
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    size_t i;

    sleep_ms((uint32_t)(stagger_idx * 10U));
    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.enable_tls = spec->enable_tls;
    opts.tls_cert_file = spec->cert_file;
    opts.tls_key_file = spec->key_file;
    opts.tls_ca_file = spec->ca_file;
    opts.tls_peers_file = spec->peers_file;
    opts.connect_timeout_ms = spec->connect_timeout_ms;
    opts.io_timeout_ms = 2000U;

    if (net_init_mesh(&net, &cfg, spec->self_id, &opts) != 0) {
        return 3;
    }
    if (spec->enable_tls) {
        for (i = 0U; i < cfg.n; i++) {
            const char *grp;
            const char *sig;
            if (i == net.self_idx) {
                continue;
            }
            grp = net_tls_peer_group_name(&net, i);
            sig = net_tls_peer_sigalg_name(&net, i);
            if (grp == NULL || strcmp(grp, "X25519MLKEM768") != 0 ||
                sig == NULL || strcmp(sig, "mldsa65") != 0) {
                net_free(&net);
                return 7;
            }
        }
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    memset(tx, (int)spec->self_id, sizeof(tx));
    tag.session_id = 77ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    if (net_round_broadcast(&net, &tag, NULL, tx, sizeof(tx), NULL,
                            rx_ptrs, rx_lens, NULL) != 0) {
        net_free(&net);
        return 5;
    }
    for (i = 0U; i < cfg.n; i++) {
        if (rx_lens[i] != sizeof(tx) ||
            rx_ptrs[i][0] != cfg.peers[i].party_id) {
            net_free(&net);
            return 6;
        }
    }
    net_free(&net);
    return 0;
}

static void run_tls_specs(size_t n_procs, const tls_worker_spec_t *specs,
                          size_t cfg_n, int expect_all_ok)
{
    uint16_t ports[8];
    pid_t pids[8];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    TEST_ASSERT(cfg_n <= 8U && n_procs <= 8U, "tls spec bounds");
    pick_free_ports(ports, cfg_n);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_tls_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write tls mesh config");
    for (i = 0U; i < cfg_n; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    fflush(stdout);
    for (i = 0U; i < n_procs; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork tls worker");
        if (pid == 0) {
            _exit(child_tls_worker(cfg_path, i, &specs[i]));
        }
        pids[i] = pid;
    }

    {
        int all_ok = 1;
        for (i = 0U; i < n_procs; i++) {
            int status = 0;
            TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i],
                        "waitpid tls worker");
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                all_ok = 0;
            }
        }
        if (expect_all_ok) {
            TEST_ASSERT(all_ok == 1, "expected TLS mesh to succeed");
        } else {
            TEST_ASSERT(all_ok == 0, "expected TLS mesh to fail closed");
        }
    }

    (void)unlink(cfg_path);
}

static int child_rogue_tls_peer(int is_server, uint16_t port,
                                const char *cert_file,
                                const char *key_file, const char *ca_file,
                                const char *groups_list)
{
    SSL_CTX *ctx;
    SSL *ssl = NULL;
    int fd = -1;
    int cfd = -1;
    struct sockaddr_in sin;
    struct timeval tv;
    int rc = 1;

    ctx =
        SSL_CTX_new(is_server ? TLS_server_method() : TLS_client_method());
    if (ctx == NULL) {
        return 2;
    }
    if (SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(ctx, TLS1_3_VERSION) != 1 ||
        SSL_CTX_set1_groups_list(ctx, groups_list) != 1 ||
        SSL_CTX_use_certificate_file(ctx, cert_file, SSL_FILETYPE_PEM) !=
            1 ||
        SSL_CTX_use_PrivateKey_file(ctx, key_file, SSL_FILETYPE_PEM) !=
            1 ||
        SSL_CTX_load_verify_locations(ctx, ca_file, NULL) != 1) {
        SSL_CTX_free(ctx);
        return 3;
    }
    SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, NULL);

    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        SSL_CTX_free(ctx);
        return 4;
    }
    tv.tv_sec = 1;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = htons(port);

    if (is_server) {
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0 ||
            listen(fd, 4) != 0) {
            close(fd);
            SSL_CTX_free(ctx);
            return 5;
        }
        cfd = accept(fd, NULL, NULL);
        if (cfd < 0) {
            close(fd);
            SSL_CTX_free(ctx);
            return 6;
        }
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        ssl = SSL_new(ctx);
        if (ssl != NULL && SSL_set_fd(ssl, cfd) == 1 &&
            SSL_accept(ssl) == 1) {
            /* Drain until peer rejects or closes. */
            uint8_t buf[8];
            if (SSL_read(ssl, buf, (int)sizeof(buf)) > 0) {
                rc = 0;
            }
        }
    } else {
        int attempt;
        for (attempt = 0; attempt < 40; attempt++) {
            if (connect(fd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
                break;
            }
            sleep_ms(10U);
        }
        if (attempt < 40) {
            ssl = SSL_new(ctx);
            if (ssl != NULL && SSL_set_fd(ssl, fd) == 1 &&
                SSL_connect(ssl) == 1) {
                static const uint8_t hello[8] = {'S', 'I', 'E', 'V',
                                                 1U,  1U,  2U,  0U};
                uint8_t reply[8];
                if (SSL_write(ssl, hello, (int)sizeof(hello)) ==
                        (int)sizeof(hello) &&
                    SSL_read(ssl, reply, (int)sizeof(reply)) > 0) {
                    rc = 0;
                }
            }
        }
    }

    if (ssl != NULL) {
        SSL_free(ssl);
    }
    if (cfd >= 0) {
        close(cfd);
    }
    close(fd);
    SSL_CTX_free(ctx);
    return rc;
}

static void run_rogue_tls_rejection_test(
    int rogue_is_server, const char *honest_cert, const char *honest_key,
    const char *rogue_cert, const char *rogue_key, const char *ca_file,
    const char *rogue_groups)
{
    uint16_t ports[2];
    char cfg_path[128];
    FILE *fp;
    pid_t pid_honest, pid_rogue;
    int st_honest = 0, st_rogue = 0;
    tls_worker_spec_t hspec;

    pick_free_ports(ports, 2U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_rogue_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write rogue tls config");
    fprintf(fp, "1 127.0.0.1 %u\n2 127.0.0.1 %u\n", (unsigned int)ports[0],
            (unsigned int)ports[1]);
    fclose(fp);

    memset(&hspec, 0, sizeof(hspec));
    hspec.self_id = rogue_is_server ? 1U : 2U;
    hspec.enable_tls = 1;
    hspec.cert_file = honest_cert;
    hspec.key_file = honest_key;
    hspec.ca_file = ca_file;
    hspec.connect_timeout_ms = 500U;

    fflush(stdout);
    pid_rogue = fork();
    TEST_ASSERT(pid_rogue >= 0, "fork rogue tls peer");
    if (pid_rogue == 0) {
        _exit(child_rogue_tls_peer(rogue_is_server, ports[1], rogue_cert,
                                   rogue_key, ca_file, rogue_groups));
    }

    pid_honest = fork();
    TEST_ASSERT(pid_honest >= 0, "fork honest tls peer");
    if (pid_honest == 0) {
        _exit(
            child_tls_worker(cfg_path, rogue_is_server ? 2U : 0U, &hspec));
    }

    TEST_ASSERT(waitpid(pid_honest, &st_honest, 0) == pid_honest,
                "waitpid honest tls peer");
    TEST_ASSERT(waitpid(pid_rogue, &st_rogue, 0) == pid_rogue,
                "waitpid rogue tls peer");
    TEST_ASSERT(!WIFEXITED(st_honest) || WEXITSTATUS(st_honest) != 0,
                "honest PQ TLS peer must reject rogue peer");
    TEST_ASSERT(!WIFEXITED(st_rogue) || WEXITSTATUS(st_rogue) != 0,
                "rogue peer must not complete handshake with honest peer");
    (void)unlink(cfg_path);
}

static void test_tls_identity_binding(void)
{
    char dir[128];
    char ca_crt_path[192], ca2_crt_path[192];
    char cert_path[5][192], key_path[5][192];
    char self_cert_path[5][192], self_key_path[5][192];
    char wrong_ca_cert[192], wrong_ca_key[192];
    char wrong_id_cert[192], wrong_id_key[192];
    char dup_key_cert2[192];
    char p256_p1_cert_path[192], p256_p2_cert_path[192],
        p256_key_path[192];
    char peers_ca_path[192], peers_self_path[192], peers_bad_path[192];
    EVP_PKEY *ca_key, *ca2_key, *p_keys[5], *w_key, *p256_key;
    X509 *ca_cert, *ca2_cert, *p_certs[5], *s_certs[5], *w_ca_cert,
        *w_id_cert, *dup_cert2, *p256_p1_cert, *p256_p2_cert;
    uint8_t spki[32];
    char hex[65];
    FILE *fp;
    size_t i;

    snprintf(dir, sizeof(dir), "test_net_pki_%ld", (long)getpid());
    TEST_ASSERT(mkdir(dir, 0700) == 0, "mkdir test_net_pki");

    /* Generate ML-DSA-65 CA #1 and CA #2. */
    ca_key = EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-65");
    ca2_key = EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-65");
    TEST_ASSERT(ca_key != NULL && ca2_key != NULL, "keygen CAs");
    ca_cert =
        make_test_cert(ca_key, "sieve-ca-1", NULL, ca_key, NULL, 1, 1L);
    ca2_cert =
        make_test_cert(ca2_key, "sieve-ca-2", NULL, ca2_key, NULL, 1, 2L);
    TEST_ASSERT(ca_cert != NULL && ca2_cert != NULL, "sign CAs");

    snprintf(ca_crt_path, sizeof(ca_crt_path), "%s/ca.crt", dir);
    snprintf(ca2_crt_path, sizeof(ca2_crt_path), "%s/ca2.crt", dir);
    write_cert_key_pem(ca_crt_path, NULL, ca_cert, NULL);
    write_cert_key_pem(ca2_crt_path, NULL, ca2_cert, NULL);

    snprintf(peers_ca_path, sizeof(peers_ca_path), "%s/peers_ca.conf",
             dir);
    snprintf(peers_self_path, sizeof(peers_self_path),
             "%s/peers_self.conf", dir);
    fp = fopen(peers_ca_path, "w");
    TEST_ASSERT(fp != NULL, "open peers_ca.conf");

    for (i = 1U; i <= 4U; i++) {
        char cn[32], san[40];
        snprintf(cn, sizeof(cn), "party-%zu", i);
        snprintf(san, sizeof(san), "DNS:party-%zu", i);
        p_keys[i] = EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-65");
        TEST_ASSERT(p_keys[i] != NULL, "keygen party");
        p_certs[i] = make_test_cert(p_keys[i], cn, san, ca_key, ca_cert, 0,
                                    (long)(10U + i));
        s_certs[i] = make_test_cert(p_keys[i], cn, san, p_keys[i], NULL, 0,
                                    (long)(20U + i));
        TEST_ASSERT(p_certs[i] != NULL && s_certs[i] != NULL,
                    "sign party certs");

        snprintf(cert_path[i], sizeof(cert_path[i]), "%s/party_%zu.crt",
                 dir, i);
        snprintf(key_path[i], sizeof(key_path[i]), "%s/party_%zu.key", dir,
                 i);
        write_cert_key_pem(cert_path[i], key_path[i], p_certs[i],
                           p_keys[i]);

        snprintf(self_cert_path[i], sizeof(self_cert_path[i]),
                 "%s/self_%zu.crt", dir, i);
        snprintf(self_key_path[i], sizeof(self_key_path[i]),
                 "%s/self_%zu.key", dir, i);
        write_cert_key_pem(self_cert_path[i], self_key_path[i], s_certs[i],
                           p_keys[i]);

        TEST_ASSERT(net_tls_cert_spki_sha256(cert_path[i], spki) == 0,
                    "spki sha256");
        format_hex32(hex, spki);
        fprintf(fp, "%zu %s\n", i, hex);
    }
    fclose(fp);

    /* Self-signed certs share p_keys[i], so copy same SPKI pins. */
    fp = fopen(peers_self_path, "w");
    TEST_ASSERT(fp != NULL, "open peers_self.conf");
    for (i = 1U; i <= 4U; i++) {
        TEST_ASSERT(net_tls_cert_spki_sha256(self_cert_path[i], spki) == 0,
                    "self spki sha256");
        format_hex32(hex, spki);
        fprintf(fp, "%zu sha256:%s\n", i, hex);
    }
    fclose(fp);

    /* Adversarial certs: wrong CA, valid CA for party-99, duplicate SPKI
     * signed by valid CA as party-2 over party-1's key, and classical
     * P-256 leaf certs signed by the trusted ML-DSA-65 CA. */
    w_key = EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-65");
    p256_key = EVP_PKEY_Q_keygen(NULL, NULL, "EC", "P-256");
    TEST_ASSERT(w_key != NULL && p256_key != NULL, "keygen adversarial");
    w_ca_cert = make_test_cert(w_key, "party-3", "DNS:party-3", ca2_key,
                               ca2_cert, 0, 100L);
    w_id_cert = make_test_cert(w_key, "party-99", "DNS:party-99", ca_key,
                               ca_cert, 0, 101L);
    dup_cert2 = make_test_cert(p_keys[1], "party-2", "DNS:party-2", ca_key,
                               ca_cert, 0, 102L);
    p256_p1_cert = make_test_cert(p256_key, "party-1", "DNS:party-1",
                                  ca_key, ca_cert, 0, 103L);
    p256_p2_cert = make_test_cert(p256_key, "party-2", "DNS:party-2",
                                  ca_key, ca_cert, 0, 104L);
    TEST_ASSERT(w_ca_cert != NULL && w_id_cert != NULL &&
                    dup_cert2 != NULL && p256_p1_cert != NULL &&
                    p256_p2_cert != NULL,
                "sign adversarial certs");

    snprintf(wrong_ca_cert, sizeof(wrong_ca_cert), "%s/wrong_ca_p3.crt",
             dir);
    snprintf(wrong_ca_key, sizeof(wrong_ca_key), "%s/wrong_ca_p3.key",
             dir);
    write_cert_key_pem(wrong_ca_cert, wrong_ca_key, w_ca_cert, w_key);

    snprintf(wrong_id_cert, sizeof(wrong_id_cert), "%s/wrong_id.crt", dir);
    snprintf(wrong_id_key, sizeof(wrong_id_key), "%s/wrong_id.key", dir);
    write_cert_key_pem(wrong_id_cert, wrong_id_key, w_id_cert, w_key);

    snprintf(dup_key_cert2, sizeof(dup_key_cert2), "%s/dup_key_p2.crt",
             dir);
    write_cert_key_pem(dup_key_cert2, NULL, dup_cert2, NULL);

    snprintf(p256_p1_cert_path, sizeof(p256_p1_cert_path),
             "%s/p256_p1.crt", dir);
    snprintf(p256_p2_cert_path, sizeof(p256_p2_cert_path),
             "%s/p256_p2.crt", dir);
    snprintf(p256_key_path, sizeof(p256_key_path), "%s/p256.key", dir);
    write_cert_key_pem(p256_p1_cert_path, p256_key_path, p256_p1_cert,
                       p256_key);
    write_cert_key_pem(p256_p2_cert_path, NULL, p256_p2_cert, NULL);

    /* 1. Fail-closed when TLS enabled without identity configuration. */
    {
        net_config_t cfg1;
        net_options_t o1;
        net_ctx_t n1;
        memset(&cfg1, 0, sizeof(cfg1));
        cfg1.n = 1U;
        cfg1.peers[0].party_id = 1U;
        snprintf(cfg1.peers[0].host, sizeof(cfg1.peers[0].host),
                 "127.0.0.1");
        cfg1.peers[0].port = 29999U;

        net_options_default(&o1);
        o1.enable_tls = 1;
        TEST_ASSERT(net_init_mesh(&n1, &cfg1, 1U, &o1) != 0,
                    "refuse TLS with no cert/key/CA/pins");

        o1.tls_cert_file = cert_path[1];
        o1.tls_key_file = key_path[1];
        TEST_ASSERT(net_init_mesh(&n1, &cfg1, 1U, &o1) != 0,
                    "refuse TLS with cert/key but no CA or peer pins");

        /* Duplicate SPKI in peers file must fail closed. */
        snprintf(peers_bad_path, sizeof(peers_bad_path),
                 "%s/peers_dup.conf", dir);
        TEST_ASSERT(net_tls_cert_spki_sha256(cert_path[2], spki) == 0,
                    "spki p2");
        format_hex32(hex, spki);
        fp = fopen(peers_bad_path, "w");
        TEST_ASSERT(fp != NULL, "open peers_dup.conf");
        fprintf(fp, "2 %s\n3 %s\n", hex, hex);
        fclose(fp);
        cfg1.n = 3U;
        cfg1.peers[1].party_id = 2U;
        snprintf(cfg1.peers[1].host, sizeof(cfg1.peers[1].host),
                 "127.0.0.1");
        cfg1.peers[1].port = 29998U;
        cfg1.peers[2].party_id = 3U;
        snprintf(cfg1.peers[2].host, sizeof(cfg1.peers[2].host),
                 "127.0.0.1");
        cfg1.peers[2].port = 29997U;
        o1.tls_peers_file = peers_bad_path;
        TEST_ASSERT(net_init_mesh(&n1, &cfg1, 1U, &o1) != 0,
                    "refuse duplicate SPKI in tls_peers.conf");
    }

    /* 2. Correct setup works: CA + SAN/CN "party-<id>" (n = 4). */
    {
        tls_worker_spec_t specs[4];
        for (i = 0U; i < 4U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 5000U;
        }
        run_tls_specs(4U, specs, 4U, 1);
    }

    /* 3. Correct setup works: SPKI fingerprint peer table, no CA (n = 4).
     */
    {
        tls_worker_spec_t specs[4];
        for (i = 0U; i < 4U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = self_cert_path[i + 1U];
            specs[i].key_file = self_key_path[i + 1U];
            specs[i].peers_file = peers_self_path;
            specs[i].connect_timeout_ms = 5000U;
        }
        run_tls_specs(4U, specs, 4U, 1);
    }

    /* 4. Wrong CA -> rejected (both symmetric wrong CA and client wrong
     * CA). */
    {
        tls_worker_spec_t specs[3];
        for (i = 0U; i < 3U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 450U;
        }
        specs[2].cert_file = wrong_ca_cert;
        specs[2].key_file = wrong_ca_key;
        specs[2].ca_file = ca2_crt_path;
        run_tls_specs(3U, specs, 3U, 0);

        /* Inbound client cert signed by wrong CA while trusting server CA.
         */
        specs[2].cert_file = cert_path[3];
        specs[2].key_file = key_path[3];
        specs[2].ca_file = ca_crt_path;
        specs[0].cert_file = wrong_ca_cert;
        specs[0].key_file = wrong_ca_key;
        run_tls_specs(3U, specs, 3U, 0);
    }

    /* 5. Valid certificate for wrong party ID -> rejected (inbound &
     * outbound, CA mode & SPKI-pin mode). */
    {
        tls_worker_spec_t specs[3];
        for (i = 0U; i < 3U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 450U;
        }
        /* Inbound: party 1 (connects to 2,3) presents valid CA cert for
         * party-99 while claiming party 1 in hello. */
        specs[0].cert_file = wrong_id_cert;
        specs[0].key_file = wrong_id_key;
        run_tls_specs(3U, specs, 3U, 0);

        /* Outbound: party 3 (accepts from 1,2) presents valid CA cert for
         * party-99 while configured as party 3. */
        specs[0].cert_file = cert_path[1];
        specs[0].key_file = key_path[1];
        specs[2].cert_file = wrong_id_cert;
        specs[2].key_file = wrong_id_key;
        run_tls_specs(3U, specs, 3U, 0);

        /* SPKI-pin mode: party 1 presents party 2's pinned key/cert while
         * claiming party 1. */
        for (i = 0U; i < 3U; i++) {
            specs[i].ca_file = NULL;
            specs[i].peers_file = peers_self_path;
            specs[i].cert_file = self_cert_path[i + 1U];
            specs[i].key_file = self_key_path[i + 1U];
        }
        specs[0].cert_file = self_cert_path[2];
        specs[0].key_file = self_key_path[2];
        run_tls_specs(3U, specs, 3U, 0);
    }

    /* 6. Duplicate identity -> rejected (same SPKI across two CA-signed
     * party certs, and two processes claiming party 1). */
    {
        tls_worker_spec_t specs[3];
        for (i = 0U; i < 3U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 450U;
        }
        /* Party 2 presents CA-signed CN=party-2 over Party 1's keypair. */
        specs[1].cert_file = dup_key_cert2;
        specs[1].key_file = key_path[1];
        run_tls_specs(3U, specs, 3U, 0);

        /* Two processes both claim party 1 with party 1's valid cert. */
        specs[1].self_id = 1U;
        specs[1].cert_file = cert_path[1];
        specs[1].key_file = key_path[1];
        run_tls_specs(3U, specs, 3U, 0);
    }

    /* 7. Plaintext peer against TLS listener -> rejected, and rogue
     * plaintext probe does not disrupt honest TLS peers. */
    {
        tls_worker_spec_t specs[3];
        for (i = 0U; i < 3U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 450U;
        }
        specs[0].enable_tls = 0;
        specs[0].cert_file = NULL;
        specs[0].key_file = NULL;
        specs[0].ca_file = NULL;
        run_tls_specs(3U, specs, 3U, 0);
    }
    {
        /* Raw plaintext hello injected against TLS listener before honest
         * TLS client connects: rogue socket is rejected, honest mesh
         * works.
         */
        uint16_t ports[2];
        char cfg_path[128];
        pid_t pid_srv, pid_cli;
        int status_srv = 0, status_cli = 0;
        tls_worker_spec_t srv_spec, cli_spec;

        pick_free_ports(ports, 2U);
        snprintf(cfg_path, sizeof(cfg_path), "test_net_rawpt_%ld.tmp",
                 (long)getpid());
        fp = fopen(cfg_path, "w");
        TEST_ASSERT(fp != NULL, "write rawpt config");
        fprintf(fp, "1 127.0.0.1 %u\n2 127.0.0.1 %u\n",
                (unsigned int)ports[0], (unsigned int)ports[1]);
        fclose(fp);

        memset(&srv_spec, 0, sizeof(srv_spec));
        srv_spec.self_id = 2U;
        srv_spec.enable_tls = 1;
        srv_spec.cert_file = cert_path[2];
        srv_spec.key_file = key_path[2];
        srv_spec.ca_file = ca_crt_path;
        srv_spec.connect_timeout_ms = 3000U;

        memset(&cli_spec, 0, sizeof(cli_spec));
        cli_spec.self_id = 1U;
        cli_spec.enable_tls = 1;
        cli_spec.cert_file = cert_path[1];
        cli_spec.key_file = key_path[1];
        cli_spec.ca_file = ca_crt_path;
        cli_spec.connect_timeout_ms = 3000U;

        fflush(stdout);
        pid_srv = fork();
        TEST_ASSERT(pid_srv >= 0, "fork tls srv");
        if (pid_srv == 0) {
            _exit(child_tls_worker(cfg_path, 0U, &srv_spec));
        }

        sleep_ms(40U);
        {
            int rfd = socket(AF_INET, SOCK_STREAM, 0);
            struct sockaddr_in sin;
            static const uint8_t fake_hello[8] = {'S', 'I', 'E', 'V',
                                                  1U,  1U,  2U,  0U};
            TEST_ASSERT(rfd >= 0, "raw socket");
            memset(&sin, 0, sizeof(sin));
            sin.sin_family = AF_INET;
            sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            sin.sin_port = htons(ports[1]);
            if (connect(rfd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
                (void)send(rfd, fake_hello, sizeof(fake_hello), 0);
                sleep_ms(20U);
            }
            close(rfd);
        }

        pid_cli = fork();
        TEST_ASSERT(pid_cli >= 0, "fork tls cli");
        if (pid_cli == 0) {
            _exit(child_tls_worker(cfg_path, 0U, &cli_spec));
        }
        TEST_ASSERT(waitpid(pid_cli, &status_cli, 0) == pid_cli,
                    "waitpid tls cli");
        TEST_ASSERT(waitpid(pid_srv, &status_srv, 0) == pid_srv,
                    "waitpid tls srv");
        TEST_ASSERT(
            WIFEXITED(status_cli) && WEXITSTATUS(status_cli) == 0 &&
                WIFEXITED(status_srv) && WEXITSTATUS(status_srv) == 0,
            "honest TLS peers succeed after rejecting plaintext");
        (void)unlink(cfg_path);
    }

    /* 8. Classical P-256 certificate (even when signed by the trusted CA)
     * and classical-only key exchange (X25519) are rejected. */
    {
        tls_worker_spec_t specs[3];
        for (i = 0U; i < 3U; i++) {
            memset(&specs[i], 0, sizeof(specs[i]));
            specs[i].self_id = (uint8_t)(i + 1U);
            specs[i].enable_tls = 1;
            specs[i].cert_file = cert_path[i + 1U];
            specs[i].key_file = key_path[i + 1U];
            specs[i].ca_file = ca_crt_path;
            specs[i].connect_timeout_ms = 450U;
        }
        specs[0].cert_file = p256_p1_cert_path;
        specs[0].key_file = p256_key_path;
        run_tls_specs(3U, specs, 3U, 0);

        /* Rogue client presenting P-256 cert against honest server. */
        run_rogue_tls_rejection_test(0, cert_path[2], key_path[2],
                                     p256_p1_cert_path, p256_key_path,
                                     ca_crt_path, "X25519MLKEM768");
        /* Rogue server presenting P-256 cert against honest client. */
        run_rogue_tls_rejection_test(1, cert_path[1], key_path[1],
                                     p256_p2_cert_path, p256_key_path,
                                     ca_crt_path, "X25519MLKEM768");
        /* Rogue server offering classical X25519 only with ML-DSA-65 cert.
         */
        run_rogue_tls_rejection_test(1, cert_path[1], key_path[1],
                                     cert_path[2], key_path[2],
                                     ca_crt_path, "X25519");
    }

    /* Cleanup PKI artifacts and OpenSSL objects. */
    for (i = 1U; i <= 4U; i++) {
        (void)unlink(cert_path[i]);
        (void)unlink(key_path[i]);
        (void)unlink(self_cert_path[i]);
        (void)unlink(self_key_path[i]);
        X509_free(p_certs[i]);
        X509_free(s_certs[i]);
        EVP_PKEY_free(p_keys[i]);
    }
    (void)unlink(ca_crt_path);
    (void)unlink(ca2_crt_path);
    (void)unlink(wrong_ca_cert);
    (void)unlink(wrong_ca_key);
    (void)unlink(wrong_id_cert);
    (void)unlink(wrong_id_key);
    (void)unlink(dup_key_cert2);
    (void)unlink(p256_p1_cert_path);
    (void)unlink(p256_p2_cert_path);
    (void)unlink(p256_key_path);
    (void)unlink(peers_ca_path);
    (void)unlink(peers_self_path);
    (void)unlink(peers_bad_path);
    (void)rmdir(dir);

    X509_free(ca_cert);
    X509_free(ca2_cert);
    X509_free(w_ca_cert);
    X509_free(w_id_cert);
    X509_free(dup_cert2);
    X509_free(p256_p1_cert);
    X509_free(p256_p2_cert);
    EVP_PKEY_free(ca_key);
    EVP_PKEY_free(ca2_key);
    EVP_PKEY_free(w_key);
    EVP_PKEY_free(p256_key);

    printf(
        "  TLS 1.3 PQ identity binding (X25519MLKEM768 + ML-DSA-65, CA, "
        "SPKI pins, wrong CA/ID/dup/plaintext/P-256/X25519): OK\n");
}
#endif

/*
 * Shared egress queue: two meshes of two parties each, where both
 * processes of party 1 map one interface file (and both processes of
 * party 2 another). Both party-1 processes send one frame of S bytes at
 * the same instant t0. With one shared egress queue the frames leave one
 * after the other, so one arrives at t0 + ser + d and the other at
 * t0 + 2 ser + d; with private queues both would arrive at t0 + ser + d.
 */
#define SHNIC_PAYLOAD (256U * 1024U)
#define SHNIC_BPS 100000000ULL
#define SHNIC_DELAY_MS 10U

static int child_shnic_worker(const char *cfg_path, uint8_t self_id,
                              const char *nic_path, uint64_t t0,
                              const char *out_path)
{
    static uint8_t buf[SHNIC_PAYLOAD];
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t send_mask[NET_MAX_PEERS];
    uint8_t recv_mask[NET_MAX_PEERS];
    const uint8_t *send_bufs[NET_MAX_PEERS];
    size_t send_lens[NET_MAX_PEERS];
    net_round_tag_t tag;
    net_round_stats_t st;
    uint64_t now;
    FILE *fp;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.default_delay_ms = SHNIC_DELAY_MS;
    opts.bandwidth_bps = SHNIC_BPS;
    opts.bw_model = NET_BW_NIC;
    opts.sender_clock = 1;
    opts.nic_shared_path = nic_path;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net.nic_shared == NULL || net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    now = net_now_ns();
    if (now >= t0) {
        net_free(&net);
        return 5;
    }
    sleep_ms((uint32_t)((t0 - now) / MS_NS));
    while (net_now_ns() < t0) {
    }
    memset(send_mask, 0, sizeof(send_mask));
    memset(recv_mask, 0, sizeof(recv_mask));
    send_mask[1] = (uint8_t)(self_id == 1U);
    recv_mask[0] = (uint8_t)(self_id == 2U);
    send_bufs[1] = buf;
    send_lens[1] = sizeof(buf);
    tag.session_id = 77ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    if (net_round_exchange(&net, &tag, send_mask, send_bufs, send_lens,
                           recv_mask, rx_ptrs, rx_lens, &st) != 0) {
        net_free(&net);
        return 6;
    }
    if (self_id == 2U) {
        fp = fopen(out_path, "w");
        if (fp == NULL || rx_lens[0] != SHNIC_PAYLOAD) {
            if (fp != NULL) {
                fclose(fp);
            }
            net_free(&net);
            return 7;
        }
        fprintf(fp, "%" PRIu64 "\n", st.end_ns - t0);
        fclose(fp);
    }
    if (net_barrier(&net, 2ULL) != 0) {
        net_free(&net);
        return 8;
    }
    net_free(&net);
    return 0;
}

static void run_shared_nic_test(void)
{
    uint16_t ports[4];
    pid_t pids[4];
    char cfg_path[2][128];
    char nic_path[2][128];
    char out_path[2][128];
    uint64_t got[2];
    uint64_t t0;
    const uint64_t ser = net_ser_ns(
        (uint64_t)(NET_FRAME_HDR_BYTES + SHNIC_PAYLOAD), SHNIC_BPS);
    const uint64_t d = (uint64_t)SHNIC_DELAY_MS * MS_NS;
    const uint64_t tol = (uint64_t)(timing_tol_ms() * 1e6);
    size_t m, i;
    FILE *fp;

    pick_free_ports(ports, 4U);
    for (m = 0U; m < 2U; m++) {
        snprintf(cfg_path[m], sizeof(cfg_path[m]),
                 "test_net_shc%zu_%ld.tmp", m, (long)getpid());
        snprintf(nic_path[m], sizeof(nic_path[m]),
                 "test_net_shn%zu_%ld.tmp", m, (long)getpid());
        snprintf(out_path[m], sizeof(out_path[m]),
                 "test_net_sho%zu_%ld.tmp", m, (long)getpid());
        (void)unlink(nic_path[m]);
        fp = fopen(cfg_path[m], "w");
        TEST_ASSERT(fp != NULL, "write shared-nic config");
        fprintf(fp, "1 127.0.0.1 %u\n2 127.0.0.1 %u\n",
                (unsigned int)ports[2U * m],
                (unsigned int)ports[2U * m + 1U]);
        fclose(fp);
    }
    t0 = net_now_ns() + 500ULL * MS_NS;
    fflush(stdout);
    for (i = 0U; i < 4U; i++) {
        /* Process i: mesh i / 2, party i % 2 + 1; interface file of the
         * party, shared across the two meshes. */
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork shared-nic process");
        if (pid == 0) {
            _exit(child_shnic_worker(
                cfg_path[i / 2U], (uint8_t)(i % 2U + 1U), nic_path[i % 2U],
                t0, out_path[i / 2U]));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 4U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "shared-nic worker exited cleanly");
    }
    for (m = 0U; m < 2U; m++) {
        fp = fopen(out_path[m], "r");
        TEST_ASSERT(fp != NULL && fscanf(fp, "%" SCNu64, &got[m]) == 1,
                    "read shared-nic result");
        fclose(fp);
        (void)unlink(out_path[m]);
        (void)unlink(cfg_path[m]);
        (void)unlink(nic_path[m]);
    }
    if (got[0] > got[1]) {
        uint64_t tmp = got[0];
        got[0] = got[1];
        got[1] = tmp;
    }
    TEST_ASSERT(got[0] + 50000ULL >= ser + d && got[0] <= ser + d + tol,
                "first frame: t0 + ser + d");
    TEST_ASSERT(got[1] + 50000ULL >= 2ULL * ser + d &&
                    got[1] <= 2ULL * ser + d + tol,
                "second frame queued behind the first: t0 + 2 ser + d");
    printf(
        "  shared egress queue across two meshes: %.2f / %.2f ms "
        "(model %.2f / %.2f)\n",
        (double)got[0] / 1e6, (double)got[1] / 1e6,
        (double)(ser + d) / 1e6, (double)(2ULL * ser + d) / 1e6);
}

/*
 * Per-slot exchange semantics on real sockets (link model, no ingress
 * queue, so frames are only read inside the exchange loop):
 *   A. A frame that reached the receiver's socket before the deadline is
 *      DATA even when the receiver enters the round after its deadline.
 *   B. A peer that keeps its connections open but never reads does not
 *      stall the others: in 40 rounds of 512 KB frames sent to every
 *      peer, each round ends as soon as its read slots are decided, and
 *      the bytes the non-reader cannot take are shed once its backlog
 *      passes the admission bound.
 */
static int child_slot_worker(const char *cfg_path, uint8_t self_id,
                             size_t self_idx)
{
    static uint8_t tx[512U * 1024U];
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t slots[NET_MAX_PEERS];
    uint8_t mask[NET_MAX_PEERS];
    uint8_t none[NET_MAX_PEERS];
    net_round_tag_t tag;
    uint64_t worst_ns = 0ULL;
    int r;

    sleep_ms((uint32_t)(self_idx * 15U));
    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.bw_model = NET_BW_LINK;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    memset(tx, (int)self_id, sizeof(tx));
    tag.session_id = 30ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    if (self_idx == 2U) {
        /* The non-reader: connected, silent, reading nothing. */
        sleep_ms(6000U);
        net_free(&net);
        return 0;
    }
    memset(none, 0, sizeof(none));
    memset(mask, 0, sizeof(mask));
    mask[1U - self_idx] = 1U;
    if (self_idx == 1U) {
        if (net_round_broadcast(&net, &tag, mask, tx, 64U, none, rx_ptrs,
                                rx_lens, NULL) != 0) {
            net_free(&net);
            return 5;
        }
    } else {
        sleep_ms(100U);
        if (net_round_exchange_slots(&net, &tag, net_now_ns() - 1000000ULL,
                                     none, NULL, NULL, mask, rx_ptrs,
                                     rx_lens, slots, NULL) != 0 ||
            slots[1] != NET_SLOT_DATA || rx_lens[1] != 64U) {
            net_free(&net);
            return 6;
        }
    }
    for (r = 0; r < 40; r++) {
        uint64_t t0 = net_now_ns();
        tag.round_id = (uint16_t)(2 + r);
        if (net_round_broadcast_slots(&net, &tag, t0 + 2000000000ULL, NULL,
                                      tx, sizeof(tx), mask, rx_ptrs,
                                      rx_lens, slots, NULL) != 0) {
            net_free(&net);
            return 7;
        }
        if (slots[1U - self_idx] != NET_SLOT_DATA ||
            rx_lens[1U - self_idx] != sizeof(tx)) {
            fprintf(stderr, "slot worker %u: round %d slot %u len %zu\n",
                    (unsigned int)self_id, r,
                    (unsigned int)slots[1U - self_idx],
                    rx_lens[1U - self_idx]);
            net_free(&net);
            return 8;
        }
        if (net_now_ns() - t0 > worst_ns) {
            worst_ns = net_now_ns() - t0;
        }
    }
    /* Every frame goes to the non-reader too; no round may wait for it.
     */
    if (worst_ns > 1000000000ULL || net.quota_drops == 0ULL) {
        fprintf(stderr, "slot worker %u: worst round %.1f ms, shed %llu\n",
                (unsigned int)self_id, (double)worst_ns / 1e6,
                (unsigned long long)net.quota_drops);
        net_free(&net);
        return 10;
    }
    /* Rounds do not wait for writes; flush before closing. */
    (void)net_flush(&net, 1000U);
    net_free(&net);
    return 0;
}

static void run_slot_test(void)
{
    uint16_t ports[3];
    pid_t pids[3];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, 3U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_slot_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write slot config");
    for (i = 0U; i < 3U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);
    fflush(stdout);
    for (i = 0U; i < 3U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork slot process");
        if (pid == 0) {
            _exit(child_slot_worker(cfg_path, (uint8_t)(i + 1U), i));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 3U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "slot worker %zu: status %d\n", i + 1U,
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "slot worker exited cleanly");
    }
    (void)unlink(cfg_path);
    printf("  per-slot exchange (late judgment, non-reading peer): OK\n");
}

/*
 * A round that waits for a silent peer's slot while its own frame to that
 * peer is stuck (the peer reads nothing, so the kernel buffers are full
 * and the rest of the frame stays queued below the admission bound) must
 * sleep until the deadline, not poll in a loop: the process CPU time over
 * the round stays below 2% of its wall time.
 */
static int child_stall_worker(const char *cfg_path, uint8_t self_id,
                              size_t self_idx)
{
    /* At the admission bound, so the unsent rest of the frame counts as
     * owed to the silent peer for the whole round. */
    static uint8_t tx[NET_TX_ADMIT_BYTES];
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t slots[NET_MAX_PEERS];
    uint8_t mask[NET_MAX_PEERS];
    net_round_tag_t tag;
    struct timespec c0, c1;
    uint64_t t0, wall_ns, cpu_ns;
    size_t queued;

    sleep_ms((uint32_t)(self_idx * 15U));
    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.bw_model = NET_BW_LINK;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    if (self_idx == 1U) {
        /* The silent peer: connected, sending and reading nothing. */
        sleep_ms(2000U);
        net_free(&net);
        return 0;
    }
    memset(tx, 0x5A, sizeof(tx));
    memset(mask, 0, sizeof(mask));
    mask[1] = 1U;
    tag.session_id = 31ULL;
    tag.attempt_id = 0U;
    tag.round_id = 1U;
    (void)clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c0);
    t0 = net_now_ns();
    if (net_round_broadcast_slots(&net, &tag, t0 + 1000000000ULL, NULL, tx,
                                  sizeof(tx), mask, rx_ptrs, rx_lens,
                                  slots, NULL) != 0) {
        net_free(&net);
        return 5;
    }
    wall_ns = net_now_ns() - t0;
    (void)clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c1);
    cpu_ns = (uint64_t)(c1.tv_sec - c0.tv_sec) * 1000000000ULL +
             (uint64_t)c1.tv_nsec - (uint64_t)c0.tv_nsec;
    queued = net.peers[1].tx_len - net.peers[1].tx_pos;
    printf(
        "  stalled write to a silent peer: round %.1f ms, CPU %.1f ms, "
        "%zu B still queued\n",
        (double)wall_ns / 1e6, (double)cpu_ns / 1e6, queued);
    fflush(stdout);
    if (slots[1] != NET_SLOT_MISSING || wall_ns < 950000000ULL ||
        queued == 0U) {
        net_free(&net);
        return 6;
    }
    if (cpu_ns * 50ULL > wall_ns) {
        net_free(&net);
        return 7;
    }
    net_free(&net);
    return 0;
}

static void run_stall_test(void)
{
    uint16_t ports[2];
    pid_t pids[2];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, 2U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_stall_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write stall config");
    for (i = 0U; i < 2U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);
    fflush(stdout);
    for (i = 0U; i < 2U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork stall process");
        if (pid == 0) {
            _exit(child_stall_worker(cfg_path, (uint8_t)(i + 1U), i));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 2U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "stall worker %zu: status %d\n", i + 1U,
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "stall worker exited cleanly");
    }
    (void)unlink(cfg_path);
}

/*
 * First arrival decides a slot, also for frames that arrive before the
 * receiver reads their slot. Party 2 sends to party 1, before party 1
 * reads anything: frame A for slot T, seven frames for other later slots
 * (the future buffer is then full), a second frame B for slot T, a frame
 * X1 for slot S, and the frame of the current slot E. B is a later message
 * of T and is dropped; X1 is the first frame of S and cannot be buffered.
 * Party 1 then reads E, T (must be A), the seven slots, and signals party
 * 2, which only then sends X2 for slot S. Slot S must be MALFORMED: the
 * dropped first frame decides it, and X2 must not fill it.
 */
#define FA_FILL (NET_FUTURE_FRAMES - 1U)
static int child_first_arrival_worker(const char *cfg_path,
                                      uint8_t self_id, size_t self_idx)
{
    net_config_t cfg;
    net_options_t opts;
    net_ctx_t net;
    const uint8_t *rx_ptrs[NET_MAX_PEERS];
    size_t rx_lens[NET_MAX_PEERS];
    uint8_t slots[NET_MAX_PEERS];
    uint8_t peer[NET_MAX_PEERS];
    uint8_t none[NET_MAX_PEERS];
    uint8_t buf[64];
    net_round_tag_t tag;
    size_t k;

    if (net_config_load(&cfg, cfg_path) != 0) {
        return 2;
    }
    net_options_default(&opts);
    opts.bw_model = NET_BW_LINK;
    if (net_init_mesh(&net, &cfg, self_id, &opts) != 0) {
        return 3;
    }
    if (net_barrier(&net, 1ULL) != 0) {
        net_free(&net);
        return 4;
    }
    memset(none, 0, sizeof(none));
    memset(peer, 0, sizeof(peer));
    peer[1U - self_idx] = 1U;
    tag.session_id = 50ULL;
    tag.round_id = 1U;
#define FA_SEND(att, byte)                                                \
    do {                                                                  \
        tag.attempt_id = (att);                                           \
        memset(buf, (byte), sizeof(buf));                                 \
        if (net_round_broadcast_slots(                                    \
                &net, &tag, net_now_ns() + 2000000000ULL, peer, buf,      \
                sizeof(buf), none, rx_ptrs, rx_lens, slots, NULL) != 0) { \
            net_free(&net);                                               \
            return 5;                                                     \
        }                                                                 \
    } while (0)
#define FA_READ(att)                                                      \
    do {                                                                  \
        tag.attempt_id = (att);                                           \
        if (net_round_broadcast_slots(                                    \
                &net, &tag, net_now_ns() + 2000000000ULL, none, NULL, 0U, \
                peer, rx_ptrs, rx_lens, slots, NULL) != 0) {              \
            net_free(&net);                                               \
            return 6;                                                     \
        }                                                                 \
    } while (0)
    if (self_idx == 1U) {
        FA_SEND(1U, 0xA1);
        for (k = 0U; k < FA_FILL; k++) {
            FA_SEND(100U + (uint32_t)k, 0x10);
        }
        FA_SEND(1U, 0xB2);
        FA_SEND(200U, 0xC3);
        FA_SEND(0U, 0xE0);
        FA_READ(300U);
        if (slots[0] != NET_SLOT_DATA) {
            net_free(&net);
            return 7;
        }
        FA_SEND(200U, 0xD4);
        (void)net_flush(&net, 1000U);
        sleep_ms(500U);
        net_free(&net);
        return 0;
    }
    /* The receiver has not started yet: everything is on its socket. */
    sleep_ms(300U);
    FA_READ(0U);
    if (slots[1] != NET_SLOT_DATA || rx_lens[1] != sizeof(buf) ||
        rx_ptrs[1][0] != 0xE0) {
        net_free(&net);
        return 8;
    }
    FA_READ(1U);
    if (slots[1] != NET_SLOT_DATA || rx_ptrs[1][0] != 0xA1) {
        fprintf(stderr, "first arrival: slot T gave %u\n",
                (unsigned int)slots[1]);
        net_free(&net);
        return 9;
    }
    for (k = 0U; k < FA_FILL; k++) {
        FA_READ(100U + (uint32_t)k);
        if (slots[1] != NET_SLOT_DATA || rx_ptrs[1][0] != 0x10) {
            net_free(&net);
            return 10;
        }
    }
    FA_SEND(300U, 0x77);
    tag.attempt_id = 200U;
    if (net_round_broadcast_slots(&net, &tag, net_now_ns() + 1000000000ULL,
                                  none, NULL, 0U, peer, rx_ptrs, rx_lens,
                                  slots, NULL) != 0) {
        net_free(&net);
        return 11;
    }
    if (slots[1] != NET_SLOT_MALFORMED || rx_ptrs[1] != NULL ||
        rx_lens[1] != 0U) {
        fprintf(stderr, "first arrival: slot S gave %u (len %zu)\n",
                (unsigned int)slots[1], rx_lens[1]);
        net_free(&net);
        return 12;
    }
#undef FA_SEND
#undef FA_READ
    sleep_ms(300U);
    net_free(&net);
    return 0;
}

static void run_first_arrival_test(void)
{
    uint16_t ports[2];
    pid_t pids[2];
    char cfg_path[128];
    FILE *fp;
    size_t i;

    pick_free_ports(ports, 2U);
    snprintf(cfg_path, sizeof(cfg_path), "test_net_first_%ld.tmp",
             (long)getpid());
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write first-arrival config");
    for (i = 0U; i < 2U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);
    fflush(stdout);
    for (i = 0U; i < 2U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork first-arrival process");
        if (pid == 0) {
            _exit(child_first_arrival_worker(cfg_path, (uint8_t)(i + 1U),
                                             i));
        }
        pids[i] = pid;
    }
    for (i = 0U; i < 2U; i++) {
        int status = 0;
        TEST_ASSERT(waitpid(pids[i], &status, 0) == pids[i], "waitpid");
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "first-arrival worker %zu: status %d\n",
                    i + 1U, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "first-arrival worker exited cleanly");
    }
    (void)unlink(cfg_path);
    printf("  first arrival decides buffered and dropped slots: OK\n");
}

int main(void)
{
    printf("test_net (tls_compiled=%d):\n", net_tls_supported());
    test_config_parser();
    test_link_model();
    test_nic_model();
    test_wan_matrix();
    run_burst_test(NET_BW_LINK);
    run_burst_test(NET_BW_NIC);
    run_nic_socket_test();
    run_shared_nic_test();
    run_mesh_test(4U, 0, 0U);
    run_mesh_test(3U, 0, 35U);
    run_omit_test(0);
    run_omit_test(1);
    run_slot_test();
    run_first_arrival_test();
    run_stall_test();
    printf("  omission mode (closed peer, wrong round tag): OK\n");
    run_blame_test(0, 25);
    run_blame_test(1, 25);
    printf("  abort-mode blame after a cascade of closes: OK\n");
    if (net_tls_supported()) {
        run_mesh_test(4U, 1, 0U);
#ifdef SIEVE_ENABLE_TLS
        test_tls_identity_binding();
#endif
    }
    printf("test_net: PASS\n");
    return 0;
}
