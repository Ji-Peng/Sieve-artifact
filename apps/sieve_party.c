/*
 * Networked threshold party binary for Sieve ML-DSA.
 *
 * Supports execution modes over the full-mesh TCP (or TLS 1.3) transport
 * with user-space per-link delay emulation:
 *   - keygen:        dealer-free distributed ML-DSA key generation over
 * the MPC backend (15 rounds), writing party_<id>.bin (and pk.bin when
 * requested). Pass --dealer-keygen (or
 *                    --mode dealer-keygen) only for test-only coordinator
 *                    key distribution.
 *   - import:        exact distributed import of an existing FIPS 204
 *                    secret key held by a designated party (14 rounds),
 *                    verifying degree-t consistency, [-eta, eta] range via
 *                    the vanishing polynomial, and public-key t1
 * agreement.
 *   - prep:          dealer-free distributed presignature batch generation
 *                    (sieve_prep_batch_party over mpc_net_adapter_t),
 *                    storing non-overflowed bundles to disk.
 *   - sign:          3-round online threshold signing consuming K
 *                    presignatures per round batch and verifying every
 *                    output signature with mldsa-native.
 *   - pipeline:      end-to-end repeated distributed prep on demand
 *                    followed by 3-round online signing and verification
 *                    over one mesh.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#if defined(__GLIBC__) || defined(__linux__)
#    include <malloc.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#if defined(__linux__)
#    include <sys/prctl.h>
#endif
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "baselines/quorus2/q2_online.h"
#include "baselines/quorus2/q2lut_online.h"
#include "bundle_io.h"
#include "mpc/mpc.h"
#include "net/net.h"
#include "net/notice.h"
#include "prep/prep.h"
#include "protocol/journal.h"
#include "protocol/protocol.h"
#include "protocol/sched.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

#define PARTY_DEFAULT_K_44 9U
#define PARTY_DEFAULT_K_65 11U
#define PARTY_DEFAULT_K_87 8U

#define ROUND_TAG_R1 1U
#define ROUND_TAG_R2 2U
#define ROUND_TAG_R3 3U
#define ROUND_TAG_LEADER_SYNC 4U
#define ROUND_TAG_R4 5U
#define ROUND_TAG_R5 6U

/* Largest per-peer message of any online round in abort mode, A3 or B5. */
#define SIEVE_ROBUST_MAX_MSG_BYTES                                  \
    ((SIEVE_R1_MSG_BYTES > SIEVE_R3_MSG_BYTES) ? SIEVE_R1_MSG_BYTES \
                                               : SIEVE_R3_MSG_BYTES)

#define SESSION_DOMAIN_KEYGEN 0x4B47454E00000000ULL
#define SESSION_DOMAIN_IMPORT 0x494D505400000000ULL
#define SESSION_DOMAIN_PREP 0x5052455000000000ULL
#define SESSION_DOMAIN_Q2_DEALER 0x5132444C00000000ULL
#define SESSION_DOMAIN_Q2LUT_DEALER 0x51324C5400000000ULL

typedef enum {
    PARTY_MODE_SIGN = 0,
    PARTY_MODE_KEYGEN = 1,
    PARTY_MODE_PREP = 2,
    PARTY_MODE_PIPELINE = 3,
    PARTY_MODE_IMPORT = 4,
    PARTY_MODE_DEALER_KEYGEN = 5
} party_mode_t;

typedef enum {
    PARTY_PROTO_SIEVE = 0,
    PARTY_PROTO_QUORUS2 = 1,
    PARTY_PROTO_QUORUS2LUT = 2
} party_proto_t;

typedef struct {
    uint64_t wall_ns;
    uint64_t cpu_ns;
    uint64_t payload_sent;
    uint64_t wire_sent;
    uint64_t peer_sent[NET_MAX_PEERS];
} phase_metrics_t;

static uint32_t default_parallel_k(void)
{
#if MLD_CONFIG_PARAMETER_SET == 44
    return PARTY_DEFAULT_K_44;
#elif MLD_CONFIG_PARAMETER_SET == 65
    return PARTY_DEFAULT_K_65;
#else
    return PARTY_DEFAULT_K_87;
#endif
}

static struct rusage g_ru_mark;
static uint64_t g_wall_mark_ns;
#ifdef SIEVE_PROFILE
static uint64_t g_prof_mark[SPROF_COUNT];
#endif

/* Start of the measured signing phase for party_io_report. */
static void party_rusage_mark(void)
{
    (void)getrusage(RUSAGE_SELF, &g_ru_mark);
    g_wall_mark_ns = net_now_ns();
#ifdef SIEVE_PROFILE
    memcpy(g_prof_mark, g_sieve_prof_cycles, sizeof(g_prof_mark));
#endif
}

/*
 * With SIEVE_NET_STATS=1, print the transport counters and the resource
 * usage of the signing phase to stderr (one line per party).
 */
static void party_io_report(unsigned long id)
{
    const char *env = getenv("SIEVE_NET_STATS");
    struct rusage ru;
    net_io_stats_t st;
    double ut, stm;
    if (env == NULL || env[0] != '1' || g_wall_mark_ns == 0ULL) {
        return;
    }
    (void)getrusage(RUSAGE_SELF, &ru);
    net_io_stats_get(&st);
    ut = (double)(ru.ru_utime.tv_sec - g_ru_mark.ru_utime.tv_sec) * 1e3 +
         (double)(ru.ru_utime.tv_usec - g_ru_mark.ru_utime.tv_usec) / 1e3;
    stm = (double)(ru.ru_stime.tv_sec - g_ru_mark.ru_stime.tv_sec) * 1e3 +
          (double)(ru.ru_stime.tv_usec - g_ru_mark.ru_stime.tv_usec) / 1e3;
    fprintf(stderr,
            "NETSTATS party=%lu wall_ms=%.3f user_ms=%.3f sys_ms=%.3f "
            "minflt=%ld majflt=%ld vcsw=%ld ivcsw=%ld poll=%" PRIu64
            " poll_zero=%" PRIu64 " poll_empty=%" PRIu64
            " poll_ms=%.3f sleep=%" PRIu64 " sleep_ms=%.3f send=%" PRIu64
            " send_eagain=%" PRIu64 " send_B=%" PRIu64 " recv=%" PRIu64
            " recv_eagain=%" PRIu64 " recv_B=%" PRIu64 " copy_B=%" PRIu64
            " move_B=%" PRIu64 "\n",
            id, (double)(net_now_ns() - g_wall_mark_ns) / 1e6, ut, stm,
            ru.ru_minflt - g_ru_mark.ru_minflt,
            ru.ru_majflt - g_ru_mark.ru_majflt,
            ru.ru_nvcsw - g_ru_mark.ru_nvcsw,
            ru.ru_nivcsw - g_ru_mark.ru_nivcsw, st.poll_calls,
            st.poll_zero, st.poll_empty, (double)st.poll_ns / 1e6,
            st.sleep_calls, (double)st.sleep_ns / 1e6, st.send_calls,
            st.send_eagain, st.send_bytes, st.recv_calls, st.recv_eagain,
            st.recv_bytes, st.copy_bytes, st.move_bytes);
#ifdef SIEVE_PROFILE
    {
        /* Online phase timers (counter ticks) since the signing start. */
        uint64_t tot = 0ULL;
        int k;
        for (k = (int)SPROF_ONL_R1_SEND; k <= (int)SPROF_ONL_R3_PACK_VER;
             k++) {
            tot += g_sieve_prof_cycles[k] - g_prof_mark[k];
        }
        fprintf(stderr, "ONLPROF party=%lu online_ticks=%" PRIu64, id,
                tot);
        for (k = (int)SPROF_ONL_R1_SEND; k <= (int)SPROF_ONL_R3_PACK_VER;
             k++) {
            fprintf(stderr, " %d=%" PRIu64, k - (int)SPROF_ONL_R1_SEND,
                    g_sieve_prof_cycles[k] - g_prof_mark[k]);
        }
        fprintf(stderr, "\n");
    }
#endif
}

static uint64_t party_cpu_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t party_real_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int fill_os_random(uint8_t *buf, size_t len)
{
    return mpc_os_random(buf, len);
}

static void derive_seeded_bytes(uint8_t *out, size_t out_len,
                                uint64_t seed, uint64_t sub_idx,
                                uint8_t party_id, uint8_t domain)
{
    uint8_t in[24];
    size_t i;
    for (i = 0U; i < 8U; i++) {
        in[i] = (uint8_t)((seed >> (8U * i)) & 0xFFU);
        in[8U + i] = (uint8_t)((sub_idx >> (8U * i)) & 0xFFU);
    }
    in[16] = party_id;
    in[17] = domain;
    in[18] = (uint8_t)(MLD_CONFIG_PARAMETER_SET & 0xFF);
    in[19] = 'S';
    in[20] = 'V';
    in[21] = 'N';
    in[22] = 'D';
    in[23] = 1U;
    mld_shake256(out, out_len, in, sizeof(in));
}

static void derive_default_key_sid(uint8_t sid_out[SIEVE_SID_BYTES],
                                   size_t n, size_t t,
                                   const uint8_t *parties, uint32_t rep)
{
    static const uint8_t k_prefix[16] = "SIEVE-KEY-SID-V1";
    uint8_t in[32U + SHAMIR_MAX_PARTIES];
    size_t pos = 0U;

    memcpy(in + pos, k_prefix, 16U);
    pos += 16U;
    bio_store_le32(in + pos, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    pos += 4U;
    bio_store_le32(in + pos, (uint32_t)n);
    pos += 4U;
    bio_store_le32(in + pos, (uint32_t)t);
    pos += 4U;
    bio_store_le32(in + pos, rep);
    pos += 4U;
    memcpy(in + pos, parties, n);
    pos += n;
    mld_shake256(sid_out, SIEVE_SID_BYTES, in, pos);
}

static void derive_session_sid(uint8_t sid_out[SIEVE_SID_BYTES],
                               const uint8_t sid_base[SIEVE_SID_BYTES],
                               uint64_t sig_idx)
{
    uint8_t in[SIEVE_SID_BYTES + 8U];
    size_t i;
    memcpy(in, sid_base, SIEVE_SID_BYTES);
    for (i = 0U; i < 8U; i++) {
        in[SIEVE_SID_BYTES + i] = (uint8_t)((sig_idx >> (8U * i)) & 0xFFU);
    }
    mld_shake256(sid_out, SIEVE_SID_BYTES, in, sizeof(in));
}

static void derive_session_msg(uint8_t msg_out[32], uint64_t sig_idx)
{
    static const uint8_t prefix[16] = "SIEVE-SIGN-MSG01";
    uint8_t in[24];
    size_t i;
    memcpy(in, prefix, 16U);
    for (i = 0U; i < 8U; i++) {
        in[16U + i] = (uint8_t)((sig_idx >> (8U * i)) & 0xFFU);
    }
    mld_shake256(msg_out, 32U, in, sizeof(in));
}

static int load_binary_file(const char *path, uint8_t **buf_out,
                            size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;

    if (fp == NULL) {
        return -1;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    buf = (uint8_t *)malloc((sz == 0L) ? 1U : (size_t)sz);
    if (buf == NULL) {
        fclose(fp);
        return -1;
    }
    if (sz > 0L && fread(buf, 1U, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *buf_out = buf;
    *len_out = (size_t)sz;
    return 0;
}

static int save_binary_atomic(const char *path, const uint8_t *buf,
                              size_t len)
{
    char tmp_path[1088];
    FILE *fp;

    if ((size_t)snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path) >=
        sizeof(tmp_path)) {
        return -1;
    }
    fp = fopen(tmp_path, "wb");
    if (fp == NULL) {
        return -1;
    }
    if (bio_write_exact(fp, buf, len) != 0) {
        fclose(fp);
        (void)remove(tmp_path);
        return -1;
    }
    if (fclose(fp) != 0) {
        (void)remove(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        (void)remove(tmp_path);
        return -1;
    }
    return 0;
}

static void snap_begin(phase_metrics_t *snap, const net_ctx_t *net)
{
    size_t i;
    memset(snap, 0, sizeof(*snap));
    snap->payload_sent = net->total_payload_sent;
    snap->wire_sent = net->total_wire_sent;
    for (i = 0U; i < net->n; i++) {
        snap->peer_sent[i] = net->peers[i].payload_bytes_sent;
    }
    snap->cpu_ns = party_cpu_ns();
    snap->wall_ns = net_now_ns();
}

static void snap_accum(phase_metrics_t *acc, const phase_metrics_t *snap,
                       const net_ctx_t *net)
{
    uint64_t wall_end = net_now_ns();
    uint64_t cpu_end = party_cpu_ns();
    size_t i;

    acc->wall_ns += (wall_end - snap->wall_ns);
    acc->cpu_ns += (cpu_end - snap->cpu_ns);
    acc->payload_sent += (net->total_payload_sent - snap->payload_sent);
    acc->wire_sent += (net->total_wire_sent - snap->wire_sent);
    for (i = 0U; i < net->n; i++) {
        acc->peer_sent[i] +=
            (net->peers[i].payload_bytes_sent - snap->peer_sent[i]);
    }
}

/* Network context whose late-ingress counter goes into eval rows. */
static const net_ctx_t *eval_net = NULL;

/* Per-signature scheduling metrics of the next "sign" eval row. */
typedef struct {
    int valid;
    int has_real_ts;
    uint64_t attempts;
    uint32_t waves;
    int64_t winning_index;
    double req_latency_ms;
    const char *profile;
    const char *r1_header;
    uint64_t req_t0_real_ns;
    uint64_t req_t1_real_ns;
} eval_sched_t;
static eval_sched_t eval_sched;

static void write_eval_row(FILE *eval_fp, size_t n, size_t t,
                           unsigned long party_id, uint32_t kb,
                           uint32_t delay_ms, const char *phase,
                           uint32_t rep_idx, const phase_metrics_t *acc,
                           size_t self_idx, size_t rounds, size_t items_ok,
                           int verified)
{
    double lat_ms;
    double cpu_ms;
    double per_peer;
    uint64_t max_peer = 0ULL;
    size_t i;

    if (eval_fp == NULL) {
        return;
    }
    lat_ms = (double)acc->wall_ns / 1e6;
    cpu_ms = (double)acc->cpu_ns / 1e6;
    per_peer =
        (n > 1U) ? ((double)acc->payload_sent / (double)(n - 1U)) : 0.0;
    for (i = 0U; i < n; i++) {
        if (i != self_idx && acc->peer_sent[i] > max_peer) {
            max_peer = acc->peer_sent[i];
        }
    }

    fprintf(
        eval_fp,
        "ML-DSA-%d,%zu,%zu,%lu,%" PRIu32 ",%" PRIu32 ",%s,%" PRIu32
        ",%.3f,%.3f,%" PRIu64 ",%.2f,%" PRIu64 ",%" PRIu64
        ",%zu,%zu,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu32 ",%" PRId64
        ",%.3f,%s,%s,%" PRIu64 ",%" PRIu64 "\n",
        MLD_CONFIG_PARAMETER_SET, n, t, party_id, kb, delay_ms, phase,
        rep_idx, lat_ms, cpu_ms, acc->payload_sent, per_peer, max_peer,
        acc->wire_sent, rounds, items_ok, verified,
        (eval_net != NULL) ? eval_net->ingress_late_frames : (uint64_t)0,
        eval_sched.valid ? eval_sched.attempts : (uint64_t)0,
        eval_sched.valid ? eval_sched.waves : 0U,
        eval_sched.valid ? eval_sched.winning_index : (int64_t)-1,
        eval_sched.valid ? eval_sched.req_latency_ms : 0.0,
        eval_sched.valid ? eval_sched.profile : "-",
        eval_sched.valid ? eval_sched.r1_header : "-",
        eval_sched.has_real_ts ? eval_sched.req_t0_real_ns : (uint64_t)0,
        eval_sched.has_real_ts ? eval_sched.req_t1_real_ns : (uint64_t)0);
    fflush(eval_fp);
}

static sieve_presig_bundle_t *grow_secret_bundles(
    sieve_presig_bundle_t *old, size_t old_cap, size_t new_cap)
{
    sieve_presig_bundle_t *grown;
    if (new_cap > SIZE_MAX / sizeof(*grown) || new_cap < old_cap)
        return NULL;
    grown = malloc(new_cap * sizeof(*grown));
    if (grown == NULL)
        return NULL;
    if (old != NULL) {
        memcpy(grown, old, old_cap * sizeof(*grown));
        sieve_wipe(old, old_cap * sizeof(*grown));
        free(old);
    }
    return grown;
}

static int append_ready_bundles(sieve_presig_bundle_t **pool_io,
                                size_t *count_io, size_t *cap_io,
                                const sieve_presig_bundle_t *batch_in,
                                const uint8_t *ov_flags, size_t batch_B,
                                size_t *ready_added_out)
{
    size_t added = 0U;
    size_t m;

    for (m = 0U; m < batch_B; m++) {
        if (ov_flags[m] != 0U || batch_in[m].consumed != 0) {
            continue;
        }
        if (*count_io == *cap_io) {
            size_t new_cap =
                (*cap_io == 0U) ? (batch_B * 2U) : (*cap_io * 2U);
            sieve_presig_bundle_t *grown =
                grow_secret_bundles(*pool_io, *cap_io, new_cap);
            if (grown == NULL) {
                return -1;
            }
            *pool_io = grown;
            *cap_io = new_cap;
        }
        (*pool_io)[*count_io] = batch_in[m];
        (*count_io)++;
        added++;
    }
    if (ready_added_out != NULL) {
        *ready_added_out = added;
    }
    return 0;
}

static int is_valid_verify_kappa_opt(unsigned long k)
{
    if (k == 0UL) {
        return 1;
    }
    return (k >= 2UL && k <= 4096UL && (k & (k - 1UL)) == 0UL) ? 1 : 0;
}

static int parse_verify_kappa_arg(const char *arg, size_t *k1_out,
                                  size_t *k2_out)
{
    char *end1 = NULL;
    unsigned long k1, k2;

    if (arg == NULL || arg[0] == '\0' || arg[0] == '-') {
        return -1;
    }
    k1 = strtoul(arg, &end1, 10);
    if (end1 == arg || !is_valid_verify_kappa_opt(k1)) {
        return -1;
    }
    if (*end1 == '\0') {
        *k1_out = (size_t)k1;
        *k2_out = (size_t)k1;
        return 0;
    }
    if (*end1 == ',' || *end1 == ':') {
        char *end2 = NULL;
        const char *p2 = end1 + 1;
        if (p2[0] == '\0' || p2[0] == '-') {
            return -1;
        }
        k2 = strtoul(p2, &end2, 10);
        if (end2 == p2 || *end2 != '\0' ||
            !is_valid_verify_kappa_opt(k2)) {
            return -1;
        }
        *k1_out = (size_t)k1;
        *k2_out = (size_t)k2;
        return 0;
    }
    return -1;
}

static int run_one_prep_batch(
    mpc_party_t *mpc_party, mpc_net_adapter_t *adapter, net_ctx_t *net,
    const sieve_party_key_t *key, const uint8_t sid_base[SIEVE_SID_BYTES],
    uint64_t batch_seq, uint64_t bid_offset, size_t batch_B,
    sieve_online_mode_t online_mode, size_t d_w1,
    sieve_prep_open_mode_t open_mode,
    const sieve_prep_verify_opts_t *vopts, sieve_presig_bundle_t **pool_io,
    size_t *count_io, size_t *cap_io, phase_metrics_t *acc_out,
    size_t *rounds_out, size_t *ready_out)
{
    sieve_presig_bundle_t *batch_buf = NULL;
    uint8_t *ov_buf = NULL;
    uint64_t *bids = NULL;
    phase_metrics_t snap;
    size_t m;
    int rc = -1;

    batch_buf =
        (sieve_presig_bundle_t *)calloc(batch_B, sizeof(*batch_buf));
    ov_buf = (uint8_t *)calloc(batch_B, sizeof(uint8_t));
    bids = (uint64_t *)malloc(batch_B * sizeof(uint64_t));
    if (batch_buf == NULL || ov_buf == NULL || bids == NULL) {
        goto done;
    }

    for (m = 0U; m < batch_B; m++) {
        bids[m] = bid_offset + batch_seq * (uint64_t)batch_B +
                  (uint64_t)m + 1ULL;
    }

    adapter->session_id =
        SESSION_DOMAIN_PREP | (batch_seq & 0xFFFFFFFFULL);
    adapter->attempt_id = (uint32_t)(batch_seq & 0xFFFFFFFFULL);
    mpc_party_reset_stats(mpc_party);

    memset(acc_out, 0, sizeof(*acc_out));
    snap_begin(&snap, net);
    if (sieve_prep_batch_party_opts(
            mpc_party, key, sid_base, bids, batch_B, online_mode, d_w1,
            open_mode, vopts, batch_buf, ov_buf, NULL) != SIEVE_PREP_OK) {
        goto done;
    }
    snap_accum(acc_out, &snap, net);

    if (append_ready_bundles(pool_io, count_io, cap_io, batch_buf, ov_buf,
                             batch_B, ready_out) != 0) {
        goto done;
    }
    *rounds_out = mpc_party->rounds_executed;
    rc = 0;

done:
    free(bids);
    free(ov_buf);
    sieve_presig_bundles_free(batch_buf, batch_B);
    return rc;
}

/* ---------------------------------------------------------------------
 * Sustained operation: concurrent preprocessing and open-loop signing.
 *
 * One signing instance of a party is one online process plus several
 * preprocessing worker processes, each on its own mesh. Workers write the
 * ready presignatures of every batch to a spool directory; the online
 * process ingests the batch files strictly in batch order, so all
 * parties hold the same pool sequence and consume the same presignature
 * identifiers as a single process that ran the same batches in order.
 * A small shared gate file (one per party and instance) carries the pool
 * state from the online process to the workers.
 *
 * Refill rule: with pool level L (unconsumed presignatures), I batches
 * ingested, target H and batch size B, a worker may start batch j iff
 *   j < I + ceil((H - L) / B)   (no batch beyond I when L >= H).
 * Batch I is always allowed when the online process waits for it (then
 * L < K <= H), so the rule cannot deadlock. Every party applies the rule
 * to the same (I, L) sequence, so a party that opens a batch early only
 * waits at the batch's first barrier for the others.
 * --------------------------------------------------------------------- */
typedef struct {
    _Atomic uint64_t ingested_batches;
    _Atomic uint64_t level;
    _Atomic uint64_t stop;
    _Atomic uint64_t written_batches;
} spool_gate_t;

typedef struct {
    const char *spool_dir;
    const char *gate_path;
    const char *log_prefix;
    uint64_t pool_target;
    uint64_t warmup_presigs;
    double arrival_rate;
    double duration_s;
    uint64_t arrival_seed;
    uint32_t lane;
    uint32_t lanes;
    uint32_t batch_first;
    uint32_t batch_stride;
} sustained_opts_t;

#define SPOOL_MAGIC 0x50535653U
#define SPOOL_VERSION 1U
#define SPOOL_HDR_BYTES 24U
#define SPOOL_POLL_NS 1000000ULL
#define SPOOL_STALL_LIMIT_NS (1800ULL * 1000000000ULL)
/* Lane index occupies the upper bits of the batch sequence number, so
 * batches of different instances never share a session or bundle id. */
#define SPOOL_LANE_SHIFT 24U

static spool_gate_t *spool_gate_map(const char *path)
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
    if ((size_t)stbuf.st_size < sizeof(spool_gate_t) &&
        ftruncate(fd, (off_t)sizeof(spool_gate_t)) != 0) {
        close(fd);
        return NULL;
    }
    p = mmap(NULL, sizeof(spool_gate_t), PROT_READ | PROT_WRITE,
             MAP_SHARED, fd, 0);
    close(fd);
    return (p == MAP_FAILED) ? NULL : (spool_gate_t *)p;
}

static void sleep_ns(uint64_t ns)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(ns / 1000000000ULL);
    ts.tv_nsec = (long)(ns % 1000000000ULL);
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

/* 1 if a worker may start lane-local batch `j` (refill rule above). */
static int spool_gate_allows(const spool_gate_t *g, uint64_t j,
                             uint64_t target, uint64_t batch_B)
{
    uint64_t ing = atomic_load(&g->ingested_batches);
    uint64_t lvl = atomic_load(&g->level);
    uint64_t room;

    if (lvl >= target) {
        return j < ing;
    }
    room = (target - lvl + batch_B - 1ULL) / batch_B;
    return j < ing + room;
}

static void spool_batch_path(char *out, size_t cap, const char *dir,
                             uint64_t j, const char *ext)
{
    (void)snprintf(out, cap, "%s/b%08" PRIu64 ".%s", dir, j, ext);
}

/* Write the `count` ready bundles of batch `j` to the spool atomically
 * (temporary file, then rename). The file holds the in-memory layout and
 * is read back only by the same binary on the same host. */
static int spool_write_batch(const char *dir, uint64_t j,
                             const sieve_presig_bundle_t *b, size_t count)
{
    char tmp[4096];
    char fin[4096];
    uint8_t hdr[SPOOL_HDR_BYTES];
    FILE *fp;
    int rc = -1;

    spool_batch_path(tmp, sizeof(tmp), dir, j, "tmp.XXXXXX");
    spool_batch_path(fin, sizeof(fin), dir, j, "bin");
    memset(hdr, 0, sizeof(hdr));
    bio_store_le32(hdr, SPOOL_MAGIC);
    bio_store_le32(hdr + 4, SPOOL_VERSION);
    bio_store_le32(hdr + 8, (uint32_t)MLD_CONFIG_PARAMETER_SET);
    bio_store_le32(hdr + 12, (uint32_t)sizeof(sieve_presig_bundle_t));
    bio_store_le32(hdr + 16, (uint32_t)count);
    fp = bio_secret_temp(tmp);
    if (fp == NULL) {
        return -1;
    }
    if (bio_write_exact(fp, hdr, sizeof(hdr)) == 0 &&
        (count == 0U || bio_write_exact(fp, b, count * sizeof(*b)) == 0)) {
        rc = 0;
    }
    if (bio_secret_close(fp) != 0) {
        rc = -1;
    }
    if (rc == 0 && rename(tmp, fin) != 0) {
        rc = -1;
    }
    if (rc != 0) {
        (void)unlink(tmp);
    }
    return rc;
}

/*
 * Ingest every spool file that continues the batch sequence: batch
 * `*next_batch`, then the next one, and so on. Consumed bundles in front
 * of the pool cursor are dropped first (the pool's identifier offset
 * grows by the same amount, so identifiers stay those of one long pool).
 * Returns the number of batches ingested, or -1 on error.
 */
static int spool_ingest(const char *dir, uint64_t *next_batch,
                        sieve_presig_pool_t *pool,
                        sieve_presig_bundle_t **bundles_io,
                        size_t *count_io, size_t *cap_io,
                        uint64_t *ready_total_io)
{
    int got = 0;

    for (;;) {
        char path[4096];
        uint8_t hdr[SPOOL_HDR_BYTES];
        FILE *fp;
        uint32_t cnt;
        size_t keep;
        uint64_t new_off;

        spool_batch_path(path, sizeof(path), dir, *next_batch, "bin");
        fp = fopen(path, "rb");
        if (fp == NULL) {
            return (errno == ENOENT) ? got : -1;
        }
        if (bio_read_exact(fp, hdr, sizeof(hdr)) != 0 ||
            bio_load_le32(hdr) != SPOOL_MAGIC ||
            bio_load_le32(hdr + 4) != SPOOL_VERSION ||
            bio_load_le32(hdr + 8) != (uint32_t)MLD_CONFIG_PARAMETER_SET ||
            bio_load_le32(hdr + 12) !=
                (uint32_t)sizeof(sieve_presig_bundle_t)) {
            fclose(fp);
            return -1;
        }
        cnt = bio_load_le32(hdr + 16);

        /* Compact: drop the consumed prefix before the cursor. */
        if (pool->cursor > 0U) {
            keep = *count_io - pool->cursor;
            new_off = pool->id_offset + (uint64_t)pool->cursor;
            sieve_wipe(*bundles_io, pool->cursor * sizeof(**bundles_io));
            memmove(*bundles_io, *bundles_io + pool->cursor,
                    keep * sizeof(**bundles_io));
            sieve_wipe(*bundles_io + keep,
                       pool->cursor * sizeof(**bundles_io));
            *count_io = keep;
            sieve_presig_pool_free(pool);
            if (sieve_presig_pool_init(pool, *bundles_io, keep, new_off,
                                       NULL) != 0) {
                fclose(fp);
                return -1;
            }
        }
        if (*count_io + cnt > *cap_io) {
            size_t new_cap = (*cap_io == 0U) ? 64U : *cap_io;
            sieve_presig_bundle_t *grown;
            while (new_cap < *count_io + cnt) {
                new_cap *= 2U;
            }
            grown = grow_secret_bundles(*bundles_io, *cap_io, new_cap);
            if (grown == NULL) {
                fclose(fp);
                return -1;
            }
            *bundles_io = grown;
            *cap_io = new_cap;
        }
        if (cnt > 0U &&
            bio_read_exact(fp, *bundles_io + *count_io,
                           (size_t)cnt * sizeof(**bundles_io)) != 0) {
            fclose(fp);
            return -1;
        }
        fclose(fp);
        (void)unlink(path);
        *count_io += cnt;
        sieve_presig_pool_update_storage(pool, *bundles_io, *count_io);
        *ready_total_io += cnt;
        (*next_batch)++;
        got++;
    }
}

/* Unconsumed presignatures from the pool cursor on. */
static uint64_t spool_level(const sieve_presig_pool_t *pool, size_t count)
{
    return (count > pool->cursor) ? (uint64_t)(count - pool->cursor)
                                  : 0ULL;
}

/* Exponential inter-arrival time in ns with mean 1/rate seconds, from a
 * SplitMix64 stream (identical at every party for one seed). */
static uint64_t arrival_gap_ns(uint64_t *state, double rate)
{
    uint64_t z;
    double u;

    *state += 0x9E3779B97F4A7C15ULL;
    z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    /* u in (0, 1]. */
    u = ((double)(z >> 11) + 1.0) / 9007199254740992.0;
    return (uint64_t)llround(-log(u) / rate * 1e9);
}

/*
 * Per-attempt slice length of round `r` (0-based) of a robust mode. In
 * Mode B5 the slice is the packet without its tag digest: frames of rounds
 * >= 2 carry one wave digest after the slices instead.
 */
static size_t robust_msg_bytes(sieve_online_mode_t m, size_t r)
{
    static const size_t a3[3] = {SIEVE_R1_MSG_BYTES, SIEVE_R2_MSG_BYTES,
                                 SIEVE_R3_MSG_BYTES};
    static const size_t b5[5] = {
        SIEVE_B5_R1_MSG_BYTES, SIEVE_B5_R2_MSG_BYTES,
        SIEVE_B5_R3_MSG_BYTES, SIEVE_B5_R4_MSG_BYTES,
        SIEVE_B5_R5_MSG_BYTES};
    if (m == SIEVE_MODE_ROBUST_A3) {
        return (r < 3U) ? a3[r] : 0U;
    }
    return (r < 5U) ? b5[r] - (r > 0U ? SIEVE_B5_DIGEST_BYTES : 0U) : 0U;
}

/*
 * Digest that a Mode-B5 frame of rounds >= 2 carries: the wave header
 * (sid, mu, wave, first index, count) and the tag digests of all attempts,
 * which add the pids and the party set.
 */
static void robust_wave_digest(uint8_t out[SIEVE_B5_DIGEST_BYTES],
                               const sieve_wave_hdr_t *hdr,
                               const sieve_online_state_t *states,
                               size_t count)
{
    static const uint8_t domain[] = "SIEVE-B5-WAVE";
    uint8_t meta[12];
    mld_shake256ctx ctx;
    size_t i;
    bio_store_le32(meta, hdr->wave);
    bio_store_le32(meta + 4, hdr->first_idx);
    bio_store_le32(meta + 8, (uint32_t)count);
    mld_shake256_init(&ctx);
    mld_shake256_absorb(&ctx, domain, sizeof(domain));
    mld_shake256_absorb(&ctx, hdr->sid, sizeof(hdr->sid));
    mld_shake256_absorb(&ctx, hdr->mu, sizeof(hdr->mu));
    mld_shake256_absorb(&ctx, meta, sizeof(meta));
    for (i = 0U; i < count; i++) {
        mld_shake256_absorb(&ctx, states[i].tag_digest,
                            SIEVE_B5_DIGEST_BYTES);
    }
    mld_shake256_finalize(&ctx);
    mld_shake256_squeeze(out, SIEVE_B5_DIGEST_BYTES, &ctx);
    mld_shake256_release(&ctx);
}

/* Round `r` send step of robust Mode A3 or B5; 0 on success. */
static int robust_round_send(
    sieve_online_mode_t m, size_t r, sieve_online_state_t *st,
    const sieve_party_key_t *key, sieve_presig_bundle_t *b,
    const uint8_t sid[SIEVE_SID_BYTES], uint64_t pid,
    const uint8_t mu[MLDSA_CRHBYTES], uint8_t *out)
{
    if (m == SIEVE_MODE_ROBUST_A3) {
        switch (r) {
            case 0U:
                return sieve_online_a3_round1_send(st, key, b, sid, pid,
                                                   mu, out);
            case 1U:
                return sieve_online_a3_round2_send(st, b, out);
            case 2U:
                return sieve_online_a3_round3_send(st, out);
            default:
                return -1;
        }
    }
    switch (r) {
        case 0U:
            return sieve_online_b5_round1_send(st, key, b, sid, pid, mu,
                                               out);
        case 1U:
            return sieve_online_b5_round2_send(st, b, out);
        case 2U:
            return sieve_online_b5_round3_send(st, b, out);
        case 3U:
            return sieve_online_b5_round4_send(st, b, out);
        case 4U:
            return sieve_online_b5_round5_send(st, b, out);
        default:
            return -1;
    }
}

/*
 * Round `r` receive step of robust Mode A3 or B5. Intermediate rounds
 * return 0 on success; the last round returns SIEVE_SIGN_ACCEPT,
 * SIEVE_SIGN_REJECT or SIEVE_SIGN_ABORT.
 */
static int robust_round_recv(sieve_online_mode_t m, size_t r,
                             sieve_online_state_t *st,
                             const sieve_party_key_t *key,
                             const sieve_presig_bundle_t *b,
                             const uint8_t *const *msgs,
                             const size_t *lens, uint8_t *sig_out)
{
    if (m == SIEVE_MODE_ROBUST_A3) {
        switch (r) {
            case 0U:
                return sieve_online_a3_round1_recv(st, key, msgs, lens);
            case 1U:
                return sieve_online_a3_round2_recv(st, key, b, msgs, lens);
            case 2U:
                return sieve_online_a3_round3_recv(st, key, msgs, lens,
                                                   sig_out);
            default:
                return SIEVE_SIGN_ABORT;
        }
    }
    switch (r) {
        case 0U:
            return sieve_online_b5_round1_recv(st, key, msgs, lens);
        case 1U:
            return sieve_online_b5_round2_recv(st, key, msgs, lens);
        case 2U:
            return sieve_online_b5_round3_recv(st, key, b, msgs, lens);
        case 3U:
            return sieve_online_b5_round4_recv(st, key, msgs, lens);
        case 4U:
            return sieve_online_b5_round5_recv(st, key, msgs, lens,
                                               sig_out);
        default:
            return SIEVE_SIGN_ABORT;
    }
}

/*
 * Name the failed exchange and, per peer, the transport fault recorded
 * for it (end of stream, reset, deadline, wrong tag), with the deadline
 * in force, so that a failed run can be diagnosed from its log.
 */
static void report_round_failure(const net_ctx_t *net, unsigned long id,
                                 const char *what)
{
    size_t i;
    fprintf(stderr, "sieve_party[%lu]: %s net error (deadline %u ms):", id,
            what, (unsigned int)net->io_timeout_ms);
    for (i = 0U; i < net->n; i++) {
        net_fault_kind_t kind;
        if (i == net->self_idx) {
            continue;
        }
        kind = net_peer_fault_kind(net, i);
        if (kind != NET_FAULT_NONE) {
            fprintf(stderr, " party %u: %s",
                    (unsigned int)net->peers[i].party_id,
                    net_fault_kind_name(kind));
        }
    }
    fprintf(stderr, "\n");
}

static int run_one_q2_dealer_batch(
    net_ctx_t *net, const sieve_party_key_t *key, q2_dealer_t *q2_dealer,
    q2_attempt_bundle_t *q2_all_bundles, uint8_t *q2_wire_blob,
    q2_attempt_bundle_t *q2_batch_out, size_t count_k, uint64_t *seq_io,
    uint64_t *barrier_io)
{
    size_t p_i, m;
    int rc = -1;

    if (net_barrier(net, (*barrier_io)++) != 0) {
        return -1;
    }

    /* Dealer distribution is outside the measured online phase. */
    net_set_emulation_muted(net, 1);

    for (m = 0U; m < count_k; m++) {
        net_round_tag_t dtag;
        uint8_t send_mask[NET_MAX_PEERS];
        uint8_t recv_mask[NET_MAX_PEERS];
        const uint8_t *send_bufs[NET_MAX_PEERS];
        size_t send_lens[NET_MAX_PEERS];
        const uint8_t *rx_ptrs[NET_MAX_PEERS];
        size_t rx_lens[NET_MAX_PEERS];
        uint64_t cur_seq = (*seq_io)++;

        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        memset(send_bufs, 0, sizeof(send_bufs));
        memset(send_lens, 0, sizeof(send_lens));

        dtag.session_id =
            SESSION_DOMAIN_Q2_DEALER | (cur_seq & 0xFFFFFFFFULL);
        dtag.attempt_id = (uint32_t)(cur_seq & 0xFFFFFFFFULL);
        dtag.round_id = 1U;

        if (net->self_idx == 0U) {
            if (q2_dealer_presign(q2_dealer, q2_all_bundles, NULL) != 0) {
                goto restore;
            }
            {
                /*
                 * Test hook: SIEVE_TEST_DEALER_DELAY_MS stretches the
                 * dealer's work per attempt, which the other parties wait
                 * out under the setup deadline.
                 */
                const char *dly = getenv("SIEVE_TEST_DEALER_DELAY_MS");
                if (dly != NULL && atoi(dly) > 0) {
                    struct timespec ts;
                    ts.tv_sec = (time_t)(atoi(dly) / 1000);
                    ts.tv_nsec = (long)(atoi(dly) % 1000) * 1000000L;
                    (void)nanosleep(&ts, NULL);
                }
            }
            q2_batch_out[m] = q2_all_bundles[0];
            for (p_i = 1U; p_i < key->n; p_i++) {
                uint8_t *dst =
                    q2_wire_blob + (p_i - 1U) * Q2_BUNDLE_WIRE_BYTES;
                q2_bundle_pack_wire(dst, &q2_all_bundles[p_i]);
                send_mask[p_i] = 1U;
                send_bufs[p_i] = dst;
                send_lens[p_i] = Q2_BUNDLE_WIRE_BYTES;
            }
            if (net_round_exchange(net, &dtag, send_mask, send_bufs,
                                   send_lens, recv_mask, rx_ptrs, rx_lens,
                                   NULL) != 0) {
                goto restore;
            }
        } else {
            recv_mask[0] = 1U;
            if (net_round_exchange(net, &dtag, send_mask, NULL, NULL,
                                   recv_mask, rx_ptrs, rx_lens,
                                   NULL) != 0 ||
                rx_lens[0] != Q2_BUNDLE_WIRE_BYTES) {
                goto restore;
            }
            if (q2_bundle_unpack_wire(&q2_batch_out[m], key, rx_ptrs[0]) !=
                0) {
                goto restore;
            }
        }
    }

    rc = 0;

restore:
    if (net_barrier(net, (*barrier_io)++) != 0) {
        rc = -1;
    }
    net_set_emulation_muted(net, 0);
    return rc;
}

static int run_one_q2lut_dealer_batch(
    net_ctx_t *net, const sieve_party_key_t *key,
    q2lut_dealer_t *q2lut_dealer,
    q2lut_attempt_bundle_t *q2lut_all_bundles, uint8_t *q2lut_wire_blob,
    q2lut_attempt_bundle_t *q2lut_batch_out, size_t count_k,
    uint64_t *seq_io, uint64_t *barrier_io)
{
    size_t p_i, m;
    int rc = -1;

    if (net_barrier(net, (*barrier_io)++) != 0) {
        return -1;
    }

    /* Dealer distribution is outside the measured online phase. */
    net_set_emulation_muted(net, 1);

    for (m = 0U; m < count_k; m++) {
        net_round_tag_t dtag;
        uint8_t send_mask[NET_MAX_PEERS];
        uint8_t recv_mask[NET_MAX_PEERS];
        const uint8_t *send_bufs[NET_MAX_PEERS];
        size_t send_lens[NET_MAX_PEERS];
        const uint8_t *rx_ptrs[NET_MAX_PEERS];
        size_t rx_lens[NET_MAX_PEERS];
        uint64_t cur_seq = (*seq_io)++;

        memset(send_mask, 0, sizeof(send_mask));
        memset(recv_mask, 0, sizeof(recv_mask));
        memset(send_bufs, 0, sizeof(send_bufs));
        memset(send_lens, 0, sizeof(send_lens));

        dtag.session_id =
            SESSION_DOMAIN_Q2LUT_DEALER | (cur_seq & 0xFFFFFFFFULL);
        dtag.attempt_id = (uint32_t)(cur_seq & 0xFFFFFFFFULL);
        dtag.round_id = 1U;

        if (net->self_idx == 0U) {
            if (q2lut_dealer_presign(q2lut_dealer, q2lut_all_bundles,
                                     NULL) != 0) {
                goto restore_lut;
            }
            {
                const char *dly = getenv("SIEVE_TEST_DEALER_DELAY_MS");
                if (dly != NULL && atoi(dly) > 0) {
                    struct timespec ts;
                    ts.tv_sec = (time_t)(atoi(dly) / 1000);
                    ts.tv_nsec = (long)(atoi(dly) % 1000) * 1000000L;
                    (void)nanosleep(&ts, NULL);
                }
            }
            q2lut_batch_out[m] = q2lut_all_bundles[0];
            for (p_i = 1U; p_i < key->n; p_i++) {
                uint8_t *dst =
                    q2lut_wire_blob + (p_i - 1U) * Q2LUT_BUNDLE_WIRE_BYTES;
                q2lut_bundle_pack_wire(dst, &q2lut_all_bundles[p_i]);
                send_mask[p_i] = 1U;
                send_bufs[p_i] = dst;
                send_lens[p_i] = Q2LUT_BUNDLE_WIRE_BYTES;
            }
            if (net_round_exchange(net, &dtag, send_mask, send_bufs,
                                   send_lens, recv_mask, rx_ptrs, rx_lens,
                                   NULL) != 0) {
                goto restore_lut;
            }
        } else {
            recv_mask[0] = 1U;
            if (net_round_exchange(net, &dtag, send_mask, NULL, NULL,
                                   recv_mask, rx_ptrs, rx_lens,
                                   NULL) != 0 ||
                rx_lens[0] != Q2LUT_BUNDLE_WIRE_BYTES) {
                goto restore_lut;
            }
            if (q2lut_bundle_unpack_wire(&q2lut_batch_out[m], key,
                                         rx_ptrs[0]) != 0) {
                goto restore_lut;
            }
        }
    }

    rc = 0;

restore_lut:
    if (net_barrier(net, (*barrier_io)++) != 0) {
        rc = -1;
    }
    net_set_emulation_muted(net, 0);
    return rc;
}

static void usage(const char *prog)
{
    fprintf(
        stderr,
        "Usage: %s [--protocol <sieve|quorus2|quorus2lut>] "
        "[--points <seq|ntt>] "
        "[--mode <keygen|import|prep|sign|pipeline|dealer-keygen>] "
        "--id <party_id> --config <peers.conf> --bundle <party.bin> "
        "[--out-bundle <out.bin>] [--pk <pk.bin>] "
        "[--import-sk <sk.bin>] [--expected-pk <pk.bin>] "
        "[--importer <party_id>] [--dealer-keygen] [-t <threshold>] "
        "[-B <prep_batch>] [-K <parallel_attempts>] [--d-w1 <deg>] "
        "[--open-mode <auto|direct|batched>] [--verify-reps <count>] "
        "[--verify-kappa <k|k1,k2>] [--verify-levels <count>] "
        "[--repeats <count>] [--delay-ms <ms>] "
        "[--round-timeout-ms <ms>] "
        "[--wan-matrix <rtt.csv>] [--bandwidth <Mbit/s>] "
        "[--jitter <ms>] [--jitter-frac <f>] [--bw-model <nic|link>] "
        "[--replenish] [--nic-shared <file>] "
        "[--spool <dir> --gate <file> [--sustained-log <prefix>] "
        "[--pool-target <presigs>] [--batch-first <j>] "
        "[--batch-stride <P>] [--warmup-presigs <presigs>] "
        "[--arrival-rate <req/s>] [--duration-s <s>] "
        "[--arrival-seed <u64>] [--lane <l>] [--lanes <S>]] "
        "[--online <abort|a3|b5>] "
        "[--profile <balanced|economy|tail>] [--waves <K0,K1,...>] "
        "[--max-attempts <budget per request, default 512>] "
        "[--r1-header <legacy|shared>] "
#if defined(SIEVE_BENCH_SWITCHES)
        "[--seed <u64>] "
#endif
        "[--leader-only-r3] [--msg-file <file>] [--sig-out <file>] "
        "[--journal <journal_file>] [--journal-first-use] "
#if defined(SIEVE_BENCH_SWITCHES)
        "[--bench-reuse-pool] "
#endif
        "[--log <csv_file>] [--eval-log <csv_file>] [--tls] "
        "[--insecure-plaintext] "
        "[--tls-cert <cert.pem>] [--tls-key <key.pem>] "
        "[--tls-ca <ca.pem>] [--tls-peers <peers.conf>] "
#if defined(SIEVE_BENCH_SWITCHES)
        "[--tls-insecure-bench] "
#endif
        "[--param <44|65|87>] [-q]\n"
        "[--t0-base <ns> | --t0-base-file <file>] [--t0-period-ms <ms>] "
        "[--t0-clock <realtime|mono>] [--start-skew-ms <ms>] "
        "[--start-spin-ms <ms>] [--print-min-period]\n"
        "Agreed request input: --t0-base (or the file, read after setup "
        "once <file>.ready.<id> was created) gives request k the start "
        "time t0_base + k * period (ns on CLOCK_REALTIME, or "
        "CLOCK_MONOTONIC with --t0-clock mono on one host; default "
        "period 100 ms) and pool positions [k M, (k+1) M) for its "
        "attempt budget M. The period must be at least skew + (j_max + "
        "1) round timeouts (--print-min-period prints it). Parties on "
        "several hosts need real-time clocks synchronized within the "
        "start skew (--start-skew-ms, default max(round timeout / 10, 5 "
        "ms)). Without --t0-base a barrier paces the "
        "requests (benchmarks only; no blame claim against a deviating "
        "party).\n"
        "Signing exit status: 0 if every request produced a signature "
        "or done status, 3 if some request ended without one, 1 on a "
        "fatal error. Options --test-* make a party deviate (tests "
        "only).\n",
        prog);
}

/*
 * Paired CLOCK_REALTIME and net_now_ns (CLOCK_MONOTONIC) readings. The
 * agreed start time T_0 of a request is on CLOCK_REALTIME, so that parties
 * on different hosts can share it; this is sound only if the hosts' real
 * time clocks are synchronized (for example by NTP or PTP) within the
 * start skew bound. Deadlines then run on the local monotonic clock.
 */
static void clock_pair(uint64_t *real_ns, uint64_t *mono_ns)
{
    struct timespec ts;
    uint64_t m0 = net_now_ns();
    uint64_t m1;
    (void)clock_gettime(CLOCK_REALTIME, &ts);
    m1 = net_now_ns();
    *real_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    *mono_ns = m0 + (m1 - m0) / 2U;
}

/* Current time on the clock T_0 is given on. */
static uint64_t agreed_clock_now(int mono)
{
    uint64_t r, m;
    if (mono) {
        return net_now_ns();
    }
    clock_pair(&r, &m);
    return r;
}

/*
 * Readiness handshake with the requester: create <path>.ready.<id>, then
 * wait until <path> exists and holds the start time of request 0 (ns, on
 * the T_0 clock). Returns 0, or -1 on timeout.
 */
static int await_t0_base(const char *path, unsigned long id,
                         uint64_t timeout_ns, uint64_t *base_out)
{
    char ready[4096];
    FILE *fp;
    const uint64_t t_end = net_now_ns() + timeout_ns;
    snprintf(ready, sizeof(ready), "%s.ready.%lu", path, id);
    fp = fopen(ready, "w");
    if (fp == NULL) {
        return -1;
    }
    fclose(fp);
    while (net_now_ns() < t_end) {
        unsigned long long v = 0ULL;
        fp = fopen(path, "r");
        if (fp != NULL) {
            int ok = (fscanf(fp, "%llu", &v) == 1);
            fclose(fp);
            if (ok && v != 0ULL) {
                *base_out = (uint64_t)v;
                return 0;
            }
        }
        sleep_ns(1000000ULL);
    }
    return -1;
}

/*
 * Abort notices of the signing service.
 *
 * Slots: per receiver, sender, attempt and round there is one slot. Every
 * round of a wave carries all attempts of the wave in one frame; each
 * attempt slice of a frame is its own slot. The first message decides a
 * slot: a parseable slice fixes it, an unparseable one makes it
 * MALFORMED, a notice recorded before the frame makes it NOTICED. The
 * erasure marker 0xFF.. (never a valid packed share) decides nothing: the
 * slot waits for a notice until the deadline. A slot undecided at the
 * deadline is MISSING. Only MISSING and MALFORMED slots are blamed.
 *
 * Deadlines are fixed per request: round j of the request (counted across
 * waves, the leader status round included) ends at T_req + j * Delta,
 * where T_req is the request's local start and Delta the round budget.
 * Finishing a round early starts the next one early but never moves its
 * deadline, so an honest party that waited for a withheld message still
 * meets the deadlines of parties that finished early.
 *
 * Wave-start rule in Mode A3: after wave w ends with every attempt
 * rejected, a party starts wave w + 1 early only if every attempt of
 * wave w stayed alive and recorded an empty local blame set (no wrong
 * share, omission, missing or malformed slot, notice, or tag mismatch).
 * Otherwise it waits until the scheduled start of wave w + 1 (the
 * deadline of wave w's last round, chain_t0 + skew + wave_j0 * Delta)
 * before sending Round 1. Abort mode and Mode B5 always start wave w + 1
 * early once wave w finishes.
 */
/* Floor of the default start skew: the start jitter of a party woken at
 * T_0 on a loaded host. */
#define SKEW_FLOOR_NS 5000000ULL

/* Start skew: --start-skew-ms, or max(Delta / 10, SKEW_FLOOR_NS). */
static uint64_t agreed_skew_ns(int have_skew, unsigned long skew_ms,
                               uint64_t delta_ns)
{
    uint64_t s =
        have_skew ? (uint64_t)skew_ms * 1000000ULL : delta_ns / 10U;
    if (!have_skew && s < SKEW_FLOOR_NS) {
        s = SKEW_FLOOR_NS;
    }
    return s;
}

/*
 * Shortest request period of an agreed schedule. A request may run until
 * D(j_max) = T_0 + skew + j_max Delta, with j_max its scheduled last
 * round: R rounds per wave of the attempt budget (R = 5 in Mode B5, 3
 * otherwise), plus the status round of a leader wave 0. After it the party
 * computes its output, sends its request notice and reserves the next
 * request's allocation (a journal write), which the model bounds by one
 * more round of compute; it must then pass the start test of the next
 * request at T_0 + P + skew. Hence P >= skew + (j_max + 1) Delta. Returns
 * 0 on overflow.
 */
static uint64_t agreed_min_period_ns(const sieve_sched_profile_t *sched,
                                     sieve_online_mode_t mode, int leader,
                                     uint64_t delta_ns, uint64_t skew_ns)
{
    const uint64_t r_per_wave = (mode == SIEVE_MODE_ROBUST_B5) ? 5U : 3U;
    const uint64_t j_max =
        (uint64_t)sieve_sched_max_waves(sched) * r_per_wave +
        (leader ? 1U : 0U);
    if (delta_ns != 0ULL &&
        j_max + 1U > (UINT64_MAX - skew_ns) / delta_ns) {
        return 0ULL;
    }
    return skew_ns + (j_max + 1U) * delta_ns;
}

#define SL_DATA 1
#define SL_MISSING 2
#define SL_NOTICED 3
#define SL_MALFORMED 4

typedef struct {
    sieve_notice_reg_t reg;
    net_ctx_t *net;
    const sieve_sched_profile_t *sched;
    uint8_t att_rounds;
    size_t max_frame;
    /* Sequence counters of barriers and preprocessing batches, to drop
     * frames of finished ones. */
    const uint64_t *barrier_seq;
    const uint64_t *prep_seq;
    int in_request;
    uint64_t session;
    /* Position of the slot being read: wave, round tag, logical round. */
    uint32_t wave;
    uint16_t round_tag;
    uint8_t round;
    /* Attempts of the wave and the receiver's live ones. */
    uint32_t first;
    uint32_t count;
    const int *alive;
    /* Frame layout of the round: frames of `frame_len` bytes made of
     * `count` slices of `slice_len` bytes (0: the round has no slices). */
    size_t frame_len;
    size_t slice_len;
    /* Per peer: coverage of each attempt when the peer's frame arrived. */
    uint8_t snap_valid[NET_MAX_PEERS];
    uint8_t snap[NET_MAX_PEERS][SIEVE_SCHED_MAX_K];
    /* Request-level record of noticed and blamed peers. */
    uint8_t noticed[NET_MAX_PEERS];
    uint8_t blamed[NET_MAX_PEERS];
} party_ntc_t;

static int ntc_sched(void *arg, uint32_t wave, uint32_t *first,
                     uint32_t *count, uint8_t *rounds)
{
    const party_ntc_t *c = (const party_ntc_t *)arg;
    if ((size_t)wave >= sieve_sched_max_waves(c->sched)) {
        return -1;
    }
    *first = (uint32_t)sieve_sched_first_index(c->sched, (size_t)wave);
    *count = sieve_sched_wave_size(c->sched, (size_t)wave);
    *rounds = c->att_rounds;
    return 0;
}

static void ntc_on_notice(void *arg, size_t peer,
                          const net_round_tag_t *hint,
                          const uint8_t *payload, size_t len)
{
    party_ntc_t *c = (party_ntc_t *)arg;
    (void)hint;
    (void)sieve_notice_reg_receive(&c->reg, peer, payload, len);
}

static int ntc_is_current(const party_ntc_t *c, const net_round_tag_t *tag)
{
    return c->in_request && tag->session_id == c->session &&
           tag->attempt_id == c->wave && tag->round_id == c->round_tag;
}

static int ntc_attempt_covered(const party_ntc_t *c, size_t peer, size_t k)
{
    return sieve_notice_reg_attempt_covered(
        &c->reg, peer, c->wave, c->first + (uint32_t)k, c->round);
}

/* Every slot of `peer` that this round reads is erased by a notice. */
static int ntc_covered(void *arg, size_t peer, const net_round_tag_t *tag)
{
    const party_ntc_t *c = (const party_ntc_t *)arg;
    size_t k;
    int any = 0;
    if (!ntc_is_current(c, tag)) {
        return 0;
    }
    if (sieve_notice_reg_wave_covered(&c->reg, peer, c->wave)) {
        return 1;
    }
    if (c->alive == NULL || c->slice_len == 0U) {
        return 0;
    }
    for (k = 0U; k < (size_t)c->count; k++) {
        if (!c->alive[k]) {
            continue;
        }
        if (!ntc_attempt_covered(c, peer, k)) {
            return 0;
        }
        any = 1;
    }
    return any;
}

/*
 * Signing frames of slots already passed are dropped (0); frames of slots
 * still to be read are kept (1), unless longer than any frame of the
 * service (-1: dropped, and the slot is malformed).
 */
static int ntc_keep(void *arg, size_t peer, const net_round_tag_t *f,
                    size_t len)
{
    const party_ntc_t *c = (const party_ntc_t *)arg;
    (void)peer;
    if (f->attempt_id == UINT32_MAX && f->round_id == UINT16_MAX) {
        /* Barrier frames, except those of barriers already passed (the
         * one running has id *barrier_seq - 1). */
        return c->barrier_seq == NULL ||
               f->session_id + 1U >= *c->barrier_seq;
    }
    if (f->session_id > (uint64_t)UINT32_MAX) {
        /* Preprocessing batches not yet finished (the one running has
         * sequence number *prep_seq); every other session ended before
         * signing started. */
        return (f->session_id >> 32) == (SESSION_DOMAIN_PREP >> 32) &&
               (c->prep_seq == NULL || (f->session_id & 0xFFFFFFFFULL) >=
                                           (*c->prep_seq & 0xFFFFFFFFULL));
    }
    if (f->round_id == 0U || f->round_id > ROUND_TAG_R5) {
        /* No frame of this service has such a tag. */
        return 0;
    }
    if (c->session != UINT64_MAX) {
        int later;
        if (f->session_id != c->session) {
            later = f->session_id > c->session;
        } else if (!c->in_request) {
            later = 0;
        } else if (f->attempt_id != c->wave) {
            later = f->attempt_id > c->wave;
        } else {
            later = f->round_id > c->round_tag;
        }
        if (!later) {
            return 0;
        }
    }
    /* A slot still to be read whose frame is too long: the slot is lost
     * (malformed), not left open for a later frame. */
    return (len > c->max_frame) ? -1 : 1;
}

static int slice_is_marker(const uint8_t *p, size_t len)
{
    size_t i;
    for (i = 0U; i < len; i++) {
        if (p[i] != 0xFFU) {
            return 0;
        }
    }
    return len > 0U;
}

static int ntc_decided(void *arg, size_t peer, const net_round_tag_t *tag,
                       const uint8_t *payload, size_t len)
{
    party_ntc_t *c = (party_ntc_t *)arg;
    size_t k;
    if (!ntc_is_current(c, tag) || peer >= NET_MAX_PEERS) {
        return 1;
    }
    if (!c->snap_valid[peer]) {
        for (k = 0U; k < (size_t)c->count && c->alive != NULL; k++) {
            c->snap[peer][k] =
                (uint8_t)(c->alive[k] && ntc_attempt_covered(c, peer, k));
        }
        c->snap_valid[peer] = 1U;
    }
    if (c->slice_len == 0U || c->alive == NULL || len != c->frame_len) {
        return 1;
    }
    for (k = 0U; k < (size_t)c->count; k++) {
        if (c->alive[k] && !c->snap[peer][k] &&
            slice_is_marker(payload + k * c->slice_len, c->slice_len) &&
            !ntc_attempt_covered(c, peer, k)) {
            return 0;
        }
    }
    return 1;
}

/* Set the position and layout of the next round read. */
static void ntc_round(party_ntc_t *c, uint32_t wave, uint16_t round_tag,
                      uint8_t round, uint32_t first, uint32_t count,
                      const int *alive, size_t frame_len, size_t slice_len)
{
    c->wave = wave;
    c->round_tag = round_tag;
    c->round = round;
    c->first = first;
    c->count = count;
    c->alive = alive;
    c->frame_len = frame_len;
    c->slice_len = slice_len;
    memset(c->snap_valid, 0, sizeof(c->snap_valid));
}

/*
 * Slot of attempt `k` from peer `i` after the round's exchange, given the
 * frame slot state. On SL_DATA `*ptr` points at the slice.
 */
static int ntc_slice(party_ntc_t *c, size_t self, size_t i, size_t k,
                     uint8_t frame_slot, const uint8_t *frame, size_t len,
                     const uint8_t **ptr)
{
    *ptr = NULL;
    if (i == self) {
        *ptr = frame + k * c->slice_len;
        return SL_DATA;
    }
    if (frame_slot == NET_SLOT_NOTICED) {
        return SL_NOTICED;
    }
    if (frame_slot == NET_SLOT_MALFORMED) {
        return SL_MALFORMED;
    }
    if (frame_slot != NET_SLOT_DATA) {
        return ntc_attempt_covered(c, i, k) ? SL_NOTICED : SL_MISSING;
    }
    if (c->snap_valid[i] && c->snap[i][k]) {
        return SL_NOTICED;
    }
    if (len != c->frame_len) {
        return SL_MALFORMED;
    }
    if (slice_is_marker(frame + k * c->slice_len, c->slice_len)) {
        return ntc_attempt_covered(c, i, k) ? SL_NOTICED : SL_MISSING;
    }
    *ptr = frame + k * c->slice_len;
    return SL_DATA;
}

static void ntc_send(party_ntc_t *c, const sieve_notice_t *n,
                     const uint8_t *mask)
{
    uint8_t wire[SIEVE_NOTICE_BYTES];
    net_round_tag_t hint;
    if (sieve_notice_encode(wire, n, SIEVE_NOTICE_MAX_ROUNDS) != 0) {
        return;
    }
    hint.session_id = c->session;
    hint.attempt_id = n->wave;
    hint.round_id = SIEVE_NOTICE_ROUND_TAG;
    (void)net_queue_notice(c->net, &hint, wire, sizeof(wire), mask);
}

/* Attempt `index` of `wave` aborted: its slots end before `first_round`.
 */
static void ntc_send_attempt(party_ntc_t *c, uint32_t wave, uint32_t index,
                             uint8_t first_round, const uint8_t *mask)
{
    sieve_notice_t n;
    memset(&n, 0, sizeof(n));
    n.scope = SIEVE_NOTICE_ATTEMPT;
    memcpy(n.context, c->reg.context, 32U);
    memcpy(n.label, c->reg.label, 32U);
    n.wave = wave;
    n.index = index;
    n.first_round = first_round;
    ntc_send(c, &n, mask);
}

/* The request ended here before wave `from_wave`. */
static void ntc_send_request(party_ntc_t *c, uint32_t from_wave)
{
    sieve_notice_t n;
    if (from_wave == 0U ||
        (size_t)from_wave >= sieve_sched_max_waves(c->sched)) {
        return;
    }
    memset(&n, 0, sizeof(n));
    n.scope = SIEVE_NOTICE_REQUEST;
    memcpy(n.context, c->reg.context, 32U);
    memcpy(n.label, c->reg.label, 32U);
    n.wave = from_wave;
    n.index = UINT32_MAX;
    n.first_round = 1U;
    ntc_send(c, &n, NULL);
}

/*
 * Test-only: queue notices that every receiver must ignore, one per
 * validity rule, against the current request and wave.
 */
static void ntc_send_invalid(party_ntc_t *c, uint32_t wave, uint32_t first,
                             uint32_t count)
{
    uint8_t wire[SIEVE_NOTICE_BYTES];
    uint8_t base[SIEVE_NOTICE_BYTES];
    net_round_tag_t hint;
    sieve_notice_t n;
    int v;
    memset(&n, 0, sizeof(n));
    n.scope = SIEVE_NOTICE_ATTEMPT;
    memcpy(n.context, c->reg.context, 32U);
    memcpy(n.label, c->reg.label, 32U);
    n.wave = wave;
    n.index = first;
    n.first_round = 2U;
    if (sieve_notice_encode(base, &n, SIEVE_NOTICE_MAX_ROUNDS) != 0) {
        return;
    }
    hint.session_id = c->session;
    hint.attempt_id = wave;
    hint.round_id = SIEVE_NOTICE_ROUND_TAG;
    for (v = 0; v < 12; v++) {
        memcpy(wire, base, sizeof(wire));
        switch (v) {
            case 0: /* foreign context */
                wire[2] ^= 1U;
                break;
            case 1: /* foreign request label */
                wire[34] ^= 1U;
                break;
            case 2: /* wave outside the schedule */
                wire[66] = 0xFFU;
                break;
            case 3: /* index outside the wave */
                wire[70] = (uint8_t)((first + count) >> 24);
                wire[71] = (uint8_t)((first + count) >> 16);
                wire[72] = (uint8_t)((first + count) >> 8);
                wire[73] = (uint8_t)(first + count);
                break;
            case 4: /* attempt starting at Round 1 */
                wire[74] = 1U;
                break;
            case 5: /* attempt starting after its last round */
                wire[74] = (uint8_t)(c->att_rounds + 1U);
                break;
            case 6: /* request interval covering wave 0 */
                wire[1] = SIEVE_NOTICE_REQUEST;
                memset(wire + 66, 0, 4U);
                memset(wire + 70, 0xFF, 4U);
                wire[74] = 1U;
                break;
            case 7: /* request interval not starting at Round 1 */
                wire[1] = SIEVE_NOTICE_REQUEST;
                memset(wire + 70, 0xFF, 4U);
                break;
            case 8: /* bare attempt scope, not admitted here */
                wire[1] = SIEVE_NOTICE_BARE;
                memset(wire + 42, 0, 24U);
                memset(wire + 66, 0, 8U);
                break;
            case 9: /* unknown version */
                wire[0] = 3U;
                break;
            case 10: /* unknown scope */
                wire[1] = 7U;
                break;
            default: /* nonzero padding */
                wire[76] = 1U;
                break;
        }
        (void)net_queue_notice(c->net, &hint, wire, sizeof(wire), NULL);
    }
}

/* Record a round's frame-level states into the request's sets. */
static void ntc_note_frames(party_ntc_t *c, const uint8_t *slots,
                            const uint8_t *mask, size_t n, size_t self)
{
    size_t i;
    for (i = 0U; i < n; i++) {
        if (i == self || (mask != NULL && !mask[i])) {
            continue;
        }
        if (slots[i] == NET_SLOT_NOTICED) {
            c->noticed[i] = 1U;
        }
    }
}

static void print_party_set(FILE *fp, const uint8_t *set,
                            const sieve_party_key_t *key)
{
    size_t i;
    int first = 1;
    for (i = 0U; i < key->n; i++) {
        if (set[i]) {
            fprintf(fp, "%s%u", first ? "" : ";",
                    (unsigned int)key->parties[i]);
            first = 0;
        }
    }
}

/*
 * One signing round over per-slot exchange. Every selected peer receives
 * `frame`; test runs may give peer `corrupt_idx` (or every peer except
 * self when `corrupt_idx == -2`) a frame with one bit of each slice (or
 * of the first `max_slices` slices) flipped. The own frame is returned as
 * the own slot.
 */
static int wave_exchange(net_ctx_t *net, const net_round_tag_t *tag,
                         uint64_t deadline_ns, const uint8_t *frame,
                         size_t len, const uint8_t *send_mask,
                         const uint8_t *recv_mask, int corrupt_idx,
                         uint8_t *scratch, size_t slice_len,
                         size_t max_slices, const uint8_t **rx_ptrs,
                         size_t *rx_lens, uint8_t *slots,
                         net_round_stats_t *st)
{
    const uint8_t *bufs[NET_MAX_PEERS];
    size_t lens[NET_MAX_PEERS];
    size_t i;
    int rc;
    for (i = 0U; i < net->n; i++) {
        bufs[i] = frame;
        lens[i] = len;
    }
    if ((corrupt_idx >= 0 || corrupt_idx == -2) && scratch != NULL &&
        len > 0U) {
        memcpy(scratch, frame, len);
        if (slice_len == 0U) {
            scratch[len - 1U] ^= 0x01U;
        } else {
            size_t k;
            for (k = 0U; (k + 1U) * slice_len <= len &&
                         (max_slices == 0U || k < max_slices);
                 k++) {
                scratch[k * slice_len + slice_len / 2U] ^= 0x01U;
            }
        }
        if (corrupt_idx == -2) {
            for (i = 0U; i < net->n; i++) {
                if (i != net->self_idx) {
                    bufs[i] = scratch;
                }
            }
        } else {
            bufs[corrupt_idx] = scratch;
        }
    }
    rc = net_round_exchange_slots(net, tag, deadline_ns, send_mask, bufs,
                                  lens, recv_mask, rx_ptrs, rx_lens, slots,
                                  st);
    if (rc == 0 && (recv_mask == NULL || recv_mask[net->self_idx] != 0U)) {
        rx_ptrs[net->self_idx] = frame;
        rx_lens[net->self_idx] = len;
        slots[net->self_idx] = NET_SLOT_DATA;
    }
    return rc;
}

/*
 * Keep freed memory in the heap instead of returning it to the kernel.
 * Preprocessing allocates and frees per-round buffers of several MB; with
 * the default glibc thresholds each of them is a fresh mmap whose pages
 * are faulted in and zeroed again by the kernel on every batch (at
 * n = 63 on one host, kernel time is about a third of a party's CPU
 * time, and this change removes two thirds of it). Allocations up to
 * 32 MB (the
 * largest dynamic mmap threshold) now come from the heap and are reused,
 * and the heap is neither trimmed nor shrunk between batches. The
 * computation and the transcript are unchanged; the resident size grows
 * by the retained free memory. SIEVE_MALLOC_PLAIN=1 keeps the defaults.
 */
static void party_tune_allocator(void)
{
#if defined(__GLIBC__) && defined(M_MMAP_THRESHOLD)
    const char *env = getenv("SIEVE_MALLOC_PLAIN");
    if (env != NULL && env[0] == '1') {
        return;
    }
    (void)mallopt(M_MMAP_THRESHOLD, 32 * 1024 * 1024);
    (void)mallopt(M_TRIM_THRESHOLD, INT_MAX);
    (void)mallopt(M_TOP_PAD, 256 * 1024 * 1024);
#endif
}

int main(int argc, char **argv)
{
    struct rlimit core_limit = {0, 0};
    if (setrlimit(RLIMIT_CORE, &core_limit) != 0) {
        fprintf(stderr, "sieve_party: cannot disable core dumps\n");
        return 1;
    }
#if defined(__linux__)
    if (prctl(PR_SET_DUMPABLE, 0) != 0) {
        fprintf(stderr, "sieve_party: cannot disable process dumps\n");
        return 1;
    }
#endif
    party_mode_t mode = PARTY_MODE_SIGN;
    party_proto_t proto = PARTY_PROTO_SIEVE;
    shamir_point_mode_t point_mode = SHAMIR_POINTS_SEQ;
    int have_points = 0;
    int dealer_keygen_opt = 0;
    unsigned long id_ul = 0UL;
    unsigned long importer_id_ul = 0UL;
    int have_importer = 0;
    const char *cfg_path = NULL;
    const char *bundle_path = NULL;
    const char *out_bundle_path = NULL;
    const char *pk_path = NULL;
    const char *import_sk_path = NULL;
    const char *expected_pk_path = NULL;
    const char *msg_path = NULL;
    const char *sig_out_path = NULL;
    const char *journal_path = NULL;
    int bench_reuse_pool = 0;
    int journal_first_use = 0;
    int crash_after_reserve = 0;
    int crash_after_r1 = 0;
    /* Test-only deviations of a corrupt party (party IDs, 0: none). */
    unsigned long test_corrupt_to = 0UL, test_withhold_to = 0UL;
    unsigned long test_notice_to = 0UL, test_withhold_status_to = 0UL;
    int test_corrupt_round = 0, test_withhold_round = 0;
    int test_corrupt_all = 0, test_withhold_all = 0;
    unsigned long test_corrupt_slices = 0UL;
    int test_notice_round = 0, test_notice_all = 0;
    int test_invalid_notices = 0, test_leader_cont = 0;
    int test_leader_early = 0;
    int test_notice_late = 0;
    unsigned long test_flood = 0UL;
    unsigned long test_start_delay_ms = 0UL;
    uint64_t test_alloc_shift = 0ULL;
    int test_stop_reading = 0;
    unsigned long test_bad_frame = 0UL;
    int test_corrupt_idx = -1, test_withhold_idx = -1;
    int test_notice_idx = -1, test_withhold_status_idx = -1;
    uint8_t *test_scratch = NULL;
    const char *test_wave_log_path = NULL;
    FILE *test_wave_log_fp = NULL;
    /* Abort notices, chained deadlines and request outcomes. */
    party_ntc_t ntc;
    int ntc_inited = 0;
    const int *ntc_alive = NULL;
    /* Live attempts of the current wave; at function scope, since the
     * fatal path reads them after leaving the wave. */
    int ralive[SIEVE_SCHED_MAX_K];
    /* Agreed request input (--t0-base): T_0 of request k is t0_base +
     * k * t0_period_ns on CLOCK_REALTIME, and its allocation starts at
     * pool position k * max_attempts. */
    int agreed = 0;
    uint64_t t0_base = 0ULL;
    uint64_t t0_period_ns = 100000000ULL;
    uint64_t skew_ns = 0ULL;
    unsigned long skew_ms_opt = 0UL;
    /* Busy-wait before each T_0 (--start-spin-ms; default 2 ms). */
    uint64_t spin_ns = 2000000ULL;
    int have_skew = 0;
    uint64_t req_t0_real = 0ULL;
    uint64_t clock_ofs = 0ULL;
    int have_clock_ofs = 0;
    uint8_t sched_prof_idx = SIEVE_SCHED_PROF_CUSTOM;
    int print_min_period = 0;
    int t0_mono = 0;
    const char *t0_base_file = NULL;
    int test_period_unchecked = 0;
    /* Per-request note for the CSV row: refusal reason or clock step. */
    const char *req_note = "";
    uint64_t clock_step_ns = 0ULL;
    uint64_t alloc_start = 0ULL;
    uint32_t ntc_alive_count = 0U;
    uint64_t chain_t0 = 0ULL;
    uint32_t chain_j = 0U;
    uint64_t delta_ns = 0ULL;
    uint64_t failed_requests = 0ULL;
    uint64_t notice_snap[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t req_start_local = 0ULL;
    const char *log_path = NULL;
    const char *eval_log_path = NULL;
    sieve_import_fault_t import_fault;

    int have_t = 0;
    size_t t_opt = 0U;
    int have_dw1 = 0;
    size_t dw1_opt = 0U;
    sieve_prep_open_mode_t open_mode = SIEVE_PREP_OPEN_AUTO;
    sieve_online_mode_t online_mode = SIEVE_MODE_ABORT;
    size_t default_d_w1 = 0U;
    size_t verify_reps = MPC_DEFAULT_VERIFY_REPS;
    sieve_prep_verify_opts_t prep_vopts = {0U, 0U, 0U};
    uint32_t B = (uint32_t)SIEVE_PREP_DEFAULT_B;
    uint32_t K = default_parallel_k();
    const char *profile_opt = "balanced";
    const char *waves_opt = NULL;
    unsigned long long max_attempts_opt = 0ULL;
    int shared_hdr = 0;
    sieve_sched_profile_t sched;
    uint32_t Kmax = 0U;
    uint32_t repeats = 1U;
    int have_delay_override = 0;
    uint32_t delay_ms = 0U;
    uint32_t effective_delay_ms = 0U;
    int have_round_timeout = 0;
    uint32_t round_timeout_ms_opt = 0U;
    uint32_t setup_timeout_ms = 60000U;
    uint32_t round_timeout_ms = 200U;
    const char *wan_matrix_path = NULL;
    double bandwidth_mbps = 0.0;
    double jitter_ms = 0.0;
    double jitter_frac = 0.0;
    int bw_model = NET_BW_NIC;
    int replenish = 0;
    int have_seed = 0;
    uint64_t seed_val = 0ULL;
    int leader_only_r3 = 0;
    int enable_tls = 0;
    int tls_insecure_bench = 0;
    int insecure_plaintext = 0;
    const char *tls_cert_path = NULL;
    const char *tls_key_path = NULL;
    const char *tls_ca_path = NULL;
    const char *tls_peers_path = NULL;
    int quiet = 0;
    const char *nic_shared_path = NULL;
    sustained_opts_t sus;
    spool_gate_t *gate = NULL;
    FILE *sus_req_fp = NULL;
    FILE *sus_pool_fp = NULL;

    net_config_t cfg;
    net_options_t net_opts;
    net_ctx_t net;
    int net_inited = 0;
    uint64_t barrier_seq = 1ULL;

    mpc_net_adapter_t adapter;
    mpc_party_t mpc_party;
    int mpc_inited = 0;

    sieve_party_key_t *key = NULL;
    uint8_t packed_t0[MLDSA_SK_T0_BYTES];
    sieve_presig_bundle_t *bundles = NULL;
    size_t num_presigs = 0U;
    size_t cap_presigs = 0U;
    size_t presig_cursor = 0U;
    uint64_t prep_seq = 0ULL;
    uint64_t base_pid = 0ULL;
    sieve_journal_t journal;
    int journal_open = 0;
    sieve_presig_pool_t presig_pool;
    int pool_inited = 0;
    uint8_t sid_base[SIEVE_SID_BYTES];
    uint8_t verify_pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
    uint8_t *import_sk_buf = NULL;
    size_t import_sk_len = 0U;
    uint8_t *expected_pk_buf = NULL;
    size_t expected_pk_len = 0U;

    sieve_online_state_t *states = NULL;
    q2_online_state_t *q2_states = NULL;
    q2_key_ext_t *q2_ext = NULL;
    q2_dealer_t *q2_dealer = NULL;
    q2_attempt_bundle_t *q2_bundles = NULL;
    q2_attempt_bundle_t *q2_all_bundles = NULL;
    uint8_t *q2_wire_blob = NULL;
    q2lut_online_state_t *q2lut_states = NULL;
    q2lut_dealer_t *q2lut_dealer = NULL;
    q2lut_attempt_bundle_t *q2lut_bundles = NULL;
    q2lut_attempt_bundle_t *q2lut_all_bundles = NULL;
    uint8_t *q2lut_wire_blob = NULL;
    uint8_t *custom_msg = NULL;
    size_t custom_msg_len = 0U;
    uint8_t *tx_r1 = NULL;
    uint8_t *tx_r2 = NULL;
    uint8_t *tx_r3 = NULL;
    uint8_t *robust_rx = NULL;
    uint8_t *tx_r4 = NULL;
    FILE *log_fp = NULL;
    FILE *eval_fp = NULL;

    size_t leader_idx = 0U;
    size_t i, k_idx;
    int argi;
    int exit_code = 1;

    party_tune_allocator();
    memset(&import_fault, 0, sizeof(import_fault));
    memset(&journal, 0, sizeof(journal));
    journal.fd = -1;
    journal.dir_fd = -1;
    memset(&presig_pool, 0, sizeof(presig_pool));
    memset(&sus, 0, sizeof(sus));
    sus.lanes = 1U;
    sus.batch_stride = 1U;
    sus.arrival_seed = 1ULL;

    for (argi = 1; argi < argc; argi++) {
        const char *a = argv[argi];
        if (strcmp(a, "--mode") == 0 && argi + 1 < argc) {
            const char *m = argv[++argi];
            if (strcmp(m, "sign") == 0) {
                mode = PARTY_MODE_SIGN;
            } else if (strcmp(m, "keygen") == 0) {
                mode = PARTY_MODE_KEYGEN;
            } else if (strcmp(m, "import") == 0) {
                mode = PARTY_MODE_IMPORT;
#if defined(SIEVE_BENCH_SWITCHES)
            } else if (strcmp(m, "dealer-keygen") == 0) {
                mode = PARTY_MODE_DEALER_KEYGEN;
#endif
            } else if (strcmp(m, "prep") == 0) {
                mode = PARTY_MODE_PREP;
            } else if (strcmp(m, "pipeline") == 0) {
                mode = PARTY_MODE_PIPELINE;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--protocol") == 0 && argi + 1 < argc) {
            const char *pr = argv[++argi];
            if (strcmp(pr, "sieve") == 0) {
                proto = PARTY_PROTO_SIEVE;
            } else if (strcmp(pr, "quorus2") == 0 ||
                       strcmp(pr, "q2") == 0) {
                proto = PARTY_PROTO_QUORUS2;
            } else if (strcmp(pr, "quorus2lut") == 0 ||
                       strcmp(pr, "q2lut") == 0) {
                proto = PARTY_PROTO_QUORUS2LUT;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--points") == 0 && argi + 1 < argc) {
            const char *pm = argv[++argi];
            if (strcmp(pm, "seq") == 0) {
                point_mode = SHAMIR_POINTS_SEQ;
                have_points = 1;
            } else if (strcmp(pm, "ntt") == 0) {
                point_mode = SHAMIR_POINTS_NTT;
                have_points = 1;
            } else {
                usage(argv[0]);
                return 1;
            }
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--dealer-keygen") == 0) {
            dealer_keygen_opt = 1;
#endif
        } else if (strcmp(a, "--id") == 0 && argi + 1 < argc) {
            id_ul = strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--importer") == 0 && argi + 1 < argc) {
            importer_id_ul = strtoul(argv[++argi], NULL, 10);
            have_importer = 1;
        } else if (strcmp(a, "--config") == 0 && argi + 1 < argc) {
            cfg_path = argv[++argi];
        } else if (strcmp(a, "--bundle") == 0 && argi + 1 < argc) {
            bundle_path = argv[++argi];
        } else if (strcmp(a, "--out-bundle") == 0 && argi + 1 < argc) {
            out_bundle_path = argv[++argi];
        } else if (strcmp(a, "--pk") == 0 && argi + 1 < argc) {
            pk_path = argv[++argi];
        } else if (strcmp(a, "--import-sk") == 0 && argi + 1 < argc) {
            import_sk_path = argv[++argi];
        } else if (strcmp(a, "--expected-pk") == 0 && argi + 1 < argc) {
            expected_pk_path = argv[++argi];
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--test-import-bad-range") == 0 &&
                   argi + 1 < argc) {
            import_fault.kind = SIEVE_IMPORT_FAULT_OUT_OF_RANGE;
            import_fault.coord_index = 17U;
            import_fault.bad_coeff =
                (int32_t)strtol(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--test-import-bad-degree") == 0) {
            import_fault.kind = SIEVE_IMPORT_FAULT_BAD_DEGREE;
            import_fault.coord_index = 23U;
            import_fault.delta = 1U;
#endif
        } else if (strcmp(a, "-t") == 0 && argi + 1 < argc) {
            t_opt = (size_t)strtoul(argv[++argi], NULL, 10);
            have_t = 1;
        } else if (strcmp(a, "-B") == 0 && argi + 1 < argc) {
            B = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "-K") == 0 && argi + 1 < argc) {
            K = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--d-w1") == 0 && argi + 1 < argc) {
            dw1_opt = (size_t)strtoul(argv[++argi], NULL, 10);
            have_dw1 = 1;
        } else if (strcmp(a, "--open-mode") == 0 && argi + 1 < argc) {
            const char *om = argv[++argi];
            if (strcmp(om, "auto") == 0) {
                open_mode = SIEVE_PREP_OPEN_AUTO;
            } else if (strcmp(om, "direct") == 0) {
                open_mode = SIEVE_PREP_OPEN_DIRECT;
            } else if (strcmp(om, "batched") == 0) {
                open_mode = SIEVE_PREP_OPEN_BATCHED;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--verify-reps") == 0 && argi + 1 < argc) {
            verify_reps = (size_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--verify-kappa") == 0 && argi + 1 < argc) {
            if (parse_verify_kappa_arg(argv[++argi], &prep_vopts.kappa1,
                                       &prep_vopts.kappa2) != 0) {
                fprintf(stderr,
                        "sieve_party: invalid --verify-kappa (expected 0 "
                        "or power of two in [2, 4096], or k1,k2)\n");
                return 1;
            }
        } else if (strcmp(a, "--verify-levels") == 0 && argi + 1 < argc) {
            char *end_lvl = NULL;
            const char *lvl_s = argv[++argi];
            unsigned long lv;
            if (lvl_s[0] == '\0' || lvl_s[0] == '-') {
                usage(argv[0]);
                return 1;
            }
            lv = strtoul(lvl_s, &end_lvl, 10);
            if (end_lvl == lvl_s || *end_lvl != '\0' || lv > 32UL) {
                fprintf(stderr,
                        "sieve_party: invalid --verify-levels (expected "
                        "0..32)\n");
                return 1;
            }
            prep_vopts.target_levels = (size_t)lv;
        } else if (strcmp(a, "--repeats") == 0 && argi + 1 < argc) {
            repeats = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--delay-ms") == 0 && argi + 1 < argc) {
            delay_ms = (uint32_t)strtoul(argv[++argi], NULL, 10);
            have_delay_override = 1;
        } else if (strcmp(a, "--round-timeout-ms") == 0 &&
                   argi + 1 < argc) {
            char *end_rt = NULL;
            const char *rt_s = argv[++argi];
            unsigned long rt_ul;
            if (rt_s[0] == '\0' || rt_s[0] == '-') {
                usage(argv[0]);
                return 1;
            }
            rt_ul = strtoul(rt_s, &end_rt, 10);
            if (end_rt == rt_s || *end_rt != '\0' || rt_ul == 0UL ||
                rt_ul > (unsigned long)UINT32_MAX) {
                fprintf(stderr,
                        "sieve_party: invalid --round-timeout-ms\n");
                return 1;
            }
            round_timeout_ms_opt = (uint32_t)rt_ul;
            have_round_timeout = 1;
        } else if (strcmp(a, "--wan-matrix") == 0 && argi + 1 < argc) {
            wan_matrix_path = argv[++argi];
        } else if (strcmp(a, "--bandwidth") == 0 && argi + 1 < argc) {
            bandwidth_mbps = strtod(argv[++argi], NULL);
            if (!(bandwidth_mbps >= 0.0) || bandwidth_mbps > 1.0e7) {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--bw-model") == 0 && argi + 1 < argc) {
            const char *bm = argv[++argi];
            if (strcmp(bm, "nic") == 0) {
                bw_model = NET_BW_NIC;
            } else if (strcmp(bm, "link") == 0) {
                bw_model = NET_BW_LINK;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--jitter") == 0 && argi + 1 < argc) {
            jitter_ms = strtod(argv[++argi], NULL);
            if (!(jitter_ms >= 0.0) || jitter_ms > 60000.0) {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--jitter-frac") == 0 && argi + 1 < argc) {
            jitter_frac = strtod(argv[++argi], NULL);
            if (!(jitter_frac >= 0.0) || jitter_frac > 10.0) {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--online") == 0 && argi + 1 < argc) {
            const char *om = argv[++argi];
            if (strcmp(om, "abort") == 0) {
                online_mode = SIEVE_MODE_ABORT;
            } else if (strcmp(om, "a3") == 0) {
                online_mode = SIEVE_MODE_ROBUST_A3;
            } else if (strcmp(om, "b5") == 0) {
                online_mode = SIEVE_MODE_ROBUST_B5;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--profile") == 0 && argi + 1 < argc) {
            profile_opt = argv[++argi];
        } else if (strcmp(a, "--waves") == 0 && argi + 1 < argc) {
            waves_opt = argv[++argi];
        } else if (strcmp(a, "--max-attempts") == 0 && argi + 1 < argc) {
            max_attempts_opt = strtoull(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--r1-header") == 0 && argi + 1 < argc) {
            const char *hm = argv[++argi];
            if (strcmp(hm, "shared") == 0) {
                shared_hdr = 1;
            } else if (strcmp(hm, "legacy") == 0) {
                shared_hdr = 0;
            } else {
                fprintf(stderr, "Invalid --r1-header: %s\n", hm);
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--replenish") == 0) {
            replenish = 1;
        } else if (strcmp(a, "--nic-shared") == 0 && argi + 1 < argc) {
            nic_shared_path = argv[++argi];
        } else if (strcmp(a, "--spool") == 0 && argi + 1 < argc) {
            sus.spool_dir = argv[++argi];
        } else if (strcmp(a, "--gate") == 0 && argi + 1 < argc) {
            sus.gate_path = argv[++argi];
        } else if (strcmp(a, "--sustained-log") == 0 && argi + 1 < argc) {
            sus.log_prefix = argv[++argi];
        } else if (strcmp(a, "--pool-target") == 0 && argi + 1 < argc) {
            sus.pool_target = strtoull(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--warmup-presigs") == 0 && argi + 1 < argc) {
            sus.warmup_presigs = strtoull(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--arrival-rate") == 0 && argi + 1 < argc) {
            sus.arrival_rate = strtod(argv[++argi], NULL);
        } else if (strcmp(a, "--duration-s") == 0 && argi + 1 < argc) {
            sus.duration_s = strtod(argv[++argi], NULL);
        } else if (strcmp(a, "--arrival-seed") == 0 && argi + 1 < argc) {
            sus.arrival_seed = strtoull(argv[++argi], NULL, 0);
        } else if (strcmp(a, "--lane") == 0 && argi + 1 < argc) {
            sus.lane = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--lanes") == 0 && argi + 1 < argc) {
            sus.lanes = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--batch-first") == 0 && argi + 1 < argc) {
            sus.batch_first = (uint32_t)strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--batch-stride") == 0 && argi + 1 < argc) {
            sus.batch_stride = (uint32_t)strtoul(argv[++argi], NULL, 10);
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--seed") == 0 && argi + 1 < argc) {
            seed_val = (uint64_t)strtoull(argv[++argi], NULL, 0);
            have_seed = 1;
#endif
        } else if (strcmp(a, "--leader-only-r3") == 0) {
            leader_only_r3 = 1;
        } else if (strcmp(a, "--msg-file") == 0 && argi + 1 < argc) {
            msg_path = argv[++argi];
        } else if (strcmp(a, "--sig-out") == 0 && argi + 1 < argc) {
            sig_out_path = argv[++argi];
        } else if (strcmp(a, "--journal") == 0 && argi + 1 < argc) {
            journal_path = argv[++argi];
        } else if (strcmp(a, "--journal-first-use") == 0) {
            journal_first_use = 1;
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--bench-reuse-pool") == 0) {
            bench_reuse_pool = 1;
        } else if (strcmp(a, "--test-crash-after-reserve") == 0) {
            crash_after_reserve = 1;
        } else if (strcmp(a, "--test-crash-after-r1") == 0) {
            crash_after_r1 = 1;
        } else if (strcmp(a, "--test-corrupt") == 0 && argi + 1 < argc) {
            /* <round>:<party|0>[:<slices>]: flip one bit of every (or of
             * the first <slices>) slice sent to that party (0: all). */
            if (sscanf(argv[++argi], "%d:%lu:%lu", &test_corrupt_round,
                       &test_corrupt_to, &test_corrupt_slices) < 2) {
                usage(argv[0]);
                return 1;
            }
            test_corrupt_all = (test_corrupt_to == 0UL);
        } else if (strcmp(a, "--test-withhold") == 0 && argi + 1 < argc) {
            /* <round>:<party|0>: send that party (0: all) nothing in that
             * round. */
            if (sscanf(argv[++argi], "%d:%lu", &test_withhold_round,
                       &test_withhold_to) != 2) {
                usage(argv[0]);
                return 1;
            }
            test_withhold_all = (test_withhold_to == 0UL);
        } else if (strcmp(a, "--test-wave-log") == 0 && argi + 1 < argc) {
            /* Record wave Round-1 send timestamps for timing tests. */
            test_wave_log_path = argv[++argi];
        } else if (strcmp(a, "--test-notice") == 0 && argi + 1 < argc) {
            /* <round>:<party|0>: notices for every attempt from that
             * round on, to one party or (0) to all, while data goes on. */
            if (sscanf(argv[++argi], "%d:%lu", &test_notice_round,
                       &test_notice_to) != 2) {
                usage(argv[0]);
                return 1;
            }
            test_notice_all = (test_notice_to == 0UL);
        } else if (strcmp(a, "--test-invalid-notices") == 0) {
            test_invalid_notices = 1;
#endif
        } else if (strcmp(a, "--t0-base") == 0 && argi + 1 < argc) {
            /* Start time of request 0, CLOCK_REALTIME in ns. */
            t0_base = strtoull(argv[++argi], NULL, 10);
            agreed = 1;
        } else if (strcmp(a, "--print-min-period") == 0) {
            print_min_period = 1;
        } else if (strcmp(a, "--t0-clock") == 0 && argi + 1 < argc) {
            /* realtime (default) or mono: on one host every process
             * shares CLOCK_MONOTONIC, and no conversion is needed. */
            const char *c = argv[++argi];
            if (strcmp(c, "mono") == 0) {
                t0_mono = 1;
            } else if (strcmp(c, "realtime") != 0) {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(a, "--t0-base-file") == 0 && argi + 1 < argc) {
            /* T_0 of request 0 is read from this file once it exists;
             * this party first creates <file>.ready.<id> after setup. */
            t0_base_file = argv[++argi];
            agreed = 1;
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--test-period-unchecked") == 0) {
            test_period_unchecked = 1;
#endif
        } else if (strcmp(a, "--t0-period-ms") == 0 && argi + 1 < argc) {
            t0_period_ns =
                (uint64_t)strtoull(argv[++argi], NULL, 10) * 1000000ULL;
        } else if (strcmp(a, "--start-spin-ms") == 0 && argi + 1 < argc) {
            spin_ns =
                (uint64_t)strtoull(argv[++argi], NULL, 10) * 1000000ULL;
        } else if (strcmp(a, "--start-skew-ms") == 0 && argi + 1 < argc) {
            skew_ms_opt = strtoul(argv[++argi], NULL, 10);
            have_skew = 1;
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--test-alloc-shift") == 0 &&
                   argi + 1 < argc) {
            /* Shift this party's view of every request's allocation. */
            test_alloc_shift = strtoull(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--test-stop-reading") == 0) {
            test_stop_reading = 1;
        } else if (strcmp(a, "--test-bad-frame") == 0 && argi + 1 < argc) {
            /* 1: unknown round id before every request; 2: also an
             * oversized frame before request 1; 3: a frame tagged as a
             * preprocessing session before every request. */
            test_bad_frame = strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--test-start-delay-ms") == 0 &&
                   argi + 1 < argc) {
            /* Start the first request this much after its start time. */
            test_start_delay_ms = strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--test-flood") == 0 && argi + 1 < argc) {
            /* <count> invalid notices ahead of every round's frame. */
            test_flood = strtoul(argv[++argi], NULL, 10);
        } else if (strcmp(a, "--test-notice-after-frame") == 0) {
            /* Attempt notices follow the frame carrying the marker. */
            test_notice_late = 1;
        } else if (strcmp(a, "--test-leader-cont") == 0) {
            test_leader_cont = 1;
        } else if (strcmp(a, "--test-leader-early-status") == 0) {
            test_leader_early = 1;
        } else if (strcmp(a, "--test-withhold-status") == 0 &&
                   argi + 1 < argc) {
            test_withhold_status_to = strtoul(argv[++argi], NULL, 10);
#endif
        } else if (strcmp(a, "--log") == 0 && argi + 1 < argc) {
            log_path = argv[++argi];
        } else if (strcmp(a, "--eval-log") == 0 && argi + 1 < argc) {
            eval_log_path = argv[++argi];
        } else if (strcmp(a, "--insecure-plaintext") == 0) {
            insecure_plaintext = 1;
        } else if (strcmp(a, "--tls") == 0) {
            enable_tls = 1;
        } else if (strcmp(a, "--tls-cert") == 0 && argi + 1 < argc) {
            tls_cert_path = argv[++argi];
        } else if (strcmp(a, "--tls-key") == 0 && argi + 1 < argc) {
            tls_key_path = argv[++argi];
        } else if (strcmp(a, "--tls-ca") == 0 && argi + 1 < argc) {
            tls_ca_path = argv[++argi];
        } else if (strcmp(a, "--tls-peers") == 0 && argi + 1 < argc) {
            tls_peers_path = argv[++argi];
#if defined(SIEVE_BENCH_SWITCHES)
        } else if (strcmp(a, "--tls-insecure-bench") == 0) {
            tls_insecure_bench = 1;
#endif
        } else if (strcmp(a, "--param") == 0 && argi + 1 < argc) {
            unsigned long param = strtoul(argv[++argi], NULL, 10);
            if (param != (unsigned long)MLD_CONFIG_PARAMETER_SET) {
                fprintf(stderr,
                        "sieve_party: binary built for ML-DSA-%d, got "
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

    if (print_min_period) {
        /* The shortest --t0-period-ms the party accepts for this profile,
         * mode, budget and round timeout; harnesses use it, so that the
         * bound has one definition. */
        const uint64_t d = (uint64_t)round_timeout_ms_opt * 1000000ULL;
        uint64_t p;
        if ((waves_opt != NULL
                 ? sieve_sched_profile_parse(&sched, waves_opt)
                 : sieve_sched_profile_named(&sched, profile_opt, K)) !=
                0 ||
            !have_round_timeout) {
            fprintf(stderr,
                    "--print-min-period needs a valid profile and "
                    "--round-timeout-ms\n");
            return 1;
        }
        if (max_attempts_opt > 0ULL) {
            sched.max_attempts = (uint64_t)max_attempts_opt;
        }
        p = agreed_min_period_ns(
            &sched, online_mode, leader_only_r3, d,
            agreed_skew_ns(have_skew, skew_ms_opt, d));
        if (p == 0ULL) {
            return 1;
        }
        printf("%llu\n",
               (unsigned long long)((p + 999999ULL) / 1000000ULL));
        return 0;
    }

    if ((dealer_keygen_opt || proto == PARTY_PROTO_QUORUS2 ||
         proto == PARTY_PROTO_QUORUS2LUT ||
         (have_points && point_mode == SHAMIR_POINTS_NTT)) &&
        mode == PARTY_MODE_KEYGEN) {
        mode = PARTY_MODE_DEALER_KEYGEN;
    }

    if (id_ul == 0UL || id_ul > 255UL || cfg_path == NULL ||
        bundle_path == NULL || B == 0U || K == 0U || repeats == 0U ||
        verify_reps == 0U) {
        usage(argv[0]);
        return 1;
    }
    if (!enable_tls && !insecure_plaintext) {
        fprintf(stderr,
                "sieve_party: TLS required; use --insecure-plaintext to "
                "opt in to unauthenticated transport\n");
        return 1;
    }
    if (!enable_tls) {
        fprintf(stderr,
                "sieve_party: WARNING: plaintext transport is "
                "unauthenticated\n");
    }
    if (!enable_tls && (tls_cert_path != NULL || tls_key_path != NULL ||
                        tls_ca_path != NULL || tls_peers_path != NULL ||
                        tls_insecure_bench)) {
        fprintf(stderr, "sieve_party: TLS identity flags require --tls\n");
        return 1;
    }
    if (enable_tls) {
        if (!tls_insecure_bench &&
            (tls_cert_path == NULL || tls_key_path == NULL ||
             (tls_ca_path == NULL && tls_peers_path == NULL))) {
            fprintf(
                stderr,
                "sieve_party: --tls requires --tls-cert and --tls-key "
                "plus --tls-ca and/or --tls-peers (or pass "
                "--tls-insecure-bench for unauthenticated benchmarks)\n");
            return 1;
        }
        if (tls_insecure_bench) {
            fprintf(stderr,
                    "sieve_party: WARNING: --tls-insecure-bench disables "
                    "TLS peer identity verification (benchmark only)\n");
        }
    }

    if (journal_path != NULL && bench_reuse_pool) {
        fprintf(stderr,
                "sieve_party: --journal and --bench-reuse-pool are "
                "mutually exclusive\n");
        return 1;
    }
    if (mode == PARTY_MODE_SIGN || mode == PARTY_MODE_PIPELINE) {
        if (journal_path == NULL && !bench_reuse_pool) {
            fprintf(
                stderr,
                "sieve_party: signing requires --journal <path> "
                "(or pass --bench-reuse-pool for benchmarking only)\n");
            return 1;
        }
        if (bench_reuse_pool) {
            fprintf(
                stderr,
                "sieve_party[%lu]: WARNING: --bench-reuse-pool "
                "disables durable presignature reservation journaling; "
                "pool is reused for benchmarking only\n",
                id_ul);
        }
    }

    if (sus.spool_dir != NULL) {
        if (sus.gate_path == NULL || proto != PARTY_PROTO_SIEVE ||
            (mode != PARTY_MODE_PREP && mode != PARTY_MODE_SIGN) ||
            online_mode != SIEVE_MODE_ABORT || replenish ||
            journal_path != NULL || sus.lanes == 0U ||
            sus.lane >= sus.lanes || sus.batch_stride == 0U ||
            sus.lane >= (1U << (32U - SPOOL_LANE_SHIFT)) ||
            (mode == PARTY_MODE_PREP && sus.pool_target < (uint64_t)B) ||
            (mode == PARTY_MODE_SIGN && !bench_reuse_pool) ||
            (mode == PARTY_MODE_SIGN && sus.arrival_rate > 0.0 &&
             sus.duration_s <= 0.0) ||
            sus.arrival_rate < 0.0) {
            fprintf(stderr,
                    "sieve_party: --spool needs --gate, the sieve "
                    "protocol in abort mode, prep (with --pool-target >= "
                    "B) or sign (with --bench-reuse-pool, and "
                    "--duration-s with --arrival-rate), and lane < "
                    "lanes\n");
            return 1;
        }
    }

    if (out_bundle_path == NULL) {
        out_bundle_path = bundle_path;
    }
    if ((waves_opt != NULL
             ? sieve_sched_profile_parse(&sched, waves_opt)
             : sieve_sched_profile_named(&sched, profile_opt, K)) != 0) {
        fprintf(stderr,
                "Invalid scheduling profile (--profile/--waves)\n");
        usage(argv[0]);
        return 1;
    }
    if (max_attempts_opt > 0ULL) {
        sched.max_attempts = (uint64_t)max_attempts_opt;
    }
    if (sched.max_attempts == 0ULL ||
        sched.max_attempts > (uint64_t)UINT32_MAX) {
        fprintf(stderr, "--max-attempts must be in [1, 2^32 - 1]\n");
        return 1;
    }
    if (sieve_sched_profile_index(&sched, &sched_prof_idx) != 0) {
        sched_prof_idx = SIEVE_SCHED_PROF_CUSTOM;
        if (agreed && online_mode == SIEVE_MODE_ROBUST_A3) {
            fprintf(stderr,
                    "sieve_party: agreed Mode A3 requires a built-in wave "
                    "profile (balanced, economy, or tail)\n");
            return 1;
        }
    }
    Kmax = sieve_sched_max_wave_size(&sched);
    if ((proto == PARTY_PROTO_QUORUS2 ||
         proto == PARTY_PROTO_QUORUS2LUT) &&
        (sched.num_waves != 1U || sched.k[0] != K || shared_hdr)) {
        fprintf(stderr,
                "--profile, --waves and --r1-header apply to the "
                "Sieve protocol only\n");
        return 1;
    }

    sieve_set_backend(SIEVE_BACKEND_AUTO);

    if (net_config_load(&cfg, cfg_path) != 0) {
        fprintf(stderr, "sieve_party[%lu]: failed loading config %s\n",
                id_ul, cfg_path);
        return 1;
    }
    if (wan_matrix_path != NULL) {
        size_t regions[NET_MAX_PEERS];
        int num_regions;
        if (have_delay_override) {
            fprintf(stderr,
                    "sieve_party[%lu]: --delay-ms and --wan-matrix are "
                    "mutually exclusive\n",
                    id_ul);
            return 1;
        }
        num_regions =
            net_config_apply_wan_matrix(&cfg, wan_matrix_path, regions);
        if (num_regions < 1) {
            fprintf(stderr,
                    "sieve_party[%lu]: failed loading WAN matrix %s\n",
                    id_ul, wan_matrix_path);
            return 1;
        }
        if (!quiet) {
            int self_i = net_config_find_party(&cfg, (uint8_t)id_ul);
            if (self_i >= 0) {
                printf(
                    "sieve_party[%lu]: emulated WAN, region %zu of %d\n",
                    id_ul, regions[self_i], num_regions);
            }
        }
    }

    if (net_config_find_party(&cfg, (uint8_t)id_ul) < 0) {
        fprintf(stderr, "sieve_party[%lu]: party ID absent from %s\n",
                id_ul, cfg_path);
        return 1;
    }

    key = (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*key));
    if (key == NULL) {
        return 1;
    }
    memset(key, 0, sizeof(*key));

    if (mode != PARTY_MODE_KEYGEN && mode != PARTY_MODE_IMPORT &&
        mode != PARTY_MODE_DEALER_KEYGEN) {
        int load_rc;
        if ((mode == PARTY_MODE_SIGN || mode == PARTY_MODE_PIPELINE) &&
            journal_path != NULL) {
            load_rc = sieve_bundle_load_file_journaled(
                bundle_path, key, packed_t0, sid_base, &bundles,
                &num_presigs, &journal, journal_path, journal_first_use);
            if (load_rc == 0) {
                journal_open = 1;
            }
        } else {
            load_rc = sieve_bundle_load_file_ex(bundle_path, key,
                                                packed_t0, sid_base,
                                                &bundles, &num_presigs);
        }
        if (load_rc != 0) {
            fprintf(stderr,
                    "sieve_party[%lu]: failed loading bundle/journal %s\n",
                    id_ul, bundle_path);
            goto cleanup;
        }
        cap_presigs = num_presigs;

        if (key->party_id != (uint8_t)id_ul || cfg.n != key->n) {
            fprintf(stderr, "sieve_party[%lu]: bundle/config mismatch\n",
                    id_ul);
            goto cleanup;
        }
        for (i = 0U; i < cfg.n; i++) {
            if (cfg.peers[i].party_id != key->parties[i]) {
                fprintf(stderr,
                        "sieve_party[%lu]: peer order mismatch at %zu\n",
                        id_ul, i);
                goto cleanup;
            }
        }

        if (mode == PARTY_MODE_PREP || mode == PARTY_MODE_PIPELINE ||
            sus.spool_dir != NULL || proto == PARTY_PROTO_QUORUS2LUT) {
            sieve_presig_bundles_free(bundles, cap_presigs);
            bundles = NULL;
            num_presigs = 0U;
            cap_presigs = 0U;
        }
    }

    if (eval_log_path != NULL) {
        eval_fp = fopen(eval_log_path, "w");
        if (eval_fp == NULL) {
            fprintf(stderr, "sieve_party[%lu]: cannot open %s\n", id_ul,
                    eval_log_path);
            goto cleanup;
        }
        fprintf(
            eval_fp,
            "param_set,n,t,party_id,kb,delay_ms,phase,rep_idx,"
            "latency_ms,cpu_ms,bytes_sent,bytes_per_peer,max_peer_bytes,"
            "wire_bytes_sent,rounds,items_ok,verified,ingress_late,"
            "attempts,waves,winning_index,req_latency_ms,profile,"
            "r1_header,req_t0_real_ns,req_t1_real_ns\n");
    }

    if (sus.spool_dir != NULL) {
        gate = spool_gate_map(sus.gate_path);
        if (gate == NULL) {
            fprintf(stderr, "sieve_party[%lu]: cannot map gate %s\n",
                    id_ul, sus.gate_path);
            goto cleanup;
        }
        if (sus.log_prefix != NULL) {
            char lp[4096];
            (void)snprintf(lp, sizeof(lp), "%s.%s.csv", sus.log_prefix,
                           (mode == PARTY_MODE_PREP) ? "batch" : "req");
            sus_req_fp = fopen(lp, "w");
            if (sus_req_fp == NULL) {
                fprintf(stderr, "sieve_party[%lu]: cannot open %s\n",
                        id_ul, lp);
                goto cleanup;
            }
            if (mode == PARTY_MODE_PREP) {
                fprintf(sus_req_fp,
                        "party_id,lane,batch,gate_open_ns,start_ns,end_ns,"
                        "cpu_ns,payload_sent,wire_sent,rounds,ready\n");
            } else {
                fprintf(sus_req_fp,
                        "party_id,lane,req,sig_idx,arrival_ns,start_ns,"
                        "end_ns,latency_ms,service_ms,stall_ms,waves,"
                        "attempts,payload_sent,wire_sent,cpu_ns,"
                        "level_after,ingested,verified\n");
                (void)snprintf(lp, sizeof(lp), "%s.pool.csv",
                               sus.log_prefix);
                sus_pool_fp = fopen(lp, "w");
                if (sus_pool_fp == NULL) {
                    fprintf(stderr, "sieve_party[%lu]: cannot open %s\n",
                            id_ul, lp);
                    goto cleanup;
                }
                fprintf(sus_pool_fp,
                        "party_id,lane,t_ns,event,level,ingested,"
                        "ready_total\n");
            }
        }
    }

    if (log_path != NULL &&
        (mode == PARTY_MODE_SIGN || mode == PARTY_MODE_PIPELINE)) {
        log_fp = fopen(log_path, "w");
        if (log_fp == NULL) {
            fprintf(stderr, "sieve_party[%lu]: cannot open log %s\n",
                    id_ul, log_path);
            goto cleanup;
        }
        fprintf(log_fp,
                "param_set,n,t,party_id,leader_only_r3,delay_ms,sig_idx,K,"
                "batches,winning_attempt,latency_ms,cpu_ms,r1_bytes,"
                "r2_bytes,r3_bytes,total_bytes,wire_bytes,verified,"
                "profile,r1_header,attempts,winning_index,"
                "req_latency_ms,blamed_parties,fallback_waves,outcome,"
                "blamed_ids,noticed_ids,note,req_start_ns,"
                "notice_payload_sent,notice_wire_sent,"
                "notice_payload_recv,notice_wire_recv\n");
    }
    if (test_wave_log_path != NULL &&
        (mode == PARTY_MODE_SIGN || mode == PARTY_MODE_PIPELINE)) {
        test_wave_log_fp = fopen(test_wave_log_path, "w");
        if (test_wave_log_fp == NULL) {
            fprintf(stderr, "sieve_party[%lu]: cannot open wave log %s\n",
                    id_ul, test_wave_log_path);
            goto cleanup;
        }
        fprintf(test_wave_log_fp,
                "sig_idx,wave_idx,send_ns,sched_start_ns,chain_t0_ns,"
                "prev_dirty,sid_hex\n");
    }

    /* Configure TCP mesh and scale round timeout for link latency & prep.
     */
    {
        uint32_t max_cfg_delay = delay_ms;
        size_t s_i, d_i;
        int wan_emulation =
            (wan_matrix_path != NULL || bandwidth_mbps > 0.0 ||
             jitter_ms > 0.0 || jitter_frac > 0.0);
        for (s_i = 0U; s_i < cfg.n; s_i++) {
            for (d_i = 0U; d_i < cfg.n; d_i++) {
                uint32_t d_ms =
                    (cfg.link_delay_us[s_i][d_i] + 999U) / 1000U;
                if (cfg.has_link_delay[s_i][d_i] && d_ms > max_cfg_delay) {
                    max_cfg_delay = d_ms;
                }
            }
        }
        net_options_default(&net_opts);
        net_opts.default_delay_ms = delay_ms;
        net_opts.bandwidth_bps = (uint64_t)llround(bandwidth_mbps * 1.0e6);
        net_opts.jitter_us = (uint32_t)llround(jitter_ms * 1000.0);
        net_opts.jitter_ppm = (uint32_t)llround(jitter_frac * 1.0e6);
        net_opts.jitter_seed = have_seed ? seed_val : 0x5EEDULL;
        net_opts.bw_model = bw_model;
        /*
         * With the WAN emulation, frames enter the emulated link at the
         * sender's send time; this needs one shared clock, so it is used
         * only when all parties run on this host.
         */
        net_opts.sender_clock =
            wan_emulation && net_config_is_loopback(&cfg);
        if (wan_emulation && !net_opts.sender_clock && !quiet) {
            printf(
                "sieve_party[%lu]: remote peers, emulated links start "
                "at receive time\n",
                id_ul);
        }
        net_opts.enable_tls = enable_tls;
        net_opts.tls_insecure_bench = tls_insecure_bench;
        net_opts.tls_cert_file = tls_cert_path;
        net_opts.tls_key_file = tls_key_path;
        net_opts.tls_ca_file = tls_ca_path;
        net_opts.tls_peers_file = tls_peers_path;
        net_opts.io_timeout_ms = 60000U + max_cfg_delay * 20U;
        net_opts.nic_shared_path = nic_shared_path;
        /* Sustained operation: a worker may wait at a batch barrier
         * until the pool of a slower party drains to the same level. */
        if (sus.spool_dir != NULL && net_opts.io_timeout_ms < 1800000U) {
            net_opts.io_timeout_ms = 1800000U;
        }
        /* Many meshes per party start at once on few cores. */
        if (sus.spool_dir != NULL) {
            net_opts.connect_timeout_ms = 300000U;
        }
    }

    if (net_init_mesh(&net, &cfg, (uint8_t)id_ul, &net_opts) != 0) {
        fprintf(stderr, "sieve_party[%lu]: mesh connection failed\n",
                id_ul);
        goto cleanup;
    }
    net_inited = 1;
    eval_net = &net;

    if (have_delay_override) {
        for (i = 0U; i < net.n; i++) {
            if (i != net.self_idx) {
                (void)net_set_peer_delay_ms(&net, i, delay_ms);
            }
        }
        effective_delay_ms = delay_ms;
    } else if (net.n > 1U) {
        uint64_t sum_d = 0ULL;
        for (i = 0U; i < net.n; i++) {
            if (i != net.self_idx) {
                sum_d += net.peers[i].link.delay_ns / 1000ULL;
            }
        }
        effective_delay_ms =
            (uint32_t)((sum_d + (uint64_t)(net.n - 1U) * 500ULL) /
                       ((uint64_t)(net.n - 1U) * 1000ULL));
    }

    setup_timeout_ms = net.io_timeout_ms;
    round_timeout_ms =
        have_round_timeout
            ? round_timeout_ms_opt
            : net_derive_round_timeout_ms(
                  &net, (proto == PARTY_PROTO_QUORUS2LUT)
                            ? (NET_FRAME_HDR_BYTES +
                               (size_t)K * Q2LUT_R2_MSG_BYTES)
                            : (NET_FRAME_HDR_BYTES +
                               (size_t)Kmax * SIEVE_ROBUST_MAX_MSG_BYTES +
                               SIEVE_WAVE_HDR_BYTES));

    /* -------------------------------------------------------------------
     */
    /* Mode 1a: KEYGEN (dealer-free distributed key generation, 15 rounds)
     */
    /* -------------------------------------------------------------------
     */
    if (mode == PARTY_MODE_KEYGEN) {
        size_t n = cfg.n;
        size_t t = have_t ? t_opt : ((n - 1U) / 2U);
        uint8_t parties[SHAMIR_MAX_PARTIES];
        uint8_t party_seed[32];
        uint32_t rep;

        if (n < 3U || 2U * t + 1U > n || t == 0U) {
            fprintf(
                stderr,
                "sieve_party[%lu]: invalid keygen quorum (n=%zu, t=%zu)\n",
                id_ul, n, t);
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            parties[i] = cfg.peers[i].party_id;
        }

        if (mpc_net_adapter_init(&adapter, &net, SESSION_DOMAIN_KEYGEN,
                                 0U) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (have_seed) {
            derive_seeded_bytes(party_seed, sizeof(party_seed), seed_val,
                                0ULL, (uint8_t)id_ul, 0x20U);
            if (mpc_party_init_bench_seed(&mpc_party, n, t, net.self_idx,
                                          parties, &adapter.transport,
                                          party_seed) != MPC_OK) {
                sieve_wipe(party_seed, sizeof(party_seed));
                fprintf(stderr,
                        "sieve_party[%lu]: mpc_party_init failed\n",
                        id_ul);
                goto cleanup;
            }
            sieve_wipe(party_seed, sizeof(party_seed));
        } else if (mpc_party_init(&mpc_party, n, t, net.self_idx, parties,
                                  &adapter.transport) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (mpc_party_set_verify_reps(&mpc_party, verify_reps) != MPC_OK) {
            mpc_party_free(&mpc_party);
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        mpc_inited = 1;

        for (rep = 0U; rep < repeats; rep++) {
            phase_metrics_t snap;
            phase_metrics_t acc;

            if (net_barrier(&net, barrier_seq++) != 0) {
                goto cleanup;
            }
            if (rep == 0U) {
                net_reset_counters(&net);
            }

            if (have_seed) {
                derive_seeded_bytes(sid_base, sizeof(sid_base), seed_val,
                                    (uint64_t)rep, 0U, 3U);
            } else {
                derive_default_key_sid(sid_base, n, t, parties, rep);
            }

            adapter.session_id = SESSION_DOMAIN_KEYGEN | (uint64_t)rep;
            adapter.attempt_id = rep;
            mpc_party_reset_stats(&mpc_party);

            memset(&acc, 0, sizeof(acc));
            snap_begin(&snap, &net);
            if (sieve_keygen_party(&mpc_party, sid_base, key, packed_t0) !=
                SIEVE_PREP_OK) {
                fprintf(stderr,
                        "sieve_party[%lu]: distributed keygen %" PRIu32
                        " aborted\n",
                        id_ul, rep);
                goto cleanup;
            }
            snap_accum(&acc, &snap, &net);

            write_eval_row(eval_fp, n, t, id_ul, 1U, effective_delay_ms,
                           "keygen", rep, &acc, net.self_idx,
                           mpc_party.rounds_executed, 1U, 1);

            if (!quiet && net.self_idx == 0U) {
                printf("  [ML-DSA-%d n=%zu t=%zu keygen=%" PRIu32
                       "] rounds=%zu lat=%.2f ms cpu=%.2f ms "
                       "sent=%" PRIu64 " B\n",
                       MLD_CONFIG_PARAMETER_SET, n, t, rep,
                       mpc_party.rounds_executed,
                       (double)acc.wall_ns / 1e6, (double)acc.cpu_ns / 1e6,
                       acc.payload_sent);
            }
        }

        if (sieve_bundle_save_file(out_bundle_path, key, packed_t0,
                                   sid_base, NULL, 0U) != 0) {
            fprintf(stderr, "sieve_party[%lu]: failed saving %s\n", id_ul,
                    out_bundle_path);
            goto cleanup;
        }
        if (pk_path != NULL && net.self_idx == 0U) {
            if (save_binary_atomic(pk_path, key->pk,
                                   MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
                fprintf(stderr, "sieve_party[%lu]: failed writing %s\n",
                        id_ul, pk_path);
                goto cleanup;
            }
        }
        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    /* -------------------------------------------------------------------
     */
    /* Mode 1b: IMPORT (exact distributed key import, 14 rounds) */
    /* -------------------------------------------------------------------
     */
    if (mode == PARTY_MODE_IMPORT) {
        size_t n = cfg.n;
        size_t t = have_t ? t_opt : ((n - 1U) / 2U);
        size_t importer_idx = 0U;
        uint8_t parties[SHAMIR_MAX_PARTIES];
        uint8_t party_seed[32];
        uint8_t seeded_pk[MLDSA_CRYPTO_PUBLICKEYBYTES];
        uint8_t seeded_sk[MLDSA_CRYPTO_SECRETKEYBYTES];
        uint32_t rep;

        if (n < 3U || 2U * t + 1U > n || t == 0U) {
            fprintf(
                stderr,
                "sieve_party[%lu]: invalid import quorum (n=%zu, t=%zu)\n",
                id_ul, n, t);
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            parties[i] = cfg.peers[i].party_id;
        }

        if (have_importer) {
            int f_idx =
                net_config_find_party(&cfg, (uint8_t)importer_id_ul);
            if (importer_id_ul == 0UL || importer_id_ul > 255UL ||
                f_idx < 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: invalid --importer %lu\n",
                        id_ul, importer_id_ul);
                goto cleanup;
            }
            importer_idx = (size_t)f_idx;
        }

        if (net.self_idx == importer_idx) {
            if (import_sk_path != NULL) {
                if (load_binary_file(import_sk_path, &import_sk_buf,
                                     &import_sk_len) != 0 ||
                    import_sk_len != MLDSA_CRYPTO_SECRETKEYBYTES) {
                    fprintf(stderr,
                            "sieve_party[%lu]: invalid --import-sk %s\n",
                            id_ul, import_sk_path);
                    goto cleanup;
                }
            } else if (!have_seed) {
                fprintf(stderr,
                        "sieve_party[%lu]: --mode import requires "
                        "--import-sk <sk.bin> on importer\n",
                        id_ul);
                goto cleanup;
            }
        }

        if (expected_pk_path != NULL) {
            if (load_binary_file(expected_pk_path, &expected_pk_buf,
                                 &expected_pk_len) != 0 ||
                expected_pk_len != MLDSA_CRYPTO_PUBLICKEYBYTES) {
                fprintf(stderr,
                        "sieve_party[%lu]: invalid --expected-pk %s\n",
                        id_ul, expected_pk_path);
                goto cleanup;
            }
        }

        if (mpc_net_adapter_init(&adapter, &net, SESSION_DOMAIN_IMPORT,
                                 0U) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (have_seed) {
            derive_seeded_bytes(party_seed, sizeof(party_seed), seed_val,
                                0ULL, (uint8_t)id_ul, 0x24U);
            if (mpc_party_init_bench_seed(&mpc_party, n, t, net.self_idx,
                                          parties, &adapter.transport,
                                          party_seed) != MPC_OK) {
                sieve_wipe(party_seed, sizeof(party_seed));
                fprintf(stderr,
                        "sieve_party[%lu]: mpc_party_init failed\n",
                        id_ul);
                goto cleanup;
            }
            sieve_wipe(party_seed, sizeof(party_seed));
        } else if (mpc_party_init(&mpc_party, n, t, net.self_idx, parties,
                                  &adapter.transport) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (mpc_party_set_verify_reps(&mpc_party, verify_reps) != MPC_OK) {
            mpc_party_free(&mpc_party);
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        mpc_inited = 1;

        for (rep = 0U; rep < repeats; rep++) {
            phase_metrics_t snap;
            phase_metrics_t acc;
            const uint8_t *my_sk_ptr = NULL;

            if (net_barrier(&net, barrier_seq++) != 0) {
                goto cleanup;
            }
            if (rep == 0U) {
                net_reset_counters(&net);
            }

            if (have_seed) {
                derive_seeded_bytes(sid_base, sizeof(sid_base), seed_val,
                                    (uint64_t)rep, 0U, 3U);
            } else {
                derive_default_key_sid(sid_base, n, t, parties, rep);
            }

            if (net.self_idx == importer_idx) {
                if (import_sk_buf != NULL) {
                    my_sk_ptr = import_sk_buf;
                } else {
                    uint8_t kg_seed[MLDSA_SEEDBYTES];
                    derive_seeded_bytes(kg_seed, sizeof(kg_seed), seed_val,
                                        (uint64_t)rep, 0U, 0x31U);
                    if (mld_sign_keypair_internal(seeded_pk, seeded_sk,
                                                  kg_seed, NULL) != 0) {
                        goto cleanup;
                    }
                    my_sk_ptr = seeded_sk;
                }
            }

            adapter.session_id = SESSION_DOMAIN_IMPORT | (uint64_t)rep;
            adapter.attempt_id = rep;
            mpc_party_reset_stats(&mpc_party);

            memset(&acc, 0, sizeof(acc));
            snap_begin(&snap, &net);
            if (sieve_import_party_ex(&mpc_party, sid_base, importer_idx,
                                      my_sk_ptr, expected_pk_buf, key,
                                      packed_t0,
                                      &import_fault) != SIEVE_PREP_OK) {
                fprintf(stderr,
                        "sieve_party[%lu]: key import %" PRIu32
                        " aborted\n",
                        id_ul, rep);
                goto cleanup;
            }
            snap_accum(&acc, &snap, &net);

            write_eval_row(eval_fp, n, t, id_ul, 1U, effective_delay_ms,
                           "import", rep, &acc, net.self_idx,
                           mpc_party.rounds_executed, 1U, 1);

            if (!quiet && net.self_idx == 0U) {
                printf("  [ML-DSA-%d n=%zu t=%zu import=%" PRIu32
                       "] rounds=%zu lat=%.2f ms cpu=%.2f ms "
                       "sent=%" PRIu64 " B\n",
                       MLD_CONFIG_PARAMETER_SET, n, t, rep,
                       mpc_party.rounds_executed,
                       (double)acc.wall_ns / 1e6, (double)acc.cpu_ns / 1e6,
                       acc.payload_sent);
            }
        }

        if (sieve_bundle_save_file(out_bundle_path, key, packed_t0,
                                   sid_base, NULL, 0U) != 0) {
            fprintf(stderr, "sieve_party[%lu]: failed saving %s\n", id_ul,
                    out_bundle_path);
            goto cleanup;
        }
        if (pk_path != NULL && net.self_idx == 0U) {
            if (save_binary_atomic(pk_path, key->pk,
                                   MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
                fprintf(stderr, "sieve_party[%lu]: failed writing %s\n",
                        id_ul, pk_path);
                goto cleanup;
            }
        }
        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    /* -------------------------------------------------------------------
     */
    /* Mode 1c: DEALER-KEYGEN (explicit test-only coordinator dealer) */
    /* -------------------------------------------------------------------
     */
    if (mode == PARTY_MODE_DEALER_KEYGEN) {
        size_t n = cfg.n;
        size_t t = have_t ? t_opt : ((n - 1U) / 2U);
        uint8_t parties[SHAMIR_MAX_PARTIES];
        uint8_t *tx_blob = NULL;
        uint32_t rep;

        if (n < 2U || 2U * t + 1U > n || t == 0U) {
            fprintf(
                stderr,
                "sieve_party[%lu]: invalid keygen quorum (n=%zu, t=%zu)\n",
                id_ul, n, t);
            goto cleanup;
        }
        for (i = 0U; i < n; i++) {
            parties[i] = cfg.peers[i].party_id;
        }
        if (net.self_idx == 0U) {
            tx_blob = (uint8_t *)malloc(n * SIEVE_KEY_WIRE_BYTES);
            if (tx_blob == NULL) {
                goto cleanup;
            }
        }

        for (rep = 0U; rep < repeats; rep++) {
            phase_metrics_t snap;
            phase_metrics_t acc;
            net_round_tag_t tag;
            uint8_t send_mask[NET_MAX_PEERS];
            uint8_t recv_mask[NET_MAX_PEERS];
            const uint8_t *send_bufs[NET_MAX_PEERS];
            size_t send_lens[NET_MAX_PEERS];
            const uint8_t *rx_ptrs[NET_MAX_PEERS];
            size_t rx_lens[NET_MAX_PEERS];

            if (net_barrier(&net, barrier_seq++) != 0) {
                free(tx_blob);
                goto cleanup;
            }
            if (rep == 0U) {
                net_reset_counters(&net);
            }

            memset(&acc, 0, sizeof(acc));
            memset(send_mask, 0, sizeof(send_mask));
            memset(recv_mask, 0, sizeof(recv_mask));
            memset(send_bufs, 0, sizeof(send_bufs));
            memset(send_lens, 0, sizeof(send_lens));

            snap_begin(&snap, &net);

            tag.session_id = SESSION_DOMAIN_KEYGEN | (uint64_t)rep;
            tag.attempt_id = rep;
            tag.round_id = 1U;

            if (net.self_idx == 0U) {
                uint8_t key_seed[MLDSA_SEEDBYTES];
                uint8_t share_seed[32];
                sieve_dealer_t *dealer =
                    (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
                sieve_party_key_t *all_keys =
                    (sieve_party_key_t *)sieve_alloc_aligned(
                        n * sizeof(*all_keys));
                size_t p_i;

                if (dealer == NULL || all_keys == NULL) {
                    free(all_keys);
                    free(dealer);
                    free(tx_blob);
                    goto cleanup;
                }
                memset(all_keys, 0, n * sizeof(*all_keys));

                if (have_seed) {
                    derive_seeded_bytes(key_seed, sizeof(key_seed),
                                        seed_val, (uint64_t)rep, 0U, 1U);
                    derive_seeded_bytes(share_seed, sizeof(share_seed),
                                        seed_val, (uint64_t)rep, 0U, 2U);
                    derive_seeded_bytes(sid_base, sizeof(sid_base),
                                        seed_val, (uint64_t)rep, 0U, 3U);
                } else if (fill_os_random(key_seed, sizeof(key_seed)) !=
                               0 ||
                           fill_os_random(share_seed,
                                          sizeof(share_seed)) != 0 ||
                           fill_os_random(sid_base, sizeof(sid_base)) !=
                               0) {
                    free(all_keys);
                    free(dealer);
                    free(tx_blob);
                    goto cleanup;
                }

                if (sieve_dealer_keygen_ex(dealer, all_keys, parties, n, t,
                                           key_seed, share_seed,
                                           point_mode) != 0) {
                    free(all_keys);
                    sieve_dealer_free(dealer);
                    free(dealer);
                    free(tx_blob);
                    goto cleanup;
                }

                for (p_i = 0U; p_i < n; p_i++) {
                    (void)sieve_key_pack_wire(
                        tx_blob + p_i * SIEVE_KEY_WIRE_BYTES,
                        &all_keys[p_i], dealer->sk + MLDSA_SK_T0_OFFSET,
                        sid_base);
                    if (p_i != 0U) {
                        send_mask[p_i] = 1U;
                        send_bufs[p_i] =
                            tx_blob + p_i * SIEVE_KEY_WIRE_BYTES;
                        send_lens[p_i] = SIEVE_KEY_WIRE_BYTES;
                    }
                }

                for (p_i = 0U; p_i < n; p_i++) {
                    sieve_party_key_free(&all_keys[p_i]);
                }
                free(all_keys);
                sieve_dealer_free(dealer);
                free(dealer);

                if (net_round_exchange(&net, &tag, send_mask, send_bufs,
                                       send_lens, recv_mask, rx_ptrs,
                                       rx_lens, NULL) != 0) {
                    free(tx_blob);
                    goto cleanup;
                }

                sieve_party_key_free(key);
                if (sieve_key_unpack_wire_ex(key, packed_t0, sid_base, n,
                                             t, 0U, parties, tx_blob,
                                             point_mode) != 0) {
                    free(tx_blob);
                    goto cleanup;
                }
            } else {
                recv_mask[0] = 1U;
                if (net_round_exchange(&net, &tag, send_mask, NULL, NULL,
                                       recv_mask, rx_ptrs, rx_lens,
                                       NULL) != 0 ||
                    rx_lens[0] != SIEVE_KEY_WIRE_BYTES) {
                    goto cleanup;
                }
                sieve_party_key_free(key);
                if (sieve_key_unpack_wire_ex(
                        key, packed_t0, sid_base, n, t, net.self_idx,
                        parties, rx_ptrs[0], point_mode) != 0) {
                    goto cleanup;
                }
            }

            snap_accum(&acc, &snap, &net);
            write_eval_row(eval_fp, n, t, id_ul, 1U, effective_delay_ms,
                           "dealer-keygen", rep, &acc, net.self_idx, 1U,
                           1U, 1);
        }

        free(tx_blob);

        if (sieve_bundle_save_file(out_bundle_path, key, packed_t0,
                                   sid_base, NULL, 0U) != 0) {
            fprintf(stderr, "sieve_party[%lu]: failed saving %s\n", id_ul,
                    out_bundle_path);
            goto cleanup;
        }
        if (pk_path != NULL && net.self_idx == 0U) {
            if (save_binary_atomic(pk_path, key->pk,
                                   MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
                fprintf(stderr, "sieve_party[%lu]: failed writing %s\n",
                        id_ul, pk_path);
                goto cleanup;
            }
        }
        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        if (!quiet && net.self_idx == 0U) {
            printf(
                "  [ML-DSA-%d n=%zu t=%zu dealer-keygen] repeats=%" PRIu32
                " wrote key shares\n",
                MLD_CONFIG_PARAMETER_SET, n, t, repeats);
        }
        exit_code = 0;
        goto cleanup;
    }

    if (have_points && mode != PARTY_MODE_KEYGEN &&
        mode != PARTY_MODE_IMPORT && mode != PARTY_MODE_DEALER_KEYGEN &&
        key->point_mode != point_mode) {
        fprintf(stderr,
                "sieve_party[%lu]: bundle point_mode (%d) mismatches "
                "--points (%d)\n",
                id_ul, (int)key->point_mode, (int)point_mode);
        goto cleanup;
    }

    /* Robust Mode A3 opens degree-2t values; abort mode and B5 use t. */
    default_d_w1 =
        (online_mode == SIEVE_MODE_ROBUST_A3) ? 2U * key->t : key->t;
    if (online_mode != SIEVE_MODE_ABORT &&
        (proto != PARTY_PROTO_SIEVE || leader_only_r3 ||
         (mode != PARTY_MODE_SIGN && mode != PARTY_MODE_PIPELINE &&
          mode != PARTY_MODE_PREP) ||
         (mode == PARTY_MODE_SIGN && !replenish))) {
        fprintf(stderr,
                "sieve_party[%lu]: --online a3|b5 requires the sieve "
                "protocol, all-to-all release and sign --replenish or "
                "pipeline mode\n",
                id_ul);
        goto cleanup;
    }
    if (online_mode != SIEVE_MODE_ABORT && mode == PARTY_MODE_SIGN) {
        /* Stored bundles are abort-mode presignatures; robust attempts
         * draw fresh ones from on-demand preprocessing. */
        sieve_presig_bundles_free(bundles, cap_presigs);
        bundles = NULL;
        num_presigs = 0U;
        cap_presigs = 0U;
    }

    /* Initialize MPC party context when distributed prep may execute. */
    if (proto == PARTY_PROTO_SIEVE &&
        (mode == PARTY_MODE_PREP || mode == PARTY_MODE_PIPELINE ||
         replenish)) {
        uint8_t party_seed[32];
        size_t d_w1_chk = have_dw1 ? dw1_opt : default_d_w1;

        if (key->t == 0U ||
            (d_w1_chk != key->t && d_w1_chk != 2U * key->t) ||
            d_w1_chk >= key->n ||
            (online_mode == SIEVE_MODE_ROBUST_A3 &&
             (4U * key->t + 1U > key->n || d_w1_chk != 2U * key->t)) ||
            (online_mode == SIEVE_MODE_ROBUST_B5 &&
             (3U * key->t + 1U > key->n || d_w1_chk != key->t))) {
            fprintf(stderr,
                    "sieve_party[%lu]: invalid prep parameters (t=%zu, "
                    "d_w1=%zu, n=%zu)\n",
                    id_ul, key->t, d_w1_chk, key->n);
            goto cleanup;
        }
        if (mpc_net_adapter_init(&adapter, &net, SESSION_DOMAIN_PREP,
                                 0U) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (have_seed) {
            derive_seeded_bytes(party_seed, sizeof(party_seed), seed_val,
                                0ULL, (uint8_t)id_ul, 0x10U);
            if (mpc_party_init_bench_seed(&mpc_party, key->n, key->t,
                                          key->party_idx, key->parties,
                                          &adapter.transport,
                                          party_seed) != MPC_OK) {
                sieve_wipe(party_seed, sizeof(party_seed));
                fprintf(stderr,
                        "sieve_party[%lu]: mpc_party_init failed\n",
                        id_ul);
                goto cleanup;
            }
            sieve_wipe(party_seed, sizeof(party_seed));
        } else if (mpc_party_init(&mpc_party, key->n, key->t,
                                  key->party_idx, key->parties,
                                  &adapter.transport) != MPC_OK) {
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        if (mpc_party_set_verify_reps(&mpc_party, verify_reps) != MPC_OK) {
            mpc_party_free(&mpc_party);
            fprintf(stderr, "sieve_party[%lu]: mpc_party_init failed\n",
                    id_ul);
            goto cleanup;
        }
        mpc_inited = 1;
    }

    /* -------------------------------------------------------------------
     */
    /* Mode 2: PREP (dealer-free distributed preprocessing over TCP) */
    /* -------------------------------------------------------------------
     */
    if (mode == PARTY_MODE_PREP && (proto == PARTY_PROTO_QUORUS2 ||
                                    proto == PARTY_PROTO_QUORUS2LUT)) {
        if (sieve_bundle_save_file(out_bundle_path, key, packed_t0,
                                   sid_base, NULL, 0U) != 0) {
            fprintf(stderr, "sieve_party[%lu]: failed saving %s\n", id_ul,
                    out_bundle_path);
            goto cleanup;
        }
        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    if (mode == PARTY_MODE_PREP && sus.spool_dir != NULL) {
        /* Sustained worker: lane-local batches batch_first, batch_first +
         * stride, ..., each started when the refill rule allows it,
         * until the online process of this instance stops. */
        size_t d_w1 = have_dw1 ? dw1_opt : default_d_w1;
        uint64_t j;

        for (j = sus.batch_first;; j += sus.batch_stride) {
            phase_metrics_t acc;
            size_t rounds_exec = 0U;
            size_t ready_cnt = 0U;
            uint64_t t_open, t_start, t_end;

            while (atomic_load(&gate->stop) == 0ULL &&
                   !spool_gate_allows(gate, j, sus.pool_target,
                                      (uint64_t)B)) {
                sleep_ns(2ULL * SPOOL_POLL_NS);
            }
            if (atomic_load(&gate->stop) != 0ULL) {
                break;
            }
            t_open = net_now_ns();
            if (net_barrier(&net, barrier_seq++) != 0) {
                if (atomic_load(&gate->stop) != 0ULL) {
                    break;
                }
                fprintf(stderr, "sieve_party[%lu]: prep barrier failed\n",
                        id_ul);
                goto cleanup;
            }
            if (j == (uint64_t)sus.batch_first) {
                net_reset_counters(&net);
            }
            t_start = net_now_ns();
            if (run_one_prep_batch(
                    &mpc_party, &adapter, &net, key, sid_base,
                    ((uint64_t)sus.lane << SPOOL_LANE_SHIFT) | j, 0ULL,
                    (size_t)B, online_mode, d_w1, open_mode, &prep_vopts,
                    &bundles, &num_presigs, &cap_presigs, &acc,
                    &rounds_exec, &ready_cnt) != 0) {
                if (atomic_load(&gate->stop) != 0ULL) {
                    break;
                }
                fprintf(stderr,
                        "sieve_party[%lu]: prep batch %" PRIu64
                        " aborted\n",
                        id_ul, j);
                goto cleanup;
            }
            t_end = net_now_ns();
            if (spool_write_batch(sus.spool_dir, j, bundles,
                                  num_presigs) != 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: spool write of batch %" PRIu64
                        " failed\n",
                        id_ul, j);
                goto cleanup;
            }
            (void)atomic_fetch_add(&gate->written_batches, 1ULL);
            sieve_presig_bundles_free(bundles, cap_presigs);
            bundles = NULL;
            num_presigs = 0U;
            cap_presigs = 0U;

            write_eval_row(eval_fp, key->n, key->t, id_ul, B,
                           effective_delay_ms, "prep", (uint32_t)j, &acc,
                           net.self_idx, rounds_exec, ready_cnt, 1);
            if (sus_req_fp != NULL) {
                fprintf(sus_req_fp,
                        "%lu,%" PRIu32 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                        ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                        ",%zu,%zu\n",
                        id_ul, sus.lane, j, t_open, t_start, t_end,
                        acc.cpu_ns, acc.payload_sent, acc.wire_sent,
                        rounds_exec, ready_cnt);
                fflush(sus_req_fp);
            }
        }
        exit_code = 0;
        goto cleanup;
    }

    if (mode == PARTY_MODE_PREP) {
        size_t d_w1 = have_dw1 ? dw1_opt : default_d_w1;
        uint32_t rep;
#ifdef SIEVE_PROFILE
        uint64_t prof_cpu_ns_acc = 0ULL;
#endif

        if (online_mode != SIEVE_MODE_ABORT) {
            fprintf(stderr,
                    "sieve_party[%lu]: robust presignatures are generated "
                    "on demand (sign --replenish or pipeline mode)\n",
                    id_ul);
            goto cleanup;
        }

        for (rep = 0U; rep < repeats; rep++) {
            phase_metrics_t acc;
            size_t rounds_exec = 0U;
            size_t ready_cnt = 0U;

            if (net_barrier(&net, barrier_seq++) != 0) {
                fprintf(stderr, "sieve_party[%lu]: prep barrier failed\n",
                        id_ul);
                goto cleanup;
            }
            if (rep == 0U) {
                net_reset_counters(&net);
                net_io_stats_reset();
                party_rusage_mark();
#ifdef SIEVE_PROFILE
                sieve_prof_reset();
#endif
            }

            if (run_one_prep_batch(
                    &mpc_party, &adapter, &net, key, sid_base,
                    (uint64_t)rep, 0ULL, (size_t)B, online_mode, d_w1,
                    open_mode, &prep_vopts, &bundles, &num_presigs,
                    &cap_presigs, &acc, &rounds_exec, &ready_cnt) != 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: prep batch %" PRIu32
                        " aborted\n",
                        id_ul, rep);
                goto cleanup;
            }
#ifdef SIEVE_PROFILE
            prof_cpu_ns_acc += acc.cpu_ns;
#endif

            write_eval_row(eval_fp, key->n, key->t, id_ul, B,
                           effective_delay_ms, "prep", rep, &acc,
                           net.self_idx, rounds_exec, ready_cnt, 1);

            if (!quiet && net.self_idx == 0U) {
                printf("  [ML-DSA-%d n=%zu party=%lu prep=%" PRIu32
                       "] B=%" PRIu32
                       " ready=%zu rounds=%zu lat=%.2f ms "
                       "cpu=%.2f ms sent=%" PRIu64 " B\n",
                       MLD_CONFIG_PARAMETER_SET, key->n, id_ul, rep, B,
                       ready_cnt, rounds_exec, (double)acc.wall_ns / 1e6,
                       (double)acc.cpu_ns / 1e6, acc.payload_sent);
            }
        }
        party_io_report(id_ul);
#ifdef SIEVE_PROFILE
        if (net.self_idx == 0U &&
            (!quiet || getenv("SIEVE_PROF_PRINT") != NULL)) {
            (void)prof_cpu_ns_acc;
            sieve_prof_print_prep((double)repeats * (double)B, 3.6);
            fflush(stdout);
        }
#endif

        if (sieve_bundle_save_file(out_bundle_path, key, packed_t0,
                                   sid_base, bundles, num_presigs) != 0) {
            fprintf(stderr, "sieve_party[%lu]: failed saving %s\n", id_ul,
                    out_bundle_path);
            goto cleanup;
        }
        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    /* -------------------------------------------------------------------
     */
    /* Mode 3 & 4: SIGN and PIPELINE */
    /* -------------------------------------------------------------------
     */
    if (leader_only_r3) {
        int lidx = net_config_find_party(&cfg, 1U);
        if (lidx < 0) {
            fprintf(
                stderr,
                "sieve_party[%lu]: --leader-only-r3 requires party 1\n",
                id_ul);
            goto cleanup;
        }
        leader_idx = (size_t)lidx;
    }
    {
        /* Resolve test-only target parties to peer slots. */
        unsigned long ids[4] = {test_corrupt_to, test_withhold_to,
                                test_notice_to, test_withhold_status_to};
        int *idx[4] = {&test_corrupt_idx, &test_withhold_idx,
                       &test_notice_idx, &test_withhold_status_idx};
        size_t q;
        for (q = 0U; q < 4U; q++) {
            if (ids[q] != 0UL) {
                *idx[q] = net_config_find_party(&cfg, (uint8_t)ids[q]);
                if (*idx[q] < 0) {
                    fprintf(stderr,
                            "sieve_party[%lu]: unknown test party\n",
                            id_ul);
                    goto cleanup;
                }
            }
        }
        (void)test_notice_all;
    }

    memcpy(verify_pk, key->pk, MLDSA_CRYPTO_PUBLICKEYBYTES);
    if (pk_path != NULL) {
        uint8_t *pk_file = NULL;
        size_t pk_len = 0U;
        if (load_binary_file(pk_path, &pk_file, &pk_len) != 0 ||
            pk_len != MLDSA_CRYPTO_PUBLICKEYBYTES ||
            memcmp(pk_file, key->pk, MLDSA_CRYPTO_PUBLICKEYBYTES) != 0) {
            free(pk_file);
            fprintf(stderr, "sieve_party[%lu]: invalid pk file %s\n",
                    id_ul, pk_path);
            goto cleanup;
        }
        memcpy(verify_pk, pk_file, MLDSA_CRYPTO_PUBLICKEYBYTES);
        free(pk_file);
    }

    if (msg_path != NULL) {
        if (load_binary_file(msg_path, &custom_msg, &custom_msg_len) !=
            0) {
            fprintf(stderr, "sieve_party[%lu]: failed reading %s\n", id_ul,
                    msg_path);
            goto cleanup;
        }
    }

    /* -------------------------------------------------------------------
     */
    /* Quorus 2.0 4-Round Online Baseline (Protocol 4) */
    /* -------------------------------------------------------------------
     */
    if (proto == PARTY_PROTO_QUORUS2) {
        uint8_t q2_dseed[32];
        uint64_t q2_dseq = 0ULL;
        uint32_t sig_idx;

        q2_ext = (q2_key_ext_t *)sieve_alloc_aligned(sizeof(*q2_ext));
        q2_states = (q2_online_state_t *)sieve_alloc_aligned(
            (size_t)K * sizeof(*q2_states));
        q2_bundles =
            (q2_attempt_bundle_t *)calloc((size_t)K, sizeof(*q2_bundles));
        tx_r1 = (uint8_t *)malloc((size_t)K * Q2_R1_MSG_BYTES);
        tx_r2 = (uint8_t *)malloc((size_t)K * Q2_R2_MSG_BYTES);
        tx_r3 = (uint8_t *)malloc((size_t)K * Q2_R3_MSG_BYTES);
        tx_r4 = (uint8_t *)malloc((size_t)K * Q2_R4_MSG_BYTES);
        if (q2_ext == NULL || q2_states == NULL || q2_bundles == NULL ||
            tx_r1 == NULL || tx_r2 == NULL || tx_r3 == NULL ||
            tx_r4 == NULL) {
            fprintf(stderr, "sieve_party[%lu]: q2 allocation failed\n",
                    id_ul);
            goto cleanup;
        }
        q2_key_ext_init(q2_ext, key);
        memset(q2_states, 0, (size_t)K * sizeof(*q2_states));
        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
            if (q2_online_state_init(&q2_states[k_idx], key->n) != 0) {
                goto cleanup;
            }
        }

        if (net.self_idx == 0U) {
            if (have_seed) {
                derive_seeded_bytes(q2_dseed, sizeof(q2_dseed), seed_val,
                                    0ULL, 0U, 0x51U);
            } else if (fill_os_random(q2_dseed, sizeof(q2_dseed)) != 0) {
                fprintf(stderr, "sieve_party[%lu]: OS RNG failed\n",
                        id_ul);
                goto cleanup;
            }
            q2_dealer =
                (q2_dealer_t *)sieve_alloc_aligned(sizeof(*q2_dealer));
            q2_all_bundles = (q2_attempt_bundle_t *)calloc(
                key->n, sizeof(*q2_all_bundles));
            q2_wire_blob = (uint8_t *)malloc(
                (key->n > 1U ? (key->n - 1U) : 1U) * Q2_BUNDLE_WIRE_BYTES);
            if (q2_dealer == NULL || q2_all_bundles == NULL ||
                q2_wire_blob == NULL ||
                q2_dealer_init(q2_dealer, key->parties, key->n, key->t,
                               key->point_mode, key->pk, q2_dseed) != 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: q2_dealer_init failed\n",
                        id_ul);
                goto cleanup;
            }
        }

        if (journal_open) {
            base_pid = journal.next_id;
        }

        for (sig_idx = 0U; sig_idx < repeats; sig_idx++) {
            uint8_t derived_msg[32];
            const uint8_t *msg_ptr;
            size_t msg_len;
            uint8_t sid[SIEVE_SID_BYTES];
            uint8_t mu[MLDSA_CRHBYTES];
            uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

            uint64_t r1_bytes_sig = 0ULL;
            uint64_t r23_bytes_sig = 0ULL;
            uint64_t r4_bytes_sig = 0ULL;
            uint64_t wire_bytes_sig = 0ULL;
            uint32_t batches_used = 0U;
            int winning_attempt = -1;
            int verified = 0;
            int got_sig = 0;
            uint64_t q2_t0_real = 0ULL;
            uint64_t q2_t1_real = 0ULL;
            uint64_t q2_prev_end_real = 0ULL;
            uint64_t q2_dealer_pause_ns = 0ULL;
            phase_metrics_t sign_acc;

            net_set_io_timeout_ms(&net, setup_timeout_ms);
            if (net_barrier(&net, barrier_seq++) != 0) {
                report_round_failure(&net, id_ul, "Q2 request barrier");
                goto cleanup;
            }
            if (sig_idx == 0U) {
                net_reset_counters(&net);
            }

            if (custom_msg != NULL && repeats == 1U) {
                msg_ptr = custom_msg;
                msg_len = custom_msg_len;
            } else {
                derive_session_msg(derived_msg, (uint64_t)sig_idx);
                msg_ptr = derived_msg;
                msg_len = sizeof(derived_msg);
            }

            derive_session_sid(sid, sid_base, (uint64_t)sig_idx);
            if (sieve_compute_mu(mu, key->tr, msg_ptr, msg_len, NULL,
                                 0U) != 0) {
                goto cleanup;
            }

            memset(&sign_acc, 0, sizeof(sign_acc));

            while (!got_sig) {
                const uint8_t *rx_ptrs[NET_MAX_PEERS];
                size_t rx_lens[NET_MAX_PEERS];
                const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
                size_t att_lens[SHAMIR_MAX_PARTIES];
                net_round_tag_t tag;
                net_round_stats_t r1_st, r2_st, r3_st, r4_st;
                phase_metrics_t b_snap;
                size_t r1_batch_len = (size_t)K * Q2_R1_MSG_BYTES;
                size_t r2_batch_len = (size_t)K * Q2_R2_MSG_BYTES;
                size_t r3_batch_len = (size_t)K * Q2_R3_MSG_BYTES;
                size_t r4_batch_len = (size_t)K * Q2_R4_MSG_BYTES;

                /*
                 * The dealer computes while the others wait, so the
                 * distribution runs under the setup deadline; the
                 * per-round deadline applies from Round 1 on.
                 */
                net_set_io_timeout_ms(&net, setup_timeout_ms);
                if (run_one_q2_dealer_batch(&net, key, q2_dealer,
                                            q2_all_bundles, q2_wire_blob,
                                            q2_bundles, (size_t)K,
                                            &q2_dseq, &barrier_seq) != 0) {
                    report_round_failure(&net, id_ul,
                                         "Q2 dealer replenish");
                    goto cleanup;
                }

                snap_begin(&b_snap, &net);
                {
                    uint64_t b_start_real = party_real_ns();
                    if (batches_used == 0U) {
                        q2_t0_real = b_start_real;
                    } else if (b_start_real > q2_prev_end_real) {
                        q2_dealer_pause_ns +=
                            b_start_real - q2_prev_end_real;
                    }
                }
                net_set_io_timeout_ms(&net, round_timeout_ms);

                if (journal_open &&
                    sieve_journal_reserve(&journal, base_pid,
                                          (uint64_t)K) != 0) {
                    fprintf(
                        stderr,
                        "sieve_party[%lu]: Q2 journal reserve failed\n",
                        id_ul);
                    goto cleanup;
                }
                if (crash_after_reserve) {
                    _exit(91);
                }

                /* Round 1: tag + [[G]] opening and discrete-log w1 decode.
                 */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2_online_round1_send(
                            &q2_states[k_idx], key, &q2_bundles[k_idx],
                            sid, base_pid + (uint64_t)k_idx, mu,
                            tx_r1 + k_idx * Q2_R1_MSG_BYTES) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2 R1 send abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }
                tag.session_id = (uint64_t)sig_idx;
                tag.attempt_id = (uint32_t)base_pid;
                tag.round_id = ROUND_TAG_R1;
                if (net_round_broadcast(&net, &tag, NULL, tx_r1,
                                        r1_batch_len, NULL, rx_ptrs,
                                        rx_lens, &r1_st) != 0) {
                    report_round_failure(&net, id_ul, "Q2 R1");
                    goto cleanup;
                }
                for (i = 0U; i < key->n; i++) {
                    if (rx_lens[i] != r1_batch_len) {
                        goto cleanup;
                    }
                }
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    for (i = 0U; i < key->n; i++) {
                        att_ptrs[i] = rx_ptrs[i] + k_idx * Q2_R1_MSG_BYTES;
                        att_lens[i] = Q2_R1_MSG_BYTES;
                    }
                    if (q2_online_round1_recv(&q2_states[k_idx], key,
                                              q2_ext, &q2_bundles[k_idx],
                                              att_ptrs, att_lens) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2 R1 recv abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }

                /* Round 2: open D masked GTEC inputs per attempt. */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2_online_round2_send(
                            &q2_states[k_idx],
                            tx_r2 + k_idx * Q2_R2_MSG_BYTES) != 0) {
                        goto cleanup;
                    }
                }
                tag.round_id = ROUND_TAG_R2;
                if (net_round_broadcast(&net, &tag, NULL, tx_r2,
                                        r2_batch_len, NULL, rx_ptrs,
                                        rx_lens, &r2_st) != 0) {
                    report_round_failure(&net, id_ul, "Q2 R2");
                    goto cleanup;
                }
                for (i = 0U; i < key->n; i++) {
                    if (rx_lens[i] != r2_batch_len) {
                        goto cleanup;
                    }
                }
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    for (i = 0U; i < key->n; i++) {
                        att_ptrs[i] = rx_ptrs[i] + k_idx * Q2_R2_MSG_BYTES;
                        att_lens[i] = Q2_R2_MSG_BYTES;
                    }
                    if (q2_online_round2_recv(&q2_states[k_idx], key,
                                              &q2_bundles[k_idx], att_ptrs,
                                              att_lens) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2 R2 recv abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }

                /* Round 3: open 2*D masked LTBits scores per attempt. */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2_online_round3_send(
                            &q2_states[k_idx],
                            tx_r3 + k_idx * Q2_R3_MSG_BYTES) != 0) {
                        goto cleanup;
                    }
                }
                tag.round_id = ROUND_TAG_R3;
                if (net_round_broadcast(&net, &tag, NULL, tx_r3,
                                        r3_batch_len, NULL, rx_ptrs,
                                        rx_lens, &r3_st) != 0) {
                    report_round_failure(&net, id_ul, "Q2 R3");
                    goto cleanup;
                }
                for (i = 0U; i < key->n; i++) {
                    if (rx_lens[i] != r3_batch_len) {
                        goto cleanup;
                    }
                }
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    for (i = 0U; i < key->n; i++) {
                        att_ptrs[i] = rx_ptrs[i] + k_idx * Q2_R3_MSG_BYTES;
                        att_lens[i] = Q2_R3_MSG_BYTES;
                    }
                    if (q2_online_round3_recv(&q2_states[k_idx], key,
                                              &q2_bundles[k_idx], att_ptrs,
                                              att_lens) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2 R3 recv abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }

                /* Round 4: conditional release z + sigma*rho + 0_{2t}. */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2_online_round4_send(
                            &q2_states[k_idx],
                            tx_r4 + k_idx * Q2_R4_MSG_BYTES) != 0) {
                        goto cleanup;
                    }
                }
                tag.round_id = ROUND_TAG_R4;
                if (!leader_only_r3) {
                    if (net_round_broadcast(&net, &tag, NULL, tx_r4,
                                            r4_batch_len, NULL, rx_ptrs,
                                            rx_lens, &r4_st) != 0) {
                        report_round_failure(&net, id_ul, "Q2 R4");
                        goto cleanup;
                    }
                    for (i = 0U; i < key->n; i++) {
                        if (rx_lens[i] != r4_batch_len) {
                            goto cleanup;
                        }
                    }
                    for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                        int r4_rc;
                        for (i = 0U; i < key->n; i++) {
                            att_ptrs[i] =
                                rx_ptrs[i] + k_idx * Q2_R4_MSG_BYTES;
                            att_lens[i] = Q2_R4_MSG_BYTES;
                        }
                        r4_rc = q2_online_round4_recv(&q2_states[k_idx],
                                                      key, att_ptrs,
                                                      att_lens, sig_buf);
                        if (r4_rc == SIEVE_SIGN_ABORT) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: Q2 R4 recv abort\n",
                                    id_ul);
                            goto cleanup;
                        }
                        if (r4_rc == SIEVE_SIGN_ACCEPT) {
                            got_sig = 1;
                            winning_attempt = (int)k_idx;
                            break;
                        }
                    }
                    if (got_sig) {
                        if (mld_sign_verify(sig_buf, msg_ptr, msg_len,
                                            NULL, 0U, verify_pk,
                                            NULL) != 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: Q2 mld_sign_verify "
                                    "failed\n",
                                    id_ul);
                            goto cleanup;
                        }
                        verified = 1;
                    }
                } else {
                    uint8_t zero_mask[NET_MAX_PEERS];
                    uint8_t leader_mask[NET_MAX_PEERS];
                    uint8_t nonleader_mask[NET_MAX_PEERS];
                    net_round_tag_t sync_tag;

                    memset(zero_mask, 0, sizeof(zero_mask));
                    memset(leader_mask, 0, sizeof(leader_mask));
                    memset(nonleader_mask, 0, sizeof(nonleader_mask));
                    leader_mask[leader_idx] = 1U;
                    for (i = 0U; i < key->n; i++) {
                        if (i != leader_idx) {
                            nonleader_mask[i] = 1U;
                        }
                    }

                    if (net.self_idx == leader_idx) {
                        uint8_t all_mask[NET_MAX_PEERS];
                        uint8_t status_byte = 0U;
                        for (i = 0U; i < key->n; i++) {
                            all_mask[i] = 1U;
                        }
                        if (net_round_broadcast(
                                &net, &tag, zero_mask, tx_r4, r4_batch_len,
                                all_mask, rx_ptrs, rx_lens, &r4_st) != 0) {
                            report_round_failure(&net, id_ul,
                                                 "Q2 R4 (leader)");
                            goto cleanup;
                        }
                        for (i = 0U; i < key->n; i++) {
                            if (rx_lens[i] != r4_batch_len) {
                                goto cleanup;
                            }
                        }
                        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                            int r4_rc;
                            for (i = 0U; i < key->n; i++) {
                                att_ptrs[i] =
                                    rx_ptrs[i] + k_idx * Q2_R4_MSG_BYTES;
                                att_lens[i] = Q2_R4_MSG_BYTES;
                            }
                            r4_rc = q2_online_round4_recv(
                                &q2_states[k_idx], key, att_ptrs, att_lens,
                                sig_buf);
                            if (r4_rc == SIEVE_SIGN_ABORT) {
                                status_byte = 0xFFU;
                                got_sig = -1;
                                break;
                            }
                            if (r4_rc == SIEVE_SIGN_ACCEPT) {
                                got_sig = 1;
                                winning_attempt = (int)k_idx;
                                status_byte = 1U;
                                break;
                            }
                        }
                        if (got_sig == 1) {
                            if (mld_sign_verify(sig_buf, msg_ptr, msg_len,
                                                NULL, 0U, verify_pk,
                                                NULL) != 0) {
                                goto cleanup;
                            }
                            verified = 1;
                        }
                        sync_tag = tag;
                        sync_tag.round_id = ROUND_TAG_LEADER_SYNC;
                        if (net_round_broadcast(
                                &net, &sync_tag, nonleader_mask,
                                &status_byte, 1U, zero_mask, NULL, NULL,
                                NULL) != 0 ||
                            got_sig < 0) {
                            goto cleanup;
                        }
                    } else {
                        const uint8_t *sync_ptrs[NET_MAX_PEERS];
                        size_t sync_lens[NET_MAX_PEERS];
                        if (net_round_broadcast(&net, &tag, leader_mask,
                                                tx_r4, r4_batch_len,
                                                zero_mask, NULL, NULL,
                                                &r4_st) != 0) {
                            report_round_failure(&net, id_ul,
                                                 "Q2 R4 (to leader)");
                            goto cleanup;
                        }
                        sync_tag = tag;
                        sync_tag.round_id = ROUND_TAG_LEADER_SYNC;
                        if (net_round_broadcast(&net, &sync_tag, zero_mask,
                                                NULL, 0U, leader_mask,
                                                sync_ptrs, sync_lens,
                                                NULL) != 0 ||
                            sync_lens[leader_idx] != 1U ||
                            sieve_sched_status_decode(
                                sync_ptrs[leader_idx][0]) ==
                                SIEVE_SCHED_ST_ABORT) {
                            goto cleanup;
                        }
                        if (sync_ptrs[leader_idx][0] == 1U) {
                            got_sig = 1;
                            verified = 1;
                        }
                    }
                }

                snap_accum(&sign_acc, &b_snap, &net);
                q2_prev_end_real = party_real_ns();
                q2_t1_real = (q2_prev_end_real >= q2_dealer_pause_ns)
                                 ? (q2_prev_end_real - q2_dealer_pause_ns)
                                 : q2_prev_end_real;

                r1_bytes_sig += r1_st.payload_bytes_sent;
                r23_bytes_sig +=
                    r2_st.payload_bytes_sent + r3_st.payload_bytes_sent;
                r4_bytes_sig += r4_st.payload_bytes_sent;
                wire_bytes_sig +=
                    r1_st.wire_bytes_sent + r2_st.wire_bytes_sent +
                    r3_st.wire_bytes_sent + r4_st.wire_bytes_sent;
                base_pid += (uint64_t)K;
                batches_used++;
            }

            if (sig_out_path != NULL &&
                (!leader_only_r3 || net.self_idx == leader_idx)) {
                FILE *sfp =
                    fopen(sig_out_path, (sig_idx == 0U) ? "wb" : "ab");
                if (sfp == NULL ||
                    bio_write_exact(sfp, sig_buf, MLDSA_CRYPTO_BYTES) !=
                        0) {
                    if (sfp != NULL) {
                        fclose(sfp);
                    }
                    goto cleanup;
                }
                fclose(sfp);
            }

            {
                double lat_ms = (double)sign_acc.wall_ns / 1e6;
                double cpu_ms = (double)sign_acc.cpu_ns / 1e6;
                uint64_t tot_bytes =
                    r1_bytes_sig + r23_bytes_sig + r4_bytes_sig;
                size_t rounds_per_batch = leader_only_r3 ? 5U : 4U;

                if (log_fp != NULL) {
                    fprintf(
                        log_fp,
                        "%d,%zu,%zu,%lu,%d,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%d,%.3f,%.3f,%" PRIu64
                        ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                        ",%d,balanced,legacy,%" PRIu64 ",%" PRId64
                        ",%.3f,0,0,sig,,,,,,,,\n",
                        MLD_CONFIG_PARAMETER_SET, key->n, key->t, id_ul,
                        leader_only_r3, effective_delay_ms, sig_idx, K,
                        batches_used, winning_attempt, lat_ms, cpu_ms,
                        r1_bytes_sig, r23_bytes_sig, r4_bytes_sig,
                        tot_bytes, wire_bytes_sig, verified,
                        (uint64_t)batches_used * (uint64_t)K,
                        (winning_attempt < 0)
                            ? (int64_t)-1
                            : (int64_t)(batches_used - 1U) * (int64_t)K +
                                  (int64_t)winning_attempt,
                        lat_ms);
                    fflush(log_fp);
                }

                eval_sched.has_real_ts = 1;
                eval_sched.req_t0_real_ns = q2_t0_real;
                eval_sched.req_t1_real_ns = q2_t1_real;
                write_eval_row(eval_fp, key->n, key->t, id_ul, K,
                               effective_delay_ms, "sign", sig_idx,
                               &sign_acc, net.self_idx,
                               (size_t)batches_used * rounds_per_batch,
                               (size_t)batches_used, verified);
                eval_sched.has_real_ts = 0;

                if (!quiet &&
                    id_ul == (unsigned long)cfg.peers[0].party_id) {
                    printf("  [Q2 ML-DSA-%d n=%zu party=%lu sig=%" PRIu32
                           "] batches=%" PRIu32
                           " win=%d lat=%.3f ms "
                           "cpu=%.3f ms bytes(R1/R2+R3/R4/tot)=%" PRIu64
                           "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
                           " verified=%d\n",
                           MLD_CONFIG_PARAMETER_SET, key->n, id_ul,
                           sig_idx, batches_used, winning_attempt, lat_ms,
                           cpu_ms, r1_bytes_sig, r23_bytes_sig,
                           r4_bytes_sig, tot_bytes, verified);
                }
            }
        }

        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    /* -------------------------------------------------------------------
     */
    /* Quorus 2.0 3-Round Virtual-Lookup Variant (Appendix J, Protocol 28)
     */
    /* -------------------------------------------------------------------
     */
    if (proto == PARTY_PROTO_QUORUS2LUT) {
        uint8_t q2lut_dseed[32];
        uint64_t q2lut_dseq = 0ULL;
        uint32_t sig_idx;

        q2_ext = (q2_key_ext_t *)sieve_alloc_aligned(sizeof(*q2_ext));
        q2lut_states = (q2lut_online_state_t *)sieve_alloc_aligned(
            (size_t)K * sizeof(*q2lut_states));
        q2lut_bundles = (q2lut_attempt_bundle_t *)calloc(
            (size_t)K, sizeof(*q2lut_bundles));
        tx_r1 = (uint8_t *)malloc((size_t)K * Q2LUT_R1_MSG_BYTES);
        tx_r2 = (uint8_t *)malloc((size_t)K * Q2LUT_R2_MSG_BYTES);
        tx_r3 = (uint8_t *)malloc((size_t)K * Q2LUT_R3_MSG_BYTES);
        if (q2_ext == NULL || q2lut_states == NULL ||
            q2lut_bundles == NULL || tx_r1 == NULL || tx_r2 == NULL ||
            tx_r3 == NULL) {
            fprintf(stderr, "sieve_party[%lu]: q2lut allocation failed\n",
                    id_ul);
            goto cleanup;
        }
        q2_key_ext_init(q2_ext, key);
        memset(q2lut_states, 0, (size_t)K * sizeof(*q2lut_states));
        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
            if (q2lut_online_state_init(&q2lut_states[k_idx], key->n) !=
                0) {
                goto cleanup;
            }
        }

        if (net.self_idx == 0U) {
            if (have_seed) {
                derive_seeded_bytes(q2lut_dseed, sizeof(q2lut_dseed),
                                    seed_val, 0ULL, 0U, 0x52U);
            } else if (fill_os_random(q2lut_dseed, sizeof(q2lut_dseed)) !=
                       0) {
                fprintf(stderr, "sieve_party[%lu]: OS RNG failed\n",
                        id_ul);
                goto cleanup;
            }
            q2lut_dealer = (q2lut_dealer_t *)sieve_alloc_aligned(
                sizeof(*q2lut_dealer));
            q2lut_all_bundles = (q2lut_attempt_bundle_t *)calloc(
                key->n, sizeof(*q2lut_all_bundles));
            q2lut_wire_blob =
                (uint8_t *)malloc((key->n > 1U ? (key->n - 1U) : 1U) *
                                  Q2LUT_BUNDLE_WIRE_BYTES);
            if (q2lut_dealer == NULL || q2lut_all_bundles == NULL ||
                q2lut_wire_blob == NULL ||
                q2lut_dealer_init(q2lut_dealer, key->parties, key->n,
                                  key->t, key->point_mode, key->pk,
                                  q2lut_dseed) != 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: q2lut_dealer_init failed\n",
                        id_ul);
                goto cleanup;
            }
        }

        if (journal_open) {
            base_pid = journal.next_id;
        }

        for (sig_idx = 0U; sig_idx < repeats; sig_idx++) {
            uint8_t derived_msg[32];
            const uint8_t *msg_ptr;
            size_t msg_len;
            uint8_t sid[SIEVE_SID_BYTES];
            uint8_t mu[MLDSA_CRHBYTES];
            uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

            uint64_t r1_bytes_sig = 0ULL;
            uint64_t r2_bytes_sig = 0ULL;
            uint64_t r3_bytes_sig = 0ULL;
            uint64_t wire_bytes_sig = 0ULL;
            uint32_t batches_used = 0U;
            int winning_attempt = -1;
            int verified = 0;
            int got_sig = 0;
            uint64_t lut_t0_real = 0ULL;
            uint64_t lut_t1_real = 0ULL;
            uint64_t lut_prev_end_real = 0ULL;
            uint64_t lut_dealer_pause_ns = 0ULL;
            phase_metrics_t sign_acc;

            net_set_io_timeout_ms(&net, setup_timeout_ms);
            if (net_barrier(&net, barrier_seq++) != 0) {
                report_round_failure(&net, id_ul, "Q2LUT request barrier");
                goto cleanup;
            }
            if (sig_idx == 0U) {
                net_reset_counters(&net);
            }

            if (custom_msg != NULL && repeats == 1U) {
                msg_ptr = custom_msg;
                msg_len = custom_msg_len;
            } else {
                derive_session_msg(derived_msg, (uint64_t)sig_idx);
                msg_ptr = derived_msg;
                msg_len = sizeof(derived_msg);
            }

            derive_session_sid(sid, sid_base, (uint64_t)sig_idx);
            if (sieve_compute_mu(mu, key->tr, msg_ptr, msg_len, NULL,
                                 0U) != 0) {
                goto cleanup;
            }

            memset(&sign_acc, 0, sizeof(sign_acc));

            while (!got_sig) {
                const uint8_t *rx_ptrs[NET_MAX_PEERS];
                size_t rx_lens[NET_MAX_PEERS];
                const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
                size_t att_lens[SHAMIR_MAX_PARTIES];
                net_round_tag_t tag;
                net_round_stats_t r1_st, r2_st, r3_st;
                phase_metrics_t b_snap;
                size_t r1_batch_len = (size_t)K * Q2LUT_R1_MSG_BYTES;
                size_t r2_batch_len = (size_t)K * Q2LUT_R2_MSG_BYTES;
                size_t r3_batch_len = (size_t)K * Q2LUT_R3_MSG_BYTES;

                net_set_io_timeout_ms(&net, setup_timeout_ms);
                if (run_one_q2lut_dealer_batch(
                        &net, key, q2lut_dealer, q2lut_all_bundles,
                        q2lut_wire_blob, q2lut_bundles, (size_t)K,
                        &q2lut_dseq, &barrier_seq) != 0) {
                    report_round_failure(&net, id_ul,
                                         "Q2LUT dealer replenish");
                    goto cleanup;
                }

                snap_begin(&b_snap, &net);
                {
                    uint64_t b_start_real = party_real_ns();
                    if (batches_used == 0U) {
                        lut_t0_real = b_start_real;
                    } else if (b_start_real > lut_prev_end_real) {
                        lut_dealer_pause_ns +=
                            b_start_real - lut_prev_end_real;
                    }
                }
                net_set_io_timeout_ms(&net, round_timeout_ms);

                if (journal_open &&
                    sieve_journal_reserve(&journal, base_pid,
                                          (uint64_t)K) != 0) {
                    fprintf(stderr,
                            "sieve_party[%lu]: Q2LUT journal reserve "
                            "failed\n",
                            id_ul);
                    goto cleanup;
                }
                if (crash_after_reserve) {
                    _exit(91);
                }

                /* Round 1: tag + [[G]] opening and discrete-log w1 decode.
                 */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2lut_online_round1_send(
                            &q2lut_states[k_idx], key,
                            &q2lut_bundles[k_idx], sid,
                            base_pid + (uint64_t)k_idx, mu,
                            tx_r1 + k_idx * Q2LUT_R1_MSG_BYTES) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2LUT R1 send abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }
                tag.session_id = (uint64_t)sig_idx;
                tag.attempt_id = (uint32_t)base_pid;
                tag.round_id = ROUND_TAG_R1;
                if (net_round_broadcast(&net, &tag, NULL, tx_r1,
                                        r1_batch_len, NULL, rx_ptrs,
                                        rx_lens, &r1_st) != 0) {
                    report_round_failure(&net, id_ul, "Q2LUT R1");
                    goto cleanup;
                }
                for (i = 0U; i < key->n; i++) {
                    if (rx_lens[i] != r1_batch_len) {
                        goto cleanup;
                    }
                }
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    for (i = 0U; i < key->n; i++) {
                        att_ptrs[i] =
                            rx_ptrs[i] + k_idx * Q2LUT_R1_MSG_BYTES;
                        att_lens[i] = Q2LUT_R1_MSG_BYTES;
                    }
                    if (q2lut_online_round1_recv(
                            &q2lut_states[k_idx], key, q2_ext,
                            &q2lut_bundles[k_idx], att_ptrs,
                            att_lens) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2LUT R1 recv abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }

                /* Round 2: open D masked lookup indices J_1, ..., J_D. */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2lut_online_round2_send(
                            &q2lut_states[k_idx],
                            tx_r2 + k_idx * Q2LUT_R2_MSG_BYTES) != 0) {
                        goto cleanup;
                    }
                }
                tag.round_id = ROUND_TAG_R2;
                if (net_round_broadcast(&net, &tag, NULL, tx_r2,
                                        r2_batch_len, NULL, rx_ptrs,
                                        rx_lens, &r2_st) != 0) {
                    report_round_failure(&net, id_ul, "Q2LUT R2");
                    goto cleanup;
                }
                for (i = 0U; i < key->n; i++) {
                    if (rx_lens[i] != r2_batch_len) {
                        goto cleanup;
                    }
                }
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    for (i = 0U; i < key->n; i++) {
                        att_ptrs[i] =
                            rx_ptrs[i] + k_idx * Q2LUT_R2_MSG_BYTES;
                        att_lens[i] = Q2LUT_R2_MSG_BYTES;
                    }
                    if (q2lut_online_round2_recv(&q2lut_states[k_idx], key,
                                                 &q2lut_bundles[k_idx],
                                                 att_ptrs,
                                                 att_lens) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: Q2LUT R2 recv abort\n",
                                id_ul);
                        goto cleanup;
                    }
                }

                /* Round 3: conditional release z + sigma*rho + 0_{2t}. */
                for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                    if (q2lut_online_round3_send(
                            &q2lut_states[k_idx],
                            tx_r3 + k_idx * Q2LUT_R3_MSG_BYTES) != 0) {
                        goto cleanup;
                    }
                }
                tag.round_id = ROUND_TAG_R3;
                if (!leader_only_r3) {
                    if (net_round_broadcast(&net, &tag, NULL, tx_r3,
                                            r3_batch_len, NULL, rx_ptrs,
                                            rx_lens, &r3_st) != 0) {
                        report_round_failure(&net, id_ul, "Q2LUT R3");
                        goto cleanup;
                    }
                    for (i = 0U; i < key->n; i++) {
                        if (rx_lens[i] != r3_batch_len) {
                            goto cleanup;
                        }
                    }
                    for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                        int r3_rc;
                        for (i = 0U; i < key->n; i++) {
                            att_ptrs[i] =
                                rx_ptrs[i] + k_idx * Q2LUT_R3_MSG_BYTES;
                            att_lens[i] = Q2LUT_R3_MSG_BYTES;
                        }
                        r3_rc = q2lut_online_round3_recv(
                            &q2lut_states[k_idx], key, att_ptrs, att_lens,
                            sig_buf);
                        if (r3_rc == SIEVE_SIGN_ABORT) {
                            fprintf(
                                stderr,
                                "sieve_party[%lu]: Q2LUT R3 recv abort\n",
                                id_ul);
                            goto cleanup;
                        }
                        if (r3_rc == SIEVE_SIGN_ACCEPT) {
                            got_sig = 1;
                            winning_attempt = (int)k_idx;
                            break;
                        }
                    }
                    if (got_sig) {
                        if (mld_sign_verify(sig_buf, msg_ptr, msg_len,
                                            NULL, 0U, verify_pk,
                                            NULL) != 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: Q2LUT "
                                    "mld_sign_verify failed\n",
                                    id_ul);
                            goto cleanup;
                        }
                        verified = 1;
                    }
                } else {
                    uint8_t zero_mask[NET_MAX_PEERS];
                    uint8_t leader_mask[NET_MAX_PEERS];
                    uint8_t nonleader_mask[NET_MAX_PEERS];
                    net_round_tag_t sync_tag;

                    memset(zero_mask, 0, sizeof(zero_mask));
                    memset(leader_mask, 0, sizeof(leader_mask));
                    memset(nonleader_mask, 0, sizeof(nonleader_mask));
                    leader_mask[leader_idx] = 1U;
                    for (i = 0U; i < key->n; i++) {
                        if (i != leader_idx) {
                            nonleader_mask[i] = 1U;
                        }
                    }

                    if (net.self_idx == leader_idx) {
                        uint8_t all_mask[NET_MAX_PEERS];
                        uint8_t status_byte = 0U;
                        for (i = 0U; i < key->n; i++) {
                            all_mask[i] = 1U;
                        }
                        if (net_round_broadcast(
                                &net, &tag, zero_mask, tx_r3, r3_batch_len,
                                all_mask, rx_ptrs, rx_lens, &r3_st) != 0) {
                            report_round_failure(&net, id_ul,
                                                 "Q2LUT R3 (leader)");
                            goto cleanup;
                        }
                        for (i = 0U; i < key->n; i++) {
                            if (rx_lens[i] != r3_batch_len) {
                                goto cleanup;
                            }
                        }
                        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
                            int r3_rc;
                            for (i = 0U; i < key->n; i++) {
                                att_ptrs[i] = rx_ptrs[i] +
                                              k_idx * Q2LUT_R3_MSG_BYTES;
                                att_lens[i] = Q2LUT_R3_MSG_BYTES;
                            }
                            r3_rc = q2lut_online_round3_recv(
                                &q2lut_states[k_idx], key, att_ptrs,
                                att_lens, sig_buf);
                            if (r3_rc == SIEVE_SIGN_ABORT) {
                                status_byte = 0xFFU;
                                got_sig = -1;
                                break;
                            }
                            if (r3_rc == SIEVE_SIGN_ACCEPT) {
                                got_sig = 1;
                                winning_attempt = (int)k_idx;
                                status_byte = 1U;
                                break;
                            }
                        }
                        if (got_sig == 1) {
                            if (mld_sign_verify(sig_buf, msg_ptr, msg_len,
                                                NULL, 0U, verify_pk,
                                                NULL) != 0) {
                                goto cleanup;
                            }
                            verified = 1;
                        }
                        sync_tag = tag;
                        sync_tag.round_id = ROUND_TAG_LEADER_SYNC;
                        if (net_round_broadcast(
                                &net, &sync_tag, nonleader_mask,
                                &status_byte, 1U, zero_mask, NULL, NULL,
                                NULL) != 0 ||
                            got_sig < 0) {
                            goto cleanup;
                        }
                    } else {
                        const uint8_t *sync_ptrs[NET_MAX_PEERS];
                        size_t sync_lens[NET_MAX_PEERS];
                        if (net_round_broadcast(&net, &tag, leader_mask,
                                                tx_r3, r3_batch_len,
                                                zero_mask, NULL, NULL,
                                                &r3_st) != 0) {
                            report_round_failure(&net, id_ul,
                                                 "Q2LUT R3 (to leader)");
                            goto cleanup;
                        }
                        sync_tag = tag;
                        sync_tag.round_id = ROUND_TAG_LEADER_SYNC;
                        if (net_round_broadcast(&net, &sync_tag, zero_mask,
                                                NULL, 0U, leader_mask,
                                                sync_ptrs, sync_lens,
                                                NULL) != 0 ||
                            sync_lens[leader_idx] != 1U ||
                            sieve_sched_status_decode(
                                sync_ptrs[leader_idx][0]) ==
                                SIEVE_SCHED_ST_ABORT) {
                            goto cleanup;
                        }
                        if (sync_ptrs[leader_idx][0] == 1U) {
                            got_sig = 1;
                            verified = 1;
                        }
                    }
                }

                snap_accum(&sign_acc, &b_snap, &net);
                lut_prev_end_real = party_real_ns();
                lut_t1_real =
                    (lut_prev_end_real >= lut_dealer_pause_ns)
                        ? (lut_prev_end_real - lut_dealer_pause_ns)
                        : lut_prev_end_real;

                r1_bytes_sig += r1_st.payload_bytes_sent;
                r2_bytes_sig += r2_st.payload_bytes_sent;
                r3_bytes_sig += r3_st.payload_bytes_sent;
                wire_bytes_sig += r1_st.wire_bytes_sent +
                                  r2_st.wire_bytes_sent +
                                  r3_st.wire_bytes_sent;
                base_pid += (uint64_t)K;
                batches_used++;
            }

            if (sig_out_path != NULL &&
                (!leader_only_r3 || net.self_idx == leader_idx)) {
                FILE *sfp =
                    fopen(sig_out_path, (sig_idx == 0U) ? "wb" : "ab");
                if (sfp == NULL ||
                    bio_write_exact(sfp, sig_buf, MLDSA_CRYPTO_BYTES) !=
                        0) {
                    if (sfp != NULL) {
                        fclose(sfp);
                    }
                    goto cleanup;
                }
                fclose(sfp);
            }

            {
                double lat_ms = (double)sign_acc.wall_ns / 1e6;
                double cpu_ms = (double)sign_acc.cpu_ns / 1e6;
                uint64_t tot_bytes =
                    r1_bytes_sig + r2_bytes_sig + r3_bytes_sig;
                size_t rounds_per_batch = leader_only_r3 ? 4U : 3U;

                if (log_fp != NULL) {
                    fprintf(
                        log_fp,
                        "%d,%zu,%zu,%lu,%d,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%d,%.3f,%.3f,%" PRIu64
                        ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                        ",%d,balanced,legacy,%" PRIu64 ",%" PRId64
                        ",%.3f,0,0,sig,,,,,,,,\n",
                        MLD_CONFIG_PARAMETER_SET, key->n, key->t, id_ul,
                        leader_only_r3, effective_delay_ms, sig_idx, K,
                        batches_used, winning_attempt, lat_ms, cpu_ms,
                        r1_bytes_sig, r2_bytes_sig, r3_bytes_sig,
                        tot_bytes, wire_bytes_sig, verified,
                        (uint64_t)batches_used * (uint64_t)K,
                        (winning_attempt < 0)
                            ? (int64_t)-1
                            : (int64_t)(batches_used - 1U) * (int64_t)K +
                                  (int64_t)winning_attempt,
                        lat_ms);
                    fflush(log_fp);
                }

                eval_sched.has_real_ts = 1;
                eval_sched.req_t0_real_ns = lut_t0_real;
                eval_sched.req_t1_real_ns = lut_t1_real;
                write_eval_row(eval_fp, key->n, key->t, id_ul, K,
                               effective_delay_ms, "sign", sig_idx,
                               &sign_acc, net.self_idx,
                               (size_t)batches_used * rounds_per_batch,
                               (size_t)batches_used, verified);
                eval_sched.has_real_ts = 0;

                if (!quiet &&
                    id_ul == (unsigned long)cfg.peers[0].party_id) {
                    printf(
                        "  [Q2LUT ML-DSA-%d n=%zu party=%lu sig=%" PRIu32
                        "] batches=%" PRIu32
                        " win=%d lat=%.3f ms "
                        "cpu=%.3f ms bytes(R1/R2/R3/tot)=%" PRIu64
                        "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
                        " verified=%d\n",
                        MLD_CONFIG_PARAMETER_SET, key->n, id_ul, sig_idx,
                        batches_used, winning_attempt, lat_ms, cpu_ms,
                        r1_bytes_sig, r2_bytes_sig, r3_bytes_sig,
                        tot_bytes, verified);
                }
            }
        }

        if (net_barrier(&net, barrier_seq++) != 0) {
            goto cleanup;
        }
        exit_code = 0;
        goto cleanup;
    }

    states = (sieve_online_state_t *)sieve_alloc_aligned((size_t)Kmax *
                                                         sizeof(*states));
    /* Round-1 buffers hold either format; the shared header can exceed
     * the per-attempt format only for a single attempt. */
    tx_r1 = (uint8_t *)malloc((size_t)Kmax * SIEVE_R1_MSG_BYTES +
                              SIEVE_WAVE_HDR_BYTES);
    tx_r2 = (uint8_t *)malloc((size_t)Kmax * SIEVE_R2_MSG_BYTES);
    tx_r3 = (uint8_t *)malloc((size_t)Kmax * SIEVE_ROBUST_MAX_MSG_BYTES +
                              SIEVE_WAVE_HDR_BYTES);
    if (online_mode == SIEVE_MODE_ROBUST_B5) {
        robust_rx = malloc(
            key->n * (SIEVE_ROBUST_MAX_MSG_BYTES + SIEVE_B5_DIGEST_BYTES));
    }
    if (states == NULL || tx_r1 == NULL || tx_r2 == NULL ||
        tx_r3 == NULL ||
        (online_mode == SIEVE_MODE_ROBUST_B5 && robust_rx == NULL)) {
        fprintf(stderr, "sieve_party[%lu]: allocation failed\n", id_ul);
        goto cleanup;
    }
    memset(states, 0, (size_t)Kmax * sizeof(*states));
    for (k_idx = 0U; k_idx < (size_t)Kmax; k_idx++) {
        if (sieve_online_state_init(&states[k_idx], key->n) != 0) {
            goto cleanup;
        }
    }

    {
        size_t d_w1 = have_dw1 ? dw1_opt : default_d_w1;
        uint32_t sig_idx;
        uint32_t req_k;
        uint64_t sus_next_batch = 0ULL;
        uint64_t sus_ready_total = 0ULL;
        uint64_t sus_t_base = 0ULL;
        uint64_t sus_arr_ofs = 0ULL;
        uint64_t sus_rng = 0ULL;
        uint64_t pool_id_offset = ((mode == PARTY_MODE_PIPELINE ||
                                    online_mode != SIEVE_MODE_ABORT) &&
                                   journal_open)
                                      ? journal.next_id
                                      : 0ULL;

        if (sieve_presig_pool_init(&presig_pool, bundles, num_presigs,
                                   pool_id_offset,
                                   journal_open ? &journal : NULL) != 0) {
            fprintf(stderr, "sieve_party[%lu]: presig pool init failed\n",
                    id_ul);
            goto cleanup;
        }
        pool_inited = 1;

        /* Robust modes: a silent, disconnected or mislabelled peer is an
         * omission, not a fatal network error. */
        net_set_omit_faulty(&net, online_mode != SIEVE_MODE_ABORT);
        {
            /* Service context of the notices: the session's key record,
             * quorum and mode. The mesh connections belong to this
             * context for their whole lifetime. */
            static const uint8_t k_ctx[16] = "SIEVE-NOTICE-C01";
            uint8_t in[16U + SIEVE_SID_BYTES + MLDSA_TRBYTES + 8U +
                       SHAMIR_MAX_PARTIES];
            uint8_t ctx_id[32];
            size_t pos = 0U;
            net_slot_ops_t ops;
            memcpy(in + pos, k_ctx, 16U);
            pos += 16U;
            memcpy(in + pos, sid_base, SIEVE_SID_BYTES);
            pos += SIEVE_SID_BYTES;
            memcpy(in + pos, key->tr, MLDSA_TRBYTES);
            pos += MLDSA_TRBYTES;
            bio_store_le32(in + pos, (uint32_t)key->n);
            in[pos + 4U] = (uint8_t)key->t;
            in[pos + 5U] = (uint8_t)online_mode;
            in[pos + 6U] = (uint8_t)leader_only_r3;
            in[pos + 7U] = (uint8_t)MLD_CONFIG_PARAMETER_SET;
            pos += 8U;
            memcpy(in + pos, key->parties, key->n);
            pos += key->n;
            mld_shake256(ctx_id, sizeof(ctx_id), in, pos);
            memset(&ntc, 0, sizeof(ntc));
            ntc.net = &net;
            ntc.sched = &sched;
            ntc.att_rounds =
                (online_mode == SIEVE_MODE_ROBUST_B5) ? 5U : 3U;
            ntc.session = UINT64_MAX;
            ntc.barrier_seq = &barrier_seq;
            ntc.prep_seq = &prep_seq;
            ntc.max_frame = (size_t)Kmax * SIEVE_ROBUST_MAX_MSG_BYTES +
                            SIEVE_WAVE_HDR_BYTES;
            if (sieve_notice_reg_init(
                    &ntc.reg, key->n, ctx_id,
                    (sched.max_attempts > (uint64_t)UINT32_MAX)
                        ? UINT32_MAX
                        : (uint32_t)sched.max_attempts,
                    ntc_sched, &ntc) != 0) {
                fprintf(stderr,
                        "sieve_party[%lu]: notice registry allocation "
                        "failed\n",
                        id_ul);
                goto cleanup;
            }
            ntc_inited = 1;
            memset(&ops, 0, sizeof(ops));
            ops.on_notice = ntc_on_notice;
            ops.covered = ntc_covered;
            ops.keep = ntc_keep;
            ops.decided = ntc_decided;
            ops.arg = &ntc;
            net_set_slot_ops(&net, &ops);
            delta_ns = (uint64_t)round_timeout_ms * 1000000ULL;
            /* Round 1 also covers the start skew: parties start up to
             * skew_ns after T_0, so D(j) = T_0 + skew + j * Delta. */
            skew_ns = agreed_skew_ns(have_skew, skew_ms_opt, delta_ns);
            if (have_skew && skew_ns < SKEW_FLOOR_NS) {
                fprintf(
                    stderr,
                    "sieve_party[%lu]: warning: --start-skew-ms %lu is "
                    "below the %llu ms start-jitter floor; late starts "
                    "will be refused\n",
                    id_ul, skew_ms_opt,
                    (unsigned long long)(SKEW_FLOOR_NS / 1000000ULL));
            }
            if (agreed &&
                (sus.spool_dir != NULL || t0_period_ns == 0ULL)) {
                fprintf(stderr,
                        "sieve_party[%lu]: --t0-base needs --t0-period-ms "
                        "> 0 and no --spool\n",
                        id_ul);
                goto cleanup;
            }
            if (agreed && !test_period_unchecked) {
                const uint64_t p_min = agreed_min_period_ns(
                    &sched, online_mode, leader_only_r3, delta_ns,
                    skew_ns);
                if (p_min == 0ULL || t0_period_ns < p_min) {
                    fprintf(stderr,
                            "sieve_party[%lu]: --t0-period-ms must be at "
                            "least %llu ms (skew + (j_max + 1) rounds of "
                            "%u ms)\n",
                            id_ul,
                            (unsigned long long)((p_min + 999999ULL) /
                                                 1000000ULL),
                            (unsigned int)round_timeout_ms);
                    goto cleanup;
                }
            }
            if (test_corrupt_idx >= 0 || test_corrupt_all) {
                test_scratch = (uint8_t *)malloc(
                    (size_t)Kmax * SIEVE_ROBUST_MAX_MSG_BYTES +
                    SIEVE_WAVE_HDR_BYTES);
                if (test_scratch == NULL) {
                    goto cleanup;
                }
            }
        }
        if (journal_open) {
            base_pid = journal.next_id;
        }

        net_io_stats_reset();
        party_rusage_mark();
        if (sus.spool_dir != NULL) {
            /* Warm-up: wait until the workers have filled the pool, then
             * start the arrival clock at the same instant everywhere. */
            const uint64_t tw0 = net_now_ns();
            for (;;) {
                int got = spool_ingest(
                    sus.spool_dir, &sus_next_batch, &presig_pool, &bundles,
                    &num_presigs, &cap_presigs, &sus_ready_total);
                if (got < 0) {
                    fprintf(stderr,
                            "sieve_party[%lu]: spool read failed\n",
                            id_ul);
                    goto cleanup;
                }
                atomic_store(&gate->ingested_batches, sus_next_batch);
                atomic_store(&gate->level,
                             spool_level(&presig_pool, num_presigs));
                if (spool_level(&presig_pool, num_presigs) >=
                    sus.warmup_presigs) {
                    break;
                }
                if (net_now_ns() - tw0 > SPOOL_STALL_LIMIT_NS) {
                    fprintf(stderr,
                            "sieve_party[%lu]: warm-up timed out\n",
                            id_ul);
                    goto cleanup;
                }
                sleep_ns(SPOOL_POLL_NS);
            }
            if (net_barrier(&net, barrier_seq++) != 0) {
                goto cleanup;
            }
            sus_t_base = net_now_ns();
            sus_rng = sus.arrival_seed ^
                      ((uint64_t)(sus.lane + 1U) * 0xD1B54A32D192ED03ULL);
            if (sus.arrival_rate > 0.0) {
                sus_arr_ofs = arrival_gap_ns(&sus_rng, sus.arrival_rate);
            }
            if (sus_pool_fp != NULL) {
                fprintf(sus_pool_fp,
                        "%lu,%" PRIu32 ",%" PRIu64 ",start,%" PRIu64
                        ",%" PRIu64 ",%" PRIu64 "\n",
                        id_ul, sus.lane, sus_t_base,
                        spool_level(&presig_pool, num_presigs),
                        sus_next_batch, sus_ready_total);
            }
        }
        for (req_k = 0U;; req_k++) {
            uint64_t sus_arrival = 0ULL;
            uint64_t sus_start = 0ULL;
            uint64_t sus_stall_ns = 0ULL;

            if (sus.spool_dir != NULL && sus.arrival_rate > 0.0) {
                /* Open loop: every request arriving before the end of
                 * the window is served (the queue drains afterwards). */
                if ((double)sus_arr_ofs >= sus.duration_s * 1e9) {
                    break;
                }
            } else if (req_k >= repeats) {
                break;
            }
            sig_idx = req_k * sus.lanes + sus.lane;
            req_note = "";
            clock_step_ns = 0ULL;
            uint8_t derived_msg[32];
            const uint8_t *msg_ptr;
            size_t msg_len;
            uint8_t sid[SIEVE_SID_BYTES];
            uint8_t mu[MLDSA_CRHBYTES];
            uint8_t sig_buf[MLDSA_CRYPTO_BYTES];

            uint64_t r1_bytes_sig = 0ULL;
            uint64_t r2_bytes_sig = 0ULL;
            uint64_t r3_bytes_sig = 0ULL;
            uint64_t wire_bytes_sig = 0ULL;
            uint32_t batches_used = 0U;
            int winning_attempt = -1;
            int64_t winning_index = -1;
            uint64_t attempts_used = 0ULL;
            size_t wave_idx = 0U;
            uint8_t req_blame[SHAMIR_MAX_PARTIES];
            uint64_t req_t0;
            uint64_t req_t1;
            uint64_t req_t0_real_wall = 0ULL;
            uint64_t req_t1_real_wall = 0ULL;
            int verified = 0;
            int got_sig = 0;
            int req_res = 0;
            int prev_wave_dirty = 0;
            phase_metrics_t sign_acc;

            if (sus.spool_dir != NULL) {
                /* Open loop: idle (ingesting batches) until the request
                 * arrives; closed loop: it arrives now. */
                sus_arrival = (sus.arrival_rate > 0.0)
                                  ? sus_t_base + sus_arr_ofs
                                  : net_now_ns();
                for (;;) {
                    uint64_t now_w;
                    if (spool_ingest(sus.spool_dir, &sus_next_batch,
                                     &presig_pool, &bundles, &num_presigs,
                                     &cap_presigs, &sus_ready_total) < 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: spool read failed\n",
                                id_ul);
                        goto cleanup;
                    }
                    atomic_store(&gate->ingested_batches, sus_next_batch);
                    atomic_store(&gate->level,
                                 spool_level(&presig_pool, num_presigs));
                    now_w = net_now_ns();
                    if (now_w >= sus_arrival) {
                        break;
                    }
                    sleep_ns((sus_arrival - now_w < SPOOL_POLL_NS)
                                 ? sus_arrival - now_w
                                 : SPOOL_POLL_NS);
                }
            }
            if (agreed) {
                /*
                 * Agreed request input. The requester (here the harness,
                 * through --t0-base and --t0-period-ms) fixes the start
                 * time T_0 on CLOCK_REALTIME and the allocation, request k
                 * owning pool positions [k M, (k+1) M) for its attempt
                 * budget M. Every party derives both from its own input;
                 * nothing a peer sends can change them, and both are bound
                 * into the session id below, so a party with another view
                 * runs another request.
                 */
                uint64_t real_now, mono_now;
                alloc_start = (uint64_t)req_k * sched.max_attempts +
                              test_alloc_shift;
                while (req_k == 0U &&
                       (mode == PARTY_MODE_PIPELINE || replenish) &&
                       (uint64_t)num_presigs <
                           (uint64_t)repeats * sched.max_attempts) {
                    /* Preprocess the allocations of the whole schedule
                     * before T_0 of request 0: no preprocessing runs
                     * inside the schedule, so its periods and rounds never
                     * wait for it. Preprocessing is a setup step and, like
                     * key setup, not fault tolerant. */
                    phase_metrics_t prep_acc;
                    size_t p_rounds = 0U;
                    size_t p_ready = 0U;
                    const int mute_delay =
                        (mode == PARTY_MODE_SIGN && replenish);
                    net_set_io_timeout_ms(&net, setup_timeout_ms);
                    net_set_max_payload(&net, 0U);
                    if (net_barrier(&net, barrier_seq++) != 0) {
                        goto cleanup;
                    }
                    if (mute_delay) {
                        net_set_emulation_muted(&net, 1);
                    }
                    net_set_omit_faulty(&net, 0);
                    if (run_one_prep_batch(
                            &mpc_party, &adapter, &net, key, sid_base,
                            prep_seq, 0x10000000ULL, (size_t)B,
                            online_mode, d_w1, open_mode, &prep_vopts,
                            &bundles, &num_presigs, &cap_presigs,
                            &prep_acc, &p_rounds, &p_ready) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: on-demand prep "
                                "aborted\n",
                                id_ul);
                        goto cleanup;
                    }
                    sieve_presig_pool_update_storage(&presig_pool, bundles,
                                                     num_presigs);
                    if (net_barrier(&net, barrier_seq++) != 0) {
                        goto cleanup;
                    }
                    net_set_omit_faulty(&net,
                                        online_mode != SIEVE_MODE_ABORT);
                    if (mute_delay) {
                        net_set_emulation_muted(&net, 0);
                    }
                    if (mode == PARTY_MODE_PIPELINE) {
                        write_eval_row(eval_fp, key->n, key->t, id_ul, B,
                                       effective_delay_ms, "prep",
                                       (uint32_t)prep_seq, &prep_acc,
                                       net.self_idx, p_rounds, p_ready, 1);
                    }
                    prep_seq++;
                }
                net_set_max_payload(&net, ntc.max_frame);
                if (presig_pool.cursor < alloc_start &&
                    alloc_start <= (uint64_t)num_presigs) {
                    /* Burn the unused rest of earlier allocations before
                     * the start, outside the request's rounds. */
                    const size_t gap =
                        (size_t)(alloc_start - presig_pool.cursor);
                    size_t slot = 0U;
                    uint64_t fid = 0ULL;
                    size_t m;
                    if (sieve_presig_pool_reserve(&presig_pool, gap, &slot,
                                                  &fid) != 0) {
                        goto cleanup;
                    }
                    for (m = 0U; m < gap; m++) {
                        sieve_presig_bundle_wipe(&bundles[slot + m]);
                    }
                }
                if (t0_base_file != NULL && req_k == 0U) {
                    /* Readiness handshake: setup is complete here; the
                     * requester picks T_0 of request 0 only after every
                     * party reported ready. */
                    if (await_t0_base(
                            t0_base_file, id_ul,
                            (uint64_t)setup_timeout_ms * 1000000ULL,
                            &t0_base) != 0) {
                        fprintf(stderr,
                                "sieve_party[%lu]: no start time in %s\n",
                                id_ul, t0_base_file);
                        goto cleanup;
                    }
                }
                req_t0_real = t0_base + (uint64_t)req_k * t0_period_ns;
                if (t0_mono) {
                    /* T_0 is on CLOCK_MONOTONIC, shared by every party
                     * on this host: no conversion. */
                    chain_t0 = req_t0_real;
                } else {
                    /* T_0 on the local monotonic clock, for the
                     * deadlines, through the offset between the clocks
                     * sampled at the first request, so that one step of
                     * the real-time clock does not shift deadlines from
                     * request to request. A step is reported in the
                     * request's row. */
                    clock_pair(&real_now, &mono_now);
                    if (!have_clock_ofs) {
                        clock_ofs = real_now - mono_now;
                        have_clock_ofs = 1;
                    } else {
                        const uint64_t ofs = real_now - mono_now;
                        const uint64_t step = (ofs > clock_ofs)
                                                  ? ofs - clock_ofs
                                                  : clock_ofs - ofs;
                        if (step > skew_ns / 2U) {
                            clock_step_ns = step;
                            fprintf(stderr,
                                    "sieve_party[%lu]: warning: real-time "
                                    "clock moved %.3f ms against the "
                                    "monotonic clock since the first "
                                    "request\n",
                                    id_ul, (double)step / 1e6);
                        }
                    }
                    chain_t0 = req_t0_real - clock_ofs;
                }
                /* Mode A3 only (its Round 1 opens w1 before the tag
                 * round completes): admission must precede the earliest
                 * possible honest Round-1 send under the configured
                 * clock-error bound. */
                if (online_mode == SIEVE_MODE_ROBUST_A3 &&
                    (chain_t0 <= skew_ns ||
                     net_now_ns() >= chain_t0 - skew_ns)) {
                    fprintf(stderr,
                            "sieve_party[%lu]: request %" PRIu32
                            " refused: admission cutoff reached\n",
                            id_ul, sig_idx);
                    req_note = (req_k == 0U) ? "setup-late" : "late-start";
                    req_res = -1;
                }
                /* Wait for T_0, writing any queued bytes meanwhile. */
                net_idle_until(&net, chain_t0, spin_ns);
                if (test_start_delay_ms > 0UL && req_k == 0U) {
                    /* Test only: start beyond the skew bound. */
                    sleep_ns((uint64_t)test_start_delay_ms * 1000000ULL);
                }
                if (test_stop_reading && req_k == 0U) {
                    /* Test only: keep the connections open but read and
                     * send nothing until the schedule's end. */
                    const uint64_t t_end =
                        t0_base + (uint64_t)repeats * t0_period_ns;
                    const uint64_t t_now = agreed_clock_now(t0_mono);
                    if (t_end > t_now) {
                        sleep_ns(t_end - t_now);
                    }
                    exit_code = 0;
                    goto cleanup;
                }
                if (test_bad_frame != 0UL) {
                    /* Test only: frames no receiver may take for a slot:
                     * an unknown round id (dropped), or, from request 1
                     * on, a frame longer than any of the service (its
                     * header ends the stream at the receiver). */
                    net_round_tag_t bt;
                    uint8_t zm[NET_MAX_PEERS];
                    static uint8_t junk[64];
                    memset(zm, 0, sizeof(zm));
                    bt.session_id = (test_bad_frame == 3UL)
                                        ? SESSION_DOMAIN_PREP | 5ULL
                                        : (uint64_t)sig_idx;
                    bt.attempt_id = 0U;
                    bt.round_id = (test_bad_frame == 3UL) ? 1U : 77U;
                    (void)net_round_broadcast(&net, &bt, NULL, junk,
                                              sizeof(junk), zm, NULL, NULL,
                                              NULL);
                    if (test_bad_frame == 2UL && req_k == 1U) {
                        uint8_t *big =
                            (uint8_t *)calloc(ntc.max_frame + 1U, 1U);
                        if (big != NULL) {
                            bt.round_id = ROUND_TAG_R1;
                            (void)net_round_broadcast(
                                &net, &bt, NULL, big, ntc.max_frame + 1U,
                                zm, NULL, NULL, NULL);
                            free(big);
                        }
                    }
                }
                if (req_res != 0) {
                    /* The input was not admitted before the cutoff. */
                } else if (net_now_ns() > chain_t0 + skew_ns) {
                    fprintf(stderr,
                            "sieve_party[%lu]: request %" PRIu32
                            " refused: reached after its start time plus "
                            "the skew bound\n",
                            id_ul, sig_idx);
                    req_note = (req_k == 0U) ? "setup-late" : "late-start";
                    req_res = -1;
                } else {
                    const uint64_t alloc_span = sieve_sched_first_index(
                        &sched, sieve_sched_max_waves(&sched));
                    if (presig_pool.cursor > alloc_start ||
                        alloc_span > (uint64_t)num_presigs ||
                        alloc_start > (uint64_t)num_presigs - alloc_span) {
                        fprintf(stderr,
                                "sieve_party[%lu]: request %" PRIu32
                                " refused: allocation outside the pool\n",
                                id_ul, sig_idx);
                        req_note = "alloc";
                        req_res = -1;
                    } else {
                        /*
                         * Allocation reservation: every bundle in the
                         * request's contiguous allocation
                         * [alloc_start, alloc_start + off_{w_last}) must
                         * be unconsumed at admission. This process runs
                         * requests strictly sequentially on `presig_pool`,
                         * so no other request can draw or reuse any bundle
                         * of this allocation until the current request
                         * ends; waves consume their own slices
                         * monotonically via `sieve_presig_pool_reserve`,
                         * and unused trailing bundles are burned before
                         * the next request's `alloc_start`.
                         */
                        uint64_t m;
                        for (m = 0ULL; m < alloc_span; m++) {
                            if (bundles[(size_t)(alloc_start + m)]
                                    .consumed != SIEVE_BUNDLE_UNCONSUMED) {
                                fprintf(
                                    stderr,
                                    "sieve_party[%lu]: request %" PRIu32
                                    " refused: allocation already "
                                    "consumed\n",
                                    id_ul, sig_idx);
                                req_note = "alloc";
                                req_res = -1;
                                break;
                            }
                        }
                    }
                }
            } else {
                /*
                 * Benchmark pacing without an agreed request input: a
                 * barrier starts every request, and T_0 is this party's
                 * local time after it. The schedule then rests on every
                 * party following the barrier; a deviating party can skew
                 * it, so such runs carry no blame claim.
                 */
                req_res = 0;
                if (net_barrier(&net, barrier_seq++) != 0) {
                    fprintf(stderr,
                            "sieve_party[%lu]: request %" PRIu32
                            " refused: start barrier failed\n",
                            id_ul, sig_idx);
                    req_res = -1;
                }
                chain_t0 = net_now_ns();
            }
            chain_j = 0U;
            if (req_k == 0U) {
                net_reset_counters(&net);
            }
            memset(req_blame, 0, sizeof(req_blame));
            memset(ntc.noticed, 0, sizeof(ntc.noticed));
            memset(ntc.blamed, 0, sizeof(ntc.blamed));
            /* The request arrives at T_0 (agreed input) or when this party
             * left the start barrier; its latency includes waits for
             * presignatures. */
            req_t0 = agreed ? chain_t0 : net_now_ns();
            req_t0_real_wall = party_real_ns();
            req_start_local = req_t0;
            if (sus.spool_dir != NULL) {
                /* Latency counts from the arrival, including queueing
                 * behind earlier requests of this instance. */
                sus_start = req_t0;
                req_t0 = sus_arrival;
            }

            if (custom_msg != NULL && repeats == 1U) {
                msg_ptr = custom_msg;
                msg_len = custom_msg_len;
            } else {
                derive_session_msg(derived_msg, (uint64_t)sig_idx);
                msg_ptr = derived_msg;
                msg_len = sizeof(derived_msg);
            }

            derive_session_sid(sid, sid_base, (uint64_t)sig_idx);
            if (agreed) {
                /*
                 * Agreed request identifier (256 bits, fixed-width
                 * fields):
                 *   bytes  0.. 7 (LE u64): alloc_start (first pool pid)
                 *   bytes  8..11 (LE u32): sched.max_attempts (M_cap)
                 *   byte  12     (u8):     built-in profile index
                 *                          (0: balanced, 1: economy,
                 *                          2: tail; 0xFF for custom
                 *                          profiles, refused in agreed
                 *                          Mode A3)
                 *   bytes 13..20 (LE u64): T_0 (agreed start time)
                 *   bytes 21..31 (88 b):   fresh bits derived via
                 *                          truncated SHAKE256 from the
                 *                          base sid, T_0, and allocation
                 *                          fields.
                 *
                 * For built-in profiles the identifier determines the
                 * contiguous allocation map p(a) = alloc_start + a
                 * (0 <= a < off_{w_last}), all wave widths and T_0
                 * injectively, without relying on hash collision
                 * resistance.
                 */
                uint8_t fresh_in[SIEVE_SID_BYTES + 25U +
                                 SIEVE_SCHED_MAX_WAVES * 4U];
                uint8_t fresh[SIEVE_REQ_ID_FRESH_BYTES];
                size_t off = SIEVE_SID_BYTES;
                memcpy(fresh_in, sid, SIEVE_SID_BYTES);
                bio_store_le32(fresh_in + off, (uint32_t)req_t0_real);
                off += 4U;
                bio_store_le32(fresh_in + off,
                               (uint32_t)(req_t0_real >> 32));
                off += 4U;
                bio_store_le32(fresh_in + off, (uint32_t)alloc_start);
                off += 4U;
                bio_store_le32(fresh_in + off,
                               (uint32_t)(alloc_start >> 32));
                off += 4U;
                bio_store_le32(fresh_in + off,
                               (uint32_t)sched.max_attempts);
                off += 4U;
                fresh_in[off++] = sched_prof_idx;
                if (sched_prof_idx == SIEVE_SCHED_PROF_CUSTOM) {
                    size_t w;
                    bio_store_le32(fresh_in + off,
                                   (uint32_t)sched.num_waves);
                    off += 4U;
                    for (w = 0U; w < sched.num_waves; w++) {
                        bio_store_le32(fresh_in + off, sched.k[w]);
                        off += 4U;
                    }
                }
                mld_shake256(fresh, sizeof(fresh), fresh_in, off);
                if (sieve_sched_req_id_encode(
                        sid, alloc_start, (uint32_t)sched.max_attempts,
                        sched_prof_idx, req_t0_real, fresh) != 0) {
                    fprintf(stderr,
                            "sieve_party[%lu]: request id encoding "
                            "failed\n",
                            id_ul);
                    goto cleanup;
                }
            }
            if (sieve_compute_mu(mu, key->tr, msg_ptr, msg_len, NULL,
                                 0U) != 0) {
                fprintf(stderr, "sieve_party[%lu]: compute_mu failed\n",
                        id_ul);
                goto cleanup;
            }

            memset(&sign_acc, 0, sizeof(sign_acc));

            ntc.session = (uint64_t)sig_idx;
            if (req_res == 0) {
                sieve_notice_reg_begin(&ntc.reg, sid);
                ntc.in_request = 1;
                ntc_round(&ntc, 0U, 0U, 0U, 0U, 0U, NULL, 0U, 0U);
            }

            while (req_res == 0) {
                /* Wave `wave_idx` of the request: Kw fresh attempts with
                 * indices first_idx .. first_idx + Kw - 1 in the agreed
                 * order. Presignatures are drawn from the pool only here,
                 * so those of waves that never start stay in the pool. */
                const int ldr_wave = leader_only_r3 && wave_idx == 0U;
                const uint32_t Kw =
                    sieve_sched_wave_size(&sched, wave_idx);
                const uint64_t first_idx =
                    sieve_sched_first_index(&sched, wave_idx);
                sieve_wave_hdr_t whdr;
                uint64_t wpids[SIEVE_SCHED_MAX_K];
                const uint8_t *rx_ptrs[NET_MAX_PEERS];
                size_t rx_lens[NET_MAX_PEERS];
                const uint8_t *att_ptrs[SHAMIR_MAX_PARTIES];
                size_t att_lens[SHAMIR_MAX_PARTIES];
                net_round_tag_t tag;
                net_round_stats_t r1_st, r2_st, r3_st;
                phase_metrics_t b_snap;

                uint8_t spare_sig[MLDSA_CRYPTO_BYTES];

                /* Attempt budget: a request starts no wave whose first
                 * index reaches max_attempts; it then fails. Indices, wave
                 * numbers and network labels are 32-bit on the wire. */
                if (wave_idx >= sieve_sched_max_waves(&sched)) {
                    fprintf(stderr,
                            "sieve_party[%lu]: attempt budget of %" PRIu64
                            " exhausted at sig %" PRIu32 "\n",
                            id_ul, sched.max_attempts, sig_idx);
                    req_res = -1;
                    break;
                }
                if (first_idx + (uint64_t)Kw > (uint64_t)UINT32_MAX) {
                    fprintf(stderr,
                            "sieve_party[%lu]: attempt index exceeds 32 "
                            "bits\n",
                            id_ul);
                    goto cleanup;
                }
                for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                    ralive[k_idx] = 1;
                }
                memcpy(whdr.sid, sid, SIEVE_SID_BYTES);
                memcpy(whdr.mu, mu, MLDSA_CRHBYTES);
                whdr.wave = (uint32_t)wave_idx;
                whdr.first_idx = (uint32_t)first_idx;

                if (sus.spool_dir != NULL) {
                    /* Draw on the spool; wait for the workers when the
                     * pool holds fewer than Kw presignatures. */
                    const uint64_t ts0 = net_now_ns();
                    for (;;) {
                        int got = spool_ingest(
                            sus.spool_dir, &sus_next_batch, &presig_pool,
                            &bundles, &num_presigs, &cap_presigs,
                            &sus_ready_total);
                        if (got < 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: spool read "
                                    "failed\n",
                                    id_ul);
                            goto cleanup;
                        }
                        atomic_store(&gate->ingested_batches,
                                     sus_next_batch);
                        atomic_store(
                            &gate->level,
                            spool_level(&presig_pool, num_presigs));
                        if (got > 0 && sus_pool_fp != NULL) {
                            fprintf(sus_pool_fp,
                                    "%lu,%" PRIu32 ",%" PRIu64
                                    ",ingest,%" PRIu64 ",%" PRIu64
                                    ",%" PRIu64 "\n",
                                    id_ul, sus.lane, net_now_ns(),
                                    spool_level(&presig_pool, num_presigs),
                                    sus_next_batch, sus_ready_total);
                        }
                        if (sieve_presig_pool_available_upto(
                                &presig_pool, (size_t)Kw) >= (size_t)Kw) {
                            break;
                        }
                        if (net_now_ns() - ts0 > SPOOL_STALL_LIMIT_NS) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: no presignatures "
                                    "for sig %" PRIu32 "\n",
                                    id_ul, sig_idx);
                            goto cleanup;
                        }
                        sleep_ns(SPOOL_POLL_NS);
                    }
                    sus_stall_ns += net_now_ns() - ts0;
                }
                while (sieve_presig_pool_available_upto(
                           &presig_pool, (size_t)Kw) < (size_t)Kw) {
                    phase_metrics_t prep_acc;
                    size_t p_rounds = 0U;
                    size_t p_ready = 0U;

                    if (mode != PARTY_MODE_PIPELINE && !replenish) {
                        fprintf(stderr,
                                "sieve_party[%lu]: presignature pool "
                                "exhausted at sig %" PRIu32
                                " (cursor %zu/%zu)\n",
                                id_ul, sig_idx, presig_pool.cursor,
                                num_presigs);
                        goto cleanup;
                    }
                    net_set_io_timeout_ms(&net, setup_timeout_ms);
                    if (net_barrier(&net, barrier_seq++) != 0) {
                        goto cleanup;
                    }
                    {
                        int mute_delay =
                            (mode == PARTY_MODE_SIGN && replenish);

                        if (mute_delay) {
                            net_set_emulation_muted(&net, 1);
                        }
                        /* Preprocessing is not fault tolerant. */
                        net_set_omit_faulty(&net, 0);
                        if (run_one_prep_batch(
                                &mpc_party, &adapter, &net, key, sid_base,
                                prep_seq, 0x10000000ULL, (size_t)B,
                                online_mode, d_w1, open_mode, &prep_vopts,
                                &bundles, &num_presigs, &cap_presigs,
                                &prep_acc, &p_rounds, &p_ready) != 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: on-demand prep "
                                    "aborted\n",
                                    id_ul);
                            goto cleanup;
                        }
                        sieve_presig_pool_update_storage(
                            &presig_pool, bundles, num_presigs);
                        /* Rounds after preprocessing count from the end
                         * of its barrier (benchmark pacing only; with an
                         * agreed input preprocessing precedes T_0). */
                        if (net_barrier(&net, barrier_seq++) != 0) {
                            goto cleanup;
                        }
                        chain_t0 = net_now_ns();
                        chain_j = 0U;
                        net_set_omit_faulty(
                            &net, online_mode != SIEVE_MODE_ABORT);
                        if (mute_delay) {
                            net_set_emulation_muted(&net, 0);
                        }
                    }
                    if (mode == PARTY_MODE_PIPELINE) {
                        write_eval_row(eval_fp, key->n, key->t, id_ul, B,
                                       effective_delay_ms, "prep",
                                       (uint32_t)prep_seq, &prep_acc,
                                       net.self_idx, p_rounds, p_ready, 1);
                    }
                    prep_seq++;
                }

                snap_begin(&b_snap, &net);
                net_set_io_timeout_ms(&net, round_timeout_ms);

                if (agreed &&
                    presig_pool.cursor < alloc_start + first_idx) {
                    /* The wave's attempts sit at fixed positions of the
                     * request's allocation; skipped positions (waves this
                     * party did not start) are burned. */
                    const size_t gap = (size_t)(alloc_start + first_idx -
                                                presig_pool.cursor);
                    size_t slot = 0U;
                    uint64_t fid = 0ULL;
                    size_t m;
                    if (sieve_presig_pool_reserve(&presig_pool, gap, &slot,
                                                  &fid) != 0) {
                        goto cleanup;
                    }
                    for (m = 0U; m < gap; m++) {
                        sieve_presig_bundle_wipe(&bundles[slot + m]);
                    }
                }
                if ((agreed &&
                     presig_pool.cursor != alloc_start + first_idx) ||
                    sieve_presig_pool_reserve(&presig_pool, (size_t)Kw,
                                              &presig_cursor,
                                              &base_pid) != 0 ||
                    base_pid + (uint64_t)Kw > (uint64_t)UINT32_MAX) {
                    fprintf(stderr,
                            "sieve_party[%lu]: presignature reservation "
                            "failed\n",
                            id_ul);
                    goto cleanup;
                }
                for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                    wpids[k_idx] = base_pid + (uint64_t)k_idx;
                }
                if (sus.spool_dir != NULL) {
                    atomic_store(&gate->level,
                                 spool_level(&presig_pool, num_presigs));
                    if (sus_pool_fp != NULL) {
                        fprintf(sus_pool_fp,
                                "%lu,%" PRIu32 ",%" PRIu64
                                ",reserve,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                                "\n",
                                id_ul, sus.lane, net_now_ns(),
                                spool_level(&presig_pool, num_presigs),
                                sus_next_batch, sus_ready_total);
                    }
                }
                if (crash_after_reserve) {
                    _exit(91);
                }

                {
                    /* All modes: rounds 1..nr of the wave's attempts, one
                     * frame per peer and round. Abort mode has 3 rounds,
                     * plus the status round in a leader wave; A3 has 3 and
                     * B5 has 5. An attempt that aborts in round r < R
                     * gives notice for round r + 1 ahead of that round's
                     * frame and sends the erasure marker in its later
                     * slices. */
                    const int robust = (online_mode != SIEVE_MODE_ABORT);
                    const int b5_digest =
                        (online_mode == SIEVE_MODE_ROBUST_B5);
                    const size_t nr =
                        (online_mode == SIEVE_MODE_ROBUST_B5) ? 5U : 3U;
                    static const uint16_t rnd_tags[5] = {
                        ROUND_TAG_R1, ROUND_TAG_R2, ROUND_TAG_R3,
                        ROUND_TAG_R4, ROUND_TAG_R5};
                    const uint32_t wave_j0 = chain_j;
                    uint8_t died[SIEVE_SCHED_MAX_K];
                    uint8_t slots[NET_MAX_PEERS];
                    uint8_t leader_mask[NET_MAX_PEERS];
                    uint8_t nonleader_mask[NET_MAX_PEERS];
                    uint8_t zero_mask[NET_MAX_PEERS];
                    uint8_t all_mask[NET_MAX_PEERS];
                    uint8_t wsend_mask[NET_MAX_PEERS];
                    size_t r_idx;
                    int live = (int)Kw;
                    int wave_res = 0;

                    chain_j += ldr_wave ? 4U : (uint32_t)nr;
                    memset(died, 0, sizeof(died));
                    memset(zero_mask, 0, sizeof(zero_mask));
                    memset(leader_mask, 0, sizeof(leader_mask));
                    memset(nonleader_mask, 0, sizeof(nonleader_mask));
                    memset(all_mask, 1, sizeof(all_mask));
                    leader_mask[leader_idx] = 1U;
                    for (i = 0U; i < key->n; i++) {
                        if (i != leader_idx) {
                            nonleader_mask[i] = 1U;
                        }
                    }
                    memset(&r1_st, 0, sizeof(r1_st));
                    memset(&r2_st, 0, sizeof(r2_st));
                    memset(&r3_st, 0, sizeof(r3_st));
                    tag.session_id = (uint64_t)sig_idx;
                    /* Network label of the wave: (request index, wave,
                     * round); pids are compared inside the packets. */
                    tag.attempt_id = (uint32_t)wave_idx;
                    if (online_mode == SIEVE_MODE_ROBUST_A3 &&
                        wave_idx > 0U && prev_wave_dirty) {
                        /* Mode A3: wait until the scheduled start of this
                         * wave before sending Round 1 whenever the
                         * previous wave recorded any local blame or
                         * aborted attempt. */
                        net_idle_until(&net,
                                       chain_t0 + skew_ns +
                                           (uint64_t)wave_j0 * delta_ns,
                                       spin_ns);
                    }
                    for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                        sieve_presig_prefetch(
                            &bundles[presig_cursor + k_idx]);
                    }

                    for (r_idx = 0U; r_idx < nr && wave_res == 0;
                         r_idx++) {
                        const uint8_t rnd = (uint8_t)(r_idx + 1U);
                        const int hdr_round = (shared_hdr && r_idx == 0U);
                        const int last = (r_idx + 1U == nr);
                        const int ldr_r3 = ldr_wave && last;
                        const uint64_t deadline =
                            chain_t0 + skew_ns +
                            (uint64_t)(wave_j0 + rnd) * delta_ns;
                        size_t mlen;
                        size_t blen;
                        uint8_t *tx;
                        const uint8_t *smask = NULL;
                        const uint8_t *rmask = NULL;
                        net_round_stats_t r_st;
                        net_round_stats_t *acc_st = (r_idx == 0U) ? &r1_st
                                                    : (r_idx == 1U)
                                                        ? &r2_st
                                                        : &r3_st;
                        int corrupt_idx = -1;
                        uint8_t frame_digest[SIEVE_B5_DIGEST_BYTES];
                        uint8_t packet[SIEVE_ROBUST_MAX_MSG_BYTES +
                                       SIEVE_B5_DIGEST_BYTES];

                        memset(&r_st, 0, sizeof(r_st));

                        if (robust) {
                            mlen = robust_msg_bytes(online_mode, r_idx);
                            tx = tx_r3;
                        } else {
                            mlen = (r_idx == 0U)   ? SIEVE_R1_MSG_BYTES
                                   : (r_idx == 1U) ? SIEVE_R2_MSG_BYTES
                                                   : SIEVE_R3_MSG_BYTES;
                            tx = (r_idx == 0U)   ? tx_r1
                                 : (r_idx == 1U) ? tx_r2
                                                 : tx_r3;
                        }
                        blen = hdr_round
                                   ? sieve_wave_r1_bytes(online_mode, Kw)
                                   : (size_t)Kw * mlen;

                        if (b5_digest && r_idx > 0U) {
                            robust_wave_digest(frame_digest, &whdr, states,
                                               Kw);
                            blen += SIEVE_B5_DIGEST_BYTES;
                        }
                        /* Notices of attempts that aborted last round go
                         * out ahead of this round's frame. */
                        for (k_idx = 0U; k_idx < (size_t)Kw &&
                                         (!test_notice_late || live == 0);
                             k_idx++) {
                            if (died[k_idx] != 0U &&
                                died[k_idx] == rnd - 1U) {
                                ntc_send_attempt(
                                    &ntc, (uint32_t)wave_idx,
                                    (uint32_t)(first_idx + k_idx), rnd,
                                    NULL);
                            }
                        }
                        if (live == 0 &&
                            !(ldr_r3 && net.self_idx == leader_idx)) {
                            /* No live attempt: the request ends here. */
                            wave_res = -1;
                            break;
                        }
                        if (test_leader_early && ldr_r3 &&
                            net.self_idx == leader_idx) {
                            /* Test only: a status sent before Round 3. */
                            uint8_t early = (uint8_t)SIEVE_SCHED_ST_DONE;
                            net_round_tag_t et = tag;
                            et.round_id = ROUND_TAG_LEADER_SYNC;
                            (void)net_round_broadcast_slots(
                                &net, &et, deadline, nonleader_mask,
                                &early, 1U, zero_mask, rx_ptrs, rx_lens,
                                slots, NULL);
                        }
                        if (test_invalid_notices) {
                            ntc_send_invalid(&ntc, (uint32_t)wave_idx,
                                             (uint32_t)first_idx, Kw);
                        }
                        {
                            unsigned long q;
                            for (q = 0UL; q < test_flood; q += 12UL) {
                                ntc_send_invalid(&ntc, (uint32_t)wave_idx,
                                                 (uint32_t)first_idx, Kw);
                            }
                        }
                        if (test_notice_round == (int)rnd) {
                            uint8_t m[NET_MAX_PEERS];
                            memset(m, test_notice_idx < 0 ? 1 : 0,
                                   sizeof(m));
                            if (test_notice_idx >= 0) {
                                m[test_notice_idx] = 1U;
                            }
                            for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                                ntc_send_attempt(
                                    &ntc, (uint32_t)wave_idx,
                                    (uint32_t)(first_idx + k_idx), rnd, m);
                            }
                        }

                        /* Build the frame. */
                        if (r_idx == 0U) {
                            if (hdr_round) {
                                if (sieve_wave_round1_send(
                                        online_mode, states, key,
                                        &bundles[presig_cursor],
                                        (size_t)Kw, &whdr, wpids,
                                        tx) != 0) {
                                    fprintf(stderr,
                                            "sieve_party[%lu]: R1 send "
                                            "abort\n",
                                            id_ul);
                                    goto cleanup;
                                }
                            } else {
                                for (k_idx = 0U; k_idx < (size_t)Kw;
                                     k_idx++) {
                                    int src =
                                        robust
                                            ? robust_round_send(
                                                  online_mode, 0U,
                                                  &states[k_idx], key,
                                                  &bundles[presig_cursor +
                                                           k_idx],
                                                  sid,
                                                  base_pid +
                                                      (uint64_t)k_idx,
                                                  mu, tx + k_idx * mlen)
                                            : sieve_online_round1_send(
                                                  &states[k_idx], key,
                                                  &bundles[presig_cursor +
                                                           k_idx],
                                                  sid,
                                                  base_pid +
                                                      (uint64_t)k_idx,
                                                  mu, tx + k_idx * mlen);
                                    if (src != 0) {
                                        fprintf(
                                            stderr,
                                            "sieve_party[%lu]: R1 send "
                                            "abort\n",
                                            id_ul);
                                        goto cleanup;
                                    }
                                }
                            }
                            /* Attempts are admitted once Round 1 is
                             * built; a crash or fatal error from here on
                             * gives notice for the live ones. */
                            ntc_alive = ralive;
                            ntc_alive_count = Kw;
                        } else {
                            for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                                int src = -1;
                                if (ralive[k_idx]) {
                                    if (robust) {
                                        src = robust_round_send(
                                            online_mode, r_idx,
                                            &states[k_idx], key,
                                            &bundles[presig_cursor +
                                                     k_idx],
                                            sid,
                                            base_pid + (uint64_t)k_idx, mu,
                                            packet);
                                        if (src == 0) {
                                            memcpy(tx + k_idx * mlen,
                                                   packet, mlen);
                                        }
                                    } else if (r_idx == 1U) {
                                        src = sieve_online_round2_send(
                                            &states[k_idx],
                                            &bundles[presig_cursor +
                                                     k_idx],
                                            tx + k_idx * mlen);
                                    } else {
                                        src = sieve_online_round3_send(
                                            &states[k_idx],
                                            tx + k_idx * mlen);
                                    }
                                }
                                if (src != 0) {
                                    /* Erasure marker: never a share. */
                                    memset(tx + k_idx * mlen, 0xFF, mlen);
                                    if (ralive[k_idx]) {
                                        ralive[k_idx] = 0;
                                        live--;
                                    }
                                }
                            }
                        }

                        if (b5_digest && r_idx > 0U) {
                            memcpy(tx + (size_t)Kw * mlen, frame_digest,
                                   SIEVE_B5_DIGEST_BYTES);
                        }

                        /* Masks of the round. */
                        if (ldr_r3) {
                            if (net.self_idx == leader_idx) {
                                smask = zero_mask;
                                rmask = all_mask;
                            } else {
                                smask = leader_mask;
                                rmask = zero_mask;
                            }
                        }
                        if ((test_withhold_idx >= 0 ||
                             test_withhold_all) &&
                            test_withhold_round == (int)rnd) {
                            if (test_withhold_all) {
                                smask = zero_mask;
                            } else {
                                memcpy(wsend_mask,
                                       smask != NULL ? smask : all_mask,
                                       sizeof(wsend_mask));
                                wsend_mask[test_withhold_idx] = 0U;
                                smask = wsend_mask;
                            }
                        }
                        if ((test_corrupt_idx >= 0 || test_corrupt_all) &&
                            test_corrupt_round == (int)rnd) {
                            corrupt_idx =
                                test_corrupt_all ? -2 : test_corrupt_idx;
                        }

                        ntc_round(&ntc, (uint32_t)wave_idx,
                                  rnd_tags[r_idx], rnd,
                                  (uint32_t)first_idx, Kw, ralive, blen,
                                  hdr_round ? 0U : mlen);
                        tag.round_id = rnd_tags[r_idx];
                        if (r_idx == 0U && test_wave_log_fp != NULL) {
                            char sid_hex[SIEVE_SID_BYTES * 2U + 1U];
                            size_t sb;
                            for (sb = 0U; sb < SIEVE_SID_BYTES; sb++) {
                                snprintf(sid_hex + sb * 2U, 3U, "%02x",
                                         (unsigned int)sid[sb]);
                            }
                            fprintf(test_wave_log_fp,
                                    "%" PRIu32 ",%zu,%" PRIu64 ",%" PRIu64
                                    ",%" PRIu64 ",%d,%s\n",
                                    sig_idx, wave_idx, net_now_ns(),
                                    chain_t0 + skew_ns +
                                        (uint64_t)wave_j0 * delta_ns,
                                    chain_t0, prev_wave_dirty, sid_hex);
                            fflush(test_wave_log_fp);
                        }
                        if (ldr_r3 && net.self_idx == leader_idx &&
                            live == 0) {
                            /* Nothing to read; the status gives notice. */
                            memset(slots, NET_SLOT_UNDECIDED,
                                   sizeof(slots));
                        } else if (wave_exchange(
                                       &net, &tag, deadline, tx, blen,
                                       smask, rmask, corrupt_idx,
                                       test_scratch, hdr_round ? 0U : mlen,
                                       (test_corrupt_slices == 0UL ||
                                        test_corrupt_slices >
                                            (unsigned long)Kw)
                                           ? (size_t)Kw
                                           : (size_t)test_corrupt_slices,
                                       rx_ptrs, rx_lens, slots,
                                       &r_st) != 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: R%u local net "
                                    "error\n",
                                    id_ul, (unsigned int)rnd);
                            goto cleanup;
                        }
                        if (r_idx == 0U && crash_after_r1) {
                            _exit(92);
                        }
                        for (k_idx = 0U;
                             k_idx < (size_t)Kw && test_notice_late;
                             k_idx++) {
                            if (died[k_idx] != 0U &&
                                died[k_idx] == rnd - 1U) {
                                ntc_send_attempt(
                                    &ntc, (uint32_t)wave_idx,
                                    (uint32_t)(first_idx + k_idx), rnd,
                                    NULL);
                            }
                        }
                        if (robust) {
                            acc_st->payload_bytes_sent +=
                                r_st.payload_bytes_sent;
                            acc_st->wire_bytes_sent +=
                                r_st.wire_bytes_sent;
                        } else {
                            *acc_st = r_st;
                        }
                        if (rmask == zero_mask) {
                            continue;
                        }
                        ntc_note_frames(&ntc, slots, rmask, key->n,
                                        net.self_idx);

                        if (hdr_round) {
                            /* Shared header: only whole frames are slots.
                             */
                            int r1_rc[SIEVE_SCHED_MAX_K];
                            for (i = 0U; i < key->n; i++) {
                                if (slots[i] != NET_SLOT_DATA) {
                                    rx_ptrs[i] = NULL;
                                    rx_lens[i] = 0U;
                                }
                                if (slots[i] == NET_SLOT_NOTICED) {
                                    for (k_idx = 0U; k_idx < (size_t)Kw;
                                         k_idx++) {
                                        states[k_idx].noticed_mask[i] = 1U;
                                    }
                                }
                            }
                            (void)sieve_wave_round1_recv(
                                online_mode, states, key, (size_t)Kw,
                                rx_ptrs, rx_lens, r1_rc);
                            for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                                if (r1_rc[k_idx] != 0 && ralive[k_idx]) {
                                    ralive[k_idx] = 0;
                                    died[k_idx] = rnd;
                                    live--;
                                }
                            }
                            continue;
                        }

                        for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                            int rc;
                            if (!ralive[k_idx]) {
                                if (last && wave_res == 0 && !got_sig &&
                                    (!ldr_wave ||
                                     net.self_idx == leader_idx)) {
                                    /* Lowest-index rule: an aborted
                                     * attempt before any acceptance ends
                                     * the request. */
                                    wave_res = -1;
                                }
                                continue;
                            }
                            if (!robust && last &&
                                (wave_res != 0 || got_sig)) {
                                break;
                            }
                            for (i = 0U; i < key->n; i++) {
                                int sl = ntc_slice(
                                    &ntc, net.self_idx, i, k_idx, slots[i],
                                    rx_ptrs[i], rx_lens[i], &att_ptrs[i]);
                                att_lens[i] = (sl == SL_DATA) ? mlen : 0U;
                                /* Rebuild the per-attempt packet: the
                                 * own tag digest if the frame digest is
                                 * the own one, a differing digest
                                 * otherwise, so that the share is bot and
                                 * the sender lands in Diff. */
                                if (b5_digest && r_idx > 0U &&
                                    sl == SL_DATA) {
                                    uint8_t *p =
                                        robust_rx +
                                        i * (SIEVE_ROBUST_MAX_MSG_BYTES +
                                             SIEVE_B5_DIGEST_BYTES);
                                    memcpy(p, att_ptrs[i], mlen);
                                    memcpy(p + mlen,
                                           states[k_idx].tag_digest,
                                           SIEVE_B5_DIGEST_BYTES);
                                    if (memcmp(
                                            rx_ptrs[i] + (size_t)Kw * mlen,
                                            frame_digest,
                                            SIEVE_B5_DIGEST_BYTES) != 0) {
                                        p[mlen] ^= 1U;
                                    }
                                    att_ptrs[i] = p;
                                    att_lens[i] =
                                        mlen + SIEVE_B5_DIGEST_BYTES;
                                }
                                if (sl == SL_NOTICED) {
                                    states[k_idx].noticed_mask[i] = 1U;
                                    ntc.noticed[i] = 1U;
                                }
                            }
                            if (robust) {
                                /* Attempts above the selected one are
                                 * still decoded, so that their blame sets
                                 * are complete. */
                                rc = robust_round_recv(
                                    online_mode, r_idx, &states[k_idx],
                                    key, &bundles[presig_cursor + k_idx],
                                    att_ptrs, att_lens,
                                    got_sig ? spare_sig : sig_buf);
                            } else if (r_idx == 0U) {
                                rc = sieve_online_round1_recv(
                                    &states[k_idx], key, att_ptrs,
                                    att_lens);
                            } else if (r_idx == 1U) {
                                rc = sieve_online_round2_recv(
                                    &states[k_idx], key,
                                    &bundles[presig_cursor + k_idx],
                                    att_ptrs, att_lens);
                                /*
                                 * Round 2 is the presignature's last use
                                 * in this mode (Round 3 sends the release
                                 * share held in the state). Wipe it now,
                                 * while the tables just read are still in
                                 * cache: a sweep over the whole wave after
                                 * Round 3 finds them evicted and costs a
                                 * full memory round trip per line.
                                 */
                                if (rc == 0) {
                                    sieve_presig_bundle_wipe(
                                        &bundles[presig_cursor + k_idx]);
                                }
                            } else {
                                rc = sieve_online_round3_recv(
                                    &states[k_idx], key, att_ptrs,
                                    att_lens, sig_buf);
                            }
                            if (!last) {
                                if (rc != 0) {
                                    ralive[k_idx] = 0;
                                    died[k_idx] = rnd;
                                    live--;
                                }
                                continue;
                            }
                            if (rc == SIEVE_SIGN_ABORT) {
                                ralive[k_idx] = 0;
                                live--;
                                if (wave_res == 0 && !got_sig) {
                                    wave_res = -1;
                                }
                            } else if (rc == SIEVE_SIGN_ACCEPT &&
                                       wave_res == 0 && !got_sig) {
                                got_sig = 1;
                                winning_attempt = (int)k_idx;
                            }
                        }
                    }
                    if (wave_res == 0 && got_sig == 1) {
                        wave_res = 1;
                    }

                    if (ldr_wave) {
                        /* Round 4: the leader's status. The leader maps
                         * sigma to done, a failure to abort (which is its
                         * notice) and all rejections to cont. A non-leader
                         * reads the status at the end of Round 4 only. */
                        const uint64_t deadline =
                            chain_t0 + skew_ns +
                            (uint64_t)(wave_j0 + 4U) * delta_ns;
                        net_round_tag_t sync_tag = tag;
                        sync_tag.round_id = ROUND_TAG_LEADER_SYNC;
                        ntc_round(&ntc, (uint32_t)wave_idx,
                                  ROUND_TAG_LEADER_SYNC, 4U,
                                  (uint32_t)first_idx, Kw, NULL, 1U, 0U);
                        if (net.self_idx == leader_idx) {
                            uint8_t status_byte =
                                (wave_res == 1)    ? (uint8_t)1U
                                : (wave_res == -1) ? (uint8_t)0xFFU
                                                   : (uint8_t)0U;
                            const uint8_t *st_mask = nonleader_mask;
                            if (test_leader_early) {
                                /* Test only: keep to the early status. */
                                status_byte = (uint8_t)SIEVE_SCHED_ST_DONE;
                                if (wave_res != 1) {
                                    wave_res = -1;
                                }
                            }
                            if (test_leader_cont) {
                                /* Test only: withhold the release. */
                                status_byte = (uint8_t)SIEVE_SCHED_ST_CONT;
                                wave_res = 0;
                                got_sig = 0;
                                winning_attempt = -1;
                            }
                            if (test_withhold_status_idx >= 0) {
                                memcpy(wsend_mask, nonleader_mask,
                                       sizeof(wsend_mask));
                                wsend_mask[test_withhold_status_idx] = 0U;
                                st_mask = wsend_mask;
                            }
                            if (net_round_broadcast_slots(
                                    &net, &sync_tag, deadline, st_mask,
                                    &status_byte, 1U, zero_mask, rx_ptrs,
                                    rx_lens, slots, NULL) != 0) {
                                goto cleanup;
                            }
                        } else if (wave_res != -1) {
                            if (net_round_broadcast_slots(
                                    &net, &sync_tag, deadline, zero_mask,
                                    NULL, 0U, leader_mask, rx_ptrs,
                                    rx_lens, slots, NULL) != 0) {
                                goto cleanup;
                            }
                            ntc_note_frames(&ntc, slots, leader_mask,
                                            key->n, net.self_idx);
                            if (live < (int)Kw) {
                                /* An own attempt returned bottom. */
                                wave_res = -1;
                            } else if (slots[leader_idx] !=
                                           NET_SLOT_DATA ||
                                       rx_lens[leader_idx] != 1U) {
                                if (slots[leader_idx] !=
                                    NET_SLOT_NOTICED) {
                                    ntc.blamed[leader_idx] = 1U;
                                }
                                fprintf(stderr,
                                        "sieve_party[%lu]: leader status "
                                        "%s\n",
                                        id_ul,
                                        slots[leader_idx] == NET_SLOT_DATA
                                            ? "malformed"
                                            : "missing");
                                wave_res = -1;
                            } else {
                                int st = sieve_sched_status_decode(
                                    rx_ptrs[leader_idx][0]);
                                wave_res = (st == SIEVE_SCHED_ST_DONE) ? 2
                                           : (st == SIEVE_SCHED_ST_CONT)
                                               ? 0
                                               : -1;
                            }
                        }
                    }

                    if (wave_res == 1) {
                        if (mld_sign_verify(sig_buf, msg_ptr, msg_len,
                                            NULL, 0U, verify_pk,
                                            NULL) != 0) {
                            fprintf(stderr,
                                    "sieve_party[%lu]: mld_sign_verify "
                                    "failed\n",
                                    id_ul);
                            wave_res = -1;
                            got_sig = 0;
                        } else {
                            verified = 1;
                        }
                    } else if (wave_res == 2) {
                        got_sig = 1;
                        verified = 1;
                    } else if (wave_res == -1) {
                        got_sig = 0;
                    }
                    req_res = wave_res;
                    prev_wave_dirty = 0;
                    for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                        if (!ralive[k_idx] ||
                            states[k_idx].blame.num_any != 0U) {
                            prev_wave_dirty = 1;
                        }
                        for (i = 0U; i < key->n; i++) {
                            req_blame[i] |=
                                states[k_idx].blame.any_mask[i];
                        }
                    }
                    ntc_alive = NULL;
                    ntc_alive_count = 0U;
                }

                /* End of the wave. */
                for (k_idx = 0U; k_idx < (size_t)Kw; k_idx++) {
                    /* Presignatures not yet wiped after their last use
                     * (robust modes, early exits) are wiped here. */
                    if (!sieve_presig_bundle_is_wiped(
                            &bundles[presig_cursor + k_idx])) {
                        sieve_presig_bundle_wipe(
                            &bundles[presig_cursor + k_idx]);
                    }
                    sieve_online_state_wipe_attempt(&states[k_idx]);
                    sieve_wipe(&states[k_idx].c_fail_share,
                               sizeof(states[k_idx].c_fail_share));
                }
                snap_accum(&sign_acc, &b_snap, &net);

                r1_bytes_sig += r1_st.payload_bytes_sent;
                r2_bytes_sig += r2_st.payload_bytes_sent;
                r3_bytes_sig += r3_st.payload_bytes_sent;
                wire_bytes_sig += r1_st.wire_bytes_sent +
                                  r2_st.wire_bytes_sent +
                                  r3_st.wire_bytes_sent;
                if (req_res == 1 && winning_attempt >= 0) {
                    winning_index =
                        (int64_t)first_idx + (int64_t)winning_attempt;
                }
                attempts_used += (uint64_t)Kw;
                wave_idx++;
                batches_used++;
            }

            req_t1 = net_now_ns();
            req_t1_real_wall = party_real_ns();
            if (ntc.in_request) {
                /* Every request end gives notice for the waves this party
                 * will not start; peers that start them read the notice
                 * instead of a missing frame. */
                ntc_send_request(&ntc, (uint32_t)wave_idx);
                sieve_notice_reg_end(&ntc.reg);
                ntc.in_request = 0;
            }
            if (req_res != 1 && req_res != 2) {
                failed_requests++;
                fprintf(stderr,
                        "sieve_party[%lu]: request %" PRIu32
                        " failed after %zu wave(s); blamed {",
                        id_ul, sig_idx, wave_idx);
                {
                    uint8_t b_all[NET_MAX_PEERS];
                    for (i = 0U; i < key->n; i++) {
                        b_all[i] = (uint8_t)(req_blame[i] | ntc.blamed[i]);
                    }
                    print_party_set(stderr, b_all, key);
                }
                fprintf(stderr, "} noticed {");
                print_party_set(stderr, ntc.noticed, key);
                fprintf(stderr, "}\n");
            }
            for (i = 0U; i < key->n; i++) {
                req_blame[i] |= ntc.blamed[i];
            }
            net_set_io_timeout_ms(&net, setup_timeout_ms);
            if (sig_out_path != NULL && req_res == 1) {
                FILE *sfp =
                    fopen(sig_out_path, (req_k == 0U) ? "wb" : "ab");
                if (sfp == NULL ||
                    bio_write_exact(sfp, sig_buf, MLDSA_CRYPTO_BYTES) !=
                        0) {
                    if (sfp != NULL) {
                        fclose(sfp);
                    }
                    fprintf(stderr,
                            "sieve_party[%lu]: failed writing %s\n", id_ul,
                            sig_out_path);
                    goto cleanup;
                }
                fclose(sfp);
            }

            {
                double lat_ms = (double)sign_acc.wall_ns / 1e6;
                double cpu_ms = (double)sign_acc.cpu_ns / 1e6;
                double req_lat_ms = (double)(req_t1 - req_t0) / 1e6;
                uint64_t tot_bytes =
                    r1_bytes_sig + r2_bytes_sig + r3_bytes_sig;
                size_t rounds_used =
                    (size_t)batches_used *
                        ((online_mode == SIEVE_MODE_ROBUST_B5) ? 5U : 3U) +
                    ((leader_only_r3 && batches_used > 0U) ? 1U : 0U);

                const char *hdr_name = shared_hdr ? "shared" : "legacy";
                size_t n_blamed = 0U;
                for (i = 0U; i < key->n; i++) {
                    n_blamed += (req_blame[i] != 0U) ? 1U : 0U;
                }
                const uint32_t kb_first =
                    sieve_sched_wave_size(&sched, 0U);

                if (log_fp != NULL) {
                    fprintf(
                        log_fp,
                        "%d,%zu,%zu,%lu,%d,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%d,%.3f,%.3f,%" PRIu64
                        ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                        ",%d,%s,%s,%" PRIu64 ",%" PRId64
                        ",%.3f,%zu,%" PRIu32,
                        MLD_CONFIG_PARAMETER_SET, key->n, key->t, id_ul,
                        leader_only_r3, effective_delay_ms, sig_idx,
                        kb_first, batches_used, winning_attempt, lat_ms,
                        cpu_ms, r1_bytes_sig, r2_bytes_sig, r3_bytes_sig,
                        tot_bytes, wire_bytes_sig, verified, sched.name,
                        hdr_name, attempts_used, winning_index, req_lat_ms,
                        n_blamed,
                        leader_only_r3 && batches_used > 0U
                            ? batches_used - 1U
                            : 0U);
                    /* Outcome: sig (signature), top (done status of a
                     * leader wave) or bot; then the peers blamed and the
                     * peers whose slots were erased by their notices. */
                    fprintf(log_fp, ",%s,",
                            req_res == 1   ? "sig"
                            : req_res == 2 ? "top"
                                           : "bot");
                    print_party_set(log_fp, req_blame, key);
                    fputc(',', log_fp);
                    print_party_set(log_fp, ntc.noticed, key);
                    /* Note: refusal reason (setup-late, late-start, alloc)
                     * and a real-time clock step seen at this request. */
                    fprintf(log_fp, ",%s", req_note);
                    if (clock_step_ns != 0ULL) {
                        fprintf(log_fp, "%sclock-step-%.3fms",
                                req_note[0] != '\0' ? ";" : "",
                                (double)clock_step_ns / 1e6);
                    }
                    /* Start of the request on this party's monotonic
                     * clock, and the notice traffic since the previous
                     * row (sent and received, payload and wire), which
                     * the round byte columns do not contain. A notice is
                     * counted in the row of the request during or after
                     * which it was sent or received. */
                    {
                        const uint64_t nv[4] = {
                            net.notice_payload_sent, net.notice_wire_sent,
                            net.notice_payload_recv, net.notice_wire_recv};
                        size_t q;
                        fprintf(log_fp, ",%" PRIu64, req_start_local);
                        for (q = 0U; q < 4U; q++) {
                            fprintf(log_fp, ",%" PRIu64,
                                    nv[q] - notice_snap[q]);
                            notice_snap[q] = nv[q];
                        }
                    }
                    fputc('\n', log_fp);
                    fflush(log_fp);
                }

                eval_sched.valid = 1;
                eval_sched.has_real_ts = 1;
                eval_sched.attempts = attempts_used;
                eval_sched.waves = batches_used;
                eval_sched.winning_index = winning_index;
                eval_sched.req_latency_ms = req_lat_ms;
                eval_sched.profile = sched.name;
                eval_sched.r1_header = hdr_name;
                eval_sched.req_t0_real_ns = req_t0_real_wall;
                eval_sched.req_t1_real_ns = req_t1_real_wall;
                write_eval_row(eval_fp, key->n, key->t, id_ul, kb_first,
                               effective_delay_ms, "sign", sig_idx,
                               &sign_acc, net.self_idx, rounds_used,
                               (size_t)batches_used, verified);
                eval_sched.valid = 0;
                eval_sched.has_real_ts = 0;

                if (sus.spool_dir != NULL) {
                    if (sus_req_fp != NULL) {
                        fprintf(sus_req_fp,
                                "%lu,%" PRIu32 ",%" PRIu32 ",%" PRIu32
                                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                                ",%.3f,%.3f,%.3f,%" PRIu32 ",%" PRIu64
                                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                                ",%" PRIu64 ",%" PRIu64 ",%d\n",
                                id_ul, sus.lane, req_k, sig_idx,
                                sus_arrival, sus_start, req_t1, req_lat_ms,
                                (double)(req_t1 - sus_start) / 1e6,
                                (double)sus_stall_ns / 1e6, batches_used,
                                attempts_used, tot_bytes, wire_bytes_sig,
                                sign_acc.cpu_ns,
                                spool_level(&presig_pool, num_presigs),
                                sus_next_batch, verified);
                        fflush(sus_req_fp);
                    }
                    if (sus.arrival_rate > 0.0) {
                        sus_arr_ofs +=
                            arrival_gap_ns(&sus_rng, sus.arrival_rate);
                    }
                }

                if (!quiet &&
                    id_ul == (unsigned long)cfg.peers[0].party_id) {
                    printf("  [ML-DSA-%d n=%zu party=%lu sig=%" PRIu32
                           "] batches=%" PRIu32
                           " win=%d lat=%.3f ms "
                           "cpu=%.3f ms bytes(R1/R2/R3/tot)=%" PRIu64
                           "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
                           " verified=%d\n",
                           MLD_CONFIG_PARAMETER_SET, key->n, id_ul,
                           sig_idx, batches_used, winning_attempt, lat_ms,
                           cpu_ms, r1_bytes_sig, r2_bytes_sig,
                           r3_bytes_sig, tot_bytes, verified);
                }
            }
        }
    }

    party_io_report(id_ul);
    if (agreed && proto == PARTY_PROTO_SIEVE) {
        /* Keep the connections open until the schedule's end, so that a
         * peer still in the last request reads notices, not a closed
         * stream; meanwhile queued bytes are written. */
        const uint64_t t_end =
            t0_base + (uint64_t)repeats * t0_period_ns + skew_ns;
        const uint64_t t_now = agreed_clock_now(t0_mono);
        if (t_end > t_now) {
            net_idle_until(&net, net_now_ns() + (t_end - t_now), 0ULL);
        }
    } else if (net_barrier(&net, barrier_seq++) != 0) {
        /* Every request has ended; a failed closing barrier only means
         * that some peer left early. */
        fprintf(stderr, "sieve_party[%lu]: closing barrier failed\n",
                id_ul);
    }
    if (!quiet && journal_open && net.self_idx == 0U &&
        journal.fsync_calls > 0ULL) {
        printf("  [journal party=%lu] fsync_calls=%" PRIu64
               " fsync_total_ms=%.3f fsync_mean_ms=%.3f next_id=%" PRIu64
               "\n",
               id_ul, journal.fsync_calls,
               (double)journal.fsync_ns_total / 1e6,
               (double)journal.fsync_ns_total /
                   (1e6 * (double)journal.fsync_calls),
               journal.next_id);
    }
    /* Exit status 3: the session ran to its end, but some request
     * ended without a signature or done status. */
    exit_code = (failed_requests > 0ULL) ? 3 : 0;

cleanup:
    if (ntc_inited && ntc.in_request && net_inited) {
        /* Fatal local error inside a request: give notice for every live
         * attempt from its next round on and for the later waves, then
         * write it out before the connections close. */
        uint32_t k;
        for (k = 0U; ntc_alive != NULL && k < ntc_alive_count; k++) {
            if (ntc_alive[k] && ntc.round + 1U <= ntc.att_rounds &&
                ntc.round >= 1U) {
                ntc_send_attempt(&ntc, ntc.wave, ntc.first + k,
                                 (uint8_t)(ntc.round + 1U), NULL);
            }
        }
        ntc_send_request(&ntc, ntc.wave + 1U);
        (void)net_flush(&net, 1000U);
    }
    if (ntc_inited) {
        sieve_notice_reg_free(&ntc.reg);
    }
    free(test_scratch);
    if (gate != NULL) {
        /* Workers of this instance stop once its online process ends. */
        if (mode == PARTY_MODE_SIGN) {
            atomic_store(&gate->stop, 1ULL);
        }
        (void)munmap(gate, sizeof(*gate));
    }
    if (sus_req_fp != NULL) {
        fclose(sus_req_fp);
    }
    if (sus_pool_fp != NULL) {
        fclose(sus_pool_fp);
    }
    if (pool_inited) {
        sieve_presig_pool_free(&presig_pool);
    }
    if (journal_open) {
        sieve_journal_close(&journal);
    }
    if (eval_fp != NULL) {
        fclose(eval_fp);
    }
    if (test_wave_log_fp != NULL) {
        fclose(test_wave_log_fp);
    }
    if (log_fp != NULL) {
        fclose(log_fp);
    }
    if (mpc_inited) {
        mpc_party_free(&mpc_party);
    }
    if (net_inited) {
        net_free(&net);
    }
    if (states != NULL) {
        for (k_idx = 0U; k_idx < (size_t)Kmax; k_idx++) {
            sieve_online_state_free(&states[k_idx]);
        }
        free(states);
    }
    if (q2_states != NULL) {
        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
            q2_online_state_free(&q2_states[k_idx]);
        }
        free(q2_states);
    }
    if (q2_dealer != NULL) {
        q2_dealer_free(q2_dealer);
        free(q2_dealer);
    }
    if (q2lut_states != NULL) {
        for (k_idx = 0U; k_idx < (size_t)K; k_idx++) {
            q2lut_online_state_free(&q2lut_states[k_idx]);
        }
        free(q2lut_states);
    }
    if (q2lut_dealer != NULL) {
        q2lut_dealer_free(q2lut_dealer);
        free(q2lut_dealer);
    }
    if (q2lut_bundles != NULL) {
        sieve_wipe(q2lut_bundles, (size_t)K * sizeof(*q2lut_bundles));
        free(q2lut_bundles);
    }
    if (q2lut_all_bundles != NULL) {
        if (key != NULL) {
            sieve_wipe(q2lut_all_bundles,
                       key->n * sizeof(*q2lut_all_bundles));
        }
        free(q2lut_all_bundles);
    }
    free(q2lut_wire_blob);
    free(q2_ext);
    free(q2_bundles);
    free(q2_all_bundles);
    free(q2_wire_blob);
    sieve_wipe(packed_t0, sizeof(packed_t0));
    if (key != NULL) {
        sieve_party_key_free(key);
        free(key);
    }
    if (import_sk_buf != NULL) {
        sieve_wipe(import_sk_buf, import_sk_len);
        free(import_sk_buf);
    }
    free(expected_pk_buf);
    free(robust_rx);
    sieve_presig_bundles_free(bundles, cap_presigs);
    free(custom_msg);
    if (tx_r1 != NULL) {
        sieve_wipe(tx_r1, (proto == PARTY_PROTO_QUORUS2)
                              ? (size_t)K * Q2_R1_MSG_BYTES
                          : (proto == PARTY_PROTO_QUORUS2LUT)
                              ? (size_t)K * Q2LUT_R1_MSG_BYTES
                              : (size_t)Kmax * SIEVE_R1_MSG_BYTES +
                                    SIEVE_WAVE_HDR_BYTES);
        free(tx_r1);
    }
    if (tx_r2 != NULL) {
        sieve_wipe(tx_r2, (proto == PARTY_PROTO_QUORUS2)
                              ? (size_t)K * Q2_R2_MSG_BYTES
                          : (proto == PARTY_PROTO_QUORUS2LUT)
                              ? (size_t)K * Q2LUT_R2_MSG_BYTES
                              : (size_t)Kmax * SIEVE_R2_MSG_BYTES);
        free(tx_r2);
    }
    if (tx_r3 != NULL) {
        sieve_wipe(tx_r3, (proto == PARTY_PROTO_QUORUS2)
                              ? (size_t)K * Q2_R3_MSG_BYTES
                          : (proto == PARTY_PROTO_QUORUS2LUT)
                              ? (size_t)K * Q2LUT_R3_MSG_BYTES
                              : (size_t)Kmax * SIEVE_ROBUST_MAX_MSG_BYTES +
                                    SIEVE_WAVE_HDR_BYTES);
        free(tx_r3);
    }
    if (tx_r4 != NULL) {
        sieve_wipe(tx_r4, (size_t)K * Q2_R4_MSG_BYTES);
        free(tx_r4);
    }
    return exit_code;
}
