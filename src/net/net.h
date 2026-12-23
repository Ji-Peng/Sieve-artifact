/*
 * Non-blocking full-mesh TCP (and optional TLS 1.3) round-oriented
 * networking layer for threshold ML-DSA signing. TLS binds certificates
 * to party IDs; plaintext requires an authenticated deployment network.
 */

#ifndef SIEVE_NET_H
#define SIEVE_NET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NET_MAX_PEERS 255U
#define NET_HOST_MAX 256U
#define NET_FRAME_HDR_BYTES 20U
#define NET_MAX_PAYLOAD_BYTES (64U * 1024U * 1024U)
#define NET_DEFAULT_CONNECT_TIMEOUT_MS 15000U
#define NET_DEFAULT_IO_TIMEOUT_MS 30000U
#define NET_WAN_MAX_REGIONS 64U
/*
 * Per-connection resource bounds, so that a flooding peer can neither
 * exhaust memory nor keep a receiver busy past its deadlines: received
 * frames queued per peer (bytes), bytes read per peer and poll pass,
 * notices dispatched per peer and exchange, and bytes queued for sending
 * per peer (admission control; a frame beyond it is not sent).
 */
#define NET_RX_QUOTA_BYTES (2U * NET_MAX_PAYLOAD_BYTES + (1U << 20))
#define NET_RX_READ_BUDGET_BYTES (4U << 20)
#define NET_NOTICE_BUDGET 1024U
#define NET_TX_QUOTA_BYTES (4U * NET_MAX_PAYLOAD_BYTES)
#define NET_FUTURE_FRAMES 8U
/* Slots per peer whose first frame could not be buffered (it was beyond
 * NET_FUTURE_FRAMES or malformed). Such a slot is MALFORMED when read,
 * whatever arrives for it later. A peer that overflows this list has all
 * its later slots MALFORMED: no honest sender runs that far ahead. */
#define NET_LOST_SLOTS 32U
/* Per-slot exchanges and notices queue nothing more to a peer that holds
 * this many unsent bytes; its slots at that peer go missing. */
#define NET_TX_ADMIT_BYTES (4U << 20)
/* A per-slot round stops waiting for its own writes to a connection that
 * accepted no bytes for this long. */
#define NET_TX_STALL_NS 5000000ULL

typedef struct {
    uint8_t party_id;
    char host[NET_HOST_MAX];
    uint16_t port;
} net_peer_info_t;

typedef struct {
    size_t n;
    net_peer_info_t peers[NET_MAX_PEERS];
    /* One-way delay of link [src_idx][dst_idx] in microseconds. */
    uint32_t link_delay_us[NET_MAX_PEERS][NET_MAX_PEERS];
    uint8_t has_link_delay[NET_MAX_PEERS][NET_MAX_PEERS];
} net_config_t;

/*
 * Emulated directed link. A frame of B wire bytes (header plus payload)
 * handed to the link at time t_send is delivered at
 *   start  = max(t_send, busy_until)
 *   busy_until = start + B * 8 / bandwidth_bps
 *   ready  = max(busy_until + max(0, delay_ns + J), last_ready)
 * where J ~ N(0, jitter_ns^2) is drawn from the link's seeded PRNG and the
 * final max keeps per-link FIFO order, as TCP never reorders. A zero
 * bandwidth means no serialisation delay, a zero jitter means J = 0.
 */
typedef struct {
    uint64_t delay_ns;
    uint64_t bandwidth_bps;
    uint64_t jitter_ns;
} net_link_model_t;

typedef struct {
    uint64_t busy_until_ns;
    uint64_t last_ready_ns;
    uint64_t rng_state;
} net_link_state_t;

/*
 * Bandwidth model of the emulated network.
 *
 * NET_BW_NIC (default): every party has one network interface of rate R.
 * All frames a party sends share one egress queue and all frames it
 * receives share one ingress queue; the core network between interfaces
 * adds only the per-link propagation delay and jitter. A frame of B wire
 * bytes handed to the interface at time t_send is delivered at
 *   depart = max(t_send, egress_busy) + B * 8 / R        (egress_busy =
 * depart) arrive = max(depart + max(0, delay_ns + J), last_arrive_on_link)
 *   ready  = max(arrive, ingress_busy + B * 8 / R)        (ingress_busy =
 * ready) where the receiver serves frames in order of `arrive` (ties:
 * lower sender id, then reception order). A frame alone on both interfaces
 * is serialised once (ready = depart + delay); a sender fanning out to m
 * peers or m senders converging on one receiver are serialised m times.
 * Within one round a sender hands its frames to the egress queue in the
 * order self + 1, self + 2, ... (mod n).
 *
 * NET_BW_LINK: every directed link has its own rate-R serialiser (the
 * net_link_model_t equations above), so a party with m peers can send and
 * receive at m * R in aggregate. Kept for comparison.
 */
/* Per-peer network fault reason recorded by round exchange. */
typedef enum {
    NET_FAULT_NONE = 0,
    NET_FAULT_TIMEOUT = 1,
    NET_FAULT_EOF = 2,
    NET_FAULT_TAG = 3,
    NET_FAULT_IO = 4
} net_fault_kind_t;

typedef enum { NET_BW_NIC = 0, NET_BW_LINK = 1 } net_bw_model_t;

/* One rate-limited interface queue (egress or ingress). */
typedef struct {
    uint64_t bandwidth_bps;
    uint64_t busy_until_ns;
} net_nic_queue_t;

/* Process-wide transport I/O counters (see net_io_stats_get). */
typedef struct {
    uint64_t poll_calls, poll_zero, poll_empty, poll_ns;
    uint64_t sleep_calls, sleep_ns;
    uint64_t send_calls, send_eagain, send_bytes;
    uint64_t recv_calls, recv_eagain, recv_bytes;
    uint64_t copy_bytes, move_bytes;
} net_io_stats_t;

void net_io_stats_get(net_io_stats_t *out);
void net_io_stats_reset(void);

typedef struct {
    uint64_t session_id;
    uint32_t attempt_id;
    uint16_t round_id;
} net_round_tag_t;

/*
 * Receive slots of the per-slot round exchange. Per receiver, sender and
 * round, the first arriving message decides the slot: a frame with the
 * round's tag makes it DATA, and a notice that the application records as
 * covering the slot makes it NOTICED. A slot still undecided at the round
 * deadline, or whose sender's stream has ended, is MISSING. Later frames
 * for a decided slot are dropped when they reach the head of the queue.
 */
#define NET_SLOT_UNDECIDED 0U
#define NET_SLOT_DATA 1U
#define NET_SLOT_MISSING 2U
#define NET_SLOT_NOTICED 3U
/* The peer's first frame of the slot was received but could not be kept;
 * the slot is bot and no later frame can fill it. */
#define NET_SLOT_MALFORMED 4U

/*
 * Application hooks of the per-slot exchange. Every hook is optional.
 *   on_notice: called once per notice frame (at most NET_NOTICE_BUDGET
 *     per peer and exchange), in stream order relative to the frames of
 *     the slot being read; the payload is valid only during the call and
 *     must be validated against the receiver's own state. Frames for
 *     later slots are skipped, so a notice behind such a frame is
 *     dispatched first and may decide that later slot even though the
 *     frame arrived earlier. Only a sender that sends a notice covering a
 *     slot it already sent can see this, and honest senders never do; the
 *     receiver's view is then the one in which that sender had sent only
 *     the notice, which first-message-binds already permits.
 *   covered:   returns 1 if every slot of `peer` read under `tag` is
 *     erased by a notice already recorded.
 *   keep:      returns 0 if a frame with tag `frame` and payload length
 *     `len` can no longer be read (a slot already decided or no longer
 *     read, or a tag no slot has), and -1 if its slot is still to be read
 *     but the frame is longer than any legitimate frame of that slot;
 *     both are freed. At most NET_FUTURE_FRAMES frames for later slots
 *     are kept per peer. First arrival decides a slot: when the first
 *     frame of a slot still to be read is freed (keep -1 or beyond
 *     NET_FUTURE_FRAMES), the slot is recorded as lost and is MALFORMED
 *     when read, so that no later frame can fill it.
 */
typedef struct {
    void (*on_notice)(void *arg, size_t peer, const net_round_tag_t *hint,
                      const uint8_t *payload, size_t len);
    int (*covered)(void *arg, size_t peer, const net_round_tag_t *tag);
    int (*keep)(void *arg, size_t peer, const net_round_tag_t *frame,
                size_t len);
    /*
     * decided: returns 1 if the arrived data frame of `peer` decides every
     * slot it carries. A frame may carry several slots (one per attempt);
     * a slot whose part is an erasure marker stays undecided until a
     * covering notice arrives. Until then the exchange keeps the frame and
     * keeps dispatching the peer's notices; at the deadline the frame is
     * delivered as DATA and the application treats the remaining marker
     * parts as missing. NULL: every data frame decides its slots.
     */
    int (*decided)(void *arg, size_t peer, const net_round_tag_t *tag,
                   const uint8_t *payload, size_t len);
    void *arg;
} net_slot_ops_t;

typedef struct {
    net_round_tag_t tag;
    uint64_t payload_bytes_sent;
    uint64_t wire_bytes_sent;
    uint64_t payload_bytes_recv;
    uint64_t wire_bytes_recv;
    uint64_t start_ns;
    uint64_t send_done_ns;
    uint64_t end_ns;
} net_round_stats_t;

typedef struct {
    uint32_t default_delay_ms;
    /* Bandwidth of every emulated link in bit/s (0: unlimited). */
    uint64_t bandwidth_bps;
    /* Standard deviation of the per-frame delay jitter in us (0: none). */
    uint32_t jitter_us;
    /*
     * Additional jitter standard deviation proportional to each link's
     * one-way delay, in parts per million of that delay (0: none). The
     * two jitter terms add up.
     */
    uint32_t jitter_ppm;
    /* Seed of the per-link jitter PRNGs. */
    uint64_t jitter_seed;
    /* Bandwidth model (net_bw_model_t); default NET_BW_NIC. */
    int bw_model;
    /*
     * 0: a frame enters the emulated link when the receiver reads it from
     * the socket. 1: senders stamp every frame with their monotonic clock
     * and the receiver uses that stamp as t_send; valid only when all
     * parties share one clock (one host). The stamp is not counted in the
     * byte counters.
     */
    int sender_clock;
    /*
     * NET_BW_NIC only: path of a file holding the egress queue of this
     * party, shared by every process that maps the same file (NULL: the
     * queue is private to this mesh). Several meshes of one party, such as
     * concurrent online and preprocessing instances, then send through one
     * egress queue of rate `bandwidth_bps`; each mesh keeps its own
     * ingress queue. Requires `sender_clock` (one host, one clock);
     * ignored without a bandwidth limit. A missing file is created
     * zero-filled, which is the state of an idle queue.
     */
    const char *nic_shared_path;
    uint32_t connect_timeout_ms;
    uint32_t io_timeout_ms;
    int enable_tls;
    int tls_insecure_bench;
    const char *tls_cert_file;
    const char *tls_key_file;
    const char *tls_ca_file;
    const char *tls_peers_file;
} net_options_t;

typedef struct net_rx_frame net_rx_frame_t;

typedef struct {
    int fd;
    int peer_eof;
    /*
     * Set when a write to this peer failed because the peer closed the
     * connection (EPIPE or ECONNRESET). Later frames to it are dropped;
     * whatever the peer sent before closing is still read and delivered,
     * and the end of its stream is reported by the read side.
     */
    int tx_closed;
    uint8_t party_id;
    /* Model of the incoming link from this peer. */
    net_link_model_t link;
    net_link_state_t link_state;

    uint8_t *tx_buf;
    size_t tx_cap;
    size_t tx_pos;
    size_t tx_len;

    uint8_t *rx_raw;
    size_t rx_cap;
    size_t rx_off;
    size_t rx_len;

    net_rx_frame_t *rx_head;
    net_rx_frame_t *rx_tail;
    net_rx_frame_t *delivered;
    /* Bytes held by queued received frames. */
    size_t rx_queued;
    /* Slots whose first frame was received but dropped (see
     * NET_LOST_SLOTS); `lost_overflow` marks every later slot lost. */
    net_round_tag_t lost[NET_LOST_SLOTS];
    size_t n_lost;
    int lost_overflow;

    uint64_t payload_bytes_sent;
    uint64_t wire_bytes_sent;
    uint64_t payload_bytes_recv;
    uint64_t wire_bytes_recv;

    void *ssl;
} net_peer_conn_t;

typedef struct {
    size_t n;
    size_t self_idx;
    uint8_t self_id;
    int listen_fd;
    uint32_t connect_timeout_ms;
    uint32_t io_timeout_ms;
    int tls_active;
    int tls_insecure_bench;
    int tls_has_ca;
    int tls_has_pins;
    uint8_t tls_self_spki[32];
    uint8_t tls_peer_spki_valid[NET_MAX_PEERS];
    uint8_t tls_peer_spki[NET_MAX_PEERS][32];
    uint8_t tls_conn_spki_seen[NET_MAX_PEERS];
    uint8_t tls_conn_spki[NET_MAX_PEERS][32];
    int sender_clock;
    int emu_muted;
    /* Omission mode: a peer that times out, closes its connection, sends
     * a frame with a different round tag or fails at the socket level is
     * marked faulty; it then counts as silent (NULL, length 0) in this and
     * every later round instead of failing the round. */
    int omit_faulty;
    /* Hooks of the per-slot exchange (net_set_slot_ops). */
    net_slot_ops_t slot_ops;
    int has_slot_ops;
    /* Frames freed because their slot was decided or no longer read. */
    uint64_t dropped_frames;
    /* Frames refused by the send quota and notices beyond the budget. */
    uint64_t quota_drops;
    /* Notice traffic (also included in the totals), never reset. */
    uint64_t notice_payload_sent;
    uint64_t notice_wire_sent;
    uint64_t notice_payload_recv;
    uint64_t notice_wire_recv;
    /* Largest payload accepted from a peer (0: NET_MAX_PAYLOAD_BYTES). */
    size_t max_rx_payload;
    uint8_t faulty[NET_MAX_PEERS];
    uint8_t fault_kind[NET_MAX_PEERS];
    uint8_t last_fault_kind[NET_MAX_PEERS];
    void *ssl_ctx_server;
    void *ssl_ctx_client;

    /* Interface model (NET_BW_NIC only). */
    int bw_model;
    net_nic_queue_t egress;
    net_nic_queue_t ingress;
    /* Shared egress queue (net_options_t.nic_shared_path) or NULL. */
    void *nic_shared;
    /* Frames received but not yet served by the ingress queue, sorted by
     * emulated arrival time. */
    net_rx_frame_t **ingress_pend;
    size_t ingress_len;
    size_t ingress_cap;
    uint64_t ingress_seq;
    uint64_t ingress_last_arrive_ns;
    /* Frames read from a socket only after a frame with a later arrival
     * time had been served (each is served at once, slightly late). */
    uint64_t ingress_late_frames;

    net_peer_info_t peers_info[NET_MAX_PEERS];
    net_peer_conn_t peers[NET_MAX_PEERS];

    uint64_t total_payload_sent;
    uint64_t total_wire_sent;
    uint64_t total_payload_recv;
    uint64_t total_wire_recv;
    net_round_stats_t last_round;
} net_ctx_t;

/* Monotonic wall-clock timestamp in nanoseconds. */
uint64_t net_now_ns(void);

/* Populate `opts` with default timeouts, zero artificial delay, unlimited
 * bandwidth, no jitter, receiver-side link entry, and plain TCP. */
void net_options_default(net_options_t *opts);

/*
 * Parse a static peer configuration file.
 * Non-empty, non-comment lines have one of two forms:
 *   <party_id> <host> <port>
 *   delay <src_party_id> <dst_party_id> <one_way_ms>
 * where <one_way_ms> may have a fractional part (microsecond resolution).
 * Returns 0 on success, -1 on syntax or validation error.
 */
int net_config_load(net_config_t *cfg, const char *path);

/* Find the 0-based peer index of `party_id` in `cfg`, or -1 if absent. */
int net_config_find_party(const net_config_t *cfg, uint8_t party_id);

/*
 * Load a geo-distributed round-trip-time matrix and set the one-way delay
 * of every directed link in `cfg` to half the round-trip time between the
 * regions of its end points, replacing any `delay` rules. Party `id` sits
 * in region (id - 1) mod R (round-robin). Same-region links use the
 * diagonal entry. CSV format, '#' starts a comment:
 *   region,<name_1>,...,<name_R>
 *   <name_1>,<rtt_ms_11>,...,<rtt_ms_1R>
 *   ...
 *   <name_R>,<rtt_ms_R1>,...,<rtt_ms_RR>
 * The matrix must be symmetric with rows in header order. If `region_out`
 * is non-NULL, `region_out[i]` receives the region index of peer i.
 * Returns the number of regions R >= 1, or -1 on error.
 */
int net_config_apply_wan_matrix(net_config_t *cfg, const char *path,
                                size_t *region_out);

/* Return 1 if every host in `cfg` is a loopback address, 0 otherwise. */
int net_config_is_loopback(const net_config_t *cfg);

/* Initialise the state of the directed link `src_id` -> `dst_id`. */
void net_link_state_init(net_link_state_t *st, uint64_t seed,
                         uint8_t src_id, uint8_t dst_id);

/*
 * Apply the link model to a frame of `wire_bytes` handed to the link at
 * `t_send_ns`; update `st` and return the delivery time in ns.
 */
uint64_t net_link_deliver_ns(const net_link_model_t *m,
                             net_link_state_t *st, uint64_t t_send_ns,
                             uint64_t wire_bytes);

/* Serialisation time of `wire_bytes` at `bps` in ns, rounded up (0 if
 * `bps` is 0). */
uint64_t net_ser_ns(uint64_t wire_bytes, uint64_t bps);

/*
 * Egress queue: a frame of `wire_bytes` handed to the interface at `t_ns`
 * departs (last bit sent) at max(t_ns, busy) + ser; returns that time and
 * advances the queue. With zero bandwidth it returns `t_ns`.
 */
uint64_t net_nic_egress_ns(net_nic_queue_t *q, uint64_t t_ns,
                           uint64_t wire_bytes);

/*
 * Ingress queue: a frame whose last bit would reach an idle interface at
 * `arrive_ns` is received at max(arrive_ns, busy + ser); returns that time
 * and advances the queue. Frames must be fed in order of arrival. With
 * zero bandwidth it returns `arrive_ns`.
 */
uint64_t net_nic_ingress_ns(net_nic_queue_t *q, uint64_t arrive_ns,
                            uint64_t wire_bytes);

/*
 * Initialize `net` for `self_id` from `cfg` and `opts` (if `opts` is NULL,
 * defaults are used) and establish the full TCP (and optional TLS 1.3)
 * mesh:
 *   - Higher party IDs accept inbound connections from lower party IDs.
 *   - Lower party IDs initiate outbound connections to higher party IDs
 * with automatic non-blocking retries until `connect_timeout_ms`.
 *   - Configures TCP_NODELAY, 1 MiB socket send/receive buffers, and
 *     O_NONBLOCK on every peer socket.
 * Returns 0 on success, -1 on error.
 */
int net_init_mesh(net_ctx_t *net, const net_config_t *cfg, uint8_t self_id,
                  const net_options_t *opts);

/* Override the incoming one-way artificial delay (ms) from `peer_idx`. */
int net_set_peer_delay_ms(net_ctx_t *net, size_t peer_idx,
                          uint32_t delay_ms);

/* Replace the model of the incoming link from `peer_idx`. */
int net_set_peer_link(net_ctx_t *net, size_t peer_idx,
                      const net_link_model_t *link);

/*
 * While `muted` is non-zero, frames sent by this party bypass the link
 * emulation at their receivers (no delay, no serialisation, no jitter, no
 * effect on the link clocks). Used for phases outside the measurement,
 * such as trusted-dealer distribution. Since the sender marks each frame,
 * a frame is never muted or delayed by mistake when parties switch at
 * slightly different times.
 */
void net_set_emulation_muted(net_ctx_t *net, int muted);

/*
 * Enable (1) or disable (0) omission mode for later rounds and barriers.
 * Used by protocols that tolerate silent or deviating peers (robust
 * signing); peers marked faulty stay faulty.
 */
void net_set_omit_faulty(net_ctx_t *net, int on);

/*
 * Install (or with NULL remove) the per-slot hooks. While installed,
 * every exchange, including barriers, dispatches notice frames in stream
 * order and frees frames that `keep` rejects; a legacy exchange still
 * fails on any other frame with a foreign tag.
 */
void net_set_slot_ops(net_ctx_t *net, const net_slot_ops_t *ops);

/*
 * Queue one notice frame (payload of SIEVE_NOTICE_BYTES) to every peer
 * selected by `mask` (NULL: all peers) and try to write it at once
 * without waiting for any peer. A queued notice precedes every frame
 * queued after it on the same connection; the rest is written by later
 * exchanges or net_flush.
 */
int net_queue_notice(net_ctx_t *net, const net_round_tag_t *hint,
                     const uint8_t *payload, size_t len,
                     const uint8_t *mask);

/*
 * Largest frame payload accepted from any peer (0: NET_MAX_PAYLOAD_BYTES).
 * A larger frame is refused on its header and ends that peer's stream.
 */
void net_set_max_payload(net_ctx_t *net, size_t max_payload);

/* Write queued frames until the net_now_ns time `until_ns`, sleep, and
 * spin through its last `spin_ns`; reads nothing. Spinning keeps the
 * waking party's start precise; a long spin also keeps the CPU from idle
 * states whose exit latency would otherwise delay the first round. */
void net_idle_until(net_ctx_t *net, uint64_t until_ns, uint64_t spin_ns);

/* Bytes queued for peer slot `idx` and not yet written. */
size_t net_tx_backlog(const net_ctx_t *net, size_t idx);

/*
 * Write every queued frame, waiting at most `timeout_ms`, without reading
 * or waiting for any peer message. Returns 0 if everything was written
 * (or dropped because the peer closed), -1 otherwise.
 */
int net_flush(net_ctx_t *net, uint32_t timeout_ms);

/* 1 if peer slot `idx` has been marked faulty in omission mode. */
int net_peer_is_faulty(const net_ctx_t *net, size_t idx);

/*
 * Return the fault reason recorded for peer slot `idx` in the most recent
 * round (or its sticky omission reason if marked faulty earlier).
 */
net_fault_kind_t net_peer_fault_kind(const net_ctx_t *net, size_t idx);

/* Human-readable label for `kind` ("none", "timeout", "eof", "bad-tag",
 * "io-error"). */
const char *net_fault_kind_name(net_fault_kind_t kind);

/* Update the per-round I/O deadline (ms) for subsequent exchanges. */
void net_set_io_timeout_ms(net_ctx_t *net, uint32_t timeout_ms);

/*
 * Derive a default per-round deadline in milliseconds from `net`'s
 * configured link delays, jitter, and bandwidth:
 *   2 * max_one_way_delay + serialization_bound(max_round_wire_bytes) +
 * 200 ms.
 */
uint32_t net_derive_round_timeout_ms(const net_ctx_t *net,
                                     size_t max_round_wire_bytes);

/* Close all sockets, free buffers and TLS contexts, and zero `net`. */
void net_free(net_ctx_t *net);

/* Reset cumulative byte counters on `net`. */
void net_reset_counters(net_ctx_t *net);

/*
 * Execute one synchronous communication round identified by `tag`:
 *   - For each peer `p != self_idx` selected by `send_mask` (NULL means
 * all peers != self_idx), sends `send_bufs[p][0..send_lens[p]-1]` framed
 * with 20-byte length + (session_id, attempt_id, round_id, sender_id)
 * header.
 *   - For each peer `p != self_idx` selected by `recv_mask` (NULL means
 * all peers != self_idx), receives one frame matching `tag`, enforcing any
 *     configured per-link user-space one-way delay before delivery, and
 * writes read-only payload pointers and lengths to `recv_bufs_out[p]` and
 *     `recv_lens_out[p]`.
 *   - Drives all socket reads and writes concurrently with non-blocking
 * poll().
 *   - Records per-round byte counters and monotonic timestamps into
 *     `net->last_round` (and `*stats_out` if non-NULL).
 * Returns 0 on success, -1 on I/O error, timeout, or tag mismatch.
 */
int net_round_exchange(net_ctx_t *net, const net_round_tag_t *tag,
                       const uint8_t *send_mask,
                       const uint8_t *const *send_bufs,
                       const size_t *send_lens, const uint8_t *recv_mask,
                       const uint8_t **recv_bufs_out,
                       size_t *recv_lens_out,
                       net_round_stats_t *stats_out);

/*
 * Per-slot variant of net_round_exchange. Peers marked faulty by legacy
 * exchanges are read and written as usual; only a closed stream makes a
 * slot missing at once. `deadline_ns` is the absolute
 * deadline of the round on the net_now_ns clock (0: the round start plus
 * the I/O timeout); a caller that chains rounds passes deadlines fixed in
 * advance, so that completing a round early never moves a later deadline.
 * Frames that reached this party's socket before the deadline are read
 * once more before undecided slots are judged. Never fails because of a
 * peer:
 * for every peer selected by `recv_mask` it writes the slot state to
 * `slot_out[p]` (NET_SLOT_DATA with the payload in `recv_bufs_out[p]`,
 * otherwise NULL and length 0). The exchange returns as soon as every
 * read slot is decided and every frame is written, and at the latest at
 * the deadline, when undecided slots become MISSING and unwritten bytes
 * stay queued. Returns -1 only on local errors.
 */
int net_round_exchange_slots(
    net_ctx_t *net, const net_round_tag_t *tag, uint64_t deadline_ns,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint8_t *slot_out, net_round_stats_t *stats_out);

/* Per-slot variant of net_round_broadcast; the own slot is DATA. */
int net_round_broadcast_slots(net_ctx_t *net, const net_round_tag_t *tag,
                              uint64_t deadline_ns,
                              const uint8_t *send_mask,
                              const uint8_t *send_buf, size_t send_len,
                              const uint8_t *recv_mask,
                              const uint8_t **recv_bufs_out,
                              size_t *recv_lens_out, uint8_t *slot_out,
                              net_round_stats_t *stats_out);

/*
 * Broadcast helper for rounds where every selected recipient receives the
 * same payload `send_buf[0..send_len-1]`. Also populates
 * `recv_bufs_out[net->self_idx] = send_buf` and
 * `recv_lens_out[net->self_idx] = send_len` (without counting loopback
 * bytes) when `recv_bufs_out` and `recv_lens_out` are non-NULL.
 */
int net_round_broadcast(net_ctx_t *net, const net_round_tag_t *tag,
                        const uint8_t *send_mask, const uint8_t *send_buf,
                        size_t send_len, const uint8_t *recv_mask,
                        const uint8_t **recv_bufs_out,
                        size_t *recv_lens_out,
                        net_round_stats_t *stats_out);

/*
 * Zero-delay all-to-all synchronization barrier across all `n` peers.
 * Frames sent by `net_barrier` bypass artificial link delay even if read
 * while a peer is finishing the preceding round, and do not increment
 * cumulative payload/wire counters.
 */
int net_barrier(net_ctx_t *net, uint64_t barrier_id);

/* Return 1 if built with OpenSSL TLS 1.3 support, 0 otherwise. */
int net_tls_supported(void);

/*
 * Compute the 32-byte SHA-256 digest of the DER-encoded
 * SubjectPublicKeyInfo of the X.509 certificate in `cert_pem_path`.
 * Returns 0 on success, -1 on error or when built without TLS support.
 */
int net_tls_cert_spki_sha256(const char *cert_pem_path,
                             uint8_t out_sha256[32]);

/*
 * Return the negotiated TLS key-exchange group name for peer slot
 * `peer_idx`, or NULL if TLS is inactive or `peer_idx` is invalid.
 */
const char *net_tls_peer_group_name(const net_ctx_t *net, size_t peer_idx);

/*
 * Return the peer TLS handshake signature algorithm name for peer slot
 * `peer_idx`, or NULL if TLS is inactive, unauthenticated, or invalid.
 */
const char *net_tls_peer_sigalg_name(const net_ctx_t *net,
                                     size_t peer_idx);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_NET_H */
