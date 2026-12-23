# Emulated wide-area network

The parties run as separate processes connected by TCP over the loopback
interface. The network layer (`src/net/`) delays every received frame in
user space according to a model of the directed link it travelled on, so no
kernel queueing discipline or elevated privileges are needed.

## Network model

Each directed link `j -> i` has a one-way propagation delay `d` and a jitter
standard deviation `s`; `J ~ N(0, s^2)` is drawn from a per-link PRNG seeded
by the run seed and the link end points. The bandwidth `R` (bit/s) is
applied by one of two models; `B` is the frame size in wire bytes (20-byte
header plus payload).

**Interface model (`--bw-model nic`, default).** Every party has one network
interface of rate `R`. All frames a party sends share one egress queue, all
frames it receives share one ingress queue, and the network between
interfaces only adds the link delay and jitter (a non-blocking core). A frame
handed to the interface at `t_send` is delivered at

```
depart = max(t_send, egress_busy) + B * 8 / R     # egress_busy = depart
arrive = max(depart + max(0, d + J), last_arrive) # per link, never reorders
ready  = max(arrive, ingress_busy + B * 8 / R)    # ingress_busy = ready
```

The receiver serves frames in order of `arrive` (ties: lower sender id, then
reception order). A single flow is serialised once (`ready = depart + d`);
a party sending one frame to each of `m` peers needs `m * B * 8 / R` on its
egress, and `m` frames converging on one receiver need as long on its
ingress. Within one round a party hands its frames to the egress queue in the
order `self + 1, self + 2, ...` (mod `n`), so in an all-to-all round no
ingress queue builds up and the round takes `(n - 1) * B * 8 / R + d`. The
sender computes `depart` and transmits it as the frame's stamp. A frame
read from a socket only after a frame with a later arrival time was already
served is counted in `ingress_late_frames` (WAN CSVs) and served at once;
the receiver drains its sockets before serving to keep this at zero.

**Per-link model (`--bw-model link`).** Every directed link has its own
serialiser of rate `R`, so a party with `m` peers can send and receive at
`m * R` in aggregate:

```
start      = max(t_send, busy_until)        # FIFO queue behind earlier frames
busy_until = start + B * 8 / R              # serialisation on the link
ready      = max(busy_until + max(0, d + J), last_ready)
```

with `last_ready` the delivery time of the previous frame on the same link.

When all parties run on one host, senders stamp each frame with the shared
monotonic clock (`t_send`, or `depart` in the interface model); otherwise
the link is entered when the receiver reads the frame, and the interface
model transmits the egress queueing delay instead of an absolute time. The
stamp is not counted in the reported bytes. Barriers and phases outside the
measurement (trusted-dealer distribution) bypass the emulation and the
queues. TCP congestion-window dynamics, packet loss and TCP/IP header
overhead are not modelled.

## Region matrix

`aws7_rtt.csv` lists round-trip times in ms between seven AWS regions, in the
order N. Virginia (us-east-1), Frankfurt (eu-central-1), Tokyo
(ap-northeast-1), Oregon (us-west-2), Singapore (ap-southeast-1), Sydney
(ap-southeast-2), Mumbai (ap-south-1). Party `i` sits in region
`(i - 1) mod 7`, so `n = 3` spans the first three regions and from `n = 8` on
several parties share a region. Each link gets half the round-trip time of its
two regions.

Source: the off-diagonal entries are the measured median round-trip times
between c7i.xlarge instances in these regions reported in Table 7 of
A. Bienstock, L. de Castro, A. Polychroniadou, A. Shah, A. Takahashi,
"Quorus 2.0: Practical and Scalable Threshold Signature Scheme for
NIST-Standardized ML-DSA", Cryptology ePrint Archive, Paper 2026/3044
(version of 2026-11-25), https://eprint.iacr.org/2026/3044 (accessed
2026-11-29). They range from 60 ms (N. Virginia - Oregon) to 248 ms
(Frankfurt - Sydney). The same source states that parties in the same region
are at most 3 ms apart; the diagonal uses this bound (3 ms round trip).
The same table reports 0.8 to 4.4 Gbit/s for a single TCP connection between
these regions; the default interface bandwidth of 1 Gbit/s is at the low end
of this range, and 100 Mbit/s is a constrained setting.

File format: a header `region,<name_1>,...,<name_R>` followed by one row per
region in header order, `<name_k>,<rtt_k1>,...,<rtt_kR>`; the matrix must be
symmetric; `#` starts a comment.

## Usage

```bash
# one configuration
./scripts/run_local.sh -p 44 -n 7 -r 20 \
    --wan-matrix scripts/wan/aws7_rtt.csv --bandwidth 1000 [--jitter 2]
# full sweep: n = 3, 5, 7, 15, 31, 63, 127 at 1000 and 100 Mbit/s
./scripts/run_eval.sh --wan [--bandwidths "1000 100"] [--jitter <ms>] [--prep-wan]
```

`sieve_party` accepts `--wan-matrix <file>`, `--bandwidth <Mbit/s>`,
`--bw-model <nic|link>`, `--jitter <ms>` and `--jitter-frac <f>` (jitter standard deviation equal to
the fraction `f` of each link's one-way delay; adds to `--jitter`); without
them the behaviour is unchanged (uniform or per-link `delay` rules from the
peer configuration, unlimited bandwidth, no jitter).

`run_eval.sh --wan` also takes `--jitter-frac <f>`, `--online <abort|a3|b5>`
(robust online modes A3 with `t = (n-1)/4` and B5 with `t = (n-1)/3`;
their presignatures come from unmeasured on-demand preprocessing) and
`--skip-prep` and `--bw-model`. The WAN CSVs report the mean, median, 25th,
75th, 90th and 95th percentile of the end-to-end latency per signature
(including rejected attempts), and per-party bytes and CPU time.

## Baselines

`baselines/run_baselines.sh --wan` runs Beskar (`baselines/beskar.patch`)
and Mithril (`baselines/mithril-netbench/main.go`) under the same network
models and region placement (party `i` in region `(i - 1) mod 7`), with the
same `--bandwidths`, `--bw-model`, `--jitter` and `--jitter-frac` options.
Their senders stamp every round message with the shared monotonic clock
(the egress departure time in the interface model, computed in the same
peer order); set-up and barrier messages bypass the emulation. Their wire bytes are the encoded protocol messages (Beskar: one
gob envelope per libp2p stream; Mithril: a 13-byte frame header plus
payload).
