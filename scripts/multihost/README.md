# Multi-Host Evaluation Runner

`scripts/multihost/mh.sh` runs Sieve, Quorus 2.0, Beskar, and Mithril across separate hosts over a real network (or on a single machine via the `local` transport) with user-space WAN emulation disabled. It uses only bash and the Python 3 standard library.

## Host Table (`hosts.tsv`)

Each non-comment line maps one party to a host, public address, and TCP port:

```tsv
# party_id	ssh_target	public_ip	listen_port	[region]
1	user@198.51.100.1	198.51.100.1	19001	us-east-1
2	user@198.51.100.2	198.51.100.2	19001	eu-central-1
3	user@198.51.100.3	198.51.100.3	19001	ap-northeast-1
```

- `party_id` values are contiguous `1..n`.
- `ssh_target` is an SSH destination (or an SSH config alias). Setting `ssh_target` to `local` executes commands directly with `bash` and copies files locally without invoking `ssh` or `scp`.
- Multiple parties may share one `ssh_target` with distinct `listen_port` values; the host launcher pins each party to its own physical core with `taskset` whenever enough physical cores are available.
- The optional fifth column `region` sets the row and column labels in `rtt_measured.csv` (defaulting to `site_1`, `site_2`, ... in first-appearance order of distinct hosts).
- Every host's firewall or security group must allow inbound TCP on each `listen_port` listed for that host from all other hosts.
- The driver opens many short ssh/scp connections to each host. Enable connection multiplexing for the hosts (`ControlMaster auto`, `ControlPath`, `ControlPersist` in the ssh client configuration): bursts of new connections may otherwise be reset by network middleboxes. A launch whose ssh connection fails (exit status 255, nothing executed) is retried up to three times.

### Socket Binding and NAT Traversal

`mh.sh` saves a canonical `peers.conf` with public IP addresses in `<outdir>/<point>/peers.conf`. On each host, it stages a per-party `peers_<id>.conf` where:

- The party's own entry binds to `0.0.0.0` (or `::` for IPv6, or the loopback address unchanged when `public_ip` is loopback), so cloud instances behind 1:1 NAT do not fail `bind()` on a public address not present on the local interface.
- Peers sharing the same `ssh_target` connect via `127.0.0.1` (avoiding NAT hairpinning), while peers on different hosts connect via `public_ip`.

## Usage

### 1. Build and Test on Every Host (`push`)

Create a source archive from the repository (for example `git archive --format=tar.gz -o sieve-src.tar.gz HEAD`) and push it to all distinct hosts:

```bash
./scripts/multihost/mh.sh push hosts.tsv sieve-src.tar.gz \
    --remote-dir sieve-mh-work \
    --out out/binaries.sha256
```

`push` copies the tarball to every distinct host, unpacks it, configures a `Release` build with `-march=x86-64-v4` (preferring `gcc-13` if installed, otherwise `gcc`, and `Ninja` if installed, otherwise `Unix Makefiles`), builds all targets, runs `ctest -R 'test_net|test_sched'` once per host, records `sha256sum` of `sieve_party_{44,65,87}` and `sieve_dealer_{44,65,87}`, and exits with an error if any binary digest differs between hosts.

### 2. Generate Key Shares and Presignature Pools (`deal`)

```bash
./scripts/multihost/mh.sh deal hosts.tsv \
    --param 65 -n 7 -t 3 -K 11 --seed 20261201 --pool 200 \
    --pool-name p65_n7_s1 --remote-dir sieve-mh-work
```

`sieve_dealer` derives all key shares and presignatures deterministically from `--seed` via SHAKE256, producing byte-identical `pk.bin` and `party_<id>.bin` files on every host for equal seeds. `deal` runs `sieve_dealer` on every distinct host with the same `--seed`, deletes all `party_*.bin` bundles not owned by that host, and verifies that `pk.bin` has the same SHA-256 digest on every host.

### 3. Measure Inter-Host RTT Matrix (`rtt`)

```bash
./scripts/multihost/mh.sh rtt hosts.tsv \
    --samples 50 --out out/rtt_measured.csv --detail out/rtt_detail.json \
    --remote-dir sieve-mh-work
```

`rtt` runs a lightweight Python TCP echo server (`rtt_probe.py`, `TCP_NODELAY`) on each distinct host's first `listen_port` (or `--port <port>`), measures 50 round-trip samples after 2 warmup exchanges for every directed pair of distinct hosts, symmetrizes off-diagonal medians as `(med(i->j) + med(j->i)) / 2`, and writes `rtt_measured.csv` in the same CSV format as `scripts/wan/aws7_rtt.csv`.

### 4. Run Sieve (`run`) and Quorus 2.0 (`quorus2`)

Options may be passed in a JSON or `key=value` config file, as CLI flags, or both (CLI flags override config entries):

```bash
# Sieve all-to-all release
./scripts/multihost/mh.sh run hosts.tsv \
    --outdir out --point mh_65_n7_all_balanced \
    --param 65 --reps 20 --online abort --profile balanced --release all \
    --pool-name p65_n7_s1 --remote-dir sieve-mh-work

# Sieve leader-fallback release (--leader-only-r3)
./scripts/multihost/mh.sh run hosts.tsv \
    --outdir out --point mh_65_n7_leader_balanced \
    --param 65 --reps 20 --online abort --profile balanced --release leader \
    --pool-name p65_n7_s1 --remote-dir sieve-mh-work

# Quorus 2.0 online baseline (reuses key shares or deals a 0-presig key bundle)
./scripts/multihost/mh.sh quorus2 hosts.tsv \
    --outdir out --point mh_q2_65_n7_all \
    --param 65 --reps 20 --release all --seed 20261201 --remote-dir sieve-mh-work
```

All hosts launch concurrently via `nohup` (so TCP mesh handshakes finish well inside the 15 s connect timeout). Each party runs with WAN emulation off (`--delay-ms 0`, `--bw-model link`, no `--wan-matrix`, no `--bandwidth`, no `--jitter`), `--round-timeout-ms 10000` (overriding the 200 ms zero-delay default in `net_derive_round_timeout_ms`), `--bench-reuse-pool`, request notices, per-request start barriers, and (for Sieve) `--r1-header shared`, `--profile <prof>`, `--verify-kappa 256`, `--verify-levels 2`, and `--replenish`.

After all parties exit, `mh.sh` fetches `party_<id>.eval.csv`, `party_<id>.sig.csv`, `party_<id>.rss`, logs, `pk.bin`, and signature files into `<outdir>/<point>/`. It verifies every signature against `pk.bin` and the session message (`SHAKE256("SIEVE-SIGN-MSG01" || LE64(sig_idx))[:32]`) using `tests/fips204_ref_verifier.py`, checks byte-for-byte equality across all `party_<id>.sigs` when `release == all`, writes `sigs.sha256` and `verify.txt`, and records the point in `<outdir>/manifest.tsv`.

### 5. Multi-Host Go Baselines (`push-baselines`, `beskar`, `mithril`)

Both Beskar and Mithril accept peer addresses and disable emulated link delays when `-delay-ms=0` and no WAN/bandwidth/jitter flag is passed (`emuOn == false`):

```bash
# Build static Go binaries locally (CGO_ENABLED=0 GOAMD64=v4) and copy to hosts
./scripts/multihost/mh.sh push-baselines hosts.tsv --only all --goamd64 v4 --remote-dir sieve-mh-work

# Beskar (ML-DSA-44 only, K = 8, leader-only R3)
./scripts/multihost/mh.sh beskar hosts.tsv --outdir out --reps 20 --remote-dir sieve-mh-work

# Mithril (2 <= n <= n* <= 6, ML-DSA-44/65/87)
./scripts/multihost/mh.sh mithril hosts.tsv --outdir out --param 65 --n-star 3 --reps 20 --remote-dir sieve-mh-work
```

For Beskar, `mh.sh` starts parties sequentially, reads each party's libp2p multiaddr from `-addr-file`, rewrites its IP and port to `<public_ip>:<listen_port>` (or `127.0.0.1` for same-host peers), and passes the accumulated `-connect` list to the next party.

### 6. Aggregate and Analyze Results (`aggregate`, `analyze_real.py`)

```bash
./scripts/multihost/mh.sh aggregate out/multihost_sign.csv --rtt out/rtt_measured.csv out

python3 scripts/multihost/analyze_real.py \
    --results-dir out \
    --rtt out/rtt_measured.csv \
    --emul-csv results/csv/wan_paired_sign.csv \
    --out-dir out/analysis
```

`aggregate.py` produces one CSV row per configuration with the `wan_final_sign.csv` column schema, appended with per-party local-interval latency columns (`lat_local_*`) and `clock_note`, and copies `rtt_measured.csv` next to the output CSV. `analyze_real.py` compares Pass A (`rA_*`, `net.ipv4.tcp_slow_start_after_idle = 1`) and Pass B (`rB_*`, `0`) against an optional emulated-WAN CSV (`--emul-csv`), writing `summary_table.csv`, `bracket_analysis.csv`, `tcp_analysis.csv`, `verification_audit.csv`, and `report.md` under `--out-dir`.

## What Is Measured and Multi-Host Latency Semantics

### Absence of Shared-Clock Frame Stamps

With WAN emulation off (`--delay-ms 0`, no `--wan-matrix`, no `--bandwidth`, no `--jitter`, no `--jitter-frac`), `sieve_party` sets `wan_emulation = 0` and `net_opts.sender_clock = 0`. Passing `--bw-model link` ensures `src/net/net.c` sets neither `NET_FLAG_TSTAMP` nor `NET_FLAG_RELSTAMP`: no 8-byte emulation timestamp is sent on the wire, every received frame is marked ready at the receiver's local `arrival_ns` immediately, and the NIC ingress queue is bypassed. No protocol or transport code path compares clocks across hosts. Likewise, Beskar and Mithril skip timestamp-based sleep delays whenever `emuOn == false`.

### Emulator-Matching Latency via Synchronized `CLOCK_REALTIME`

Without `--t0-base`, every signing request `k` in Sieve, Quorus 2.0, and Mithril begins with an all-to-all TCP synchronization barrier (`net_barrier` / `m.barrier`). Over a heterogeneous WAN, parties exit that barrier at different physical instants (differing by up to one one-way delay): an early-exiting party starts its local timer earlier and waits during Round 1 for the late-exiting party, inflating all-to-all local intervals, while a late-exiting leader starts its local timer after fast peers have already dispatched Round 1, under-reporting leader-release local intervals.

To match the emulated WAN definition on multi-host runs whose `CLOCK_REALTIME` clocks are synchronized (for example via `chrony` to the cloud time service), `sieve_party` (both Sieve and `--protocol quorus2`) and `baselines/mithril-netbench/main.go` record `CLOCK_REALTIME` timestamps in nanoseconds (`req_t0_real_ns`, `req_t1_real_ns`) at the exact start and end of each request's measured interval:

- **Sieve**: `req_t0_real_ns` is sampled right alongside `req_t0` (immediately after leaving `net_barrier`), and `req_t1_real_ns` right alongside `req_t1` (when the signature or leader done status is complete).
- **Quorus 2.0**: `req_t0_real_ns` is sampled at the first batch's `snap_begin` (immediately after the dealer batch's closing barrier), and `req_t1_real_ns` at the final batch's `snap_accum` minus any intermediate excluded `run_one_q2_dealer_batch` pauses, matching `sign_acc.wall_ns` for both single-batch and multi-batch requests.
- **Mithril**: `req_t0_real_ns` and `req_t1_real_ns` record `wallStart.UnixNano()` (immediately after `m.barrier`) and `wallEnd.UnixNano()` (upon verification of the accepted attempt).

When `req_t0_real_ns` and `req_t1_real_ns` are present at every party, `aggregate.py` computes the emulator-matching per-request latency from the moment the **last** party leaves the start barrier to completion:

$$\text{lat\_req}(k) = \frac{t_{1,\text{done}}(k) - \max_{i} \text{req\_t0\_real\_ns}(i, k)}{10^6},$$

where $t_{1,\text{done}}(k)$ is $\max_{i} \text{req\_t1\_real\_ns}(i, k)$ for all-to-all release (Sieve, Quorus 2.0, Mithril) and $\text{req\_t1\_real\_ns}(1, k)$ at party 1 for leader-only release.

`aggregate.py` also reports:

- **`lat_local_*` (`mean`, `median`, `p95`, `p99`, `max`)**: the per-party local-monotonic interval statistic ($\max_i \text{req\_latency\_ms}(i, k)$ for all-to-all and Mithril; $\text{req\_latency\_ms}(1, k)$ for leader release), kept alongside `lat_req_*` for direct comparison.
- **`start_spread_median_ms`, `start_spread_max_ms`**: per-request barrier exit spread $(\max_i \text{req\_t0\_real\_ns}(i, k) - \min_i \text{req\_t0\_real\_ns}(i, k)) / 10^6$ across all parties.
- **`clock_note`**: best-effort `chronyc tracking` offset/dispersion summary across hosts (or `single-host` on a single host).

### Beskar Batch Timing

In Beskar (`baselines/beskar.patch`), there is no all-to-all start barrier before signing: after collecting preprocessing `MsgAck` replies, the leader unilaterally initiates every batch by broadcasting `MsgStart` and immediately starting its local timer (`started := time.Now()` inside `runSessionsEval`), while non-leaders only react upon receiving `MsgStart` (`case MsgStart:`). Because only the leader initiates and finalizes each batch, the leader's local `wall_ms` already measures the end-to-end batch latency without barrier exit skew, so `beskar.patch` is left unchanged (`lat_req_*` equals `lat_local_*` and `clock_note` is `leader-initiated`).

## Limits

- **Benchmark mode**: `mh.sh` passes `--bench-reuse-pool` (disabling durable reservation journaling) and uses the per-request start barrier (no `--t0-base` agreed schedule), matching the emulated WAN sweep configuration rather than crash-safe production deployment.
- **Transport security**: `mh.sh` runs over plain TCP by default; post-quantum mutual TLS 1.3 (`X25519MLKEM768` key exchange, `ML-DSA-65` certificates, AES-GCM records) requires building against OpenSSL $\ge 3.5$ (`scripts/build_openssl.sh` and `-DOPENSSL_ROOT_DIR=<prefix>`) and passing `--extra-arg --tls` with the corresponding ML-DSA-65 certificate flags.
- **Baseline scope**: Beskar implements ML-DSA-44 only (`K = 8`, leader-only R3); Mithril is limited by its upstream implementation to $2 \le n \le n^* \le 6$.
- **TCP slow start after idle**: requests are separated by idle gaps, so the kernel setting `net.ipv4.tcp_slow_start_after_idle` changes the latency of protocols that send large messages per request. Record it on every host; setting it to `0` matches the emulated WAN, which does not restart the congestion window.
- **RTT probe port**: `rtt` binds each distinct host's first `listen_port` from `hosts.tsv` (unless `--port` is passed), so `rtt` must not run concurrently with `run` or `quorus2` on the same ports.
