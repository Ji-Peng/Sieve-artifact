# Sieve: Honest-Majority Threshold ML-DSA Artifact

For full details of the `--quick` and `--full` emulated-WAN and sustained-throughput sweeps, planned-point accounting, and outputs, see [repro/FINAL.md](repro/FINAL.md). For the paper-to-artifact table and tolerance reference, see [repro/expected/README.md](repro/expected/README.md).

## 1. Summary and Claims

Sieve is an honest-majority threshold ML-DSA (FIPS 204) signing protocol whose signatures pass the unmodified FIPS 204 verifier and follow the exact FIPS 204 output distribution (up to $< 2^{-128}$ per-attempt pool overflow for honest signers). Before a message arrives, the uniform mask restricts potential rejections to about three boundary coordinates per attempt; Sieve obliviously compacts those offsets and their signed rotated key rows into $L \le 49$ padded slots during preprocessing, evaluating all online rejection checks in one round by opening $L$ scalars.

This repository contains the self-contained C11 implementation (portable scalar, x86-64 `AVX2` and `AVX-512`, and AArch64 `NEON`), multi-process TCP/TLS networked parties, a user-space seven-region geographic WAN emulator with per-party NIC egress/ingress queues, sustained-throughput drivers, baseline harnesses (Beskar, Mithril, and a wire-exact C11 Quorus 2.0 online baseline), exact rational/directed-rounding proof-bound scripts, and automated reproduction tooling.

### Main Claims Supported by the Artifact

| Claim | Experiment | Reproduction Command | Output |
| :--- | :--- | :--- | :--- |
| **C1 — Rejection locality & certified pool bounds**: zero disagreements with FIPS 204 over $10^8$ attempts per parameter set ($3 \times 10^8$ total); empirical at-risk means $2.906 / 3.260 / 2.703$; certified $2^{-128}$ pool sizes $L = 47 / 49 / 46$ | Empirical locality validator + directed-rounding certificate | `./scripts/reproduce.sh --smoke` (or `analysis/pool_bound.py`, `locality_check_*`) | Table 3, Appendix pool certificate, `results/csv/locality_*.json`, `results/csv/pool_bound.json` |
| **C2 — Fastest honest-majority WAN online signing**: 3 rounds, $3.9 / 4.8 / 6.6\text{ KB}$ standalone payload per peer per attempt; $1\text{ Gbit/s}$ all-to-all medians $340\text{--}427\text{ ms}$ up to $n = 127$ ($1.35\text{--}2.17\times$ lower median, $5.9\text{--}7.2\times$ less traffic, $4.1\text{--}16.4\times$ less CPU than paired C11 Quorus 2.0; $1.49\text{--}4.60\times$ lower median on ML-DSA-65 at $100\text{ Mbit/s}$); fallback leader mode $\Pi_{\mathrm{Sieve}}^{\mathrm{fb}}$ reaches $301\text{--}370\text{ ms}$ medians ($1.8\text{--}3.2\times$ less traffic than all-to-all at $n = 3, 127$ (up to $3.8\times$ at $n = 63$), $1.8\text{--}2.4\times$ fewer bytes than Beskar-44 over $n = 3\text{--}127$ and $2.96\times$ lower median at $n = 127$) | Paired interleaved seven-region NIC-model emulated-WAN sweeps (3 rotated chunks, 95\% stratified bootstrap CIs) + Go baselines | `./scripts/reproduce.sh --full` (`--quick` for $n = 3$; `--only wan` for paired WAN only) | Tables 1, 4, 6; latency plot; `results/csv/wan_paired_sign.csv`, `results/csv/paired_diff.csv`, `results/csv/wan_final_sign.csv` |
| **C3 — Compact presignatures**: $86.5 / 158.6 / 114.1\text{ KB}$ per attempt ($0.86 / 1.92 / 1.01\text{ MB}$ per signature), $n$-independent ($8.8\text{--}16.6\times$ below Quorus 2.0) | Analytical cost model + measured byte check | `./scripts/reproduce.sh --smoke` (`analysis/cost_model.py`) | Tables 1, 4; `results/csv/cost_model.json` |
| **C4 — Online robustness, fault injection, abort notices & local blame**: 3-round GOD for $n \ge 4t + 1$ (Mode A3) and 5-round GOD with local blame for $n \ge 3t + 1$ (Mode B5) under Assumption (Rob); across 42 emulated-WAN fault-injection runs (`none`, `corrupt_1`, `corrupt_t`, `silent_1`, `silent_t`, `mixed_t`; $n \le 31$, $10{,}200$ requests), corrupt shares leave medians unchanged ($341\text{--}385\text{ ms}$ A3, $567\text{--}634\text{ ms}$ B5 on ML-DSA-65; $375 / 622\text{ ms}$ on ML-DSA-44), silent peers finish at chained deadlines ($1{,}330\text{--}1{,}453\text{ ms}$ A3, $2{,}183\text{--}2{,}389\text{ ms}$ B5), $0$ unverified signatures, $0$ honest parties blamed, $100\%$ exact blame | Pre-filled robust-pool fault-injection WAN sweep + CTest suites | `./scripts/reproduce.sh --full --only fault` (`--quick --only fault` for 2 small points) and `ctest --test-dir build` | Table 7 (`tab:eval-fault`), `results/csv/wan_fault_sign.csv`, `results/ctest.log` |
| **C5 — Real seven-region WAN check**: across seven regions matching `scripts/wan/aws7_rtt.csv` ($n \le 13$, ML-DSA-44/-65) with `tcp_slow_start_after_idle=0`, Sieve all-to-all and Quorus 2.0 medians match emulation within $19\text{ ms}$ ($4.7\%$) at $n \le 7$ and $30\text{ ms}$ ($7.8\%$) at $n = 13$ ($341\text{--}379\text{ ms}$ all-to-all, $273\text{--}311\text{ ms}$ leader at $n \le 7$); under Linux default `tcp_slow_start_after_idle=1`, Quorus 2.0 rises $1.41\text{--}3.04\times$ and Beskar-44 $1.29\text{--}1.38\times$ while Sieve stays within $-3\%$ to $+6\%$ | Multi-host real-WAN campaign (Pass A vs.\ Pass B) + analysis script | `scripts/multihost/mh.sh` + `scripts/multihost/analyze_real.py` (separate 7-host run; see Section 4.3; not part of `reproduce.sh`) | Table 5 (`tab:eval-aws`), `out/multihost_sign.csv`, `out/analysis/summary_table.csv` (reference: `repro/expected/wan_aws_summary.csv`) |
| **C6 — Competitive distributed Mode V preprocessing & key setup**: $B = 31/23/18$, $\kappa = 256$, $L_{\mathrm{red}} = 2$, $\ell_{\mathrm{ver}} = 2$ ($33/38$ rounds) uses $3.17 / 4.35 / 5.53\text{ MB/att}$ at $n = 3$ up to $6.42 / 8.84 / 11.3\text{ MB/att}$ at $n = 127$ ($31\text{--}107\text{ MB/sig}$ at analytic $9.91/12.11/8.81$ att/sig; $19\%\text{--}41\%$ below Quorus 2.0, $3\text{--}89\times$ below Beskar), WAN batches in $5.3\text{--}18.5\text{ s}$; $2^{-128}$ lifetime config ($L = 62/64/61, \ell_{\mathrm{ver}} = 3$) adds $+43\text{ B/peer/att}$ online, $+28\%$ presignatures, $+10\text{--}12\%$ offline; WAN $\Pi_{\mathrm{KeyGen}}$ $0.27\text{--}4.54\text{ MB}$ in $1.7\text{--}1.9\text{ s}$; $\Pi_{\mathrm{Import}}$ $0.47\text{--}1.22\text{ ms}$ CPU ($n = 3$) | Distributed Mode V WAN preprocessing + soundness certificates | `./scripts/reproduce.sh --full` (`analysis/prep_soundness.py`) | Table 8 (`tab:eval-prep`), `results/csv/wan_final_prep.csv`, `results/csv/prep_soundness.json` |
| **C7 — Sustained signing throughput**: open-loop Poisson signing with pipelined Mode V refills on $1\text{ Gbit/s}$ WAN sustains $0.49\text{--}3.96\text{ sig/s}$ across $1\text{--}4$ cores/party (ML-DSA-65 balanced: $1.24 / 2.08 / 2.34\text{ sig/s}$ at $n = 3$, $0.49 / 0.86 / 1.06\text{ sig/s}$ at $n = 31$; ML-DSA-44 $n = 3$: $3.96$ balanced / $5.06$ economy at 4 cores); strict online egress priority restores idle latency ($341\text{ ms}$ med, $682\text{ ms}$ p95 at $1.84\text{ sig/s}$) | Multi-lane sustained WAN driver (`scripts/run_sustained.sh`) | `./scripts/reproduce.sh --full` (reduced step in `--quick`) | Section 7.4 sustained-rate results, `results/csv/saturation.csv`, `results/csv/points.csv` |
| **C8 — SIMD kernels & constant-time checks**: $85\text{--}98\times$ faster Horner gates and $24\times$ faster 23-bit share unpacking (`AVX-512` vs. scalar `Ref` on EPYC 9755); 44 CTest suites + Valgrind Memcheck taint test (`SIEVE_CT_TEST=ON`) | Multi-backend kernel benchmark + CTest + Valgrind taint check | `./scripts/reproduce.sh --quick` (or `bench_kernels` + `ctest`) | Section 7 (`tab:kernels`), `results/csv/kernels_x86.csv`, `results/ctest.log` |

---

## 2. Hardware and Software Requirements

### 2.1 Hardware

- **Architecture and SIMD**:
  - **x86-64 Linux** with `AVX2` and `BMI2` is the minimum for fast `mldsa-native` arithmetic and `AVX2` share kernels. `AVX-512F/DQ/BW/VL` (AMD Zen 4/5 or Intel Ice Lake/Rocket Lake/Sapphire Rapids or newer) is required to populate the `AVX-512` column of the Section 7 kernel table (`tab:kernels`). On CPUs without `AVX-512`, runtime dispatch selects `AVX2` (or `ref`) automatically.
  - **AArch64 Linux with `NEON`** (`asimd`) supports native Arm kernel and localhost benchmarks. On x86-64 hosts with `aarch64-linux-gnu-gcc` and `qemu-aarch64-static`, cross-compilation verifies AArch64 correctness under QEMU.
- **CPU Core Count**:
  - Networked runs pin each party process to dedicated physical core(s) (`taskset -c`) drawn from the process affinity mask.
  - **`--smoke`**: $\ge 4$ physical cores ($n = 3$).
  - **`--quick`**: $\ge 8$ physical cores ($n = 3$ signing/prep/baselines and $n = 3 \times 2 = 6$ cores for the reduced sustained check).
  - **`--full`**: $n + 1$ physical cores for signing/preprocessing up to $n = 127$ (128 physical cores) and $n \times c$ cores for sustained runs (up to $31 \times 4 = 124$ cores). Points exceeding available physical cores are automatically recorded as `SKIP` with an explicit reason; pass `--max-n 31` on 32-core hosts.
- **Memory and Disk**:
  - **16 GB RAM** suffices for `--smoke` and `--quick`.
  - **$\ge 128\text{ GB}$ RAM** is needed for $n = 127$ WAN signing/preprocessing/Beskar sweeps; **$\ge 420\text{ GB}$ RAM** is needed for the $n = 31$ four-core sustained runs (`W = 12--16` concurrent preprocessing batches per party at ~0.95 GB each).
  - **3 GB free disk space** for build outputs, Go toolchain/cache, temporary pools, and `results/`.
- **Privileges and Network**:
  - **No root, `sudo`, `CAP_NET_ADMIN`, or kernel `netem`**: multi-party runs use `127.0.0.1` TCP sockets with user-space delay and per-party NIC egress/ingress queue emulation (`src/net/net.c`).
  - Outbound HTTPS is needed only once for `./baselines/fetch.sh` (or `docker build`). `--smoke` requires no network access.

### 2.2 Supported Software

| Component | Supported Versions | Notes |
| :--- | :--- | :--- |
| **C11 compiler** | GCC 11--16, Clang 14--18 | On GCC 15, `CMakeLists.txt` enables `SIEVE_GCC15_AUTOVEC_256=ON` (`-mprefer-vector-width=256` for auto-vectorized loops while keeping hand-written `AVX-512` intrinsics at 512-bit width). |
| **CMake** | $\ge 3.16$ (tested 3.28, 3.31) | Make or Ninja (`-G Ninja`) |
| **Python** | $\ge 3.8$ (tested 3.10, 3.12) | Standard library only (zero external packages) |
| **Go** | $\ge 1.25.7$ (tested 1.26.11) | Required for Beskar and Mithril; `./baselines/fetch.sh` installs SHA-256-verified Go 1.26.11 locally into `baselines/go/` without root |
| **OpenSSL** | $\ge 3.5$ LTS (`scripts/build_openssl.sh` installs 3.5.10 locally) | Enables post-quantum mutual TLS 1.3 transport (`X25519MLKEM768` key exchange, `ML-DSA-65` certificates, AES-GCM records), `test_notice_e2e_tls`, and `bench_tls_handshake`. With `SIEVE_ENABLE_TLS=AUTO` and OpenSSL $< 3.5$, CMake builds without TLS; pass `-DSIEVE_ENABLE_TLS=ON -DOPENSSL_ROOT_DIR=<prefix>` to require it. |
| **Valgrind** | 3.18+ (`valgrind` + `<valgrind/memcheck.h>`) | Optional; when present, all modes configure `-DSIEVE_CT_TEST=ON` and run `test_ct` under Valgrind Memcheck (otherwise recorded as skipped with reason) |
| **LaTeX** | TeX Live 2022+ (`latexmk`, `tabularray`, `pgfplots`) | Optional; compiles `results/repro.pdf` (and `results/final_tables.pdf`). Without TeX, all CSVs, `.tex` tables, and markdown reports are still generated |
| **Utilities** | `taskset` (`util-linux`), `/usr/bin/time`, `pdfinfo` (`poppler-utils`) | Used for CPU pinning, peak RSS logging, and PDF metadata verification |

### 2.3 What Changes Across Hardware

- **Hardware-invariant (exact)**: analytical cost-model values, pool-size certificates, preprocessing/KeyGen/Import/UF soundness bounds, per-attempt byte counts, round counts, presignature sizes, and zero locality disagreements match across all CPUs.
- **Propagation-dominated latencies**: emulated-WAN medians under `--bw-model nic` match within $\pm 3\text{--}5\%$ whenever $n + 1$ physical cores are available.
- **Compute-bound metrics**: $0\text{ ms}$ localhost latencies, single-core kernel nanoseconds, CPU milliseconds, and 1-core sustained saturation rates scale with CPU clock speed and microarchitecture. `repro/check_results.py` checks cross-ISA SIMD speedup ratios and cross-protocol ratios on any CPU model, and `repro/final_check.py` applies a $\pm 35\%$ tolerance to full-duration sustained saturation rates.

---

## 3. Getting Started (Under 15 Minutes)

### Option A: Native Linux (No Root Required)

```bash
# 1. Verify toolchain, CPU capabilities, and artifact anonymity (~10 s)
./scripts/reproduce.sh --check-env --anon

# 2. Configure and build all C11 libraries, apps, tests, and benchmarks (~1 min on 8 cores)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSIEVE_BENCH_SWITCHES=ON
cmake --build build -j

# 3. Run the 44-target CTest suite (unit, SIMD, KAT, robust, notice, barrier, sustained) (~2-3 min)
ctest --test-dir build --output-on-failure

# 4. Run end-to-end smoke validation (~5-10 min; no Go or network needed)
./scripts/reproduce.sh --smoke --force
```

The reproduction suite requires `SIEVE_BENCH_SWITCHES=ON`; the option defaults to OFF for production binaries. To enable the Valgrind constant-time taint test manually during step 2, add `-DSIEVE_CT_TEST=ON`; `scripts/reproduce.sh` enables it automatically whenever `valgrind` and `<valgrind/memcheck.h>` are present.

#### Enabling Post-Quantum TLS 1.3

TLS 1.3 channels require OpenSSL $\ge 3.5$ and enforce hybrid post-quantum `X25519MLKEM768` key exchange (with no classical fallback), `ML-DSA-65` certificates (`mldsa65` signature algorithm only, CA or SPKI-pin verified), and TLS 1.3 AES-GCM records. If the system OpenSSL is older than 3.5, build the pinned OpenSSL 3.5 LTS release locally (no root required) and point CMake to its prefix:

```bash
./scripts/build_openssl.sh
cmake -G Ninja -B build-pq -DCMAKE_BUILD_TYPE=Release \
    -DSIEVE_ENABLE_TLS=ON -DOPENSSL_ROOT_DIR="$(pwd)/third_party/openssl-3.5/install"
cmake --build build-pq
ctest --test-dir build-pq --output-on-failure
```

Built binaries embed an RPATH to the selected OpenSSL library directory so no `LD_LIBRARY_PATH` is needed. When invoking `scripts/gen_test_pki.sh` or `scripts/run_local.sh --tls` directly on hosts whose system `openssl` is older than 3.5, set `OPENSSL="$(pwd)/third_party/openssl-3.5/install/bin/openssl"`. To compare single-connection PQ vs. classical handshake cost on the same OpenSSL 3.5 build, run `taskset -c 0 ./build-pq/bench_tls_handshake`.

### Option B: Docker Container

```bash
docker build -f repro/Dockerfile -t sieve-artifact .
docker run --rm --cpuset-cpus=0-3 -v "$(pwd)/results:/work/results" \
    sieve-artifact ./scripts/reproduce.sh --smoke --force
```

### Expected `--smoke` Output

`./scripts/reproduce.sh --smoke` executes:
1. Release CMake build (with `-DSIEVE_CT_TEST=ON` when Valgrind and `<valgrind/memcheck.h>` are available) and CTest (unit, SIMD, KAT, robust, fault-injection, `test_notice`, `test_notice_e2e`, `test_notice_e2e_tls`, `test_barrier_wan`, `test_q2_deadline`, and `test_ct` under Valgrind or skipped with reason).
2. `analysis/cost_model.py` (`--json-only` and `--check analysis/measured/*.csv`), `analysis/pool_bound.py --check`, `analysis/prep_soundness.py --check`, and `analysis/uf_bounds.py --check`.
3. `locality_check_44` over $2 \times 10^5$ deterministic ML-DSA-44 attempts (`disagreements=0`).
4. Seeded determinism check (`run_local.sh` run twice with `--seed 20261129`) and $0\text{ ms}$ 3-party localhost TCP signing (`sieve_alltoall_mldsa44.csv`).
5. Seven-region NIC-model paired emulated-WAN signing at $n = 3$ ($1000\text{ Mbit/s}$) for Sieve (all-to-all and leader) and Quorus 2.0 (`wan_paired_sign.csv`, `paired_diff.csv`).
6. Table/figure generation (`repro/gen_tables.py`), automated tolerance checks (`repro/check_results.py`), and compilation of `results/repro.pdf`.

---

## 4. Full and Partial Reproduction

### 4.1 Master Commands

```bash
# Bootstrap Beskar (ae6a645), Mithril (66e269e), and Go 1.26.11 (~3-5 min, one-time network step)
./baselines/fetch.sh

# Quick NIC-model sweep on an 8-core / 16 GB machine (~15-30 min)
./scripts/reproduce.sh --quick --jobs 8 --force

# Full paper parameters capped to a 32-core server (covers all points up to n = 31)
./scripts/reproduce.sh --full --max-n 31 --jobs 8 --force

# Full paper parameters including n = 63, n = 127 WAN and all 253 sustained points (>= 128 cores)
./scripts/reproduce.sh --full --jobs 8 --force

# Build the reference tables, latency plot, check report, and PDF directly from repro/expected/ (~20 s)
./scripts/reproduce.sh --tex-only --from-expected

# Regenerate LaTeX tables, figures, check report, and PDF from existing results/csv/
./scripts/reproduce.sh --tex-only --results-dir results
```

### 4.2 Modes, Steps, and Estimated Run Times

| Mode | Core / RAM Need | Est. Wall Time | What Runs | Primary Outputs |
| :--- | :--- | :--- | :--- | :--- |
| `--check-env --anon` | 1 core, < 1 GB | ~10 s | Hardware/toolchain report, dependency check, anonymity scan | `results/env.txt` |
| `--smoke` | $\ge 4$ cores, 8 GB | ~5--10 min | Build, CTest (`test_notice_*`, `test_barrier_wan`, `test_ct`), certificates, locality ($2 \cdot 10^5$), $n = 3$ local & paired NIC-model WAN (Sieve all/leader + Quorus 2.0, 5 reqs) | `results/repro.pdf`, `results/check_report.md`, `results/csv/wan_paired_sign.csv`, `results/ctest.log` |
| `--quick` | $\ge 8$ cores, 16 GB | ~15--30 min | Build, full 44-target CTest + `test_ct`, x86-64 kernels (11 samples), $n = 3$ paired WAN signing (3 rotated chunks $\times$ 1 req) + profiles, 2 small fault-injection points (ML-DSA-65 A3 $n = 5$ `silent_1` & B5 $n = 4$ `corrupt_1`, 3 reqs), $n = 3$ prep, $n = 3$ Go baselines, reduced sustained check (ML-DSA-65, $n = 3$, 2 cores, 4 points $\times$ 20 s) | `results/final_tables.tex`, `results/csv/wan_paired_sign.csv`, `results/csv/wan_fault_sign.csv`, `results/csv/final_checks.csv`, `results/planned_points.csv`, `results/manifest.tsv` |
| `--full` | 128 cores, 420 GB | ~8--16 h | Build, full CTest + `test_ct`, x86-64 kernels (51 samples), full paired WAN signing (20 points up to $n = 127$, 300/100 reqs in 3 rotated chunks) + profiles + 3-key decisive points, all 42 fault-injection points ($n \le 31$), WAN/local prep ($n \le 127$), Go baselines, all 253 sustained points (120 s each) | `results/final_tables.tex`, `results/csv/wan_paired_sign.csv`, `results/csv/paired_diff.csv`, `results/csv/wan_fault_sign.csv`, `results/csv/wan_final_sign.csv`, `results/csv/wan_final_prep.csv`, `results/csv/points.csv`, `results/csv/saturation.csv`, `results/csv/final_checks.csv` |
| `--tex-only [--from-expected]` | 1 core, < 1 GB | ~20 s | Regenerates tables, median-only latency plot, check report, and PDFs from `results/csv/`; `--from-expected` populates `results/csv/` from `repro/expected/` first | `results/repro.pdf`, `results/final_tables.pdf`, `results/check_report.md`, `results/tex/*.tex` |

For standalone analytical certificates, empirical locality ($10^8$ attempts/set), or single-host microbenchmarks, run the commands listed in [repro/expected/README.md](repro/expected/README.md) or pass `--smoke --only model,pool,soundness,locality` to `scripts/reproduce.sh`.

### 4.3 Real Seven-Region WAN Check (Separate Multi-Host Run)

The real seven-region WAN check (Table 5, `tab:eval-aws`) is **not** part of `scripts/reproduce.sh` runs; it runs separately across seven networked hosts using `scripts/multihost/mh.sh` and `scripts/multihost/analyze_real.py` (see [scripts/multihost/README.md](scripts/multihost/README.md) for full CLI options).

- **Hosts and regions**: Provision one host in each of the seven regions listed in `scripts/wan/aws7_rtt.csv` in order: `us-east-1` (party 1, leader), `eu-central-1` (2), `ap-northeast-1` (3), `us-west-2` (4), `ap-southeast-1` (5), `ap-southeast-2` (6), and `ap-south-1` (7). Map party $i$ to host $(i - 1) \bmod 7$ in `hosts/n2.tsv`, `hosts/n3.tsv`, `hosts/n7.tsv`, and `hosts/n13.tsv` (for $n = 13$, co-locate parties $8\text{--}13$ on hosts $1\text{--}6$ using a second port such as `19002`), allowing inbound TCP on the configured ports across all hosts.
- **Recommended instance and OS**: As a recommendation only, `c7i.xlarge` (4 vCPU, x86-64 AVX-512, 8 GiB RAM) running Ubuntu 24.04 matches the paper's setup; any seven Linux hosts with GCC, CMake, Python 3, and synchronized clocks work.
- **Clock synchronization**: Run `chrony` synchronized to the cloud time service (or an equivalent sub-millisecond NTP/PTP source) on every host so synchronized `CLOCK_REALTIME` request timestamps (`req_t0_real_ns`, `req_t1_real_ns`) yield accurate last-barrier-exit to completion latencies (`lat_req_*`).
- **SSH multiplexing**: Enable SSH connection multiplexing (`ControlMaster auto`, `ControlPath`, `ControlPersist`) in the driver's SSH config for the seven hosts; `mh.sh` issues bursts of short SSH/SCP calls that network middleboxes may otherwise reset.
- **TCP slow start after idle (`0` vs.\ `1`)**: Run two passes across the points (`rA_*` with Linux default `sudo sysctl -qw net.ipv4.tcp_slow_start_after_idle=1` and `rB_*` with `sudo sysctl -qw net.ipv4.tcp_slow_start_after_idle=0`, restoring `1` afterward). Setting `0` matches the steady-state congestion window assumed by the emulated WAN; comparing Pass A vs.\ Pass B quantifies slow-start sensitivity.

```bash
# 1. Archive source, build on all seven hosts, build/push Go baselines, and measure RTT
git archive --format=tar.gz -o sieve-src.tar.gz HEAD
./scripts/multihost/mh.sh push hosts/n7.tsv sieve-src.tar.gz --remote-dir sieve-mh-work --out out/binaries.sha256
./scripts/multihost/mh.sh push-baselines hosts/n7.tsv --only all --goamd64 v4 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh rtt hosts/n7.tsv --samples 50 --out out/rtt_measured.csv --detail out/rtt_detail.json --remote-dir sieve-mh-work

# 2. Deal pools and run Sieve (all-to-all & leader), Quorus 2.0, Beskar, and Mithril (3,2)
#    Repeat for Pass A (rA_*, tcp_slow_start_after_idle=1) and Pass B (rB_*, tcp_slow_start_after_idle=0)
./scripts/multihost/mh.sh deal hosts/n7.tsv --param 65 -n 7 -t 3 -K 11 --seed 20261208 --pool 4200 --pool-name c65_n7 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh run hosts/n7.tsv --outdir out --point rB_65_n7_all --param 65 --reps 300 --online abort --profile balanced --release all --pool-name c65_n7 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh run hosts/n7.tsv --outdir out --point rB_65_n7_leader --param 65 --reps 300 --online abort --profile balanced --release leader --pool-name c65_n7 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh quorus2 hosts/n7.tsv --outdir out --point rB_q2_65_n7 --param 65 --reps 300 --release all --seed 20261208 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh beskar hosts/n7.tsv --outdir out --point rB_beskar_44_n7 --reps 100 --remote-dir sieve-mh-work
./scripts/multihost/mh.sh mithril hosts/n2.tsv --outdir out --point rB_mithril_65_32 --param 65 --n-star 3 --reps 300 --remote-dir sieve-mh-work

# 3. Aggregate per-point logs and run Pass A / Pass B / emulated-twin analysis
./scripts/multihost/mh.sh aggregate out/multihost_sign.csv --rtt out/rtt_measured.csv out
python3 scripts/multihost/analyze_real.py --results-dir out --rtt out/rtt_measured.csv \
    --emul-csv repro/expected/wan_paired_sign.csv --out-dir out/analysis
```

---

## 5. Expected Results and Tolerance Verification

Reference datasets from the paper's EPYC 9755 and Neoverse-N1 runs live in `repro/expected/` and are mapped element-by-element in [repro/expected/README.md](repro/expected/README.md), alongside third-party quoted rows in `repro/quoted.csv` and element definitions in `repro/manifest.json`.

- **Final-sweep checks (`repro/final_check.py`, run automatically by `--quick` and `--full`)**: matches configurations on exact metadata keys (`bw_model`, parameter set, quorum size, schedule, release mode, fault scenario) and checks `wan_paired_sign.csv` and `wan_final_sign.csv` medians ($\pm 30\%$ for $\ge 10$ requests) and traffic ($\pm 15\%$), `wan_fault_sign.csv` verification/blame invariants (`unverified = 0`, `honest_blamed = 0`, `blame_missing = 0`, exact blame) and medians ($\pm 30\%$ for $\ge 10$ requests), `wan_final_prep.csv` bytes/attempt ($\pm 3\%$) and rounds ($\pm 0.01$), NIC-model baseline medians ($\pm 30\%$ for $\ge 10$ requests), and sustained saturation rates ($\pm 35\%$ for full-duration $\ge 60\text{ s}$ runs).
- **Smoke / report checks (`repro/check_results.py`, run automatically by `--smoke` and `--tex-only`)**: reports five tolerance classes (`E` exact, `D` deterministic, `P` propagation-bound WAN medians within $\pm 3\text{--}5\%$, `R` unseeded retry means, `C` compute-bound ratios and sustained rates) into `results/check_report.md` and `results/repro.pdf`.

### 5.1 Abort Notices, Deadlines, and the Request Input

The signing service (`sieve_party`) sends content-free abort notices, judges every attempt slice of a wave frame by the first message that reaches it, and blames only slots that are missing at their deadline or malformed. Deadlines are fixed per request: round $j$ of a request (counted across its waves, the leader status round included) ends at $D(j) = T_0 + \text{skew} + j \cdot \Delta$, where $\Delta$ is `--round-timeout-ms` and `skew` is `--start-skew-ms` (default $\Delta / 10$). Finishing a round early never moves a later deadline.

The guarantee that no honest party blames an honest one holds only for an **externally agreed request input**: every party must receive the same start time $T_0$ and the same presignature allocation for a request. In the artifact the benchmark harness plays the requester:

- `--t0-base <ns> --t0-period-ms <P>` gives request $k$ the start time $T_0 = \text{base} + k \cdot P$ on `CLOCK_REALTIME` and the allocation of pool positions $[k M, (k+1) M)$, where $M$ is the attempt budget (`--max-attempts`). Both are bound into the request's session id. A party that reaches a request more than the skew bound after its $T_0$, or whose pool cannot hold the allocation, refuses it and sends nothing.
- **Period.** A request may run until its last scheduled round, $D(j_{\max})$ with $j_{\max} = R \cdot (\text{waves of the attempt budget})$ ($+1$ for the leader status round; $R = 3$, or $5$ in Mode B5). After that deadline a party still computes its output, sends its request notice, and reserves the next allocation (a journal write), bounded by one additional round. Parties refuse to start unless $P \ge \text{skew} + (j_{\max} + 1) \cdot \Delta$; `sieve_party --print-min-period` prints this bound, and `run_local.sh --t0-period-ms auto --round-timeout-ms <Delta>` uses it.
- **Setup and the first $T_0$.** The claims cover requests whose $T_0$ lies after every honest party has completed setup (key material, pool, robust preprocessing). A party completing setup after $T_0 + \text{skew}$ refuses the request (`setup-late`). With `--t0-base-file`, each party creates `<file>.ready.<id>` after setup and reads $T_0$ of request 0 from `<file>` once all parties are ready.
- **Clock.** `--t0-clock mono` takes $T_0$ on `CLOCK_MONOTONIC` (shared by all processes on one host; used by tests and `run_local.sh`). With the default real-time clock, $T_0$ converts through the real-time/monotonic offset sampled at request 0; a later real-time clock step beyond half the skew is flagged (`clock-step-<ms>`) and fails tests. Multi-host deployments must keep real-time clocks synchronized (NTP/PTP) within the skew bound.
- **Robust modes (A3, B5).** Guaranteed output and blame soundness are claimed for a pre-filled pool only. In-request on-demand preprocessing (`--replenish` without `--t0-base`) and per-request start barriers without `--t0-base` are benchmark modes without blame claims on deviating peers.

`tests/test_notice_e2e.py` exercises adversarial scenarios (abort cascades, withheld frames and statuses, late request ends, corrupt leaders, invalid and flooding notices, shifted request views, bad frames, and a non-reading peer) over both plaintext TCP and certificate-verified mutual TLS 1.3; CTest label `load` (`test_notice_load`) runs a 1000-request cascade and saturation test when `SIEVE_RUN_LOAD_TESTS=1`.

---

## 6. Repository Layout, Licence, and Reuse

### 6.1 Directory Layout

```text
.
├── README.md               # Artifact evaluation guide (this file)
├── LICENSE                 # Apache License 2.0
├── VERSION                 # Artifact release identifier (artifact-v1)
├── CMakeLists.txt          # C11 build configuration, SIMD flags, GCC 15 guard, CTest targets
├── cmake/                  # Cross-compilation toolchain (aarch64-linux-gnu.cmake)
├── src/                    # Core C11 library (see src/README.md for module guide)
├── apps/                   # sieve_dealer_{44,65,87} and networked sieve_party_{44,65,87}
├── tests/                  # 44 unit, differential SIMD, KAT, robust, notice, barrier, and sustained tests + test_ct
├── bench/                  # Microbenchmarks (bench_kernels, bench_online, bench_prep, bench_keygen, bench_sign, bench_tls_handshake)
├── tools/locality/         # Empirical FIPS 204 rejection-locality validator (locality_check_{44,65,87})
├── analysis/               # Exact proof-bound & cost scripts (cost_model, pool_bound, prep_soundness, uf_bounds)
├── scripts/                # Master driver (reproduce.sh), TCP/WAN/sustained harnesses (run_local.sh, run_eval.sh, run_sustained.sh), multihost/ real-WAN runner & analysis
├── baselines/              # fetch.sh, run_baselines.sh, Beskar patch, Mithril netbench, C11 Quorus 2.0 online baseline
├── repro/                  # FINAL.md, final_sweep.py, final_tables.py, final_check.py, gen_tables.py, check_results.py, aggregate_*.py, anon_check.sh, expected/
└── third_party/            # Vendored mldsa-native v2.1.0 (Apache-2.0 OR ISC OR MIT)
```

### 6.2 Licensing

- All original Sieve source code, benchmarks, analysis scripts, and reproduction tooling in this repository are licensed under the **Apache License, Version 2.0** (`LICENSE`).
- `third_party/mldsa-native/` is vendored at v2.1.0 (`c9999d77599a9f0f0281ad745ad59a83f177b22c`) under its upstream `Apache-2.0 OR ISC OR MIT` licence (`third_party/mldsa-native/LICENSE`).
- `baselines/beskar.patch` and `baselines/mithril-netbench/main.go` interoperate with external BSD-3-Clause baseline repositories cloned by `baselines/fetch.sh` and carry BSD-3-Clause-compatible terms (`baselines/README.md`).

### 6.3 Reuse Examples

1. **Linking the dispatched $\mathbb{F}_q$ / Shamir / Horner kernels (`libsieve`)**:
   Include `src/fq/fq.h`, `src/shamir/shamir.h`, and `src/gate/gate.h`, and link against target `sieve` in CMake. Runtime CPUID dispatch selects `avx512`, `avx2`, `neon`, or `ref` automatically.
2. **Running threshold signing across custom IP/port endpoints**:
   Create a `peers.conf` listing `<party_id> <ip> <port>` (one line per party $1 \dots n$), generate key shares via `sieve_party_44 --mode keygen --id <i> --config peers.conf --bundle party_i.bin --pk pk.bin`, preprocess via `--mode prep`, and sign via `--mode sign` (or `--online b5` for $n \ge 3t + 1$ robustness with local blame).
3. **Evaluating protocols over a custom geographic WAN RTT matrix**:
   Supply any CSV round-trip-time matrix formatted like `scripts/wan/aws7_rtt.csv` (documented in `scripts/wan/README.md`) to `./scripts/run_local.sh --wan-matrix <rtt.csv> --bandwidth 1000 --bw-model nic` or `./scripts/run_eval.sh --wan-matrix <rtt.csv> --bw-model nic`.
