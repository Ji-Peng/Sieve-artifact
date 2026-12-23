# Reference Expected Data (`repro/expected/`)

Reference CSV and JSON datasets backing every table, figure, and measured number in the paper. `repro/check_results.py` and `repro/final_check.py` compare reproduced outputs against these files using the tolerances documented below. All commands run from the repository root.

## Reference Testbeds

1. **x86-64 server (emulated-WAN sweeps, sustained throughput, and x86-64 microbenchmarks)**: dual-socket AMD EPYC 9755 (Zen 5, $2 \times 128$ physical cores, 976 GB RAM, `performance` governor), Ubuntu Linux.
   - Emulated-WAN and sustained runs: GCC 15.2 (`-DCMAKE_BUILD_TYPE=Release`, `-O3 -march=x86-64-v4 -mprefer-vector-width=256`), Go 1.26.11 (`CGO_ENABLED=0 GOAMD64=v4 -trimpath`), one physical core pinned per party up to $n = 127$ (1, 2, or 4 physical cores per party in sustained runs).
   - Single-host kernel and localhost benchmarks: GCC 13.4 (`-O3 -march=x86-64-v4` for SIMD; default `-O3` without `-march` for scalar `Ref`).
2. **AArch64 server (NEON benchmarks)**: 128-core Arm Neoverse-N1 @ 3.0 GHz (`asimd`, `asimddp`, `performance` governor), Ubuntu 24.04 (`aarch64`), GCC 13.3 (`-DCMAKE_BUILD_TYPE=Release -mcpu=neoverse-n1`).

## Paper-to-Artifact Map

| Paper Element | Measured / Certified Quantities | Producing Command | Expected File(s) |
| :--- | :--- | :--- | :--- |
| **Table 1** (`tab:preview`) | Sieve rounds (`3`), online KB/peer (`3.9/4.8/6.6`), presig KB/att (`87/159/114`), presig MB/sig (`0.86/1.92/1.01`) | `python3 analysis/cost_model.py --json-only > results/csv/cost_model.json` | `cost_model.json` |
| **Table 1** (`tab:preview`) | Sieve offline MB/att (`3.2/4.4/5.5`) and MB/sig (`31/53/49` at analytic `9.91/12.11/8.81` att/sig) at $n = 3$ | `./scripts/reproduce.sh --full` | `wan_final_prep.csv`, `cost_model.json` |
| **Table 1** (`tab:preview`) | Sieve emulated WAN (`0.34/0.34/0.34` s all-to-all; `0.30` s leader mode); Mithril $(3, 2)$ (`0.14/0.14/0.14` s), Beskar (`0.31` s), Quorus 2.0 (`0.46/0.46/0.46` s) | `./scripts/reproduce.sh --full` | `wan_paired_sign.csv`, `wan_final_sign.csv`, `wan_nic_summary.csv`, `wan_nic_beskar.csv`, `wan_nic_quorus2.csv`, `wan_nic_mithril.csv` |
| **Table 3** (`tab:pool`) & **Appendix pool certificate** (`tab:pool-cert`) | Band probabilities, certified pool sizes $L = 47/49/46$ ($2^{-128}$), $55/57/53$ ($2^{-160}$), $62/64/61$ ($2^{-192}$), $\log_2 \varepsilon_{\mathrm{bad}}$ | `python3 analysis/pool_bound.py --json results/csv/pool_bound.json` | `pool_bound.json` |
| **Table 3** (`tab:pool`) & **Section 3 / 7** | Empirical locality over $10^8$ attempts per set ($3 \times 10^8$ total): means `2.906/3.260/2.703`, maxima `17/17/16`, zero disagreements | `./build/tools/locality/locality_check_{44,65,87} 100000000 --json results/csv/locality_{44,65,87}.json` | `locality_44.json`, `locality_65.json`, `locality_87.json` |
| **Table 4** (`tab:proto-costs`) & **Sections 4--5** | Analytical per-attempt and per-signature online, presignature, and offline costs ($L = 47/49/46$ and $L = 62/64/61$); preprocessing/KeyGen/Import soundness and (Q)ROM UF bounds | `python3 analysis/cost_model.py --json-only`, `python3 analysis/prep_soundness.py --json ...`, `python3 analysis/uf_bounds.py --json ...` | `cost_model.json`, `prep_soundness.json`, `uf_bounds.json` |
| **Table 6** (`tab:eval-online`), artifact latency plot (`fig:wan-latency`; not in the paper), **Section 7.3** | Paired interleaved emulated-WAN online signing latency (median/mean/p95 ms with 95\% stratified percentile-bootstrap CIs at $n \ge 63$ where $N \le 100$; medians only in the latency plot), per-party traffic (including abort notices in leader fallback mode), and CPU for Sieve (all-to-all and leader fallback at $1$~Gbit/s and $100$~Mbit/s), paired C11 Quorus 2.0, Beskar (with $n \in \{63, 127\}$ bootstrap CIs), and Mithril, plus economy/tail profiles | `./scripts/reproduce.sh --full` (`repro/final_sweep.py --mode full --bw-model nic`) | `wan_paired_sign.csv`, `paired_diff.csv`, `beskar_ci.csv`, `wan_final_sign.csv`, `wan_nic_summary.csv`, `wan_nic_beskar.csv`, `wan_nic_quorus2.csv`, `wan_nic_mithril.csv` |
| **Table 5** (`tab:eval-aws`) & **Section 7.3** | Real seven-region WAN signing latency vs.\ emulation at $n \in \{3, 7\}$ (and $n = 13$, ML-DSA-44/-65) with `tcp_slow_start_after_idle` off (`0`, Pass B) and Linux default (`1`, Pass A), synchronized `CLOCK_REALTIME` timestamps | `scripts/multihost/mh.sh` + `scripts/multihost/analyze_real.py` (separate 7-host run; not part of `reproduce.sh`) | `wan_aws_summary.csv`, `multihost_sign.csv` |
| **Table 7** (`tab:eval-fault`) & **Section 7.3** | Robust Modes A3 ($n \ge 4t + 1$) and B5 ($n \ge 3t + 1$) fault-injection WAN sweeps under pre-filled pools and agreed deadlines (42 points across `none`, `corrupt_1`, `corrupt_t`, `silent_1`, `silent_t`, `mixed_t`; $10{,}200$ verified requests, $0$ honest blame, $100\%$ exact blame) | `./scripts/reproduce.sh --full --only fault` (or `--full`) | `wan_fault_sign.csv` |
| **Table 8** (`tab:eval-prep`) & **Section 7.4** | Distributed Mode V WAN preprocessing ($B = 31/23/18$, $\kappa = 256$, $L_{\mathrm{red}} = 2$, $\ell_{\mathrm{ver}} = 2$, $33/38$ rounds; `/sig` at analytic `9.91/12.11/8.81` att/sig: `31.4/52.7/48.7` at $n = 3$ up to `63.7/107/99.2` at $n = 127$), Quorus 2.0 formula (`104/170/167` at $n = 127$), $2^{-128}$ lifetime cost deltas ($+43$~B/peer/att online, $+28\%$ presignatures, $+10$--$12\%$ offline), and WAN $\Pi_{\mathrm{KeyGen}}$ (`0.27`--`4.54` MB, `1.7`--`1.9` s) | `./scripts/reproduce.sh --full` (`scripts/run_eval.sh --wan --prep-wan --skip-sign --bw-model nic`); `python3 analysis/cost_model.py` | `wan_final_prep.csv`, `cost_model.json` |
| **Section 7.1** (`tab:kernels`, artifact only) | Single-core x86-64 kernel latency (ns) across `Ref`, `AVX2`, and `AVX-512` ($85$--$98\times$ Horner, $24\times$ 23-bit unpack) | `SIEVE_BENCH_SAMPLES=51 SIEVE_BENCH_CSV=results/csv/kernels_x86.csv ./build/bench_kernels` (`-march=x86-64-v4`; default `-O3` for scalar `Ref`) | `kernels_x86.csv`, `kernels_x86_ref.csv` |
| **Section 7** | Single-core AArch64 NEON kernel latencies and Neoverse-N1 localhost signing (`0.60`--`1.20` ms) | `SIEVE_BENCH_SAMPLES=51 SIEVE_BENCH_CSV=results/csv/kernels_neon.csv ./build/bench_kernels` and `./scripts/run_eval.sh --pin -p "44 65 87" -n "3 7 15" -d "0" -B 31,23,18 --verify-kappa 256 --verify-levels 2 --sign-repeats 10 --seed 20261129` (on AArch64) | `kernels_neon.csv`, `neon_sieve_alltoall_mldsa44.csv`, `neon_sieve_alltoall_mldsa65.csv`, `neon_sieve_alltoall_mldsa87.csv` |
| **Section 7** | Per-attempt online compute (`10.6`--`17.1` us at $n = 3$, `45.9`--`75.1` us at $n = 127$) and single-party `mldsa-native` (`36.3`--`69.9` us) | `SIEVE_BENCH_CSV=results/csv/bench_online.csv ./build/bench_online_{44,65,87} seq` (and `ntt`); `SIEVE_BENCH_CSV=results/csv/bench_sign.csv ./build/bench_sign_{44,65,87} 2001` | `bench_online.csv`, `bench_sign.csv` |
| **Sections 7.1 and 7.3** | Unjournaled 3-party localhost signing (`0.21`--`0.48` ms) and $0$~ms latency ratio vs. Quorus 2.0 (`13`--`21x`) | `./scripts/run_eval.sh --pin -p "44 65 87" -n "3 7 15" -d "0" -B 31,23,18 --verify-kappa 256 --verify-levels 2 --sign-repeats 10 --seed 20261129` (and `--protocol quorus2`) | `sieve_alltoall_mldsa44.csv`, `sieve_alltoall_mldsa65.csv`, `sieve_alltoall_mldsa87.csv`, `quorus2_mldsa44.csv`, `quorus2_mldsa65.csv`, `quorus2_mldsa87.csv` |
| **Section 7.4** | Localhost $0$~ms Mode V preprocessing (`33.1`--`62.0` ms CPU/presig at $n = 3$), isolated replay (`bench_prep` vs. `bench_prep_final`), and $\Pi_{\mathrm{Import}}$ (`0.47`--`1.22` ms CPU at $n = 3$) | `./scripts/run_eval.sh --pipeline -p "44 65 87" -n "3 7 15" -d "0" -B 31,23,18 --verify-kappa 256 --verify-levels 2`; `./build/bench_prep_{44,65,87} 3 3`; `./build/bench_keygen_{44,65,87} 15 21` | `sieve_pipeline_mldsa44.csv`, `sieve_pipeline_mldsa65.csv`, `sieve_pipeline_mldsa87.csv`, `bench_prep.csv`, `bench_prep_final.csv`, `bench_keygen.csv` |
| **Section 7.4** | Sustained signing throughput under 1, 2, and 4 cores/party on the $1$~Gbit/s emulated WAN (balanced/economy, all-to-all/leader, FIFO egress vs. strict online egress priority) | `./scripts/reproduce.sh --full` (sustained step driven by `scripts/run_sustained.sh`) | `saturation.csv`, `points.csv` |
| **Section 7** | Functional, fault-injection, abort-notice, agreed-schedule, KAT, and constant-time Valgrind taint tests | `ctest --test-dir build --output-on-failure` (configured with `-DSIEVE_CT_TEST=ON` when Valgrind and `<valgrind/memcheck.h>` are present) | Console and `results/ctest.log` |

## File Inventory

### 1. Analytical Certificates (Hardware-Independent)

- `cost_model.json`: online bytes, presignature storage, and offline preprocessing model ($\ell_{\mathrm{ver}} = 2$).
- `pool_bound.json`: exact rational and 70-digit directed-rounding pool bounds ($L = 47/49/46$ at $2^{-128}$, $L = 55/57/53$ at $2^{-160}$, $L = 62/64/61$ at $2^{-192}$).
- `prep_soundness.json`: exact rational soundness bounds for $\Pi_{\mathrm{Prep}}$, $\Pi_{\mathrm{KeyGen}}$, and $\Pi_{\mathrm{Import}}$.
- `uf_bounds.json`: concrete (Q)ROM unforgeability work-ratio and additive terms for ML-DSA-44/65/87.

### 2. Empirical Rejection-Locality Runs (Deterministic Seeds)

- `locality_44.json`, `locality_65.json`, `locality_87.json`: $10^8$ attempts ($10^5$ keys) per parameter set with deterministic SHAKE256 seeds.

### 3. Single-Host Microbenchmarks and $0$~ms Localhost Sweeps

- `kernels_x86.csv`: single-core x86-64 kernel timings (`-march=x86-64-v4`, 51 samples per kernel/backend).
- `kernels_x86_ref.csv`: scalar `Ref` baseline timings built with `-O3` without `-march`.
- `kernels_neon.csv`: single-core Arm Neoverse-N1 kernel timings (`-mcpu=neoverse-n1`, 51 samples).
- `bench_online.csv`: per-attempt online compute across $n \in \{3, 7, 31, 127\}$ (`seq` and `ntt`).
- `bench_sign.csv`: single-party `mldsa-native` sign and verify timings (2001 samples).
- `bench_prep.csv`, `bench_prep_final.csv`: single-host preprocessing replay ($B = K$ and $B = 31/23/18$, $\kappa = 256$, $L_{\mathrm{red}} = 2$).
- `bench_keygen.csv`: distributed $\Pi_{\mathrm{KeyGen}}$ and exact $\Pi_{\mathrm{Import}}$ replay ($n \in [3, 15]$, 21 samples).
- `sieve_alltoall_mldsa{44,65,87}.csv`, `quorus2_mldsa{44,65,87}.csv`, `sieve_pipeline_mldsa{44,65,87}.csv`: $0$~ms localhost TCP sweeps on EPYC 9755 (no journal).
- `neon_sieve_alltoall_mldsa{44,65,87}.csv`: $0$~ms localhost TCP sweeps on Neoverse-N1 (no journal).

### 4. Seven-Region Emulated-WAN Sweeps (NIC Bandwidth Model)

All WAN runs map party $i$ round-robin across seven AWS regions (`scripts/wan/aws7_rtt.csv`) with per-party egress and FIFO ingress queues (`--bw-model nic`) at $1$~Gbit/s (and $100$~Mbit/s for ML-DSA-65).

- `wan_paired_sign.csv`: paired interleaved emulated-WAN signing comparing Sieve all-to-all, Sieve leader fallback (with request notices), and C11 Quorus 2.0 in three Latin-square rotated chunks per point ($N = 300$ for $n \le 31$, $N = 100$ for $n \in \{63, 127\}$), with 95\% stratified percentile-bootstrap CIs (2,000 resamples, seed `20261201`) for median, mean, and p95.
- `paired_diff.csv`: paired differences (`sieve_all - quorus2` and `sieve_leader - quorus2`) with 95\% paired stratified bootstrap CIs, speedups, and byte/CPU ratios across all 20 paired `(param_set, n, bw)` points.
- `beskar_ci.csv`: 95\% stratified percentile-bootstrap CIs (2,000 resamples, seed `20261201`) for Beskar-44 at $n = 63$ ($N = 50$) and $n = 127$ ($N = 70$).
- `wan_fault_sign.csv`: robust Modes A3 ($n \ge 4t + 1$) and B5 ($n \ge 3t + 1$) fault-injection emulated-WAN sweep across 42 points (`none`, `corrupt_1`, `corrupt_t`, `silent_1`, `silent_t`, `mixed_t`) with pre-filled pools, uniform agreed round deadlines, 95\% percentile-bootstrap CIs, and exact blame counts.
- `wan_final_sign.csv`: Sieve emulated-WAN signing including economy and tail profiles, multi-key decisive leader points, and robust A3/B5 muted-link refill runs (`bw_model=nic`).
- `wan_final_prep.csv`: Sieve distributed Mode V preprocessing and KeyGen over the NIC-model emulated WAN (`bw_model=nic`) and $0$~ms local (`bw_model=local`), covering both the chosen batch sizes ($B = 31/23/18$, $\kappa = 256$, $L_{\mathrm{red}} = 2$) and $B = K$.
- `wan_nic_beskar.csv`: Beskar ML-DSA-44 leader-mode WAN sweep ($n \in \{3, 7, 31, 63, 127\}$).
- `wan_nic_quorus2.csv`: C11 Quorus 2.0 all-to-all WAN sweep ($n \in \{3, 7, 31, 63, 127\}$, ML-DSA-44/65/87 at $1$~Gbit/s and ML-DSA-65 at $100$~Mbit/s).
- `wan_nic_mithril.csv`: Mithril WAN sweep across $(n^*, n) \in \{(3,2), (3,3), (5,3), (5,5), (6,4), (6,6)\}$.
- `wan_nic_summary.csv`: unified NIC-model summary across Sieve and all baselines.

### 5. Real Seven-Region WAN Check (`scripts/multihost/`)

- `multihost_sign.csv`: real seven-region multi-host signing measurements across ML-DSA-44 and ML-DSA-65 ($n \in \{3, 7, 13\}$, plus Mithril $(3, 2)$) under Linux default `tcp_slow_start_after_idle = 1` (`rA_*`) and `tcp_slow_start_after_idle = 0` (`rB_*`) with synchronized `CLOCK_REALTIME` timestamps.
- `wan_aws_summary.csv`: Pass A vs.\ Pass B vs.\ emulated-twin summary table produced by `scripts/multihost/analyze_real.py` backing Table 5 (`tab:eval-aws`).

### 6. Sustained Throughput Runs (Emulated WAN)

- `points.csv`: per-point measurements across offered Poisson rates, core budgets ($1, 2, 4$ cores/party), parameter sets (ML-DSA-44/65), quorum sizes ($n \in \{3, 31\}$), profiles (`balanced`, `economy`), release modes (`all`, `leader`), and egress priority (`base` FIFO vs. `prio` strict online priority).
- `saturation.csv`: per-configuration saturation throughput (`saturation_rate`), analytical and in-run ceilings, stable offered rate, CPU and NIC utilisation, and binding resource.

## Verification Tolerances

### Final-Sweep Checker (`repro/final_check.py`, invoked by `repro/check_results.py --final`)

Configurations are matched on exact metadata keys (`param_set`, `system`, `n`, `bandwidth_mbps`, `bw_model` for paired signing; `param_set`, `online`, `n`, `fault_kind` for fault injection; `param_set`, `online`, `n`, `bandwidth_mbps`, `bw_model`, `profile`, `release`, `r1_header` for signing profiles; `param_set`, `config`, `network`, `bandwidth_mbps`, `bw_model`, `n`, `phase`, `B` for preprocessing; `protocol`, `param_set`, `n`, `active`, `bandwidth_mbps`, `bw_model` for baselines; `param`, `n`, `cores`, `profile`, `release` for sustained throughput). Missing references are reported as `NOT_RUN` (not compared). Hardware-dependent CPU times and small-sample tails are reported without pass/fail checks.

| Dataset | Metric | Minimum Sample Guard | Tolerance |
| :--- | :--- | :--- | :--- |
| `wan_paired_sign.csv` | `lat_req_median_ms` | `completed >= 10` | $\pm 30\%$ |
| `wan_paired_sign.csv` | `traffic_per_party` (leader) / `bytes_per_party` (all-to-all, Quorus 2.0) | `completed >= 10` | $\pm 15\%$ (wave-retry variance) |
| `wan_fault_sign.csv` | `unverified`, `honest_blamed`, `blame_missing` | any completed point | exact `0` |
| `wan_fault_sign.csv` | `lat_req_median_ms` | `completed >= 10` | $\pm 30\%$ |
| `wan_final_sign.csv` | `lat_req_median_ms` | `completed >= 10` | $\pm 30\%$ |
| `wan_final_sign.csv` | `traffic_per_party` (leader) / `bytes_per_party` (all-to-all) | `completed >= 10` | $\pm 15\%$ (wave-retry variance) |
| `wan_final_prep.csv` | `bytes_per_attempt` | `phase == prep` | $\pm 3\%$ |
| `wan_final_prep.csv` | `rounds` | `phase == prep` | $\pm 0.01$ (exact) |
| `wan_nic_beskar.csv`, `wan_nic_quorus2.csv`, `wan_nic_mithril.csv` (and `wan_nic_summary.csv`) | `latency_median_ms` (`sig_lat_median_ms` / `lat_median_ms`) | `repeats >= 10` | $\pm 30\%$ |
| `saturation.csv` | `saturation_rate` | sustained run present (`overloaded_points >= 1` and `duration_s >= 60`) | $\pm 35\%$ (compute/NIC-dependent sustained rate) |
| `points.csv` | `offered_rate` / `achieved_rate` sanity (`achieved_rate > 0`, `lat_median_ms > 0`) | any sustained point present | positive finite check (plus $\pm 35\%$ vs. reference `lat_median_ms` for matching `prio` / below-saturation points when `duration_s >= 60`) |

### Standard / Smoke Checker (`repro/check_results.py`)

`repro/check_results.py` classifies checks into five tolerance classes:

- **Class E (Exact)**: analytical cost-model values, pool bounds, preprocessing/KeyGen/Import/UF soundness bounds, single-batch payload bytes, round counts, and zero locality disagreements (`0`). Checked to printed precision.
- **Class D (Deterministic)**: empirical locality means ($\pm 0.01$ at $\ge 10^6$ attempts, $\pm 0.03$ in `--smoke`, exact at $10^8$ attempts) and fixed-seed single-host bytes ($\pm 10\%$ with fewer repeats).
- **Class P (Propagation)**: emulated-WAN NIC-model medians (Sieve from `wan_final_sign.csv`, baselines from `wan_nic_summary.csv` / `wan_nic_*.csv`), checked within $\pm 3\%$ in `--full` and $\pm 5\%$ in `--smoke`/`--quick` whenever $n + 1$ physical cores are available.
- **Class R (Random retries)**: unseeded retry-dependent means ($\pm 25\%$ in `--full`, $\pm 40\%$ in `--smoke`/`--quick`).
- **Class C (Compute)**: cross-ISA SIMD speedup ratios (Horner AVX2 $\ge 15\times$, AVX-512 $\ge 30\times$; 23-bit unpack AVX-512 $\ge 20\times$; online R1 NTT/seq at $n = 127$ $\ge 2.0\times$), cross-protocol CPU ratio (Quorus 2.0 vs. Sieve at $n = 3$ $\ge 10\times$), and Beskar CPU-bound WAN medians at $n \ge 63$ ($\pm 30\%$).
