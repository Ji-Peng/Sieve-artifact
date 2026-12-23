# Emulated-WAN and Sustained Reproduction Guide

Run `./scripts/reproduce.sh --quick --jobs 8` for a small-quorum functional sweep, or `./scripts/reproduce.sh --full --jobs 8` for the complete paper matrix. Both modes invoke `repro/final_sweep.py` under the per-party NIC bandwidth model (`--bw-model nic`).

## Hardware and Run-Time Requirements

- **`--quick`**: $\ge 8$ physical cores and 16 GB RAM (~15--30 minutes). Runs 3 requests per paired WAN point at $n = 3$ (3 rotated chunks $\times$ 1 req), 2 small robust fault-injection points (ML-DSA-65 A3 $n = 5$ `silent_1` and B5 $n = 4$ `corrupt_1`, 3 requests each), economy/tail profiles at $n = 3$, robust A3/B5 refill checks at $n \in \{4, 5\}$, preprocessing at $n = 3$, Go baselines at $n = 3$, and a reduced sustained-throughput step (ML-DSA-65, $n = 3$, 2 cores/party, balanced, 3 FIFO rates + 1 online-priority rate, 20 s each). All remaining points are marked `SKIP` in `planned_points.csv` and `manifest.tsv` with explicit reasons. Use `--only <groups>` or `--skip <groups>` (e.g., `--only fault` or `--only wan`) to run a subset. Quick mode validates the end-to-end pipeline; it is not a tail-latency or full-duration saturation estimate.
- **`--full`**: up to 128 allocated physical cores for $n = 127$ paired signing and $n = 31$ four-core sustained runs (~8--16 hours sequentially depending on core count). Memory needs are about 1 GB per party for preprocessing (~128 GB at $n = 127$), ~7.2 GB per party for $N = 300$ pre-filled robust pools in the fault-injection sweep, and up to ~420 GB for the $n = 31$ four-core sustained configurations (`W = 12--16` concurrent preprocessing batches per party). Use `--max-n 31` on 32-core hosts. The process affinity mask determines available physical cores; points whose core requirement exceeds the mask are recorded as `SKIP` with a reason.

## Tests and Point Accounting

Both modes configure with `-DSIEVE_CT_TEST=ON` when Valgrind and `<valgrind/memcheck.h>` are available, and run the CTest suite (including `test_notice`, `test_notice_e2e`, `test_notice_e2e_tls` when built with OpenSSL $\ge 3.5$, `test_barrier_wan`, `test_sustained`, and KATs) followed by `test_ct` under Valgrind Memcheck. When Valgrind or its header is unavailable, `ct_test` is recorded as `SKIP` with the reason. Any test failure fails the command.

`planned_points.csv` records every planned configuration before execution, and `manifest.tsv` logs each outcome (`OK`, `SKIP`, `FAILED`). `repro/check_plan.py` enforces that every planned point is accounted for; any failed or unapproved-skip point exits non-zero. Pass a fresh `--results-dir` or `--force` to archive an existing directory before re-running.

## Sweep Contents

- **Paired online signing (`raw/wan_paired/`, `csv/wan_paired_sign.csv`, `csv/paired_diff.csv`)**: interleaves Sieve all-to-all (`--r1-header shared`), Sieve leader-fallback (`--leader-only-r3`, wave-0 leader-only R3 with Round-4 status and all-to-all fallback from wave 1, including abort notices), and C11 Quorus 2.0 across 3 Latin-square rotated chunks per `(param, n, bw)` point (`100+100+100` for $n \le 31$, `34+33+33` for $n \ge 63$; `1+1+1` in `--quick`), sharing a fresh dealer key and presignature pool per chunk (`--bench-reuse-pool`). `repro/aggregate_paired.py` computes medians, means, and p95 with 95\% stratified percentile-bootstrap CIs (2,000 resamples, seed `20261201`) plus paired Sieve-vs-Quorus 2.0 differences.
- **Fault-injection robust-mode sweep (`raw/wan_fault/`, `csv/wan_fault_sign.csv`)**: runs Modes A3 ($n \ge 4t + 1$) and B5 ($n \ge 3t + 1$) with pre-filled robust pools under uniform quorum-wide agreed deadlines (`--round-timeout-ms`, `--t0-clock mono`, `--t0-base-file`, `--t0-period-ms`) across 42 points (`none`, `corrupt_1`, `corrupt_t`, `silent_1`, `silent_t`, `mixed_t`) in `--full` and 2 small points in `--quick`, using `--test-corrupt <round>:0` and `--test-stop-reading`. `repro/aggregate_fault.py` reports latencies with 95\% percentile-bootstrap CIs and audits signature verification and exact blame.
- **Additional wave profiles and robust refills (`raw/final_sign/`, `csv/wan_final_sign.csv`)**: runs economy and tail wave profiles, 3-key decisive ML-DSA-65 leader points ($n \in \{3, 31\}$), and on-demand-refill A3/B5 runs.
- **Distributed preprocessing (`raw/final_prep/`, `csv/wan_final_prep.csv`)**: covers the chosen Mode V configuration ($B = 31/23/18$, $\kappa = 256$, $L_{\mathrm{red}} = 2$, $33/38$ rounds) and the $B = K$ comparison over both $1$~Gbit/s (and $100$~Mbit/s for ML-DSA-65) emulated WAN and $0$~ms local TCP.
- **Go baselines (`raw/beskar_*`, `raw/mithril_*`)**: run under the same per-party NIC bandwidth model.
- **Sustained throughput (`raw/sustained/`, `csv/points.csv`, `csv/saturation.csv`)**: driven by `scripts/run_sustained.sh` and aggregated by `repro/aggregate_sustained.py`. Full mode covers all 253 points (ML-DSA-44 and ML-DSA-65, $n \in \{3, 31\}$, 1/2/4 cores/party, balanced and economy, all-to-all and leader-fallback, shared FIFO egress plus strict online egress priority and deeper-pipeline variants).

## Outputs and Verification

- `final_tables.tex`: standalone measured table report generated by `repro/final_tables.py` (Table 1 preview rows, Table 5 paired online signing with 95\% CIs and notice bytes included in leader mode, Table 6 real seven-region WAN summary when present, Table 7 fault injection, Table 8 preprocessing, sustained saturation and FIFO-vs-priority latency tables, and kernel timings). Missing points are never imputed from reference data.
- `csv/final_checks.csv`: configuration-matched comparison against `repro/expected/` produced by `repro/final_check.py` using the tolerances documented in `repro/expected/README.md`. Quick mode skips latency and sustained-saturation pass/fail comparisons when sample counts are below 10 requests or durations are under 60 s.
- `env.txt`, `provenance.txt`, `ctest.log`, `runtime_seconds.txt`: hardware/toolchain metadata, build flags, script hashes, and scrubbed test logs.

To regenerate the complete reference report (`results/repro.pdf` and `results/final_tables.pdf`) directly from `repro/expected/` in seconds without running experiments, run:

```bash
./scripts/reproduce.sh --tex-only --from-expected
```

To compile `final_tables.tex` manually inside a results directory, run:

```bash
TZ=UTC latexmk -pdf -synctex=1 final_tables.tex
```

TLS tests require OpenSSL $\ge 3.5$ (built via `scripts/build_openssl.sh` and passed via `-DOPENSSL_ROOT_DIR=<prefix>`) and generate temporary ML-DSA-65 credentials via `scripts/gen_test_pki.sh` (using `$OPENSSL`). Channels enforce `X25519MLKEM768` key exchange, `ML-DSA-65` mutual authentication, and AES-GCM records.
