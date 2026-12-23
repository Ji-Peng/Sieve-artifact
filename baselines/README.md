# Baselines

Scripts and drivers to fetch, build, and benchmark the threshold ML-DSA baselines under the same localhost multi-process link emulation as `scripts/run_eval.sh` (uniform one-way delay, or with `--wan` the seven-region emulated WAN of `scripts/wan/README.md`).

## Pinned Implementations and Licences

| Baseline | Upstream / Location | Version / Commit | Licence |
| :--- | :--- | :--- | :--- |
| **Beskar** (online phase, dealer prep, ML-DSA-44) | `https://github.com/skolby/Beskar-Threshold-ML-DSA` | `ae6a645099c0bc6aeb45c801d1206f717a5d59c4` | BSD-3-Clause (modified CIRCL licence in upstream `LICENSE`) |
| **Mithril** (dishonest majority, $n^* \le 6$) | `https://github.com/Threshold-ML-DSA/Threshold-ML-DSA` | `66e269e75dd8f5d722675a3d276a1aedc58bc4ef` | `implementation/` is a CIRCL fork under BSD-3-Clause; `go-libp2p/` is MIT (no top-level licence file upstream) |
| **Quorus 2.0** (4-round online phase) | `baselines/quorus2/q2_online.{h,c}` | C11 re-implementation of `https://eprint.iacr.org/2026/3044` (Section 5) | Apache-2.0 (same licence as Sieve) |
| **Quorus 2.0 + lookups** (3-round online phase) | `baselines/quorus2/q2lut_online.{h,c}` | C11 re-implementation of `https://eprint.iacr.org/2026/3044` (Appendix J) | Apache-2.0 (same licence as Sieve) |

`beskar.patch` and `mithril-netbench/main.go` are derivative transport wrappers for the respective BSD-3-Clause codebases and carry BSD-3-Clause terms.

## Setup and Checksummed Fallback (`fetch.sh`)

Run `baselines/fetch.sh` once (or let `baselines/run_baselines.sh` invoke it automatically on a fresh checkout):

```bash
./baselines/fetch.sh            # clones/verifies repos, applies patches, installs Go if needed, builds binaries
./baselines/fetch.sh --verify   # verifies existing checkouts and binaries without network access
./baselines/fetch.sh --tarball  # uses checksummed GitHub tarballs without git
```

- **Go toolchain**: Beskar requires Go >= 1.25.7. When `go` is missing or older than 1.25.7, `fetch.sh` downloads Go `1.26.11` from `https://go.dev/dl/` into `baselines/go/` (user space, no root privileges) and verifies its SHA-256:
  - `go1.26.11.linux-amd64.tar.gz`: `9849f4e04ee35303714e34fbc3ac8ab44ea3e448a95aa182f91e3b9b79c710ec`
  - `go1.26.11.linux-arm64.tar.gz`: `6c2f29b458b5add0835f18b776f69c8881a6d88428f1484a6da55755e620757e`
- **Archive SHA-256s** (used when `git` is unavailable or `--tarball` is passed):
  - Beskar (`ae6a645099c0bc6aeb45c801d1206f717a5d59c4`): `65a60631d1a94a02c0ab1b589ac760c6cc572e042ef3c05e9a5db3659eeff4e8`
  - Mithril (`66e269e75dd8f5d722675a3d276a1aedc58bc4ef`): `3fb0409074d93949e4aec10379a8ca9ad729683c3d40c0b83f2835877159f450`
- **Build flags**: Both Go baselines build with `GOTOOLCHAIN=local`, `GOFLAGS=-mod=readonly`, `CGO_ENABLED=0`, `-trimpath`, and `GOAMD64=v3` on AVX2-capable x86-64 hosts (`v1` fallback otherwise), recording exact flags and binary SHA-256s in `baselines/build-info.txt`.

## Scope Notes and Validation

1. **Beskar (`beskar.patch`)**: Upstream Beskar implements ML-DSA-44 online signing (`K = 8`, leader-only Round 3 where only party 1 finalizes) with trusted-dealer preprocessing distributed by the leader before each batch (excluded from online timing and byte counts). `beskar.patch` touches only `src/network/` (`cmd/main.go`, `party.go`, `wire.go`, `wan.go`) to add link emulation (uniform delay or RTT matrix, jitter, sender timestamps, and a bandwidth limit per party interface or, with `-bw-model link`, per directed link), byte/CPU counters, batch retry until acceptance, signature verification, and `-timeout`. Protocol and cryptographic packages are untouched.
2. **Mithril (`mithril-netbench/main.go`)**: Supports $2 \le n \le n^* \le 6$ across ML-DSA-44/65/87 without preprocessing; configuration $(6, 5)$ on ML-DSA-65 uses $K = 1200$ parallel sessions per attempt. `mithril-netbench/main.go` wraps the unmodified `thmldsa{44,65,87}` packages in a binary TCP mesh with the identical link model.
3. **Quorus 2.0 (`baselines/quorus2/q2_online.{h,c}`)**: Public source code for Quorus 2.0 (`https://eprint.iacr.org/2026/3044`) is not available, so we implement its 4-round online signing phase (Section 5: subgroup $G_v = g^{w_{1,v}}$ commitments, five-block $\mathsf{LTBits}$ checks, degree-23 score polynomials, and degree-$2t$ masked release) in C11 on top of the same AVX2/AVX-512/NEON $\mathbb{F}_q$ kernels and plain TCP harness (`sieve_party_* --protocol quorus2`, `scripts/run_eval.sh --protocol quorus2`, tested in `tests/test_quorus2.c`). Validation against Tables 8--10 of `https://eprint.iacr.org/2026/3044` at $n = 3$ ($K = 9 / 11 / 8$):
   - Single-batch payload per party: `425.7 / 714.6 / 708.1 KB` measured vs. `0.4 / 0.7 / 0.7 MB` reported.
   - Single-batch CPU per party: `7.8 / 14.0 / 13.2 ms` measured vs. `16 / 26 / 27 ms` reported (our AVX-512 C11 baseline is roughly $2\times$ faster in local CPU than the reported prototype).
4. **Quorus 2.0 + lookups (`baselines/quorus2/q2lut_online.{h,c}`)**: C11 implementation of the 3-round virtual-lookup online variant of Quorus 2.0 (`https://eprint.iacr.org/2026/3044`, Appendix J, Procedure 27 and Protocol 28: subgroup $G_v = g^{w_{1,v}}$ commitments, local completion of low-bit lookup masks from $w_1$ and $[\phi_j]$, $\nu + 1$ shared $\mathbb{F}_q$ cells per norm test with $\nu = 512 / 1024 / 512$ plus a wrap-around cell $\star$ for $q - 1$, contiguous cyclic window evaluation, and degree-$2t$ masked release) with trusted-dealer preprocessing bundles distributed outside online timing and byte counters (`sieve_party_* --protocol quorus2lut`, `scripts/run_eval.sh --protocol quorus2lut`, `analysis/cost_model.py --protocol quorus2lut`, tested in `tests/test_quorus2lut.c`). Validation against Appendix J Table 27 of `https://eprint.iacr.org/2026/3044` for ML-DSA-44 / -65 / -87:
   - Per-attempt online payload per party at $n = 3$ ($11.872 / 16.288 / 22.176\text{ KB}$ per peer): `23.744 / 32.576 / 44.352 KB` (`0.023744 / 0.032576 / 0.044352 MB`) measured vs. `0.024 / 0.033 / 0.044 MB` reported (single-batch payload at $K = 9 / 11 / 8$: `213.7 / 358.3 / 354.8 KB`; trusted-dealer presignature bundle per party per attempt: `3.041 / 8.326 / 5.702 MB`).
   - Per-attempt online payload per party at $n = 7$: `71.232 / 97.728 / 133.056 KB` (`0.071232 / 0.097728 / 0.133056 MB`) measured vs. `0.071 / 0.098 / 0.133 MB` reported.

## Running Baselines

```bash
./baselines/run_baselines.sh --quick                      # smoke run into results/raw/baselines/
./baselines/run_baselines.sh                              # full local delay sweep (0, 25, 50, 100 ms)
./baselines/run_baselines.sh --wan --bandwidths "1000"    # seven-region emulated WAN sweep
```
