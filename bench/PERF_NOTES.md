# Implementation and Performance Notes

## 1. Correctness Contract and Measurement Methodology

- **Canonical field representation**: All public interfaces represent elements of $\mathbb{F}_q$ ($q = 8{,}380{,}417 = 2^{23} - 2^{13} + 1$) as canonical unsigned residues in $[0, q)$.
- **Cross-backend bit-identity**: The portable C11 reference backend (`ref`), x86-64 SIMD backends (`avx2`, `avx512`), and AArch64 SIMD backend (`neon`) produce bit-identical outputs across all field, gate, Shamir, Reed-Solomon decoding, packing, and sparse-challenge kernels, verified by differential and fault-injection tests under `ctest`.
- **Protocol invariants**: Distributed Mode V preprocessing (`src/prep/prep.c`) and online threshold signing (`src/protocol/online.c`) support both sequential Shamir evaluation points (`SHAMIR_POINTS_SEQ`, $\alpha_i = i$) and root-of-unity evaluation points (`SHAMIR_POINTS_NTT`, $\alpha_i = \omega_N^i \bmod q$, $N = 2^{\lceil \log_2(n + 1) \rceil} \le 256$).
- **Timing harness**: Single-core CPU time and cycle counts are measured with serializing cycle counters (`lfence; rdtsc` on x86-64, `isb; mrs cntvct_el0` on AArch64) and `CLOCK_MONOTONIC` across `bench_kernels`, `bench_online_{44,65,87}`, `bench_prep_{44,65,87}`, `bench_keygen_{44,65,87}`, and `bench_sign_{44,65,87}`. Compile-time sub-phase counters (`-DSIEVE_ENABLE_PROFILE=ON`) compile out to zero-cost no-ops in default Release builds.

## 2. Core Algorithmic and SIMD Design Choices

### 2.1 Distributed Preprocessing and $\mathbb{F}_{q^4}$ Verification

1. **L2-tiled in-place coset reduction (`mpc_coset_reduce_ip` in `src/mpc/mpc_mul.c`, `fq_ntt_16_*` and `fq4_tile16_*` in `src/fq/`)**:
   - Batched inner-product verification (`verify1` and `verify2`) uses dispatched 16-lane SIMD radix-2/radix-4 NTT butterflies, fused inverse-NTT scaling and coset twisting (`fq_ntt_16_scale_twist`), and lazy 64-bit $\mathbb{F}_{q^4} \times \mathbb{F}_q$ tile accumulators (`fq4_tile16_acc_fq`, `fq4_tile16_flush`). Tiling the first reduction pass in L2 cache in-place keeps peak RSS at $n = 3$ between 0.86 GB (ML-DSA-44) and 1.43 GB (ML-DSA-65) with $\ell_{\mathrm{ver}} = 2$.
2. **Toeplitz-NTT sequence extrapolation (`fq4_seq_extrapolate_scalars_pair` in `src/mpc/fq4.c`)**:
   - Terminal inner-product verification reduces sequential node extrapolation $(P(1), \dots, P(m_{\mathrm{rem}})) \mapsto P(s)$ ($m_{\mathrm{rem}} \le 2\kappa$) to a single cyclic convolution between barycentrically weighted inputs $w_j y_j$ and the Cauchy kernel $(s - j)^{-1}$ via a 16-lane radix-2 NTT of length $N \le 8192$ over $\mathbb{F}_q$ ($\approx 0.24\text{ ms}$ per attempt).
3. **Vectorized Tonelli--Shanks square root (`fq_vec_pow_512_1023` in `src/fq/`, `sqrt_ht_*` in `src/prep/prep.c`)**:
   - Evaluates the fixed 14-multiply addition chain $v \mapsto (v^{512}, v^{1023})$ across 16 AVX-512, 8 AVX2, or 4 NEON lanes and resolves the remaining 2-adic discrete logarithm in $\mu_{2^{13}}$ via an $O(1)$ lookup in a precomputed 16,384-slot table ($0.37\text{--}0.68\text{ ms}$ per attempt).
4. **Streaming $\mathbb{F}_{q^4}$ degree checks and de-linearization (`fq4_pow_dot_fq`, `fq4_delin_scalars` in `src/fq/`)**:
   - Computes 4-stream SIMD $\mathbb{F}_{q^4}$ geometric-power inner products and triple scaling in a single streaming pass without intermediate power-table allocations.
5. **Sum-over-subsets candidate normalization (`mask_cand_normalize` in `src/prep/prep.c`)**:
   - Builds the $3^5 = 243$ signed-digit candidates per 5-bit window via a 5-stage subset-zeta butterfly over the $2^5 = 32$ subset masks followed by Gray-code sign updates.
6. **Transposed ChaCha20 PRG and EGF indicator convolution (`src/mpc/mpc_ctx.c`, `src/prep/prep.c`)**:
   - Generates 16 ChaCha20 keystream blocks in parallel across SIMD lanes for PRZS/PRSS share generation and evaluates slot-compaction indicator polynomials via 16-way blocked exponential generating function convolution.

### 2.2 Online Threshold Signing and Shamir Reconstruction

1. **In-loop hint check on pre-expanded $\hat{A}$ (`sieve_online_round3_recv` in `src/protocol/online.c`)**:
   - Verifies $\mathrm{UseHint}(h_k, v_k) = w_{1,k}$ directly on $v_k = A_k z' - c t_{1,k} 2^d \bmod^+ q$ computed from the cached expanded matrix $\hat{A}$ and shifted key component $\hat{t}_1 \cdot 2^d$, avoiding redundant `SHAKE128` matrix re-expansion on the online critical path while external callers and test harnesses additionally run full unmodified `mld_sign_verify`.
2. **Vectorized norm, decomposition, and hint packing (`src/protocol/online.c`)**:
   - Uses `mldsa-native` SIMD polynomial primitives (`mld_poly_reduce`, `mld_poly_chknorm`, `mld_poly_caddq`, `mld_poly_decompose`, `mld_make_hint`) and fuses $c \cdot s_1$ share accumulation directly into the final release buffer.
3. **Root-of-unity Shamir consistency and interpolation (`SHAMIR_POINTS_NTT` in `src/shamir/`)**:
   - Maps party $p \in \{1, \dots, N - 1\}$ to $\alpha_p = \omega_N^p \bmod q$, recovers the missing evaluation at $X = 1$ from $\sum_{j=0}^{N-1} \omega_N^j P(\omega_N^j) \equiv 0 \pmod q$, and checks all parity syndromes while extracting $P(0)$ in a single 16-lane length-$N$ inverse NTT ($O(N \log N)$ operations per coordinate; $2.7\text{--}5.1\times$ faster Round-1 consistency checks at $n = 127$ than dense dual-code matrix multiplication).
4. **Cache-line stride padding (`SIEVE_RECV_STRIDE` in `src/protocol/online.c`)**:
   - Pads per-party receive buffers by 64 bytes (`SIEVE_Z + 16` words) so cross-party column gathers at $n = 127$ distribute uniformly across L1d cache sets instead of aliasing on power-of-two strides.

## 3. Reference Performance Summary (x86-64 AVX-512, 3.60 GHz)

| Metric | ML-DSA-44 | ML-DSA-65 | ML-DSA-87 |
| :--- | ---: | ---: | ---: |
| Preprocessing Mode V ($\ell_{\mathrm{ver}} = 2$, $n = 3$, direct), MB / attempt | 3.25 | 4.44 | 5.66 |
| Preprocessing Mode V ($\ell_{\mathrm{ver}} = 2$, $n = 3$, direct), CPU ms / attempt | 48.6 | 76.9 | 92.8 |
| Preprocessing Mode V ($\ell_{\mathrm{ver}} = 2$, $n = 3$, direct), peak RSS (MB) | 861 | 1,390 | 1,289 |
| Online CPU (`ntt`, $n = 3$), R1 + R2 + R3(acc) kcyc / party | 44.4 | 66.9 | 80.9 |
| Online CPU (`ntt`, $n = 31$), R1 + R2 + R3(acc) kcyc / party | 82.0 | 110.8 | 130.4 |
| Online CPU (`ntt`, $n = 127$), R1 + R2 + R3(acc) kcyc / party | 248.4 | 318.3 | 405.8 |
| Distributed KeyGen ($\ell_{\mathrm{ver}} = 2$, $n = 3$), CPU ms / party | 2.40 | 4.01 | 3.79 |

## 4. AArch64 NEON Notes (Arm Neoverse-N1, 3.0 GHz, GCC 13.3)

- **Correctness**: All 23 `ctest` targets pass natively on AArch64 (both with the `mldsa-native` AArch64 assembly backend enabled by default and with the portable C fallback), matching `ref` bit for bit.
- **NEON Montgomery butterfly**: `fq_ntt_16_stages` uses precomputed twiddle companions $w' = w \cdot q^{-1} \bmod 2^{32}$ with `vhsubq_s32(vqdmulhq_s32(a, w), vqdmulhq_s32(vmulq_s32(a, w'), q))` and unsigned-minimum modular corrections (`vminq_u32`), running 2048-slot 16-lane NTT stages in $151.5\,\mu\text{s}$ ($2.20\times$ faster than auto-vectorized `ref` at $332.7\,\mu\text{s}$).
- **Representative NEON kernel and protocol medians**:

| Benchmark | Neoverse-N1 `ref` | Neoverse-N1 `neon` | Speedup |
| :--- | ---: | ---: | ---: |
| `lincomb` ($n = 3, m = 1024$) | 4,296 ns | 1,255 ns | 3.42x |
| `lincomb` ($n = 127, m = 1024$) | 176,383 ns | 37,186 ns | 4.74x |
| `consistency` ($n = 127, d = 63$) | 8,772,483 ns | 1,582,776 ns | 5.54x |
| `gate_eval` ($L = 47, D = 784$) | 191,633 ns | 41,246 ns | 4.65x |
| `unpack_fq_23` ($m = 1024$) | 3,567 ns | 341 ns | 10.45x |
| `fq_ntt_16_stages` (2048 slots) | 332,653 ns | 151,541 ns | 2.20x |

- **End-to-end AArch64 timings ($n = 3, t = 1$)**:
  - Mode V preprocessing ($\ell_{\mathrm{ver}} = 2$, direct): $178.2 / 279.3 / 336.7\text{ ms}$ per attempt (ML-DSA-44/65/87).
  - Online per-party round computation (`ntt`, ML-DSA-44): $5.9 / 23.6 / 18.8\,\mu\text{s}$ (`R1` / `R2` / `R3(acc)` at $n = 3$) and $271.3\,\mu\text{s}$ total at $n = 127$.
  - Localhost 3-party TCP signing (`scripts/run_local.sh -n 3 -r 200`): $1.08 / 1.91 / 1.41\text{ ms}$ median latency and $0.59 / 1.01 / 0.79\text{ ms}$ per-party CPU.
  - Single-party `mldsa-native` AArch64 reference (`bench_sign_* 2001`): $98.4 / 155.3 / 206.2\,\mu\text{s}$ sign and $37.6 / 61.5 / 100.6\,\mu\text{s}$ verify.

## 5. Remaining Compute Bottlenecks

- **Preprocessing**: Batched inner-product verification (`verify1 + verify2`) accounts for ~45% of local preprocessing CPU, dominated by length-2048 radix-2/radix-4 `fq_ntt_16_stages` passes over $\mathbb{F}_{q^4}$ shares, followed by multi-point polynomial folding (`~8%`) and Beaver multiplication wire packing (`~7%`).
- **Online**: At small $n$ ($n = 3$), online CPU ($12\text{--}22\,\mu\text{s}$ on x86-64 AVX-512) is balanced across `SampleInBall`/`SHAKE256` in Round 1, slot-parallel Horner gate evaluation and $c \cdot s_1$ NTT in Round 2, and $A z' - c t_1 2^d$ + hint checks in Round 3. At $n = 127$, unpacking 127 23-bit peer vectors (`374--654 KB`) and summing the 127-party linear combination dominate Round 3.

## 6. Runtime switches for ablations

The optimized kernels keep the previous code paths behind environment switches (read once per process), so before/after comparisons run from the same binary. All settings produce identical outputs and wire bytes.

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `SIEVE_GATE_KERNEL` | `0` plain Horner; `1` (default) split Horner with Shoup multiplication by the public opening; `2`/`3` (AVX-512 also `4`) split factor forced | Online gate evaluation (AVX-512, AVX2, NEON) |
| `SIEVE_NTT_PLAIN` | `1` per-stage reduced NTT; AVX-512 also `2` (companion twiddles, per-stage reduction); default lazy | 16-lane NTT kernels (AVX-512, AVX2, NEON) |
| `SIEVE_DELIN_PLAIN` | `1` per-slot weight progression; default weight table and vector boundary rows | Level-0 verifier de-linearisation |
| `SIEVE_PREP_THREADS` | `1` (default) to `16` | Worker threads inside one party for the level-0 verifier tiles (coset reduction and fold) |
| `SIEVE_TWIST_PLAIN` | `1` separate inverse NTT and twist passes; default fused (AVX-512, NEON; AVX2 keeps separate passes unless `SIEVE_TWIST_FUSE_AVX2=1`) | Level-0 coset extrapolation |
| `SIEVE_RECON_PLAIN` | `1` unpack then reconstruct; default fused on AVX-512 when n = 2t + 1 | Online Round-3 reconstruction |
| `SIEVE_NET_WAIT_PLAIN` | `1` 5 ms sleep slices and millisecond poll timeouts; default ppoll with nanosecond timeout (Linux) | Transport wait loop |
| `SIEVE_PRESIG_PREFETCH` | `1` prefetch the wave's presignature tables before the Round-1 wait; default off | Party application |
| `SIEVE_NET_STATS` | `1` print transport counters and signing-phase resource usage per party to stderr | Party application |
| `SIEVE_ENABLE_AVX512` (CMake) | `ON` (default) / `OFF` | `OFF` with `-march=x86-64-v3` builds an AVX2-only binary with no EVEX instruction |

Benchmark helpers: `bench_prep` honours `SIEVE_BENCH_REPLAY` (replay count), `SIEVE_BENCH_PRINT_SAMPLES=1` (per-replay times), `SIEVE_BENCH_READY_FILE`/`SIEVE_BENCH_GO_FILE` (start barrier for concurrent processes) and pins the replay to the lowest `SIEVE_PREP_THREADS` CPUs of its affinity mask. `bench_uarch` measures instruction latency/throughput and single-core bandwidth.
