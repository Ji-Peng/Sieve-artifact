# Sieve C11 Library (`src/`)

Static library `sieve` (and parameter-specialized targets `sieve_44`, `sieve_65`, `sieve_87`) implementing share arithmetic, Shamir secret sharing, polynomial gate evaluation, distributed preprocessing, dealer-free key generation, online threshold ML-DSA signing, and full-mesh networking over $\mathbb{F}_q$ ($q = 8{,}380{,}417 = 2^{23} - 2^{13} + 1$).

## Runtime SIMD Dispatch

Every performance-critical kernel provides a portable C11 reference implementation (`ref`) and bit-identical SIMD implementations for x86-64 (`avx2`, `avx512`) and AArch64 (`neon`). The active backend is selected automatically via CPUID / hardware capability detection on first call, or pinned explicitly at build time (`-DSIEVE_FORCE_BACKEND=ref|avx2|avx512|neon`) or runtime (`sieve_set_backend()`, declared in `src/dispatch.h`).

## Modules

| Directory | Public Headers | Responsibility |
| :--- | :--- | :--- |
| `src/fq/` | `fq.h` | Canonical $[0, q)$ modular arithmetic, Montgomery vector products, constant-time Fermat and batched inversion, `axpy`, 4-way dot products, lazy 64-bit linear combinations, 16-lane radix-2/radix-4 NTT butterflies (`fq_ntt_16_*`), vectorized $v \mapsto (v^{512}, v^{1023})$ chains, and $\mathbb{F}_{q^4}$ tile accumulators. |
| `src/shamir/` | `shamir.h` | Lagrange interpolation at $0$, vectorized dual Reed-Solomon parity-check consistency verification (both sequential $\alpha_i = i$ and root-of-unity $\alpha_i = \omega_N^i \bmod q$ evaluation points), checked reconstruction, share generation, and $O(n^2)$ Gao Reed-Solomon error location and decoding. |
| `src/gate/` | `gate.h` | Slot-parallel Horner evaluation of shared degree-$D$ polynomials, offline power-tuple shift conversion $H(V) = P(V - \xi)$, and degree-$4\beta$ threshold indicator polynomials $P_\beta$ for $\beta \in \{78, 196, 120\}$ (ML-DSA-44/65/87). |
| `src/sparse/` | `sparse.h` | Vectorized slot-major inner products between compacted secret-row shares and sparse FIPS 204 `SampleInBall` challenge vectors ($\tau \in \{39, 49, 60\}$). |
| `src/pack/` | `pack.h` | Base-$\delta$ ($\delta \in \{44, 16\}$) bit-packing and unpacking of $w_1$ high-bit shares and tight 23-bit byte serialization/deserialization of $\mathbb{F}_q$ share vectors. |
| `src/mpc/` | `mpc.h`, `fq4.h` | Honest-majority maliciously secure arithmetic MPC engine over $\mathbb{F}_q$ and $\mathbb{F}_{q^4}$: PRZS/PRSS share generation (16-lane ChaCha20), Beaver multiplication with batched $\mathbb{F}_{q^4}$ inner-product verification, Toeplitz-NTT sequence extrapolation, and `mpc_net_adapter_t` transport bridging. |
| `src/prep/` | `prep.h`, `keygen.h` | Dealer-free distributed presignature batch generation (Mode V oblivious compaction into $L \le 49$ slots with $\ell_{\mathrm{ver}} = 2$ verification), distributed key generation (`KeyGen`), and exact secret-key import (`Import`). |
| `src/protocol/` | `online.h`, `dealer.h`, `quorus2.h` | Three-round online threshold signing state machine (`abort` for $t < n/2$, robust `A3` for $t < n/4$, robust `B5` with identifiable abort for $t < n/3$), trusted-dealer presignature generator, in-process simulator, and native C11 re-implementation of the 4-round Quorus 2.0 online baseline. |
| `src/net/` | `net.h` | Non-blocking full-mesh TCP (and optional post-quantum TLS 1.3 via `-DSIEVE_ENABLE_TLS=ON` with OpenSSL $\ge 3.5$: `X25519MLKEM768` key exchange, `ML-DSA-65` certificates, and AES-GCM records) round-exchange layer with length-prefixed framing, per-peer payload and wire byte counters, and a user-space WAN link emulator (per-link one-way delay from a regional RTT matrix, bandwidth FIFO serialization, and Gaussian jitter). |

## Vendored FIPS 204 Primitives

Standard single-party ML-DSA operations (`ExpandA`, `SampleInBall`, polynomial NTT/INTT, `Decompose`, `MakeHint`, `UseHint`, `SHAKE128`/`SHAKE256` x1/x4, and `mld_sign_verify`) come from `third_party/mldsa-native` (v2.1.0, Apache-2.0 OR ISC OR MIT), compiled once per parameter set (`MLDSA_LVL=2, 3, 5`).
