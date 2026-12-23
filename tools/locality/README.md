# ML-DSA Rejection-Sampling Locality Validator

This directory contains a C11 test harness (`locality_check.c`) that empirically validates the rejection-sampling locality property of ML-DSA (FIPS 204) across all three parameter sets (`ML-DSA-44`, `ML-DSA-65`, and `ML-DSA-87`) against the vendored `mldsa-native` library (`third_party/mldsa-native`).

## What Is Checked

At startup, the harness exhaustively verifies that its literal FIPS 204 Algorithm 36 `Decompose` implementation (including the corner case $r^+ - r_0 = q - 1$) matches `mldsa-native`'s `mld_decompose` for all $r \in [0, q - 1]$.

For each of $N$ signing attempts:

1. **Key generation and expansion**: Every 1,000 attempts, a fresh key pair is generated deterministically with `mld_sign_keypair_internal` from a SHAKE256-derived seed, and $(A, \hat{s}_1, \hat{s}_2, \hat{t}_0)$ and $\hat{t}_1 \cdot 2^d$ are expanded using `mldsa-native` internals.
2. **Mask sampling**: The masking vector $y \in [-\gamma_1 + 1, \gamma_1]^\ell$ is sampled uniformly per attempt using `mldsa-native`'s FIPS 204 `ExpandMask` (`mld_yvec_init` / SHAKE256) from a deterministic per-attempt 64-byte seed.
3. **Commitment and decomposition**: $w = A y \bmod q$ is computed in the NTT domain via `mldsa-native`, and $(w_1, w_0) = \text{Decompose}(w)$ is computed per FIPS 204.
4. **Challenge generation**: A deterministic per-attempt 64-byte message representative $\mu$ (`MLDSA_CRHBYTES`, as required by FIPS 204 and `verify_extmu`) is hashed with `w1Encode(w1)` via SHAKE256 to produce $\tilde{c}$ ($\lambda / 4$ bytes), and $c = \text{SampleInBall}(\tilde{c})$.
5. **FIPS 204 secret-check decision**:
   - $\text{reject}_z \iff \|y + c s_1\|_\infty \ge \gamma_1 - \beta$
   - $\text{reject}_{r_0} \iff \|\text{LowBits}(w - c s_2 \bmod q)\|_\infty \ge \gamma_2 - \beta$
   - $\text{accept} = \neg\text{reject}_z \land \neg\text{reject}_{r_0}$
6. **Locality decision**:
   - $R_z = \{ i : |y_i| \ge \gamma_1 - 2\beta \}$, with $a_i = |y_i| - (\gamma_1 - 2\beta)$, $e_i = \text{sign}(y_i)$, $x_i = a_i + e_i (c s_1)_i$.
   - $R_r = \{ i : |w_{0,i}| \ge \gamma_2 - 2\beta \}$, with $a_i = |w_{0,i}| - (\gamma_2 - 2\beta)$, $e_i = -\text{sign}(w_{0,i})$, $x_i = a_i + e_i (c s_2)_i$.
   - Every slot value is asserted to satisfy $x_i \in [-\beta, 3\beta]$, and locality accepts iff no slot in $R_z \cup R_r$ has $x_i \ge \beta$.
7. **Equivalence, hints, and verification checks**:
   - Disagreements between the FIPS decision and the locality decision are counted (must be 0).
   - On every secret-check acceptance:
     - Asserts $\text{HighBits}(w - c s_2 \bmod q) = w_1$.
     - Computes $h = \text{MakeHint}(-c t_0, w - c s_2 + c t_0)$ and checks equality with the public hint $h'_i = [\text{HighBits}(A z - c t_1 2^d)_i \ne w_{1,i}]$ on every coefficient (must have 0 mismatches).
     - Checks the public post-conditions $\|c t_0\|_\infty < \gamma_2$ and $\text{wt}(h) \le \omega$ (failures are counted as `post_check_failures`).
     - When both post-checks pass, packs the full signature $(\tilde{c}, z, h)$ and verifies it with `mldsa-native`'s public `verify_extmu` entry point on the same $\mu$ (must have 0 failures).

## Building

Requires CMake (>= 3.16) and a C11 compiler. On x86-64 hosts with AVX2 and BMI2 support, the native `mldsa-native` backend is enabled automatically; pass `-DLOCALITY_USE_NATIVE_BACKEND=OFF` to force the portable C backend.

```bash
cmake -S tools/locality -B tools/locality/build
cmake --build tools/locality/build -j
```

Portable C backend build:

```bash
cmake -S tools/locality -B tools/locality/build-c -DLOCALITY_USE_NATIVE_BACKEND=OFF
cmake --build tools/locality/build-c -j
```

This builds three binaries:

- `tools/locality/build/locality_check_44` (`MLD_CONFIG_PARAMETER_SET=44`)
- `tools/locality/build/locality_check_65` (`MLD_CONFIG_PARAMETER_SET=65`)
- `tools/locality/build/locality_check_87` (`MLD_CONFIG_PARAMETER_SET=87`)

## Running

Pass the number of attempts `N` as an optional positional argument (defaults to `20000`):

```bash
./tools/locality/build/locality_check_44 20000
./tools/locality/build/locality_check_65 20000
./tools/locality/build/locality_check_87 20000
```

The program exits with status `0` iff all checks pass (zero disagreements, zero `HighBits` mismatches, zero slot-range violations, zero public-hint mismatches, zero `MakeHint` implementation mismatches, and zero signature verification failures), and exits nonzero otherwise.

## Output Format

Line 1 of `stdout` is a single machine-readable JSON object, followed by a concise human-readable summary:

- `param_set`: ML-DSA parameter set (`44`, `65`, or `87`).
- `attempts`, `keypairs`: Total attempts evaluated and key pairs generated.
- `secret_accepts`, `secret_accept_rate`: Attempts passing the $z$ and $r_0$ checks.
- `full_accepts`, `full_accept_rate`: Attempts also passing $\|c t_0\|_\infty < \gamma_2$ and $\text{wt}(h) \le \omega$.
- `post_check_failures`, `ct0_failures`, `hint_weight_failures`: Counts of attempts failing public post-checks after passing the secret checks.
- `disagreements`, `highbits_mismatches`, `slot_range_violations`, `public_hint_mismatches`, `make_hint_impl_mismatches`, `verify_failures`: Error counters (all must be `0`).
- `empty_at_risk_count`, `empty_at_risk_fraction`: Attempts with $|R_z| + |R_r| = 0$.
- `mean_r_z`, `mean_r_r`, `mean_r_total`, `max_r_z`, `max_r_r`, `max_r_total`: Means and maxima of $|R_z|$, $|R_r|$, and $|R_z| + |R_r|$.
- `hist_r_z`, `hist_r_r`, `hist_r_total`: Zero-indexed frequency histograms up to each observed maximum.
