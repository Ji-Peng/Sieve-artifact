#!/usr/bin/env python3
"""Analytical cost model for threshold ML-DSA (Sieve, Quorus 2.0, Beskar).

Models online communication, preprocessing multiplications, offline
communication, and presignature storage for ML-DSA-44, ML-DSA-65, and
ML-DSA-87 across party counts n in {3, 5, 7, 15, 31, 63, 127} with
threshold t = (n - 1) / 2.

The Sieve model follows the message schedule of the C implementation in
this repository (`src/prep/prep.c`, `src/protocol/online.c`): every term
counts the field elements or bytes that one party actually puts on the
wire.  `--check` compares the model against the byte counters that
`scripts/run_eval.sh` records (columns `bytes_per_party`, `kb`, `rounds`).

Conventions:
- A field element of F_q (q = 8,380,417) occupies 23 bits on the wire;
  a message of m elements occupies ceil(23 m / 8) bytes.  An element of
  the verification field F_{q^4} counts as 4 elements of F_q.
- Beskar's own wire and storage formulas use 24-bit (3-byte) F_q words;
  they are kept as published.
- Decimal KB = 1,000 bytes and MB = 1,000,000 bytes.
- Standard library only (Python 3).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import sys
from dataclasses import dataclass
from typing import Any


Q = 8_380_417
Q_BITS = 23
RING_N = 256
PARTY_COUNTS = (3, 5, 7, 15, 31, 63, 127)

# Quorus 2.0 / ATLAS-Goyal-Song backend parameters as published.  Each
# F_{q^4} verification instance has soundness error below 2^-65 per batch;
# Sieve runs GS_DEFAULT_VERIFY_REPS = 2 independent instances.
GS_KAPPA = 4096
GS_EXT_DEGREE = 4
GS_VERIFIER_CHALLENGES = 3
GS_DEFAULT_VERIFY_REPS = 2

# Sieve online Round-1 tag sent in the clear: session id (32 B), attempt id
# (8 B, little endian) and the message representative mu (64 B).  The
# quorum is part of the session id.
SIEVE_TAG_BYTES = 32 + 8 + 64

# Sieve preprocessing: mask-candidate products per stage (squares of the
# 23 bases excluded), see `sieve_prep_schedule`.
SIEVE_MASK_STAGE1_PRODUCTS = 42
SIEVE_MASK_STAGE2_PRODUCTS = 55
# Range flags of mask candidates are opened packed, 22 flag bits per F_q word.
SIEVE_FLAGS_PER_WORD = 22


def wire_bytes(num_elems: int | float) -> float:
    """Bytes of one message carrying `num_elems` F_q elements (23-bit packing)."""
    if num_elems <= 0:
        return 0.0
    return float(math.ceil(Q_BITS * num_elems / 8.0))


@dataclass(frozen=True)
class MLDSAParams:
    """FIPS 204 ML-DSA parameter set and protocol sizing constants."""

    name: str
    k: int
    l: int
    b_y: int
    eta: int
    tau: int
    gamma1: int
    gamma2: int
    delta: int
    beta: int
    omega: int
    lambda_sec: int
    # Measured single-attempt acceptance probability of the secret-key
    # checks (fraction of 10^8 attempts that pass both norm bounds).
    p_acc: float
    # Parallel attempts per online batch (also the preprocessing batch size
    # B of the implementation) and the pool tail parameter u (candidate
    # pools fail with probability <= 2^-u).
    k_fixed: int
    pool_u: int
    # Sieve compaction pool size L (overflow probability <= 2^-128).
    sieve_L: int
    # Base-delta w1 packing factor m: m commitment coefficients in [0, delta)
    # are packed into one F_q element (delta^m < q).
    w1_pack_m: int
    # Quorus 2.0 CommitMask product count a_delta (104 + 1 [+ 4 if delta=44]).
    quorus_a_delta: int
    # Beskar LUT prime modulus p >= 2*beta + 1.
    beskar_p: int

    @property
    def W(self) -> int:
        """Number of commitment coefficients k * N."""
        return self.k * RING_N

    @property
    def Z(self) -> int:
        """Number of response coefficients l * N."""
        return self.l * RING_N

    @property
    def D(self) -> int:
        """Total norm-checked coefficients W + Z."""
        return self.W + self.Z

    @property
    def w1_packed_elems(self) -> int:
        """Number of base-delta packed F_q elements for w1."""
        return math.ceil(self.W / self.w1_pack_m)

    @property
    def w1_packed_bytes(self) -> int:
        """Bytes of the packed w1 shares at 23 bits per F_q element.

        The shares are uniform field elements, so they cannot be packed
        below log2(q) ~ 23 bits each.  For comparison, the plain w1 needs
        ceil(W * log2(delta) / 8) = 699 / 768 / 1024 bytes.
        """
        return int(wire_bytes(self.w1_packed_elems))

    @property
    def w1_packed_bytes_24bit(self) -> int:
        """Packed w1 at 3 bytes per F_q word (Beskar's published convention)."""
        return self.w1_packed_elems * 3

    @property
    def w1_plain_bits(self) -> int:
        """Information-theoretic size of w1: ceil(W * log2(delta)) bits."""
        return math.ceil(self.W * math.log2(self.delta))

    @property
    def beskar_m_p(self) -> int:
        """Bit-length ceil(log2(p)) of Beskar's LUT modulus."""
        return math.ceil(math.log2(self.beskar_p))

    @property
    def k_90(self) -> int:
        """Smallest K such that 1 - (1 - p_acc)^K >= 0.9."""
        k_val = 1
        while 1.0 - (1.0 - self.p_acc) ** k_val < 0.9:
            k_val += 1
        return k_val


PARAM_SETS: tuple[MLDSAParams, ...] = (
    MLDSAParams(
        name="ML-DSA-44",
        k=4,
        l=4,
        b_y=18,
        eta=2,
        tau=39,
        gamma1=1 << 17,
        gamma2=95_232,
        delta=44,
        beta=78,
        omega=80,
        lambda_sec=128,
        p_acc=0.2327,
        k_fixed=9,
        pool_u=160,
        sieve_L=47,
        w1_pack_m=4,
        quorus_a_delta=109,
        beskar_p=157,
    ),
    MLDSAParams(
        name="ML-DSA-65",
        k=6,
        l=5,
        b_y=20,
        eta=4,
        tau=49,
        gamma1=1 << 19,
        gamma2=261_888,
        delta=16,
        beta=196,
        omega=55,
        lambda_sec=192,
        p_acc=0.1953,
        k_fixed=11,
        pool_u=224,
        sieve_L=49,
        w1_pack_m=5,
        quorus_a_delta=105,
        beskar_p=397,
    ),
    MLDSAParams(
        name="ML-DSA-87",
        k=8,
        l=7,
        b_y=20,
        eta=2,
        tau=60,
        gamma1=1 << 19,
        gamma2=261_888,
        delta=16,
        beta=120,
        omega=75,
        lambda_sec=256,
        p_acc=0.2580,
        k_fixed=8,
        pool_u=288,
        sieve_L=46,
        w1_pack_m=5,
        quorus_a_delta=105,
        beskar_p=241,
    ),
)

PARAMS_BY_NAME: dict[str, MLDSAParams] = {p.name: p for p in PARAM_SETS}

# Reported offline communication in MB per party per attempt from Beskar Table 8
# (includes F_Prep, F_BitDec, and BuildLUT). Entries not reported are None.
BESKAR_TABLE8_OFFLINE_MB: dict[str, dict[int, float | None]] = {
    "ML-DSA-44": {3: 9.7, 5: None, 7: 22.1, 15: 57.0, 31: 167.4, 63: 547.7, 127: None},
    "ML-DSA-65": {3: 10.8, 5: None, 7: 25.7, 15: 69.1, 31: 213.5, 63: 731.5, 127: None},
    "ML-DSA-87": {3: 11.4, 5: None, 7: 28.9, 15: 81.8, 31: 260.4, 63: 903.8, 127: None},
}


# ---------------------------------------------------------------------------
# Combinatorial and arithmetic helpers
# ---------------------------------------------------------------------------


def field_elems_to_bytes(count: float, bits_per_elem: int = Q_BITS) -> float:
    """Convert a count of field elements to bytes (exact rational float)."""
    return count * bits_per_elem / 8.0



def pool_size(m: int, p: float, u: int) -> int:
    """Compute Pool(m, p, u) = min{N : Pr[Bin(N, p) < m] <= 2^-u}.

    Evaluates the lower binomial tail in log-space by summing backward from
    k = m - 1 until terms fall below exp(-60) relative to the leading term,
    then finds the exact minimal N by binary search.
    """
    target = -u * math.log(2.0)
    lp = math.log(p)
    l1p = math.log1p(-p)

    def log_lower_tail(n_trials: int) -> float:
        k_idx = m - 1
        lgn = math.lgamma(n_trials + 1)
        log_term = (
            lgn
            - math.lgamma(k_idx + 1)
            - math.lgamma(n_trials - k_idx + 1)
            + k_idx * lp
            + (n_trials - k_idx) * l1p
        )
        max_lt = log_term
        acc = 1.0
        cur = log_term
        while k_idx > 0:
            cur += math.log(k_idx) - math.log(n_trials - k_idx + 1) + l1p - lp
            if cur - max_lt < -60.0:
                break
            acc += math.exp(cur - max_lt)
            k_idx -= 1
        return max_lt + math.log(acc)

    lo = m
    hi = max(m + 10, int(math.ceil(m / p * 1.15)) + 512)
    while log_lower_tail(hi) > target:
        hi = int(hi * 1.5)
    while lo < hi:
        mid = (lo + hi) // 2
        if log_lower_tail(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _batch_signature_stats(
    per_peer_bytes: float,
    per_party_bytes: float,
    rounds: int,
    p_acc: float,
    k_parallel: int,
) -> dict[str, float]:
    """Compute per-batch and expected per-signature metrics for K parallel attempts."""
    p_k = 1.0 - (1.0 - p_acc) ** k_parallel
    expected_batches = 1.0 / p_k
    expected_attempts = k_parallel / p_k
    return {
        "K": k_parallel,
        "p_success_batch": p_k,
        "expected_batches": expected_batches,
        "expected_attempts": expected_attempts,
        "expected_rounds": rounds / p_k,
        "batch_bytes_per_peer": k_parallel * per_peer_bytes,
        "batch_bytes_per_party": k_parallel * per_party_bytes,
        "expected_bytes_per_peer": expected_attempts * per_peer_bytes,
        "expected_bytes_per_party": expected_attempts * per_party_bytes,
    }


# ---------------------------------------------------------------------------
# 1. Online communication model
# ---------------------------------------------------------------------------

SIEVE_ONLINE_MODES = ("abort", "a3", "b5")


def sieve_online(
    params: MLDSAParams,
    n: int,
    w1_mode: str = "packed",
    mode: str = "abort",
    L: int | None = None,
    leader_only_r3: bool = False,
) -> dict[str, Any]:
    """Compute Sieve online rounds and bytes per attempt.

    Every message goes to every other member of the quorum (all-to-all).
    Per peer and attempt:
      - Round 1: the clear tag (sid, pid, mu) of 104 bytes and the share of
        the commitment encoding: the base-delta packed w1 (ceil(W / m) F_q
        elements, 736 / 886 / 1,179 B) or, with w1_mode = "G", the W group
        elements G (2,944 / 4,416 / 5,888 B).
      - Round 2: the L masked slot inputs, one F_q element each.
      - Round 3: the degree-2t release of z, Z F_q elements.
    Modes:
      - "abort" (n >= 2t + 1) and "a3" (robust, n >= 4t + 1): 3 rounds.
      - "b5" (robust, n >= 3t + 1): 5 rounds; the tag is sent alone in
        Round 1, the commitment share in Round 2, the slots in Round 3, a
        3-byte decoding report in Round 4 and the release in Round 5. Every
        packet of Rounds 2-5 ends with a digest of the passing Round-1
        tag of 2 * lambda bits (32 / 48 / 64 B), so 4 digests per peer and
        attempt (per-attempt framing; the wave framing sends one digest
        per frame instead).
    With leader_only_r3, the release goes to one designated party only, so
    a party sends on average (n - 1) / n releases instead of n - 1.
    """
    if w1_mode not in ("packed", "G"):
        raise ValueError(f"Unknown w1_mode: {w1_mode}")
    if mode not in SIEVE_ONLINE_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    slots = params.sieve_L if L is None else L

    rounds = 5 if mode == "b5" else 3
    tag_bytes = float(SIEVE_TAG_BYTES)
    w1_bytes = (
        float(params.w1_packed_bytes) if w1_mode == "packed" else wire_bytes(params.W)
    )
    slot_open_bytes = wire_bytes(slots)
    robust_report_bytes = 3.0 if mode == "b5" else 0.0
    tag_digest_bytes = 4.0 * (2 * params.lambda_sec // 8) if mode == "b5" else 0.0
    release_bytes = wire_bytes(params.Z)

    per_peer = (
        tag_bytes
        + w1_bytes
        + slot_open_bytes
        + robust_report_bytes
        + tag_digest_bytes
        + release_bytes
    )
    if leader_only_r3:
        per_party = (n - 1) * (per_peer - release_bytes) + (n - 1) / n * release_bytes
    else:
        per_party = (n - 1) * per_peer

    t = {"abort": (n - 1) // 2, "a3": (n - 1) // 4, "b5": (n - 1) // 3}[mode]
    return {
        "scheme": f"Sieve ({w1_mode}, {mode})",
        "param_set": params.name,
        "n": n,
        "t": t,
        "L": slots,
        "rounds": rounds,
        "breakdown_per_peer_bytes": {
            "tag": tag_bytes,
            "w1": w1_bytes,
            "slot_openings": slot_open_bytes,
            "robust_report": robust_report_bytes,
            "tag_digest": tag_digest_bytes,
            "release": release_bytes,
        },
        "per_peer_bytes": per_peer,
        "per_party_bytes": per_party,
        "parallel_K_fixed": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_fixed
        ),
        "parallel_K_90": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_90
        ),
    }


def quorus2_online(
    params: MLDSAParams,
    n: int,
    leader_only_r3: bool = False,
) -> dict[str, Any]:
    """Compute Quorus 2.0 online rounds and bytes (Section 7.1, Table 3, eq. (10)).

    One attempt uses 4 rounds and sends 92*D + 768 bits to each peer:
      - Round 1: W F_q elements + 768-bit tag.
      - Round 2: D F_q elements (masked inputs of norm tests).
      - Round 3: 2*D F_q elements (two masked scores per norm test).
      - Round 4: Z F_q elements (response).
    """
    rounds = 4
    r1_bytes = field_elems_to_bytes(params.W) + 768.0 / 8.0
    r2_bytes = field_elems_to_bytes(params.D)
    r3_bytes = field_elems_to_bytes(2 * params.D)
    r4_bytes = field_elems_to_bytes(params.Z)
    per_peer = (92 * params.D + 768) / 8.0
    assert abs(per_peer - (r1_bytes + r2_bytes + r3_bytes + r4_bytes)) < 1e-9
    if leader_only_r3:
        per_party = (n - 1) * (per_peer - r4_bytes) + (n - 1) / n * r4_bytes
    else:
        per_party = (n - 1) * per_peer

    return {
        "scheme": "Quorus 2.0",
        "param_set": params.name,
        "n": n,
        "t": (n - 1) // 2,
        "rounds": rounds,
        "breakdown_per_peer_bytes": {
            "round1_w1_and_tag": r1_bytes,
            "round2_masked_inputs": r2_bytes,
            "round3_masked_scores": r3_bytes,
            "round4_release": r4_bytes,
        },
        "per_peer_bytes": per_peer,
        "per_party_bytes": per_party,
        "parallel_K_fixed": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_fixed
        ),
        "parallel_K_90": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_90
        ),
    }


def quorus2lut_online(
    params: MLDSAParams,
    n: int,
    leader_only_r3: bool = False,
) -> dict[str, Any]:
    """Compute Quorus 2.0 + lookups online rounds and bytes (Appendix J, Table 27).

    One attempt uses 3 rounds and sends 46*D + 768 bits to each peer:
      - Round 1: W F_q elements + 768-bit tag.
      - Round 2: D F_q elements (masked virtual-lookup indices J_1, ..., J_D).
      - Round 3: Z F_q elements (degree-2t conditional release).
    """
    rounds = 3
    r1_bytes = field_elems_to_bytes(params.W) + 768.0 / 8.0
    r2_bytes = field_elems_to_bytes(params.D)
    r3_bytes = field_elems_to_bytes(params.Z)
    per_peer = (46 * params.D + 768) / 8.0
    assert abs(per_peer - (r1_bytes + r2_bytes + r3_bytes)) < 1e-9
    if leader_only_r3:
        per_party = (n - 1) * (per_peer - r3_bytes) + (n - 1) / n * r3_bytes
    else:
        per_party = (n - 1) * per_peer

    return {
        "scheme": "Quorus 2.0 + lookups",
        "param_set": params.name,
        "n": n,
        "t": (n - 1) // 2,
        "rounds": rounds,
        "breakdown_per_peer_bytes": {
            "round1_w1_and_tag": r1_bytes,
            "round2_lut_indices": r2_bytes,
            "round3_release": r3_bytes,
        },
        "per_peer_bytes": per_peer,
        "per_party_bytes": per_party,
        "parallel_K_fixed": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_fixed
        ),
        "parallel_K_90": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_90
        ),
    }


def beskar_online(params: MLDSAParams, n: int) -> dict[str, Any]:
    """Compute Beskar online rounds and bytes (Table 4a).

    One attempt uses 3 rounds with 24-bit (3-byte) F_q elements:
      - Round 1 (w1): ceil(W / m) * 24 bits.
      - Round 2 (i_z, i_w): D * ceil(log2(p)) bits.
      - Round 3 (k, z_bar): 2 * n * lambda + Z * 24 + 480 bits.
    """
    rounds = 3
    r1_bytes = float(params.w1_packed_bytes_24bit)
    r2_bytes = params.D * params.beskar_m_p / 8.0
    r3_bytes = (2 * n * params.lambda_sec + params.Z * 24 + 480) / 8.0
    per_peer = r1_bytes + r2_bytes + r3_bytes
    per_party = (n - 1) * per_peer

    return {
        "scheme": "Beskar",
        "param_set": params.name,
        "n": n,
        "t": (n - 1) // 2,
        "rounds": rounds,
        "breakdown_per_peer_bytes": {
            "round1_w1": r1_bytes,
            "round2_lut_indices": r2_bytes,
            "round3_keys_and_enc_z": r3_bytes,
        },
        "per_peer_bytes": per_peer,
        "per_party_bytes": per_party,
        "parallel_K_fixed": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_fixed
        ),
        "parallel_K_90": _batch_signature_stats(
            per_peer, per_party, rounds, params.p_acc, params.k_90
        ),
    }


# ---------------------------------------------------------------------------
# 2. Baseline preprocessing: Quorus 2.0 (ATLAS + Goyal-Song) and Beskar
# ---------------------------------------------------------------------------


def _atlas_gs_comm_batch(
    n: int,
    B: int,
    Mc: int,
    M_ver: int,
    S: int,
    A_DN: int,
    R_star: int,
    Z_star: int,
    n_candidates_flagged: int,
    n_direct_openings: int,
    kappa: int = GS_KAPPA,
    d: int = GS_EXT_DEGREE,
    J: int = GS_VERIFIER_CHALLENGES,
    verify_reps: int = 1,
) -> dict[str, Any]:
    """Compute mean F_q elements and bytes sent per party under ATLAS + Goyal-Song.

    Follows Quorus 2.0 Section 7.2.3 (eqs. (12)-(14)) and Table 6, generalized
    to `verify_reps` parallel verification instances over F_{q^d}:
      - Random sharings: (n - 1) * ceil(R* / (t + 1))
      - Double sharing seeds: 2 * (n - 1) * ceil(D* / (t + 1)),
        where D* = t * ceil((Mc - A_DN) / n)
      - Zero sharings: (n - 1) * ceil(Z* / (t + 1))
      - Multiplication messages: 2 * (n - 1) * Mc / n
      - Verifier inner products: verify_reps * (n - 1) * d * Q_V,
        where h = ceil(M_ver / kappa) and Q_V = 2 * (kappa - 1) + 2 * h
      - Verifier challenges and terminal openings: verify_reps * (n - 1) * d * (J + 3)
      - Public-masked-scalar consistency digest: verify_reps * (n - 1) * d
      - Batched square openings: 2 * (n - 1) * ceil(S / (t + 1))
      - Candidate acceptance flags (22 bits packed per F_q):
        (n - 1) * ceil(n_candidates_flagged / 22)
      - Direct degree-t openings: (n - 1) * n_direct_openings
    """
    if verify_reps < 1:
        raise ValueError("verify_reps must be >= 1")
    t = (n - 1) // 2
    D_star = t * math.ceil((Mc - A_DN) / n)
    h = math.ceil(M_ver / kappa)
    Q_V = 2 * (kappa - 1) + 2 * h

    comp_elems = {
        "rand_sharings": (n - 1) * math.ceil(R_star / (t + 1)),
        "double_sharings": 2 * (n - 1) * math.ceil(D_star / (t + 1)),
        "zero_sharings": (n - 1) * math.ceil(Z_star / (t + 1)),
        "mult_messages": 2 * (n - 1) * Mc / n,
        "verifier_ips": verify_reps * (n - 1) * d * Q_V,
        "verifier_openings": verify_reps * (n - 1) * d * (J + 3),
        "scalar_consistency_digest": verify_reps * (n - 1) * d,
        "square_openings": 2 * (n - 1) * math.ceil(S / (t + 1)),
        "candidate_flag_openings": (n - 1) * math.ceil(n_candidates_flagged / 22),
        "direct_openings": (n - 1) * n_direct_openings,
    }
    total_elems_batch = sum(comp_elems.values())
    bytes_per_party_attempt = total_elems_batch * Q_BITS / (8.0 * B)
    return {
        "B": B,
        "verify_reps": verify_reps,
        "Mc_batch": Mc,
        "M_ver_batch": M_ver,
        "h_verifier_blocks": h,
        "Q_V": Q_V,
        "R_star": R_star,
        "D_star": D_star,
        "Z_star": Z_star,
        "A_DN": A_DN,
        "components_elems_batch": comp_elems,
        "total_elems_batch": total_elems_batch,
        "bytes_per_party_attempt": bytes_per_party_attempt,
        "mb_per_party_attempt": bytes_per_party_attempt / 1e6,
    }


def quorus2_preprocessing(
    params: MLDSAParams,
    n: int,
    B: int | None = None,
) -> dict[str, Any]:
    """Compute Quorus 2.0 preprocessing multiplications and offline bytes.

    Implements Section 7.2.1-7.2.3 (Table 4, eqs. (11)-(14), Table 6) exactly,
    with B = K_90 = (9, 11, 8) by default.
    """
    batch_B = params.k_90 if B is None else B
    p_c = (Q / (1 << Q_BITS)) * ((1.0 - 1.0 / Q) ** Q_BITS)
    p_y = 1.0 - 1.0 / Q

    Cw = pool_size(batch_B * params.W, p_c, params.pool_u)
    Cc = pool_size(batch_B * params.D, p_c, params.pool_u)
    Ny = pool_size(batch_B * params.b_y * params.Z, p_y, params.pool_u)

    S = Q_BITS * (Cw + Cc) + Ny
    N_LT = batch_B * (params.W + 2 * params.D)
    Mc = S + 22 * N_LT + 104 * Cc + params.quorus_a_delta * Cw
    A_DN = N_LT + 4 * Cc + (6 if params.delta == 44 else 4) * Cw

    # Table 4 unrejected per-attempt count (without pool candidate slack).
    unrejected_per_attempt = (
        params.b_y * params.Z
        + (Q_BITS + params.quorus_a_delta) * params.W
        + 22 * params.W
        + (Q_BITS + 104) * params.D
        + 2 * 22 * params.D
    )

    t = (n - 1) // 2
    R_star = (
        S
        + N_LT
        + Cw
        + batch_B * params.Z
        + GS_EXT_DEGREE * (GS_VERIFIER_CHALLENGES + 2)
        + A_DN
    )
    Z_star = batch_B * params.Z + t * math.ceil(A_DN / n)
    comm = _atlas_gs_comm_batch(
        n=n,
        B=batch_B,
        Mc=Mc,
        M_ver=Mc,
        S=S,
        A_DN=A_DN,
        R_star=R_star,
        Z_star=Z_star,
        n_candidates_flagged=Cw + Cc,
        n_direct_openings=3 * batch_B * params.W,
    )

    return {
        "scheme": "Quorus 2.0",
        "param_set": params.name,
        "n": n,
        "B": batch_B,
        "candidates": {"Cw": Cw, "Cc": Cc, "Ny": Ny, "S": S},
        "mults_per_attempt_unrejected": unrejected_per_attempt,
        "mults_per_attempt": Mc / batch_B,
        "breakdown_per_attempt": {
            "mask_bits": Ny / batch_B,
            "commit_masks_and_tuples": (
                (Q_BITS + params.quorus_a_delta) * Cw / batch_B + 22 * params.W
            ),
            "cmp_masks_and_tuples": (
                (Q_BITS + 104) * Cc / batch_B + 2 * 22 * params.D
            ),
        },
        "offline_comm": comm,
    }


def beskar_preprocessing(params: MLDSAParams, n: int) -> dict[str, Any]:
    """Compute Beskar BuildLUT Boolean multiplications (Tables 6-7) and Table 8 MB.

    Per Table 6, one call to BuildLUT for a k_bits input and LUT modulus p
    with m = ceil(log2(p)) costs:
      10 * k_bits + 2 * 2^m + 11 * m - 1  Boolean multiplications
    (excluding F_edabits, F_Prep, and F_BitDec).
    """
    m_p = params.beskar_m_p
    k_y = params.b_y
    k_w = math.ceil(math.log2(2 * params.gamma2 + 1))

    mults_per_y = 10 * k_y + 2 * (1 << m_p) + 11 * m_p - 1
    mults_per_w = 10 * k_w + 2 * (1 << m_p) + 11 * m_p - 1
    total_y = params.Z * mults_per_y
    total_w = params.W * mults_per_w

    return {
        "scheme": "Beskar",
        "param_set": params.name,
        "n": n,
        "k_y_bits": k_y,
        "k_w_bits": k_w,
        "m_p_bits": m_p,
        "buildlut_mults_per_y_coeff": mults_per_y,
        "buildlut_mults_per_w_coeff": mults_per_w,
        "buildlut_mults_y": total_y,
        "buildlut_mults_w": total_w,
        "buildlut_mults_total": total_y + total_w,
        "reported_offline_mb_per_party_attempt": BESKAR_TABLE8_OFFLINE_MB[params.name][n],
    }


# ---------------------------------------------------------------------------
# 3. Sieve preprocessing (Mode V, verified compaction), as implemented
# ---------------------------------------------------------------------------
#
# One batch of B attempts runs in five phases:
#   (a) Round 1: admission tag and the dealing of every random, double and
#       zero sharing the batch needs.
#   (b) Rounds 2-11: five product stages of two rounds each.  The squares
#       of the random bases are computed in stage 1 and opened during
#       stage 2; gates on bits start in stage 3.
#   (c) Rounds 12-17: verification of all products (one dimension
#       reduction level, run in `verify_reps` independent F_{q^4} instances).
#   (d) Round 18: packed range flags of the mask candidates (selection).
#   (e) Post phase: four opening rounds (decomposition, flags, ranks,
#       overflow), one round of masked compaction scalars together with the
#       overflow bit, and a second verification of the compaction scalars.
# With direct openings this is 29 rounds.  With batched openings (two
# rounds per opening call) and king-relayed compaction scalars it is 34.
# The implementation uses direct openings at n = 3 and batched ones above.


def _nonce_flag_network(b_y: int, beta: int) -> dict[str, int]:
    """Gate counts of the nonce at-risk flag circuit per nonce candidate.

    A nonce coefficient is encoded by its b_y shared bits as an unsigned
    integer Y.  It is at risk iff Y < 2*beta (lower band) or
    (2^{b_y} - 1) - Y < 2*beta + 1 (upper band).  For each bound C the
    circuit multiplies the bits above the top bit of C in a balanced tree
    (all must be zero) and runs a Sklansky parallel-prefix network over the
    bits from the top bit of C down to its lowest set bit; the strict
    less-than indicator is then linear in the prefix products.  Two final
    products combine the tree with each prefix result (stage 5).

    The circuit has depth 5 and is evaluated in stages 3, 4 and 5; stages 3
    and 4 each evaluate two layers.  A product of the first layer of a
    stage that feeds the second layer is evaluated in public-masked-scalar
    form (its masked value is broadcast), all other products are private.
    Returns the total product count c_y (39 / 42 / 40) and the per-stage
    split into public-scalar and private products.
    """
    gates: list[tuple[int, int, int, int]] = []  # (in_a, in_b, out, layer)
    next_wire = [2 * b_y]  # wires 0..b_y-1: bits; b_y..2b_y-1: complements

    def add_gate(a: int, b: int, layer: int) -> int:
        w = next_wire[0]
        next_wire[0] += 1
        gates.append((a, b, w, layer))
        return w

    def sklansky(wires: list[int], lvls: list[int], lo: int, m: int) -> None:
        if m <= 1:
            return
        a = (m + 1) // 2
        sklansky(wires, lvls, lo, a)
        sklansky(wires, lvls, lo + a, m - a)
        w_left, l_left = wires[lo + a - 1], lvls[lo + a - 1]
        for j in range(m - a):
            lvl = max(l_left, lvls[lo + a + j]) + 1
            wires[lo + a + j] = add_gate(w_left, wires[lo + a + j], lvl)
            lvls[lo + a + j] = lvl

    for upper, bound in enumerate((2 * beta, 2 * beta + 1)):
        top = bound.bit_length()
        low = (bound & -bound).bit_length() - 1
        # e_i equals the bit (or its complement) that must be 1 for Y to
        # agree with the bound at position i (upper band uses 1 - bit).
        e = []
        for i in range(b_y):
            bit_set = (bound >> i) & 1
            if upper == 0:
                e.append(i if bit_set else b_y + i)
            else:
                e.append(b_y + i if bit_set else i)
        level, cur = 0, e[top:]
        while len(cur) > 1:
            nxt = [add_gate(cur[j], cur[j + 1], level) for j in range(0, len(cur) - 1, 2)]
            if len(cur) % 2:
                nxt.append(cur[-1])
            cur, level = nxt, level + 1
        m = top - low
        wires = [e[top - 1 - i] for i in range(m)]
        sklansky(wires, [-1] * m, 0, m)

    count = [0] * 8
    public = [0] * 8
    for _a, _b, out, layer in gates:
        count[layer] += 1
        if layer in (0, 2) and any(
            g[3] == layer + 1 and out in (g[0], g[1]) for g in gates
        ):
            public[layer] += 1
    return {
        "total": len(gates) + 2,
        "stage3_public": public[0],
        "stage3_private": count[0] - public[0] + count[1],
        "stage4_public": public[2],
        "stage4_private": count[2] - public[2] + count[3],
        "stage5_private": 2,
    }


def _power_tuple_stage(deg: int, cur: int, stage: int) -> tuple[int, int, int]:
    """Products of one stage for a power tuple (x, x^2, ..., x^deg).

    The tuple grows from its current top power `cur`.  A plain stage
    doubles it (cur -> min(2 cur, deg)) with private products.  A paired
    stage evaluates two layers (cur -> min(4 cur, deg)); the products of
    the first layer that the second layer uses are public-masked scalars.
    Tuples of degree > 64 pair every stage that does not finish them;
    tuples of degree 33..64 pair only the last (fifth) stage; shorter
    tuples never pair.  Returns (public, private, new top power).
    """
    if cur >= deg:
        return 0, 0, deg
    paired = (2 * cur < deg) if deg > 64 else (deg > 32 and stage == 4)
    if not paired:
        nxt = min(2 * cur, deg)
        return 0, nxt - cur, nxt
    nxt = min(4 * cur, deg)
    extra = max(nxt - 3 * cur, 0)
    public = cur if extra == cur else extra + 1
    return public, (cur - public) + (nxt - 2 * cur), nxt


def _align(x: int, n: int) -> int:
    """Round x up to a multiple of n (every king handles the same number of gates)."""
    return -(-x // n) * n


def _verify_kappa(vec_len: int) -> int:
    """Default coset-NTT block size in {1024, 2048, 4096}."""
    for kappa in (1024, 2048, 4096):
        if vec_len <= kappa * kappa:
            return kappa
    return 4096


def _verify_levels(vec_len: int, kappa: int) -> int:
    """Number of dimension-reduction levels for a vector of length vec_len."""
    levels = 0
    while vec_len > kappa:
        vec_len = -(-vec_len // kappa)
        levels += 1
    return levels


def _verify_geom(vec_len: int, kappa: int) -> tuple[int, int, int]:
    """Return (l_red, h_term, q_v) for inner-product verification at block size kappa."""
    if kappa < 2:
        raise ValueError("kappa must be >= 2")
    l_red = _verify_levels(vec_len, kappa)
    h_term = vec_len
    for _ in range(l_red):
        h_term = -(-h_term // kappa)
    h_term = max(1, h_term)
    q_v = 2 * l_red * (kappa - 1) + 2 * h_term
    return l_red, h_term, q_v


def _verify_kappa_for_levels(vec_len: int, target_levels: int) -> int:
    """Power-of-two coset-NTT block size in [2, 4096] minimizing traffic with <= target_levels stages."""
    if vec_len <= 0:
        return 1024
    best_k = 4096
    best_key: tuple[int, int, int] | None = None
    k = 2
    while k <= 4096:
        l_red, _h, q_v = _verify_geom(vec_len, k)
        if l_red <= target_levels:
            key = (q_v + l_red, l_red, k)
            if best_key is None or key < best_key:
                best_key = key
                best_k = k
        k <<= 1
    return best_k


def _resolve_verify_kappas(
    ver1_len: int,
    ver2_len: int,
    kappa: int | tuple[int | None, int | None] | None,
    verify_levels: int | None,
) -> tuple[int, int]:
    k1_in = kappa[0] if isinstance(kappa, tuple) else kappa
    k2_in = kappa[1] if isinstance(kappa, tuple) else kappa

    def pick(vlen: int, k_ov: int | None) -> int:
        if k_ov is not None and k_ov > 0:
            if k_ov < 2 or k_ov > 4096 or (k_ov & (k_ov - 1)) != 0:
                raise ValueError(f"Coset-NTT kappa must be a power of two in [2, 4096], got {k_ov}")
            return k_ov
        if verify_levels is not None and verify_levels >= 1:
            return _verify_kappa_for_levels(vlen, verify_levels)
        return _verify_kappa(vlen)

    return pick(ver1_len, k1_in), pick(ver2_len, k2_in)


def sieve_prep_schedule(params: MLDSAParams, B: int, L: int | None = None) -> dict[str, Any]:
    """Products of one Sieve preprocessing batch, split by stage and form.

    Per batch of B attempts (with candidate slack from the pool sizes):
      - Cw = Pool(B W, p_c, u) commitment-mask candidates and
        Cov = Pool(B, p_c, u) overflow-comparison mask candidates, each with
        23 random bits; p_c = (q / 2^23)(1 - 1/q)^23 is the probability that
        23 random bits give a value below q with no zero root.
      - Cy = Pool(B Z, (1 - 1/q)^{b_y}, u) nonce candidates of b_y bits.
      - S = 23 (Cw + Cov) + b_y Cy random bases; each bit costs one square.
      - Each mask candidate: 42 products in stage 1, 55 in stage 2, 4
        public-scalar and 2 private in stage 3 and 1 private in stage 4
        (104 products, the comparison mask of Quorus 2.0).  A commitment
        candidate adds the group factor: 1 private product in stage 3 if
        delta = 16 (105 total); 1 public and 2 private in stage 3 plus 1
        public and 1 private in stage 4 if delta = 44 (109 total).
      - Power tuples per attempt: 3W + 2 of degree 23 (wrap bit, two w0
        bounds per commitment coefficient, two overflow bounds), W of
        degree delta - 1 (high-bits recovery), D of degree L (rank
        indicators), L of degree 4 beta (slot gates).  A tuple of degree d
        costs d - 1 products.
      - Nonce flags: c_y products per nonce candidate (`_nonce_flag_network`).
      - Stage 1 also holds D rank triples per attempt and (N + 1) L slot
        products per attempt (the products of the slot sign mask with the
        value mask and with the N row masks).
    The (N + 2) L masked compaction scalars per attempt are local degree-2t
    products checked by the second verification; they are counted as
    products in `mults_per_attempt` but are not gates of the batch.
    Every stage pads its public and its private gates to a multiple of n.
    """
    slots = params.sieve_L if L is None else L
    W, Z, D = params.W, params.Z, params.D
    p_c = (Q / (1 << Q_BITS)) * ((1.0 - 1.0 / Q) ** Q_BITS)
    p_y = (1.0 - 1.0 / Q) ** params.b_y
    Cw = pool_size(B * W, p_c, params.pool_u)
    Cov = pool_size(B, p_c, params.pool_u)
    Cy = pool_size(B * Z, p_y, params.pool_u)
    cands = Cw + Cov
    S = Q_BITS * cands + params.b_y * Cy
    yflags = _nonce_flag_network(params.b_y, params.beta)
    d44 = params.delta == 44

    tuple_families = (
        ("tuples_deg23", 23, 3 * B * W + 2 * B),
        ("tuples_deg_delta", params.delta - 1, B * W),
        ("tuples_rank", slots, B * D),
        ("tuples_gate", 4 * params.beta, B * slots),
    )
    public = [0] * 5
    private = [0] * 5
    tops = {name: 1 for name, _, _ in tuple_families}
    tuple_public = {name: 0 for name, _, _ in tuple_families}
    for stage in range(5):
        for name, deg, count in tuple_families:
            pub, prv, tops[name] = _power_tuple_stage(deg, tops[name], stage)
            public[stage] += count * pub
            private[stage] += count * prv
            tuple_public[name] += count * pub

    private[0] += S + SIEVE_MASK_STAGE1_PRODUCTS * cands + B * D + (RING_N + 1) * B * slots
    private[1] += SIEVE_MASK_STAGE2_PRODUCTS * cands
    public[2] += 4 * cands + (Cw if d44 else 0) + Cy * yflags["stage3_public"]
    private[2] += 2 * cands + (2 * Cw if d44 else Cw) + Cy * yflags["stage3_private"]
    public[3] += (Cw if d44 else 0) + Cy * yflags["stage4_public"]
    private[3] += cands + (Cw if d44 else 0) + Cy * yflags["stage4_private"]
    private[4] += Cy * yflags["stage5_private"]

    gates = sum(public) + sum(private)
    scalars = (RING_N + 2) * B * slots
    breakdown = {
        "squares": S,
        "commitment_candidates": params.quorus_a_delta * Cw,
        "overflow_candidates": 104 * Cov,
        "tuples_deg23": 22 * (3 * B * W + 2 * B),
        "tuples_deg_delta": (params.delta - 2) * B * W,
        "nonce_flags": yflags["total"] * Cy,
        "rank_triples": B * D,
        "tuples_rank": (slots - 1) * B * D,
        "tuples_gate": (4 * params.beta - 1) * B * slots,
        "slot_products": (2 * RING_N + 3) * B * slots,
    }
    assert sum(breakdown.values()) == gates + scalars
    return {
        "B": B,
        "L": slots,
        "candidates": {"Cw": Cw, "Cov": Cov, "Cy": Cy, "S": S},
        "c_y": yflags["total"],
        "public_per_stage": public,
        "private_per_stage": private,
        "tuple_public_scalars": tuple_public,
        "batch_gates": gates,
        "compaction_scalars": scalars,
        "products_batch": breakdown,
    }


def sieve_prep_memory_bytes(
    params: MLDSAParams,
    n: int,
    B: int,
    kappa1: int,
    kappa2: int,
    verify_reps: int = GS_DEFAULT_VERIFY_REPS,
    L: int | None = None,
) -> int:
    """Estimate peak per-party working-set memory (bytes) during a Sieve preprocessing batch."""
    sch = sieve_prep_schedule(params, B, L)
    slots = sch["L"]
    W, Z, D = params.W, params.Z, params.D
    t = (n - 1) // 2
    extract = n - t
    cand = sch["candidates"]
    S, Cw, Cov, Cy = cand["S"], cand["Cw"], cand["Cov"], cand["Cy"]
    tot_mcand = Cw + Cov
    pub_al = sum(_align(x, n) for x in sch["public_per_stage"])
    prv_al = sum(_align(x, n) for x in sch["private_per_stage"])
    ver1_len = sch["batch_gates"]
    ver2_len = 3 * D * slots * B
    l1 = _verify_levels(ver1_len, kappa1)
    l2 = _verify_levels(ver2_len, kappa2)
    coins1, coins2 = l1 + 2, l2 + 2
    scalars = sch["compaction_scalars"]

    rand_t = (
        S
        + Cw
        + (3 * W + 2 + W + D + slots) * B
        + 2 * D * B
        + (RING_N + 2) * slots * B
        + Z * B
        + pub_al
        + GS_EXT_DEGREE * verify_reps * (coins1 + 2 + coins2 + 2)
    )
    zero_t = B * (6 * W + 3 * D + 4)
    zero_2t = Z * B + scalars
    dbl = t * math.ceil(prv_al / n)
    zn1 = t * math.ceil(pub_al / n)
    deg_cl = 3 if 2 * t < n - 1 else 2
    r1_elems = (
        math.ceil(rand_t / extract)
        + 2 * math.ceil(dbl / extract)
        + math.ceil(zero_t / extract)
        + math.ceil(zero_2t / extract)
        + math.ceil(zn1 / extract)
        + GS_EXT_DEGREE * verify_reps * (2 + deg_cl)
    )
    r1_wire_peer = math.ceil(r1_elems * Q_BITS / 8)

    pools_b = 4 * (
        extract * math.ceil(rand_t / extract)
        + extract * math.ceil(zero_t / extract)
        + extract * math.ceil(zero_2t / extract)
        + pub_al
        + 2 * prv_al
    )
    tx_persist_b = n * r1_wire_peer
    bundles_b = B * 4 * (3 * Z + W + slots * (3 + RING_N + 4 * params.beta))

    tot_tf = 12 * verify_reps + math.ceil(rand_t / extract) + math.ceil(dbl / extract)
    peak_r1 = (
        pools_b
        + bundles_b
        + 4 * (2 * n * r1_elems + (t + 1 + n) * tot_tf)
        + 2 * n * r1_wire_peer
    )

    tr1_full_b = 4 * (3 * ver1_len + pub_al + prv_al)
    peak_stg2 = (
        pools_b
        + bundles_b
        + tx_persist_b
        + tr1_full_b
        + 4 * (4 * S + 97 * tot_mcand + 5 * sch["private_per_stage"][1])
    )

    tuples_b = 4 * (
        23 * (3 * W * B + 2 * B)
        + (params.delta - 1) * B * W
        + slots * B * D
        + 4 * params.beta * B * slots
        + 184 * tot_mcand
        + (RING_N + 1) * B * slots
        + 8 * tot_mcand
        + 4 * Cy
    )
    x0_cap = kappa1 * math.ceil(ver1_len / kappa1) if l1 > 0 else ver1_len
    # Note: for n > 64, non-leader parties stream level 0 without allocating x_cur[4*r],
    # while party 0 (and all parties at n <= 64) allocates x_cur[4*r]; bound worst party.
    peak_ver1 = (
        pools_b
        + bundles_b
        + tx_persist_b
        + tuples_b
        + tr1_full_b
        + 4 * (GS_EXT_DEGREE * verify_reps * x0_cap)
    )

    n_poly = params.k + params.l
    x2_cap = kappa2 * math.ceil(ver2_len / kappa2) if l2 > 0 else ver2_len
    peak_comp = (
        bundles_b
        + tx_persist_b
        + 4 * (B * slots * D + B * slots * RING_N * n_poly + 2 * B * D)
        + 4 * (2 * ver2_len + 2 * scalars)
        + 8 * (scalars + 1)
    )
    peak_ver2 = (
        bundles_b
        + tx_persist_b
        + 4 * (2 * ver2_len + scalars + GS_EXT_DEGREE * verify_reps * x2_cap)
        + 8 * (scalars + 1)
    )
    base_arena_b = 20 * 1024 * 1024
    return max(peak_r1, peak_stg2, peak_ver1, peak_comp, peak_ver2) + base_arena_b


def sieve_preprocessing(
    params: MLDSAParams,
    n: int,
    B: int | None = None,
    verify_reps: int = GS_DEFAULT_VERIFY_REPS,
    openings: str = "auto",
    L: int | None = None,
    kappa: int | tuple[int | None, int | None] | None = None,
    verify_levels: int | None = None,
) -> dict[str, Any]:
    """Sieve offline bytes sent per party per attempt (abort-mode bundles, n = 2t + 1).

    openings: "direct" (one round per opening, 25 + 2*(l_red_1 + l_red_2) rounds),
    "batched" (two rounds per opening, king-relayed compaction scalars,
    30 + 2*(l_red_1 + l_red_2) rounds) or "auto" (direct at n = 3, batched otherwise,
    as the implementation does).  Each entry of `components_elems_batch` is the
    number of F_q elements one party sends per batch; the admission tag is counted
    in bytes.
    """
    if openings not in ("auto", "direct", "batched"):
        raise ValueError(f"Unknown openings mode: {openings}")
    if verify_reps < 1:
        raise ValueError("verify_reps must be >= 1")
    batch_B = params.k_fixed if B is None else B
    if batch_B < 1:
        raise ValueError("B must be >= 1")
    sch = sieve_prep_schedule(params, batch_B, L)
    slots = sch["L"]
    W, Z, D = params.W, params.Z, params.D
    t = (n - 1) // 2
    batched = (n > 3) if openings == "auto" else (openings == "batched")
    cand = sch["candidates"]
    S, Cw, Cov = cand["S"], cand["Cw"], cand["Cov"]
    d = GS_EXT_DEGREE
    v = verify_reps
    extract = n - t  # sharings extracted per dealing of n polynomials

    public_aligned = sum(_align(x, n) for x in sch["public_per_stage"])
    private_aligned = sum(_align(x, n) for x in sch["private_per_stage"])

    # Verification dimensions: the batch gates (first verification) and the
    # compaction scalars, each an inner product of length D (second).
    ver1_len = sch["batch_gates"]
    ver2_len = 3 * D * slots * batch_B
    kappa1, kappa2 = _resolve_verify_kappas(ver1_len, ver2_len, kappa, verify_levels)
    l_red_1, _h1, qv1 = _verify_geom(ver1_len, kappa1)
    l_red_2, _h2, qv2 = _verify_geom(ver2_len, kappa2)
    coins1 = l_red_1 + 2
    coins2 = l_red_2 + 2

    post_open_calls = (
        batch_B * W,  # masked decomposition inputs
        3 * batch_B * W,  # three comparison scores per commitment coefficient
        batch_B * W + batch_B + 2 * batch_B * D,  # wrap bits, rank sum, flag/prefix pads
        batch_B * W + batch_B * D + 2 * batch_B,  # high-bits inputs, ranks, overflow scores
    )
    post_openings = sum(post_open_calls) + batch_B  # + the overflow bit
    assert post_openings == batch_B * (6 * W + 3 * D + 4)
    scalars = sch["compaction_scalars"]

    # Round 1: one evaluation per dealt polynomial to every peer.
    random_t = (
        S  # random bases of all bits
        + Cw  # re-randomizer of each commitment mask
        + (3 * W + 2 + W + D + slots) * batch_B  # power-tuple bases
        + 2 * D * batch_B  # rank triples (two random factors each)
        + (RING_N + 2) * slots * batch_B  # slot masks (sign, value, N row masks)
        + Z * batch_B  # release masks rho
        + public_aligned  # one random mask per public-scalar product
        + d * v * (coins1 + 2 + coins2 + 2)  # verification coins and masks
    )
    zero_t = post_openings  # one fresh zero sharing per post-phase opening
    zero_2t = Z * batch_B + scalars  # online release zeros, compaction scalar masks
    double_seeds = t * math.ceil(private_aligned / n)  # degree-t / degree-(n-1) pairs
    zero_n1_seeds = t * math.ceil(public_aligned / n)  # degree-(n-1) zeros
    degree_check_classes = 3 if 2 * t < n - 1 else 2
    dealt = (
        math.ceil(random_t / extract)
        + 2 * math.ceil(double_seeds / extract)
        + math.ceil(zero_t / extract)
        + math.ceil(zero_2t / extract)
        + math.ceil(zero_n1_seeds / extract)
        + d * v * (2 + degree_check_classes)  # F_{q^4} masks of the degree checks
    )
    # Admission tag: 16-byte label, five 4-byte fields (parameter set, n, t,
    # commitment degree, B), 32-byte session id, the n party ids and B
    # 8-byte attempt ids.
    tag_bytes = (n - 1) * (68 + n + 8 * batch_B)

    elems = {
        "dealing": (n - 1) * dealt,
        # Batched degree check of the dealt sharings: one coin opening and
        # one combined evaluation per class of sharings, in F_{q^4}.
        "degree_check": (n - 1) * d * v * (1 + degree_check_classes),
        # A product sends one value to its king and the king sends one value
        # back (a fresh degree-t sharing or the public masked scalar).
        "products": 2 * (n - 1) * (public_aligned + private_aligned) / n,
        # Squares use the two-round batched opening (t + 1 values per block).
        "square_openings": 2 * (n - 1) * math.ceil(S / (t + 1)),
        # Per instance: 2*l_red inner-product reduction rounds + 2 terminal
        # product rounds (qv1), l_red + 2 coin openings, 3 terminal openings,
        # 1 digest of the public scalars and n king checks.
        "verification_1": (n - 1) * d * v * (qv1 + (l_red_1 + 6) + n),
        "flag_openings": (n - 1) * math.ceil((Cw + Cov) / SIEVE_FLAGS_PER_WORD),
    }
    if batched:
        elems["post_openings"] = sum(
            2 * (n - 1) * math.ceil(c / (t + 1)) for c in post_open_calls + (batch_B,)
        )
        elems["compaction_scalars"] = 2 * (n - 1) * scalars / n
    else:
        elems["post_openings"] = (n - 1) * post_openings
        elems["compaction_scalars"] = (n - 1) * scalars
    # Second verification: no king checks (the scalars are public).
    elems["verification_2"] = (n - 1) * d * v * (qv2 + (l_red_2 + 6))

    total_elems = sum(elems.values())
    total_bytes = total_elems * Q_BITS / 8.0 + tag_bytes
    bytes_per_attempt = total_bytes / batch_B
    rounds = (30 if batched else 25) + 2 * (l_red_1 + l_red_2)
    mem_bytes = sieve_prep_memory_bytes(params, n, batch_B, kappa1, kappa2, v, slots)
    out: dict[str, Any] = {
        "scheme": f"Sieve (Mode V, {'batched' if batched else 'direct'} openings, r={v})",
        "param_set": params.name,
        "n": n,
        "t": t,
        "B": batch_B,
        "L": slots,
        "verify_reps": v,
        "rounds": rounds,
        "candidates": cand,
        "c_y": sch["c_y"],
        "kappa": [kappa1, kappa2],
        "products_per_attempt": {k: x / batch_B for k, x in sch["products_batch"].items()},
        "mults_per_attempt": (sch["batch_gates"] + scalars) / batch_B,
        "public_scalar_gates_per_attempt": sum(sch["public_per_stage"]) / batch_B,
        "components_bytes_per_attempt": {
            **{k: x * Q_BITS / 8.0 / batch_B for k, x in elems.items()},
            "admission_tag": tag_bytes / batch_B,
        },
        "bytes_per_party_attempt": bytes_per_attempt,
        "mb_per_party_attempt": bytes_per_attempt / 1e6,
    }
    if kappa is not None or verify_levels is not None:
        out["verify_levels"] = [l_red_1, l_red_2]
        out["memory_estimate_bytes"] = mem_bytes
        out["memory_estimate_mb"] = mem_bytes / 1e6
    return out


# ---------------------------------------------------------------------------
# 4. Presignature storage per party per attempt
# ---------------------------------------------------------------------------


def sieve_storage(
    params: MLDSAParams,
    w1_mode: str = "packed",
    mode: str = "abort",
    gate_mode: str = "power_4beta",
    L: int | None = None,
) -> dict[str, Any]:
    """Compute Sieve presignature storage per party per attempt (independent of n).

    Stored F_q shares at 23 bits each:
      - nonce shares [y]: Z elements.
      - commitment encoding: packed base-delta w1 (ceil(W / m) elements) or
        G (W elements).
      - release mask [rho]: Z elements.
      - degree-2t zero sharing [o]: Z elements (abort and A3); in mode B5
        the random [theta] (1 element) and [theta rho] (Z elements) replace it.
      - per slot (L slots):
          * slot row [g_j]: N elements.
          * slot gate: 4*beta elements of the power tuple (xi_j, ..., xi_j^{4 beta}),
            or 2*beta + 1 elements of the shifted degree-2 beta polynomial.
          * one scalar [a_j + xi_j] (power tuple) or [xi_j] (shifted polynomial).
    """
    if mode not in SIEVE_ONLINE_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    slots = params.sieve_L if L is None else L
    if gate_mode == "power_4beta":
        slot_gate_elems = 4 * params.beta * slots
    elif gate_mode == "shifted_2beta":
        slot_gate_elems = (2 * params.beta + 1) * slots
    else:
        raise ValueError(f"Unknown gate_mode: {gate_mode}")
    if w1_mode == "packed":
        w1_elems = params.w1_packed_elems
    elif w1_mode == "G":
        w1_elems = params.W
    else:
        raise ValueError(f"Unknown w1_mode: {w1_mode}")

    items_elems = {
        "y_shares": params.Z,
        "w1_or_G": w1_elems,
        "release_mask": params.Z,
        "zero_or_theta": params.Z + (1 if mode == "b5" else 0),
        "slot_rows_g": RING_N * slots,
        "slot_gate": slot_gate_elems,
        "slot_scalars": slots,
    }
    items_bytes = {k: field_elems_to_bytes(x) for k, x in items_elems.items()}
    total_bytes = sum(items_bytes.values())
    return {
        "scheme": f"Sieve ({w1_mode}, {mode}, {gate_mode})",
        "param_set": params.name,
        "L": slots,
        "items_elems": items_elems,
        "items_bytes": items_bytes,
        "total_elems": sum(items_elems.values()),
        "total_bytes": total_bytes,
        "total_kb": total_bytes / 1e3,
        "total_kib": total_bytes / 1024.0,
    }


def quorus2_storage(params: MLDSAParams) -> dict[str, Any]:
    """Compute Quorus 2.0 presignature storage from Definition 2 (independent of n).

    After preparation completes an attempt bundle, each party stores:
      - Commitment encoding [G]: W elements.
      - Nonce [y]: Z elements.
      - Per norm-checked coefficient (D coefficients):
          1 comparison mask + 23 bits + 100 five-block monomials
          + 2 * 23 power-tuple elements = 170 elements.
      - Release mask [rho]: Z elements.
      - Degree-2t zero sharing [0]_{2t}: Z elements.
    """
    items_elems = {
        "G_commitment": params.W,
        "y_shares": params.Z,
        "cmp_masks": params.D,
        "cmp_mask_bits": 23 * params.D,
        "cmp_block_monomials": 100 * params.D,
        "cmp_power_tuples": 2 * 23 * params.D,
        "release_mask": params.Z,
        "zero_sharing": params.Z,
    }
    items_bytes = {k: field_elems_to_bytes(v) for k, v in items_elems.items()}
    total_bytes = sum(items_bytes.values())
    return {
        "scheme": "Quorus 2.0",
        "param_set": params.name,
        "items_elems": items_elems,
        "items_bytes": items_bytes,
        "total_elems": sum(items_elems.values()),
        "total_bytes": total_bytes,
        "total_kb": total_bytes / 1e3,
        "total_kib": total_bytes / 1024.0,
    }


def quorus2lut_storage(params: MLDSAParams) -> dict[str, Any]:
    """Compute Quorus 2.0 + lookups presignature storage (Appendix J.1, eqs. (57)-(58)).

    After preparation completes an attempt bundle, each party stores:
      - Commitment encoding [G]: W elements.
      - Nonce [y]: Z elements.
      - Lookup masks [r~_j] (j in [Z]) and preliminary masks [r~^pre_{Z+j}]
        (j in [W]): D elements.
      - Low-bit edge flags [phi_j] (j in [W]): W elements.
      - One-hot virtual-lookup table cells [chi_0..chi_{nu-1}, chi_*] per test:
        (nu + 1) * D elements, where nu = 1024 for ML-DSA-65 and 512 otherwise.
      - Release mask [rho]: Z elements.
      - Degree-2t zero sharing [0]_{2t}: Z elements.
    """
    nu = 1 << (4 * params.beta + 1).bit_length()
    items_elems = {
        "G_commitment": params.W,
        "y_shares": params.Z,
        "lut_masks": params.D,
        "lut_flags_w": params.W,
        "lut_cells": (nu + 1) * params.D,
        "release_mask": params.Z,
        "zero_sharing": params.Z,
    }
    items_bytes = {k: field_elems_to_bytes(v) for k, v in items_elems.items()}
    total_bytes = sum(items_bytes.values())
    return {
        "scheme": "Quorus 2.0 + lookups",
        "param_set": params.name,
        "nu": nu,
        "items_elems": items_elems,
        "items_bytes": items_bytes,
        "total_elems": sum(items_elems.values()),
        "total_bytes": total_bytes,
        "total_kb": total_bytes / 1e3,
        "total_kib": total_bytes / 1024.0,
    }


def beskar_storage(params: MLDSAParams, n: int) -> dict[str, Any]:
    """Compute Beskar presignature storage per party per attempt (Table 5a & 5b).

    Binary LUT shares live in F_{2^e} where e = ceil(log2(n + 1)) bits:
      - Full LUT: D * p * e / 8 bytes.
      - JIT LUT (expanded online in 3 extra rounds): D * (2 * ceil(log2 p) + 1) * e / 8 bytes.
      - Non-LUT items (Table 5b, using 24-bit F_q shares for y and packed w1):
          * y: Z * 3 bytes (note: Beskar Table 5b prints W * 3 for ML-DSA-65/87,
            an apparent k/l swap adding 768 B; we record the exact Z * 3 value).
          * packed w1: 768 / 924 / 1230 bytes.
          * LUT masks r_z, r_w: D * ceil(log2 p) / 8 bytes.
          * Symmetric/key state (kappa, h, k): (3 + n) * lambda / 8 bytes.
    """
    ext_bits = math.ceil(math.log2(n + 1))
    full_lut_bytes = params.D * params.beskar_p * ext_bits / 8.0
    jit_lut_bytes = params.D * (2 * params.beskar_m_p + 1) * ext_bits / 8.0

    y_bytes = float(params.Z * 3)
    w1_bytes = float(params.w1_packed_bytes_24bit)
    masks_bytes = params.D * params.beskar_m_p / 8.0
    sym_bytes = (3 + n) * params.lambda_sec / 8.0
    non_lut_bytes = y_bytes + w1_bytes + masks_bytes + sym_bytes

    total_full = full_lut_bytes + non_lut_bytes
    total_jit = jit_lut_bytes + non_lut_bytes
    return {
        "scheme": "Beskar",
        "param_set": params.name,
        "n": n,
        "ext_field_bits": ext_bits,
        "items_bytes": {
            "full_lut": full_lut_bytes,
            "jit_lut": jit_lut_bytes,
            "y_shares": y_bytes,
            "w1_packed": w1_bytes,
            "lut_masks": masks_bytes,
            "sym_keys": sym_bytes,
            "non_lut_subtotal": non_lut_bytes,
        },
        "total_full_bytes": total_full,
        "total_full_kb": total_full / 1e3,
        "total_jit_bytes": total_jit,
        "total_jit_kb": total_jit / 1e3,
    }


# ---------------------------------------------------------------------------
# Model aggregation and Markdown / JSON formatting
# ---------------------------------------------------------------------------


def build_full_model(verify_reps: int = GS_DEFAULT_VERIFY_REPS) -> dict[str, Any]:
    """Build the complete analytical cost model across all sets and party counts."""
    model: dict[str, Any] = {
        "constants": {
            "q": Q,
            "q_bits": Q_BITS,
            "ring_N": RING_N,
            "party_counts": list(PARTY_COUNTS),
            "gs_kappa": GS_KAPPA,
            "gs_ext_degree": GS_EXT_DEGREE,
            "gs_verifier_challenges": GS_VERIFIER_CHALLENGES,
            "sieve_verify_reps": verify_reps,
            "sieve_tag_bytes": SIEVE_TAG_BYTES,
        },
        "parameter_sets": {},
        "online": {},
        "preprocessing": {},
        "storage": {},
    }

    for p in PARAM_SETS:
        model["parameter_sets"][p.name] = {
            **dataclasses.asdict(p),
            "W": p.W,
            "Z": p.Z,
            "D": p.D,
            "w1_packed_elems": p.w1_packed_elems,
            "w1_packed_bytes": p.w1_packed_bytes,
            "w1_plain_bytes": math.ceil(p.w1_plain_bits / 8),
            "beskar_m_p": p.beskar_m_p,
            "k_90": p.k_90,
            "nonce_flag_products": _nonce_flag_network(p.b_y, p.beta)["total"],
        }

        model["online"][p.name] = {
            str(n): {
                "sieve_packed_abort": sieve_online(p, n, "packed", "abort"),
                "sieve_G_abort": sieve_online(p, n, "G", "abort"),
                "sieve_packed_a3": sieve_online(p, n, "packed", "a3"),
                "sieve_packed_b5": sieve_online(p, n, "packed", "b5"),
                "quorus2": quorus2_online(p, n),
                "quorus2lut": quorus2lut_online(p, n),
                "beskar": beskar_online(p, n),
            }
            for n in PARTY_COUNTS
        }

        model["preprocessing"][p.name] = {
            str(n): {
                "sieve": sieve_preprocessing(p, n, verify_reps=verify_reps),
                "sieve_direct": sieve_preprocessing(
                    p, n, verify_reps=verify_reps, openings="direct"
                ),
                "sieve_batched": sieve_preprocessing(
                    p, n, verify_reps=verify_reps, openings="batched"
                ),
                "quorus2": quorus2_preprocessing(p, n),
                "beskar": beskar_preprocessing(p, n),
            }
            for n in PARTY_COUNTS
        }

        model["storage"][p.name] = {
            "sieve_packed_abort": sieve_storage(p, "packed", "abort", "power_4beta"),
            "sieve_G_abort": sieve_storage(p, "G", "abort", "power_4beta"),
            "sieve_packed_b5": sieve_storage(p, "packed", "b5", "power_4beta"),
            "sieve_packed_shifted_2beta": sieve_storage(
                p, "packed", "abort", "shifted_2beta"
            ),
            "quorus2": quorus2_storage(p),
            "quorus2lut": quorus2lut_storage(p),
            "beskar_by_n": {str(n): beskar_storage(p, n) for n in PARTY_COUNTS},
        }

    return model


def _md_table(headers: list[str], rows: list[list[str]], align_right_from: int = 1) -> str:
    """Format a GitHub-flavored Markdown table."""
    aligns = [
        "---:" if i >= align_right_from else "---" for i in range(len(headers))
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_markdown_tables(model: dict[str, Any]) -> str:
    """Render the analytical cost tables as GitHub-flavored Markdown."""
    out: list[str] = []
    reps = model["constants"]["sieve_verify_reps"]

    out.append("## 1. Headline Comparison at n = 3 (t = 1)")
    rows: list[list[str]] = []
    for p in PARAM_SETS:
        on = model["online"][p.name]["3"]
        pr = model["preprocessing"][p.name]["3"]
        st = model["storage"][p.name]
        rows += [
            [p.name, "Sieve", str(on["sieve_packed_abort"]["rounds"]),
             f"{on['sieve_packed_abort']['per_peer_bytes']:,.0f}",
             f"{pr['sieve']['mults_per_attempt']:,.0f}",
             f"{pr['sieve']['mb_per_party_attempt']:.2f}",
             f"{st['sieve_packed_abort']['total_kb']:.1f}"],
            [p.name, "Quorus 2.0", str(on["quorus2"]["rounds"]),
             f"{on['quorus2']['per_peer_bytes']:,.0f}",
             f"{pr['quorus2']['mults_per_attempt']:,.0f}",
             f"{pr['quorus2']['offline_comm']['mb_per_party_attempt']:.2f}",
             f"{st['quorus2']['total_kb']:.1f}"],
            [p.name, "Beskar (Full LUT)", str(on["beskar"]["rounds"]),
             f"{on['beskar']['per_peer_bytes']:,.0f}",
             f"{pr['beskar']['buildlut_mults_total']:,} (Bool)",
             f"{pr['beskar']['reported_offline_mb_per_party_attempt']:.2f}",
             f"{st['beskar_by_n']['3']['total_full_kb']:.1f}"],
        ]
    out.append(_md_table(
        ["Parameter Set", "Scheme", "Online Rnds", "Online B/peer/att",
         "Prep Products/att", "Offline MB/party/att", "Presig KB/att"],
        rows, 2))
    out.append(
        f"\nSieve offline: Mode V, {reps} verification instances, direct openings "
        "at n = 3 (29 rounds). Quorus 2.0 offline: one verification instance, "
        "19 rounds. Beskar: BuildLUT Boolean products; offline MB as reported "
        "in its Table 8."
    )

    out.append("\n## 2. Online Bytes per Peer per Attempt (n = 3)")
    rows = []
    for p in PARAM_SETS:
        on = model["online"][p.name]["3"]
        for key, label in (("sieve_packed_abort", "Sieve (packed w1)"),
                           ("sieve_G_abort", "Sieve (G)"),
                           ("sieve_packed_b5", "Sieve B5 (packed w1)")):
            b = on[key]["breakdown_per_peer_bytes"]
            rows.append([p.name, label, str(on[key]["rounds"]), f"{b['tag']:.0f}",
                         f"{b['w1']:.0f}", f"{b['slot_openings'] + b['robust_report'] + b['tag_digest']:.0f}",
                         f"{b['release']:.0f}", f"{on[key]['per_peer_bytes']:,.0f}"])
        q2 = on["quorus2"]["breakdown_per_peer_bytes"]
        rows.append([p.name, "Quorus 2.0", "4", "96",
                     f"{q2['round1_w1_and_tag'] - 96.0:.0f}",
                     f"{q2['round2_masked_inputs'] + q2['round3_masked_scores']:.0f}",
                     f"{q2['round4_release']:.0f}",
                     f"{on['quorus2']['per_peer_bytes']:,.0f}"])
        ql = on["quorus2lut"]["breakdown_per_peer_bytes"]
        rows.append([p.name, "Quorus 2.0 + lookups", "3", "96",
                     f"{ql['round1_w1_and_tag'] - 96.0:.0f}",
                     f"{ql['round2_lut_indices']:.0f}",
                     f"{ql['round3_release']:.0f}",
                     f"{on['quorus2lut']['per_peer_bytes']:,.0f}"])
        bk = on["beskar"]["breakdown_per_peer_bytes"]
        rows.append([p.name, "Beskar", "3", "--", f"{bk['round1_w1']:.0f}",
                     f"{bk['round2_lut_indices']:.0f}", f"{bk['round3_keys_and_enc_z']:.0f}",
                     f"{on['beskar']['per_peer_bytes']:,.0f}"])
    out.append(_md_table(
        ["Parameter Set", "Scheme", "Rounds", "Tag (B)", "w1 / G (B)",
         "Slots / Checks (B)", "Release (B)", "Total B/peer"], rows, 2))

    out.append("\n## 3. Online KB Sent per Party per Attempt")
    rows = []
    for p in PARAM_SETS:
        for key, label in (("sieve_packed_abort", "Sieve"),
                           ("quorus2", "Quorus 2.0"),
                           ("quorus2lut", "Quorus 2.0 + lookups"),
                           ("beskar", "Beskar")):
            rows.append([p.name, label] + [
                f"{model['online'][p.name][str(n)][key]['per_party_bytes'] / 1e3:.1f}"
                for n in PARTY_COUNTS])
    out.append(_md_table(["Parameter Set", "Scheme"] + [f"n={n}" for n in PARTY_COUNTS],
                         rows, 2))

    out.append("\n## 4. Preprocessing Products per Attempt (with candidate slack)")
    labels = (
        ("squares", "Squares (all random bits)"),
        ("commitment_candidates", "Commitment mask candidates (a_delta each)"),
        ("overflow_candidates", "Overflow mask candidates (104 each)"),
        ("tuples_deg23", "Power tuples of degree 23 (3W + 2)"),
        ("tuples_deg_delta", "Power tuples of degree delta - 1"),
        ("nonce_flags", "Nonce flags (c_y per candidate)"),
        ("rank_triples", "Rank triples"),
        ("tuples_rank", "Rank power tuples (degree L)"),
        ("tuples_gate", "Slot gate power tuples (degree 4 beta)"),
        ("slot_products", "Slot products ((2N + 3) L)"),
    )
    rows = []
    for key, label in labels:
        rows.append([label] + [
            f"{model['preprocessing'][p.name]['3']['sieve']['products_per_attempt'][key]:,.0f}"
            for p in PARAM_SETS])
    rows.append(["**Sieve total**"] + [
        f"**{model['preprocessing'][p.name]['3']['sieve']['mults_per_attempt']:,.0f}**"
        for p in PARAM_SETS])
    rows.append(["Quorus 2.0 total"] + [
        f"{model['preprocessing'][p.name]['3']['quorus2']['mults_per_attempt']:,.0f}"
        for p in PARAM_SETS])
    out.append(_md_table(["Item"] + [p.name for p in PARAM_SETS], rows, 1))

    out.append("\n## 5. Offline MB Sent per Party per Attempt")
    rows = []
    for p in PARAM_SETS:
        pr = model["preprocessing"][p.name]
        rows.append([p.name, f"Sieve, as implemented (r={reps})"] + [
            f"{pr[str(n)]['sieve']['mb_per_party_attempt']:.2f} ({pr[str(n)]['sieve']['rounds']}r)"
            for n in PARTY_COUNTS])
        rows.append([p.name, "Sieve, direct openings (29r)"] + [
            f"{pr[str(n)]['sieve_direct']['mb_per_party_attempt']:.2f}" for n in PARTY_COUNTS])
        rows.append([p.name, "Sieve, batched openings (34r)"] + [
            f"{pr[str(n)]['sieve_batched']['mb_per_party_attempt']:.2f}" for n in PARTY_COUNTS])
        rows.append([p.name, "Quorus 2.0 (19r, r=1)"] + [
            f"{pr[str(n)]['quorus2']['offline_comm']['mb_per_party_attempt']:.2f}"
            for n in PARTY_COUNTS])
        rows.append([p.name, "Beskar (reported)"] + [
            "--" if pr[str(n)]["beskar"]["reported_offline_mb_per_party_attempt"] is None
            else f"{pr[str(n)]['beskar']['reported_offline_mb_per_party_attempt']:.1f}"
            for n in PARTY_COUNTS])
    out.append(_md_table(["Parameter Set", "Scheme"] + [f"n={n}" for n in PARTY_COUNTS],
                         rows, 2))

    out.append("\n## 6. Sieve Offline Bytes per Party per Attempt by Component (KB)")
    comp_keys = list(model["preprocessing"]["ML-DSA-44"]["3"]["sieve"]
                     ["components_bytes_per_attempt"].keys())
    for n in (3, 63):
        rows = []
        for key in comp_keys:
            rows.append([key] + [
                f"{model['preprocessing'][p.name][str(n)]['sieve']['components_bytes_per_attempt'][key] / 1e3:,.2f}"
                for p in PARAM_SETS])
        rows.append(["**total**"] + [
            f"**{model['preprocessing'][p.name][str(n)]['sieve']['bytes_per_party_attempt'] / 1e3:,.2f}**"
            for p in PARAM_SETS])
        out.append(f"\nn = {n}:\n")
        out.append(_md_table(["Component"] + [p.name for p in PARAM_SETS], rows, 1))

    out.append("\n## 7. Presignature Storage per Party per Attempt (KB, independent of n)")
    rows = []
    for key in model["storage"]["ML-DSA-44"]["sieve_packed_abort"]["items_bytes"]:
        rows.append([key] + [
            f"{model['storage'][p.name]['sieve_packed_abort']['items_bytes'][key] / 1e3:.2f}"
            for p in PARAM_SETS])
    for key, label in (("sieve_packed_abort", "**Sieve total**"),
                       ("sieve_G_abort", "Sieve total (G encoding)"),
                       ("sieve_packed_b5", "Sieve total (B5)"),
                       ("sieve_packed_shifted_2beta", "Sieve total (shifted 2 beta gate)"),
                       ("quorus2", "Quorus 2.0 total"),
                       ("quorus2lut", "Quorus 2.0 + lookups total")):
        rows.append([label] + [f"{model['storage'][p.name][key]['total_kb']:.1f}"
                               for p in PARAM_SETS])
    rows.append(["Beskar Full LUT (n=3)"] + [
        f"{model['storage'][p.name]['beskar_by_n']['3']['total_full_kb']:.1f}"
        for p in PARAM_SETS])
    rows.append(["Beskar JIT LUT (n=3)"] + [
        f"{model['storage'][p.name]['beskar_by_n']['3']['total_jit_kb']:.1f}"
        for p in PARAM_SETS])
    out.append(_md_table(["Item"] + [p.name for p in PARAM_SETS], rows, 1))

    out.append("\n## 8. Expected Cost per Signature (K parallel attempts, n = 3)")
    rows = []
    for p in PARAM_SETS:
        sp = model["online"][p.name]["3"]["sieve_packed_abort"]["parallel_K_fixed"]
        att = sp["expected_attempts"]
        pr = model["preprocessing"][p.name]["3"]
        rows.append([
            p.name, str(sp["K"]), f"{sp['p_success_batch']:.3f}", f"{att:.2f}",
            f"{sp['expected_rounds']:.2f}", f"{sp['expected_bytes_per_party'] / 1e3:.1f}",
            f"{pr['sieve']['mb_per_party_attempt'] * att:.1f}",
            f"{pr['quorus2']['offline_comm']['mb_per_party_attempt'] * att:.1f}",
            f"{model['storage'][p.name]['sieve_packed_abort']['total_kb'] * att:,.0f}",
        ])
    out.append(_md_table(
        ["Parameter Set", "K", "p_K", "Attempts/sig", "Rounds/sig", "Sieve online KB/party",
         "Sieve offline MB", "Quorus 2.0 offline MB", "Sieve presig KB"], rows, 1))
    return "\n".join(out) + "\n"


def dump_json(model: dict[str, Any]) -> str:
    """Serialize the full model as indented JSON."""
    return json.dumps(model, indent=2, sort_keys=False)


# ---------------------------------------------------------------------------
# Comparison against measured byte counters
# ---------------------------------------------------------------------------


def _parse_kappa_cli(spec: str | None) -> int | tuple[int | None, int | None] | None:
    """Parse `--verify-kappa` as `<k>` or `<k1,k2>` / `<k1:k2>` (`0` or `auto` = None)."""
    if spec is None or not spec.strip():
        return None
    s = spec.strip().lower()
    if s in ("0", "auto"):
        return None
    sep = "," if "," in s else (":" if ":" in s else None)
    if sep is not None:
        p1, p2 = [x.strip() for x in s.split(sep, 1)]
        k1 = None if p1 in ("0", "auto") else int(p1)
        k2 = None if p2 in ("0", "auto") else int(p2)
        return (k1, k2)
    return int(s)


def optimize_sieve_preprocessing(
    ns: tuple[int, ...] = (3, 7, 15, 31, 63, 127),
    verify_reps: int = GS_DEFAULT_VERIFY_REPS,
    max_verify_levels: int = 2,
    memory_limit_gb: float = 16.0,
) -> list[dict[str, Any]]:
    """Choose per (parameter set, n) the preprocessing configuration minimizing offline bytes/attempt.

    Subject to:
      - Mode-V soundness eps_prep < 2^-133 across all 3 <= n <= 255 (`SHAMIR_MAX_PARTIES = 255`,
        all valid t, packed/G, abort/B5) at l_ver = verify_reps,
      - verifier reduction stages l_red_1, l_red_2 <= max_verify_levels on the
        power-of-two coset-NTT path (kappa in [2, 4096]),
      - peak memory per party <= memory_limit_gb * 10^9 bytes.
    """
    from fractions import Fraction
    import os
    import sys as _sys

    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import prep_soundness as ps

    mem_limit_bytes = int(memory_limit_gb * 1e9)
    target_255 = Fraction(1, 1 << 133)
    pow2_kappas = [1 << e for e in range(1, 13)]  # 2 .. 4096

    ps_by_name = {p.name: p for p in ps.PARAM_SETS}
    results: list[dict[str, Any]] = []

    for params in PARAM_SETS:
        p_ps = ps_by_name[params.name]

        def b_sound_ok(b_cand: int) -> tuple[bool, Fraction]:
            # Check memory upper bound at n = max(ns) first to cap B when verify_reps > 2.
            sch_chk = sieve_prep_schedule(params, b_cand)
            k1_chk = _verify_kappa_for_levels(sch_chk["batch_gates"], max_verify_levels)
            k2_chk = _verify_kappa_for_levels(3 * params.D * sch_chk["L"] * b_cand, max_verify_levels)
            if sieve_prep_memory_bytes(params, max(ns), b_cand, k1_chk, k2_chk, verify_reps) > mem_limit_bytes:
                return False, Fraction(1)
            worst_255 = Fraction(0)
            for w1_m in ("packed", "G"):
                for b5_m in (False, True):
                    rv = ps.eval_prep_case(
                        p_ps,
                        p_ps.l_default,
                        "V",
                        w1_m,
                        b5_m,
                        None,
                        batch_b_override=b_cand,
                        verify_levels=max_verify_levels,
                        verify_reps=verify_reps,
                    )
                    er255 = rv["eps_r_255"]
                    assert isinstance(er255, Fraction)
                    if er255 >= target_255:
                        return False, er255
                    if er255 > worst_255:
                        worst_255 = er255
            return (worst_255 < target_255), worst_255

        lo, hi = 1, 32
        while b_sound_ok(hi)[0] and hi < 512:
            lo = hi
            hi *= 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if b_sound_ok(mid)[0]:
                lo = mid
            else:
                hi = mid - 1
        b_max = lo

        b_candidates = sorted({params.k_fixed} | set(range(max(1, b_max - 4), b_max + 1)))

        for n in ns:
            cur = sieve_preprocessing(params, n, verify_reps=verify_reps)
            cur_mem = sieve_prep_memory_bytes(
                params, n, cur["B"], cur["kappa"][0], cur["kappa"][1], verify_reps
            )
            cur_ps = ps.eval_prep_case(
                p_ps,
                p_ps.l_default,
                "V",
                "packed",
                False,
                (cur["kappa"][0], cur["kappa"][1]),
                batch_b_override=cur["B"],
                verify_reps=verify_reps,
            )
            cur_eps_n = cur_ps["per_n_eps_r"][n]
            cur_eps_255 = cur_ps["eps_r_255"]
            assert isinstance(cur_eps_n, Fraction) and isinstance(cur_eps_255, Fraction)

            best_cfg: dict[str, Any] | None = None
            best_key: tuple[float, int, int] | None = None
            for b_try in b_candidates:
                sch_t = sieve_prep_schedule(params, b_try)
                v1_len = sch_t["batch_gates"]
                v2_len = 3 * params.D * sch_t["L"] * b_try
                k1_opts = [k for k in pow2_kappas if _verify_levels(v1_len, k) <= max_verify_levels]
                k2_opts = [k for k in pow2_kappas if _verify_levels(v2_len, k) <= max_verify_levels]
                for k1 in k1_opts:
                    for k2 in k2_opts:
                        mem_b = sieve_prep_memory_bytes(params, n, b_try, k1, k2, verify_reps)
                        if mem_b > mem_limit_bytes:
                            continue
                        cand_m = sieve_preprocessing(
                            params, n, B=b_try, verify_reps=verify_reps, kappa=(k1, k2)
                        )
                        key = (cand_m["bytes_per_party_attempt"], cand_m["rounds"], b_try)
                        if best_key is None or key < best_key:
                            best_key = key
                            best_cfg = cand_m

            assert best_cfg is not None
            b_opt = best_cfg["B"]
            k1_opt, k2_opt = best_cfg["kappa"]
            worst_n_eps = Fraction(0)
            worst_255_eps = Fraction(0)
            worst_all_modes_255_eps = Fraction(0)
            for l_sl in (p_ps.l_default, p_ps.l_cons):
                for md in ("V", "M"):
                    for w1_m in ("packed", "G"):
                        for b5_m in (False, True):
                            rv_o = ps.eval_prep_case(
                                p_ps,
                                l_sl,
                                md,
                                w1_m,
                                b5_m,
                                (k1_opt, k2_opt),
                                batch_b_override=b_opt,
                                verify_reps=verify_reps,
                            )
                            e255_o = rv_o["eps_r_255"]
                            assert isinstance(e255_o, Fraction)
                            worst_all_modes_255_eps = max(worst_all_modes_255_eps, e255_o)
                            if l_sl == p_ps.l_default and md == "V":
                                worst_255_eps = max(worst_255_eps, e255_o)
                                if not (b5_m and n < 4):
                                    en_o = rv_o["per_n_eps_r"][n]
                                    assert isinstance(en_o, Fraction)
                                    worst_n_eps = max(worst_n_eps, en_o)

            results.append(
                {
                    "param_set": params.name,
                    "n": n,
                    "current": {
                        "B": cur["B"],
                        "kappa": cur["kappa"],
                        "L_red": [1, 1],
                        "mb_per_attempt": cur["mb_per_party_attempt"],
                        "bytes_per_attempt": cur["bytes_per_party_attempt"],
                        "rounds": cur["rounds"],
                        "log2_eps_at_n": ps.fmt_up(ps.log2_frac_up(cur_eps_n), 2),
                        "log2_eps_n255": ps.fmt_up(ps.log2_frac_up(cur_eps_255), 2),
                        "memory_mb": cur_mem / 1e6,
                    },
                    "best": {
                        "B": b_opt,
                        "kappa": best_cfg["kappa"],
                        "L_red": best_cfg["verify_levels"],
                        "mb_per_attempt": best_cfg["mb_per_party_attempt"],
                        "bytes_per_attempt": best_cfg["bytes_per_party_attempt"],
                        "rounds": best_cfg["rounds"],
                        "delta_rounds": best_cfg["rounds"] - cur["rounds"],
                        "log2_eps_at_n": ps.fmt_up(ps.log2_frac_up(worst_n_eps), 2),
                        "log2_eps_n255": ps.fmt_up(ps.log2_frac_up(worst_255_eps), 2),
                        "log2_eps_all_modes_n255": ps.fmt_up(
                            ps.log2_frac_up(worst_all_modes_255_eps), 2
                        ),
                        "memory_mb": best_cfg["memory_estimate_mb"],
                        "pct_change": 100.0
                        * (best_cfg["bytes_per_party_attempt"] - cur["bytes_per_party_attempt"])
                        / cur["bytes_per_party_attempt"],
                    },
                }
            )
    return results


def format_optimized_prep_markdown(
    rows_opt: list[dict[str, Any]], max_verify_levels: int, memory_limit_gb: float
) -> str:
    """Format the current-vs-best preprocessing comparison table as Markdown."""
    out = [
        f"# Sieve Offline Preprocessing Optimization (L_red <= {max_verify_levels}, RAM <= {memory_limit_gb:g} GB, 3 <= n <= 255)\n",
        "Targets: Mode-V soundness `eps_prep < 2^-133` across all `3 <= n <= 255` (`SHAMIR_MAX_PARTIES = 255`, default pools `L = 47/49/46`) "
        "at `l_ver = 2` (`< 2^-131.8` across all modes V/M and conservative pools `L_cons = 62/64/61`).\n",
    ]
    tbl_rows = []
    for r in rows_opt:
        c = r["current"]
        b = r["best"]
        tbl_rows.append(
            [
                r["param_set"],
                str(r["n"]),
                f"B={c['B']}, k={c['kappa'][0]}/{c['kappa'][1]}, L=1",
                f"{c['mb_per_attempt']:.2f}",
                str(c["rounds"]),
                f"2^{c['log2_eps_at_n']}",
                f"{c['memory_mb']:.0f}",
                f"B={b['B']}, k={b['kappa'][0]}/{b['kappa'][1]}, L={b['L_red'][0]}",
                f"{b['mb_per_attempt']:.2f} ({b['pct_change']:+.1f}%)",
                f"{b['rounds']} ({b['delta_rounds']:+d})",
                f"2^{b['log2_eps_at_n']} (<=255: 2^{b['log2_eps_n255']}, all: 2^{b['log2_eps_all_modes_n255']})",
                f"{b['memory_mb']:.0f}",
            ]
        )
    out.append(
        _md_table(
            [
                "Set",
                "n",
                "Current cfg",
                "Cur MB/att",
                "Cur rnds",
                "Cur eps(n)",
                "Cur RAM MB",
                "Best cfg",
                "Best MB/att",
                "Best rnds",
                "Best eps(n)",
                "Best RAM MB",
            ],
            tbl_rows,
            2,
        )
    )
    return "\n".join(out) + "\n"


def check_measured(
    paths: list[str],
    tolerance: float,
    verify_reps: int,
    protocol: str = "sieve",
    leader_only_r3: bool = False,
    verify_kappa: int | tuple[int | None, int | None] | None = None,
    verify_levels: int | None = None,
) -> bool:
    """Compare the model with measured CSVs written by `scripts/run_eval.sh`.

    Uses the columns param_set, n, kb (attempts per batch), phase,
    bytes_per_party (payload bytes sent per party, averaged over parties
    and repetitions), rounds (mean rounds per repetition) and, if present,
    online (abort / a3 / b5).  For a `prep` row the measured value per
    attempt is bytes_per_party / kb and the model is `sieve_preprocessing`
    with B = kb.  For a `sign` row, one signature takes rounds / R batches
    (R rounds per batch), so the measured value per attempt is
    bytes_per_party * R / (rounds * kb).  Rows of other phases are skipped.
    Returns True iff every compared row is within `tolerance` (relative).
    """
    ok = True
    compared = 0
    print(f"{'file':<28} {'set':<9} {'n':>3} {'K/B':>3} {'phase':<5} "
          f"{'measured B/att':>15} {'model B/att':>14} {'diff':>8}")
    for path in paths:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                params = PARAMS_BY_NAME.get(row.get("param_set", ""))
                phase = row.get("phase", "")
                if params is None or phase not in ("prep", "sign"):
                    continue
                n = int(row["n"])
                kb = int(row["kb"])
                measured_party = float(row["bytes_per_party"])
                online_mode = row.get("online", "abort") or "abort"
                if phase == "prep":
                    if protocol != "sieve" or online_mode != "abort":
                        continue
                    measured = measured_party / kb
                    model_val = sieve_preprocessing(
                        params,
                        n,
                        B=kb,
                        verify_reps=verify_reps,
                        kappa=verify_kappa,
                        verify_levels=verify_levels,
                    )["bytes_per_party_attempt"]
                else:
                    if protocol == "quorus2" or online_mode == "quorus2":
                        on = quorus2_online(
                            params, n, leader_only_r3=leader_only_r3
                        )
                    elif protocol == "quorus2lut" or online_mode == "quorus2lut":
                        on = quorus2lut_online(
                            params, n, leader_only_r3=leader_only_r3
                        )
                    else:
                        on = sieve_online(params, n, "packed", online_mode,
                                          leader_only_r3=leader_only_r3)
                    rounds = float(row["rounds"])
                    measured = measured_party * on["rounds"] / (rounds * kb)
                    model_val = on["per_party_bytes"]
                diff = (model_val - measured) / measured
                compared += 1
                flag = "" if abs(diff) <= tolerance else "  FAIL"
                ok = ok and not flag
                name = path.rsplit("/", 1)[-1][:28]
                print(f"{name:<28} {params.name:<9} {n:>3} {kb:>3} {phase:<5} "
                      f"{measured:>15,.1f} {model_val:>14,.1f} {100 * diff:>+7.3f}%{flag}")
    if compared == 0:
        print("no comparable rows found")
        return False
    print(f"{compared} rows compared, tolerance {100 * tolerance:.2f}%: "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analytical cost model for threshold ML-DSA protocols."
    )
    parser.add_argument(
        "--markdown-only",
        action="store_true",
        help="Print only the Markdown tables.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the JSON dump.",
    )
    parser.add_argument(
        "--verify-reps",
        type=int,
        default=GS_DEFAULT_VERIFY_REPS,
        help="Parallel F_{q^4} verification instances per batch for Sieve "
        f"(default: {GS_DEFAULT_VERIFY_REPS}).",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        metavar="CSV",
        help="Compare the model with measured CSVs from scripts/run_eval.sh "
        "and exit non-zero if any row differs by more than --tolerance.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Relative tolerance for --check (default: 0.02).",
    )
    parser.add_argument(
        "--protocol",
        choices=("sieve", "quorus2", "quorus2lut"),
        default="sieve",
        help="Protocol of the measured CSVs for --check (default: sieve).",
    )
    parser.add_argument(
        "--leader-only-r3",
        action="store_true",
        help="For --check: the measured runs sent Round 3 to one leader only.",
    )
    parser.add_argument(
        "--verify-kappa",
        default=None,
        help="For --check on prep CSVs: coset-NTT block size `<k>` or `<k1,k2>`.",
    )
    parser.add_argument(
        "--verify-levels",
        type=int,
        default=None,
        help="For --check on prep CSVs: target max verifier reduction stages L_red.",
    )
    parser.add_argument(
        "--optimize-prep",
        action="store_true",
        help="Search optimal (B, kappa, L_red) per (parameter set, n) and print comparison table.",
    )
    parser.add_argument(
        "--max-verify-levels",
        type=int,
        default=2,
        help="Maximum reduction levels L_red per verifier in --optimize-prep (default: 2).",
    )
    parser.add_argument(
        "--memory-limit-gb",
        type=float,
        default=16.0,
        help="Per-party memory cap in GB for --optimize-prep (default: 16.0).",
    )
    args = parser.parse_args()

    if args.check:
        ok = check_measured(
            args.check,
            args.tolerance,
            args.verify_reps,
            args.protocol,
            args.leader_only_r3,
            verify_kappa=_parse_kappa_cli(args.verify_kappa),
            verify_levels=args.verify_levels,
        )
        sys.exit(0 if ok else 1)

    if args.optimize_prep:
        rows_opt = optimize_sieve_preprocessing(
            verify_reps=args.verify_reps,
            max_verify_levels=args.max_verify_levels,
            memory_limit_gb=args.memory_limit_gb,
        )
        if args.json_only:
            print(json.dumps(rows_opt, indent=2))
        else:
            print(
                format_optimized_prep_markdown(
                    rows_opt, args.max_verify_levels, args.memory_limit_gb
                )
            )
        return

    model = build_full_model(verify_reps=args.verify_reps)
    if args.json_only:
        print(dump_json(model))
        return
    print(format_markdown_tables(model))
    if not args.markdown_only:
        print("## JSON Dump\n")
        print("```json")
        print(dump_json(model))
        print("```")


if __name__ == "__main__":
    main()
