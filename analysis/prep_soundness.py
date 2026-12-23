#!/usr/bin/env python3
"""Exact soundness evaluation for distributed preprocessing, DKG, and import.

Evaluates the statistical soundness bound eps_prep of the (n, t_Q <= t)
F_{q^4} MPC backend across ML-DSA-44, ML-DSA-65, and ML-DSA-87 up to the
implementation's party-count limit n <= N_MAX_PARTIES = 255 (`SHAMIR_MAX_PARTIES`,
nonzero one-byte party identifiers 1..255) for:
  - Presignature batch generation (Mode V and Mode M; default pools L = 47/49/46
    and conservative pools L = 62/64/61; base-delta packed w1 and subgroup G
    encodings; abort, A3, and B5 handle sets; all Shamir-admissible quorums
    with 3 <= n <= 127 and 3 <= n <= 255, using stage-aligned gate counts
    matching `src/prep/prep.c` and `analysis/cost_model.py`).
  - Dealer-free key generation (Pi_KeyGen) and exact key import (Pi_Import)
    with stage-aligned gate counts across all 3 <= n <= 127 and 3 <= n <= 255.

Definitions of the bound parameters over K = F_{q^4} (|K| = q^4, q = 8,380,417):
  - M_c: number of unaligned product assertions recorded in the multiplication batch.
  - M_ver: total scalar inner-product length verified in Freeze.
  - A_DN(n): stage-aligned count of public masked scalars entering the digest.
  - N_king(n): stage-aligned count of gate-king resharings.
  - N_cl(n, t): sharings dealt across all dealers in one checked degree class
    (with degree d_sh < n - 1).
  - N_deal(n, t): total sharings dealt across all checked degree classes.
  - L_red: number of dimension-reduction stages until vector length <= kappa_ver,
    yielding h = ceil(M_ver / kappa_ver^{L_red}) and root budget
    E(M_c, M_ver, kappa_ver) = M_c - 1 + L_red * (3 * kappa_ver - 2) + 3 * h + 1.
  - Mode V adds a second verification over M' = A'_DN = (N + s_sl) * L * B
    degree-2t slot inner products of total scalar length M'_ver = (1 + s_sl)*D*L*B
    at block size kappa'_ver (s_sl = 2 for packed w1, 3 for G).

By default, verifier block sizes match the C implementation defaults (2048 / 4096 / 4096
for ML-DSA-44 / -65 / -87 at B = 9 / 11 / 8, and smallest power of two >= 16 with
one reduction stage in key generation and import); `--batch-sizes`, `--block-sizes`,
`--verify-levels`, and `--verify-reps` evaluate general (B, kappa, L_red, r)
configurations, and `--report` prints the full set of tables for the chosen
decoupled-batch two-level coset-NTT configuration (B = 31/23/18, kappa = 256).

All numerators and probabilities are computed in exact Python integer and
fractions.Fraction arithmetic (with 60-digit directed-rounding decimal.Decimal
for binomial candidate-shortage tails and base-2 logarithms).

Standard library only (Python 3).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import json
import math
import os
import sys

Q = 8_380_417
Q_BITS = 23
N_RING = 256
EXT_DEG = 4
FIELD_K_SIZE = Q ** EXT_DEG
N_MAX_PARTIES = 255
DEFAULT_BLOCK_SIZES: tuple[int, int, int] = (2048, 4096, 4096)

CTX_UP = Context(prec=60, rounding=ROUND_CEILING)
CTX_DN = Context(prec=60, rounding=ROUND_FLOOR)
LN2_HI = Decimal("0.69314718055994530941723212145817656807550013436026")
LN2_LO = Decimal("0.69314718055994530941723212145817656807550013436025")


def log2_frac_up(val: Fraction) -> Decimal:
    """Return an upward-rounded upper bound on log2(val) for val > 0."""
    if val <= 0:
        raise ValueError("log2_frac_up expects a positive Fraction")
    shift = val.denominator.bit_length() - val.numerator.bit_length()
    if shift >= 0:
        num_s = val.numerator << shift
        den_s = val.denominator
    else:
        num_s = val.numerator
        den_s = val.denominator << (-shift)
    ratio_hi = CTX_UP.divide(Decimal(num_s), Decimal(den_s))
    ln_hi = CTX_UP.add(CTX_UP.ln(ratio_hi), Decimal("1e-55"))
    log2_ratio = CTX_UP.divide(ln_hi, LN2_LO if ln_hi >= 0 else LN2_HI)
    return CTX_UP.subtract(log2_ratio, Decimal(shift))


def fmt_up(val: Decimal, places: int = 2) -> str:
    """Format Decimal val rounded toward +infinity to `places` decimals."""
    quant = Decimal(10) ** (-places)
    return str(val.quantize(quant, rounding=ROUND_CEILING))


def fmt_dn(val: Decimal, places: int = 2) -> str:
    """Format exact integer log2 lower bound (for q^4) rounded downward."""
    quant = Decimal(10) ** (-places)
    return str(val.quantize(quant, rounding=ROUND_FLOOR))


def log2_dec_up(val: Decimal) -> Decimal:
    """Return an upward-rounded upper bound on log2(val) for val > 0."""
    if val <= 0:
        raise ValueError("log2_dec_up expects a positive Decimal")
    ln_hi = CTX_UP.add(CTX_UP.ln(val), Decimal("1e-55"))
    return CTX_UP.divide(ln_hi, LN2_LO if ln_hi >= 0 else LN2_HI)


def pool_shortage_log2_up(m_req: int, p_exact: Fraction, n_trials: int) -> Decimal:
    """Certified upward-rounded log2 upper bound on Pr[Bin(n_trials, p_exact) < m_req]."""
    if m_req <= 0:
        return Decimal("-Infinity")
    if n_trials < m_req:
        return Decimal(0)
    p_lo = CTX_DN.divide(Decimal(p_exact.numerator), Decimal(p_exact.denominator))
    p_hi = CTX_UP.divide(Decimal(p_exact.numerator), Decimal(p_exact.denominator))
    q_hi = CTX_UP.subtract(Decimal(1), p_lo)

    k = m_req - 1
    comb_k = math.comb(n_trials, k)
    term = CTX_UP.multiply(
        Decimal(comb_k),
        CTX_UP.multiply(CTX_UP.power(p_hi, Decimal(k)), CTX_UP.power(q_hi, Decimal(n_trials - k))),
    )
    acc = term
    while k > 0:
        ratio = CTX_UP.divide(
            CTX_UP.multiply(Decimal(k), q_hi),
            CTX_DN.multiply(Decimal(n_trials - k + 1), p_lo),
        )
        term = CTX_UP.multiply(term, ratio)
        if ratio < Decimal("0.95") and term < CTX_DN.multiply(acc, Decimal("1e-52")):
            rem = CTX_UP.divide(term, CTX_DN.subtract(Decimal(1), ratio))
            acc = CTX_UP.add(acc, rem)
            break
        acc = CTX_UP.add(acc, term)
        k -= 1
    return log2_dec_up(acc)


def pool_size(m_req: int, p_succ: float, u_bits: int) -> int:
    """Smallest N_cand >= m_req with Pr[Bin(N_cand, p_succ) < m_req] <= 2^-u_bits."""
    target = -u_bits * math.log(2.0)
    lp = math.log(p_succ)
    l1p = math.log1p(-p_succ)

    def log_lower_tail(n_trials: int) -> float:
        k_idx = m_req - 1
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

    lo = m_req
    hi = max(m_req + 10, int(math.ceil(m_req / p_succ * 1.15)) + 512)
    while log_lower_tail(hi) > target:
        hi = int(hi * 1.5)
    while lo < hi:
        mid = (lo + hi) // 2
        if log_lower_tail(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def nonce_flag_network(b_y: int, beta: int) -> dict[str, int]:
    """Gate counts of the depth-5 Sklansky nonce-flag circuit per candidate."""
    gates: list[tuple[int, int, int, int]] = []
    next_wire = [2 * b_y]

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
        e = []
        for i in range(b_y):
            bit_set = (bound >> i) & 1
            e.append((b_y + i if bit_set else i) if upper else (i if bit_set else b_y + i))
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


def power_tuple_stage(deg: int, cur: int, stage: int) -> tuple[int, int, int]:
    """Products (public_scalar, private, new_top) of one power-tuple stage."""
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


def align_up(x: int, n: int) -> int:
    """Round x up to a multiple of n when x > 0."""
    return -(-x // n) * n if x > 0 else 0


def choose_verify_kappa(vec_len: int) -> int:
    """Default coset-NTT block size in {1024, 2048, 4096}."""
    for kappa in (1024, 2048, 4096):
        if vec_len <= kappa * kappa:
            return kappa
    return 4096


def choose_verify_kappa_for_levels(vec_len: int, target_levels: int) -> int:
    """Communication-minimizing power-of-two coset-NTT block size in [2, 4096] with <= target_levels reductions."""
    if vec_len <= 0:
        return 1024
    best_k = 4096
    best_cost: tuple[int, int, int] | None = None
    k = 2
    while k <= 4096:
        l_red, h_blocks, _ = verifier_error_e(1, vec_len, k)
        if l_red <= target_levels:
            cand = (2 * l_red * (k - 1) + 2 * h_blocks + l_red, l_red, k)
            if best_cost is None or cand < best_cost:
                best_cost = cand
                best_k = k
        k <<= 1
    return best_k


def kg_choose_verify_kappa(vec_len: int) -> int:
    """Smallest power-of-two block size in [16, 4096] with one reduction."""
    k = 16
    while k < 4096 and k * k < vec_len:
        k <<= 1
    return k


def verifier_error_e(m_assert: int, m_ver: int, kappa_ver: int) -> tuple[int, int, int]:
    """Compute (L_red, h, E(M, M_ver, kappa_ver)) for the inner-product verifier."""
    l_red = 0
    cap = kappa_ver
    while m_ver > cap:
        l_red += 1
        cap *= kappa_ver
    denom = (kappa_ver ** l_red) if l_red > 0 else 1
    h_blocks = (m_ver + denom - 1) // denom
    e_val = (m_assert - 1) + l_red * (3 * kappa_ver - 2) + 3 * h_blocks + 1
    return l_red, h_blocks, e_val


@dataclass(frozen=True)
class PrepParams:
    name: str
    k: int
    l: int
    b_y: int
    eta: int
    tau: int
    delta: int
    a_delta: int
    m_pack: int
    batch_b: int
    pool_u: int
    l_default: int
    l_cons: int

    @property
    def z_dim(self) -> int:
        return self.l * N_RING

    @property
    def w_dim(self) -> int:
        return self.k * N_RING

    @property
    def d_dim(self) -> int:
        return self.z_dim + self.w_dim

    @property
    def beta(self) -> int:
        return self.tau * self.eta


PARAM_SETS: tuple[PrepParams, ...] = (
    PrepParams("ML-DSA-44", 4, 4, 18, 2, 39, 44, 109, 4, 9, 160, 47, 62),
    PrepParams("ML-DSA-65", 6, 5, 20, 4, 49, 16, 105, 5, 11, 224, 49, 64),
    PrepParams("ML-DSA-87", 8, 7, 20, 2, 60, 16, 105, 5, 8, 288, 46, 61),
)


def _resolve_kappa(
    vec_len: int,
    override: int | tuple[int | None, int | None] | None,
    which: int,
    verify_levels: int | None,
) -> int:
    ov = override[which] if isinstance(override, tuple) else override
    if ov is not None:
        return ov
    if verify_levels is not None and verify_levels >= 1:
        return choose_verify_kappa_for_levels(vec_len, verify_levels)
    return choose_verify_kappa(vec_len)


def eval_prep_case(
    p: PrepParams,
    l_slots: int,
    comp_mode: str,
    w1_mode: str,
    b5_mode: bool,
    kappa_override: int | tuple[int | None, int | None] | None = None,
    batch_b_override: int | None = None,
    verify_levels: int | None = None,
    verify_reps: int = 2,
    n_max: int = N_MAX_PARTIES,
) -> dict[str, object]:
    """Evaluate exact stage-aligned soundness numerators and eps_prep for 3 <= n <= n_max."""
    b_sz = p.batch_b if batch_b_override is None else batch_b_override
    if b_sz < 1 or verify_reps < 1 or n_max < 3:
        raise ValueError("batch_b >= 1, verify_reps >= 1, and n_max >= 3 required")
    p_c = (Q / (1 << Q_BITS)) * ((1.0 - 1.0 / Q) ** Q_BITS)
    p_bit = (1.0 - 1.0 / Q) ** p.b_y

    n_cand_w = pool_size(b_sz * p.w_dim, p_c, p.pool_u)
    n_cand_ov = pool_size(b_sz, p_c, p.pool_u)
    n_cand_y = pool_size(b_sz * p.z_dim, p_bit, p.pool_u)
    cands = n_cand_w + n_cand_ov
    s_squares = Q_BITS * cands + p.b_y * n_cand_y

    yflags = nonce_flag_network(p.b_y, p.beta)
    d44 = p.delta == 44
    n_scal_ip = 2 if w1_mode == "packed" else 3
    n_slot_open = N_RING + n_scal_ip
    n_w1_pow = b_sz * (p.w_dim if w1_mode == "packed" else l_slots)

    tuple_fams = (
        (23, 3 * b_sz * p.w_dim + 2 * b_sz),
        (p.delta - 1, n_w1_pow),
        (l_slots, b_sz * p.d_dim),
        (4 * p.beta, b_sz * l_slots),
    )
    pub = [0] * 5
    prv = [0] * 5
    tops = [1, 1, 1, 1]
    for stg in range(5):
        for idx, (deg, cnt) in enumerate(tuple_fams):
            pu, pr, tops[idx] = power_tuple_stage(deg, tops[idx], stg)
            pub[stg] += cnt * pu
            prv[stg] += cnt * pr

    m_slot_batch = (
        (N_RING + 1) if comp_mode == "V" else (2 * N_RING + 1 + n_scal_ip)
    ) * b_sz * l_slots
    prv[0] += (
        s_squares
        + 42 * cands
        + b_sz * p.d_dim
        + m_slot_batch
        + (b_sz * p.z_dim if b5_mode else 0)
    )
    prv[1] += 55 * cands
    pub[2] += 4 * cands + (n_cand_w if d44 else 0) + n_cand_y * yflags["stage3_public"]
    prv[2] += 2 * cands + (2 * n_cand_w if d44 else n_cand_w) + n_cand_y * yflags["stage3_private"]
    pub[3] += (n_cand_w if d44 else 0) + n_cand_y * yflags["stage4_public"]
    prv[3] += cands + (n_cand_w if d44 else 0) + n_cand_y * yflags["stage4_private"]
    prv[4] += n_cand_y * yflags["stage5_private"]

    m_c = sum(pub) + sum(prv)
    pub_un = sum(pub)
    if comp_mode == "V":
        m_ver = m_c
    else:
        m_ver = m_c + b_sz * (
            n_scal_ip * l_slots * (p.d_dim - 1)
            + N_RING * l_slots * (p.k + p.l - 1)
        )

    kappa_1 = _resolve_kappa(m_ver, kappa_override, 0, verify_levels)
    l_red_1, h_1, e_1 = verifier_error_e(m_c, m_ver, kappa_1)

    if comp_mode == "V":
        m_prime = b_sz * n_slot_open * l_slots
        m_ver_prime = (1 + n_scal_ip) * p.d_dim * l_slots * b_sz
        kappa_2 = _resolve_kappa(m_ver_prime, kappa_override, 1, verify_levels)
        l_red_2, h_2, e_2 = verifier_error_e(m_prime, m_ver_prime, kappa_2)
        num_2 = e_2 + max(0, m_prime - 1)
    else:
        m_prime = 0
        m_ver_prime = 0
        kappa_2 = 0
        l_red_2 = 0
        h_2 = 0
        e_2 = 0
        num_2 = 0

    n_pow = b_sz * (3 * p.w_dim + 2 + p.d_dim + l_slots) + n_w1_pow
    extra_rand = b_sz * (
        2 * p.d_dim
        + n_slot_open * l_slots
        + ((l_slots * p.d_dim + (1 + n_scal_ip) * p.d_dim) if comp_mode == "M" else 0)
        + (1 if b5_mode else 0)
    )
    w_enc_len = math.ceil(p.w_dim / p.m_pack) if w1_mode == "packed" else p.w_dim

    if comp_mode == "V":
        n_open_t = (
            b_sz * (5 * p.w_dim + 3 * p.d_dim + 4)
            + n_w1_pow
            + (b_sz * (p.z_dim + w_enc_len) if b5_mode else 0)
        )
        n_open_2t = b_sz * n_slot_open * l_slots
    else:
        n_open_t = (
            b_sz * (5 * p.w_dim + (4 + n_scal_ip) * p.d_dim + 4 + l_slots * p.d_dim + n_slot_open * l_slots)
            + n_w1_pow
            + (b_sz * (p.z_dim + w_enc_len) if b5_mode else 0)
        )
        n_open_2t = 0
    z_2t_cnt = (0 if b5_mode else b_sz * p.z_dim) + n_open_2t

    def num1_at_n_circuit(n: int, v_reps: int, b5_restrict_t: bool = False) -> int:
        if b5_restrict_t and b5_mode and n < 4:
            return 0
        vm1 = EXT_DEG * v_reps * (l_red_1 + 4)
        vm2 = (EXT_DEG * v_reps * (l_red_2 + 4)) if comp_mode == "V" else 0
        pub_al = sum(align_up(x, n) for x in pub)
        prv_al = sum(align_up(x, n) for x in prv)
        r_star = s_squares + n_cand_w + n_pow + b_sz * p.z_dim + extra_rand + pub_al + vm1 + vm2
        t_max = (n - 1) // 3 if (b5_restrict_t and b5_mode) else (n - 1) // 2
        if t_max < 1:
            return 0
        # Every class term is monotone non-decreasing in t on [1, t_max], except the
        # [2*t < n - 1] indicators, which step down only above floor((n - 2) / 2).
        t_cands = {t_max, max(1, min(t_max, (n - 2) // 2))}
        best_n = 0
        for t in t_cands:
            ext = n - t
            d_star = t * math.ceil(prv_al / n)
            n_cl_tf = n * (math.ceil(r_star / ext) + math.ceil(d_star / ext))
            n_cl_tz = n * math.ceil(n_open_t / ext)
            n_cl_2tz = n * math.ceil(z_2t_cnt / ext) if 2 * t < n - 1 else 0
            n_cl_dwz = (
                n * math.ceil((b_sz * w_enc_len) / ext)
                if (not b5_mode and n - t - 1 > t)
                else 0
            )
            val = n_cl_tf + n_cl_tz + n_cl_2tz + n_cl_dwz + prv_al + e_1 + max(0, pub_al - 1)
            if val > best_n:
                best_n = val
        return best_n

    def num1_at_n(n: int, v_reps: int) -> int:
        return num1_at_n_circuit(n, v_reps, b5_restrict_t=True)

    def max_checked_aligned(n_limit: int, v_reps: int) -> int:
        # Maximize over all honest-majority 2t + 1 <= n <= n_limit for the MPC circuit
        # (uniform upper bound covering t < n/3 for B5 as a subset).
        best = 0
        for n in range(3, n_limit + 1):
            val = num1_at_n_circuit(n, v_reps, b5_restrict_t=False)
            if val > best:
                best = val
        return best

    lim_127 = min(127, n_max)
    num_1_127_r1 = max_checked_aligned(lim_127, 1)
    num_1_max_r1 = max_checked_aligned(n_max, 1)
    num_1_127_r2 = max_checked_aligned(lim_127, 2)
    num_1_max_r2 = max_checked_aligned(n_max, 2)
    num_1_127_r = (
        num_1_127_r2
        if verify_reps == 2
        else (num_1_127_r1 if verify_reps == 1 else max_checked_aligned(lim_127, verify_reps))
    )
    num_1_max_r = (
        num_1_max_r2
        if verify_reps == 2
        else (num_1_max_r1 if verify_reps == 1 else max_checked_aligned(n_max, verify_reps))
    )

    eps_1_127 = Fraction(num_1_127_r1 + num_2, FIELD_K_SIZE)
    eps_1_255 = Fraction(num_1_max_r1 + num_2, FIELD_K_SIZE)
    eps_2_127 = Fraction(num_1_127_r2, FIELD_K_SIZE) ** 2 + Fraction(num_2, FIELD_K_SIZE) ** 2
    eps_2_255 = Fraction(num_1_max_r2, FIELD_K_SIZE) ** 2 + Fraction(num_2, FIELD_K_SIZE) ** 2
    eps_r_127 = (
        Fraction(num_1_127_r, FIELD_K_SIZE) ** verify_reps
        + Fraction(num_2, FIELD_K_SIZE) ** verify_reps
    )
    eps_r_255 = (
        Fraction(num_1_max_r, FIELD_K_SIZE) ** verify_reps
        + Fraction(num_2, FIELD_K_SIZE) ** verify_reps
    )

    forb_nodes_1 = l_red_1 * kappa_1 + h_1 + 1
    forb_nodes_2 = (l_red_2 * kappa_2 + h_2 + 1) if comp_mode == "V" else 0
    forb_prob_r = Fraction(verify_reps * (forb_nodes_1 + forb_nodes_2), FIELD_K_SIZE)

    per_n_num1 = {
        n: num1_at_n(n, verify_reps)
        for n in (3, 7, 15, 31, 63, 127)
        if n <= n_max and (not b5_mode or n >= 4)
    }
    per_n_eps_r = {
        n: Fraction(v, FIELD_K_SIZE) ** verify_reps + Fraction(num_2, FIELD_K_SIZE) ** verify_reps
        for n, v in per_n_num1.items()
    }

    qv_1 = 2 * l_red_1 * (kappa_1 - 1) + 2 * h_1
    qv_2 = (2 * l_red_2 * (kappa_2 - 1) + 2 * h_2) if comp_mode == "V" else 0

    return {
        "param": p.name,
        "B": b_sz,
        "L": l_slots,
        "mode": comp_mode,
        "w1": w1_mode,
        "b5": b5_mode,
        "verify_reps": verify_reps,
        "c_y": yflags["total"],
        "candidates": {"Cw": n_cand_w, "Cov": n_cand_ov, "Cy": n_cand_y, "S": s_squares},
        "M_c": m_c,
        "M_ver": m_ver,
        "A_DN": pub_un,
        "kappa_1": kappa_1,
        "L_red_1": l_red_1,
        "h_1": h_1,
        "E_1": e_1,
        "M_prime": m_prime,
        "M_ver_prime": m_ver_prime,
        "kappa_2": kappa_2,
        "L_red_2": l_red_2,
        "h_2": h_2,
        "E_2": e_2,
        "qv_total": qv_1 + qv_2,
        "num_1_127": num_1_127_r2,
        "num_1_255": num_1_max_r2,
        "num_1_r_127": num_1_127_r,
        "num_1_r_255": num_1_max_r,
        "num_2": num_2,
        "eps_1_127": eps_1_127,
        "eps_1_255": eps_1_255,
        "eps_2_127": eps_2_127,
        "eps_2_255": eps_2_255,
        "eps_r_127": eps_r_127,
        "eps_r_255": eps_r_255,
        "forb_nodes_1": forb_nodes_1,
        "forb_nodes_2": forb_nodes_2,
        "forbidden_nodes_per_rep": forb_nodes_1 + forb_nodes_2,
        "forbidden_abort_prob": forb_prob_r,
        "per_n_num1_r": per_n_num1,
        "per_n_eps_r": per_n_eps_r,
        "num1_at_q_minus_1_r": num1_at_n_circuit(Q - 1, verify_reps, b5_restrict_t=False),
    }


def eval_keygen_and_import(
    p: PrepParams,
    kappa_override: int | None = None,
    n_max: int = N_MAX_PARTIES,
) -> dict[str, object]:
    """Evaluate stage-aligned soundness bounds for Pi_KeyGen and Pi_Import over 3 <= n <= n_max."""
    p_bit_1 = 1.0 - 1.0 / Q
    b_eta = 3 if p.eta == 2 else 4
    g_eta = 2 if p.eta == 2 else 3
    p_kg = ((1.0 - 1.0 / Q) ** b_eta) * ((2 * p.eta + 1) / (1 << b_eta))
    c_kg = pool_size(p.d_dim, p_kg, p.pool_u)
    c_seed = pool_size(256, p_bit_1, p.pool_u)

    s_kg = b_eta * c_kg + c_seed
    stg2_dn_kg = (g_eta - 1) * c_kg
    m_c_kg = s_kg + g_eta * c_kg
    k_kg = kappa_override if kappa_override is not None else kg_choose_verify_kappa(m_c_kg)
    l_kg, _, e_kg = verifier_error_e(m_c_kg, m_c_kg, k_kg)
    z_t_kg = math.ceil((c_kg + 256) / 22) + p.w_dim

    m_c_imp = 2 * p.eta * p.d_dim
    stg1_dn_imp, stg1_pr_imp = p.d_dim, 2 * p.d_dim
    stg2_dn_imp = 0 if p.eta == 2 else p.d_dim
    stg2_pr_imp = p.d_dim if p.eta == 2 else 4 * p.d_dim
    k_imp = kappa_override if kappa_override is not None else kg_choose_verify_kappa(m_c_imp)
    l_imp, _, e_imp = verifier_error_e(m_c_imp, m_c_imp, k_imp)
    z_t_imp = 2 * p.d_dim + p.w_dim

    def max_ki_aligned(n_limit: int, v_reps: int) -> tuple[int, int]:
        best_kg = best_imp = 0
        for n in range(3, n_limit + 1):
            dn_k = align_up(stg2_dn_kg, n)
            pr_k = align_up(s_kg, n) + align_up(c_kg, n)
            r_k = s_kg + dn_k + EXT_DEG * v_reps * (l_kg + 4)

            dn_i = align_up(stg1_dn_imp, n) + align_up(stg2_dn_imp, n)
            pr_i = align_up(stg1_pr_imp, n) + align_up(stg2_pr_imp, n)
            r_i = p.d_dim + dn_i + EXT_DEG * v_reps * (l_imp + 4)

            t = (n - 1) // 2
            ext = n - t
            d_k = t * math.ceil(pr_k / n)
            nd_k = n * (math.ceil(r_k / ext) + math.ceil(d_k / ext) + math.ceil(z_t_kg / ext))
            best_kg = max(best_kg, nd_k + pr_k + e_kg + max(0, dn_k - 1))

            d_i = t * math.ceil(pr_i / n)
            nd_i = n * (math.ceil(r_i / ext) + math.ceil(d_i / ext) + math.ceil(z_t_imp / ext))
            best_imp = max(best_imp, nd_i + pr_i + e_imp + max(0, dn_i - 1))
        return best_kg, best_imp

    lim_127 = min(127, n_max)
    kg_127_r1, imp_127_r1 = max_ki_aligned(lim_127, 1)
    kg_255_r1, imp_255_r1 = max_ki_aligned(n_max, 1)
    kg_127_r2, imp_127_r2 = max_ki_aligned(lim_127, 2)
    kg_255_r2, imp_255_r2 = max_ki_aligned(n_max, 2)
    kg_255_r3, imp_255_r3 = max_ki_aligned(n_max, 3)

    return {
        "param": p.name,
        "kappa_kg": k_kg,
        "kappa_imp": k_imp,
        "num_kg_127_r2": kg_127_r2,
        "num_kg_255_r2": kg_255_r2,
        "num_imp_127_r2": imp_127_r2,
        "num_imp_255_r2": imp_255_r2,
        "eps_kg_l1_127": Fraction(kg_127_r1, FIELD_K_SIZE),
        "eps_kg_l1_255": Fraction(kg_255_r1, FIELD_K_SIZE),
        "eps_kg_l2_127": Fraction(kg_127_r2, FIELD_K_SIZE) ** 2,
        "eps_kg_l2_255": Fraction(kg_255_r2, FIELD_K_SIZE) ** 2,
        "eps_kg_l3_255": Fraction(kg_255_r3, FIELD_K_SIZE) ** 3,
        "eps_imp_l1_127": Fraction(imp_127_r1, FIELD_K_SIZE),
        "eps_imp_l1_255": Fraction(imp_255_r1, FIELD_K_SIZE),
        "eps_imp_l2_127": Fraction(imp_127_r2, FIELD_K_SIZE) ** 2,
        "eps_imp_l2_255": Fraction(imp_255_r2, FIELD_K_SIZE) ** 2,
        "eps_imp_l3_255": Fraction(imp_255_r3, FIELD_K_SIZE) ** 3,
    }


BlockSpec = int | tuple[int | None, int | None] | None


def _parse_one_block_spec(token: str) -> BlockSpec:
    t = token.strip().lower()
    if t == "auto":
        return None
    if ":" in t:
        p1, p2 = [x.strip() for x in t.split(":", 1)]
        k1 = None if p1 == "auto" else int(p1)
        k2 = None if p2 == "auto" else int(p2)
        if (k1 is not None and k1 < 2) or (k2 is not None and k2 < 2):
            raise ValueError("block sizes must be >= 2")
        return (k1, k2)
    val = int(t)
    if val < 2:
        raise ValueError("block size must be >= 2")
    return val


def parse_block_sizes(spec: str) -> tuple[BlockSpec, BlockSpec, BlockSpec]:
    """Parse `--block-sizes` as `auto`, `<k>` / `<k1:k2>`, or three comma/slash-separated specs."""
    parts = [p.strip() for p in spec.replace("/", ",").split(",") if p.strip()]
    if len(parts) == 1:
        val = _parse_one_block_spec(parts[0])
        return (val, val, val)
    if len(parts) == 3:
        return (
            _parse_one_block_spec(parts[0]),
            _parse_one_block_spec(parts[1]),
            _parse_one_block_spec(parts[2]),
        )
    raise ValueError("expected `auto`, `<k>`, `<k1:k2>`, or three specs for 44,65,87")


def parse_batch_sizes(spec: str | None) -> tuple[int | None, int | None, int | None]:
    """Parse `--batch-sizes` as one integer or three comma/slash-separated integers."""
    if spec is None or not spec.strip():
        return (None, None, None)
    parts = [p.strip() for p in spec.replace("/", ",").split(",") if p.strip()]
    if len(parts) == 1:
        b = int(parts[0])
        if b < 1:
            raise ValueError("batch size must be >= 1")
        return (b, b, b)
    if len(parts) == 3:
        vals = tuple(int(x) for x in parts)
        if any(v < 1 for v in vals):
            raise ValueError("batch sizes must be >= 1")
        return (vals[0], vals[1], vals[2])
    raise ValueError("expected `<B>` or `<B44>,<B65>,<B87>`")


def eval_pool_shortage_bounds(p: PrepParams, batch_b: int | None = None) -> dict[str, object]:
    """Certified upward-rounded log2 bounds on candidate-pool shortage probabilities."""
    b_sz = p.batch_b if batch_b is None else batch_b
    p_c_flt = (Q / (1 << Q_BITS)) * ((1.0 - 1.0 / Q) ** Q_BITS)
    p_y_flt = (1.0 - 1.0 / Q) ** p.b_y
    cw = pool_size(b_sz * p.w_dim, p_c_flt, p.pool_u)
    cov = pool_size(b_sz, p_c_flt, p.pool_u)
    cy = pool_size(b_sz * p.z_dim, p_y_flt, p.pool_u)

    p_c_exact = Fraction(Q, 1 << Q_BITS) * (Fraction(Q - 1, Q) ** Q_BITS)
    p_y_exact = Fraction(Q - 1, Q) ** p.b_y

    lg_w = pool_shortage_log2_up(b_sz * p.w_dim, p_c_exact, cw)
    lg_ov = pool_shortage_log2_up(b_sz, p_c_exact, cov)
    lg_y = pool_shortage_log2_up(b_sz * p.z_dim, p_y_exact, cy)
    tot_prob = (
        CTX_UP.power(Decimal(2), lg_w)
        + CTX_UP.power(Decimal(2), lg_ov)
        + CTX_UP.power(Decimal(2), lg_y)
    )
    lg_tot = log2_dec_up(tot_prob)
    return {
        "B": b_sz,
        "u_bits": p.pool_u,
        "Cw": cw,
        "Cov": cov,
        "Cy": cy,
        "S": Q_BITS * (cw + cov) + p.b_y * cy,
        "log2_shortage_w": fmt_up(lg_w, 2),
        "log2_shortage_ov": fmt_up(lg_ov, 2),
        "log2_shortage_y": fmt_up(lg_y, 2),
        "log2_shortage_total": fmt_up(lg_tot, 2),
        "prob_shortage_up": tot_prob,
        "target_3_2_minus_u": fmt_up(log2_frac_up(Fraction(3, 1 << p.pool_u)), 2),
    }


def _load_online_pool_bounds() -> dict[str, dict[str, Decimal]]:
    """Load certified online pool-overflow log2 bounds from repro/expected/pool_bound.json."""
    here = os.path.dirname(os.path.abspath(__file__))
    pb_path = os.path.join(os.path.dirname(here), "repro", "expected", "pool_bound.json")
    with open(pb_path, encoding="utf-8") as fh:
        pb = json.load(fh)["parameter_sets"]
    out: dict[str, dict[str, Decimal]] = {}
    for pname, d in pb.items():
        # Default pool L = 47/49/46: eps_bad + q_att * eps_ov (worst-case good matrix A,
        # or average E_A[eps_ov(A)] = log2_eps_union_L).
        lg_ov_def = Decimal(d["log2_eps_union_L"])
        lg_bad_def = Decimal(d["log2_eps_bad_L1_551"])
        # Conservative pool L_cons = 62/64/61: certified 2^64 total from pool_bound.py.
        lg_q64_cons = Decimal(d["log2_q64_tot_192"])
        lg_ov_cons = Decimal(d["union_192_pool"])
        lg_bad_cons = Decimal(d["union_192_bad"])
        out[pname] = {
            "lg_ov_def": lg_ov_def,
            "lg_bad_def": lg_bad_def,
            "lg_q64_cons": lg_q64_cons,
            "lg_ov_cons": lg_ov_cons,
            "lg_bad_cons": lg_bad_cons,
        }
    return out


def print_batching_report() -> None:
    """Print the full preprocessing batching and multi-level verifier report (3 <= n <= 255)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import cost_model as cm

    def lg(x: Fraction) -> str:
        return fmt_up(log2_frac_up(x), 2)

    log2_q4 = CTX_UP.divide(CTX_UP.ln(Decimal(FIELD_K_SIZE)), LN2_HI)
    print(f"# Sieve Preprocessing Batching & Multi-Level Verifier Report (3 <= n <= {N_MAX_PARTIES})")
    print(f"Field size |K| = q^4 = {FIELD_K_SIZE:,} (> 2^{fmt_dn(log2_q4, 2)})")
    print(f"Implementation party-count limit: n <= {N_MAX_PARTIES} (`SHAMIR_MAX_PARTIES = 255`)\n")

    chosen_bs = (31, 23, 18)

    # 1. Verifier Q_V reduction and L_red = 3 comparison (Section 3.1)
    print("## 1. Verifier Traffic & L_red=2 vs L_red=3 Comparison (B = 31/23/18)")
    for p, b_opt, k_def in zip(PARAM_SETS, chosen_bs, DEFAULT_BLOCK_SIZES):
        p_cm = cm.PARAMS_BY_NAME[p.name]
        r_defk = eval_prep_case(p, p.l_default, "V", "packed", False, k_def, b_opt, verify_reps=2)
        r_256 = eval_prep_case(p, p.l_default, "V", "packed", False, 256, b_opt, verify_reps=2)
        c3_l2 = cm.sieve_preprocessing(p_cm, 3, B=b_opt, kappa=256)["mb_per_party_attempt"]
        c3_l3 = cm.sieve_preprocessing(p_cm, 3, B=b_opt, kappa=64)["mb_per_party_attempt"]
        c127_l2 = cm.sieve_preprocessing(p_cm, 127, B=b_opt, kappa=256)["mb_per_party_attempt"]
        c127_l3 = cm.sieve_preprocessing(p_cm, 127, B=b_opt, kappa=64)["mb_per_party_attempt"]
        print(
            f"- {p.name} (B={b_opt}): Q_V1+Q_V2 drops from {r_defk['qv_total']:,} (k={k_def}, L_red=1) "
            f"to {r_256['qv_total']:,} (k=256, L_red=2); L_red=3 (k=64) saves "
            f"{c3_l2 - c3_l3:.4f} MB/att at n=3 and {c127_l2 - c127_l3:.2f} MB/att "
            f"({100.0 * (c127_l2 - c127_l3) / c127_l2:.1f}%) at n=127."
        )
    print()

    # 2. Current vs Best table across n = 3, 7, 15, 31, 63, 127 (Section 3.2)
    rows_opt = cm.optimize_sieve_preprocessing(
        ns=(3, 7, 15, 31, 63, 127), verify_reps=2, max_verify_levels=2, memory_limit_gb=16.0
    )
    print("## 2. Current vs Best Configuration (n = 3, 7, 15, 31, 63, 127)")
    print("| Set | n | Current (B=K, L_red=1) | Cur MB/att | Cur rnds | Cur eps(n) | Cur RAM | Best (B, k=256, L_red=2) | Best MB/att (d%) | Best rnds | Best eps(n) | Best RAM |")
    print("|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for r in rows_opt:
        c = r["current"]
        b = r["best"]
        print(
            f"| {r['param_set']} | {r['n']} | B={c['B']}, k={c['kappa'][0]} | {c['mb_per_attempt']:.2f} "
            f"| {c['rounds']} | 2^{c['log2_eps_at_n']} | {c['memory_mb']/1e3:.2f} GB "
            f"| B={b['B']}, k={b['kappa'][0]} | {b['mb_per_attempt']:.2f} ({b['pct_change']:+.1f}%) "
            f"| {b['rounds']} ({b['delta_rounds']:+d}) | 2^{b['log2_eps_at_n']} | {b['memory_mb']/1e3:.2f} GB |"
        )
    print()

    # 3. Exact soundness numerators & envelopes across modes and pools (Section 3.3)
    print("## 3. Soundness Numerators and Mode/Pool Envelopes (3 <= n <= 255, kappa = 256)")
    for p, b_opt in zip(PARAM_SETS, chosen_bs):
        rp = eval_prep_case(p, p.l_default, "V", "packed", False, 256, b_opt, verify_reps=2)
        rg = eval_prep_case(p, p.l_default, "V", "G", False, 256, b_opt, verify_reps=2)

        def env_over_w1_b5(l_sl: int, md: str, b_val: int, reps: int = 2) -> tuple[int, int, int, Fraction, Fraction]:
            n1_127 = n1_255 = n2_max = 0
            e127 = e255 = Fraction(0)
            for w1_m in ("packed", "G"):
                for b5_m in (False, True):
                    rv = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_val, verify_reps=reps)
                    n1_127 = max(n1_127, int(rv["num_1_r_127"]))
                    n1_255 = max(n1_255, int(rv["num_1_r_255"]))
                    n2_max = max(n2_max, int(rv["num_2"]))
                    e127 = max(e127, rv["eps_r_127"])
                    e255 = max(e255, rv["eps_r_255"])
            return n1_127, n1_255, n2_max, e127, e255

        n1_127, n1_255, n2_max, ev_def_127, ev_def_255 = env_over_w1_b5(p.l_default, "V", b_opt, 2)
        _, _, _, _, ev_def_255_r3 = env_over_w1_b5(p.l_default, "V", b_opt, 3)
        _, _, _, _, ev_cons_255 = env_over_w1_b5(p.l_cons, "V", b_opt, 2)
        _, _, _, _, em_def_255 = env_over_w1_b5(p.l_default, "M", b_opt, 2)
        _, _, _, _, em_cons_255 = env_over_w1_b5(p.l_cons, "M", b_opt, 2)
        full_env_255 = max(ev_def_255, ev_cons_255, em_def_255, em_cons_255)

        print(f"### {p.name} (B = {b_opt}, L_def = {p.l_default}, L_cons = {p.l_cons})")
        print(
            f"  packed/abort base : M_c={rp['M_c']:,}, A_DN={rp['A_DN']:,}, N_king={rp['M_c']-rp['A_DN']:,}, "
            f"(k1,L1,h1)=({rp['kappa_1']},{rp['L_red_1']},{rp['h_1']}), E_1={rp['E_1']:,}"
        )
        print(
            f"  Mode-V Verifier 2 : M'(packed/G)={rp['M_prime']:,}/{rg['M_prime']:,}, "
            f"M'_ver(packed/G)={rp['M_ver_prime']:,}/{rg['M_ver_prime']:,}, "
            f"h_2(packed/G)={rp['h_2']}/{rg['h_2']}, E_2(packed/G)={rp['E_2']:,}/{rg['E_2']:,}, "
            f"max Num_2={n2_max:,} (<= 2^{lg(Fraction(n2_max))})"
        )
        print(
            f"  Mode-V L_def max  : Num_1(n<=127)={n1_127:,} (<= 2^{lg(Fraction(n1_127))}), "
            f"Num_1(n<=255)={n1_255:,} (<= 2^{lg(Fraction(n1_255))})"
        )
        print(
            f"  eps_prep (r=2)    : Mode-V L_def (n<=127) <= 2^{lg(ev_def_127)}, "
            f"Mode-V L_def (n<=255) <= 2^{lg(ev_def_255)}, "
            f"Mode-V L_cons (n<=255) <= 2^{lg(ev_cons_255)}, "
            f"Mode-M L_def (n<=255) <= 2^{lg(em_def_255)}, "
            f"All modes+pools (n<=255) <= 2^{lg(full_env_255)}"
        )
        print(f"  eps_prep (r=3)    : Mode-V L_def (n<=255) <= 2^{lg(ev_def_255_r3)}")

    print("\n### Alternative All-Mode / Conservative-Pool Batch Sizes (3 <= n <= 255, kappa = 256, r = 2)")
    for label, alt_bs in (("Max all-variant < 2^-133", (21, 15, 12)), ("Conservative all-variant", (16, 12, 9))):
        parts = []
        for p, b_a in zip(PARAM_SETS, alt_bs):
            w_env = Fraction(0)
            for l_sl in (p.l_default, p.l_cons):
                for md in ("V", "M"):
                    for w1_m in ("packed", "G"):
                        for b5_m in (False, True):
                            rv = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_a, verify_reps=2)
                            w_env = max(w_env, rv["eps_r_255"])
            parts.append(f"{p.name} (B={b_a}): <= 2^{lg(w_env)}")
        print(f"- {label}: " + "; ".join(parts))
    print()

    # 4. Shortage and forbidden-node bounds across all encodings/modes (Section 3.4)
    print("## 4. Candidate-Pool Shortage & Forbidden-Node All-Honest Abort Bounds (B = 31/23/18)")
    worst_hon_64 = Decimal(0)
    for p, b_opt in zip(PARAM_SETS, chosen_bs):
        sh = eval_pool_shortage_bounds(p, b_opt)
        rp = eval_prep_case(p, p.l_default, "V", "packed", False, 256, b_opt, verify_reps=2)
        max_fn_rep = 0
        max_fn_prob = Fraction(0)
        max_fn_desc = ""
        for w1_m in ("packed", "G"):
            for b5_m in (False, True):
                rv = eval_prep_case(p, p.l_default, "V", w1_m, b5_m, 256, b_opt, verify_reps=2)
                fn_rep = int(rv["forbidden_nodes_per_rep"])
                if fn_rep > max_fn_rep:
                    max_fn_rep = fn_rep
                    max_fn_prob = rv["forbidden_abort_prob"]
                    max_fn_desc = f"{w1_m}/{'B5' if b5_m else 'abort'} h=({rv['h_1']},{rv['h_2']})"
        fn_dec = CTX_UP.divide(Decimal(max_fn_prob.numerator), Decimal(max_fn_prob.denominator))
        hon_64 = CTX_UP.multiply(Decimal(1 << 64), CTX_UP.add(fn_dec, sh["prob_shortage_up"]))
        worst_hon_64 = max(worst_hon_64, hon_64)
        print(
            f"- {p.name} (B={b_opt}, u={p.pool_u}): C=({sh['Cw']:,}, {sh['Cov']:,}, {sh['Cy']:,}), S={sh['S']:,}; "
            f"log2 Pr[short]=(w:{sh['log2_shortage_w']}, ov:{sh['log2_shortage_ov']}, y:{sh['log2_shortage_y']}, "
            f"total:{sh['log2_shortage_total']} vs 3*2^-u=2^{sh['target_3_2_minus_u']}); "
            f"forbidden nodes/instance: packed/abort={rp['forbidden_nodes_per_rep']} (p_fn<=2^{lg(rp['forbidden_abort_prob'])}), "
            f"worst Mode-V ({max_fn_desc})={max_fn_rep} (p_fn={max_fn_prob.numerator}/q^4 <= 2^{lg(max_fn_prob)})"
        )
    print(f"- Union bound on any honest abort over 2^64 batches (worst Mode-V variant): <= 2^{fmt_up(log2_dec_up(worst_hon_64), 2)}\n")

    # 5. KeyGen/Import eps_key (n<=127 and n<=255) & Lifetime Composition (Section 3.5)
    print("## 5. Key Setup Bounds (n <= 127 and n <= 255) & Lifetime Composition (n <= 255)")
    pb_on = _load_online_pool_bounds()
    q64_dec = Decimal(1 << 64)
    for p, b_opt in zip(PARAM_SETS, chosen_bs):
        ki = eval_keygen_and_import(p, None, N_MAX_PARTIES)
        ek_127 = max(ki["eps_kg_l2_127"], ki["eps_imp_l2_127"])
        ek_255 = max(ki["eps_kg_l2_255"], ki["eps_imp_l2_255"])
        ek_255_r3 = max(ki["eps_kg_l3_255"], ki["eps_imp_l3_255"])

        ev_def_255 = Fraction(0)
        ev_cons_255_r3 = Fraction(0)
        e_all_255 = Fraction(0)
        for l_sl in (p.l_default, p.l_cons):
            for md in ("V", "M"):
                for w1_m in ("packed", "G"):
                    for b5_m in (False, True):
                        rv2 = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_opt, verify_reps=2)
                        e_all_255 = max(e_all_255, rv2["eps_r_255"])
                        if l_sl == p.l_default and md == "V":
                            ev_def_255 = max(ev_def_255, rv2["eps_r_255"])
                        if l_sl == p.l_cons and md == "V":
                            rv3 = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_opt, verify_reps=3)
                            ev_cons_255_r3 = max(ev_cons_255_r3, rv3["eps_r_255"])

        pbo = pb_on[p.name]
        on_def_q64 = CTX_UP.add(
            CTX_UP.power(Decimal(2), pbo["lg_bad_def"]),
            CTX_UP.multiply(q64_dec, CTX_UP.power(Decimal(2), pbo["lg_ov_def"])),
        )
        on_cons_q64 = CTX_UP.power(Decimal(2), pbo["lg_q64_cons"])

        def frac_to_dec_up(f: Fraction) -> Decimal:
            return CTX_UP.divide(Decimal(f.numerator), Decimal(f.denominator))

        prep_q64_vdef = Fraction(1 << 64) * ev_def_255
        prep_q64_all = Fraction(1 << 64) * e_all_255
        tot_abort_def = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_q64_vdef)),
            on_def_q64,
        )
        tot_abort_all = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_q64_all)),
            on_def_q64,
        )
        tot_abort_cons_r3 = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255_r3), frac_to_dec_up(Fraction(1 << 64) * ev_cons_255_r3)),
            on_cons_q64,
        )

        # Robust modes: q_batch <= floor(2^64 / B) so Q_prep = B * q_batch <= 2^64.
        q_batch_rob = (1 << 64) // b_opt
        prep_rob_vdef = Fraction(q_batch_rob) * ev_def_255
        prep_rob_all = Fraction(q_batch_rob) * e_all_255
        tot_rob_def = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_rob_vdef)),
            on_def_q64,
        )
        tot_rob_all = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_rob_all)),
            on_def_q64,
        )
        tot_rob_cons_r3 = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255_r3), frac_to_dec_up(Fraction(q_batch_rob) * ev_cons_255_r3)),
            on_cons_q64,
        )

        # Stage-alignment diagnostic at hypothetical n = q - 1 (why SHAMIR_MAX_PARTIES = 255 is enforced):
        qm1_v_bopt = Fraction(0)
        qm1_v_kfix = Fraction(0)
        for w1_m in ("packed", "G"):
            for b5_m in (False, True):
                rv_q1 = eval_prep_case(p, p.l_default, "V", w1_m, b5_m, 256, b_opt, verify_reps=2)
                n1_q1 = int(rv_q1["num1_at_q_minus_1_r"])
                qm1_v_bopt = max(
                    qm1_v_bopt,
                    Fraction(n1_q1, FIELD_K_SIZE) ** 2 + Fraction(int(rv_q1["num_2"]), FIELD_K_SIZE) ** 2,
                )
                rv_q2 = eval_prep_case(p, p.l_default, "V", w1_m, b5_m, None, p.batch_b, verify_reps=2)
                n1_q2 = int(rv_q2["num1_at_q_minus_1_r"])
                qm1_v_kfix = max(
                    qm1_v_kfix,
                    Fraction(n1_q2, FIELD_K_SIZE) ** 2 + Fraction(int(rv_q2["num_2"]), FIELD_K_SIZE) ** 2,
                )

        print(f"### {p.name} (B = {b_opt})")
        print(
            f"  Key setup (r=2)   : KeyGen n<=127: 2^{lg(ki['eps_kg_l2_127'])}, n<=255: 2^{lg(ki['eps_kg_l2_255'])}; "
            f"Import n<=127: 2^{lg(ki['eps_imp_l2_127'])}, n<=255: 2^{lg(ki['eps_imp_l2_255'])}; "
            f"eps_key(n<=127) <= 2^{lg(ek_127)}, eps_key(n<=255) <= 2^{lg(ek_255)}; eps_key(r=3, n<=255) <= 2^{lg(ek_255_r3)}"
        )
        print(
            f"  Abort (q_batch<=2^64, Q_att<=2^64): 2^64*eps_prep(Mode-V L_def) <= 2^{lg(prep_q64_vdef)} "
            f"(all modes+pools <= 2^{lg(prep_q64_all)}), online(L_def) <= 2^{fmt_up(log2_dec_up(on_def_q64), 2)}, "
            f"total(Mode-V L_def, r=2) <= 2^{fmt_up(log2_dec_up(tot_abort_def), 2)}, "
            f"total(all modes+pools, L_def online, r=2) <= 2^{fmt_up(log2_dec_up(tot_abort_all), 2)}; "
            f"total(Mode-V L_cons, r=3) <= 2^{fmt_up(log2_dec_up(tot_abort_cons_r3), 2)}"
        )
        print(
            f"  Robust (q_batch<=floor(2^64/{b_opt}), Q_prep<=2^64): "
            f"floor(2^64/{b_opt})*eps_prep(Mode-V L_def) <= 2^{lg(prep_rob_vdef)} "
            f"(all modes+pools <= 2^{lg(prep_rob_all)}), "
            f"online(L_def) <= 2^{fmt_up(log2_dec_up(on_def_q64), 2)}, "
            f"total(Mode-V L_def, r=2) <= 2^{fmt_up(log2_dec_up(tot_rob_def), 2)}, "
            f"total(all modes+pools, L_def online, r=2) <= 2^{fmt_up(log2_dec_up(tot_rob_all), 2)}; "
            f"total(Mode-V L_cons, r=3) <= 2^{fmt_up(log2_dec_up(tot_rob_cons_r3), 2)}"
        )
        print(
            f"  Diagnostic at hypothetical n=q-1 (aligned): B={b_opt} -> 2^{lg(qm1_v_bopt)}; "
            f"default B={p.batch_b} -> 2^{lg(qm1_v_kfix)}"
        )


def build_optimized_batching_summary(n_max: int = N_MAX_PARTIES) -> dict[str, object]:
    """Compute the structured JSON summary for B = (31, 23, 18), kappa = 256, L_red = 2."""

    def lg(x: Fraction) -> str:
        return fmt_up(log2_frac_up(x), 2)

    def frac_to_dec_up(f: Fraction) -> Decimal:
        return CTX_UP.divide(Decimal(f.numerator), Decimal(f.denominator))

    chosen_bs = (31, 23, 18)
    pb_on = _load_online_pool_bounds()
    q64_dec = Decimal(1 << 64)

    param_entries: dict[str, dict[str, object]] = {}
    worst_vdef_127 = Fraction(0)
    worst_vdef_255 = Fraction(0)
    worst_all_255 = Fraction(0)
    worst_vdef_r3_255 = Fraction(0)
    worst_hon_64 = Decimal(0)

    for p, b_opt in zip(PARAM_SETS, chosen_bs):
        ki = eval_keygen_and_import(p, None, n_max)
        ek_255 = max(ki["eps_kg_l2_255"], ki["eps_imp_l2_255"])
        ek_255_r3 = max(ki["eps_kg_l3_255"], ki["eps_imp_l3_255"])
        assert isinstance(ek_255, Fraction) and isinstance(ek_255_r3, Fraction)

        rp = eval_prep_case(p, p.l_default, "V", "packed", False, 256, b_opt, verify_reps=2, n_max=n_max)
        n1_127 = n1_255 = n2_max = 0
        ev_def_127 = ev_def_255 = ev_cons_255 = em_def_255 = e_all_255 = Fraction(0)
        ev_def_255_r3 = ev_cons_255_r3 = Fraction(0)
        max_fn_rep = 0
        max_fn_prob = Fraction(0)

        for l_sl in (p.l_default, p.l_cons):
            for md in ("V", "M"):
                for w1_m in ("packed", "G"):
                    for b5_m in (False, True):
                        rv2 = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_opt, verify_reps=2, n_max=n_max)
                        e255 = rv2["eps_r_255"]
                        e127 = rv2["eps_r_127"]
                        assert isinstance(e255, Fraction) and isinstance(e127, Fraction)
                        e_all_255 = max(e_all_255, e255)
                        if l_sl == p.l_default and md == "V":
                            ev_def_127 = max(ev_def_127, e127)
                            ev_def_255 = max(ev_def_255, e255)
                            n1_127 = max(n1_127, int(rv2["num_1_r_127"]))
                            n1_255 = max(n1_255, int(rv2["num_1_r_255"]))
                            n2_max = max(n2_max, int(rv2["num_2"]))
                            fn_rep = int(rv2["forbidden_nodes_per_rep"])
                            if fn_rep > max_fn_rep:
                                max_fn_rep = fn_rep
                                fn_p = rv2["forbidden_abort_prob"]
                                assert isinstance(fn_p, Fraction)
                                max_fn_prob = fn_p
                            rv3_d = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_opt, verify_reps=3, n_max=n_max)
                            er3_d = rv3_d["eps_r_255"]
                            assert isinstance(er3_d, Fraction)
                            ev_def_255_r3 = max(ev_def_255_r3, er3_d)
                        elif l_sl == p.l_cons and md == "V":
                            ev_cons_255 = max(ev_cons_255, e255)
                            rv3_c = eval_prep_case(p, l_sl, md, w1_m, b5_m, 256, b_opt, verify_reps=3, n_max=n_max)
                            er3_c = rv3_c["eps_r_255"]
                            assert isinstance(er3_c, Fraction)
                            ev_cons_255_r3 = max(ev_cons_255_r3, er3_c)
                        elif l_sl == p.l_default and md == "M":
                            em_def_255 = max(em_def_255, e255)

        worst_vdef_127 = max(worst_vdef_127, ev_def_127)
        worst_vdef_255 = max(worst_vdef_255, ev_def_255)
        worst_all_255 = max(worst_all_255, e_all_255)
        worst_vdef_r3_255 = max(worst_vdef_r3_255, ev_def_255_r3)

        sh = eval_pool_shortage_bounds(p, b_opt)
        hon_64 = CTX_UP.multiply(q64_dec, CTX_UP.add(frac_to_dec_up(max_fn_prob), sh["prob_shortage_up"]))
        worst_hon_64 = max(worst_hon_64, hon_64)

        pbo = pb_on[p.name]
        on_def_q64 = CTX_UP.add(
            CTX_UP.power(Decimal(2), pbo["lg_bad_def"]),
            CTX_UP.multiply(q64_dec, CTX_UP.power(Decimal(2), pbo["lg_ov_def"])),
        )
        on_cons_q64 = CTX_UP.power(Decimal(2), pbo["lg_q64_cons"])

        prep_q64_vdef = Fraction(1 << 64) * ev_def_255
        prep_q64_all = Fraction(1 << 64) * e_all_255
        tot_abort_def = CTX_UP.add(CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_q64_vdef)), on_def_q64)
        tot_abort_all = CTX_UP.add(CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_q64_all)), on_def_q64)
        tot_abort_cons_r3 = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255_r3), frac_to_dec_up(Fraction(1 << 64) * ev_cons_255_r3)),
            on_cons_q64,
        )

        q_batch_rob = (1 << 64) // b_opt
        prep_rob_vdef = Fraction(q_batch_rob) * ev_def_255
        prep_rob_all = Fraction(q_batch_rob) * e_all_255
        tot_rob_def = CTX_UP.add(CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_rob_vdef)), on_def_q64)
        tot_rob_all = CTX_UP.add(CTX_UP.add(frac_to_dec_up(ek_255), frac_to_dec_up(prep_rob_all)), on_def_q64)
        tot_rob_cons_r3 = CTX_UP.add(
            CTX_UP.add(frac_to_dec_up(ek_255_r3), frac_to_dec_up(Fraction(q_batch_rob) * ev_cons_255_r3)),
            on_cons_q64,
        )

        fn_pa = rp["forbidden_abort_prob"]
        assert isinstance(fn_pa, Fraction)
        param_entries[p.name] = {
            "B": b_opt,
            "kappa": [int(rp["kappa_1"]), int(rp["kappa_2"])],
            "L_red": [int(rp["L_red_1"]), int(rp["L_red_2"])],
            "max_num_1_mode_v_ldef_n127": n1_127,
            "max_num_1_mode_v_ldef_n255": n1_255,
            "max_num_2_mode_v_ldef": n2_max,
            "log2_eps_mode_v_ldef_l2_n127": lg(ev_def_127),
            "log2_eps_mode_v_ldef_l2_n255": lg(ev_def_255),
            "log2_eps_mode_v_lcons_l2_n255": lg(ev_cons_255),
            "log2_eps_mode_m_ldef_l2_n255": lg(em_def_255),
            "log2_eps_all_modes_pools_l2_n255": lg(e_all_255),
            "log2_eps_mode_v_ldef_l3_n255": lg(ev_def_255_r3),
            "log2_shortage_total": sh["log2_shortage_total"],
            "forbidden_nodes_packed_abort": int(rp["forbidden_nodes_per_rep"]),
            "forbidden_nodes_worst_mode_v": max_fn_rep,
            "log2_forbidden_abort_packed_abort_l2": lg(fn_pa),
            "log2_forbidden_abort_worst_l2": lg(max_fn_prob),
            "log2_abort_2p64_eps_mode_v_ldef_l2": lg(prep_q64_vdef),
            "log2_abort_2p64_eps_all_l2": lg(prep_q64_all),
            "log2_abort_total_mode_v_ldef_l2": fmt_up(log2_dec_up(tot_abort_def), 2),
            "log2_abort_total_all_l2": fmt_up(log2_dec_up(tot_abort_all), 2),
            "log2_abort_total_lcons_l3": fmt_up(log2_dec_up(tot_abort_cons_r3), 2),
            "log2_robust_qbatch_eps_mode_v_ldef_l2": lg(prep_rob_vdef),
            "log2_robust_qbatch_eps_all_l2": lg(prep_rob_all),
            "log2_robust_total_mode_v_ldef_l2": fmt_up(log2_dec_up(tot_rob_def), 2),
            "log2_robust_total_all_l2": fmt_up(log2_dec_up(tot_rob_all), 2),
            "log2_robust_total_lcons_l3": fmt_up(log2_dec_up(tot_rob_cons_r3), 2),
        }

    return {
        "batch_sizes": list(chosen_bs),
        "block_size": 256,
        "verify_levels": [2, 2],
        "worst_case": {
            "log2_eps_mode_v_ldef_l2_n127": lg(worst_vdef_127),
            "log2_eps_mode_v_ldef_l2_n255": lg(worst_vdef_255),
            "log2_eps_all_modes_pools_l2_n255": lg(worst_all_255),
            "log2_eps_mode_v_ldef_l3_n255": lg(worst_vdef_r3_255),
            "log2_honest_abort_2p64": fmt_up(log2_dec_up(worst_hon_64), 2),
        },
        "parameter_sets": param_entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact stage-aligned soundness bounds for distributed preprocessing and key protocols (3 <= n <= 255)."
    )
    parser.add_argument(
        "--block-sizes",
        default="2048,4096,4096",
        help="Verifier block sizes for ML-DSA-44,-65,-87 (`<k44>,<k65>,<k87>`, `<k>`, `<k1:k2>`, "
        "or `auto`; default: 2048,4096,4096).",
    )
    parser.add_argument(
        "--batch-sizes",
        default=None,
        help="Optional preprocessing batch sizes B (`<B>` or `<B44>,<B65>,<B87>`; default: 9,11,8).",
    )
    parser.add_argument(
        "--verify-levels",
        type=int,
        default=None,
        help="Target max reduction stages L_red when block size is `auto`.",
    )
    parser.add_argument(
        "--verify-reps",
        type=int,
        default=2,
        help="Parallel F_{q^4} verification instances r (default: 2).",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=N_MAX_PARTIES,
        help=f"Maximum party count n evaluated (default: {N_MAX_PARTIES}, `SHAMIR_MAX_PARTIES`).",
    )
    parser.add_argument(
        "--mode-v-detail",
        action="store_true",
        help="Also print detailed Mode-V (default L) per-n soundness, shortage, and forbidden-node bounds.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the complete set of tables and certified bounds for B=31/23/18, kappa=256 (3 <= n <= 255).",
    )
    parser.add_argument(
        "--keygen-use-prep-blocks",
        action="store_true",
        help="Also apply --block-sizes to KeyGen and Import instead of auto power-of-two sizing.",
    )
    parser.add_argument("--json", help="Write the computed bounds to this JSON file.")
    parser.add_argument("--check", help="Compare the computed bounds with this expected JSON file; exit 1 on mismatch.")
    args = parser.parse_args()

    if args.report:
        print_batching_report()
        if args.check:
            opt_actual = json.loads(json.dumps(build_optimized_batching_summary(args.max_n)))
            with open(args.check, encoding="utf-8") as fh:
                expected = json.load(fh)
            if expected.get("optimized_batching") != opt_actual:
                print("prep_soundness: optimized_batching bounds differ from", args.check)
                raise SystemExit(1)
            print("prep_soundness: optimized_batching bounds match", args.check)
        return

    block_sizes = parse_block_sizes(args.block_sizes)
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    eff_block_sizes: list[BlockSpec] = list(block_sizes)
    if args.verify_levels is not None and args.block_sizes == "2048,4096,4096":
        eff_block_sizes = [None, None, None]

    def lg(x: Fraction) -> str:
        return fmt_up(log2_frac_up(x), 2)

    report: dict[str, object] = {
        "field_size": FIELD_K_SIZE,
        "n_max_parties": args.max_n,
        "block_sizes": args.block_sizes,
    }

    log2_q4 = CTX_UP.divide(CTX_UP.ln(Decimal(FIELD_K_SIZE)), LN2_HI)
    print(f"Field size |K| = q^4 = {FIELD_K_SIZE:,} (> 2^{fmt_dn(log2_q4, 2)})")
    print(f"Party-count range: 3 <= n <= {args.max_n} (stage-aligned gate counts)")
    print(f"Preprocessing block-size setting: {args.block_sizes}")
    print()

    worst_num1_127 = 0
    worst_num1_255 = 0
    worst_num2 = 0
    worst_eps1_127 = Fraction(0)
    worst_eps1_255 = Fraction(0)
    worst_eps2_127 = Fraction(0)
    worst_eps2_255 = Fraction(0)

    print("=== Presignature Preprocessing Soundness (Standard & Conservative Pools) ===")
    header = (
        f"{'Set':9s} {'L':>2s} {'Md':>2s} {'w1':>6s} {'B5':>2s} | "
        f"{'M_c':>9s} {'k1':>4s} {'k2':>4s} {'log2(N1)':>8s} {'log2(N2)':>8s} | "
        f"{'l=1 (<=127)':>11s} {'l=2 (<=127)':>11s} {f'l=2 (<={args.max_n})':>11s}"
    )
    print(header)
    print("-" * len(header))

    for p, k_ov, b_ov in zip(PARAM_SETS, eff_block_sizes, batch_sizes):
        for l_slots in (p.l_default, p.l_cons):
            for comp_mode in ("V", "M"):
                for w1_mode in ("packed", "G"):
                    for b5_mode in (False, True):
                        res = eval_prep_case(
                            p,
                            l_slots,
                            comp_mode,
                            w1_mode,
                            b5_mode,
                            k_ov,
                            batch_b_override=b_ov,
                            verify_levels=args.verify_levels,
                            verify_reps=args.verify_reps,
                            n_max=args.max_n,
                        )
                        n1_127 = int(res["num_1_127"])
                        n1_255 = int(res["num_1_255"])
                        n2 = int(res["num_2"])
                        e1_127 = res["eps_1_127"]
                        e1_255 = res["eps_1_255"]
                        e2_127 = res["eps_2_127"]
                        e2_255 = res["eps_2_255"]
                        assert isinstance(e1_127, Fraction) and isinstance(e1_255, Fraction)
                        assert isinstance(e2_127, Fraction) and isinstance(e2_255, Fraction)

                        worst_num1_127 = max(worst_num1_127, n1_127)
                        worst_num1_255 = max(worst_num1_255, n1_255)
                        worst_num2 = max(worst_num2, n2)
                        worst_eps1_127 = max(worst_eps1_127, e1_127)
                        worst_eps1_255 = max(worst_eps1_255, e1_255)
                        worst_eps2_127 = max(worst_eps2_127, e2_127)
                        worst_eps2_255 = max(worst_eps2_255, e2_255)

                        if w1_mode == "packed" and not b5_mode:
                            n2_str = (
                                fmt_up(log2_frac_up(Fraction(n2)), 2)
                                if n2 > 0
                                else "--"
                            )
                            print(
                                f"{p.name:9s} {l_slots:2d} {comp_mode:>2s} {w1_mode:>6s} {int(b5_mode):2d} | "
                                f"{int(res['M_c']):9,d} {int(res['kappa_1']):4d} {int(res['kappa_2']):4d} "
                                f"{fmt_up(log2_frac_up(Fraction(n1_127)), 2):>8s} {n2_str:>8s} | "
                                f"{fmt_up(log2_frac_up(e1_127), 2):>11s} "
                                f"{fmt_up(log2_frac_up(e2_127), 2):>11s} "
                                f"{fmt_up(log2_frac_up(e2_255), 2):>11s}"
                            )

    print(f"\n=== Worst-Case Envelopes Across All Sets, Modes, Encodings, and Pools (3 <= n <= {args.max_n}) ===")
    print(f"Max first numerator (n <= 127)           : {worst_num1_127:,} <= 2^{fmt_up(log2_frac_up(Fraction(worst_num1_127)), 2)}")
    print(f"Max first numerator (n <= {args.max_n:3d})           : {worst_num1_255:,} <= 2^{fmt_up(log2_frac_up(Fraction(worst_num1_255)), 2)}")
    print(f"Max Mode-V second numerator              : {worst_num2:,} <= 2^{fmt_up(log2_frac_up(Fraction(worst_num2)), 2)}")
    print(f"Worst-case eps_prep at l_ver = 1 (n<=127): <= 2^{fmt_up(log2_frac_up(worst_eps1_127), 2)}")
    print(f"Worst-case eps_prep at l_ver = 1 (n<={args.max_n:3d}): <= 2^{fmt_up(log2_frac_up(worst_eps1_255), 2)}")
    print(f"Worst-case eps_prep at l_ver = 2 (n<=127): <= 2^{fmt_up(log2_frac_up(worst_eps2_127), 2)}")
    print(f"Worst-case eps_prep at l_ver = 2 (n<={args.max_n:3d}): <= 2^{fmt_up(log2_frac_up(worst_eps2_255), 2)}")

    if args.mode_v_detail:
        print(f"\n=== Mode-V Detailed Breakdown (default L, l_ver = {args.verify_reps}, 3 <= n <= {args.max_n}) ===")
        for p, k_ov, b_ov in zip(PARAM_SETS, eff_block_sizes, batch_sizes):
            worst_n255 = Fraction(0)
            per_n_worst: dict[int, Fraction] = {n: Fraction(0) for n in (3, 7, 15, 31, 63, 127) if n <= args.max_n}
            base_res: dict[str, object] | None = None
            max_forb = Fraction(0)
            for w1_m in ("packed", "G"):
                for b5_m in (False, True):
                    rv = eval_prep_case(
                        p,
                        p.l_default,
                        "V",
                        w1_m,
                        b5_m,
                        k_ov,
                        batch_b_override=b_ov,
                        verify_levels=args.verify_levels,
                        verify_reps=args.verify_reps,
                        n_max=args.max_n,
                    )
                    if w1_m == "packed" and not b5_m:
                        base_res = rv
                    er255 = rv["eps_r_255"]
                    forb_v = rv["forbidden_abort_prob"]
                    assert isinstance(er255, Fraction) and isinstance(forb_v, Fraction)
                    worst_n255 = max(worst_n255, er255)
                    max_forb = max(max_forb, forb_v)
                    pn_map = rv["per_n_eps_r"]
                    assert isinstance(pn_map, dict)
                    for n_k, ev_k in pn_map.items():
                        per_n_worst[n_k] = max(per_n_worst[n_k], ev_k)
            assert base_res is not None
            sh = eval_pool_shortage_bounds(p, b_ov)
            forb_base = base_res["forbidden_abort_prob"]
            assert isinstance(forb_base, Fraction)
            comp64 = Fraction(1 << 64) * worst_n255
            n_strs = ", ".join(f"n={n_k}:2^{lg(per_n_worst[n_k])}" for n_k in sorted(per_n_worst))
            print(
                f"{p.name} (B={base_res['B']}, L={p.l_default}, k=({base_res['kappa_1']},{base_res['kappa_2']}), "
                f"L_red=({base_res['L_red_1']},{base_res['L_red_2']}), h=({base_res['h_1']},{base_res['h_2']})):"
            )
            print(f"  per-n eps_prep : {n_strs}")
            print(
                f"  envelope       : n<={args.max_n} <= 2^{lg(worst_n255)}, "
                f"2^64*eps(n<={args.max_n}) <= 2^{lg(comp64)}"
            )
            print(
                f"  shortage & forb: C=({sh['Cw']},{sh['Cov']},{sh['Cy']}), "
                f"Pr[shortage] <= 2^{sh['log2_shortage_total']} (target 2^{sh['target_3_2_minus_u']}), "
                f"Pr[forb_abort] <= 2^{lg(forb_base)} (packed/abort), <= 2^{lg(max_forb)} (all Mode-V)"
            )

    report["worst_case"] = {
        "max_num_1_n127": worst_num1_127,
        "max_num_1_n255": worst_num1_255,
        "max_num_2": worst_num2,
        "log2_eps_prep_l1_n127": lg(worst_eps1_127),
        "log2_eps_prep_l1_n255": lg(worst_eps1_255),
        "log2_eps_prep_l2_n127": lg(worst_eps2_127),
        "log2_eps_prep_l2_n255": lg(worst_eps2_255),
    }
    keygen_import: dict[str, dict[str, object]] = {}
    report["keygen_import"] = keygen_import

    print(f"\n=== Dealer-Free Key Generation and Exact Key Import Soundness (3 <= n <= {args.max_n}) ===")
    for p, k_ov in zip(PARAM_SETS, block_sizes):
        kg_k = (k_ov[0] if isinstance(k_ov, tuple) else k_ov) if args.keygen_use_prep_blocks else None
        ki = eval_keygen_and_import(p, kg_k, args.max_n)
        ek1 = ki["eps_kg_l1_127"]
        ek1_255 = ki["eps_kg_l1_255"]
        ek2 = ki["eps_kg_l2_127"]
        ek2_255 = ki["eps_kg_l2_255"]
        ei1 = ki["eps_imp_l1_127"]
        ei1_255 = ki["eps_imp_l1_255"]
        ei2 = ki["eps_imp_l2_127"]
        ei2_255 = ki["eps_imp_l2_255"]
        assert isinstance(ek1, Fraction) and isinstance(ek1_255, Fraction)
        assert isinstance(ek2, Fraction) and isinstance(ek2_255, Fraction)
        assert isinstance(ei1, Fraction) and isinstance(ei1_255, Fraction)
        assert isinstance(ei2, Fraction) and isinstance(ei2_255, Fraction)
        print(
            f"{p.name} (k_kg={ki['kappa_kg']}, k_imp={ki['kappa_imp']}): "
            f"KeyGen l=1 (<=255) <= 2^{lg(ek1_255)}, "
            f"l=2 (n<=127) <= 2^{lg(ek2)}, (n<={args.max_n}) <= 2^{lg(ek2_255)}; "
            f"Import l=1 (<=255) <= 2^{lg(ei1_255)}, "
            f"l=2 (n<=127) <= 2^{lg(ei2)}, (n<={args.max_n}) <= 2^{lg(ei2_255)}"
        )
        keygen_import[p.name] = {
            "log2_eps_kg_l1": lg(ek1),
            "log2_eps_kg_l1_n255": lg(ek1_255),
            "log2_eps_kg_l2": lg(ek2),
            "log2_eps_kg_l2_n255": lg(ek2_255),
            "log2_eps_imp_l1": lg(ei1),
            "log2_eps_imp_l1_n255": lg(ei1_255),
            "log2_eps_imp_l2": lg(ei2),
            "log2_eps_imp_l2_n255": lg(ei2_255),
        }

    report["optimized_batching"] = build_optimized_batching_summary(args.max_n)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")
    if args.check:
        with open(args.check, encoding="utf-8") as fh:
            expected = json.load(fh)
        actual = json.loads(json.dumps(report))
        if actual != expected:
            print("prep_soundness: computed bounds differ from", args.check)
            raise SystemExit(1)
        print("prep_soundness: bounds match", args.check)


if __name__ == "__main__":
    main()
