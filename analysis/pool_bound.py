#!/usr/bin/env python3
"""Directed-rounding and exact-rational verification of pool-size bounds.

Computes certified upper bounds for threshold ML-DSA rejection-locality pools
across ML-DSA-44, ML-DSA-65, and ML-DSA-87 over Z_q (q = 8,380,417, N = 256):
1. Threshold weights W_min^{(M, b_four)}(d_id) and sparse-parity counts
   N_M(d_id) in exact Python arbitrary-precision integer arithmetic.
2. Capped Dirichlet moments M_dir(p) for p in {1/2, 3/4, 3/2, 2, 3, 4, 6, 8,
   12, 16, 24} at cap c_cap = 12 and bad-matrix probabilities
   eps_bad(M, b_four) in 70-digit Decimal arithmetic with explicit directed
   rounding (ROUND_CEILING / ROUND_FLOOR) and algebraic square-root chains.
3. Binomial moments E_{binom,j}, Fourier error weights W_{err,j}, union bounds
   eps_union(L), even-order Bonferroni bounds eps_bonf(L, nu), and multi-attempt
   statistical bounds in exact fractions.Fraction arithmetic, rounded upward
   to base-2 logarithms only at final display.

Standard library only (Python 3).
"""

from __future__ import annotations

import argparse
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from functools import lru_cache
import json
import math
import os
import sys

CTX_UP = Context(prec=70, rounding=ROUND_CEILING)
CTX_DN = Context(prec=70, rounding=ROUND_FLOOR)

Q = 8_380_417
N = 256

PI_LO = Decimal("3.14159265358979323846264338327950288419716939937510")
PI_HI = Decimal("3.14159265358979323846264338327950288419716939937511")
LN2_LO = Decimal("0.69314718055994530941723212145817656807550013436025")
LN2_HI = Decimal("0.69314718055994530941723212145817656807550013436026")

FACT = [1]
for _idx in range(1, 30):
    FACT.append(FACT[-1] * _idx)


def clog2_int(x: int) -> int:
    """Exact integer ceil(log2(x)) for any integer x >= 1."""
    if not isinstance(x, int) or x < 1:
        raise ValueError("clog2_int expects an integer >= 1")
    return (x - 1).bit_length()


def dec_pow_int_up(x: Decimal, m: int) -> Decimal:
    """Directed upward-rounded x^m for x >= 0 and integer m >= 0."""
    res = Decimal(1)
    base = x
    exp = m
    while exp > 0:
        if exp & 1:
            res = CTX_UP.multiply(res, base)
        exp >>= 1
        if exp > 0:
            base = CTX_UP.multiply(base, base)
    return res


def dec_pow_int_dn(x: Decimal, m: int) -> Decimal:
    """Directed downward-rounded x^m for x >= 0 and integer m >= 0."""
    res = Decimal(1)
    base = x
    exp = m
    while exp > 0:
        if exp & 1:
            res = CTX_DN.multiply(res, base)
        exp >>= 1
        if exp > 0:
            base = CTX_DN.multiply(base, base)
    return res


def dec_pow_rat_up(x: Decimal, p_num: int, p_den: int) -> Decimal:
    """Directed upward-rounded x^(p_num / p_den) for x >= 0 and p_den in {1, 2, 4}."""
    y = dec_pow_int_up(x, p_num)
    if p_den == 1:
        return y
    if p_den == 2:
        return CTX_UP.sqrt(y)
    if p_den == 4:
        return CTX_UP.sqrt(CTX_UP.sqrt(y))
    raise ValueError(f"Unsupported denominator {p_den}")


def dec_pow_rat_dn(x: Decimal, p_num: int, p_den: int) -> Decimal:
    """Directed downward-rounded x^(p_num / p_den) for x >= 0 and p_den in {1, 2, 4}."""
    y = dec_pow_int_dn(x, p_num)
    if p_den == 1:
        return y
    if p_den == 2:
        return CTX_DN.sqrt(y)
    if p_den == 4:
        return CTX_DN.sqrt(CTX_DN.sqrt(y))
    raise ValueError(f"Unsupported denominator {p_den}")


@lru_cache(maxsize=None)
def sqrt2_chain_up(steps: int) -> tuple[Decimal, ...]:
    """Precompute directed upward-rounded 2^(1 / 2^j) for j = 1..steps."""
    roots = []
    cur = Decimal(2)
    for _ in range(steps):
        cur = CTX_UP.sqrt(cur)
        roots.append(cur)
    return tuple(roots)


def dec_pow2_dyadic_up(num: int, den_pow2: int) -> Decimal:
    """Directed upward-rounded 2^(num / den_pow2) where num >= 0 and den_pow2 = 2^k."""
    if den_pow2 <= 0 or (den_pow2 & (den_pow2 - 1)) != 0:
        raise ValueError("den_pow2 must be a positive power of two")
    k_steps = den_pow2.bit_length() - 1
    q_int, rem = divmod(num, den_pow2)
    res = dec_pow_int_up(Decimal(2), q_int)
    roots = sqrt2_chain_up(k_steps)
    for idx, root in enumerate(roots):
        bit = den_pow2 >> (idx + 1)
        if rem & bit:
            res = CTX_UP.multiply(res, root)
    return res


def log2_dec_up(x: Decimal) -> Decimal:
    """Upward-rounded upper bound on log2(x) for x > 0."""
    if x <= 0:
        raise ValueError("log2_dec_up expects x > 0")
    ln_hi = CTX_UP.add(CTX_UP.ln(x), Decimal("1e-65"))
    if ln_hi >= 0:
        return CTX_UP.divide(ln_hi, LN2_LO)
    return CTX_UP.divide(ln_hi, LN2_HI)


def log2_frac_up(val: Fraction) -> Decimal:
    """Upward-rounded upper bound on log2(val) for positive Fraction val."""
    if val <= 0:
        raise ValueError("log2_frac_up expects val > 0")
    shift = val.denominator.bit_length() - val.numerator.bit_length()
    if shift >= 0:
        num_s = val.numerator << shift
        den_s = val.denominator
    else:
        num_s = val.numerator
        den_s = val.denominator << (-shift)
    ratio_hi = CTX_UP.divide(Decimal(num_s), Decimal(den_s))
    return CTX_UP.subtract(log2_dec_up(ratio_hi), Decimal(shift))


def fmt_up(val: Decimal, places: int = 4) -> str:
    """Format Decimal val rounded strictly upward (toward +infinity)."""
    quant = Decimal(10) ** (-places)
    return str(val.quantize(quant, rounding=ROUND_CEILING))


def sin_halfpi_upper(z_hi: Decimal) -> Decimal:
    """Upper bound on sin(z) for z in [0, z_hi] subset [0, pi/2] via Taylor degree 17."""
    acc = Decimal(0)
    for j in range(9):
        deg = 2 * j + 1
        if j % 2 == 0:
            term = CTX_UP.divide(dec_pow_int_up(z_hi, deg), Decimal(FACT[deg]))
            acc = CTX_UP.add(acc, term)
        else:
            term = CTX_DN.divide(dec_pow_int_dn(z_hi, deg), Decimal(FACT[deg]))
            acc = CTX_UP.subtract(acc, term)
    return min(Decimal(1), max(Decimal(0), acc))


def sin_halfpi_lower(z_lo: Decimal) -> Decimal:
    """Lower bound on sin(z) for z >= z_lo in [0, pi/2] via Taylor degree 19."""
    acc = Decimal(0)
    for j in range(10):
        deg = 2 * j + 1
        if j % 2 == 0:
            term = CTX_DN.divide(dec_pow_int_dn(z_lo, deg), Decimal(FACT[deg]))
            acc = CTX_DN.add(acc, term)
        else:
            term = CTX_UP.divide(dec_pow_int_up(z_lo, deg), Decimal(FACT[deg]))
            acc = CTX_DN.subtract(acc, term)
    return max(Decimal(0), acc)


def f_ly_upper_at_u(l_y: int, u_int: int) -> Decimal:
    """Directed-rounding upper bound on f_{L_Y}(u_int) for 1 <= u_int <= (q-1)//2."""
    rem = (l_y * u_int) % Q
    if rem > Q // 2:
        rem = Q - rem
    if rem == 0:
        return Decimal(0)
    q_dec = Decimal(Q)
    num_arg_hi = CTX_UP.divide(CTX_UP.multiply(Decimal(rem), PI_HI), q_dec)
    den_arg_lo = CTX_DN.divide(CTX_DN.multiply(Decimal(u_int), PI_LO), q_dec)
    num_hi = sin_halfpi_upper(num_arg_hi)
    den_lo = sin_halfpi_lower(den_arg_lo)
    return min(Decimal(1), CTX_UP.divide(num_hi, CTX_DN.multiply(Decimal(l_y), den_lo)))


def moment_dir_upper(
    l_y: int, c_cap: int, p_num: int, p_den: int, u_cut: int = 2048
) -> Decimal:
    """Directed-rounding upper bound on M_dir(p) for p = p_num / p_den != 1.

    Sums 1 <= u <= u_cut directly via Taylor enclosures of sin(pi |L_Y u|_q / q)
    and sin(pi u / q), bounds u_cut < u <= U_cap via the monotone envelope
    K_0 / u = q / (2 * L_Y * u) integrated over [u_cut, U_cap] where
    U_cap = min((q - 1) // 2, floor(K_0 * 2^{c_cap})), and adds 2^{-p * c_cap}
    per remaining point u_cap < u <= (q - 1) // 2, doubled by symmetry plus
    f(0) = 1.
    """
    if p_num == p_den:
        raise ValueError("moment_dir_upper requires p != 1")
    floor_val = CTX_UP.divide(Decimal(1), Decimal(1 << c_cap))
    floor_p = dec_pow_rat_up(floor_val, p_num, p_den)

    sum_pos = Decimal(0)
    q_dec = Decimal(Q)
    for u_int in range(1, u_cut + 1):
        val = max(f_ly_upper_at_u(l_y, u_int), floor_val)
        sum_pos = CTX_UP.add(sum_pos, dec_pow_rat_up(val, p_num, p_den))

    u_max = (Q - 1) // 2
    u_cap = min(u_max, (Q * (1 << c_cap)) // (2 * l_y))
    k0_hi = CTX_UP.divide(q_dec, Decimal(2 * l_y))

    if u_cap > u_cut:
        k0_p_hi = dec_pow_rat_up(k0_hi, p_num, p_den)
        if p_num < p_den:
            diff_num = p_den - p_num
            u_term = dec_pow_rat_up(Decimal(u_cap), diff_num, p_den)
            m_term = dec_pow_rat_dn(Decimal(u_cut), diff_num, p_den)
            num_int = CTX_UP.multiply(Decimal(p_den), CTX_UP.subtract(u_term, m_term))
            int_hi = CTX_UP.divide(num_int, Decimal(diff_num))
        else:
            diff_num = p_num - p_den
            m_pow_lo = dec_pow_rat_dn(Decimal(u_cut), diff_num, p_den)
            u_pow_hi = dec_pow_rat_up(Decimal(u_cap), diff_num, p_den)
            inv_m_hi = CTX_UP.divide(Decimal(1), m_pow_lo)
            inv_u_lo = CTX_DN.divide(Decimal(1), u_pow_hi)
            num_int = CTX_UP.multiply(Decimal(p_den), CTX_UP.subtract(inv_m_hi, inv_u_lo))
            int_hi = CTX_UP.divide(num_int, Decimal(diff_num))
        sum_pos = CTX_UP.add(sum_pos, CTX_UP.multiply(k0_p_hi, int_hi))
        rem_count = u_max - u_cap
    else:
        rem_count = u_max - u_cut

    if rem_count > 0:
        sum_pos = CTX_UP.add(sum_pos, CTX_UP.multiply(Decimal(rem_count), floor_p))

    total_num = CTX_UP.add(Decimal(1), CTX_UP.multiply(Decimal(2), sum_pos))
    return CTX_UP.divide(total_num, q_dec)


@lru_cache(maxsize=None)
def compute_w_min_exact(m_max: int, d_id: int, c_cap: int, b_four: int) -> int:
    """Exact integer threshold W_min^{(M, b_four)}(d_id)."""
    e_exp = 2 * b_four + 6
    comb_nr = math.comb(N, d_id)
    w_req = 0
    has_valid = False
    for b in range(1, m_max + 1):
        dim_sp = (b * d_id) // N
        if dim_sp == 0:
            continue
        has_valid = True
        n_freq = min(Q ** b, comb_nr * (Q ** dim_sp))
        cand = (clog2_int(n_freq) + e_exp + 1) // 2 + (m_max - b) * c_cap
        if cand > w_req:
            w_req = cand
    if not has_valid:
        raise ValueError("compute_w_min_exact called on empty rank")
    for b in range(1, m_max + 1):
        dim_sp = (b * d_id) // N
        if dim_sp >= 1:
            n_freq = min(Q ** b, comb_nr * (Q ** dim_sp))
            shift = 2 * (w_req - (m_max - b) * c_cap) - e_exp
            assert shift >= 0 and (1 << shift) >= n_freq
    return w_req


@lru_cache(maxsize=None)
def count_rank_exact_int(w_dim: int, k_mod: int, m_max: int, d_id: int) -> int:
    """Exact big-integer upper bound N_M(d_id)."""
    w_min_comp = (N + d_id - 1) // d_id
    k_max = min(k_mod, m_max // w_min_comp)
    if k_max == 0:
        return 0
    q_did = Q ** d_id
    single_wt = {
        wt: min(q_did, math.comb(N, wt) * (Q ** ((wt * d_id) // N)))
        for wt in range(w_min_comp, m_max + 1)
        if (wt * d_id) // N >= 1
    }
    dp = {0: 1}
    total_inner = 0
    for c_cnt in range(1, k_max + 1):
        new_dp: dict[int, int] = {}
        for prev_wt, prev_cnt in dp.items():
            for wt in range(w_min_comp, m_max - prev_wt + 1):
                cnt_wt = single_wt.get(wt, 0)
                if cnt_wt:
                    tw = prev_wt + wt
                    new_dp[tw] = new_dp.get(tw, 0) + prev_cnt * cnt_wt
        dp = new_dp
        if dp:
            total_inner += math.comb(k_mod, c_cnt) * sum(dp.values())
    c_comp = math.comb(N, d_id) * total_inner
    c_all = sum(math.comb(w_dim, b) * ((Q - 1) ** b) for b in range(1, m_max + 1))
    return min(c_comp, c_all)


def compute_eps_bad_up(
    l_y: int,
    k_mod: int,
    l_mod: int,
    m_max: int,
    c_cap: int,
    b_four: int,
    mom_map: dict[tuple[int, int], Decimal],
) -> tuple[Decimal, Decimal]:
    """Return (eps_bad_Decimal, log2_eps_bad_Decimal) rounded upward."""
    w_dim = N * k_mod
    total_bad = Decimal(0)
    for d_id in range(1, N + 1):
        n_did = count_rank_exact_int(w_dim, k_mod, m_max, d_id)
        if n_did == 0:
            continue
        w_min = compute_w_min_exact(m_max, d_id, c_cap, b_four)
        min_pr: Decimal | None = None
        for (p_num, p_den), mu_hi in mom_map.items():
            pow2_hi = dec_pow2_dyadic_up(p_num * d_id * w_min, p_den * N)
            mu_pow_hi = dec_pow_int_up(mu_hi, d_id * l_mod)
            pr_hi = CTX_UP.multiply(pow2_hi, mu_pow_hi)
            if min_pr is None or pr_hi < min_pr:
                min_pr = pr_hi
        assert min_pr is not None
        total_bad = CTX_UP.add(total_bad, CTX_UP.multiply(Decimal(n_did), min_pr))
    return total_bad, log2_dec_up(total_bad)


def _compare_json(actual: object, expected: object, path: str = "$") -> list[str]:
    diffs: list[str] = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected dict, got {type(actual).__name__}"]
        for k, ev in expected.items():
            if k not in actual:
                diffs.append(f"{path}.{k}: missing key")
            else:
                diffs.extend(_compare_json(actual[k], ev, f"{path}.{k}"))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: list mismatch"]
        for idx, (av, ev) in enumerate(zip(actual, expected)):
            diffs.extend(_compare_json(av, ev, f"{path}[{idx}]"))
    elif isinstance(expected, float) and isinstance(actual, (int, float)):
        if abs(float(actual) - expected) > 1e-9:
            diffs.append(f"{path}: expected {expected}, got {actual}")
    else:
        if actual != expected:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r}")
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Directed-rounding and exact-rational verification of pool-size bounds."
    )
    parser.add_argument("--json", help="Write computed certificate to JSON file.")
    parser.add_argument("--check", help="Verify computed certificate against expected JSON file.")
    args = parser.parse_args()

    assert (1 << 13) * 3 * 11 * 31 == Q - 1
    assert pow(10, Q - 1, Q) == 1
    for pf in (2, 3, 11, 31):
        assert pow(10, (Q - 1) // pf, Q) != 1
    assert pow(1753, N, Q) == Q - 1

    c_cap = 12
    p_rats = [
        (1, 2), (3, 4), (3, 2), (2, 1), (3, 1), (4, 1),
        (6, 1), (8, 1), (12, 1), (16, 1), (24, 1),
    ]

    print("=== Capped Dirichlet Moments log2 M_dir(p) (upward-rounded, c_cap = 12) ===")
    mom_cache: dict[int, dict[tuple[int, int], Decimal]] = {}
    moments_json: dict[str, dict[str, str]] = {}
    for l_y in (1 << 18, 1 << 20):
        mom_cache[l_y] = {
            pr: moment_dir_upper(l_y, c_cap, pr[0], pr[1], u_cut=2048)
            for pr in p_rats
        }
        ly_key = f"2^{l_y.bit_length() - 1}"
        moments_json[ly_key] = {}
        parts = []
        for num, den in p_rats:
            pkey = f"{num}/{den}" if den != 1 else f"{num}"
            val_s = fmt_up(log2_dec_up(mom_cache[l_y][(num, den)]), 4)
            moments_json[ly_key][pkey] = val_s
            parts.append(f"p={pkey}: {val_s}")
        print(f"L_Y = {ly_key}: " + ", ".join(parts))

    params = [
        ("ML-DSA-44", 4, 4, 2, 39, 1 << 17, (Q - 1) // 88, 47, 46, 5, 55, 54, 3, 62, 62, 3),
        ("ML-DSA-65", 6, 5, 4, 49, 1 << 19, (Q - 1) // 32, 49, 48, 5, 57, 56, 4, 64, 64, 3),
        ("ML-DSA-87", 8, 7, 2, 60, 1 << 19, (Q - 1) // 32, 46, 45, 5, 53, 53, 2, 61, 60, 3),
    ]

    param_json: dict[str, dict[str, object]] = {}

    for (
        name, k_mod, l_mod, eta, tau, g1, g2,
        l_u, l_b, nu_b,
        l_160_u, l_160_b, nu_160,
        l_192_u, l_192_b, nu_192,
    ) in params:
        beta = tau * eta
        delta = (Q - 1) // (2 * g2)
        z_dim, w_dim = N * l_mod, N * k_mod
        l_y = 2 * g1
        p_y = Fraction(4 * beta + 1, l_y)
        p_w = Fraction(delta * (4 * beta + 1) + 1, Q)
        exp_cnt = z_dim * p_y + w_dim * p_w

        print(f"\n==================== {name} ====================")
        print(
            f"p_y * 2*gamma_1 = {p_y.numerator}, p_w * q = {p_w.numerator}, "
            f"E[m_risk] = {float(exp_cnt):.4f}"
        )

        e_binom = {
            j: sum(
                math.comb(z_dim, a) * math.comb(w_dim, j - a) * (p_y ** a) * (p_w ** (j - a))
                for a in range(j + 1)
            )
            for j in range(44, 76)
        }
        w_err = {
            j: sum(
                math.comb(z_dim, j - b) * math.comb(w_dim, b) * (p_y ** (j - b))
                for b in range(1, j + 1)
            )
            for j in range(44, 76)
        }

        # 2^-128 per-attempt bounds (b_four = 551)
        m_u = l_u + 1
        eps_551 = Fraction(1, 1 << 551)
        err_term = w_err[m_u] * eps_551
        eps_union = e_binom[m_u] + err_term
        eps_bad_lu, log2_bad_lu = compute_eps_bad_up(
            l_y, k_mod, l_mod, m_u, c_cap, 551, mom_cache[l_y]
        )
        eps_bad_64, log2_bad_64 = compute_eps_bad_up(
            l_y, k_mod, l_mod, 64, c_cap, 551, mom_cache[l_y]
        )
        eps_ov_avg = CTX_UP.add(
            CTX_UP.divide(Decimal(eps_union.numerator), Decimal(eps_union.denominator)),
            eps_bad_lu,
        )

        m_b = l_b + 1
        m_bonf = m_b + 2 * nu_b
        bonf_main = sum(
            ((-1) ** (j - m_b)) * math.comb(j - 1, m_b - 1) * e_binom[j]
            for j in range(m_b, m_bonf + 1)
        )
        bonf_err = sum(
            math.comb(j - 1, m_b - 1) * w_err[j]
            for j in range(m_b, m_bonf + 1)
        ) * eps_551
        eps_bonf = bonf_main + bonf_err

        s_eb_l = fmt_up(log2_frac_up(e_binom[l_u]), 2)
        s_eb_l1 = fmt_up(log2_frac_up(e_binom[m_u]), 2)
        s_err = fmt_up(log2_frac_up(err_term), 2)
        s_bad_lu = fmt_up(log2_bad_lu, 2)
        s_union = fmt_up(log2_frac_up(eps_union), 2)
        s_ov_avg = fmt_up(log2_dec_up(eps_ov_avg), 2)
        s_bad_64 = fmt_up(log2_bad_64, 2)
        s_bonf = fmt_up(log2_frac_up(eps_bonf), 2)

        print(f"  log2 E_{{binom,L}}   (L={l_u}): <= {s_eb_l} (exact4: {fmt_up(log2_frac_up(e_binom[l_u]), 4)})")
        print(f"  log2 E_{{binom,L+1}} (L={l_u}): <= {s_eb_l1} (exact6: {fmt_up(log2_frac_up(e_binom[m_u]), 6)})")
        print(f"  log2 (2^-551 W_err) (L={l_u}): <= {s_err}")
        print(f"  log2 eps_bad(L+1, 551)      : <= {s_bad_lu}")
        print(f"  log2 eps_union(L)           : <= {s_union} (avg eps_ov <= {s_ov_avg})")
        print(f"  log2 eps_bad(64, 551)       : <= {s_bad_64}")
        print(f"  log2 eps_bonf(L={l_b}, nu={nu_b}) : <= {s_bonf}")

        # 2^-160 union (b_four = 551) and Bonferroni (b_four = 600)
        eps_u160 = e_binom[l_160_u + 1] + w_err[l_160_u + 1] * eps_551
        _, log2_bad_u160 = compute_eps_bad_up(
            l_y, k_mod, l_mod, l_160_u + 1, c_cap, 551, mom_cache[l_y]
        )
        m160 = l_160_b + 1
        eps_b160 = (
            sum(
                ((-1) ** (j - m160)) * math.comb(j - 1, m160 - 1) * e_binom[j]
                for j in range(m160, m160 + 2 * nu_160 + 1)
            )
            + sum(
                math.comb(j - 1, m160 - 1) * w_err[j]
                for j in range(m160, m160 + 2 * nu_160 + 1)
            )
            * Fraction(1, 1 << 600)
        )
        _, log2_bad_b160 = compute_eps_bad_up(
            l_y, k_mod, l_mod, m160 + 2 * nu_160, c_cap, 600, mom_cache[l_y]
        )
        u160_p = fmt_up(log2_frac_up(eps_u160), 1)
        u160_b = fmt_up(log2_bad_u160, 1)
        b160_p = fmt_up(log2_frac_up(eps_b160), 1)
        b160_b = fmt_up(log2_bad_b160, 1)
        print(f"  2^-160 Union (L={l_160_u}, b_four=551): ({u160_p}, {u160_b})")
        print(f"  2^-160 Bonf  (L={l_160_b}, nu={nu_160}, b_four=600): ({b160_p}, {b160_b})")

        # 2^-192 union (b_four = 650) and Bonferroni (b_four = 650)
        eps_650 = Fraction(1, 1 << 650)
        eps_u192 = e_binom[l_192_u + 1] + w_err[l_192_u + 1] * eps_650
        bad_u192_dec, log2_bad_u192 = compute_eps_bad_up(
            l_y, k_mod, l_mod, l_192_u + 1, c_cap, 650, mom_cache[l_y]
        )
        q64_pool = (1 << 64) * eps_u192
        q64_tot = CTX_UP.add(
            CTX_UP.divide(Decimal(q64_pool.numerator), Decimal(q64_pool.denominator)),
            bad_u192_dec,
        )
        u192_p = fmt_up(log2_frac_up(eps_u192), 1)
        u192_b = fmt_up(log2_bad_u192, 1)
        s_q64_pool = fmt_up(log2_frac_up(q64_pool), 2)
        s_q64_tot = fmt_up(log2_dec_up(q64_tot), 2)
        print(
            f"  2^-192 Union (L={l_192_u}, b_four=650): "
            f"({u192_p}, {u192_b}), "
            f"2^64*eps_pool <= 2^{s_q64_pool}, "
            f"2^64*eps_pool + eps_bad <= 2^{s_q64_tot}"
        )
        b192_p = u192_p
        b192_b = u192_b
        if name == "ML-DSA-44":
            _, log2_bad_68 = compute_eps_bad_up(
                l_y, k_mod, l_mod, 68, c_cap, 650, mom_cache[l_y]
            )
            print(f"  2^-192 ML-DSA-44 note: L=61 (M=68, b_four=650) has log2 eps_bad <= {fmt_up(log2_bad_68, 1)}")
        else:
            m192 = l_192_b + 1
            eps_b192 = (
                sum(
                    ((-1) ** (j - m192)) * math.comb(j - 1, m192 - 1) * e_binom[j]
                    for j in range(m192, m192 + 2 * nu_192 + 1)
                )
                + sum(
                    math.comb(j - 1, m192 - 1) * w_err[j]
                    for j in range(m192, m192 + 2 * nu_192 + 1)
                )
                * eps_650
            )
            _, log2_bad_b192 = compute_eps_bad_up(
                l_y, k_mod, l_mod, m192 + 2 * nu_192, c_cap, 650, mom_cache[l_y]
            )
            b192_p = fmt_up(log2_frac_up(eps_b192), 1)
            b192_b = fmt_up(log2_bad_b192, 1)
            print(
                f"  2^-192 Bonf  (L={l_192_b}, nu={nu_192}, b_four=650): "
                f"({b192_p}, {b192_b})"
            )

        param_json[name] = {
            "k": k_mod,
            "l": l_mod,
            "D": z_dim + w_dim,
            "eta": eta,
            "tau": tau,
            "beta": beta,
            "delta": delta,
            "py_num": p_y.numerator,
            "pw_num": p_w.numerator,
            "neg_log2_py": round(-math.log2(float(p_y)), 2),
            "neg_log2_pw": round(-math.log2(float(p_w)), 2),
            "expected_m_risk": round(float(exp_cnt), 4),
            "L_128_union": l_u,
            "L_128_bonf": l_b,
            "L_160_union": l_160_u,
            "L_160_bonf": l_160_b,
            "L_192_union": l_192_u,
            "L_192_bonf": l_192_b,
            "log2_E_binom_L": s_eb_l,
            "log2_E_binom_L1": s_eb_l1,
            "log2_err_term_551": s_err,
            "log2_eps_bad_L1_551": s_bad_lu,
            "log2_eps_union_L": s_union,
            "log2_eps_ov_avg": s_ov_avg,
            "log2_eps_bad_64_551": s_bad_64,
            "log2_eps_bonf_L": s_bonf,
            "union_160_pool": u160_p,
            "union_160_bad": u160_b,
            "bonf_160_pool": b160_p,
            "bonf_160_bad": b160_b,
            "union_192_pool": u192_p,
            "union_192_bad": u192_b,
            "bonf_192_pool": b192_p,
            "bonf_192_bad": b192_b,
            "log2_q64_pool_192": s_q64_pool,
            "log2_q64_tot_192": s_q64_tot,
        }

    cert_doc = {
        "q": Q,
        "ring_n": N,
        "c_cap": c_cap,
        "moments_log2_upper": moments_json,
        "parameter_sets": param_json,
    }

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(cert_doc, fp, indent=2)
            fp.write("\n")

    if args.check:
        with open(args.check, encoding="utf-8") as fp:
            expected_doc = json.load(fp)
        diffs = _compare_json(cert_doc, expected_doc)
        if diffs:
            for d in diffs:
                print(f"MISMATCH: {d}", file=sys.stderr)
            sys.exit(1)
        print(f"\nCHECK PASS against {args.check}")


if __name__ == "__main__":
    main()
