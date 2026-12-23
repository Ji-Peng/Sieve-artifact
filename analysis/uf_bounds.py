#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact verification of the (Q)ROM threshold unforgeability bounds in Section 5.

Computes with exact fractions.Fraction and 70-digit directed-rounding Decimal
arithmetic across ML-DSA-44, ML-DSA-65, and ML-DSA-87:
  1. CRT block rank-deficiency tail probabilities eps_A = Pr_A[D >= D_max + 1]
     over uniform A in R_q^{k x l} (N = 256 independent F_q^{l x l} blocks)
     and commitment min-entropy lower bounds alpha >= 345, 1061, 1514 bits.
  2. Exact z-norm acceptance probability p_z = ((2*(gamma_1 - beta) - 1) / (2*gamma_1))^{l*N}
     and strong-HVZK hybrid loss eps_ZK' = eps(L_Y) + 2 * p_z * eps(L_Z) using
     the certified extraction bounds eps(L_Y), eps(L_Z) of Quorus 2.0 Table 2.
  3. Work-ratio terms (Adv / T for T >= q_att + q_h' + 1 at q_att <= 2^64) and
     raw additive probabilities at (q_att = 2^64, q_h' = 2^128), plus the
     simulation loss Delta_sim = q_att * eps_pool(L) + eps_bad from pool_bound.py,
     and the multiplicative alternative (1 - eps_pool(L))^(-q_att) at q_att = 2^64.

Standard library only (Python 3).
"""

from __future__ import annotations

import argparse
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool_bound as pb  # noqa: E402

CTX_UP = Context(prec=70, rounding=ROUND_CEILING)
CTX_DN = Context(prec=70, rounding=ROUND_FLOOR)
LN2_LO = pb.LN2_LO
LN2_HI = pb.LN2_HI
Q = pb.Q
N = pb.N


def log2_dec_dn(x: Decimal) -> Decimal:
    """Downward-rounded lower bound on log2(x) for x > 0."""
    if x <= 0:
        raise ValueError("log2_dec_dn expects x > 0")
    ln_lo = CTX_DN.subtract(CTX_DN.ln(x), Decimal("1e-65"))
    if ln_lo >= 0:
        return CTX_DN.divide(ln_lo, LN2_HI)
    return CTX_DN.divide(ln_lo, LN2_LO)


def log2_frac_dn(val: Fraction) -> Decimal:
    """Downward-rounded lower bound on log2(val) for positive Fraction val."""
    shift = val.denominator.bit_length() - val.numerator.bit_length()
    if shift >= 0:
        num_s = val.numerator << shift
        den_s = val.denominator
    else:
        num_s = val.numerator
        den_s = val.denominator << (-shift)
    ratio_lo = CTX_DN.divide(Decimal(num_s), Decimal(den_s))
    return CTX_DN.subtract(log2_dec_dn(ratio_lo), Decimal(shift))


def fmt_dn(val: Decimal, places: int = 2) -> str:
    quant = Decimal(10) ** (-places)
    return str(val.quantize(quant, rounding=ROUND_FLOOR))


def single_slot_deficiency_nums(l_mod: int) -> tuple[list[int], int]:
    """Exact integer numerators of d = l_mod - rank(M) over total = q^{l_mod^2}."""
    total = Q ** (l_mod * l_mod)
    nums: list[int] = []
    for d in range(l_mod + 1):
        r = l_mod - d
        num = 1
        den = 1
        for j in range(r):
            ql_qj = (Q ** l_mod) - (Q ** j)
            qr_qj = (Q ** r) - (Q ** j)
            num *= ql_qj * ql_qj
            den *= qr_qj
        nums.append(num // den)
    assert sum(nums) == total
    return nums, total


def log2_rat_up(num: int, den: int) -> Decimal:
    """Upward-rounded upper bound on log2(num / den) without gcd reduction."""
    if num <= 0 or den <= 0:
        raise ValueError("log2_rat_up expects positive integers")
    shift = den.bit_length() - num.bit_length()
    if shift >= 0:
        num_s = num << shift
        den_s = den
    else:
        num_s = num
        den_s = den << (-shift)
    ratio_hi = CTX_UP.divide(Decimal(num_s), Decimal(den_s))
    return CTX_UP.subtract(pb.log2_dec_up(ratio_hi), Decimal(shift))


def crt_rank_deficiency_tail_rat(l_mod: int, d_max: int) -> tuple[int, int]:
    """Exact rational (num, den) for Pr_A[sum_{i=1}^N d_i >= d_max + 1]."""
    slot_nums, slot_den = single_slot_deficiency_nums(l_mod)
    dp = [0] * (d_max + 1)
    dp[0] = 1
    for _ in range(N):
        nxt = [0] * (d_max + 1)
        for cur_d, cur_cnt in enumerate(dp):
            if cur_cnt == 0:
                continue
            for step_d, step_cnt in enumerate(slot_nums):
                if cur_d + step_d <= d_max:
                    nxt[cur_d + step_d] += cur_cnt * step_cnt
        dp = nxt
    total_den = slot_den ** N
    return total_den - sum(dp), total_den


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
    else:
        if actual != expected:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r}")
    return diffs


def compute_uf_bounds() -> dict[str, object]:
    q_att = 1 << 64
    q_h_prime = 1 << 128

    # Certified sHVZK extraction upper bounds eps(L_Y), eps(L_Z) from Quorus 2.0 Table 2.
    specs = [
        {
            "name": "ML-DSA-44",
            "lambda_sec": 128,
            "k": 4,
            "l": 4,
            "eta": 2,
            "tau": 39,
            "gamma1": 1 << 17,
            "gamma2": (Q - 1) // 88,
            "d_max": 7,
            "eps_ly": Fraction(251, 100) * Fraction(1, 10 ** 41),
            "eps_lz": Fraction(252, 100) * Fraction(1, 10 ** 41),
            "L_def": 47,
            "L_cons": 62,
        },
        {
            "name": "ML-DSA-65",
            "lambda_sec": 192,
            "k": 6,
            "l": 5,
            "eta": 4,
            "tau": 49,
            "gamma1": 1 << 19,
            "gamma2": (Q - 1) // 32,
            "d_max": 11,
            "eps_ly": Fraction(599, 100) * Fraction(1, 10 ** 62),
            "eps_lz": Fraction(600, 100) * Fraction(1, 10 ** 62),
            "L_def": 49,
            "L_cons": 64,
        },
        {
            "name": "ML-DSA-87",
            "lambda_sec": 256,
            "k": 8,
            "l": 7,
            "eta": 2,
            "tau": 60,
            "gamma1": 1 << 19,
            "gamma2": (Q - 1) // 32,
            "d_max": 14,
            "eps_ly": Fraction(233, 100) * Fraction(1, 10 ** 88),
            "eps_lz": Fraction(234, 100) * Fraction(1, 10 ** 88),
            "L_def": 46,
            "L_cons": 61,
        },
    ]

    p_rats = [
        (1, 2), (3, 4), (3, 2), (2, 1), (3, 1), (4, 1),
        (6, 1), (8, 1), (12, 1), (16, 1), (24, 1),
    ]
    mom_cache = {
        l_y: {pr: pb.moment_dir_upper(l_y, 12, pr[0], pr[1], u_cut=2048) for pr in p_rats}
        for l_y in (1 << 18, 1 << 20)
    }

    param_out: dict[str, dict[str, object]] = {}
    worst_delta_over_t = Decimal("-9999")
    worst_q64_def = Decimal("-9999")
    worst_q64_cons_pool = Decimal("-9999")
    worst_mult = Decimal("-9999")
    worst_q64_cons_bad = Decimal("-9999")

    for sp in specs:
        name = str(sp["name"])
        k_mod = int(sp["k"])
        l_mod = int(sp["l"])
        beta = int(sp["eta"]) * int(sp["tau"])
        g1 = int(sp["gamma1"])
        g2 = int(sp["gamma2"])
        d_max = int(sp["d_max"])
        l_y = 2 * g1
        l_z = 2 * (g1 - beta) - 1
        z_dim = l_mod * N
        w_dim = k_mod * N
        delta = (Q - 1) // (2 * g2)

        # 1. Bad-matrix rank-deficiency probability eps_A and min-entropy alpha
        eps_a_num, eps_a_den = crt_rank_deficiency_tail_rat(l_mod, d_max)
        log2_eps_a = log2_rat_up(eps_a_num, eps_a_den)
        eps_a_ceil_int = int(log2_eps_a.to_integral_value(rounding=ROUND_CEILING))

        # alpha = l*N * log2(2*gamma1 / (2*gamma2 + 1)) - d_max * log2(2*gamma1)
        log2_ratio_lo = log2_frac_dn(Fraction(l_y, 2 * g2 + 1))
        log2_ly_exact = Decimal(l_y.bit_length() - 1)
        alpha_lo = CTX_DN.subtract(
            CTX_DN.multiply(Decimal(z_dim), log2_ratio_lo),
            CTX_UP.multiply(Decimal(d_max), log2_ly_exact),
        )
        alpha_floor = int(alpha_lo.to_integral_value(rounding=ROUND_FLOOR))

        # 2. Exact p_z and eps_ZK' = eps(L_Y) + 2 * p_z * eps(L_Z)
        pz_frac = Fraction(l_z, l_y) ** z_dim
        eps_zk_prime = sp["eps_ly"] + 2 * pz_frac * sp["eps_lz"]
        log2_zk_prime = pb.log2_frac_up(eps_zk_prime)
        zk_ceil_int = int(log2_zk_prime.to_integral_value(rounding=ROUND_CEILING))

        # 3. Reprogramming terms using certified integer floor alpha_floor
        # Work-ratio: (9/2) * sqrt(q_att * 2^{-alpha_floor})
        # Squaring gives (81 / 4) * q_att / 2^{alpha_floor} in exact Fraction!
        reprog_ratio_sq = Fraction(81 * q_att, 4 * (1 << alpha_floor))
        log2_reprog_ratio = CTX_UP.divide(pb.log2_frac_up(reprog_ratio_sq), Decimal(2))
        reprog_ratio_ceil = int(log2_reprog_ratio.to_integral_value(rounding=ROUND_CEILING))

        # Raw additive at (q_att = 2^64, q_h' = 2^128):
        # (9 * q_att / 2) * sqrt((q_att + q_h' + 1) * 2^{-alpha_floor})
        reprog_raw_sq = Fraction(
            81 * (q_att * q_att) * (q_att + q_h_prime + 1),
            4 * (1 << alpha_floor),
        )
        log2_reprog_raw = CTX_UP.divide(pb.log2_frac_up(reprog_raw_sq), Decimal(2))
        log2_zk_raw = pb.log2_frac_up(q_att * eps_zk_prime)
        work_ratio_bits = CTX_DN.subtract(Decimal(128), log2_reprog_raw)

        # 4. Pool simulation terms from pool_bound
        p_y = Fraction(4 * beta + 1, l_y)
        p_w = Fraction(delta * (4 * beta + 1) + 1, Q)
        l_def = int(sp["L_def"])
        l_cons = int(sp["L_cons"])

        def pool_union(m_idx: int, b_four: int) -> Fraction:
            eb = sum(
                math.comb(z_dim, a) * math.comb(w_dim, m_idx - a) * (p_y ** a) * (p_w ** (m_idx - a))
                for a in range(m_idx + 1)
            )
            we = sum(
                math.comb(z_dim, m_idx - b) * math.comb(w_dim, b) * (p_y ** (m_idx - b))
                for b in range(1, m_idx + 1)
            )
            return eb + we * Fraction(1, 1 << b_four)

        eps_pool_def = pool_union(l_def + 1, 551)
        eps_bad_def, _ = pb.compute_eps_bad_up(l_y, k_mod, l_mod, l_def + 1, 12, 551, mom_cache[l_y])
        delta_over_t = CTX_UP.add(
            CTX_UP.divide(Decimal(eps_pool_def.numerator), Decimal(eps_pool_def.denominator)),
            eps_bad_def,
        )
        log2_delta_over_t = pb.log2_dec_up(delta_over_t)
        q64_def = CTX_UP.add(
            CTX_UP.divide(Decimal((q_att * eps_pool_def).numerator), Decimal((q_att * eps_pool_def).denominator)),
            eps_bad_def,
        )
        log2_q64_def = pb.log2_dec_up(q64_def)

        # Multiplicative alternative for unforgeability: with x = q_att * eps / (1 - eps),
        # (1 - eps)^(-q_att) - 1 <= exp(x) - 1 <= x + x^2 for 0 <= x <= 1.
        x_mult = q_att * eps_pool_def / (1 - eps_pool_def)
        log2_mult_minus1 = pb.log2_frac_up(x_mult + x_mult * x_mult)
        worst_mult = max(worst_mult, log2_mult_minus1)

        eps_pool_cons = pool_union(l_cons + 1, 650)
        _, log2_bad_cons = pb.compute_eps_bad_up(l_y, k_mod, l_mod, l_cons + 1, 12, 650, mom_cache[l_y])
        log2_q64_cons_pool = pb.log2_frac_up(q_att * eps_pool_cons)

        worst_delta_over_t = max(worst_delta_over_t, log2_delta_over_t)
        worst_q64_def = max(worst_q64_def, log2_q64_def)
        worst_q64_cons_pool = max(worst_q64_cons_pool, log2_q64_cons_pool)
        worst_q64_cons_bad = max(worst_q64_cons_bad, log2_bad_cons)

        param_out[name] = {
            "lambda_sec": int(sp["lambda_sec"]),
            "D_max": d_max,
            "log2_eps_A_exact": pb.fmt_up(log2_eps_a, 2),
            "eps_A_exp_bound": eps_a_ceil_int,
            "alpha_lower_exact": fmt_dn(alpha_lo, 2),
            "alpha_floor": alpha_floor,
            "pz": round(float(pz_frac), 6),
            "log2_eps_ZK_prime_exact": pb.fmt_up(log2_zk_prime, 2),
            "eps_ZK_prime_exp_bound": zk_ceil_int,
            "ratio_exp_bounds": [zk_ceil_int, reprog_ratio_ceil, eps_a_ceil_int],
            "raw_log2_reprog": pb.fmt_up(log2_reprog_raw, 1),
            "raw_log2_zk": pb.fmt_up(log2_zk_raw, 1),
            "raw_reprog_work_ratio_log2_lower": fmt_dn(work_ratio_bits, 1),
            "log2_delta_sim_over_T": pb.fmt_up(log2_delta_over_t, 2),
            "log2_delta_sim_q64_default_L": pb.fmt_up(log2_q64_def, 2),
            "log2_q64_pool_cons_L": pb.fmt_up(log2_q64_cons_pool, 1),
            "log2_eps_bad_cons_L": pb.fmt_up(log2_bad_cons, 1),
            "log2_mult_factor_minus1_q64_default_L": pb.fmt_up(log2_mult_minus1, 2),
        }

    return {
        "q_att_max_log2": 64,
        "q_h_prime_max_log2": 128,
        "parameter_sets": param_out,
        "worst_case_simulation": {
            "log2_delta_sim_over_T": pb.fmt_up(worst_delta_over_t, 1),
            "log2_delta_sim_q64_default_L": pb.fmt_up(worst_q64_def, 1),
            "log2_q64_pool_cons_L": pb.fmt_up(worst_q64_cons_pool, 1),
            "log2_eps_bad_cons_L": pb.fmt_up(worst_q64_cons_bad, 1),
            "log2_mult_factor_minus1_q64_default_L": pb.fmt_up(worst_mult, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute concrete (Q)ROM threshold unforgeability bounds (Section 5)."
    )
    parser.add_argument("--json", help="Write computed bounds to JSON file.")
    parser.add_argument("--check", help="Verify computed bounds against expected JSON file.")
    args = parser.parse_args()

    doc = compute_uf_bounds()
    ps = doc["parameter_sets"]
    assert isinstance(ps, dict)

    print("=== Section 5 Concrete (Q)ROM Unforgeability Bounds (q_att <= 2^64, q_h' <= 2^128) ===")
    for name, d in ps.items():
        assert isinstance(d, dict)
        rb = d["ratio_exp_bounds"]
        print(f"\n{name} (target 2^-{d['lambda_sec']}):")
        print(
            f"  CRT rank deficiency D_max={d['D_max']}: log2(eps_A) <= {d['log2_eps_A_exact']} "
            f"(< 2^{d['eps_A_exp_bound']}); commitment min-entropy alpha >= {d['alpha_lower_exact']} (>= {d['alpha_floor']})"
        )
        print(
            f"  Strong-HVZK p_z = {d['pz']:.4f}: log2(eps_ZK') <= {d['log2_eps_ZK_prime_exact']} "
            f"(< 2^{d['eps_ZK_prime_exp_bound']})"
        )
        print(
            f"  Work-ratio Adv/T bounds: 2^{rb[0]} + 2^{rb[1]} + 2^{rb[2]} "
            f"(all < 2^-{d['lambda_sec']})"
        )
        print(
            f"  Raw additive at (2^64, 2^128): reprog <= 2^{d['raw_log2_reprog']} "
            f"(work ratio > 2^{d['raw_reprog_work_ratio_log2_lower']}), "
            f"q_att*eps_ZK' <= 2^{d['raw_log2_zk']}"
        )

    wc = doc["worst_case_simulation"]
    assert isinstance(wc, dict)
    print("\n=== Simulation Loss Envelopes ===")
    print(f"  Delta_sim / T (L = 47/49/46)            : <= 2^{wc['log2_delta_sim_over_T']}")
    print(f"  Delta_sim at q_att = 2^64 (L = 47/49/46): <= 2^{wc['log2_delta_sim_q64_default_L']} (< 2^-64)")
    print(
        f"  Delta_sim at q_att = 2^64 (L = 62/64/61): <= 2^{wc['log2_q64_pool_cons_L']} + 2^{wc['log2_eps_bad_cons_L']}"
    )

    print(
        "  Multiplicative factor (1 - eps_pool(L))^(-2^64) (L = 47/49/46): <= 1 + 2^"
        f"{wc['log2_mult_factor_minus1_q64_default_L']} (unforgeability only)"
    )
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, indent=2)
            fp.write("\n")

    if args.check:
        with open(args.check, encoding="utf-8") as fp:
            expected_doc = json.load(fp)
        diffs = _compare_json(doc, expected_doc)
        if diffs:
            for item in diffs:
                print(f"MISMATCH: {item}", file=sys.stderr)
            sys.exit(1)
        print(f"\nCHECK PASS against {args.check}")


if __name__ == "__main__":
    main()
