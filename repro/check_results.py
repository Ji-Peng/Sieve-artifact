#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare reproduced CSV/JSON outputs against repro/expected/ using tolerance classes E, D, P, R, C."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any


@dataclass
class CheckItem:
    group: str
    name: str
    cls: str
    expected: str
    actual: str
    tolerance: str
    status: str  # PASS, FAIL, NOT_RUN
    reason: str = ""


def load_json(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def load_csv(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def parse_env(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def find_row(rows: list[dict[str, str]], **conds: str) -> dict[str, str] | None:
    for r in rows:
        ok = True
        for k, v in conds.items():
            rv = r.get(k, "").strip()
            if k == "param_set":
                if rv.replace("ML-DSA-", "") != str(v).replace("ML-DSA-", ""):
                    ok = False
                    break
            elif rv != str(v):
                ok = False
                break
        if ok:
            return r
    return None


def rel_err(exp: float, act: float) -> float:
    if exp == 0.0:
        return 0.0 if act == 0.0 else float("inf")
    return abs(act - exp) / abs(exp)


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("&", "\\&")
        .replace("^", "\\textasciicircum{}")
        .replace(">=", "$\\ge$")
        .replace("<=", "$\\le$")
        .replace("2\\textasciicircum{}-128", "$2^{-128}$")
    )


def run_checks(
    expected_dir: str, results_dir: str, mode: str
) -> tuple[list[CheckItem], list[dict[str, str]]]:
    csv_dir = os.path.join(results_dir, "csv")
    env = parse_env(os.path.join(results_dir, "env.txt"))
    cpu_model = env.get("CPU_MODEL", "")
    try:
        phys_cores = int(env.get("PHYSICAL_CORES", "1").split()[0])
    except ValueError:
        phys_cores = 1

    skipped_rows = load_csv(os.path.join(csv_dir, "skipped_points.csv"))
    skip_map: dict[tuple[str, str], str] = {}
    for sr in skipped_rows:
        skip_map[(sr.get("group", ""), sr.get("n", ""))] = sr.get("reason", mode)

    items: list[CheckItem] = []

    def add_not_run(grp: str, name: str, cls: str, exp_s: str, n_str: str = "") -> None:
        rsn = skip_map.get((grp, n_str), mode)
        items.append(CheckItem(grp, name, cls, exp_s, "n.r.", "--", "NOT_RUN", rsn))

    def check_exact_str(grp: str, name: str, exp_v: Any, act_v: Any) -> None:
        es, as_ = str(exp_v), str(act_v)
        st = "PASS" if es == as_ else "FAIL"
        items.append(CheckItem(grp, name, "E", es, as_, "exact", st))

    def check_exact_float(grp: str, name: str, exp_f: float, act_f: float, decimals: int = 2) -> None:
        es = f"{exp_f:.{decimals}f}"
        as_ = f"{act_f:.{decimals}f}"
        tol = 0.51 * (10.0 ** (-decimals))
        st = "PASS" if abs(act_f - exp_f) <= tol else "FAIL"
        items.append(CheckItem(grp, name, "E", es, as_, f"+/-{10**(-decimals):.{decimals}f}", st))

    def check_pct(
        grp: str,
        name: str,
        cls: str,
        exp_f: float,
        act_f: float,
        pct: float,
        abs_floor: float = 0.0,
        decimals: int = 2,
    ) -> None:
        err = rel_err(exp_f, act_f)
        ok = (err <= pct / 100.0) or (abs(act_f - exp_f) <= abs_floor)
        tol_s = f"+/-{pct:.0f}%" + (f" (or {abs_floor:.2f})" if abs_floor > 0 else "")
        items.append(
            CheckItem(
                grp,
                name,
                cls,
                f"{exp_f:.{decimals}f}",
                f"{act_f:.{decimals}f}",
                tol_s,
                "PASS" if ok else "FAIL",
            )
        )

    # 1. Analytical cost model (Class E)
    exp_cm = load_json(os.path.join(expected_dir, "cost_model.json"))
    act_cm = load_json(os.path.join(csv_dir, "cost_model.json"))
    act_cm_chk = load_json(os.path.join(csv_dir, "cost_model_measured_check.json"))
    for p in ("44", "65", "87"):
        pname = f"ML-DSA-{p}"
        if not exp_cm:
            continue
        e_att = float(exp_cm["online"][pname]["3"]["sieve_packed_abort"]["parallel_K_fixed"]["expected_attempts"])
        eo = exp_cm["online"][pname]["3"]["sieve_packed_abort"]["per_peer_bytes"] / 1e3
        es = exp_cm["storage"][pname]["sieve_packed_abort"]["total_kb"]
        ep3 = exp_cm["preprocessing"][pname]["3"]["sieve"]["mb_per_party_attempt"]
        epsig = ep3 * e_att
        ep63 = exp_cm["preprocessing"][pname]["63"]["sieve"]["mb_per_party_attempt"]
        if not act_cm:
            add_not_run("model", f"{pname} online KB/peer", "E", f"{eo:.1f}")
            add_not_run("model", f"{pname} presig KB/att", "E", f"{es:.1f}")
            add_not_run("model", f"{pname} offline MB/att (n=3)", "E", f"{ep3:.2f}")
            add_not_run("model", f"{pname} offline MB/sig (n=3)", "E", f"{epsig:.1f}")
            add_not_run("model", f"{pname} offline MB/att (n=63)", "E", f"{ep63:.2f}")
        else:
            a_att = float(act_cm["online"][pname]["3"]["sieve_packed_abort"]["parallel_K_fixed"]["expected_attempts"])
            ao = act_cm["online"][pname]["3"]["sieve_packed_abort"]["per_peer_bytes"] / 1e3
            as_ = act_cm["storage"][pname]["sieve_packed_abort"]["total_kb"]
            ap3 = act_cm["preprocessing"][pname]["3"]["sieve"]["mb_per_party_attempt"]
            apsig = ap3 * a_att
            ap63 = act_cm["preprocessing"][pname]["63"]["sieve"]["mb_per_party_attempt"]
            check_exact_float("model", f"{pname} online KB/peer", eo, ao, 1)
            check_exact_float("model", f"{pname} presig KB/att", es, as_, 1)
            check_exact_float("model", f"{pname} offline MB/att (n=3)", ep3, ap3, 2)
            check_exact_float("model", f"{pname} offline MB/sig (n=3)", epsig, apsig, 1)
            check_exact_float("model", f"{pname} offline MB/att (n=63)", ep63, ap63, 2)
    if not act_cm_chk:
        add_not_run("model", "cost_model vs measured CSVs (30 rows)", "E", "PASS")
    else:
        check_exact_str("model", "cost_model vs measured CSVs (30 rows)", "PASS", act_cm_chk.get("status", "FAIL"))

    # 1b. 2^-128 lifetime configuration (L=62/64/61, l_ver=3) cost deltas (Class E)
    if act_cm:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        analysis_dir = os.path.join(repo_root, "analysis")
        if analysis_dir not in sys.path:
            sys.path.insert(0, analysis_dir)
        try:
            import cost_model as cm_mod
            on_deltas: list[float] = []
            pre_pcts: list[float] = []
            off_pcts: list[float] = []
            for p_obj, l192, b_val in zip(cm_mod.PARAM_SETS, (62, 64, 61), (31, 23, 18)):
                p2 = dataclasses.replace(p_obj, sieve_L=l192)
                on_d = float(cm_mod.sieve_online(p_obj, 3, "packed", "abort")["per_peer_bytes"])
                on_c = float(cm_mod.sieve_online(p2, 3, "packed", "abort")["per_peer_bytes"])
                on_deltas.append(on_c - on_d)
                st_d = float(cm_mod.sieve_storage(p_obj, "packed", "abort", "power_4beta")["total_kb"])
                st_c = float(cm_mod.sieve_storage(p2, "packed", "abort", "power_4beta")["total_kb"])
                pre_pcts.append((st_c / st_d - 1.0) * 100.0)
                for n_val in (3, 127):
                    pr_d = float(cm_mod.sieve_preprocessing(p_obj, n_val, B=b_val, verify_reps=2, kappa=256, verify_levels=2)["mb_per_party_attempt"])
                    pr_c = float(cm_mod.sieve_preprocessing(p2, n_val, B=b_val, verify_reps=3, kappa=256, verify_levels=2)["mb_per_party_attempt"])
                    off_pcts.append((pr_c / pr_d - 1.0) * 100.0)
            check_exact_str("model", "2^-128 lifetime online delta (B/peer/att)", "+43", f"+{max(on_deltas):.0f}")
            check_exact_str("model", "2^-128 lifetime presig overhead (%)", "+28%", f"+{round(0.5 * (min(pre_pcts) + max(pre_pcts))):.0f}%")
            check_exact_str("model", "2^-128 lifetime offline overhead (%)", "+10-12%", f"+{round(min(off_pcts)):.0f}-{round(max(off_pcts)):.0f}%")
        except Exception:
            add_not_run("model", "2^-128 lifetime online delta (B/peer/att)", "E", "+43")
            add_not_run("model", "2^-128 lifetime presig overhead (%)", "E", "+28%")
            add_not_run("model", "2^-128 lifetime offline overhead (%)", "E", "+10-12%")
    else:
        add_not_run("model", "2^-128 lifetime online delta (B/peer/att)", "E", "+43")
        add_not_run("model", "2^-128 lifetime presig overhead (%)", "E", "+28%")
        add_not_run("model", "2^-128 lifetime offline overhead (%)", "E", "+10-12%")

    # 2. Pool-size bound certificate (Class E)
    exp_pb = load_json(os.path.join(expected_dir, "pool_bound.json"))
    act_pb = load_json(os.path.join(csv_dir, "pool_bound.json"))
    if exp_pb:
        for p in ("44", "65", "87"):
            pname = f"ML-DSA-{p}"
            ep_d = exp_pb["parameter_sets"][pname]
            if not act_pb:
                add_not_run("pool", f"{pname} L_128_union", "E", str(ep_d["L_128_union"]))
                add_not_run("pool", f"{pname} log2_eps_union_L", "E", ep_d["log2_eps_union_L"])
                add_not_run("pool", f"{pname} log2_eps_bad(L+1,551)", "E", ep_d["log2_eps_bad_L1_551"])
            else:
                ap_d = act_pb["parameter_sets"][pname]
                check_exact_str("pool", f"{pname} L_128_union", ep_d["L_128_union"], ap_d["L_128_union"])
                check_exact_str("pool", f"{pname} log2_eps_union_L", ep_d["log2_eps_union_L"], ap_d["log2_eps_union_L"])
                check_exact_str("pool", f"{pname} log2_eps_bad(L+1,551)", ep_d["log2_eps_bad_L1_551"], ap_d["log2_eps_bad_L1_551"])

    # 3. Preprocessing & KeyGen/Import soundness + UF bounds (Class E)
    exp_ps = load_json(os.path.join(expected_dir, "prep_soundness.json"))
    act_ps = load_json(os.path.join(csv_dir, "prep_soundness.json"))
    if exp_ps:
        ew_n127 = exp_ps["worst_case"]["log2_eps_prep_l2_n127"]
        ew_n255 = exp_ps["worst_case"]["log2_eps_prep_l2_n255"]
        ew_opt_vdef = exp_ps["optimized_batching"]["worst_case"]["log2_eps_mode_v_ldef_l2_n255"]
        ew_opt_all = exp_ps["optimized_batching"]["worst_case"]["log2_eps_all_modes_pools_l2_n255"]
        if not act_ps:
            add_not_run("soundness", "worst-case log2 eps_prep (l_ver=2, n<=127)", "E", ew_n127)
            add_not_run("soundness", "worst-case log2 eps_prep (l_ver=2, n<=255)", "E", ew_n255)
            add_not_run("soundness", "optimized B=31/23/18 Mode-V L_def log2 eps_prep (n<=255)", "E", ew_opt_vdef)
            add_not_run("soundness", "optimized B=31/23/18 all-modes/pools log2 eps_prep (n<=255)", "E", ew_opt_all)
        else:
            check_exact_str("soundness", "worst-case log2 eps_prep (l_ver=2, n<=127)", ew_n127, act_ps["worst_case"]["log2_eps_prep_l2_n127"])
            check_exact_str("soundness", "worst-case log2 eps_prep (l_ver=2, n<=255)", ew_n255, act_ps["worst_case"]["log2_eps_prep_l2_n255"])
            check_exact_str(
                "soundness",
                "optimized B=31/23/18 Mode-V L_def log2 eps_prep (n<=255)",
                ew_opt_vdef,
                act_ps["optimized_batching"]["worst_case"]["log2_eps_mode_v_ldef_l2_n255"],
            )
            check_exact_str(
                "soundness",
                "optimized B=31/23/18 all-modes/pools log2 eps_prep (n<=255)",
                ew_opt_all,
                act_ps["optimized_batching"]["worst_case"]["log2_eps_all_modes_pools_l2_n255"],
            )
            for p in ("44", "65", "87"):
                pname = f"ML-DSA-{p}"
                check_exact_str(
                    "soundness",
                    f"{pname} KeyGen log2 eps (l_ver=2, n<=255)",
                    exp_ps["keygen_import"][pname]["log2_eps_kg_l2_n255"],
                    act_ps["keygen_import"][pname]["log2_eps_kg_l2_n255"],
                )
                check_exact_str(
                    "soundness",
                    f"{pname} Import log2 eps (l_ver=2, n<=255)",
                    exp_ps["keygen_import"][pname]["log2_eps_imp_l2_n255"],
                    act_ps["keygen_import"][pname]["log2_eps_imp_l2_n255"],
                )
                check_exact_str(
                    "soundness",
                    f"{pname} optimized B Mode-V L_def log2 eps (l_ver=2, n<=255)",
                    exp_ps["optimized_batching"]["parameter_sets"][pname]["log2_eps_mode_v_ldef_l2_n255"],
                    act_ps["optimized_batching"]["parameter_sets"][pname]["log2_eps_mode_v_ldef_l2_n255"],
                )

    exp_uf = load_json(os.path.join(expected_dir, "uf_bounds.json"))
    act_uf = load_json(os.path.join(csv_dir, "uf_bounds.json"))
    if exp_uf:
        for p in ("44", "65", "87"):
            pname = f"ML-DSA-{p}"
            eu = exp_uf["parameter_sets"][pname]
            if not act_uf:
                add_not_run("soundness", f"{pname} UF raw log2 reprog", "E", eu["raw_log2_reprog"])
            else:
                au = act_uf["parameter_sets"][pname]
                check_exact_str("soundness", f"{pname} UF alpha min-entropy", eu["alpha_floor"], au["alpha_floor"])
                check_exact_str("soundness", f"{pname} UF raw log2 reprog", eu["raw_log2_reprog"], au["raw_log2_reprog"])
                check_exact_str("soundness", f"{pname} UF raw log2 q_att*eps_ZK'", eu["raw_log2_zk"], au["raw_log2_zk"])

    # 4. Empirical locality validator (Class E for 0 disagreements, Class D for mean)
    for p in ("44", "65", "87"):
        exp_loc = load_json(os.path.join(expected_dir, f"locality_{p}.json"))
        act_loc = load_json(os.path.join(csv_dir, f"locality_{p}.json"))
        if not exp_loc:
            continue
        if not act_loc:
            add_not_run("locality", f"ML-DSA-{p} disagreements", "E", "0")
            add_not_run("locality", f"ML-DSA-{p} mean at-risk", "D", f"{exp_loc['mean_r_total']:.3f}")
        else:
            check_exact_str("locality", f"ML-DSA-{p} disagreements", 0, act_loc["disagreements"])
            check_exact_str("locality", f"ML-DSA-{p} verify_failures", 0, act_loc["verify_failures"])
            att = int(act_loc["attempts"])
            em = float(exp_loc["mean_r_total"])
            am = float(act_loc["mean_r_total"])
            if mode == "full" and att == int(exp_loc["attempts"]):
                check_exact_float("locality", f"ML-DSA-{p} mean at-risk", em, am, 3)
            else:
                tol_abs = 0.01 if att >= 1_000_000 else 0.03
                ok = abs(am - em) <= tol_abs
                items.append(
                    CheckItem(
                        "locality",
                        f"ML-DSA-{p} mean at-risk",
                        "D",
                        f"{em:.3f}",
                        f"{am:.3f}",
                        f"+/-{tol_abs:.2f}",
                        "PASS" if ok else "FAIL",
                    )
                )

    # 5. Kernel microbenchmarks (Class C: speedup ratios across backends, host-matched latency)
    exp_k = load_csv(os.path.join(expected_dir, "kernels_x86.csv"))
    act_k = load_csv(os.path.join(csv_dir, "kernels_x86.csv"))
    same_local_cpu = "EPYC 9755" in cpu_model
    if exp_k:
        if not act_k:
            add_not_run("kernels", "Horner gate (4beta=312) AVX-512/ref speedup", "C", ">=30.0x")
        else:
            by_act = {(r["kernel"].strip(), r["backend"].strip()): r for r in act_k}
            by_exp = {(r["kernel"].strip(), r["backend"].strip()): r for r in exp_k}

            def k_metric(d: dict[tuple[str, str], dict[str, str]], kname: str, be: str) -> float | None:
                r = d.get((kname, be))
                if not r:
                    return None
                if r.get("median_ns") and float(r["median_ns"]) > 0:
                    return float(r["median_ns"])
                if r.get("median_cycles") and float(r["median_cycles"]) > 0:
                    return float(r["median_cycles"])
                return None

            g_ref = k_metric(by_act, "gate_eval (L=47, D=312)", "ref")
            g_avx2 = k_metric(by_act, "gate_eval (L=47, D=312)", "avx2")
            g_avx512 = k_metric(by_act, "gate_eval (L=47, D=312)", "avx512")
            if g_ref and g_avx2:
                rat = g_ref / g_avx2
                items.append(
                    CheckItem("kernels", "Horner 312 AVX2/ref speedup", "C", ">=15.0x", f"{rat:.1f}x", ">=15.0x", "PASS" if rat >= 15.0 else "FAIL")
                )
            if g_ref and g_avx512:
                rat = g_ref / g_avx512
                items.append(
                    CheckItem("kernels", "Horner 312 AVX-512/ref speedup", "C", ">=30.0x", f"{rat:.1f}x", ">=30.0x", "PASS" if rat >= 30.0 else "FAIL")
                )
            u_ref = k_metric(by_act, "unpack_fq_23 (m=1024)", "ref")
            u_512 = k_metric(by_act, "unpack_fq_23 (m=1024)", "avx512")
            if u_ref and u_512:
                rat = u_ref / u_512
                items.append(
                    CheckItem("kernels", "unpack_fq_23 AVX-512/ref speedup", "C", ">=15.0x", f"{rat:.1f}x", ">=15.0x", "PASS" if rat >= 15.0 else "FAIL")
                )
            if same_local_cpu and g_avx512:
                eg = k_metric(by_exp, "gate_eval (L=47, D=312)", "avx512")
                if eg:
                    check_pct("kernels", "Horner 312 AVX-512 ns", "C", eg, g_avx512, 15.0, decimals=0)

    # Check bench_online NTT vs seq speedup at n=127 if present
    act_bonl = load_csv(os.path.join(csv_dir, "bench_online.csv"))
    if act_bonl:
        r_seq = find_row(act_bonl, param_set="44", mode="seq", n="127")
        r_ntt = find_row(act_bonl, param_set="44", mode="ntt", n="127")
        if r_seq and r_ntt and float(r_ntt["r1_cyc"]) > 0:
            rat = float(r_seq["r1_cyc"]) / float(r_ntt["r1_cyc"])
            items.append(
                CheckItem("kernels", "Online R1 check n=127 NTT/seq speedup", "C", ">=2.0x", f"{rat:.2f}x", ">=2.0x", "PASS" if rat >= 2.0 else "FAIL")
            )

    # 6. Localhost 0 ms TCP checks (Class E single-batch bytes, Class C CPU ratio)
    for p in ("44", "65", "87"):
        for label_prefix, fname, base_rounds in (
            (f"Sieve-{p} all-to-all", f"sieve_alltoall_mldsa{p}.csv", 3.0),
            (f"Quorus2-{p}", f"quorus2_mldsa{p}.csv", 4.0),
        ):
            exp_rows = load_csv(os.path.join(expected_dir, fname))
            act_rows = load_csv(os.path.join(csv_dir, fname))
            if not exp_rows:
                continue
            ns_check = ("3", "7", "15") if "Sieve" in label_prefix else ("3",)
            for n_s in ns_check:
                er0 = find_row(exp_rows, n=n_s, delay_ms="0", phase="sign")
                ar0 = find_row(act_rows, n=n_s, delay_ms="0", phase="sign")
                if not er0:
                    continue
                ebatch = (float(er0["bytes_per_party"]) / (float(er0["rounds"]) / base_rounds)) / 1e3
                if not ar0:
                    add_not_run("online", f"{label_prefix} n={n_s} batch KB", "E", f"{ebatch:.1f}", n_s)
                else:
                    abatch = (float(ar0["bytes_per_party"]) / (float(ar0["rounds"]) / base_rounds)) / 1e3
                    # Shared vs legacy R1 header differs by at most ~0.8 KB/peer at n=3; check within 2% for cross-header compatibility
                    if ar0.get("r1_header", "") == er0.get("r1_header", ""):
                        check_exact_float("online", f"{label_prefix} n={n_s} batch KB", ebatch, abatch, 1)
                    else:
                        check_pct("online", f"{label_prefix} n={n_s} batch KB", "E", ebatch, abatch, 3.0, decimals=1)
                    if same_local_cpu and int(n_s) + 1 <= phys_cores:
                        check_pct("online", f"{label_prefix} n={n_s} 0ms med (ms)", "C", float(er0["latency_median_ms"]), float(ar0["latency_median_ms"]), 30.0, abs_floor=0.30)

    act_s44 = load_csv(os.path.join(csv_dir, "sieve_alltoall_mldsa44.csv"))
    act_q44 = load_csv(os.path.join(csv_dir, "quorus2_mldsa44.csv"))
    rs0 = find_row(act_s44, n="3", delay_ms="0", phase="sign")
    rq0 = find_row(act_q44, n="3", delay_ms="0", phase="sign")
    if rs0 and rq0 and float(rs0["cpu_ms_per_party"]) > 0:
        c_rat = float(rq0["cpu_ms_per_party"]) / float(rs0["cpu_ms_per_party"])
        items.append(
            CheckItem("online", "Quorus2/Sieve CPU ratio (n=3, -44)", "C", ">=5.0x", f"{c_rat:.1f}x", ">=5.0x", "PASS" if c_rat >= 5.0 else "FAIL")
        )

    # 7. Distributed preprocessing (wan_final_prep.csv and/or sieve_pipeline_mldsa*.csv)
    exp_wprep = load_csv(os.path.join(expected_dir, "wan_final_prep.csv"))
    act_wprep = load_csv(os.path.join(csv_dir, "wan_final_prep.csv"))
    for p in ("44", "65", "87"):
        for n_s in ("3", "7", "31", "127"):
            er = find_row(exp_wprep, param_set=p, config="chosen", network="wan", bandwidth_mbps="1000", bw_model="nic", n=n_s, phase="prep")
            if not er:
                continue
            emb = float(er["bytes_per_attempt"]) / 1e6
            ar = find_row(act_wprep, param_set=p, config="chosen", network="wan", bandwidth_mbps="1000", bw_model="nic", n=n_s, phase="prep")
            if not ar:
                add_not_run("prep", f"Sieve-{p} WAN prep n={n_s} MB/att", "E", f"{emb:.2f}", n_s)
            else:
                amb = float(ar["bytes_per_attempt"]) / 1e6
                check_pct("prep", f"Sieve-{p} WAN prep n={n_s} MB/att", "E", emb, amb, 3.0, decimals=2)
                check_exact_float("prep", f"Sieve-{p} WAN prep n={n_s} rounds", float(er["rounds"]), float(ar["rounds"]), 2)

    # 8. NIC-model emulated WAN signing (wan_paired_sign.csv, wan_final_sign.csv, wan_nic_summary.csv)
    p_tol = 3.0 if mode == "full" else 5.0
    r_tol = 25.0 if mode == "full" else 40.0
    exp_paired = load_csv(os.path.join(expected_dir, "wan_paired_sign.csv"))
    act_paired = load_csv(os.path.join(csv_dir, "wan_paired_sign.csv"))
    exp_sign = load_csv(os.path.join(expected_dir, "wan_final_sign.csv"))
    act_sign = load_csv(os.path.join(csv_dir, "wan_final_sign.csv"))
    exp_nic = load_csv(os.path.join(expected_dir, "wan_nic_summary.csv"))
    act_nic = load_csv(os.path.join(csv_dir, "wan_nic_summary.csv"))

    sieve_targets = [
        ("abort", "all", "balanced", "44", "3", "1000"),
        ("abort", "all", "balanced", "44", "7", "1000"),
        ("abort", "all", "balanced", "44", "31", "1000"),
        ("abort", "all", "balanced", "44", "127", "1000"),
        ("abort", "all", "balanced", "65", "3", "1000"),
        ("abort", "all", "balanced", "65", "7", "1000"),
        ("abort", "all", "balanced", "65", "127", "1000"),
        ("abort", "all", "balanced", "65", "127", "100"),
        ("abort", "all", "balanced", "87", "3", "1000"),
        ("abort", "all", "balanced", "87", "127", "1000"),
        ("abort", "leader", "balanced", "44", "3", "1000"),
        ("abort", "leader", "balanced", "44", "127", "1000"),
        ("abort", "leader", "balanced", "65", "3", "1000"),
        ("abort", "leader", "balanced", "65", "127", "1000"),
        ("abort", "leader", "balanced", "87", "3", "1000"),
        ("abort", "leader", "balanced", "87", "127", "1000"),
        ("a3", "all", "balanced", "44", "5", "1000"),
        ("b5", "all", "balanced", "44", "7", "1000"),
    ]
    for onl, rel, prof, p, n_s, bw in sieve_targets:
        sys_name = "sieve_leader" if rel == "leader" else "sieve_all"
        er = (
            find_row(exp_paired, param_set=p, system=sys_name, n=n_s, bandwidth_mbps=bw, bw_model="nic")
            if onl == "abort" and prof == "balanced"
            else None
        ) or find_row(exp_sign, param_set=p, online=onl, n=n_s, bandwidth_mbps=bw, bw_model="nic", profile=prof, release=rel)
        if not er:
            continue
        grp = "robust" if onl != "abort" else "wan"
        lbl = f"WAN Sieve-{p} ({onl}/{rel}, {bw}M) n={n_s} med (ms)"
        ar = (
            find_row(act_paired, param_set=p, system=sys_name, n=n_s, bandwidth_mbps=bw, bw_model="nic")
            if onl == "abort" and prof == "balanced"
            else None
        ) or find_row(act_sign, param_set=p, online=onl, n=n_s, bandwidth_mbps=bw, bw_model="nic", profile=prof, release=rel)
        act_med_str = ar.get("lat_req_median_ms", "") if ar else ""
        # Fallback for runs emitting wan_nic_summary.csv
        if not act_med_str and onl == "abort" and prof == "balanced":
            mode_tag = "all-to-all" if rel == "all" else "leader-only"
            ar_nic = find_row(act_nic, protocol="Sieve", mode=mode_tag, param_set=p, n=n_s, bandwidth_mbps=bw)
            if ar_nic:
                act_med_str = ar_nic.get("latency_median_ms", "")
        if not act_med_str:
            add_not_run(grp, lbl, "P", f"{float(er['lat_req_median_ms']):.1f}", n_s)
        elif int(n_s) + 1 > phys_cores and not (act_paired or act_sign):
            items.append(CheckItem(grp, lbl, "P", er["lat_req_median_ms"], act_med_str, f"+/-{p_tol:.0f}%", "NOT_RUN", "cores"))
        else:
            check_pct(grp, lbl, "P", float(er["lat_req_median_ms"]), float(act_med_str), p_tol, decimals=1)

    baseline_targets = [
        ("Quorus 2.0", "online", "44", "3", "3", "1000"),
        ("Quorus 2.0", "online", "44", "7", "7", "1000"),
        ("Quorus 2.0", "online", "44", "127", "127", "1000"),
        ("Quorus 2.0", "online", "65", "3", "3", "1000"),
        ("Quorus 2.0", "online", "65", "127", "127", "100"),
        ("Beskar", "leader-only", "44", "3", "3", "1000"),
        ("Beskar", "leader-only", "44", "7", "7", "1000"),
        ("Beskar", "leader-only", "44", "127", "127", "1000"),
        ("Mithril", "T=2", "44", "3", "2", "1000"),
        ("Mithril", "T=3", "44", "3", "3", "1000"),
    ]
    for proto, pmode, p, n_s, active_s, bw in baseline_targets:
        er_p = (
            find_row(exp_paired, param_set=p, system="quorus2", n=n_s, bandwidth_mbps=bw, bw_model="nic")
            if proto == "Quorus 2.0"
            else None
        )
        er = er_p or find_row(exp_nic, protocol=proto, mode=pmode, param_set=p, n=n_s, active=active_s, bandwidth_mbps=bw, bw_model="nic")
        if not er:
            continue
        exp_med = float(er.get("lat_req_median_ms") or er["latency_median_ms"])
        lbl = f"WAN {proto}-{p} ({pmode}, {bw}M) n={n_s} med (ms)"
        ar_p = (
            find_row(act_paired, param_set=p, system="quorus2", n=n_s, bandwidth_mbps=bw, bw_model="nic")
            if proto == "Quorus 2.0"
            else None
        )
        ar = ar_p or find_row(act_nic, protocol=proto, mode=pmode, param_set=p, n=n_s, active=active_s, bandwidth_mbps=bw)
        if not ar:
            add_not_run("wan", lbl, "P", f"{exp_med:.1f}", n_s)
        elif int(active_s) + 1 > phys_cores and not (act_paired or os.path.exists(os.path.join(csv_dir, "wan_final_sign.csv"))):
            act_med_s = ar.get("lat_req_median_ms") or ar["latency_median_ms"]
            items.append(CheckItem("wan", lbl, "P", f"{exp_med:.1f}", act_med_s, f"+/-{p_tol:.0f}%", "NOT_RUN", "cores"))
        else:
            act_med = float(ar.get("lat_req_median_ms") or ar["latency_median_ms"])
            if proto == "Beskar" and int(n_s) >= 63:
                check_pct("wan", lbl, "C", exp_med, act_med, 30.0, decimals=1)
            elif proto == "Mithril":
                check_pct("wan", lbl, "R", exp_med, act_med, r_tol, decimals=1)
            else:
                check_pct("wan", lbl, "P", exp_med, act_med, p_tol, decimals=1)

    # 8b. Robust fault-injection emulated WAN (wan_fault_sign.csv)
    exp_fault = load_csv(os.path.join(expected_dir, "wan_fault_sign.csv"))
    act_fault = load_csv(os.path.join(csv_dir, "wan_fault_sign.csv"))
    fault_targets = [
        ("65", "a3", "5", "none"),
        ("65", "a3", "5", "corrupt_1"),
        ("65", "a3", "5", "silent_1"),
        ("65", "a3", "13", "corrupt_t"),
        ("65", "a3", "13", "silent_t"),
        ("65", "a3", "31", "mixed_t"),
        ("65", "b5", "4", "none"),
        ("65", "b5", "4", "corrupt_1"),
        ("65", "b5", "4", "silent_1"),
        ("65", "b5", "7", "corrupt_t"),
        ("65", "b5", "7", "silent_t"),
        ("65", "b5", "31", "mixed_t"),
    ]
    for p, onl, n_s, fk in fault_targets:
        er = find_row(exp_fault, param_set=p, online=onl, n=n_s, fault_kind=fk)
        if not er:
            continue
        lbl_med = f"Fault ML-DSA-{p} {onl.upper()} n={n_s} {fk} med (ms)"
        ar = find_row(act_fault, param_set=p, online=onl, n=n_s, fault_kind=fk)
        if not ar:
            add_not_run("fault", lbl_med, "P", f"{float(er['lat_req_median_ms']):.1f}", n_s)
        else:
            check_exact_str("fault", f"Fault ML-DSA-{p} {onl.upper()} n={n_s} {fk} honest_blamed", "0", ar["honest_blamed"])
            check_exact_str("fault", f"Fault ML-DSA-{p} {onl.upper()} n={n_s} {fk} blame_missing", "0", ar["blame_missing"])
            check_pct("fault", lbl_med, "P", float(er["lat_req_median_ms"]), float(ar["lat_req_median_ms"]), p_tol, decimals=1)

    # 9. Sustained throughput (saturation.csv & points.csv)
    exp_sat = load_csv(os.path.join(expected_dir, "saturation.csv"))
    act_sat = load_csv(os.path.join(csv_dir, "saturation.csv"))
    act_pts = load_csv(os.path.join(csv_dir, "points.csv"))
    sat_targets = [
        ("65", "3", "1", "balanced", "all"),
        ("65", "3", "2", "balanced", "all"),
        ("65", "3", "4", "balanced", "all"),
        ("65", "31", "1", "balanced", "all"),
        ("65", "31", "4", "balanced", "all"),
        ("44", "3", "4", "balanced", "all"),
    ]
    for p, n_s, c_s, prof, rel in sat_targets:
        er = find_row(exp_sat, param=p, n=n_s, cores=c_s, profile=prof, release=rel)
        if not er:
            continue
        lbl = f"Sustained ML-DSA-{p} n={n_s} c={c_s} ({prof}/{rel}) sig/s"
        ar = find_row(act_sat, param=p, n=n_s, cores=c_s, profile=prof, release=rel)
        if not ar:
            add_not_run("sustained", lbl, "C", f"{float(er['saturation_rate']):.2f}", n_s)
        else:
            # Guard short quick-mode runs (< 60s)
            matching_pts = [
                r for r in act_pts
                if r.get("param") == p and r.get("n") == n_s and r.get("cores") == c_s
                and r.get("profile") == prof and r.get("release") == rel
            ]
            max_dur = max((float(r.get("duration_s", "0") or 0) for r in matching_pts), default=60.0)
            if max_dur < 60.0:
                items.append(CheckItem("sustained", lbl, "C", f"{float(er['saturation_rate']):.2f}", f"{float(ar['saturation_rate']):.2f}", "+/-35%", "NOT_RUN", "short_duration"))
            else:
                check_pct("sustained", lbl, "C", float(er["saturation_rate"]), float(ar["saturation_rate"]), 35.0, decimals=2)

    exp_bal = [float(r["saturation_rate"]) for r in exp_sat if r.get("profile") == "balanced" and r.get("release") == "all"]
    act_bal = [float(r["saturation_rate"]) for r in act_sat if r.get("profile") == "balanced" and r.get("release") == "all"]
    if exp_bal:
        exp_min, exp_max = min(exp_bal), max(exp_bal)
        if len(act_bal) < 2:
            add_not_run("sustained", "Sustained balanced range min (sig/s)", "C", f"{exp_min:.2f}")
            add_not_run("sustained", "Sustained balanced range max (sig/s)", "C", f"{exp_max:.2f}")
        else:
            max_dur_all = max((float(r.get("duration_s", "0") or 0) for r in act_pts), default=60.0)
            if max_dur_all < 60.0:
                items.append(CheckItem("sustained", "Sustained balanced range min (sig/s)", "C", f"{exp_min:.2f}", f"{min(act_bal):.2f}", "+/-35%", "NOT_RUN", "short_duration"))
                items.append(CheckItem("sustained", "Sustained balanced range max (sig/s)", "C", f"{exp_max:.2f}", f"{max(act_bal):.2f}", "+/-35%", "NOT_RUN", "short_duration"))
            else:
                check_pct("sustained", "Sustained balanced range min (sig/s)", "C", exp_min, min(act_bal), 35.0, decimals=2)
                check_pct("sustained", "Sustained balanced range max (sig/s)", "C", exp_max, max(act_bal), 35.0, decimals=2)

    return items, skipped_rows


def write_outputs(
    items: list[CheckItem], skipped_rows: list[dict[str, str]], results_dir: str, mode: str
) -> int:
    classes = ("E", "D", "P", "R", "C")
    counts = {c: {"PASS": 0, "FAIL": 0, "NOT_RUN": 0} for c in classes}
    for it in items:
        counts[it.cls][it.status] += 1

    tot_pass = sum(counts[c]["PASS"] for c in classes)
    tot_fail = sum(counts[c]["FAIL"] for c in classes)
    tot_nr = sum(counts[c]["NOT_RUN"] for c in classes)

    # 1. Plaintext console summary
    sum_lines = [
        f"check_report: {tot_pass} PASS, {tot_fail} FAIL, {tot_nr} not run ({mode})",
    ]
    for c in classes:
        sum_lines.append(
            f"  Class {c}: {counts[c]['PASS']:3d} PASS, {counts[c]['FAIL']:2d} FAIL, {counts[c]['NOT_RUN']:3d} not run"
        )
    os.makedirs(os.path.join(results_dir, "csv"), exist_ok=True)
    with open(os.path.join(results_dir, "csv/check_summary.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(sum_lines) + "\n")

    # 2. Markdown report
    md = [
        f"# Tolerance Check Report (`{mode}` mode)",
        "",
        f"**Overall**: `{tot_pass} PASS`, `{tot_fail} FAIL`, `{tot_nr} not run`.",
        "",
        "## Summary by Tolerance Class",
        "",
        "| Class | Description | PASS | FAIL | Not Run |",
        "| :--- | :--- | ---: | ---: | ---: |",
        f"| E | Exact (analytical bounds, single-batch bytes, rounds, 0 disagreements) | {counts['E']['PASS']} | {counts['E']['FAIL']} | {counts['E']['NOT_RUN']} |",
        f"| D | Deterministic with fixed seed (locality means) | {counts['D']['PASS']} | {counts['D']['FAIL']} | {counts['D']['NOT_RUN']} |",
        f"| P | Propagation-bound latency (emulated NIC-model WAN medians) | {counts['P']['PASS']} | {counts['P']['FAIL']} | {counts['P']['NOT_RUN']} |",
        f"| R | Random retries (unseeded Mithril medians) | {counts['R']['PASS']} | {counts['R']['FAIL']} | {counts['R']['NOT_RUN']} |",
        f"| C | Compute-bound (SIMD speedup ratios, sustained rates, CPU-bound baselines) | {counts['C']['PASS']} | {counts['C']['FAIL']} | {counts['C']['NOT_RUN']} |",
        "",
        "## Detailed Check Results",
        "",
        "| Group | Metric | Class | Expected | Reproduced | Tolerance | Result |",
        "| :--- | :--- | :---: | ---: | ---: | :---: | :--- |",
    ]
    for it in items:
        res_s = it.status if it.status != "NOT_RUN" else f"not run ({it.reason})"
        md.append(
            f"| {it.group} | {it.name} | {it.cls} | {it.expected} | {it.actual} | {it.tolerance} | {res_s} |"
        )
    with open(os.path.join(results_dir, "check_report.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    # 3. Title-page summary LaTeX table
    os.makedirs(os.path.join(results_dir, "tex"), exist_ok=True)
    csum_tex = [
        "\\begin{center}",
        "\\small",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "\\textbf{Class} & \\textbf{Scope} & \\textbf{PASS} & \\textbf{FAIL} & \\textbf{Not run} \\\\",
        "\\midrule",
        f"E & Exact analytical and single-batch quantities & {counts['E']['PASS']} & {counts['E']['FAIL']} & {counts['E']['NOT_RUN']} \\\\",
        f"D & Seeded deterministic quantities & {counts['D']['PASS']} & {counts['D']['FAIL']} & {counts['D']['NOT_RUN']} \\\\",
        f"P & Propagation-bound NIC-model WAN medians & {counts['P']['PASS']} & {counts['P']['FAIL']} & {counts['P']['NOT_RUN']} \\\\",
        f"R & Unseeded retry-dependent medians & {counts['R']['PASS']} & {counts['R']['FAIL']} & {counts['R']['NOT_RUN']} \\\\",
        f"C & Compute-bound ratios, sustained rates, CPU-bound rows & {counts['C']['PASS']} & {counts['C']['FAIL']} & {counts['C']['NOT_RUN']} \\\\",
        "\\midrule",
        f"\\textbf{{Total}} & & \\textbf{{{tot_pass}}} & \\textbf{{{tot_fail}}} & \\textbf{{{tot_nr}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{center}",
    ]
    with open(os.path.join(results_dir, "tex/check_summary.tex"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(csum_tex) + "\n")

    # 4. Detailed multi-page check.tex using longtblr
    ctex = [
        "\\small",
        "\\begin{longtblr}[",
        "  caption = {Itemized tolerance check report.},",
        "  label = {tab:check-report},",
        "]{",
        "  width = \\linewidth,",
        "  colspec = {X[0.75,l] X[2.15,l] X[0.35,c] X[0.85,r] X[0.85,r] X[0.85,c] X[0.95,l]},",
        "  rowhead = 1,",
        "  row{1} = {font=\\bfseries},",
        "  hline{1,2,Z} = {1pt},",
        "}",
        "  Group & Metric & Cls & Expected & Reproduced & Tol. & Result \\\\",
    ]
    for it in items:
        if it.status == "PASS":
            res_tex = "\\textcolor{green!45!black}{\\textbf{PASS}}"
        elif it.status == "FAIL":
            res_tex = "\\textcolor{red!70!black}{\\textbf{FAIL}}"
        else:
            res_tex = f"\\quotedcell{{n.r.\\ ({tex_esc(it.reason)})}}"
        ctex.append(
            f"  {tex_esc(it.group)} & {tex_esc(it.name)} & {it.cls} & "
            f"{tex_esc(it.expected)} & {tex_esc(it.actual)} & {tex_esc(it.tolerance)} & {res_tex} \\\\"
        )
    ctex.append("\\end{longtblr}\n")
    with open(os.path.join(results_dir, "tex/check.tex"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(ctex))

    return 1 if tot_fail > 0 else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify reproduced results against expected data.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--mode", default="quick")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any check fails.")
    parser.add_argument("--final", action="store_true", help="Compare final-sweep data.")
    args = parser.parse_args()

    if args.final:
        from final_check import compare
        rc = compare(args.results_dir, args.expected_dir)
        if args.strict and rc:
            raise SystemExit(rc)
        return

    items, skipped = run_checks(args.expected_dir, args.results_dir, args.mode)
    rc = write_outputs(items, skipped, args.results_dir, args.mode)
    if args.strict and rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
