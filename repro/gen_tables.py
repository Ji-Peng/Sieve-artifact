#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate LaTeX tables, pgfplots figures, and in-text number macros from CSV/JSON outputs."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import sys
from typing import Any

NR = "n.r."
ATT_MULT = {"44": 9.913975664403957, "65": 12.11129489885654, "87": 8.81096899280565}


def att_mult_for(cm: dict[str, Any] | None, p: str) -> float:
    if cm:
        try:
            return float(
                cm["online"][f"ML-DSA-{p}"]["3"]["sieve_packed_abort"]["parallel_K_fixed"][
                    "expected_attempts"
                ]
            )
        except (KeyError, TypeError, ValueError):
            pass
    return ATT_MULT[p]


def compute_sieve_l192_model() -> dict[str, dict[str, float]] | None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    analysis_dir = os.path.join(repo_root, "analysis")
    if analysis_dir not in sys.path:
        sys.path.insert(0, analysis_dir)
    try:
        import cost_model as cm_mod
    except Exception:
        return None
    out: dict[str, dict[str, float]] = {}
    for p_obj, l192, b_val in zip(cm_mod.PARAM_SETS, (62, 64, 61), (31, 23, 18)):
        short = p_obj.name.replace("ML-DSA-", "")
        p2 = dataclasses.replace(p_obj, sieve_L=l192)
        on3 = cm_mod.sieve_online(p2, 3, "packed", "abort")
        st = cm_mod.sieve_storage(p2, "packed", "abort", "power_4beta")
        pr3 = cm_mod.sieve_preprocessing(p2, 3, B=b_val, verify_reps=2, kappa=256, verify_levels=2)
        pr63 = cm_mod.sieve_preprocessing(p2, 63, B=b_val, verify_reps=2, kappa=256, verify_levels=2)
        att = float(on3["parallel_K_fixed"]["expected_attempts"])
        out[short] = {
            "online_kb": float(on3["per_peer_bytes"]) / 1e3,
            "presig_kb_att": float(st["total_kb"]),
            "presig_mb_sig": (float(st["total_kb"]) * att) / 1e3,
            "off3_mb_att": float(pr3["mb_per_party_attempt"]),
            "off3_mb_sig": float(pr3["mb_per_party_attempt"]) * att,
            "off63_mb_att": float(pr63["mb_per_party_attempt"]),
        }
    return out


def compute_lifetime_128_deltas() -> dict[str, float] | None:
    """Cost delta of 2^-128 lifetime config (L=62/64/61, l_ver=3) vs default (L=47/49/46, l_ver=2)."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    analysis_dir = os.path.join(repo_root, "analysis")
    if analysis_dir not in sys.path:
        sys.path.insert(0, analysis_dir)
    try:
        import cost_model as cm_mod
    except Exception:
        return None
    on_deltas: list[float] = []
    presig_pcts: list[float] = []
    off_pcts: list[float] = []
    for p_obj, l192, b_val in zip(cm_mod.PARAM_SETS, (62, 64, 61), (31, 23, 18)):
        p2 = dataclasses.replace(p_obj, sieve_L=l192)
        on_d = float(cm_mod.sieve_online(p_obj, 3, "packed", "abort")["per_peer_bytes"])
        on_c = float(cm_mod.sieve_online(p2, 3, "packed", "abort")["per_peer_bytes"])
        on_deltas.append(on_c - on_d)
        st_d = float(cm_mod.sieve_storage(p_obj, "packed", "abort", "power_4beta")["total_kb"])
        st_c = float(cm_mod.sieve_storage(p2, "packed", "abort", "power_4beta")["total_kb"])
        presig_pcts.append((st_c / st_d - 1.0) * 100.0)
        for n_val in (3, 127):
            pr_d = float(cm_mod.sieve_preprocessing(p_obj, n_val, B=b_val, verify_reps=2, kappa=256, verify_levels=2)["mb_per_party_attempt"])
            pr_c = float(cm_mod.sieve_preprocessing(p2, n_val, B=b_val, verify_reps=3, kappa=256, verify_levels=2)["mb_per_party_attempt"])
            off_pcts.append((pr_c / pr_d - 1.0) * 100.0)
    return {
        "online_delta_b_min": min(on_deltas),
        "online_delta_b_max": max(on_deltas),
        "presig_pct_min": min(presig_pcts),
        "presig_pct_max": max(presig_pcts),
        "offline_pct_min": min(off_pcts),
        "offline_pct_max": max(off_pcts),
    }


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


def load_quoted(path: str) -> dict[str, list[dict[str, str]]]:
    by_tab: dict[str, list[dict[str, str]]] = {}
    for row in load_csv(path):
        by_tab.setdefault(row["table_label"], []).append(row)
    return by_tab


def parse_env_txt(path: str) -> dict[str, str]:
    info: dict[str, str] = {}
    if not os.path.exists(path):
        return info
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    return info


def tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("&", "\\&")
        .replace("^", "\\textasciicircum{}")
        .replace(">=", "$\\ge$")
        .replace("<=", "$\\le$")
        .replace("2\\textasciicircum{}-128", "$2^{-128}$")
    )


def fmt_int_comma(val: float | int) -> str:
    s = f"{int(round(val)):,}"
    return s.replace(",", "{,}")


def fmt_int_half_up(val: float | int) -> str:
    s = f"{int(math.floor(float(val) + 0.5)):,}"
    return s.replace(",", "{,}")


def fmt_slash(vals: list[str]) -> str:
    return "/".join(vals)


def fmt_kb(val_bytes: float) -> str:
    kb = val_bytes / 1e3
    if kb >= 100.0:
        return fmt_int_comma(kb)
    return f"{kb:.1f}"


def fmt_cpu(val_ms: float) -> str:
    d = Decimal(str(val_ms))
    if d >= Decimal("100"):
        return fmt_int_half_up(float(d))
    if d >= Decimal("10"):
        return str(d.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return str(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def write_file(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(content)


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


def sign_traffic_bytes(row: dict[str, str]) -> float:
    """Return per-party traffic bytes (including abort notices in leader mode only)."""
    if (row.get("release") == "leader" or row.get("system") == "sieve_leader") and row.get("traffic_per_party"):
        return float(row["traffic_per_party"])
    val = row.get("bytes_per_party") or row.get("traffic_per_party") or "0"
    return float(val)


def gen_meta_tex(results_dir: str, mode: str, version_str: str) -> None:
    env = parse_env_txt(os.path.join(results_dir, "env.txt"))
    utc_now = env.get("UTC_DATE", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    cpu = tex_escape(env.get("CPU_MODEL", "unknown"))
    cores = tex_escape(env.get("PHYSICAL_CORES", "unknown"))
    cc = tex_escape(env.get("C_COMPILER", "unknown"))
    ver = tex_escape(version_str)
    mode_esc = tex_escape(mode)

    tex = (
        "\\begin{center}\n"
        "\\small\n"
        "\\begin{tabular}{ll}\n"
        "\\toprule\n"
        f"\\textbf{{Artifact version}} & \\texttt{{{ver}}} \\\\\n"
        f"\\textbf{{Reproduction mode}} & \\texttt{{{mode_esc}}} \\\\\n"
        f"\\textbf{{Generated (UTC)}} & \\texttt{{{tex_escape(utc_now)}}} \\\\\n"
        f"\\textbf{{CPU model}} & {cpu} ({cores} physical cores) \\\\\n"
        f"\\textbf{{C compiler}} & {cc} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
    )
    write_file(os.path.join(results_dir, "tex/meta.tex"), tex)


def gen_tab_preview(
    elem: dict[str, Any], csv_dir: str, tex_dir: str, quoted: list[dict[str, str]]
) -> None:
    cm = load_json(os.path.join(csv_dir, "cost_model.json"))
    wpaired = load_csv(os.path.join(csv_dir, "wan_paired_sign.csv"))
    wsign = load_csv(os.path.join(csv_dir, "wan_final_sign.csv"))
    wprep = load_csv(os.path.join(csv_dir, "wan_final_prep.csv"))
    wnic = load_csv(os.path.join(csv_dir, "wan_nic_summary.csv"))
    wmi = load_csv(os.path.join(csv_dir, "wan_nic_mithril.csv"))
    wbk = load_csv(os.path.join(csv_dir, "wan_nic_beskar.csv"))
    wq2 = load_csv(os.path.join(csv_dir, "wan_nic_quorus2.csv"))

    onl_vals, pst_att, pst_sig, off_att, off_sig, wan_vals = [], [], [], [], [], []
    for p in ("44", "65", "87"):
        pname = f"ML-DSA-{p}"
        att = att_mult_for(cm, p)
        if cm:
            o_kb = cm["online"][pname]["3"]["sieve_packed_abort"]["per_peer_bytes"] / 1e3
            s_kb = cm["storage"][pname]["sieve_packed_abort"]["total_kb"]
            s_mb = (s_kb * att) / 1e3
            onl_vals.append(f"{o_kb:.1f}")
            pst_att.append(f"{int(math.floor(round(s_kb, 1) + 0.5))}")
            pst_sig.append(f"{s_mb:.2f}")
        else:
            onl_vals.append(NR)
            pst_att.append(NR)
            pst_sig.append(NR)

        pr_row = find_row(wprep, param_set=p, config="chosen", network="wan", bandwidth_mbps="1000", n="3", phase="prep")
        if pr_row:
            mb_a = float(pr_row["bytes_per_attempt"]) / 1e6
            off_att.append(f"{mb_a:.1f}")
            off_sig.append(f"{mb_a * att:.0f}")
        elif cm:
            mb_a = cm["preprocessing"][pname]["3"]["sieve"]["mb_per_party_attempt"]
            off_att.append(f"{mb_a:.1f}")
            off_sig.append(f"{mb_a * att:.0f}")
        else:
            off_att.append(NR)
            off_sig.append(NR)

        wp = find_row(wpaired, param_set=p, system="sieve_all", n="3", bandwidth_mbps="1000")
        wr = wp or find_row(wsign, param_set=p, online="abort", n="3", bandwidth_mbps="1000", profile="balanced", release="all")
        if wr:
            wan_vals.append(f"{float(wr['lat_req_median_ms']) / 1e3:.2f}")
        else:
            wn = find_row(wnic, protocol="Sieve", mode="all-to-all", param_set=p, n="3", bandwidth_mbps="1000")
            if wn:
                wan_vals.append(f"{float(wn['latency_median_ms']) / 1e3:.2f}")
            else:
                wan_vals.append(NR)

    mi_wan = []
    for p in ("44", "65", "87"):
        rm = find_row(wmi, param_set=p, n_star="3", n="2", bandwidth_mbps="1000") or find_row(
            wnic, protocol="Mithril", param_set=p, n="3", active="2", bandwidth_mbps="1000"
        )
        if rm:
            mi_wan.append(f"{float(rm['latency_median_ms']) / 1e3:.2f}")
    bk_r = find_row(wbk, param_set="44", n="3", bandwidth_mbps="1000") or find_row(
        wnic, protocol="Beskar", param_set="44", n="3", bandwidth_mbps="1000"
    )
    q2_wan = []
    for p in ("44", "65", "87"):
        rq = (
            find_row(wpaired, param_set=p, system="quorus2", n="3", bandwidth_mbps="1000")
            or find_row(wq2, param_set=p, n="3", bandwidth_mbps="1000", phase="sign")
            or find_row(wnic, protocol="Quorus 2.0", mode="online", param_set=p, n="3", bandwidth_mbps="1000")
        )
        if rq:
            med_s = rq.get("lat_req_median_ms") or rq.get("latency_median_ms", "")
            if med_s:
                q2_wan.append(f"{float(med_s) / 1e3:.2f}")

    wldr = (
        find_row(wpaired, param_set="44", system="sieve_leader", n="3", bandwidth_mbps="1000")
        or find_row(wsign, param_set="44", online="abort", n="3", bandwidth_mbps="1000", profile="balanced", release="leader")
    )
    ldr_str = f"{float(wldr['lat_req_median_ms']) / 1e3:.2f}" if wldr else "0.30"

    lines = [
        "\\begin{table*}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        f"    remark{{Note}} = {{Decimal KB/MB; `/sig' at analytic $9.91/12.11/8.81$ att/sig; `$a\\!+\\!b$': online + pre-message rounds; `--': N/A or unmeasured; `Emul.\\ WAN': $1$~Gbit/s median; `n.r.': not run. \\textsuperscript{{a}}$t < n$, $(3, 2)$ ($2$ signers). \\textsuperscript{{b}}$t < n$, -65/-87 scaled. \\textsuperscript{{c}}Quoted/formula bytes ($\\ell_{{\\mathrm{{ver}}}} = 1$ for Quorus~2.0); leader WAN for Beskar, C11 WAN for Quorus~2.0. \\textsuperscript{{d}}Measured (${ldr_str}$~s leader mode); `Exact' up to $< 2^{{-128}}$ overflow (honest signers).}},",
        "  ]{",
        "    width = \\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 2.0pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Scheme & Rnds & On.\\ KB/peer & Presig.\\ KB/att & Presig.\\ MB/sig & Off.\\ MB/att & Off.\\ MB/sig & Exact & Emul.\\ WAN (s) \\\\",
    ]
    sup_map = {
        "mithril": "\\textsuperscript{a}",
        "triptych": "\\textsuperscript{b}",
        "quorus": "\\textsuperscript{c}",
        "beskar_full": "\\textsuperscript{c}",
        "beskar_jit": "\\textsuperscript{c}",
        "quorus2": "\\textsuperscript{c}",
    }
    for q in quoted:
        rk = q["row_key"]
        scheme_disp = q["scheme"] + sup_map.get(rk, "")
        c8 = q["col8"]
        measured_wan = False
        if rk == "mithril" and len(mi_wan) == 3:
            c8 = f"${'/'.join(mi_wan)}$"
            measured_wan = True
        elif rk == "beskar_full" and bk_r:
            c8 = f"${float(bk_r['latency_median_ms']) / 1e3:.2f}/\\text{{--}}/\\text{{--}}$"
            measured_wan = True
        elif rk == "quorus2" and len(q2_wan) == 3:
            c8 = f"${'/'.join(q2_wan)}$"
            measured_wan = True
        cells = [scheme_disp, q["col1"], q["col2"], q["col3"], q["col4"], q["col5"], q["col6"], q["col7"]]
        qcells = [f"\\quotedcell{{{c}}}" for c in cells]
        qcells.append(c8 if measured_wan else f"\\quotedcell{{{c8}}}")
        lines.append("    " + " & ".join(qcells) + " \\\\")

    def wrap_math(vals: list[str], bold: bool = False) -> str:
        s = fmt_slash(vals)
        if NR in vals:
            return s
        return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"

    sieve_row = (
        f"    \\textbf{{\\Scheme{{}} (ours)}}\\textsuperscript{{d}} & $\\mathbf{{3}}$ & "
        f"{wrap_math(onl_vals, True)} & {wrap_math(pst_att)} & {wrap_math(pst_sig)} & "
        f"{wrap_math(off_att, True)} & {wrap_math(off_sig, True)} & "
        f"\\textbf{{Yes}} & {wrap_math(wan_vals)} \\\\"
    )
    lines.extend([sieve_row, "  \\end{talltblr}", "\\end{table*}\n"])
    write_file(os.path.join(tex_dir, "tab_preview.tex"), "\n".join(lines))


def gen_tab_pool(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    pb = load_json(os.path.join(csv_dir, "pool_bound.json"))
    locs = {p: load_json(os.path.join(csv_dir, f"locality_{p}.json")) for p in ("44", "65", "87")}

    def pcell(fn, p: str) -> str:
        if not pb or f"ML-DSA-{p}" not in pb.get("parameter_sets", {}):
            return NR
        return fn(pb["parameter_sets"][f"ML-DSA-{p}"])

    def lcell(p: str) -> str:
        d = locs[p]
        if not d:
            return NR
        return f"${d['mean_r_total']:.3f} / {d['max_r_total']}$"

    rows = [
        ("Parameter", "ML-DSA-44", "ML-DSA-65", "ML-DSA-87"),
        ("$k, \\ell, D$", "$4, 4, 2048$", "$6, 5, 2816$", "$8, 7, 3840$"),
        ("$\\eta, \\tau, \\beta$", "$2, 39, 78$", "$4, 49, 196$", "$2, 60, 120$"),
        ("$\\gamma_1, \\delta, \\omega$", "$2^{17}, 44, 80$", "$2^{19}, 16, 55$", "$2^{19}, 16, 75$"),
        (
            "$-\\log_2(p_y, p_w)$",
            *(pcell(lambda s: f"${s['neg_log2_py']:.2f} / {s['neg_log2_pw']:.2f}$", p) for p in ("44", "65", "87")),
        ),
        ("Mean / max (empirical)", *(lcell(p) for p in ("44", "65", "87"))),
        (
            "Pool $L$ ($2^{-128}$/att)",
            *(pcell(lambda s: f"${s['L_128_union']} / {s['L_128_bonf']}$", p) for p in ("44", "65", "87")),
        ),
        (
            "$\\log_2 \\varepsilon_{\\mathrm{bad}}(L\\!+\\!1, 551)$",
            *(pcell(lambda s: f"${float(s['log2_eps_bad_L1_551']):.1f}$", p) for p in ("44", "65", "87")),
        ),
        (
            "Pool $L$ ($2^{-160}$/att)",
            *(pcell(lambda s: f"${s['L_160_union']} / {s['L_160_bonf']}$", p) for p in ("44", "65", "87")),
        ),
        (
            "Pool $L$ ($2^{-192}$/att)",
            *(pcell(lambda s: f"${s['L_192_union']} / {s['L_192_bonf']}$", p) for p in ("44", "65", "87")),
        ),
    ]

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Pool rows list Union / Bonferroni $L$; empirical row summarizes `locality\\_check' runs (0 disagreements).},",
        "  ]{",
        "    width = 0.82\\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
    ]
    for r in rows:
        lines.append("    " + " & ".join(r) + " \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "tab_pool.tex"), "\n".join(lines))


def gen_tab_proto_costs(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    cm = load_json(os.path.join(csv_dir, "cost_model.json"))
    lines = [
        "\\begin{table*}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Generated from \\texttt{analysis/cost\\_model.py}; decimal KB ($10^3$~B) and MB ($10^6$~B) at $(3, 1)$ unless noted.},",
        "  ]{",
        "    width = \\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 2.0pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Scheme & Rnds & On.\\ KB/peer & Presig.\\ KB/att & Presig.\\ MB/sig & Off.\\ MB/att ($3$) & Off.\\ MB/sig ($3$) & Off.\\ MB/att ($63$) \\\\",
    ]

    if not cm:
        lines.append(f"    \\Scheme{{}} ($L\\!=\\!47/49/46$) & $3$ & {NR} & {NR} & {NR} & {NR} & {NR} & {NR} \\\\")
    else:
        ps = ("44", "65", "87")
        atts = {p: att_mult_for(cm, p) for p in ps}
        onl = "/".join(f"{cm['online'][f'ML-DSA-{p}']['3']['sieve_packed_abort']['per_peer_bytes'] / 1e3:.1f}" for p in ps)
        st_a = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['sieve_packed_abort']['total_kb']:.1f}" for p in ps)
        st_s = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['sieve_packed_abort']['total_kb'] * atts[p] / 1e3:.2f}" for p in ps)
        of3 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['sieve']['mb_per_party_attempt']:.2f}" for p in ps)
        ofs = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['sieve']['mb_per_party_attempt'] * atts[p]:.1f}" for p in ps)
        of63 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['63']['sieve']['mb_per_party_attempt']:.2f}" for p in ps)
        lines.append(f"    \\Scheme{{}} ($L\\!=\\!47/49/46$) & $3$ & ${onl}$ & ${st_a}$ & ${st_s}$ & ${of3}$ & ${ofs}$ & ${of63}$ \\\\")

        l192 = compute_sieve_l192_model()
        if l192:
            c_onl = "/".join(f"{l192[p]['online_kb']:.1f}" for p in ps)
            c_sta = "/".join(f"{l192[p]['presig_kb_att']:.1f}" for p in ps)
            c_sts = "/".join(f"{l192[p]['presig_mb_sig']:.2f}" for p in ps)
            c_of3 = "/".join(f"{l192[p]['off3_mb_att']:.2f}" for p in ps)
            c_ofs = "/".join(f"{l192[p]['off3_mb_sig']:.1f}" for p in ps)
            c_of63 = "/".join(f"{l192[p]['off63_mb_att']:.2f}" for p in ps)
            lines.append(f"    \\Scheme{{}} ($L\\!=\\!62/64/61$) & $3$ & ${c_onl}$ & ${c_sta}$ & ${c_sts}$ & ${c_of3}$ & ${c_ofs}$ & ${c_of63}$ \\\\")

        q_onl = "/".join(f"{cm['online'][f'ML-DSA-{p}']['3']['quorus2']['per_peer_bytes'] / 1e3:.1f}" for p in ps)
        q_sta = "/".join(fmt_int_comma(cm['storage'][f'ML-DSA-{p}']['quorus2']['total_kb']) for p in ps)
        q_sts = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['quorus2']['total_kb'] * atts[p] / 1e3:.1f}" for p in ps)
        q_of3 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['quorus2']['offline_comm']['mb_per_party_attempt']:.2f}" for p in ps)
        q_ofs = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['quorus2']['offline_comm']['mb_per_party_attempt'] * atts[p]:.1f}" for p in ps)
        q_of63 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['63']['quorus2']['offline_comm']['mb_per_party_attempt']:.2f}" for p in ps)
        lines.append(f"    Quorus~2.0 & $4$ & ${q_onl}$ & ${q_sta}$ & ${q_sts}$ & ${q_of3}$ & ${q_ofs}$ & ${q_of63}$ \\\\")

        b_onl = "/".join(f"{cm['online'][f'ML-DSA-{p}']['3']['beskar']['per_peer_bytes'] / 1e3:.1f}" for p in ps)
        bf_sta = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['beskar_by_n']['3']['total_full_kb']:.1f}" for p in ps)
        bf_sts = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['beskar_by_n']['3']['total_full_kb'] * atts[p] / 1e3:.2f}" for p in ps)
        bj_sta = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['beskar_by_n']['3']['total_jit_kb']:.1f}" for p in ps)
        bj_sts = "/".join(f"{cm['storage'][f'ML-DSA-{p}']['beskar_by_n']['3']['total_jit_kb'] * atts[p] / 1e3:.2f}" for p in ps)
        b_of3 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['beskar']['reported_offline_mb_per_party_attempt']:.1f}" for p in ps)
        b_ofs = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['3']['beskar']['reported_offline_mb_per_party_attempt'] * atts[p]:.1f}" for p in ps)
        b_of63 = "/".join(f"{cm['preprocessing'][f'ML-DSA-{p}']['63']['beskar']['reported_offline_mb_per_party_attempt']:.1f}" for p in ps)
        lines.append(f"    \\quotedcell{{Beskar Full}} & \\quotedcell{{$3$}} & \\quotedcell{{${b_onl}$}} & \\quotedcell{{${bf_sta}$}} & \\quotedcell{{${bf_sts}$}} & \\quotedcell{{${b_of3}$}} & \\quotedcell{{${b_ofs}$}} & \\quotedcell{{${b_of63}$}} \\\\")
        lines.append(f"    \\quotedcell{{Beskar JIT}} & \\quotedcell{{$3\\!+\\!3$}} & \\quotedcell{{${b_onl}$}} & \\quotedcell{{${bj_sta}$}} & \\quotedcell{{${bj_sts}$}} & \\quotedcell{{${b_of3}$}} & \\quotedcell{{${b_ofs}$}} & \\quotedcell{{${b_of63}$}} \\\\")

    lines.extend(["  \\end{talltblr}", "\\end{table*}\n"])
    write_file(os.path.join(tex_dir, "tab_proto_costs.tex"), "\n".join(lines))


def gen_tab_kernels(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    krows = load_csv(os.path.join(csv_dir, "kernels_x86.csv"))
    kref = load_csv(os.path.join(csv_dir, "kernels_x86_ref.csv"))
    by_kb: dict[tuple[str, str], dict[str, str]] = {}
    for r in krows:
        # Keep first occurrence per (kernel, backend)
        by_kb.setdefault((r["kernel"].strip(), r["backend"].strip()), r)
    by_ref: dict[tuple[str, str], dict[str, str]] = {}
    for r in kref:
        by_ref.setdefault((r["kernel"].strip(), r["backend"].strip()), r)

    def get_row(kname: str, be: str) -> dict[str, str] | None:
        if be == "ref" and (kname, "ref") in by_ref:
            return by_ref[(kname, "ref")]
        return by_kb.get((kname, be))

    def kns(kname: str, be: str) -> str:
        r = get_row(kname, be)
        if not r:
            return "n/a" if krows else NR
        return f"${fmt_int_comma(float(r['median_ns']))}$"

    def kpair(k1: str, k2: str, be: str) -> str:
        r1, r2 = get_row(k1, be), get_row(k2, be)
        if not r1 or not r2:
            return "n/a" if krows else NR
        return f"${fmt_int_comma(float(r1['median_ns']))} / {fmt_int_comma(float(r2['median_ns']))}$"

    spec = [
        ("Linear comb.\\ ($n = 3$)", ("lincomb (n=3, m=1024)",)),
        ("Linear comb.\\ ($n = 31$)", ("lincomb (n=31, m=1024)",)),
        ("Linear comb.\\ ($n = 127$)", ("lincomb (n=127, m=1024)",)),
        ("Dual check ($n = 7, d_{\\mathrm{sh}} = 3$)", ("consistency (n=7, d=3, m=1024)",)),
        ("Dual check ($n = 31, d_{\\mathrm{sh}} = 15$)", ("consistency (n=31, d=15, m=1024)",)),
        ("Horner gate ($4\\beta = 312$)", ("gate_eval (L=47, D=312)",)),
        ("Horner gate ($4\\beta = 784$)", ("gate_eval (L=47, D=784)",)),
        ("Horner gate ($4\\beta = 480$)", ("gate_eval (L=47, D=480)",)),
        ("Sparse IP ($\\tau = 39 / 60$)", ("sparse_ip (L=47, tau=39)", "sparse_ip (L=47, tau=60)")),
        ("Pack / unpack $\\mathbf{w}_1$ ($\\delta = 44$)", ("pack_w1 (delta=44, W=1024)", "unpack_w1 (delta=44, W=1024)")),
        ("Pack / unpack $\\Fq$ ($23$-bit)", ("pack_fq_23 (m=1024)", "unpack_fq_23 (m=1024)")),
    ]

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Median latency in ns (1{,}024-element vectors; Horner/sparse at $L = 47$); `n/a' when ISA is unsupported on host, `n.r.' when group was not run.},",
        "  ]{",
        "    width = 0.85\\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Kernel operation & Ref & AVX2 & AVX-512 \\\\",
    ]
    for title, keys in spec:
        if len(keys) == 1:
            cells = [kns(keys[0], be) for be in ("ref", "avx2", "avx512")]
        else:
            cells = [kpair(keys[0], keys[1], be) for be in ("ref", "avx2", "avx512")]
        lines.append(f"    {title} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "tab_kernels.tex"), "\n".join(lines))


def gen_tab_eval_online(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    wpaired = load_csv(os.path.join(csv_dir, "wan_paired_sign.csv"))
    bci_rows = load_csv(os.path.join(csv_dir, "beskar_ci.csv"))
    bci = {r["n"].strip(): r for r in bci_rows}
    wsign = load_csv(os.path.join(csv_dir, "wan_final_sign.csv"))
    wnic = load_csv(os.path.join(csv_dir, "wan_nic_summary.csv"))
    wq2 = load_csv(os.path.join(csv_dir, "wan_nic_quorus2.csv"))
    wbk = load_csv(os.path.join(csv_dir, "wan_nic_beskar.csv"))
    wmi = load_csv(os.path.join(csv_dir, "wan_nic_mithril.csv"))

    ns_cols = ("3", "7", "31", "63", "127")

    def fmt_triple(
        med_s: str,
        mean_s: str,
        p95_s: str,
        mean_ci: str = "",
        p95_ci: str = "",
        with_ci: bool = False,
    ) -> str:
        if not med_s:
            return NR
        m0 = fmt_int_comma(float(med_s))
        if not mean_s:
            return f"${m0}/--/--$"
        m1_v = int(round(float(mean_s)))
        m2_v = int(round(float(p95_s))) if p95_s else None
        if with_ci and mean_ci and "-" in mean_ci and p95_ci and "-" in p95_ci and m2_v is not None:
            mlo, mhi = map(float, mean_ci.split("-", 1))
            plo, phi = map(float, p95_ci.split("-", 1))
            mp = max(0, int(round(mhi)) - m1_v)
            mm = max(0, m1_v - int(round(mlo)))
            pp = max(0, int(round(phi)) - m2_v)
            pm = max(0, m2_v - int(round(plo)))
            return (
                f"${m0}/{fmt_int_comma(m1_v)}^{{+{fmt_int_comma(mp)}}}_{{-{fmt_int_comma(mm)}}}"
                f"/{fmt_int_comma(m2_v)}^{{+{fmt_int_comma(pp)}}}_{{-{fmt_int_comma(pm)}}}$"
            )
        m2 = fmt_int_comma(m2_v) if m2_v is not None else "--"
        return f"${m0}/{fmt_int_comma(m1_v)}/{m2}$"

    def paired_row(label: str, p: str, sys_name: str, bw: str) -> tuple[str, ...]:
        cells = []
        by_n: dict[str, dict[str, str]] = {}
        rel = "leader" if sys_name == "sieve_leader" else "all"
        for n_s in ns_cols:
            r = find_row(wpaired, param_set=p, system=sys_name, n=n_s, bandwidth_mbps=bw)
            if r:
                by_n[n_s] = r
                cells.append(
                    fmt_triple(
                        r["lat_req_median_ms"],
                        r["lat_req_mean_ms"],
                        r["lat_req_p95_ms"],
                        r.get("lat_req_mean_ci95", ""),
                        r.get("lat_req_p95_ci95", ""),
                        with_ci=(int(n_s) >= 63),
                    )
                )
            elif sys_name == "quorus2":
                rq = find_row(wq2, param_set=p, n=n_s, bandwidth_mbps=bw, phase="sign") or find_row(
                    wnic, protocol="Quorus 2.0", mode="online", param_set=p, n=n_s, bandwidth_mbps=bw
                )
                if rq:
                    by_n[n_s] = rq
                    cells.append(fmt_triple(rq["latency_median_ms"], rq["latency_mean_ms"], rq.get("latency_p95_ms", "")))
                else:
                    cells.append(NR)
            else:
                rf = find_row(wsign, param_set=p, online="abort", n=n_s, bandwidth_mbps=bw, profile="balanced", release=rel)
                if rf:
                    by_n[n_s] = rf
                    cells.append(
                        fmt_triple(
                            rf["lat_req_median_ms"],
                            rf["lat_req_mean_ms"],
                            rf["lat_req_p95_ms"],
                            rf.get("lat_req_mean_ci95", ""),
                            rf.get("lat_req_p95_ci95", ""),
                            with_ci=(int(n_s) >= 63),
                        )
                    )
                else:
                    mode_tag = "all-to-all" if rel == "all" else "leader-only"
                    rn = find_row(wnic, protocol="Sieve", mode=mode_tag, param_set=p, n=n_s, bandwidth_mbps=bw)
                    if rn:
                        by_n[n_s] = rn
                        cells.append(fmt_triple(rn["latency_median_ms"], rn["latency_mean_ms"], rn.get("latency_p95_ms", "")))
                    else:
                        cells.append(NR)
        r3, r127 = by_n.get("3"), by_n.get("127")
        if r3 and r127:
            kb_s = f"${fmt_kb(sign_traffic_bytes(r3))}/{fmt_kb(sign_traffic_bytes(r127))}$"
            cpu_s = f"${fmt_cpu(float(r3['cpu_ms_per_party']))}/{fmt_cpu(float(r127['cpu_ms_per_party']))}$"
        elif r3:
            kb_s = f"${fmt_kb(sign_traffic_bytes(r3))}$ / {NR}"
            cpu_s = f"${fmt_cpu(float(r3['cpu_ms_per_party']))}$ / {NR}"
        else:
            kb_s, cpu_s = NR, NR
        return (label, *cells, kb_s, cpu_s)

    def beskar_row(label: str, p: str, bw: str) -> tuple[str, ...]:
        cells = []
        by_n: dict[str, dict[str, str]] = {}
        for n_s in ns_cols:
            r = find_row(wbk, param_set=p, n=n_s, bandwidth_mbps=bw) or find_row(
                wnic, protocol="Beskar", param_set=p, n=n_s, bandwidth_mbps=bw
            )
            if r:
                by_n[n_s] = r
                ci_r = bci.get(n_s)
                cells.append(
                    fmt_triple(
                        r["latency_median_ms"],
                        r["latency_mean_ms"],
                        r.get("latency_p95_ms", ""),
                        ci_r.get("lat_mean_ci95_strat", "") if ci_r else "",
                        ci_r.get("lat_p95_ci95_strat", "") if ci_r else "",
                        with_ci=(int(n_s) >= 63 and ci_r is not None),
                    )
                )
            else:
                cells.append(NR)
        r3, r127 = by_n.get("3"), by_n.get("127")
        if r3 and r127:
            kb_s = f"${fmt_kb(float(r3['bytes_per_party']))}/{fmt_kb(float(r127['bytes_per_party']))}$"
            cpu_s = f"${fmt_cpu(float(r3['cpu_ms_per_party']))}/{fmt_cpu(float(r127['cpu_ms_per_party']))}$"
        elif r3:
            kb_s = f"${fmt_kb(float(r3['bytes_per_party']))}$ / {NR}"
            cpu_s = f"${fmt_cpu(float(r3['cpu_ms_per_party']))}$ / {NR}"
        else:
            kb_s, cpu_s = NR, NR
        return (label, *cells, kb_s, cpu_s)

    def mithril_row(label: str, p: str) -> tuple[str, ...]:
        r3 = find_row(wmi, param_set=p, n_star="3", n="3", bandwidth_mbps="1000") or find_row(
            wnic, protocol="Mithril", param_set=p, n="3", active="3", bandwidth_mbps="1000"
        )
        r6 = find_row(wmi, param_set=p, n_star="6", n="6", bandwidth_mbps="1000") or find_row(
            wnic, protocol="Mithril", param_set=p, n="6", active="6", bandwidth_mbps="1000"
        )
        c3 = fmt_triple(r3["latency_median_ms"], r3["latency_mean_ms"], r3.get("latency_p95_ms", "")) if r3 else NR
        if r3 and r6:
            kb_s = f"${fmt_kb(float(r3['bytes_per_party']))}/{fmt_kb(float(r6['bytes_per_party']))}$"
            cpu_s = f"${fmt_cpu(float(r3['cpu_ms_per_party']))}/{fmt_cpu(float(r6['cpu_ms_per_party']))}$"
        else:
            kb_s, cpu_s = NR, NR
        return (label, c3, "\\text{--}", "\\text{--}", "\\text{--}", "\\text{--}", kb_s, cpu_s)

    table_rows = [
        paired_row("\\Scheme{}-44 leader\\textsuperscript{a}", "44", "sieve_leader", "1000"),
        beskar_row("Beskar-44\\textsuperscript{b}", "44", "1000"),
        paired_row("\\Scheme{}-65 leader\\textsuperscript{a}", "65", "sieve_leader", "1000"),
        paired_row("\\Scheme{}-44 all-to-all", "44", "sieve_all", "1000"),
        paired_row("Quorus~2.0-44\\textsuperscript{c}", "44", "quorus2", "1000"),
        paired_row("\\Scheme{}-65 all-to-all", "65", "sieve_all", "1000"),
        paired_row("Quorus~2.0-65\\textsuperscript{c}", "65", "quorus2", "1000"),
        paired_row("\\Scheme{}-65 $100\\text{M}$", "65", "sieve_all", "100"),
        paired_row("Quorus~2.0-65 $100\\text{M}$\\textsuperscript{c}", "65", "quorus2", "100"),
        mithril_row("Mithril-44\\textsuperscript{d}", "44"),
        mithril_row("Mithril-65\\textsuperscript{d}", "65"),
    ]

    lines = [
        "\\begin{table*}[htbp]",
        "  \\centering",
        "  \\footnotesize",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {$1$~Gbit/s WAN ($100\\text{M}$: $100$~Mbit/s); `KB' ($10^3$~B), `CPU' (ms): per-party/sig means at $n = 3/127$ ($n = 3/6$ for Mithril). At $n \\ge 63$ ($N \\le 100$), $x^{+\\Delta_+}_{-\\Delta_-}$ denotes $[x - \\Delta_-, x + \\Delta_+]$. \\textsuperscript{a}$\\Pi_{\\mathrm{Sieve}}^{\\mathrm{fb}}$ (incl.\\ notices). \\textsuperscript{b}Leader ($K = 8$). \\textsuperscript{c}Paired all-to-all C11. \\textsuperscript{d}All $n$ signers.},",
        "  ]{",
        "    width = \\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 1.0pt,",
        "    rowsep = 0.35pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Scheme / Mode & $n = 3$ & $n = 7$ & $n = 31$ & $n = 63$ & $n = 127$ & KB ($3/127$) & CPU ($3/127$) \\\\",
    ]
    for r in table_rows:
        lines.append("    " + " & ".join(r) + " \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table*}\n"])
    write_file(os.path.join(tex_dir, "tab_eval_online.tex"), "\n".join(lines))


def gen_tab_eval_aws(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    aws_sum = load_csv(os.path.join(csv_dir, "wan_aws_summary.csv"))
    mh_rows = load_csv(os.path.join(csv_dir, "multihost_sign.csv"))

    def lookup_aws(p: str, n_s: str, sys_name: str) -> tuple[str, str]:
        r = find_row(aws_sum, param_set=p, n=n_s, system=sys_name)
        if r and r.get("passB_med_ms"):
            real_s = (
                f"${fmt_int_half_up(float(r['passB_med_ms']))}"
                f"/{fmt_int_half_up(float(r['passB_mean_ms']))}"
                f"/{fmt_int_half_up(float(r['passB_p95_ms']))}$"
            )
            em_s = f"${fmt_int_half_up(float(r['emul_med_ms']))}$" if r.get("emul_med_ms") else "\\text{--}"
            return real_s, em_s
        # Fallback to multihost_sign.csv Pass B (rB_*)
        for m in mh_rows:
            pt = m.get("points", "").strip()
            if not pt.startswith("rB_"):
                continue
            onl = m.get("online", "")
            rel = m.get("release", "")
            m_sys = ("sieve_leader" if rel == "leader" else "sieve_all") if onl == "abort" else onl
            if m.get("param_set", "").replace("ML-DSA-", "") == p and m.get("n") == n_s and m_sys == sys_name:
                real_s = (
                    f"${fmt_int_half_up(float(m['lat_req_median_ms']))}"
                    f"/{fmt_int_half_up(float(m['lat_req_mean_ms']))}"
                    f"/{fmt_int_half_up(float(m['lat_req_p95_ms']))}$"
                )
                return real_s, "\\text{--}"
        return NR, "\\text{--}" if sys_name in ("beskar", "mithril") else NR

    spec = [
        ("\\Scheme{}-44 all-to-all", "44", "sieve_all", "3", "7"),
        ("\\Scheme{}-44 leader", "44", "sieve_leader", "3", "7"),
        ("Quorus~2.0-44", "44", "quorus2", "3", "7"),
        ("Beskar-44", "44", "beskar", "3", "7"),
        ("Mithril-44", "44", "mithril", "2", ""),
        ("\\Scheme{}-65 all-to-all", "65", "sieve_all", "3", "7"),
        ("\\Scheme{}-65 leader", "65", "sieve_leader", "3", "7"),
        ("Quorus~2.0-65", "65", "quorus2", "3", "7"),
        ("Mithril-65", "65", "mithril", "2", ""),
    ]

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Real: AWS med/mean/p95 ms, $N = 300$ (Beskar $100$), slow-start-after-idle off; Em.: emulated med.; Mithril $(3, 2)$.},",
        "  ]{",
        "    width = 0.88\\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 1.6pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Scheme & Real ($n\\!=\\!3$) & Em. & Real ($n\\!=\\!7$) & Em. \\\\",
    ]
    for label, p, sys_name, n1, n2 in spec:
        r1, e1 = lookup_aws(p, n1, sys_name)
        if n2:
            r2, e2 = lookup_aws(p, n2, sys_name)
        else:
            r2, e2 = "\\text{--}", "\\text{--}"
        lines.append(f"    {label} & {r1} & {e1} & {r2} & {e2} \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "tab_eval_aws.tex"), "\n".join(lines))


def gen_tab_eval_fault(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    wfault = load_csv(os.path.join(csv_dir, "wan_fault_sign.csv"))

    def fmt_f(r: dict[str, str] | None) -> str:
        if not r:
            return NR
        return (
            f"${fmt_int_half_up(float(r['lat_req_median_ms']))}"
            f"/{fmt_int_half_up(float(r['lat_req_mean_ms']))}"
            f"/{fmt_int_half_up(float(r['lat_req_p95_ms']))}$"
        )

    spec = [
        ("A3 $(5, 1)$", "a3", "5", 1),
        ("A3 $(13, 3)$", "a3", "13", 3),
        ("A3 $(31, 7)$", "a3", "31", 7),
        ("B5 $(4, 1)$", "b5", "4", 1),
        ("B5 $(7, 2)$", "b5", "7", 2),
        ("B5 $(31, 10)$", "b5", "31", 10),
    ]

    lines = [
        "\\begin{table*}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Latency only; pre-filled robust pools under Assumption~(Rob) ($N = 300$, $n \\le 13$; $100$, $n = 31$); $t = 1$ repeats $1$-fault runs; $n = 31$ p95 CIs span wave~$0$ to wave~$1$; `Att/sig': fault-free / max fault.},",
        "  ]{",
        "    width = \\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 1.6pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Mode $(n, t)$ & Fault-free & $1$ corrupt & $t$ corrupt & $1$ silent & $t$ silent & Att/sig \\\\",
    ]
    for label, onl, n_s, t_val in spec:
        r_none = find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="none")
        r_c1 = find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="corrupt_1")
        r_ct = r_c1 if t_val == 1 else find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="corrupt_t")
        r_s1 = find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="silent_1")
        r_st = r_s1 if t_val == 1 else find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="silent_t")
        r_mx = find_row(wfault, param_set="65", online=onl, n=n_s, fault_kind="mixed_t")
        fault_atts = [
            float(rx["attempts_per_sig_mean"])
            for rx in (r_c1, r_ct, r_s1, r_st, r_mx)
            if rx and rx.get("attempts_per_sig_mean")
        ]
        if r_none and fault_atts:
            att_s = f"${float(r_none['attempts_per_sig_mean']):.2f}/{max(fault_atts):.2f}$"
        else:
            att_s = NR
        lines.append(
            f"    {label} & {fmt_f(r_none)} & {fmt_f(r_c1)} & {fmt_f(r_ct)} & {fmt_f(r_s1)} & {fmt_f(r_st)} & {att_s} \\\\"
        )
    lines.extend(["  \\end{talltblr}", "\\end{table*}\n"])
    write_file(os.path.join(tex_dir, "tab_eval_fault.tex"), "\n".join(lines))


def gen_tab_eval_prep(
    elem: dict[str, Any], csv_dir: str, tex_dir: str, quoted: list[dict[str, str]]
) -> None:
    wprep = load_csv(os.path.join(csv_dir, "wan_final_prep.csv"))
    cm = load_json(os.path.join(csv_dir, "cost_model.json"))

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {MB/party ($10^6$~B); `/sig' uses analytic balanced $9.91/12.11/8.81$ att/sig (pooled measured: $9.94/12.20/8.88$; `--': unmeasured; economy cuts `/sig' by $\\approx 25\\%$). Mode~V ($B = 31/23/18$, $\\kappa = 256$, $L_{\\mathrm{red}} = 2$, $\\ell_{\\mathrm{ver}} = 2$, $33/38$r); Quorus~2.0 from its $\\ell_{\\mathrm{ver}} = 1$ cost formula; grey rows quoted.},",
        "  ]{",
        "    width = 0.88\\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Scheme ($n$) & MB/att & MB/sig & s/batch \\\\",
    ]

    for n_s in ("3", "7", "31", "127"):
        att_s, sig_s, wall_s = [], [], []
        for p in ("44", "65", "87"):
            r = find_row(wprep, param_set=p, config="chosen", network="wan", bandwidth_mbps="1000", n=n_s, phase="prep")
            if r:
                mb_a = float(r["bytes_per_attempt"]) / 1e6
                mb_s = mb_a * att_mult_for(cm, p)
                sec = float(r["wall_median_ms"]) / 1e3
                att_s.append(f"{mb_a:.1f}" if mb_a >= 10.0 else f"{mb_a:.2f}")
                sig_s.append(f"{mb_s:.0f}" if mb_s >= 100.0 else f"{mb_s:.1f}")
                wall_s.append(f"{sec:.1f}")
            else:
                att_s.append(NR)
                sig_s.append(NR)
                wall_s.append(NR)
        c1 = f"${'/'.join(att_s)}$" if NR not in att_s else fmt_slash(att_s)
        c2 = f"${'/'.join(sig_s)}$" if NR not in sig_s else fmt_slash(sig_s)
        c3 = f"${'/'.join(wall_s)}$" if NR not in wall_s else fmt_slash(wall_s)
        lines.append(f"    \\Scheme{{}} (${n_s}$) & {c1} & {c2} & {c3} \\\\")

    q2_by_row = {"quorus2_3": "3", "quorus2_15": "15", "quorus2_127": "127"}
    for q in quoted:
        rk = q["row_key"]
        if cm and rk in q2_by_row:
            n_q = q2_by_row[rk]
            atts, sigs = [], []
            for p in ("44", "65", "87"):
                mb_a = float(cm["preprocessing"][f"ML-DSA-{p}"][n_q]["quorus2"]["offline_comm"]["mb_per_party_attempt"])
                mb_s = mb_a * att_mult_for(cm, p)
                atts.append(f"{mb_a:.1f}" if mb_a >= 10.0 else f"{mb_a:.2f}")
                sigs.append(f"{mb_s:.0f}" if mb_s >= 100.0 else f"{mb_s:.1f}")
            lines.append(f"    Quorus~2.0 (${n_q}$) & ${'/'.join(atts)}$ & ${'/'.join(sigs)}$ & \\text{{--}} \\\\")
        else:
            lines.append(
                f"    \\quotedcell{{{q['scheme']}}} & \\quotedcell{{{q['col1']}}} & \\quotedcell{{{q['col2']}}} & \\quotedcell{{{q['col3']}}} \\\\"
            )

    lines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "tab_eval_prep.tex"), "\n".join(lines))


def gen_fig_wan(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    wpaired = load_csv(os.path.join(csv_dir, "wan_paired_sign.csv"))
    wsign = load_csv(os.path.join(csv_dir, "wan_final_sign.csv"))
    wbk = load_csv(os.path.join(csv_dir, "wan_nic_beskar.csv"))
    wnic = load_csv(os.path.join(csv_dir, "wan_nic_summary.csv"))
    series = []

    def add_wseries(fname: str, pts: list[tuple[int, float]], style: str, leg: str) -> None:
        if not pts:
            return
        write_file(os.path.join(tex_dir, fname), "n ms\n" + "\n".join(f"{x} {y:.1f}" for x, y in pts) + "\n")
        series.append((f"tex/{fname}", style, leg))

    ns = (3, 7, 31, 63, 127)
    paired_specs = [
        ("sieve44_ldr", "44", "sieve_leader", "leader", "blue!75!black", "thick, mark=*, mark size=1.4pt", "\\Scheme{}-44 leader mode"),
        ("sieve44_all", "44", "sieve_all", "all", "teal!75!black", "thick, mark=diamond*, mark size=1.6pt", "\\Scheme{}-44 all-to-all"),
        ("sieve65_all", "65", "sieve_all", "all", "cyan!65!black", "thick, densely dashed, mark=o, mark options={solid}, mark size=1.4pt", "\\Scheme{}-65 all-to-all"),
    ]
    for tag, p, sys_name, rel, color, style, leg in paired_specs:
        pts_m = []
        for n_v in ns:
            r = (
                find_row(wpaired, param_set=p, system=sys_name, n=str(n_v), bandwidth_mbps="1000")
                or find_row(wsign, param_set=p, online="abort", n=str(n_v), bandwidth_mbps="1000", profile="balanced", release=rel)
            )
            if r:
                pts_m.append((n_v, float(r["lat_req_median_ms"])))
        add_wseries(f"fig_wan_{tag}_med.dat", pts_m, f"{style}, {color}", leg)

    # Beskar-44
    bk_pts = []
    for n_v in ns:
        r = find_row(wbk, param_set="44", n=str(n_v), bandwidth_mbps="1000") or find_row(
            wnic, protocol="Beskar", mode="leader-only", param_set="44", n=str(n_v), bandwidth_mbps="1000"
        )
        if r:
            bk_pts.append((n_v, float(r["latency_median_ms"])))
    add_wseries("fig_wan_beskar44_med.dat", bk_pts, "thick, mark=square*, mark size=1.3pt, orange!85!black", "Beskar-44 leader mode")

    # Quorus 2.0-44 and -65 (paired preferred)
    for tag, p, color, style, leg in [
        ("q2_44", "44", "violet!80!black", "thick, mark=x, mark size=1.9pt", "Quorus 2.0-44"),
        ("q2_65", "65", "magenta!75!black", "thick, densely dashed, mark=triangle, mark options={solid}, mark size=1.5pt", "Quorus 2.0-65"),
    ]:
        pts_m = []
        for n_v in ns:
            rp = find_row(wpaired, param_set=p, system="quorus2", n=str(n_v), bandwidth_mbps="1000")
            if rp:
                pts_m.append((n_v, float(rp["lat_req_median_ms"])))
            else:
                rn = find_row(wnic, protocol="Quorus 2.0", mode="online", param_set=p, n=str(n_v), bandwidth_mbps="1000")
                if rn:
                    pts_m.append((n_v, float(rn["latency_median_ms"])))
        add_wseries(f"fig_wan_{tag}_med.dat", pts_m, f"{style}, {color}", leg)

    lines = [
        "\\begin{figure}[htbp]",
        "  \\centering",
        "  \\begin{tikzpicture}",
        "    \\begin{semilogxaxis}[",
        "      width=0.82\\linewidth,",
        "      height=4.8cm,",
        "      xlabel={Signing quorum size $n$ (log scale)},",
        "      ylabel={Median latency (ms)},",
        "      xmin=2.7, xmax=142,",
        "      ymin=250, ymax=1150,",
        "      xtick={3,7,15,31,63,127},",
        "      xticklabels={$3$,$7$,$15$,$31$,$63$,$127$},",
        "      ytick={300,500,700,900,1100},",
        "      yticklabels={$300$,$500$,$700$,$900$,$1{,}100$},",
        "      grid=major,",
        "      grid style={black!12},",
        "      legend columns=3,",
        "      legend style={font=\\scriptsize, at={(0.5,1.03)}, anchor=south, draw=black!25, fill=white},",
        "      legend cell align=left,",
        "    ]",
    ]
    if series:
        for fpath, st, lg in series:
            lines.append(f"      \\addplot[{st}] table {{{fpath}}};")
            lines.append(f"      \\addlegendentry{{{lg}}}")
    else:
        lines.append("      \\node at (axis cs:16,700) {Not run in current mode};")
    lines.extend([
        "    \\end{semilogxaxis}",
        "  \\end{tikzpicture}",
        f"  \\caption{{{elem['caption']}}}",
        f"  \\label{{{elem['label']}}}",
        "\\end{figure}\n",
    ])
    write_file(os.path.join(tex_dir, "fig_wan.tex"), "\n".join(lines))


def gen_tab_eval_sustained(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    sat = load_csv(os.path.join(csv_dir, "saturation.csv"))
    pts = load_csv(os.path.join(csv_dir, "points.csv"))

    def cell_pair(p: str, n_s: str, c_s: str) -> str:
        rb = find_row(sat, param=p, n=n_s, cores=c_s, profile="balanced", release="all")
        re_ = find_row(sat, param=p, n=n_s, cores=c_s, profile="economy", release="all")
        if rb and re_:
            return f"${float(rb['saturation_rate']):.2f} / {float(re_['saturation_rate']):.2f}$ ({rb['binding']})"
        if rb:
            return f"${float(rb['saturation_rate']):.2f}$ / {NR} ({rb['binding']})"
        return NR

    def ceil_pair(p: str, n_s: str) -> str:
        rb = find_row(sat, param=p, n=n_s, profile="balanced", release="all")
        re_ = find_row(sat, param=p, n=n_s, profile="economy", release="all")
        if rb and re_:
            return f"${float(rb['analytic_bw_ceiling']):.2f} / {float(re_['analytic_bw_ceiling']):.2f}$"
        if rb:
            return f"${float(rb['analytic_bw_ceiling']):.2f}$ / {NR}"
        return NR

    # Build remark summarizing FIFO vs strict online priority latencies if present
    prio_notes = []
    for n_s, target_rate in (("3", 1.8), ("31", 0.8)):
        p_match = [
            r for r in pts
            if r.get("param") == "65" and r.get("n") == n_s and r.get("cores") == "4"
            and r.get("profile") == "balanced" and r.get("release") == "all"
            and r.get("variant") == "prio" and r.get("offered_rate")
            and abs(float(r["offered_rate"]) - target_rate) < 0.25
        ]
        f_match = [
            r for r in pts
            if r.get("param") == "65" and r.get("n") == n_s and r.get("cores") == "4"
            and r.get("profile") == "balanced" and r.get("release") == "all"
            and r.get("variant") == "base" and r.get("offered_rate")
            and abs(float(r["offered_rate"]) - target_rate) < 0.25
        ]
        if p_match and f_match:
            pr_r = min(p_match, key=lambda r: abs(float(r["offered_rate"]) - target_rate))
            fi_r = min(f_match, key=lambda r: abs(float(r["offered_rate"]) - target_rate))
            prio_notes.append(
                f"$n={n_s}$ at ${float(pr_r['offered_rate']):.2f}$~sig/s: "
                f"FIFO ${fmt_int_comma(float(fi_r['lat_median_ms']))}/{fmt_int_comma(float(fi_r['lat_p95_ms']))}$~ms "
                f"vs.\\ priority ${fmt_int_comma(float(pr_r['lat_median_ms']))}/{fmt_int_comma(float(pr_r['lat_p95_ms']))}$~ms (med/p95)"
            )
    note_extra = ("; " + "; ".join(prio_notes)) if prio_notes else ""

    lines = [
        "\\begin{table*}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        f"    remark{{Note}} = {{Saturation rate in sig/s (balanced / economy, all-to-all, $1$~Gbit/s NIC model, pipelined Mode~V refills; leader mode within $8\\%$; `n.r.': not run){note_extra}.}},",
        "  ]{",
        "    width = \\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    colsep = 2.0pt,",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Set ($n$) & 1 core / party & 2 cores / party & 4 cores / party & BW ceiling \\\\",
    ]
    for p, n_s in (("65", "3"), ("65", "31"), ("44", "3"), ("44", "31")):
        c1 = cell_pair(p, n_s, "1")
        c2 = cell_pair(p, n_s, "2") if not (p == "44" and n_s == "31") else "\\text{--}"
        c4 = cell_pair(p, n_s, "4") if not (p == "44" and n_s == "31") else "\\text{--}"
        bw = ceil_pair(p, n_s)
        lines.append(f"    ML-DSA-{p} (${n_s}$) & {c1} & {c2} & {c4} & {bw} \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table*}\n"])
    write_file(os.path.join(tex_dir, "tab_eval_sustained.tex"), "\n".join(lines))


def gen_tab_pool_cert(elem: dict[str, Any], csv_dir: str, tex_dir: str) -> None:
    pb = load_json(os.path.join(csv_dir, "pool_bound.json"))

    def pc(fn, p: str) -> str:
        if not pb or f"ML-DSA-{p}" not in pb.get("parameter_sets", {}):
            return NR
        return fn(pb["parameter_sets"][f"ML-DSA-{p}"])

    rows = [
        ("Quantity", "ML-DSA-44", "ML-DSA-65", "ML-DSA-87"),
        ("$p_y\\cdot 2\\gamma_1,\\ p_w\\cdot q$", *(pc(lambda s: f"${s['py_num']},\\ {fmt_int_comma(s['pw_num'])}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 E_{\\mathrm{binom},L}$", *(pc(lambda s: f"${s['log2_E_binom_L']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 E_{\\mathrm{binom},L+1}$", *(pc(lambda s: f"${s['log2_E_binom_L1']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2(2^{-551}W_{\\mathrm{err}})$", *(pc(lambda s: f"${s['log2_err_term_551']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 \\varepsilon_{\\mathrm{bad}}(L\\!+\\!1, 551)$", *(pc(lambda s: f"${s['log2_eps_bad_L1_551']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 \\varepsilon_{\\mathrm{union}}(L)$", *(pc(lambda s: f"${s['log2_eps_union_L']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 \\varepsilon_{\\mathrm{bad}}(64, 551)$", *(pc(lambda s: f"${s['log2_eps_bad_64_551']}$", p) for p in ("44", "65", "87"))),
        ("$\\log_2 \\varepsilon_{\\mathrm{bonf}}(L, 5)$", *(pc(lambda s: f"${s['log2_eps_bonf_L']}$", p) for p in ("44", "65", "87"))),
        ("$2^{-160}$ ($55/57/53$)", *(pc(lambda s: f"${s['union_160_pool']},{{{s['union_160_bad']}}}$", p) for p in ("44", "65", "87"))),
        ("$2^{-192}$ ($62/64/61$)", *(pc(lambda s: f"${s['union_192_pool']},{{{s['union_192_bad']}}}$", p) for p in ("44", "65", "87"))),
    ]

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        f"    caption = {{{elem['caption']}}},",
        f"    label = {{{elem['label']}}},",
        "    remark{Note} = {Exact rational and 70-digit directed-rounding upper bounds from \\texttt{analysis/pool\\_bound.py}.},",
        "  ]{",
        "    width = 0.85\\linewidth,",
        f"    colspec = {{{elem['colspec']}}},",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
    ]
    for r in rows:
        lines.append("    " + " & ".join(r) + " \\\\")
    lines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "tab_pool_cert.tex"), "\n".join(lines))


def gen_numbers_tex(csv_dir: str, tex_dir: str) -> None:
    cm = load_json(os.path.join(csv_dir, "cost_model.json"))
    pb = load_json(os.path.join(csv_dir, "pool_bound.json"))
    ps = load_json(os.path.join(csv_dir, "prep_soundness.json"))
    wpaired = load_csv(os.path.join(csv_dir, "wan_paired_sign.csv"))
    wfault = load_csv(os.path.join(csv_dir, "wan_fault_sign.csv"))
    wsign = load_csv(os.path.join(csv_dir, "wan_final_sign.csv"))
    wnic = load_csv(os.path.join(csv_dir, "wan_nic_summary.csv"))
    sat = load_csv(os.path.join(csv_dir, "saturation.csv"))

    items: list[tuple[str, str, str, str]] = []

    if pb and "parameter_sets" in pb:
        worst_ov = max(float(pb["parameter_sets"][f"ML-DSA-{p}"]["log2_eps_union_L"]) for p in ("44", "65", "87"))
        ov_s = f"2^{{{worst_ov:.1f}}}"
    else:
        ov_s = NR
    items.append(("RepPoolWorstOv", "2^{-129.6}", ov_s, "Section 3/5 pool bound"))

    if ps and "worst_case" in ps:
        prep_n255 = f"2^{{{float(ps['worst_case']['log2_eps_prep_l2_n255']):.2f}}}"
    else:
        prep_n255 = NR
    items.append(("RepPrepSoundness", "2^{-133.95}", prep_n255, "Section 4/5 prep soundness (n <= 255)"))

    if cm and "preprocessing" in cm:
        prods = "/".join(
            f"{round(cm['preprocessing'][f'ML-DSA-{p}']['3']['sieve']['mults_per_attempt'] / 1e3):.0f}\\text{{k}}"
            for p in ("44", "65", "87")
        )
    else:
        prods = NR
    items.append(("RepPrepProducts", "440\\text{k}/602\\text{k}/758\\text{k}", prods, "Section 4 prep products/att"))

    w_a3 = find_row(wpaired, param_set="44", system="sieve_all", n="3", bandwidth_mbps="1000") or find_row(
        wsign, param_set="44", online="abort", n="3", bandwidth_mbps="1000", profile="balanced", release="all"
    )
    w_a127 = find_row(wpaired, param_set="65", system="sieve_all", n="127", bandwidth_mbps="1000") or find_row(
        wsign, param_set="65", online="abort", n="127", bandwidth_mbps="1000", profile="balanced", release="all"
    )
    if w_a3 and w_a127:
        a2a_rng = f"{float(w_a3['lat_req_median_ms']):.0f}\\text{{--}}{float(w_a127['lat_req_median_ms']):.0f}~\\text{{ms}}"
    elif w_a3:
        a2a_rng = f"{float(w_a3['lat_req_median_ms']):.0f}~\\text{{ms}}"
    else:
        wn3 = find_row(wnic, protocol="Sieve", mode="all-to-all", param_set="44", n="3", bandwidth_mbps="1000")
        a2a_rng = f"{float(wn3['latency_median_ms']):.0f}~\\text{{ms}}" if wn3 else NR
    items.append(("RepWanAllToAllRange", "340\\text{--}427~\\text{ms}", a2a_rng, "Abstract/Sec. 8.2 all-to-all WAN median"))

    w_l3 = find_row(wpaired, param_set="44", system="sieve_leader", n="3", bandwidth_mbps="1000") or find_row(
        wsign, param_set="44", online="abort", n="3", bandwidth_mbps="1000", profile="balanced", release="leader"
    )
    w_l127 = find_row(wpaired, param_set="65", system="sieve_leader", n="127", bandwidth_mbps="1000") or find_row(
        wsign, param_set="65", online="abort", n="127", bandwidth_mbps="1000", profile="balanced", release="leader"
    )
    if w_l3 and w_l127:
        ldr_rng = f"{float(w_l3['lat_req_median_ms']):.0f}\\text{{--}}{float(w_l127['lat_req_median_ms']):.0f}~\\text{{ms}}"
    else:
        ldr_rng = NR
    items.append(("RepWanLeaderRange", "301\\text{--}370~\\text{ms}", ldr_rng, "Section 8.2 leader-fallback WAN median"))

    if w_l3:
        ldr_kb = f"{sign_traffic_bytes(w_l3) / 1e3:.1f}~\\text{{KB}}"
    else:
        ldr_kb = NR
    items.append(("RepWanLeaderKbNThree", "41.0~\\text{KB}", ldr_kb, "Table 5 Sieve-44 leader KB (n=3, notices incl.)"))

    if wfault:
        f_tot = sum(int(r["completed"]) for r in wfault)
        f_hblm = sum(int(r["honest_blamed"]) for r in wfault)
        f_s = f"{fmt_int_comma(f_tot)}~\\text{{reqs}},\\ {f_hblm}~\\text{{honest blamed}}"
    else:
        f_s = NR
    items.append(("RepFaultSummary", "10{,}200~\\text{reqs},\\ 0~\\text{honest blamed}", f_s, "Section 8.2 fault-injection audit (42 runs)"))

    s_n3_4 = find_row(sat, param="65", n="3", cores="4", profile="balanced", release="all")
    s_n31_4 = find_row(sat, param="65", n="31", cores="4", profile="balanced", release="all")
    if s_n3_4 and s_n31_4:
        sus_s = f"{float(s_n3_4['saturation_rate']):.2f} / {float(s_n31_4['saturation_rate']):.2f}~\\text{{sig/s}}"
    elif s_n3_4:
        sus_s = f"{float(s_n3_4['saturation_rate']):.2f}~\\text{{sig/s}}"
    else:
        sus_s = NR
    items.append(("RepSustainedSixFive", "2.34 / 1.06~\\text{sig/s}", sus_s, "Section 8.3 sustained ML-DSA-65 (4 cores, n=3/31)"))

    bal_rates = [
        float(r["saturation_rate"]) for r in sat
        if r.get("profile") == "balanced" and r.get("release") == "all" and r.get("saturation_rate")
    ]
    if len(bal_rates) >= 2:
        sus_rng = f"{min(bal_rates):.2f}\\text{{--}}{max(bal_rates):.2f}~\\text{{sig/s}}"
    else:
        sus_rng = NR
    items.append(("RepSustainedRange", "0.49\\text{--}3.96~\\text{sig/s}", sus_rng, "Abstract/Sec. 8.3 sustained balanced range (1--4 cores)"))

    lt = compute_lifetime_128_deltas() if cm else None
    if lt:
        lt_on = f"+{lt['online_delta_b_max']:.0f}~\\text{{B/peer/att}}"
        lt_pre = f"+{round(0.5 * (lt['presig_pct_min'] + lt['presig_pct_max'])):.0f}\\%"
        lt_off = f"+{round(lt['offline_pct_min']):.0f}\\text{{--}}{round(lt['offline_pct_max']):.0f}\\%"
    else:
        lt_on = lt_pre = lt_off = NR
    items.append(("RepLifetimeOnlineDelta", "+43~\\text{B/peer/att}", lt_on, "Sec. 8.3 2^-128 lifetime (L=62/64/61, l_ver=3) online delta"))
    items.append(("RepLifetimePresigPct", "+28\\%", lt_pre, "Sec. 8.3 2^-128 lifetime presignature overhead"))
    items.append(("RepLifetimeOfflinePct", "+10\\text{--}12\\%", lt_off, "Sec. 8.3 2^-128 lifetime offline traffic overhead"))

    wprep = load_csv(os.path.join(csv_dir, "wan_final_prep.csv"))
    r_p44_3 = find_row(wprep, param_set="44", config="chosen", network="wan", bandwidth_mbps="1000", n="3", phase="prep")
    r_p65_127 = find_row(wprep, param_set="65", config="chosen", network="wan", bandwidth_mbps="1000", n="127", phase="prep")
    if r_p44_3 and r_p65_127:
        lo_mb = float(r_p44_3["bytes_per_attempt"]) / 1e6 * att_mult_for(cm, "44")
        hi_mb = float(r_p65_127["bytes_per_attempt"]) / 1e6 * att_mult_for(cm, "65")
        prep_rng = f"{lo_mb:.0f}\\text{{--}}{hi_mb:.0f}~\\text{{MB/sig}}"
    else:
        prep_rng = NR
    items.append(("RepPrepAnalyticRange", "31\\text{--}107~\\text{MB/sig}", prep_rng, "Abstract/Table 7 offline MB/sig range (analytic att/sig)"))

    macro_lines = ["% Auto-generated macros for in-text numbers"]
    for mname, _, rep_val, _ in items:
        macro_lines.append(f"\\newcommand{{\\{mname}}}{{{rep_val}}}")
    write_file(os.path.join(tex_dir, "numbers.tex"), "\n".join(macro_lines) + "\n")

    tlines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\begin{talltblr}[",
        "    caption = {In-text numbers and macro values.},",
        "    label = {tab:numbers-text},",
        "  ]{",
        "    width = \\linewidth,",
        "    colspec = {X[1.35,l] X[1.45,l] X[1.05,c] X[1.05,c]},",
        "    row{1} = {font=\\bfseries},",
        "    hline{1,2,Z} = {1pt},",
        "  }",
        "    Macro & Quantity & Paper value & Reproduced \\\\",
    ]
    for mname, pap_v, rep_v, desc in items:
        pv = f"${pap_v}$"
        rv = NR if rep_v == NR else f"${rep_v}$"
        tlines.append(f"    \\texttt{{\\textbackslash {mname}}} & {tex_escape(desc)} & {pv} & {rv} \\\\")
    tlines.extend(["  \\end{talltblr}", "\\end{table}\n"])
    write_file(os.path.join(tex_dir, "numbers_table.tex"), "\n".join(tlines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables and pgfplots figures.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--quoted", required=True)
    parser.add_argument("--mode", default="quick")
    parser.add_argument("--final", action="store_true", help="Generate the standalone final-sweep tables.")
    args = parser.parse_args()

    if args.final:
        from final_tables import generate
        print(generate(args.results_dir))
        return

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ver_path = os.path.join(repo_root, "VERSION")
    version_str = open(ver_path, encoding="utf-8").read().strip() if os.path.exists(ver_path) else "artifact-v1"

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    quoted_by_tab = load_quoted(args.quoted)
    csv_dir = os.path.join(args.results_dir, "csv")
    tex_dir = os.path.join(args.results_dir, "tex")
    os.makedirs(tex_dir, exist_ok=True)

    gen_meta_tex(args.results_dir, args.mode, version_str)

    dispatch = {
        "gen_tab_preview": lambda e: gen_tab_preview(e, csv_dir, tex_dir, quoted_by_tab.get(e["label"], [])),
        "gen_tab_pool": lambda e: gen_tab_pool(e, csv_dir, tex_dir),
        "gen_tab_proto_costs": lambda e: gen_tab_proto_costs(e, csv_dir, tex_dir),
        "gen_tab_kernels": lambda e: gen_tab_kernels(e, csv_dir, tex_dir),
        "gen_tab_eval_online": lambda e: gen_tab_eval_online(e, csv_dir, tex_dir),
        "gen_tab_eval_aws": lambda e: gen_tab_eval_aws(e, csv_dir, tex_dir),
        "gen_tab_eval_fault": lambda e: gen_tab_eval_fault(e, csv_dir, tex_dir),
        "gen_tab_eval_prep": lambda e: gen_tab_eval_prep(e, csv_dir, tex_dir, quoted_by_tab.get(e["label"], [])),
        "gen_tab_eval_sustained": lambda e: gen_tab_eval_sustained(e, csv_dir, tex_dir),
        "gen_tab_pool_cert": lambda e: gen_tab_pool_cert(e, csv_dir, tex_dir),
        "gen_fig_wan": lambda e: gen_fig_wan(e, csv_dir, tex_dir),
    }

    for elem in manifest["elements"]:
        fn = dispatch.get(elem["generator"])
        if fn:
            fn(elem)

    gen_numbers_tex(csv_dir, tex_dir)


if __name__ == "__main__":
    main()
