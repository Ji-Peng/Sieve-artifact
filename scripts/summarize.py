#!/usr/bin/env python3
"""Generate Markdown and booktabs-free LaTeX summary tables from results CSVs.

Reads aggregated CSV files produced by scripts/run_eval.sh and emits three
tables in both Markdown and plain LaTeX tabular format:
  (a) Online signing latency per signature vs n at 0 / 25 / 50 / 100 ms
      one-way link delay.
  (b) Distributed preprocessing time and communication per attempt vs n.
  (c) Per-signature online communication bytes (per peer, total payload per
      party, and TCP wire bytes per party).

Uses only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from typing import Dict, List, Optional, Tuple


PARAM_ORDER = {"ML-DSA-44": 0, "ML-DSA-65": 1, "ML-DSA-87": 2}
DELAY_COLS = (0, 25, 50, 100)


def normalize_param(raw: str) -> str:
    s = raw.strip()
    if s in ("44", "65", "87"):
        return f"ML-DSA-{s}"
    return s


def load_rows(csv_paths: List[str]) -> List[Dict[str, str]]:
    dedup: Dict[Tuple[str, int, int, int, int, str], Dict[str, str]] = {}
    for path in csv_paths:
        with open(path, newline="", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                if "phase" not in row or "param_set" not in row:
                    continue
                pset = normalize_param(row["param_set"])
                row["param_set"] = pset
                key = (
                    pset,
                    int(row["n"]),
                    int(row["t"]),
                    int(row["kb"]),
                    int(row["delay_ms"]),
                    row["phase"].strip(),
                )
                dedup[key] = row
    return list(dedup.values())


def sort_quorum_keys(
    keys: List[Tuple[str, int, int, int]],
) -> List[Tuple[str, int, int, int]]:
    return sorted(
        keys,
        key=lambda x: (PARAM_ORDER.get(x[0], 99), x[0], x[1], x[2], x[3]),
    )


def render_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for idx, cell in enumerate(r):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)

    def fmt_row(cells: List[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            if idx == 0:
                parts.append(cell.ljust(widths[idx]))
            else:
                parts.append(cell.rjust(widths[idx]))
        return "| " + " | ".join(parts) + " |"

    sep_parts = []
    for idx, w in enumerate(widths):
        if idx == 0:
            sep_parts.append("-" * max(3, w))
        else:
            sep_parts.append("-" * max(2, w - 1) + ":")
    sep_line = "| " + " | ".join(sep_parts) + " |"

    lines = [fmt_row(headers), sep_line]
    for r in rows:
        lines.append(fmt_row(r))
    return "\n".join(lines)


def tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def render_latex_table(
    caption: str,
    label: str,
    col_spec: str,
    headers: List[str],
    rows: List[List[str]],
) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(headers) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines)


def build_table_a(
    rows: List[Dict[str, str]],
) -> Tuple[List[str], List[str], List[List[str]], List[List[str]]]:
    """(a) Online latency per signature vs n at 0 / 25 / 50 / 100 ms delay."""
    sign_map: Dict[Tuple[str, int, int, int], Dict[int, Dict[str, str]]] = {}
    for r in rows:
        if r["phase"].strip() != "sign":
            continue
        qkey = (r["param_set"], int(r["n"]), int(r["t"]), int(r["kb"]))
        d_ms = int(r["delay_ms"])
        sign_map.setdefault(qkey, {})[d_ms] = r

    md_headers = [
        "Parameter Set",
        "n",
        "t",
        "K",
        "0 ms (ms)",
        "25 ms (ms)",
        "50 ms (ms)",
        "100 ms (ms)",
    ]
    tex_headers = [
        "Param",
        "$n$",
        "$t$",
        "$K$",
        "0\\,ms",
        "25\\,ms",
        "50\\,ms",
        "100\\,ms",
    ]
    md_rows: List[List[str]] = []
    tex_rows: List[List[str]] = []

    for qkey in sort_quorum_keys(list(sign_map.keys())):
        pset, n_val, t_val, k_val = qkey
        by_delay = sign_map[qkey]
        md_cells = [pset, str(n_val), str(t_val), str(k_val)]
        tex_cells = [tex_escape(pset), str(n_val), str(t_val), str(k_val)]
        for d in DELAY_COLS:
            if d in by_delay:
                med = float(by_delay[d]["latency_median_ms"])
                val_str = f"{med:.2f}"
                md_cells.append(val_str)
                tex_cells.append(val_str)
            else:
                md_cells.append("--")
                tex_cells.append("--")
        md_rows.append(md_cells)
        tex_rows.append(tex_cells)

    return md_headers, tex_headers, md_rows, tex_rows


def build_table_b(
    rows: List[Dict[str, str]],
) -> Tuple[List[str], List[str], List[List[str]], List[List[str]], str]:
    """(b) Preprocessing time and bytes per attempt vs n."""
    prep_map: Dict[Tuple[str, int, int, int], Dict[int, Dict[str, str]]] = {}
    has_d50 = False
    for r in rows:
        if r["phase"].strip() != "prep":
            continue
        qkey = (r["param_set"], int(r["n"]), int(r["t"]), int(r["kb"]))
        d_ms = int(r["delay_ms"])
        if d_ms == 50:
            has_d50 = True
        prep_map.setdefault(qkey, {})[d_ms] = r

    if has_d50:
        md_headers = [
            "Parameter Set",
            "n",
            "t",
            "B",
            "Rounds",
            "Wall 0ms/att (ms)",
            "Wall 50ms/att (ms)",
            "CPU/att (ms)",
            "Sent/Party/att (MB)",
            "Sent/Peer/att (MB)",
        ]
        tex_headers = [
            "Param",
            "$n$",
            "$t$",
            "$B$",
            "Rnds",
            "0\\,ms/att",
            "50\\,ms/att",
            "CPU/att",
            "Party (MB)",
            "Peer (MB)",
        ]
        col_spec = "lrrrrrrrrr"
    else:
        md_headers = [
            "Parameter Set",
            "n",
            "t",
            "B",
            "Rounds",
            "Wall/att (ms)",
            "CPU/att (ms)",
            "Sent/Party/att (MB)",
            "Sent/Peer/att (MB)",
        ]
        tex_headers = [
            "Param",
            "$n$",
            "$t$",
            "$B$",
            "Rnds",
            "Wall/att",
            "CPU/att",
            "Party (MB)",
            "Peer (MB)",
        ]
        col_spec = "lrrrrrrrr"

    md_rows: List[List[str]] = []
    tex_rows: List[List[str]] = []

    for qkey in sort_quorum_keys(list(prep_map.keys())):
        pset, n_val, t_val, b_val = qkey
        by_delay = prep_map[qkey]
        base: Optional[Dict[str, str]] = by_delay.get(0)
        if base is None:
            smallest_d = min(by_delay.keys())
            base = by_delay[smallest_d]

        b_float = float(max(1, b_val))
        rnds = f"{float(base['rounds']):.0f}"
        wall0 = (
            f"{float(by_delay[0]['latency_median_ms']) / b_float:.2f}"
            if 0 in by_delay
            else "--"
        )
        cpu_att = f"{float(base['cpu_ms_per_party']) / b_float:.2f}"
        party_mb = f"{float(base['bytes_per_party']) / (b_float * 1e6):.2f}"
        peer_mb = f"{float(base['bytes_per_peer']) / (b_float * 1e6):.2f}"

        if has_d50:
            wall50 = (
                f"{float(by_delay[50]['latency_median_ms']) / b_float:.2f}"
                if 50 in by_delay
                else "--"
            )
            md_rows.append(
                [
                    pset,
                    str(n_val),
                    str(t_val),
                    str(b_val),
                    rnds,
                    wall0,
                    wall50,
                    cpu_att,
                    party_mb,
                    peer_mb,
                ]
            )
            tex_rows.append(
                [
                    tex_escape(pset),
                    str(n_val),
                    str(t_val),
                    str(b_val),
                    rnds,
                    wall0,
                    wall50,
                    cpu_att,
                    party_mb,
                    peer_mb,
                ]
            )
        else:
            md_rows.append(
                [
                    pset,
                    str(n_val),
                    str(t_val),
                    str(b_val),
                    rnds,
                    wall0,
                    cpu_att,
                    party_mb,
                    peer_mb,
                ]
            )
            tex_rows.append(
                [
                    tex_escape(pset),
                    str(n_val),
                    str(t_val),
                    str(b_val),
                    rnds,
                    wall0,
                    cpu_att,
                    party_mb,
                    peer_mb,
                ]
            )

    return md_headers, tex_headers, md_rows, tex_rows, col_spec


def build_table_c(
    rows: List[Dict[str, str]],
) -> Tuple[List[str], List[str], List[List[str]], List[List[str]]]:
    """(c) Per-signature online bytes vs n."""
    sign_groups: Dict[Tuple[str, int, int, int], List[Dict[str, str]]] = {}
    for r in rows:
        if r["phase"].strip() != "sign":
            continue
        qkey = (r["param_set"], int(r["n"]), int(r["t"]), int(r["kb"]))
        sign_groups.setdefault(qkey, []).append(r)

    md_headers = [
        "Parameter Set",
        "n",
        "t",
        "K",
        "Rounds",
        "Sent/Peer (KB)",
        "Sent/Party (KB)",
        "Wire/Party (KB)",
    ]
    tex_headers = [
        "Param",
        "$n$",
        "$t$",
        "$K$",
        "Rnds",
        "Peer (KB)",
        "Party (KB)",
        "Wire (KB)",
    ]
    md_rows: List[List[str]] = []
    tex_rows: List[List[str]] = []

    for qkey in sort_quorum_keys(list(sign_groups.keys())):
        pset, n_val, t_val, k_val = qkey
        grp = sign_groups[qkey]
        tot_reps = sum(max(1, int(g.get("repeats", "1"))) for g in grp)

        def wmean(field: str) -> float:
            acc = sum(
                float(g[field]) * max(1, int(g.get("repeats", "1")))
                for g in grp
            )
            return acc / float(tot_reps)

        rnds = f"{wmean('rounds'):.2f}"
        peer_kb = f"{wmean('bytes_per_peer') / 1e3:.2f}"
        party_kb = f"{wmean('bytes_per_party') / 1e3:.2f}"
        wire_kb = f"{wmean('wire_bytes_per_party') / 1e3:.2f}"

        md_rows.append(
            [
                pset,
                str(n_val),
                str(t_val),
                str(k_val),
                rnds,
                peer_kb,
                party_kb,
                wire_kb,
            ]
        )
        tex_rows.append(
            [
                tex_escape(pset),
                str(n_val),
                str(t_val),
                str(k_val),
                rnds,
                peer_kb,
                party_kb,
                wire_kb,
            ]
        )

    return md_headers, tex_headers, md_rows, tex_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize Sieve evaluation CSVs into Markdown and LaTeX."
    )
    parser.add_argument(
        "csv_files",
        nargs="*",
        help="Input CSV files (defaults to <results-dir>/*.csv).",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory containing evaluation CSVs (default: results).",
    )
    parser.add_argument(
        "--out-md",
        default="",
        help="Output Markdown path (default: <results-dir>/summary.md).",
    )
    parser.add_argument(
        "--out-tex",
        default="",
        help="Output LaTeX path (default: <results-dir>/summary.tex).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Do not print Markdown summary to stdout.",
    )
    args = parser.parse_args()

    csv_paths = list(args.csv_files)
    if not csv_paths:
        csv_paths = sorted(glob.glob(os.path.join(args.results_dir, "*.csv")))
    if not csv_paths:
        print("summarize.py: no CSV files found", file=sys.stderr)
        return 1

    rows = load_rows(csv_paths)
    if not rows:
        print("summarize.py: no evaluation rows found", file=sys.stderr)
        return 1

    a_md_h, a_tx_h, a_md_r, a_tx_r = build_table_a(rows)
    b_md_h, b_tx_h, b_md_r, b_tx_r, b_spec = build_table_b(rows)
    c_md_h, c_tx_h, c_md_r, c_tx_r = build_table_c(rows)

    md_sections = [
        "# Threshold ML-DSA Networked Evaluation Summary",
        "",
        "## (a) Online Signing Latency per Signature vs n (Median ms)",
        "",
        render_markdown_table(a_md_h, a_md_r),
        "",
        "## (b) Preprocessing Time and Communication per Attempt vs n",
        "",
        render_markdown_table(b_md_h, b_md_r),
        "",
        "## (c) Per-Signature Online Communication (Decimal KB = 1000 B)",
        "",
        render_markdown_table(c_md_h, c_md_r),
        "",
    ]
    md_doc = "\n".join(md_sections)

    tex_sections = [
        "% Auto-generated by scripts/summarize.py (booktabs-free plain tabular)",
        render_latex_table(
            "Online signing median latency (ms) vs.\\ party count $n$.",
            "tab:online-latency",
            "lrrrrrrr",
            a_tx_h,
            a_tx_r,
        ),
        "",
        render_latex_table(
            "Distributed preprocessing time (ms) and traffic (MB) per attempt.",
            "tab:prep-cost",
            b_spec,
            b_tx_h,
            b_tx_r,
        ),
        "",
        render_latex_table(
            "Online signing communication per signature (KB).",
            "tab:online-bytes",
            "lrrrrrrr",
            c_tx_h,
            c_tx_r,
        ),
        "",
    ]
    tex_doc = "\n".join(tex_sections)

    out_md = args.out_md or os.path.join(args.results_dir, "summary.md")
    out_tex = args.out_tex or os.path.join(args.results_dir, "summary.tex")
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_tex)), exist_ok=True)

    with open(out_md, "w", encoding="utf-8") as fp:
        fp.write(md_doc)
    with open(out_tex, "w", encoding="utf-8") as fp:
        fp.write(tex_doc)

    if not args.quiet:
        print(md_doc, end="")

    return 0


if __name__ == "__main__":
    sys.exit(main())
