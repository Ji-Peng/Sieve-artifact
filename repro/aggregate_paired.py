#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate paired emulated-WAN Sieve / Quorus 2.0 results.

Usage:
  aggregate_paired.py <out_dir> <job_result_dir>... [--paper-table <path>]

Writes inside <out_dir>:
  - wan_paired_sign.csv   One row per (param_set, n, bandwidth_mbps, system)
                          with median, mean, and p95 latency and 95% stratified
                          percentile-bootstrap CIs (2000 resamples, seed 20261201).
  - paired_diff.csv       Paired differences (Sieve minus Quorus 2.0) of median,
                          mean, and p95 with 95% paired stratified bootstrap CIs,
                          latency speedups, and byte/CPU ratios.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict

STALL_MS = 20.0
BOOT = 2000
RNG_SEED = 20261201


def quantile(xs, p):
    ys = sorted(xs)
    pos = p * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def boot_ci_single(groups, stat, rng):
    vals = []
    for _ in range(BOOT):
        sample = []
        for g in groups:
            n = len(g)
            sample.extend(g[rng.randrange(n)] for _ in range(n))
        vals.append(stat(sample))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def boot_ci_paired(groups_a, groups_b, stat, rng):
    """Paired stratified percentile bootstrap using identical indices per chunk."""
    assert len(groups_a) == len(groups_b)
    for ga, gb in zip(groups_a, groups_b):
        assert len(ga) == len(gb)
    vals = []
    for _ in range(BOOT):
        sa, sb = [], []
        for ga, gb in zip(groups_a, groups_b):
            n = len(ga)
            idxs = [rng.randrange(n) for _ in range(n)]
            sa.extend(ga[j] for j in idxs)
            sb.extend(gb[j] for j in idxs)
        vals.append(stat(sa) - stat(sb))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def read_point(point_dir):
    with open(os.path.join(point_dir, "meta.json"), encoding="utf-8") as fp:
        meta = json.load(fp)
    n = int(meta["n"])
    k_val = int(meta["K"])
    proto = meta["protocol"]
    ev, sg, rss = {}, {}, []
    for i in range(1, n + 1):
        ef = os.path.join(point_dir, f"party_{i}.eval.csv")
        if os.path.exists(ef):
            with open(ef, encoding="utf-8") as fp:
                ev[i] = [r for r in csv.DictReader(fp) if r["phase"] == "sign"]
        else:
            ev[i] = []
        sf = os.path.join(point_dir, f"party_{i}.sig.csv")
        if os.path.exists(sf):
            with open(sf, encoding="utf-8") as fp:
                sg[i] = list(csv.DictReader(fp))
        else:
            sg[i] = []
        rf = os.path.join(point_dir, f"party_{i}.rss")
        if os.path.exists(rf):
            with open(rf, encoding="utf-8") as fp:
                toks = fp.read().split()
            if toks and toks[-1].isdigit():
                rss.append(int(toks[-1]))
    done = min(min(len(ev[i]), len(sg[i])) for i in ev)
    for i in ev:
        for r in ev[i][:done]:
            if int(r["verified"]) != 1:
                raise SystemExit(f"unverified row in {point_dir} party {i}")
    leader = meta["release"] == "leader"
    reqs = []
    for k in range(done):
        if proto == "quorus2":
            lat = max(float(ev[i][k]["latency_ms"]) for i in ev)
            stall = False
            batches = int(ev[1][k]["items_ok"])
            att = int(sg[1][k]["attempts"]) if sg[1][k].get("attempts") else batches * k_val
            waves = batches
        else:
            parts = [1] if leader else list(range(1, n + 1))
            lat = max(float(ev[i][k]["req_latency_ms"]) for i in parts)
            gap = max(float(ev[i][k]["req_latency_ms"]) - float(ev[i][k]["latency_ms"]) for i in ev)
            stall = gap > STALL_MS
            att = int(ev[1][k]["attempts"])
            waves = int(ev[1][k]["waves"])
            batches = waves
        reqs.append({"lat": lat, "stall": stall, "att": att, "waves": waves, "batches": batches})

    starts = []
    if proto == "sieve" and all(sg[i] and sg[i][0].get("req_start_ns") for i in sg):
        for k in range(done):
            v = [int(sg[i][k]["req_start_ns"]) for i in sg]
            starts.append((max(v) - min(v)) / 1e6)
    for k, r in enumerate(reqs):
        r["spread"] = starts[k] if starts else None

    per_party = {i: ev[i][:done] for i in ev}
    per_sig = {i: sg[i][:done] for i in sg}
    return meta, reqs, per_party, per_sig, rss


def write_paper_table(path, rows, diff_rows):
    lookup = {(r["param_set"], r["bandwidth_mbps"], r["system"], r["n"]): r for r in rows}
    ns = sorted({r["n"] for r in rows})

    def f0(s):
        return f"{float(s):.0f}"

    def kb_str(r):
        if r["system"] == "sieve_leader":
            return f"{float(r['traffic_per_party']) / 1e3:,.1f}"
        return f"{float(r['bytes_per_party']) / 1e3:,.1f}"

    def cpu_str(r):
        return f"{float(r['cpu_ms_per_party']):.2f}"

    spec = [
        ("ML-DSA-44", 1000, "sieve_leader", "Sieve-44 leader"),
        ("ML-DSA-44", 1000, "sieve_all", "Sieve-44 all-to-all"),
        ("ML-DSA-44", 1000, "quorus2", "Quorus 2.0-44"),
        ("ML-DSA-65", 1000, "sieve_leader", "Sieve-65 leader"),
        ("ML-DSA-65", 1000, "sieve_all", "Sieve-65 all-to-all"),
        ("ML-DSA-65", 1000, "quorus2", "Quorus 2.0-65"),
        ("ML-DSA-87", 1000, "sieve_leader", "Sieve-87 leader"),
        ("ML-DSA-87", 1000, "sieve_all", "Sieve-87 all-to-all"),
        ("ML-DSA-87", 1000, "quorus2", "Quorus 2.0-87"),
        ("ML-DSA-65", 100, "sieve_leader", "Sieve-65 leader (100M)"),
        ("ML-DSA-65", 100, "sieve_all", "Sieve-65 all-to-all (100M)"),
        ("ML-DSA-65", 100, "quorus2", "Quorus 2.0-65 (100M)"),
    ]

    n_lo, n_hi = ns[0], ns[-1]
    lines = [
        "## Paired WAN Online Summary",
        "",
        "Cells: `median / mean [95% CI] / p95 [95% CI]` (ms). "
        f"`kB ({n_lo}/{n_hi})` is per-party/sig mean in kB ($10^3$ B; leader rows include request-end notices). "
        "`CPU` is per-party/sig mean in ms.",
        "",
        "| Scheme / Mode | " + " | ".join(f"n = {n}" for n in ns) + f" | kB ({n_lo}/{n_hi}) | CPU ({n_lo}/{n_hi}) |",
        "|---|" + "---:|" * len(ns) + "---:|---:|",
    ]
    for pset, bw, sys_name, label in spec:
        present = [lookup.get((pset, bw, sys_name, n)) for n in ns]
        if not any(present):
            continue
        cells = []
        for r in present:
            if r is None:
                cells.append("--")
            else:
                cells.append(
                    f"{f0(r['lat_req_median_ms'])} / "
                    f"{f0(r['lat_req_mean_ms'])} [{r['lat_req_mean_ci95']}] / "
                    f"{f0(r['lat_req_p95_ms'])} [{r['lat_req_p95_ci95']}]"
                )
        r_lo = lookup.get((pset, bw, sys_name, n_lo))
        r_hi = lookup.get((pset, bw, sys_name, n_hi))
        kb_col = f"{kb_str(r_lo) if r_lo else '--'} / {kb_str(r_hi) if r_hi else '--'}"
        cpu_col = f"{cpu_str(r_lo) if r_lo else '--'} / {cpu_str(r_hi) if r_hi else '--'}"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {kb_col} | {cpu_col} |")

    if diff_rows:
        lines.extend([
            "",
            "## Paired Differences: Sieve minus Quorus 2.0 (95% stratified bootstrap CI)",
            "",
            "| Set | BW | n | Comparison | Diff Mean [95% CI] (ms) | Diff p95 [95% CI] (ms) | "
            "Med Speedup | Mean Speedup | Q2/Sieve Bytes | Q2/Sieve CPU |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for d in diff_rows:
            comp = "All - Q2" if d["comparison"].startswith("sieve_all") else "Leader - Q2"
            br = d["traffic_ratio_q2_over_sieve"] if comp.startswith("Leader") else d["bytes_ratio_q2_over_sieve"]
            lines.append(
                f"| {d['param_set']} | {d['bandwidth_mbps']} | {d['n']} | {comp} | "
                f"{d['diff_mean_ms']} [{d['diff_mean_ci95']}] | "
                f"{d['diff_p95_ms']} [{d['diff_p95_ci95']}] | "
                f"{d['speedup_median']}x | {d['speedup_mean']}x | {br}x | {d['cpu_ratio_q2_over_sieve']}x |"
            )
    lines.append("")
    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Aggregate paired emulated-WAN signing runs.")
    ap.add_argument("out_dir", help="Output directory for wan_paired_sign.csv and paired_diff.csv")
    ap.add_argument("roots", nargs="+", help="One or more paired run result directories")
    ap.add_argument("--paper-table", default="", help="Optional path to write Markdown summary table")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    man = {}
    for root in args.roots:
        for mf in sorted(glob.glob(os.path.join(root, "**", "manifest.tsv"), recursive=True)):
            with open(mf, encoding="utf-8") as fp:
                for line in fp:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) >= 3 and fields[0]:
                        man[fields[0]] = {
                            "planned": int(fields[1]),
                            "status": fields[2],
                            "note": fields[4] if len(fields) > 4 else "",
                        }

    dirs = {}
    for root in args.roots:
        for mp in sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True)):
            pdir = os.path.dirname(mp)
            dirs[os.path.basename(pdir)] = pdir

    groups = defaultdict(list)
    for name in set(man) | set(dirs):
        base = re.sub(r"_c\d+$", "", name)
        groups[base].append(name)

    rng = random.Random(RNG_SEED)
    rows = []
    by_point_sys = {}

    for cfg in sorted(groups):
        names = sorted(
            groups[cfg],
            key=lambda s: int(re.search(r"_c(\d+)$", s).group(1)) if re.search(r"_c(\d+)$", s) else 0,
        )
        planned = sum(man[x]["planned"] for x in names if x in man)
        status = ";".join(sorted({man[x]["status"] for x in names if x in man})) or "NO_MANIFEST"
        exh = sum(
            int(m.group(1))
            for x in names
            if x in man
            for m in [re.search(r"exhaustions=(\d+)", man[x]["note"])]
            if m
        )
        pts = [read_point(dirs[x]) for x in names if x in dirs]
        pts = [p for p in pts if p[1]]
        if not pts:
            print(f"no completed requests: {cfg} ({status})", file=sys.stderr)
            continue

        pts.sort(key=lambda p: int(p[0].get("chunk", 0)))
        meta = pts[0][0]
        if not planned:
            planned = sum(int(p[0]["reps"]) for p in pts)

        reqs = [r for p in pts for r in p[1]]
        lat = [r["lat"] for r in reqs]
        warm = [r["lat"] for r in reqs if not r["stall"]]
        lat_groups = [[r["lat"] for r in p[1]] for p in pts]

        n = int(meta["n"])
        k_val = int(meta["K"])
        proto = meta["protocol"]
        sys_name = meta["system"]
        allp = list(range(1, n + 1))
        rest = allp[1:]

        def pmean(field, ids):
            return statistics.mean(float(r[field]) for p in pts for i in ids for r in p[2][i])

        def smean(field):
            return statistics.mean(float(r[field]) for p in pts for i in p[3] for r in p[3][i])

        def nmean(field, ids):
            vals = [float(r.get(field) or 0) for p in pts for i in ids for r in p[3][i]]
            return statistics.mean(vals) if vals else 0.0

        rss = [x for p in pts for x in p[4]]
        att = [r["att"] for r in reqs]
        wv = [r["waves"] for r in reqs]
        bt = [r["batches"] for r in reqs]

        mlo, mhi = boot_ci_single(lat_groups, statistics.mean, rng)
        medlo, medhi = boot_ci_single(lat_groups, statistics.median, rng)
        plo, phi = boot_ci_single(lat_groups, lambda s: quantile(s, 0.95), rng)

        has_ntc = proto == "sieve" and bool(pts[0][3][1]) and "notice_wire_sent" in pts[0][3][1][0]
        spreads = [r["spread"] for r in reqs if r["spread"] is not None]
        late = max(int(r.get("ingress_late") or 0) for p in pts for i in allp for r in p[2][i])

        bytes_all = pmean("bytes_sent", allp)
        bytes_ldr = pmean("bytes_sent", [1])
        bytes_non = pmean("bytes_sent", rest)
        ntc_all = nmean("notice_wire_sent", allp) if has_ntc else 0.0
        ntc_ldr = nmean("notice_wire_sent", [1]) if has_ntc else 0.0
        ntc_non = nmean("notice_wire_sent", rest) if has_ntc else 0.0
        cpu_all = pmean("cpu_ms", allp)
        cpu_ldr = pmean("cpu_ms", [1])
        cpu_non = pmean("cpu_ms", rest)

        row = {
            "param_set": f"ML-DSA-{meta['param']}",
            "protocol": proto,
            "system": sys_name,
            "online": meta.get("online", "abort"),
            "n": n,
            "t": int(meta["t"]),
            "bandwidth_mbps": int(meta["bandwidth_mbps"]),
            "bw_model": meta.get("bw_model", "nic"),
            "profile": meta.get("profile", "balanced"),
            "release": meta["release"],
            "r1_header": meta["r1_header"],
            "K": k_val,
            "keys": len(pts),
            "chunks": len(pts),
            "planned": planned,
            "completed": len(reqs),
            "failed": planned - len(reqs),
            "status": status,
            "attempt_cap_exhaustions": exh,
            "lat_req_mean_ms": f"{statistics.mean(lat):.1f}",
            "lat_req_mean_ci95": f"{mlo:.1f}-{mhi:.1f}",
            "lat_req_median_ms": f"{statistics.median(lat):.1f}",
            "lat_req_median_ci95": f"{medlo:.1f}-{medhi:.1f}",
            "lat_req_p95_ms": f"{quantile(lat, 0.95):.1f}",
            "lat_req_p95_ci95": f"{plo:.1f}-{phi:.1f}",
            "lat_req_p99_ms": f"{quantile(lat, 0.99):.1f}",
            "lat_req_max_ms": f"{max(lat):.1f}",
            "stall_requests": len(reqs) - len(warm),
            "lat_warm_n": len(warm),
            "lat_warm_mean_ms": f"{statistics.mean(warm):.1f}" if warm else "",
            "lat_warm_median_ms": f"{statistics.median(warm):.1f}" if warm else "",
            "lat_warm_p95_ms": f"{quantile(warm, 0.95):.1f}" if warm else "",
            "lat_warm_p99_ms": f"{quantile(warm, 0.99):.1f}" if warm else "",
            "attempts_per_sig_mean": f"{statistics.mean(att):.3f}",
            "attempts_per_sig_p95": f"{quantile(att, 0.95):.0f}",
            "waves_per_sig_mean": f"{statistics.mean(wv):.3f}",
            "waves_per_sig_p95": f"{quantile(wv, 0.95):.0f}",
            "waves_max": max(wv),
            "batches_per_sig_mean": f"{statistics.mean(bt):.3f}",
            "batches_per_sig_p95": f"{quantile(bt, 0.95):.0f}",
            "bytes_per_party": f"{bytes_all:.0f}",
            "bytes_leader": f"{bytes_ldr:.0f}",
            "bytes_nonleader": f"{bytes_non:.0f}",
            "wire_bytes_per_party": f"{pmean('wire_bytes_sent', allp):.0f}",
            "r1_bytes_per_party": f"{smean('r1_bytes'):.0f}",
            "r2_bytes_per_party": f"{smean('r2_bytes'):.0f}",
            "r3_bytes_per_party": f"{smean('r3_bytes'):.0f}",
            "cpu_ms_per_party": f"{cpu_all:.3f}",
            "cpu_ms_leader": f"{cpu_ldr:.3f}",
            "cpu_ms_nonleader": f"{cpu_non:.3f}",
            "peak_rss_mb": f"{max(rss) / 1024:.1f}" if rss else "",
            "ingress_late_max": late,
            "notice_wire_per_party": f"{ntc_all:.0f}" if has_ntc else "0",
            "notice_wire_leader": f"{ntc_ldr:.0f}" if has_ntc else "0",
            "notice_wire_nonleader": f"{ntc_non:.0f}" if has_ntc else "0",
            "traffic_per_party": f"{bytes_all + ntc_all:.0f}",
            "traffic_leader": f"{bytes_ldr + ntc_ldr:.0f}",
            "traffic_nonleader": f"{bytes_non + ntc_non:.0f}",
            "start_spread_median_ms": f"{statistics.median(spreads):.3f}" if spreads else "",
            "start_spread_max_ms": f"{max(spreads):.3f}" if spreads else "",
            "points": " ".join(names),
        }
        rows.append(row)

        pt_key = (row["param_set"], n, int(meta["bandwidth_mbps"]))
        by_point_sys[(pt_key, sys_name)] = {
            "row": row,
            "lat_groups": lat_groups,
            "lat": lat,
            "bytes_all": bytes_all,
            "traffic_all": bytes_all + ntc_all,
            "cpu_all": cpu_all,
        }

    if not rows:
        raise SystemExit("no completed paired points to aggregate")

    sys_order = {"sieve_leader": 0, "sieve_all": 1, "quorus2": 2}
    rows.sort(key=lambda r: (r["param_set"], -r["bandwidth_mbps"], sys_order.get(r["system"], 9), r["n"]))

    sign_csv = os.path.join(args.out_dir, "wan_paired_sign.csv")
    with open(sign_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    diff_rows = []
    all_points = sorted({k[0] for k in by_point_sys}, key=lambda x: (x[0], -x[2], x[1]))
    for pt_key in all_points:
        if (pt_key, "quorus2") not in by_point_sys:
            continue
        q2 = by_point_sys[(pt_key, "quorus2")]
        for s_sys in ("sieve_all", "sieve_leader"):
            if (pt_key, s_sys) not in by_point_sys:
                continue
            sv = by_point_sys[(pt_key, s_sys)]
            sv_med = statistics.median(sv["lat"])
            q2_med = statistics.median(q2["lat"])
            sv_mean = statistics.mean(sv["lat"])
            q2_mean = statistics.mean(q2["lat"])
            sv_p95 = quantile(sv["lat"], 0.95)
            q2_p95 = quantile(q2["lat"], 0.95)

            dmed_lo, dmed_hi = boot_ci_paired(sv["lat_groups"], q2["lat_groups"], statistics.median, rng)
            dmean_lo, dmean_hi = boot_ci_paired(sv["lat_groups"], q2["lat_groups"], statistics.mean, rng)
            dp95_lo, dp95_hi = boot_ci_paired(sv["lat_groups"], q2["lat_groups"], lambda s: quantile(s, 0.95), rng)

            param_set, n, bw = pt_key
            diff_rows.append({
                "param_set": param_set,
                "n": n,
                "t": (n - 1) // 2,
                "bandwidth_mbps": bw,
                "comparison": f"{s_sys}_minus_quorus2",
                "N": len(sv["lat"]),
                "chunks": len(sv["lat_groups"]),
                "sieve_median_ms": f"{sv_med:.1f}",
                "q2_median_ms": f"{q2_med:.1f}",
                "diff_median_ms": f"{sv_med - q2_med:.1f}",
                "diff_median_ci95": f"{dmed_lo:.1f} to {dmed_hi:.1f}",
                "speedup_median": f"{q2_med / sv_med:.3f}" if sv_med > 0 else "",
                "sieve_mean_ms": f"{sv_mean:.1f}",
                "q2_mean_ms": f"{q2_mean:.1f}",
                "diff_mean_ms": f"{sv_mean - q2_mean:.1f}",
                "diff_mean_ci95": f"{dmean_lo:.1f} to {dmean_hi:.1f}",
                "speedup_mean": f"{q2_mean / sv_mean:.3f}" if sv_mean > 0 else "",
                "sieve_p95_ms": f"{sv_p95:.1f}",
                "q2_p95_ms": f"{q2_p95:.1f}",
                "diff_p95_ms": f"{sv_p95 - q2_p95:.1f}",
                "diff_p95_ci95": f"{dp95_lo:.1f} to {dp95_hi:.1f}",
                "speedup_p95": f"{q2_p95 / sv_p95:.3f}" if sv_p95 > 0 else "",
                "sieve_kb_per_party": f"{sv['bytes_all'] / 1e3:.2f}",
                "sieve_traffic_kb_per_party": f"{sv['traffic_all'] / 1e3:.2f}",
                "q2_kb_per_party": f"{q2['bytes_all'] / 1e3:.2f}",
                "bytes_ratio_q2_over_sieve": f"{q2['bytes_all'] / sv['bytes_all']:.3f}" if sv["bytes_all"] > 0 else "",
                "traffic_ratio_q2_over_sieve": f"{q2['bytes_all'] / sv['traffic_all']:.3f}" if sv["traffic_all"] > 0 else "",
                "sieve_cpu_ms": f"{sv['cpu_all']:.3f}",
                "q2_cpu_ms": f"{q2['cpu_all']:.3f}",
                "cpu_ratio_q2_over_sieve": f"{q2['cpu_all'] / sv['cpu_all']:.3f}" if sv["cpu_all"] > 0 else "",
            })

    diff_csv = os.path.join(args.out_dir, "paired_diff.csv")
    if diff_rows:
        with open(diff_csv, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(diff_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(diff_rows)

    if args.paper_table:
        write_paper_table(args.paper_table, rows, diff_rows)

    bad = [r for r in rows if r["failed"] or r["status"] != "OK"]
    print(f"wrote {len(rows)} rows -> {sign_csv}")
    if diff_rows:
        print(f"wrote {len(diff_rows)} rows -> {diff_csv}")
    print(f"flagged (failed / non-OK): {len(bad)}")
    for r in bad:
        print(
            f"  {r['param_set']} n={r['n']} bw={r['bandwidth_mbps']} {r['system']}: "
            f"status={r['status']} failed={r['failed']}"
        )
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
