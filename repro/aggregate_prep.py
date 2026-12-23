#!/usr/bin/env python3
"""Aggregate preprocessing runs (scripts/run_eval.sh --skip-sign) into one CSV.

Usage: agg_prep.py <out.csv> <sign.csv> <run dir>...
Every run directory holds run_eval CSVs (mldsa*.csv or wan_mldsa*.csv) and
raw/ per-party logs. The configuration ("chosen" or "old") comes from the
directory name. Per-signature traffic = traffic per delivered presignature x
measured attempts per signature (abort mode, pooled over n, release mode and
bandwidth, which do not change the rejection law) of each profile.
"""
import csv, glob, os, statistics, sys
from collections import defaultdict

out, sign_csv = sys.argv[1], sys.argv[2]
att = defaultdict(lambda: [0.0, 0])
sign_sources = []
if os.path.exists(sign_csv):
    sign_sources.append(sign_csv)
paired_csv = os.path.join(os.path.dirname(os.path.abspath(sign_csv)), "wan_paired_sign.csv")
if os.path.exists(paired_csv) and os.path.abspath(paired_csv) != os.path.abspath(sign_csv):
    sign_sources.append(paired_csv)
for src_csv in sign_sources:
    with open(src_csv, encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if r.get("online") != "abort":
                continue
            if r.get("protocol", "sieve") != "sieve":
                continue
            bwm = r.get("bw_model") or "nic"
            a = att[(r["param_set"], r["profile"], bwm)]
            a[0] += float(r["attempts_per_sig_mean"]) * int(r["completed"])
            a[1] += int(r["completed"])
aps = {k: v[0] / v[1] for k, v in att.items() if v[1] > 0}
models = {key[2] for key in aps}

rows = []
for d in sys.argv[3:]:
    for cf in sorted(glob.glob(os.path.join(d, "*mldsa*.csv"))):
        cfg = "chosen" if "chosen" in os.path.basename(os.path.normpath(d)) else "old"
        for r in csv.DictReader(open(cf)):
            ph = r["phase"]
            net = r.get("network", "local")
            bw = r.get("bandwidth_mbps", "0")
            if net == "wan" and r.get("bw_model") not in ("nic", "link"):
                raise SystemExit(f"missing bandwidth model: {cf}")
            raw = os.path.join(d, "raw", f"{r['param_set']}_sieve_abort_n{r['n']}_"
                               + (f"bw{bw}" if net == "wan" else f"d{r['delay_ms']}") + f"_{ph}")
            ready = []
            for f in glob.glob(os.path.join(raw, "party_*.eval.csv")):
                ready += [int(x["items_ok"]) for x in csv.DictReader(open(f)) if x["phase"] == ph]
            B = int(r["kb"]); rd = statistics.mean(ready) if ready else None
            if ph == "prep" and (rd is None or rd <= 0):
                raise SystemExit(f"missing delivered presignature counts: {raw}")
            bpp = float(r["bytes_per_party"]); cpu = float(r["cpu_ms_per_party"])
            row = {"param_set": r["param_set"], "config": cfg, "network": net, "bandwidth_mbps": bw, "bw_model": r.get("bw_model", "") if net == "wan" else "local",
                   "n": r["n"], "t": r["t"], "phase": ph, "B": B if ph == "prep" else "",
                   "repeats": r["repeats"],
                   "wall_median_ms": r["latency_median_ms"], "wall_mean_ms": r["latency_mean_ms"],
                   "wall_p95_ms": r.get("latency_p95_ms", ""), "rounds": r["rounds"],
                   "bytes_per_party": f"{bpp:.0f}", "wire_bytes_per_party": r["wire_bytes_per_party"],
                   "cpu_ms_per_party": r["cpu_ms_per_party"], "peak_rss_mb": f"{int(r['peak_rss_kb']) / 1024:.1f}" if r.get("peak_rss_kb") else ""}
            if ph == "prep":
                row.update({"ready_per_batch": f"{rd:.2f}",
                            "wall_ms_per_attempt": f"{float(r['latency_median_ms']) / B:.1f}",
                            "bytes_per_attempt": f"{bpp / B:.0f}",
                            "bytes_per_presig": f"{bpp / rd:.0f}",
                            "cpu_ms_per_attempt": f"{cpu / B:.2f}"})
                for prof in ("balanced", "economy", "tail"):
                    model = r.get("bw_model", "") if net == "wan" else next(iter(models)) if len(models) == 1 else ""
                    a = aps.get((r["param_set"], prof, model))
                    row[f"attempts_per_sig_{prof}"] = f"{a:.3f}" if a else ""
                    row[f"bytes_per_sig_{prof}"] = f"{bpp / rd * a:.0f}" if a else ""
                    row[f"cpu_ms_per_sig_{prof}"] = f"{cpu / rd * a:.1f}" if a else ""
            rows.append(row)
if not rows:
    raise SystemExit("no preprocessing input rows")
fields = []
for r in rows:
    fields += [k for k in r if k not in fields]
rows.sort(key=lambda r: (r["phase"] != "prep", r["network"], r["param_set"], r["config"], -int(r["bandwidth_mbps"]), int(r["n"])))
with open(out, "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=fields, restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {out}")
