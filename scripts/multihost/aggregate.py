#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate multi-host signing point directories into one CSV row per point.

Usage:
  aggregate.py <out.csv> [--rtt <rtt_measured.csv>] <result_dir>...

Produces the wan_final_sign.csv column schema plus local-interval latency
columns (lat_local_*) and an optional clock_note column. Supports Sieve
(abort, a3, b5), Quorus 2.0 (quorus2), Beskar (beskar), and Mithril
(mithril) point directories created by scripts/multihost/mh.sh.

When synchronized CLOCK_REALTIME columns (req_t0_real_ns, req_t1_real_ns)
are present at every party, per-request latency matches the emulated WAN
definition:
  lat_req(k) = (end_real(k) - max_i start_real(i, k)) / 1e6
where end_real(k) is max_i end_real(i, k) for all-to-all release and
Mithril, or end_real(1, k) at the leader for leader-only release.
Per-party local-interval latency is always reported in lat_local_*.
Start spread (start_spread_median_ms, start_spread_max_ms) reports
(max_i start_real(i, k) - min_i start_real(i, k)) / 1e6 across parties.
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import statistics
import sys
from collections import defaultdict

STALL_MS = 20.0
BOOT = 2000

FIELDNAMES = [
    "param_set",
    "online",
    "n",
    "t",
    "bandwidth_mbps",
    "bw_model",
    "profile",
    "release",
    "r1_header",
    "K",
    "keys",
    "planned",
    "completed",
    "failed",
    "status",
    "attempt_cap_exhaustions",
    "lat_req_mean_ms",
    "lat_req_mean_ci95",
    "lat_req_median_ms",
    "lat_req_median_ci95",
    "lat_req_p95_ms",
    "lat_req_p95_ci95",
    "lat_req_p99_ms",
    "lat_req_max_ms",
    "stall_requests",
    "lat_warm_n",
    "lat_warm_mean_ms",
    "lat_warm_median_ms",
    "lat_warm_p95_ms",
    "lat_warm_p99_ms",
    "attempts_per_sig_mean",
    "attempts_per_sig_p95",
    "waves_per_sig_mean",
    "waves_per_sig_p95",
    "waves_max",
    "bytes_per_party",
    "bytes_leader",
    "bytes_nonleader",
    "wire_bytes_per_party",
    "r1_bytes_per_party",
    "r2_bytes_per_party",
    "r3_bytes_per_party",
    "cpu_ms_per_party",
    "cpu_ms_leader",
    "cpu_ms_nonleader",
    "peak_rss_mb",
    "ingress_late_max",
    "notice_wire_per_party",
    "notice_wire_leader",
    "notice_wire_nonleader",
    "traffic_per_party",
    "traffic_leader",
    "traffic_nonleader",
    "start_spread_median_ms",
    "start_spread_max_ms",
    "req0_lat_ms",
    "onewave_med_ms",
    "points",
    "lat_local_mean_ms",
    "lat_local_median_ms",
    "lat_local_p95_ms",
    "lat_local_p99_ms",
    "lat_local_max_ms",
    "clock_note",
]


def quantile(xs, p):
    ys = sorted(xs)
    pos = p * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def boot_ci(groups, stat, rng):
    vals = []
    for _ in range(BOOT):
        sample = []
        for g in groups:
            sample.extend(g[rng.randrange(len(g))] for _ in range(len(g)))
        vals.append(stat(sample))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def read_rss_kb(point_dir, party_ids):
    rss = []
    for pid in party_ids:
        rf = os.path.join(point_dir, f"party_{pid}.rss")
        if os.path.exists(rf):
            toks = open(rf, encoding="utf-8").read().split()
            if toks and toks[-1].isdigit():
                rss.append(int(toks[-1]))
    return rss


def parse_real_pair(row):
    t0_s = row.get("req_t0_real_ns")
    t1_s = row.get("req_t1_real_ns")
    if not t0_s or not t1_s:
        return None
    t0 = int(t0_s)
    t1 = int(t1_s)
    if t0 <= 0 or t1 <= 0:
        return None
    return t0, t1


def read_sieve_or_q2_point(point_dir, meta):
    n = int(meta["n"])
    is_q2 = meta.get("online") == "quorus2" or meta.get("protocol") == "quorus2"
    multi_host = bool(meta.get("multi_host", False))
    party_ids = list(range(1, n + 1))

    ev = {}
    sg = {}
    for pid in party_ids:
        ef = os.path.join(point_dir, f"party_{pid}.eval.csv")
        sf = os.path.join(point_dir, f"party_{pid}.sig.csv")
        ev[pid] = (
            [r for r in csv.DictReader(open(ef, encoding="utf-8")) if r["phase"] == "sign"]
            if os.path.exists(ef)
            else []
        )
        sg[pid] = list(csv.DictReader(open(sf, encoding="utf-8"))) if os.path.exists(sf) else []

    rss = read_rss_kb(point_dir, party_ids)
    reps = int(meta["reps"])
    done = min(min(len(ev[i]), len(sg[i])) for i in party_ids)
    for pid in party_ids:
        if len(ev[pid]) != reps or len(sg[pid]) != reps:
            raise SystemExit(f"incomplete request log in {point_dir}, party {pid}")
        for k, row in enumerate(ev[pid]):
            if int(row["verified"]) != 1 or int(row["rep_idx"]) != k or int(sg[pid][k]["sig_idx"]) != k:
                raise SystemExit(f"unverified or misaligned request in {point_dir}, party {pid}")

    leader = meta.get("release", "all") == "leader"
    has_real = done > 0 and all(
        parse_real_pair(ev[i][k]) is not None for i in party_ids for k in range(done)
    )

    reqs = []
    for k in range(done):
        parts = [1] if leader else party_ids
        if is_q2:
            lat_local = max(float(sg[i][k]["req_latency_ms"]) for i in parts)
            gap = 0.0
            att = int(sg[1][k]["attempts"])
            waves = int(sg[1][k]["batches"])
        else:
            lat_local = max(float(ev[i][k]["req_latency_ms"]) for i in parts)
            gap = max(float(ev[i][k]["req_latency_ms"]) - float(ev[i][k]["latency_ms"]) for i in party_ids)
            att = int(ev[1][k]["attempts"])
            waves = int(ev[1][k]["waves"])

        if has_real:
            t0_all = [int(ev[i][k]["req_t0_real_ns"]) for i in party_ids]
            t1_sel = [int(ev[i][k]["req_t1_real_ns"]) for i in parts]
            lat = (max(t1_sel) - max(t0_all)) / 1e6
            spread = (max(t0_all) - min(t0_all)) / 1e6
        else:
            lat = lat_local
            spread = None

        reqs.append({
            "lat": lat,
            "lat_local": lat_local,
            "stall": gap > STALL_MS,
            "att": att,
            "waves": waves,
            "spread": spread,
        })

    if not has_real and not multi_host and not is_q2:
        if all(sg[i] and "req_start_ns" in sg[i][0] and sg[i][0]["req_start_ns"] for i in party_ids):
            for k in range(done):
                vals = [int(sg[i][k]["req_start_ns"]) for i in party_ids]
                reqs[k]["spread"] = (max(vals) - min(vals)) / 1e6

    per_party = {pid: [] for pid in party_ids}
    has_ntc = (not is_q2) and bool(sg[1]) and ("notice_wire_sent" in sg[1][0])
    for pid in party_ids:
        for k in range(done):
            e = ev[pid][k]
            s = sg[pid][k]
            per_party[pid].append({
                "bytes_sent": float(e["bytes_sent"]),
                "wire_bytes_sent": float(e["wire_bytes_sent"]),
                "r1_bytes": float(s["r1_bytes"]),
                "r2_bytes": float(s["r2_bytes"]),
                "r3_bytes": float(s["r3_bytes"]),
                "cpu_ms": float(e["cpu_ms"]),
                "ingress_late": int(e.get("ingress_late") or 0),
                "notice_wire_sent": float(s.get("notice_wire_sent") or 0.0) if has_ntc else None,
            })

    r1_header = sg[1][0]["r1_header"] if is_q2 else ev[1][0]["r1_header"]
    return {
        "meta": meta,
        "reqs": reqs,
        "per_party": per_party,
        "party_ids": party_ids,
        "rss": rss,
        "r1_header": r1_header,
        "has_rounds": True,
        "has_ntc": has_ntc,
        "has_real": has_real,
    }


def read_beskar_point(point_dir, meta):
    n = int(meta["n"])
    k_val = int(meta["K"])
    reps = int(meta["reps"])
    party_ids = list(range(1, n + 1))
    by_party_sig = {pid: defaultdict(list) for pid in party_ids}
    for pid in party_ids:
        cf = os.path.join(point_dir, f"party_{pid}.csv")
        if not os.path.exists(cf):
            raise SystemExit(f"missing Beskar log {cf}")
        for r in csv.DictReader(open(cf, encoding="utf-8")):
            by_party_sig[pid][int(r["sig_idx"])].append(r)

    rss = read_rss_kb(point_dir, party_ids)
    sigs = sorted(by_party_sig[1].keys())
    if len(sigs) != reps:
        raise SystemExit(f"incomplete Beskar log in {point_dir}: {len(sigs)} != {reps}")

    reqs = []
    per_party = {pid: [] for pid in party_ids}
    for s in sigs:
        lrows = by_party_sig[1][s]
        if not any(int(r["verified"]) == 1 for r in lrows):
            raise SystemExit(f"unverified Beskar signature in {point_dir}, sig {s}")
        lat = sum(float(r["wall_ms"]) for r in lrows)
        waves = len(lrows)
        reqs.append({
            "lat": lat,
            "lat_local": lat,
            "stall": False,
            "att": waves * k_val,
            "waves": waves,
            "spread": None,
        })
        for pid in party_ids:
            prows = by_party_sig[pid][s]
            per_party[pid].append({
                "bytes_sent": sum(float(r["payload_bytes_sent"]) for r in prows),
                "wire_bytes_sent": sum(float(r["wire_bytes_sent"]) for r in prows),
                "r1_bytes": None,
                "r2_bytes": None,
                "r3_bytes": None,
                "cpu_ms": sum(float(r["cpu_ms"]) for r in prows),
                "ingress_late": 0,
                "notice_wire_sent": None,
            })

    return {
        "meta": meta,
        "reqs": reqs,
        "per_party": per_party,
        "party_ids": party_ids,
        "rss": rss,
        "r1_header": "-",
        "has_rounds": False,
        "has_ntc": False,
        "has_real": False,
    }


def read_mithril_point(point_dir, meta):
    n = int(meta["n"])
    reps = int(meta["reps"])
    party_ids = list(range(n))
    rows_by_party = {}
    for pid in party_ids:
        cf = os.path.join(point_dir, f"party_{pid}.csv")
        if not os.path.exists(cf):
            raise SystemExit(f"missing Mithril log {cf}")
        rows_by_party[pid] = list(csv.DictReader(open(cf, encoding="utf-8")))
        if len(rows_by_party[pid]) != reps:
            raise SystemExit(f"incomplete Mithril log in {point_dir}, party {pid}")

    rss = read_rss_kb(point_dir, party_ids)
    has_real = reps > 0 and all(
        parse_real_pair(rows_by_party[pid][k]) is not None
        for pid in party_ids
        for k in range(reps)
    )

    reqs = []
    per_party = {pid: [] for pid in party_ids}
    for k in range(reps):
        for pid in party_ids:
            if int(rows_by_party[pid][k]["verified"]) != 1:
                raise SystemExit(f"unverified Mithril signature in {point_dir}, party {pid}, sig {k}")
        lat_local = max(float(rows_by_party[pid][k]["wall_ms"]) for pid in party_ids)
        if has_real:
            t0_all = [int(rows_by_party[pid][k]["req_t0_real_ns"]) for pid in party_ids]
            t1_all = [int(rows_by_party[pid][k]["req_t1_real_ns"]) for pid in party_ids]
            lat = (max(t1_all) - max(t0_all)) / 1e6
            spread = (max(t0_all) - min(t0_all)) / 1e6
        else:
            lat = lat_local
            spread = None
        att = int(rows_by_party[0][k]["attempts"])
        reqs.append({
            "lat": lat,
            "lat_local": lat_local,
            "stall": False,
            "att": att,
            "waves": att,
            "spread": spread,
        })
        for pid in party_ids:
            r = rows_by_party[pid][k]
            per_party[pid].append({
                "bytes_sent": float(r["payload_bytes_sent"]),
                "wire_bytes_sent": float(r["wire_bytes_sent"]),
                "r1_bytes": float(r["r1_bytes_sent"]),
                "r2_bytes": float(r["r2_bytes_sent"]),
                "r3_bytes": float(r["r3_bytes_sent"]),
                "cpu_ms": float(r["cpu_ms"]),
                "ingress_late": 0,
                "notice_wire_sent": None,
            })

    return {
        "meta": meta,
        "reqs": reqs,
        "per_party": per_party,
        "party_ids": party_ids,
        "rss": rss,
        "r1_header": "-",
        "has_rounds": True,
        "has_ntc": False,
        "has_real": has_real,
    }


def read_point(point_dir):
    meta = json.load(open(os.path.join(point_dir, "meta.json"), encoding="utf-8"))
    online = meta.get("online", "abort")
    if online == "beskar":
        return read_beskar_point(point_dir, meta)
    if online == "mithril":
        return read_mithril_point(point_dir, meta)
    return read_sieve_or_q2_point(point_dir, meta)


def main():
    ap = argparse.ArgumentParser(description="Aggregate multi-host sign point directories")
    ap.add_argument("out_csv", help="Output CSV path")
    ap.add_argument("--rtt", default="", help="Optional measured RTT CSV to copy next to out_csv")
    ap.add_argument("result_dirs", nargs="+", help="One or more result directories")
    args = ap.parse_args()

    man = {}
    for root_dir in args.result_dirs:
        for mf in sorted(glob.glob(os.path.join(root_dir, "**", "manifest.tsv"), recursive=True)):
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
    for root_dir in args.result_dirs:
        for mp in sorted(glob.glob(os.path.join(root_dir, "**", "meta.json"), recursive=True)):
            pdir = os.path.dirname(mp)
            dirs[os.path.basename(pdir)] = pdir

    if not dirs:
        raise SystemExit("no point directories (meta.json) found")

    incomplete = [
        name for name, p in man.items()
        if p["status"] != "OK" and not p["status"].startswith("SKIP")
    ]

    groups = defaultdict(list)
    for name in sorted(dirs):
        if name in man and man[name]["status"] != "OK":
            continue
        groups[re.sub(r"_k\d+$", "", name)].append(name)

    rng = random.Random(20261201)
    rows = []
    for cfg in sorted(groups):
        names = sorted(groups[cfg])
        pts = [read_point(dirs[name]) for name in names]
        meta = pts[0]["meta"]
        planned = sum(man[x]["planned"] for x in names if x in man)
        if not planned:
            planned = sum(int(p["meta"]["reps"]) for p in pts)
        status = ";".join(sorted({man[x]["status"] for x in names if x in man})) or "OK"
        exh = sum(
            int(m.group(1))
            for x in names
            if x in man
            for m in [re.search(r"exhaustions=(\d+)", man[x]["note"])]
            if m
        )

        reqs = [r for p in pts for r in p["reqs"]]
        lat = [r["lat"] for r in reqs]
        lat_local = [r["lat_local"] for r in reqs]
        warm = [r["lat"] for r in reqs if not r["stall"]]
        lat_groups = [[r["lat"] for r in p["reqs"]] for p in pts]
        att = [r["att"] for r in reqs]
        wv = [r["waves"] for r in reqs]

        party_ids = pts[0]["party_ids"]
        leader_ids = [party_ids[0]]
        rest_ids = party_ids[1:] if len(party_ids) > 1 else party_ids

        def pmean(field, ids):
            vals = [row[field] for p in pts for pid in ids for row in p["per_party"][pid] if row[field] is not None]
            return statistics.mean(vals) if vals else None

        has_rounds = pts[0]["has_rounds"]
        has_ntc = pts[0]["has_ntc"]
        has_real = all(p["has_real"] for p in pts)
        rss = [v for p in pts for v in p["rss"]]
        spreads = [r["spread"] for r in reqs if r["spread"] is not None]
        r0 = [p["reqs"][0]["lat"] for p in pts if p["reqs"] and p["reqs"][0]["waves"] == 1]
        ow = [r["lat"] for p in pts for r in p["reqs"][1:] if r["waves"] == 1]
        late = max(row["ingress_late"] for p in pts for pid in party_ids for row in p["per_party"][pid])

        mlo, mhi = boot_ci(lat_groups, statistics.mean, rng)
        dlo, dhi = boot_ci(lat_groups, statistics.median, rng)
        plo, phi = boot_ci(lat_groups, lambda s: quantile(s, 0.95), rng)

        b_all = pmean("bytes_sent", party_ids) or 0.0
        b_ldr = pmean("bytes_sent", leader_ids) or 0.0
        b_non = pmean("bytes_sent", rest_ids) or 0.0
        w_all = pmean("wire_bytes_sent", party_ids) or 0.0
        ntc_all = (pmean("notice_wire_sent", party_ids) or 0.0) if has_ntc else 0.0
        ntc_ldr = (pmean("notice_wire_sent", leader_ids) or 0.0) if has_ntc else 0.0
        ntc_non = (pmean("notice_wire_sent", rest_ids) or 0.0) if has_ntc else 0.0

        notes = sorted({str(p["meta"].get("clock_note", "")).strip() for p in pts if p["meta"].get("clock_note")})
        if notes:
            clock_note = "; ".join(notes)
        elif has_real:
            clock_note = "realtime"
        elif meta.get("online") == "beskar":
            clock_note = "leader-initiated"
        else:
            clock_note = "local-monotonic"

        row = {
            "param_set": f"ML-DSA-{meta['param']}",
            "online": meta.get("online", "abort"),
            "n": int(meta["n"]),
            "t": int(meta["t"]),
            "bandwidth_mbps": int(meta.get("bandwidth_mbps", 0)),
            "bw_model": meta.get("bw_model", "real"),
            "profile": meta.get("profile", "balanced"),
            "release": meta.get("release", "all"),
            "r1_header": pts[0]["r1_header"],
            "K": int(meta["K"]),
            "keys": len(pts),
            "planned": planned,
            "completed": len(reqs),
            "failed": planned - len(reqs),
            "status": status,
            "attempt_cap_exhaustions": exh,
            "lat_req_mean_ms": f"{statistics.mean(lat):.1f}",
            "lat_req_mean_ci95": f"{mlo:.1f}-{mhi:.1f}",
            "lat_req_median_ms": f"{statistics.median(lat):.1f}",
            "lat_req_median_ci95": f"{dlo:.1f}-{dhi:.1f}",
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
            "bytes_per_party": f"{b_all:.0f}",
            "bytes_leader": f"{b_ldr:.0f}",
            "bytes_nonleader": f"{b_non:.0f}",
            "wire_bytes_per_party": f"{w_all:.0f}",
            "r1_bytes_per_party": f"{pmean('r1_bytes', party_ids):.0f}" if has_rounds else "",
            "r2_bytes_per_party": f"{pmean('r2_bytes', party_ids):.0f}" if has_rounds else "",
            "r3_bytes_per_party": f"{pmean('r3_bytes', party_ids):.0f}" if has_rounds else "",
            "cpu_ms_per_party": f"{pmean('cpu_ms', party_ids):.3f}",
            "cpu_ms_leader": f"{pmean('cpu_ms', leader_ids):.3f}",
            "cpu_ms_nonleader": f"{pmean('cpu_ms', rest_ids):.3f}",
            "peak_rss_mb": f"{max(rss) / 1024:.1f}" if rss else "",
            "ingress_late_max": late,
            "notice_wire_per_party": f"{ntc_all:.0f}" if has_ntc else "",
            "notice_wire_leader": f"{ntc_ldr:.0f}" if has_ntc else "",
            "notice_wire_nonleader": f"{ntc_non:.0f}" if has_ntc else "",
            "traffic_per_party": f"{b_all + ntc_all:.0f}",
            "traffic_leader": f"{b_ldr + ntc_ldr:.0f}",
            "traffic_nonleader": f"{b_non + ntc_non:.0f}",
            "start_spread_median_ms": f"{statistics.median(spreads):.3f}" if spreads else "",
            "start_spread_max_ms": f"{max(spreads):.3f}" if spreads else "",
            "req0_lat_ms": " ".join(f"{x:.1f}" for x in r0),
            "onewave_med_ms": f"{statistics.median(ow):.1f}" if ow else "",
            "points": " ".join(names),
            "lat_local_mean_ms": f"{statistics.mean(lat_local):.1f}",
            "lat_local_median_ms": f"{statistics.median(lat_local):.1f}",
            "lat_local_p95_ms": f"{quantile(lat_local, 0.95):.1f}",
            "lat_local_p99_ms": f"{quantile(lat_local, 0.99):.1f}",
            "lat_local_max_ms": f"{max(lat_local):.1f}",
            "clock_note": clock_note,
        }
        rows.append(row)

    if not rows:
        raise SystemExit("no completed points to aggregate")

    online_order = {"abort": 0, "a3": 1, "b5": 2, "quorus2": 3, "beskar": 4, "mithril": 5}
    prof_order = {"balanced": 0, "economy": 1, "tail": 2}
    rows.sort(
        key=lambda r: (
            online_order.get(r["online"], 99),
            r["param_set"],
            -int(r["bandwidth_mbps"]),
            r["release"],
            prof_order.get(r["profile"], 99),
            r["n"],
        )
    )

    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    rtt_src = args.rtt
    if not rtt_src:
        for root_dir in args.result_dirs:
            cand = os.path.join(root_dir, "rtt_measured.csv")
            if os.path.isfile(cand):
                rtt_src = cand
                break
    if rtt_src and os.path.isfile(rtt_src):
        rtt_dst = os.path.join(out_dir, "rtt_measured.csv")
        if os.path.abspath(rtt_src) != os.path.abspath(rtt_dst):
            shutil.copy2(rtt_src, rtt_dst)

    bad = [r for r in rows if r["failed"] or r["ingress_late_max"] or r["status"] != "OK"]
    print(f"{len(rows)} rows -> {args.out_csv}; flagged: {len(bad)}")
    for r in bad:
        print(f"  {r['points']}: status={r['status']} failed={r['failed']} late={r['ingress_late_max']}")
    if incomplete or any(r["failed"] or r["status"] != "OK" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
