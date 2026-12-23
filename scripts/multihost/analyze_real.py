#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Analyze real multi-host WAN measurements against an optional emulated twin.

Standard library only. Reads a multi-host results directory produced by
scripts/multihost/mh.sh (per-point subdirectories plus multihost_sign.csv),
an inter-host RTT matrix CSV, and an optional emulated-WAN CSV
(wan_paired_sign.csv schema).

Writes under --out-dir:
  - summary_table.csv        Pass A / Pass B / emulated summary per (param, n, system)
  - bracket_analysis.csv     Start-spread bracket analysis ([lat_last, lat_first])
  - tcp_analysis.csv         Pass A (tcp_slow_start_after_idle=1) vs Pass B (0)
  - verification_audit.csv   Signature verification and clock-sync audit
  - report.md                Human-readable Markdown summary
"""

import argparse
import csv
import json
import os
import re
import statistics
from collections import Counter, defaultdict

DEFAULT_REGIONS = [
    "us-east-1",
    "eu-central-1",
    "ap-northeast-1",
    "us-west-2",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-south-1",
]

SYS_ORDER = ["sieve_all", "sieve_leader", "quorus2", "beskar", "mithril"]
SYS_LABEL = {
    "sieve_all": "Sieve all-to-all",
    "sieve_leader": "Sieve leader",
    "quorus2": "Quorus 2.0",
    "beskar": "Beskar",
    "mithril": "Mithril (3,2)",
}


def quantile(xs, p):
    ys = sorted(xs)
    pos = p * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def load_rtt(path):
    rows = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append(s.split(","))
    header = rows[0][1:]
    mat = {}
    for r in rows[1:]:
        src = r[0]
        mat[src] = {header[j]: float(r[j + 1]) for j in range(len(header))}
    return header, mat


def classify_system(online, release):
    if online == "abort":
        return "sieve_leader" if release == "leader" else "sieve_all"
    return online


def parse_clock_note(note):
    if not note:
        return None, None
    m_ofs = re.search(r"max_ofs=([0-9.]+)ms", note)
    m_disp = re.search(r"max_disp=([0-9.]+)ms", note)
    return (
        float(m_ofs.group(1)) if m_ofs else None,
        float(m_disp.group(1)) if m_disp else None,
    )


def load_multihost_csv(path):
    rows = {}
    with open(path, encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            pt = r["points"].strip()
            rows[pt] = r
    return rows


def load_emul_csv(path):
    rows = {}
    if not path or not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            sys_name = r.get("system") or classify_system(r.get("online", "abort"), r.get("release", "all"))
            bw = r.get("bandwidth_mbps", "1000")
            if bw and int(bw) not in (0, 1000):
                continue
            key = (r["param_set"], int(r["n"]), sys_name)
            rows[key] = r
    return rows


def analyze_point_bracket(point_dir, meta, regions, rtt_mat):
    n = int(meta["n"])
    online = meta.get("online", "abort")
    release = meta.get("release", "all")
    is_leader = release == "leader"
    party_ids = list(range(1, n + 1))
    leader_region = regions[0]

    def party_region(pid):
        return regions[(pid - 1) % len(regions)]

    ev, sg = {}, {}
    for pid in party_ids:
        ef = os.path.join(point_dir, f"party_{pid}.eval.csv")
        sf = os.path.join(point_dir, f"party_{pid}.sig.csv")
        with open(ef, encoding="utf-8") as fp:
            ev[pid] = [r for r in csv.DictReader(fp) if r["phase"] == "sign"]
        with open(sf, encoding="utf-8") as fp:
            sg[pid] = list(csv.DictReader(fp))

    reps = len(ev[1])
    lat_last, lat_first, spreads, lat_local = [], [], [], []
    leader_minus_first, last_minus_leader = [], []
    last_starters, first_starters, end_parties = Counter(), Counter(), Counter()
    inter_gaps = []
    party_start_offsets = {pid: [] for pid in party_ids}
    r1_1w, r2_1w, r3_1w = [], [], []
    r3_1w_ldr, r3_1w_nonldr = [], []

    for k in range(reps):
        t0 = {pid: int(ev[pid][k]["req_t0_real_ns"]) for pid in party_ids}
        t1 = {pid: int(ev[pid][k]["req_t1_real_ns"]) for pid in party_ids}

        t0_max_pid = max(party_ids, key=lambda p: t0[p])
        t0_min_pid = min(party_ids, key=lambda p: t0[p])
        t0_max, t0_min = t0[t0_max_pid], t0[t0_min_pid]
        for pid in party_ids:
            party_start_offsets[pid].append((t0[pid] - t0_min) / 1e6)

        if is_leader:
            end_pid, t1_done = 1, t1[1]
        else:
            end_pid = max(party_ids, key=lambda p: t1[p])
            t1_done = t1[end_pid]

        lat_last.append((t1_done - t0_max) / 1e6)
        lat_first.append((t1_done - t0_min) / 1e6)
        spreads.append((t0_max - t0_min) / 1e6)
        leader_minus_first.append((t0[1] - t0_min) / 1e6)
        last_minus_leader.append((t0_max - t0[1]) / 1e6)

        last_starters[t0_max_pid] += 1
        first_starters[t0_min_pid] += 1
        end_parties[end_pid] += 1

        parts = [1] if is_leader else party_ids
        if online == "quorus2":
            lat_local.append(max(float(sg[p][k]["req_latency_ms"]) for p in parts))
            waves = int(sg[1][k]["batches"])
        else:
            lat_local.append(max(float(ev[p][k]["req_latency_ms"]) for p in parts))
            waves = int(ev[1][k]["waves"])

        if waves == 1:
            r1_1w.append(statistics.mean(float(sg[p][k]["r1_bytes"]) for p in party_ids))
            r2_1w.append(statistics.mean(float(sg[p][k]["r2_bytes"]) for p in party_ids))
            r3_1w.append(statistics.mean(float(sg[p][k]["r3_bytes"]) for p in party_ids))
            r3_1w_ldr.append(float(sg[1][k]["r3_bytes"]))
            if n > 1:
                r3_1w_nonldr.append(
                    statistics.mean(float(sg[p][k]["r3_bytes"]) for p in party_ids if p != 1)
                )

        if k > 0:
            prev_t1 = int(ev[1][k - 1]["req_t1_real_ns"])
            inter_gaps.append((t0[1] - prev_t1) / 1e6)

    top_last_pid, top_last_cnt = last_starters.most_common(1)[0]
    top_first_pid, top_first_cnt = first_starters.most_common(1)[0]
    top_end_pid, top_end_cnt = end_parties.most_common(1)[0]

    def rtt_to_leader(pid):
        return rtt_mat.get(leader_region, {}).get(party_region(pid), 0.0)

    last_top3 = ", ".join(
        f"P{pid}({party_region(pid)}, RTT1={rtt_to_leader(pid):.1f}ms):{cnt}"
        for pid, cnt in last_starters.most_common(3)
    )
    first_top3 = ", ".join(
        f"P{pid}({party_region(pid)}, RTT1={rtt_to_leader(pid):.1f}ms):{cnt}"
        for pid, cnt in first_starters.most_common(3)
    )

    return {
        "reps": reps,
        "lat_last_med": quantile(lat_last, 0.5),
        "lat_last_mean": statistics.mean(lat_last),
        "lat_last_p95": quantile(lat_last, 0.95),
        "lat_first_med": quantile(lat_first, 0.5),
        "lat_first_mean": statistics.mean(lat_first),
        "lat_first_p95": quantile(lat_first, 0.95),
        "spread_med": quantile(spreads, 0.5),
        "spread_max": max(spreads),
        "lat_local_med": quantile(lat_local, 0.5),
        "leader_minus_first_med": quantile(leader_minus_first, 0.5),
        "last_minus_leader_med": quantile(last_minus_leader, 0.5),
        "top_last_pid": top_last_pid,
        "top_last_region": party_region(top_last_pid),
        "top_last_rtt1": rtt_to_leader(top_last_pid),
        "top_last_pct": 100.0 * top_last_cnt / reps,
        "last_top3": last_top3,
        "top_first_pid": top_first_pid,
        "top_first_region": party_region(top_first_pid),
        "top_first_rtt1": rtt_to_leader(top_first_pid),
        "top_first_pct": 100.0 * top_first_cnt / reps,
        "first_top3": first_top3,
        "top_end_pid": top_end_pid,
        "top_end_region": party_region(top_end_pid),
        "top_end_pct": 100.0 * top_end_cnt / reps,
        "inter_gap_p1_med": quantile(inter_gaps, 0.5) if inter_gaps else None,
        "r1_1w_bytes": statistics.mean(r1_1w) if r1_1w else None,
        "r2_1w_bytes": statistics.mean(r2_1w) if r2_1w else None,
        "r3_1w_bytes": statistics.mean(r3_1w) if r3_1w else None,
        "r3_1w_ldr_bytes": statistics.mean(r3_1w_ldr) if r3_1w_ldr else None,
        "r3_1w_nonldr_bytes": statistics.mean(r3_1w_nonldr) if r3_1w_nonldr else None,
        "party_start_offset_med": {
            pid: quantile(party_start_offsets[pid], 0.5) for pid in party_ids
        },
    }


def analyze_mithril_bracket(point_dir, meta):
    n = int(meta["n"])
    party_ids = list(range(n))
    rows = {}
    for pid in party_ids:
        with open(os.path.join(point_dir, f"party_{pid}.csv"), encoding="utf-8") as fp:
            rows[pid] = list(csv.DictReader(fp))
    reps = len(rows[0])
    lat_last, lat_first, spreads, inter_gaps = [], [], [], []
    for k in range(reps):
        t0 = [int(rows[p][k]["req_t0_real_ns"]) for p in party_ids]
        t1 = [int(rows[p][k]["req_t1_real_ns"]) for p in party_ids]
        lat_last.append((max(t1) - max(t0)) / 1e6)
        lat_first.append((max(t1) - min(t0)) / 1e6)
        spreads.append((max(t0) - min(t0)) / 1e6)
        if k > 0:
            inter_gaps.append(
                (int(rows[0][k]["req_t0_real_ns"]) - int(rows[0][k - 1]["req_t1_real_ns"])) / 1e6
            )
    return {
        "reps": reps,
        "lat_last_med": quantile(lat_last, 0.5),
        "lat_first_med": quantile(lat_first, 0.5),
        "spread_med": quantile(spreads, 0.5),
        "inter_gap_p1_med": quantile(inter_gaps, 0.5) if inter_gaps else None,
    }


def audit_verification(results_dir, mh_rows):
    audit = []
    for pt in sorted(os.listdir(results_dir)):
        pdir = os.path.join(results_dir, pt)
        mp = os.path.join(pdir, "meta.json")
        if not os.path.isdir(pdir) or not os.path.exists(mp):
            continue
        with open(mp, encoding="utf-8") as fp:
            meta = json.load(fp)
        online = meta.get("online", "abort")
        release = meta.get("release", "all")
        sys_name = classify_system(online, release)
        n = int(meta["n"])
        param = f"ML-DSA-{meta['param']}"
        reps_exp = int(meta["reps"])

        vpath = os.path.join(pdir, "verify.txt")
        v_exists = os.path.exists(vpath)
        v_text = open(vpath, encoding="utf-8").read().strip() if v_exists else ""
        sigs_sha_exists = os.path.exists(os.path.join(pdir, "sigs.sha256"))

        csv_verified_count = 0
        csv_total_count = 0
        all_parties_ok = True
        if online in ("abort", "quorus2"):
            for pid in range(1, n + 1):
                with open(os.path.join(pdir, f"party_{pid}.eval.csv"), encoding="utf-8") as fp:
                    erows = [r for r in csv.DictReader(fp) if r["phase"] == "sign"]
                if len(erows) != reps_exp or any(int(r["verified"]) != 1 for r in erows):
                    all_parties_ok = False
                if pid == 1:
                    csv_total_count = len(erows)
                    csv_verified_count = sum(1 for r in erows if int(r["verified"]) == 1)
        elif online == "beskar":
            by_sig = defaultdict(list)
            with open(os.path.join(pdir, "party_1.csv"), encoding="utf-8") as fp:
                for r in csv.DictReader(fp):
                    by_sig[int(r["sig_idx"])].append(r)
            csv_total_count = len(by_sig)
            csv_verified_count = sum(
                1 for srows in by_sig.values() if any(int(r["verified"]) == 1 for r in srows)
            )
            all_parties_ok = csv_total_count == reps_exp and csv_verified_count == reps_exp
        elif online == "mithril":
            for pid in range(n):
                with open(os.path.join(pdir, f"party_{pid}.csv"), encoding="utf-8") as fp:
                    mrows = list(csv.DictReader(fp))
                if len(mrows) != reps_exp or any(int(r["verified"]) != 1 for r in mrows):
                    all_parties_ok = False
                if pid == 0:
                    csv_total_count = len(mrows)
                    csv_verified_count = sum(1 for r in mrows if int(r["verified"]) == 1)

        csv_row = mh_rows.get(pt, {})
        clock_note = csv_row.get("clock_note", meta.get("clock_note", ""))
        max_ofs, max_disp = parse_clock_note(clock_note)

        v_pass = (
            (v_exists and f"verified={reps_exp}/{reps_exp}" in v_text and all_parties_ok)
            if online in ("abort", "quorus2")
            else all_parties_ok
        )

        pass_id = "A" if pt.startswith("rA_") else ("B" if pt.startswith("rB_") else "single")
        audit.append({
            "point": pt,
            "pass": pass_id,
            "param": param,
            "n": n,
            "system": sys_name,
            "reps_expected": reps_exp,
            "completed_csv": int(csv_row.get("completed", 0) or 0),
            "failed_csv": int(csv_row.get("failed", 0) or 0),
            "exhaustions": int(csv_row.get("attempt_cap_exhaustions", 0) or 0),
            "csv_verified": f"{csv_verified_count}/{csv_total_count}",
            "verify_txt_exists": v_exists,
            "verify_txt": v_text,
            "sigs_sha256_exists": sigs_sha_exists,
            "audit_ok": v_pass,
            "clock_note": clock_note,
            "max_ofs_ms": max_ofs if max_ofs is not None else "",
            "max_disp_ms": max_disp if max_disp is not None else "",
        })
    return audit


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_rtt = os.path.normpath(os.path.join(script_dir, "..", "wan", "aws7_rtt.csv"))

    ap = argparse.ArgumentParser(description="Analyze real multi-host WAN signing measurements.")
    ap.add_argument("--results-dir", required=True, help="Directory with per-point subdirs from mh.sh")
    ap.add_argument("--multihost-csv", default="", help="Path to multihost_sign.csv (default: <results-dir>/multihost_sign.csv)")
    ap.add_argument("--rtt", default="", help="Path to measured RTT CSV (default: <results-dir>/rtt_measured.csv or scripts/wan/aws7_rtt.csv)")
    ap.add_argument("--emul-csv", default="", help="Optional emulated-WAN CSV (wan_paired_sign.csv schema) for comparison")
    ap.add_argument("--out-dir", required=True, help="Output directory for CSVs and report.md")
    args = ap.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    mh_csv = args.multihost_csv or os.path.join(results_dir, "multihost_sign.csv")
    rtt_csv = args.rtt
    if not rtt_csv:
        cand = os.path.join(results_dir, "rtt_measured.csv")
        rtt_csv = cand if os.path.isfile(cand) else default_rtt
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    regions, rtt_mat = load_rtt(rtt_csv) if os.path.isfile(rtt_csv) else (DEFAULT_REGIONS, {})
    mh_rows = load_multihost_csv(mh_csv)
    emul_rows = load_emul_csv(args.emul_csv)

    grouped = defaultdict(dict)
    for pt, r in mh_rows.items():
        p_id = "A" if pt.startswith("rA_") else ("B" if pt.startswith("rB_") else "B")
        sys_name = classify_system(r["online"], r["release"])
        key = (r["param_set"], int(r["n"]), sys_name)
        grouped[key][p_id] = r

    def sort_key(k):
        param, n, sys_name = k
        idx = SYS_ORDER.index(sys_name) if sys_name in SYS_ORDER else 99
        return (param, n, idx)

    summary_rows = []
    for key in sorted(grouped.keys(), key=sort_key):
        param, n, sys_name = key
        rA = grouped[key].get("A")
        rB = grouped[key].get("B")
        em = emul_rows.get((param, n, sys_name))

        medA = float(rA["lat_req_median_ms"]) if rA else None
        meanA = float(rA["lat_req_mean_ms"]) if rA else None
        p95A = float(rA["lat_req_p95_ms"]) if rA else None
        medB = float(rB["lat_req_median_ms"]) if rB else None
        meanB = float(rB["lat_req_mean_ms"]) if rB else None
        p95B = float(rB["lat_req_p95_ms"]) if rB else None

        em_med = float(em["lat_req_median_ms"]) if em else None
        em_mean = float(em["lat_req_mean_ms"]) if em else None
        em_p95 = float(em["lat_req_p95_ms"]) if em else None

        ratio_B_em_med = (medB / em_med) if (medB is not None and em_med) else None
        ratio_B_em_mean = (meanB / em_mean) if (meanB is not None and em_mean) else None
        ratio_B_em_p95 = (p95B / em_p95) if (p95B is not None and em_p95) else None
        ratio_A_B_med = (medA / medB) if (medA is not None and medB) else None
        ratio_A_B_mean = (meanA / meanB) if (meanA is not None and meanB) else None

        ref_r = rB or rA
        summary_rows.append({
            "param_set": param,
            "n": n,
            "system": sys_name,
            "system_label": SYS_LABEL.get(sys_name, sys_name),
            "passA_med_ms": f"{medA:.1f}" if medA is not None else "",
            "passA_mean_ms": f"{meanA:.1f}" if meanA is not None else "",
            "passA_p95_ms": f"{p95A:.1f}" if p95A is not None else "",
            "passB_med_ms": f"{medB:.1f}" if medB is not None else "",
            "passB_mean_ms": f"{meanB:.1f}" if meanB is not None else "",
            "passB_p95_ms": f"{p95B:.1f}" if p95B is not None else "",
            "emul_med_ms": f"{em_med:.1f}" if em_med is not None else "",
            "emul_mean_ms": f"{em_mean:.1f}" if em_mean is not None else "",
            "emul_p95_ms": f"{em_p95:.1f}" if em_p95 is not None else "",
            "realB_over_emul_med": f"{ratio_B_em_med:.4f}" if ratio_B_em_med is not None else "",
            "realB_over_emul_mean": f"{ratio_B_em_mean:.4f}" if ratio_B_em_mean is not None else "",
            "realB_over_emul_p95": f"{ratio_B_em_p95:.4f}" if ratio_B_em_p95 is not None else "",
            "realB_minus_emul_med_ms": f"{medB - em_med:+.1f}" if (medB is not None and em_med is not None) else "",
            "passA_over_passB_med": f"{ratio_A_B_med:.4f}" if ratio_A_B_med is not None else "",
            "passA_over_passB_mean": f"{ratio_A_B_mean:.4f}" if ratio_A_B_mean is not None else "",
            "passA_minus_passB_med_ms": f"{medA - medB:+.1f}" if (medA is not None and medB is not None) else "",
            "bytes_per_party_B": ref_r["bytes_per_party"] if ref_r else "",
            "r1_bytes_B": ref_r["r1_bytes_per_party"] if ref_r else "",
            "r2_bytes_B": ref_r["r2_bytes_per_party"] if ref_r else "",
            "r3_bytes_B": ref_r["r3_bytes_per_party"] if ref_r else "",
            "waves_mean_B": ref_r["waves_per_sig_mean"] if ref_r else "",
        })

    if summary_rows:
        with open(os.path.join(out_dir, "summary_table.csv"), "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(summary_rows)

    bracket_rows = []
    bracket_by_point = {}
    for key in sorted(grouped.keys(), key=sort_key):
        param, n, sys_name = key
        if sys_name not in ("sieve_all", "sieve_leader", "quorus2"):
            continue
        em = emul_rows.get((param, n, sys_name))
        em_med = float(em["lat_req_median_ms"]) if em else None
        for p_id in ("A", "B"):
            r = grouped[key].get(p_id)
            if not r:
                continue
            pt = r["points"].strip()
            pdir = os.path.join(results_dir, pt)
            mp = os.path.join(pdir, "meta.json")
            if not os.path.isfile(mp):
                continue
            with open(mp, encoding="utf-8") as fp:
                meta = json.load(fp)
            b = analyze_point_bracket(pdir, meta, regions, rtt_mat)
            bracket_by_point[pt] = b
            csv_med = float(r["lat_req_median_ms"])
            recomp_diff = b["lat_last_med"] - csv_med
            in_bracket = (b["lat_last_med"] <= em_med <= b["lat_first_med"]) if em_med is not None else None
            bracket_rows.append({
                "point": pt,
                "pass": p_id,
                "param_set": param,
                "n": n,
                "system": sys_name,
                "lat_last_med_ms": f"{b['lat_last_med']:.1f}",
                "csv_lat_req_med_ms": f"{csv_med:.1f}",
                "recomp_diff_ms": f"{recomp_diff:+.3f}",
                "lat_first_med_ms": f"{b['lat_first_med']:.1f}",
                "spread_med_ms": f"{b['spread_med']:.1f}",
                "spread_max_ms": f"{b['spread_max']:.1f}",
                "lat_local_med_ms": f"{b['lat_local_med']:.1f}",
                "emul_med_ms": f"{em_med:.1f}" if em_med is not None else "",
                "emul_minus_last_ms": f"{em_med - b['lat_last_med']:+.1f}" if em_med is not None else "",
                "first_minus_emul_ms": f"{b['lat_first_med'] - em_med:+.1f}" if em_med is not None else "",
                "emul_in_bracket": str(in_bracket) if in_bracket is not None else "",
                "leader_minus_first_med_ms": f"{b['leader_minus_first_med']:.1f}",
                "last_minus_leader_med_ms": f"{b['last_minus_leader_med']:.1f}",
                "top_last_starter": f"P{b['top_last_pid']} ({b['top_last_region']}, RTT1={b['top_last_rtt1']:.1f}ms, {b['top_last_pct']:.1f}%)",
                "last_top3": b["last_top3"],
                "top_first_starter": f"P{b['top_first_pid']} ({b['top_first_region']}, RTT1={b['top_first_rtt1']:.1f}ms, {b['top_first_pct']:.1f}%)",
                "first_top3": b["first_top3"],
                "inter_gap_p1_med_ms": f"{b['inter_gap_p1_med']:.1f}" if b["inter_gap_p1_med"] is not None else "",
            })

    if bracket_rows:
        with open(os.path.join(out_dir, "bracket_analysis.csv"), "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(bracket_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(bracket_rows)

    mithril_info = {}
    for key in sorted(grouped.keys(), key=sort_key):
        if key[2] == "mithril":
            for p_id in ("A", "B"):
                r = grouped[key].get(p_id)
                if not r:
                    continue
                pt = r["points"].strip()
                pdir = os.path.join(results_dir, pt)
                mp = os.path.join(pdir, "meta.json")
                if os.path.isfile(mp):
                    with open(mp, encoding="utf-8") as fp:
                        meta = json.load(fp)
                    mithril_info[pt] = analyze_mithril_bracket(pdir, meta)

    tcp_rows = []
    for key in sorted(grouped.keys(), key=sort_key):
        param, n, sys_name = key
        rA = grouped[key].get("A")
        rB = grouped[key].get("B")
        if not (rA and rB):
            continue
        ptB = rB["points"].strip()
        ptA = rA["points"].strip()
        medA = float(rA["lat_req_median_ms"])
        medB = float(rB["lat_req_median_ms"])
        bpp_B = float(rB["bytes_per_party"])
        waves_B = float(rB["waves_per_sig_mean"])
        peers = max(n - 1, 1)

        r1_peer = r2_peer = r3_peer = None
        note = ""
        gap_A = gap_B = None
        if sys_name in ("sieve_all", "sieve_leader", "quorus2") and ptB in bracket_by_point and ptA in bracket_by_point:
            bB = bracket_by_point[ptB]
            bA = bracket_by_point[ptA]
            gap_A = bA["inter_gap_p1_med"]
            gap_B = bB["inter_gap_p1_med"]
            if bB["r1_1w_bytes"] is not None:
                r1_peer = bB["r1_1w_bytes"] / peers
                r2_peer = bB["r2_1w_bytes"] / peers
                if sys_name == "sieve_leader":
                    r3_peer = bB["r3_1w_nonldr_bytes"]
                    note = "R3 non-leader->leader (1 peer)"
                else:
                    r3_peer = bB["r3_1w_bytes"] / peers
        elif sys_name == "beskar":
            pdir = os.path.join(results_dir, ptB)
            p1f = os.path.join(pdir, "party_1.csv")
            p2f = os.path.join(pdir, "party_2.csv")
            if os.path.isfile(p1f) and os.path.isfile(p2f):
                with open(p1f, encoding="utf-8") as fp:
                    p1_row = next(csv.DictReader(fp))
                with open(p2f, encoding="utf-8") as fp:
                    p2_row = next(csv.DictReader(fp))
                ldr_batch = float(p1_row["payload_bytes_sent"])
                nonldr_batch = float(p2_row["payload_bytes_sent"])
                note = (
                    f"1-batch: leader {ldr_batch / peers:.0f} B/peer; "
                    f"non-leader {nonldr_batch:.0f} B (+{nonldr_batch - ldr_batch:.0f} B R3->leader)"
                )
        elif sys_name == "mithril":
            if ptA in mithril_info and ptB in mithril_info:
                gap_A = mithril_info[ptA]["inter_gap_p1_med"]
                gap_B = mithril_info[ptB]["inter_gap_p1_med"]
            r1_peer = float(rB["r1_bytes_per_party"]) / waves_B / peers
            r2_peer = float(rB["r2_bytes_per_party"]) / waves_B / peers
            r3_peer = float(rB["r3_bytes_per_party"]) / waves_B / peers
            note = "per attempt (n=2, 1 peer)"

        tcp_rows.append({
            "param_set": param,
            "n": n,
            "system": sys_name,
            "passA_med_ms": f"{medA:.1f}",
            "passB_med_ms": f"{medB:.1f}",
            "ratio_A_over_B": f"{medA / medB:.4f}",
            "delta_A_minus_B_ms": f"{medA - medB:+.1f}",
            "bytes_per_party_B": f"{bpp_B:.0f}",
            "bytes_per_party_per_wave_B": f"{bpp_B / waves_B:.0f}",
            "r1_bytes_per_peer_1w": f"{r1_peer:.0f}" if r1_peer is not None else "",
            "r2_bytes_per_peer_1w": f"{r2_peer:.0f}" if r2_peer is not None else "",
            "r3_bytes_per_peer_1w": f"{r3_peer:.0f}" if r3_peer is not None else "",
            "gap_p1_A_ms": f"{gap_A:.1f}" if gap_A is not None else "",
            "gap_p1_B_ms": f"{gap_B:.1f}" if gap_B is not None else "",
            "note": note,
        })

    if tcp_rows:
        with open(os.path.join(out_dir, "tcp_analysis.csv"), "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(tcp_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(tcp_rows)

    audit_rows = audit_verification(results_dir, mh_rows)
    if audit_rows:
        with open(os.path.join(out_dir, "verification_audit.csv"), "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(audit_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(audit_rows)

    ofs_vals = [float(r["max_ofs_ms"]) for r in audit_rows if r["max_ofs_ms"] != ""]
    disp_vals = [float(r["max_disp_ms"]) for r in audit_rows if r["max_disp_ms"] != ""]

    lines = ["# Real Multi-Region WAN Analysis Report\n"]
    lines.append("## 1. Summary Table (Pass A vs Pass B vs Emulated)\n")
    lines.append(
        "| Param | n | System | Pass A med / mean / p95 (ms) | Pass B med / mean / p95 (ms) | Emul med (ms) | B/Emul med | A/B med |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        a_s = f"{r['passA_med_ms']} / {r['passA_mean_ms']} / {r['passA_p95_ms']}" if r["passA_med_ms"] else "--"
        b_s = f"{r['passB_med_ms']} / {r['passB_mean_ms']} / {r['passB_p95_ms']}" if r["passB_med_ms"] else "--"
        em_s = r["emul_med_ms"] if r["emul_med_ms"] else "--"
        rat_s = f"{float(r['realB_over_emul_med']):.3f}x" if r["realB_over_emul_med"] else "--"
        ab_s = f"{float(r['passA_over_passB_med']):.3f}x" if r["passA_over_passB_med"] else "--"
        lines.append(f"| {r['param_set']} | {r['n']} | {r['system_label']} | {a_s} | {b_s} | {em_s} | {rat_s} | {ab_s} |")

    if bracket_rows:
        lines.append("\n## 2. Start-Spread Bracket Analysis\n")
        max_recomp = max(abs(float(r["recomp_diff_ms"])) for r in bracket_rows)
        lines.append(f"Max |recomputed lat_last_med - CSV lat_req_median_ms|: {max_recomp:.4f} ms.\n")
        for p_id in ("B", "A"):
            sub = [r for r in bracket_rows if r["pass"] == p_id]
            if not sub:
                continue
            lines.append(f"### Pass {p_id}\n")
            lines.append(
                "| Param | n | System | lat_last (ms) | Emul med (ms) | lat_first (ms) | Spread med (ms) | In [last,first]? | Top last starter | Top first starter |"
            )
            lines.append("|---|---:|---|---:|---:|---:|---:|---|---|---|")
            for r in sub:
                lines.append(
                    f"| {r['param_set']} | {r['n']} | {r['system']} | {r['lat_last_med_ms']} | "
                    f"{r['emul_med_ms'] or '--'} | {r['lat_first_med_ms']} | {r['spread_med_ms']} | "
                    f"{r['emul_in_bracket'] or '--'} | {r['top_last_starter']} | {r['top_first_starter']} |"
                )
            lines.append("")

    if tcp_rows:
        lines.append("\n## 3. TCP Slow-Start-After-Idle Sensitivity (Pass A vs Pass B)\n")
        lines.append("| Param | n | System | Pass A med (ms) | Pass B med (ms) | A/B | A-B (ms) | Bytes/party (B) |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for r in tcp_rows:
            lines.append(
                f"| {r['param_set']} | {r['n']} | {r['system']} | {r['passA_med_ms']} | {r['passB_med_ms']} | "
                f"{float(r['ratio_A_over_B']):.3f}x | {r['delta_A_minus_B_ms']} | {r['bytes_per_party_B']} |"
            )

    if audit_rows:
        lines.append("\n## 4. Verification and Clock Audit\n")
        total_pts = len(audit_rows)
        ok_pts = sum(1 for r in audit_rows if r["audit_ok"])
        lines.append(f"- Total points audited: {total_pts} ({ok_pts}/{total_pts} PASS)")
        if ofs_vals and disp_vals:
            lines.append(
                f"- Chrony clock sync across {len(ofs_vals)} points: "
                f"max_ofs median={quantile(ofs_vals, 0.5):.3f} ms (range {min(ofs_vals):.3f}-{max(ofs_vals):.3f} ms); "
                f"max_disp median={quantile(disp_vals, 0.5):.3f} ms (range {min(disp_vals):.3f}-{max(disp_vals):.3f} ms)."
            )
        any_fail = [r["point"] for r in audit_rows if not r["audit_ok"]]
        if any_fail:
            lines.append(f"- FAILED points: {any_fail}")

    report_text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fp:
        fp.write(report_text)
    print(f"Wrote analysis outputs -> {out_dir}")


if __name__ == "__main__":
    main()
