#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Merge per-protocol emulated-WAN CSVs into unified NIC-model summary files."""

from __future__ import annotations

import argparse
import csv
import glob
import os


SUMMARY_FIELDS = [
    "protocol",
    "mode",
    "param_set",
    "n",
    "t",
    "active",
    "k_parallel",
    "bandwidth_mbps",
    "bw_model",
    "repeats",
    "latency_mean_ms",
    "latency_median_ms",
    "latency_p25_ms",
    "latency_p75_ms",
    "latency_p95_ms",
    "bytes_per_party",
    "cpu_ms_per_party",
    "rounds_per_sig",
]


def load_csv(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def write_csv(path: str, fields: list[str], rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def collect_files(dirs: list[str], pattern: str) -> list[str]:
    found: list[str] = []
    for d in dirs:
        if os.path.isdir(d):
            found.extend(sorted(glob.glob(os.path.join(d, pattern))))
            found.extend(sorted(glob.glob(os.path.join(d, "*", pattern))))
    return sorted(set(found))


def norm_param(p: str) -> str:
    return p.strip().replace("ML-DSA-", "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge emulated-WAN CSV outputs.")
    parser.add_argument("--raw-wan-dir", required=True)
    parser.add_argument("--raw-robust-dir", default="")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    search_dirs = [d for d in (args.raw_wan_dir, args.raw_robust_dir) if d]

    sieve_rows: list[dict[str, str]] = []
    q2_rows: list[dict[str, str]] = []
    beskar_rows: list[dict[str, str]] = []
    mithril_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, str]] = []

    # 1. Sieve abort + robust A3/B5
    sieve_files = (
        collect_files(search_dirs, "wan_mldsa*.csv")
        + collect_files(search_dirs, "wan_a3_mldsa*.csv")
        + collect_files(search_dirs, "wan_b5_mldsa*.csv")
    )
    seen_sieve = set()
    for f in sieve_files:
        for r in load_csv(f):
            if r.get("phase") != "sign":
                continue
            bwm = r.get("bw_model", "nic") or "nic"
            key = (
                r["param_set"], r.get("online", "abort"), r["n"],
                r.get("bandwidth_mbps", "1000"), bwm,
            )
            if key in seen_sieve:
                continue
            seen_sieve.add(key)
            sieve_rows.append(r)
            onl = r.get("online", "abort")
            mode_str = {"abort": "all-to-all", "a3": "robust-A3", "b5": "robust-B5"}.get(onl, onl)
            summary_rows.append({
                "protocol": "Sieve",
                "mode": mode_str,
                "param_set": norm_param(r["param_set"]),
                "n": r["n"],
                "t": r["t"],
                "active": r["n"],
                "k_parallel": r["kb"],
                "bandwidth_mbps": r.get("bandwidth_mbps", "1000"),
                "bw_model": bwm,
                "repeats": r["repeats"],
                "latency_mean_ms": r["latency_mean_ms"],
                "latency_median_ms": r["latency_median_ms"],
                "latency_p25_ms": r.get("latency_p25_ms", ""),
                "latency_p75_ms": r.get("latency_p75_ms", ""),
                "latency_p95_ms": r.get("latency_p95_ms", ""),
                "bytes_per_party": r["bytes_per_party"],
                "cpu_ms_per_party": r["cpu_ms_per_party"],
                "rounds_per_sig": r["rounds"],
            })

    # 2. Quorus 2.0 online
    seen_q2 = set()
    for f in collect_files(search_dirs, "wan_quorus2_mldsa*.csv"):
        for r in load_csv(f):
            if r.get("phase") != "sign":
                continue
            bwm = r.get("bw_model", "nic") or "nic"
            key = (r["param_set"], r["n"], r.get("bandwidth_mbps", "1000"), bwm)
            if key in seen_q2:
                continue
            seen_q2.add(key)
            q2_rows.append(r)
            summary_rows.append({
                "protocol": "Quorus 2.0",
                "mode": "online",
                "param_set": norm_param(r["param_set"]),
                "n": r["n"],
                "t": r["t"],
                "active": r["n"],
                "k_parallel": r["kb"],
                "bandwidth_mbps": r.get("bandwidth_mbps", "1000"),
                "bw_model": bwm,
                "repeats": r["repeats"],
                "latency_mean_ms": r["latency_mean_ms"],
                "latency_median_ms": r["latency_median_ms"],
                "latency_p25_ms": r.get("latency_p25_ms", ""),
                "latency_p75_ms": r.get("latency_p75_ms", ""),
                "latency_p95_ms": r.get("latency_p95_ms", ""),
                "bytes_per_party": r["bytes_per_party"],
                "cpu_ms_per_party": r["cpu_ms_per_party"],
                "rounds_per_sig": r["rounds"],
            })

    # 3. Beskar WAN
    seen_bk = set()
    for f in collect_files(search_dirs, "wan_beskar_summary.csv"):
        for r in load_csv(f):
            bwm = r.get("bw_model", "nic") or "nic"
            key = (r["param_set"], r["n"], r.get("bandwidth_mbps", "1000"), bwm)
            if key in seen_bk:
                continue
            seen_bk.add(key)
            beskar_rows.append(r)
            summary_rows.append({
                "protocol": "Beskar",
                "mode": "leader-only",
                "param_set": norm_param(r["param_set"]),
                "n": r["n"],
                "t": r["t"],
                "active": r["n"],
                "k_parallel": r["k"],
                "bandwidth_mbps": r.get("bandwidth_mbps", "1000"),
                "bw_model": bwm,
                "repeats": r["repeats"],
                "latency_mean_ms": r["sig_lat_mean_ms"],
                "latency_median_ms": r["sig_lat_median_ms"],
                "latency_p25_ms": r.get("sig_lat_p25_ms", ""),
                "latency_p75_ms": r.get("sig_lat_p75_ms", ""),
                "latency_p95_ms": r.get("sig_lat_p95_ms", ""),
                "bytes_per_party": r["payload_bytes_per_party_sig"],
                "cpu_ms_per_party": r["cpu_ms_per_party_sig"],
                "rounds_per_sig": r["mean_rounds"],
            })

    # 4. Mithril WAN
    seen_mi = set()
    for f in collect_files(search_dirs, "wan_mithril_summary.csv"):
        for r in load_csv(f):
            bwm = r.get("bw_model", "nic") or "nic"
            key = (r["param_set"], r["n_star"], r["n"], r.get("bandwidth_mbps", "1000"), bwm)
            if key in seen_mi:
                continue
            seen_mi.add(key)
            mithril_rows.append(r)
            summary_rows.append({
                "protocol": "Mithril",
                "mode": f"T={r['n']}",
                "param_set": norm_param(r["param_set"]),
                "n": r["n_star"],
                "t": "",
                "active": r["n"],
                "k_parallel": r["k"],
                "bandwidth_mbps": r.get("bandwidth_mbps", "1000"),
                "bw_model": bwm,
                "repeats": r["repeats"],
                "latency_mean_ms": r["lat_mean_ms"],
                "latency_median_ms": r["lat_median_ms"],
                "latency_p25_ms": r.get("lat_p25_ms", ""),
                "latency_p75_ms": r.get("lat_p75_ms", ""),
                "latency_p95_ms": r.get("lat_p95_ms", ""),
                "bytes_per_party": r["payload_bytes_per_party"],
                "cpu_ms_per_party": r["cpu_ms_per_party"],
                "rounds_per_sig": r["mean_rounds"],
            })

    if sieve_rows:
        write_csv(os.path.join(args.out_dir, "wan_nic_sieve.csv"), list(sieve_rows[0].keys()), sieve_rows)
    if q2_rows:
        write_csv(os.path.join(args.out_dir, "wan_nic_quorus2.csv"), list(q2_rows[0].keys()), q2_rows)
    if beskar_rows:
        write_csv(os.path.join(args.out_dir, "wan_nic_beskar.csv"), list(beskar_rows[0].keys()), beskar_rows)
    if mithril_rows:
        write_csv(os.path.join(args.out_dir, "wan_nic_mithril.csv"), list(mithril_rows[0].keys()), mithril_rows)
    if summary_rows:
        write_csv(os.path.join(args.out_dir, "wan_nic_summary.csv"), SUMMARY_FIELDS, summary_rows)
        print(f"Merged {len(summary_rows)} WAN configurations into wan_nic_summary.csv")


if __name__ == "__main__":
    main()
