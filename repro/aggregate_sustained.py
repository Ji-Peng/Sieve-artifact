#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sustained-throughput point planner and aggregator (points.csv, saturation.csv).

Usage:
  aggregate_sustained.py <points.csv> <saturation.csv> <sustained_raw_dir>
"""
from __future__ import annotations

from collections import defaultdict
import csv
import glob
import json
import math
import os
import statistics
import sys

R_BPS = 1e9

# param: B, K, attempts/sig {balanced, economy}, {n: (wire bytes/batch, CPU s/batch)}
PREP = {
    65: (23, 11, {"balanced": 12.20, "economy": 9.27},
         {3: (100.04e6, 1.062), 31: (187.14e6, 2.943)}),
    44: (31, 9, {"balanced": 9.94, "economy": 7.28},
         {3: (98.25e6, 0.999), 31: (183.32e6, 2.824)}),
}

ATT_REF = {
    (44, "balanced"): 9.94,
    (44, "economy"): 7.28,
    (65, "balanced"): 12.20,
    (65, "economy"): 9.27,
}

# Standard (lanes, workers) per (n, cores_per_party), plus ML-DSA-44 overrides.
SHAPE = {
    (3, 1): (4, 2),
    (3, 2): (4, 5),
    (3, 4): (4, 5),
    (31, 1): (3, 2),
    (31, 2): (4, 3),
    (31, 4): (4, 3),
}
SHAPE_P = {
    (44, 3, 2): (6, 4),
    (44, 3, 4): (6, 4),
}

INFL = {3: 1.45, 31: 1.2}
FRACS_FULL = (0.4, 0.6, 0.8, 0.95, 1.2, 1.45)


def ceilings(p: int, n: int, prof: str, c: int) -> tuple[float, float]:
    B, _K, att, tab = PREP[p]
    wire, cpu = tab[n]
    per_sig = att[prof] / B
    bw = R_BPS / 8 / (wire * per_sig)
    cp = c / (cpu * per_sig)
    return bw, cp


def expected_cap(p: int, n: int, prof: str, c: int) -> float:
    bw, cp = ceilings(p, n, prof, c)
    return min(0.85 * bw, cp / INFL[n])


def make_point_spec(
    p: int,
    n: int,
    c: int,
    prof: str,
    rel: str,
    rate: float,
    dur: int = 120,
    tag: str = "",
    prio: bool = False,
    shape: tuple[int, int] | None = None,
) -> tuple[str, int, int, list[str]]:
    S, P = shape if shape is not None else SHAPE_P.get((p, n, c), SHAPE[(n, c)])
    name = f"p{p}_n{n}_c{c}_{prof}_{rel}_r{rate:.3f}{tag}"
    args = [
        "-p", str(p),
        "-n", str(n),
        "--lanes", str(S),
        "--workers", str(P),
        "--cores-per-party", str(c),
        "--profile", prof,
        "--release", rel,
        "--rate", f"{rate:.4f}",
        "--duration", str(dur),
        "--nice-workers", "10",
        "--seed", str(1000 + int(rate * 1000)),
        "--online-priority" if prio else "--online-fifo",
    ]
    return name, n, n * c, args


def build_plan(mode: str) -> list[tuple[str, int, int, list[str]]]:
    """Return list of (point_name, n, total_cores, run_sustained_args)."""
    if mode == "quick":
        # Reduced quick step: ML-DSA-65, n=3, 2 cores/party, balanced, a few arrival rates, short duration.
        cap = expected_cap(65, 3, "balanced", 2)
        out = [
            make_point_spec(65, 3, 2, "balanced", "all", f * cap, dur=20, prio=False, shape=(2, 2))
            for f in (0.4, 0.8, 1.2)
        ]
        out.append(
            make_point_spec(65, 3, 2, "balanced", "all", 0.8 * cap, dur=20, tag="_prio", prio=True, shape=(2, 2))
        )
        return out

    # Full mode: all 253 points matching the paper's sustained-throughput grid.
    out: list[tuple[str, int, int, list[str]]] = []
    # Main FIFO grid: ML-DSA-44 (n=3 c=1,2,4; n=31 c=1) and ML-DSA-65 (n=3,31 c=1,2,4)
    grid_cfgs = [
        (44, 3, (1, 2, 4)),
        (44, 31, (1,)),
        (65, 3, (1, 2, 4)),
        (65, 31, (1, 2, 4)),
    ]
    for p, n, cs in grid_cfgs:
        for c in cs:
            for prof in ("balanced", "economy"):
                cap = expected_cap(p, n, prof, c)
                for rel in ("all", "leader"):
                    for f in FRACS_FULL:
                        out.append(make_point_spec(p, n, c, prof, rel, f * cap, dur=120, prio=False))

    # Strict online egress priority (_prio) points
    cap_65_3_4 = expected_cap(65, 3, "balanced", 4)
    for f in (0.4, 0.8, 0.95, 1.2):
        out.append(make_point_spec(65, 3, 4, "balanced", "all", f * cap_65_3_4, dur=120, tag="_prio", prio=True))
    cap_65_31_4 = expected_cap(65, 31, "balanced", 4)
    for f in (0.4, 0.8, 1.2):
        out.append(make_point_spec(65, 31, 4, "balanced", "all", f * cap_65_31_4, dur=120, tag="_prio", prio=True))

    # Deeper preprocessing pipeline (_w16: 4 lanes x 4 workers) at n=31
    cap_65_31_2 = expected_cap(65, 31, "balanced", 2)
    for rel in ("all", "leader"):
        out.append(make_point_spec(65, 31, 2, "balanced", rel, 1.3 * cap_65_31_2, dur=120, tag="_w16", prio=False, shape=(4, 4)))
    for f in (1.3, 1.6):
        for rel in ("all", "leader"):
            out.append(make_point_spec(65, 31, 4, "balanced", rel, f * cap_65_31_4, dur=120, tag="_w16", prio=False, shape=(4, 4)))
    return out


def pct(v: list[float], q: float) -> float:
    if not v:
        return float("nan")
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def analyze_point(d: str) -> dict[str, object]:
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    n, lanes, c = int(meta["n"]), int(meta["lanes"]), max(1, int(meta["cores_per_party"]))
    D = float(meta["duration_s"]) * 1e9
    rel = meta["release"]
    K = int(meta["K"])
    R = float(meta["bandwidth_mbps"]) * 1e6

    req: dict[tuple[int, int], dict[int, dict[str, str]]] = {}
    for f in glob.glob(os.path.join(d, "party_*_l*.req.csv")):
        with open(f, newline="", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                req.setdefault((int(r["lane"]), int(r["req"])), {})[int(r["party_id"])] = r
    pools: dict[int, list[tuple[int, int]]] = {}
    starts: dict[int, int] = {}
    for f in glob.glob(os.path.join(d, "party_1_l*.pool.csv")):
        with open(f, newline="", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                lane = int(r["lane"])
                pools.setdefault(lane, []).append((int(r["t_ns"]), int(r["level"])))
                if r["event"] == "start":
                    starts[lane] = int(r["t_ns"])
    t0 = starts[0]
    w0, w1 = t0 + 0.2 * D, t0 + D
    W = (w1 - w0) / 1e9

    lat: list[float] = []
    stall: list[float] = []
    arrivals = 0
    done = 0
    attempts: list[int] = []
    waves: list[int] = []
    on_cpu = {i: 0 for i in range(1, n + 1)}
    on_wire = {i: 0 for i in range(1, n + 1)}
    on_cpu_all: dict[int, list[int]] = {i: [] for i in range(1, n + 1)}
    on_wire_all: dict[int, list[int]] = {i: [] for i in range(1, n + 1)}
    nreq = 0
    for (_lane, _k), parts in req.items():
        if len(parts) != n:
            continue
        nreq += 1
        p1 = parts[1]
        arr = int(p1["arrival_ns"])
        end = int(p1["end_ns"]) if rel == "leader" else max(int(p["end_ns"]) for p in parts.values())
        for i, p in parts.items():
            on_cpu_all[i].append(int(p["cpu_ns"]))
            on_wire_all[i].append(int(p["wire_sent"]))
            if w0 <= int(p["end_ns"]) < w1:
                on_cpu[i] += int(p["cpu_ns"])
                on_wire[i] += int(p["wire_sent"])
        attempts.append(int(p1["attempts"]))
        waves.append(int(p1["waves"]))
        if w0 <= arr < w1:
            arrivals += 1
            lat.append((end - arr) / 1e6)
            stall.append(max(float(p["stall_ms"]) for p in parts.values()))
        if w0 <= end < w1:
            done += 1

    pr_cpu = {i: 0.0 for i in range(1, n + 1)}
    pr_wire = {i: 0.0 for i in range(1, n + 1)}
    tot_cpu = {i: 0 for i in range(1, n + 1)}
    tot_wire = {i: 0 for i in range(1, n + 1)}
    tot_ready = {i: 0 for i in range(1, n + 1)}
    batch_wall: list[float] = []
    batches_in = 0.0
    ready_in = 0
    ev_times = [int(p["end_ns"]) for parts in req.values() for p in parts.values()]
    for f in glob.glob(os.path.join(d, "party_*_l*_w*.batch.csv")):
        with open(f, newline="", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                i = int(r["party_id"])
                s, e = int(r["start_ns"]), int(r["end_ns"])
                ev_times += [s, e]
                frac = overlap(s, e, w0, w1) / max(1, e - s)
                pr_cpu[i] += frac * int(r["cpu_ns"])
                pr_wire[i] += frac * int(r["wire_sent"])
                tot_cpu[i] += int(r["cpu_ns"])
                tot_wire[i] += int(r["wire_sent"])
                tot_ready[i] += int(r["ready"])
                if i == 1:
                    batch_wall.append((e - s) / 1e9)
                    batches_in += frac
                    if w0 <= e < w1:
                        ready_in += int(r["ready"])

    evs = sorted(t for t in ev_times if w0 <= t <= w1)
    evs = [int(w0)] + evs + [int(w1)]
    max_gap = max(b - a for a, b in zip(evs, evs[1:])) / 1e9
    cpu_util = max((pr_cpu[i] + on_cpu[i]) / (c * W * 1e9) for i in pr_cpu)
    nic_util = max((pr_wire[i] + on_wire[i]) * 8 / (R * W) for i in pr_wire) if R > 0 else float("nan")

    att_run = statistics.mean(attempts) if attempts else float("nan")
    att = ATT_REF[(int(meta["param"]), meta["profile"])]
    if all(tot_ready[i] > 0 for i in tot_ready):
        prep_cpu_sig = max(
            tot_cpu[i] / tot_ready[i] * att + (statistics.mean(on_cpu_all[i]) if on_cpu_all[i] else 0.0)
            for i in tot_cpu
        ) / 1e9
        prep_wire_sig = max(
            tot_wire[i] / tot_ready[i] * att + (statistics.mean(on_wire_all[i]) if on_wire_all[i] else 0.0)
            for i in tot_wire
        )
        cpu_ceiling = c / prep_cpu_sig if prep_cpu_sig > 0 else float("nan")
        bw_ceiling = R / 8 / prep_wire_sig if R > 0 and prep_wire_sig > 0 else float("nan")
    else:
        prep_cpu_sig = prep_wire_sig = cpu_ceiling = bw_ceiling = float("nan")

    ev = sorted((t, lane, lvl) for lane, v in pools.items() for t, lvl in v)
    cur = {lane: 0 for lane in pools}
    acc = low = 0.0
    tprev = None
    for t, lane, lvl in ev:
        if tprev is not None:
            a, b = max(tprev, w0), min(t, w1)
            if b > a:
                acc += sum(cur.values()) * (b - a)
                low += sum((b - a) for ln in cur if cur[ln] < K)
        cur[lane] = lvl
        tprev = t
    if tprev is not None and tprev < w1:
        a = max(tprev, w0)
        acc += sum(cur.values()) * (w1 - a)
        low += sum((w1 - a) for ln in cur if cur[ln] < K)
    pool_mean = acc / (w1 - w0)
    pool_low = low / ((w1 - w0) * max(1, len(pools)))

    return dict(
        name=os.path.basename(d.rstrip("/")),
        param=int(meta["param"]),
        n=n,
        cores=int(meta["cores_per_party"]),
        profile=meta["profile"],
        release=rel,
        lanes=lanes,
        workers=int(meta["workers"]),
        variant="prio" if meta.get("online_priority", 0) else "base",
        pool_target=int(meta["pool_target"]),
        rate=meta["rate"],
        duration_s=meta["duration_s"],
        offered_rate=round(arrivals / W, 4),
        achieved_rate=round(done / W, 4),
        supply_rate=round(ready_in / att / W, 4),
        requests=nreq,
        window_requests=len(lat),
        lat_median_ms=round(pct(lat, 0.5), 1) if lat else "",
        lat_mean_ms=round(statistics.mean(lat), 1) if lat else "",
        lat_p95_ms=round(pct(lat, 0.95), 1) if lat else "",
        lat_p99_ms=round(pct(lat, 0.99), 1) if lat else "",
        lat_max_ms=round(max(lat), 1) if lat else "",
        stall_mean_ms=round(statistics.mean(stall), 1) if stall else "",
        attempts_per_sig_run=round(att_run, 3) if not math.isnan(att_run) else "",
        waves_per_sig=round(statistics.mean(waves), 3) if waves else "",
        pool_mean=round(pool_mean, 1),
        pool_frac_below_K=round(pool_low, 3),
        batches_per_s=round(batches_in / W, 4),
        batch_wall_median_s=round(pct(batch_wall, 0.5), 2) if batch_wall else "",
        cpu_util=round(cpu_util, 3),
        nic_util=round(nic_util, 3) if not math.isnan(nic_util) else "",
        cpu_s_per_sig=round(prep_cpu_sig, 4) if not math.isnan(prep_cpu_sig) else "",
        wire_mb_per_sig=round(prep_wire_sig / 1e6, 3) if not math.isnan(prep_wire_sig) else "",
        cpu_ceiling=round(cpu_ceiling, 3) if not math.isnan(cpu_ceiling) else "",
        bw_ceiling=round(bw_ceiling, 3) if not math.isnan(bw_ceiling) else "",
        max_silence_s=round(max_gap, 1),
        t0_ns=t0,
        w0_ns=int(w0),
        w1_ns=int(w1),
    )


def std_shape(r: dict[str, object]) -> bool:
    key = (int(r["param"]), int(r["n"]), int(r["cores"]))
    S, P = SHAPE_P.get(key, SHAPE.get((int(r["n"]), int(r["cores"])), (int(r["lanes"]), int(r["workers"]))))
    return int(r["lanes"]) == S and int(r["workers"]) == P


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    valid = [r for r in rows if float(r["max_silence_s"]) <= 30.0]
    base_std = [r for r in valid if r["variant"] == "base" and std_shape(r)]
    base_all = [r for r in valid if r["variant"] == "base"]
    groups: dict[tuple[int, int, int, str, str], list[dict[str, object]]] = defaultdict(list)
    for r in (base_std if base_std else base_all):
        groups[(int(r["param"]), int(r["n"]), int(r["cores"]), str(r["profile"]), str(r["release"]))].append(r)

    sat_rows: list[dict[str, object]] = []
    for key in sorted(groups):
        p, n, c, prof, rel = key
        g = sorted(groups[key], key=lambda r: float(r["rate"]))
        over = [
            r for r in g
            if float(r["pool_frac_below_K"]) >= 0.3 or float(r["achieved_rate"]) < 0.95 * float(r["offered_rate"])
        ]
        if not over:
            over = [max(g, key=lambda r: float(r["supply_rate"]))]
        sups = [float(r["supply_rate"]) for r in over]
        sat = max(sups)
        top = max(over, key=lambda r: float(r["supply_rate"]))
        p95_vals = [float(r["lat_p95_ms"]) for r in g if r["lat_p95_ms"] != ""]
        p95_0 = min(
            (r for r in g if r["lat_p95_ms"] != ""),
            key=lambda r: float(r["offered_rate"]),
            default=None,
        )
        p95_base = float(p95_0["lat_p95_ms"]) if p95_0 is not None else (min(p95_vals) if p95_vals else float("inf"))
        stable = [
            r for r in g
            if float(r["achieved_rate"]) >= 0.95 * float(r["offered_rate"])
            and float(r["pool_frac_below_K"]) <= 0.2
            and r["lat_p95_ms"] != ""
            and float(r["lat_p95_ms"]) <= 3.0 * p95_base
        ]
        st = max((float(r["offered_rate"]) for r in stable), default=0.0)
        bw_a, cpu_a = ceilings(p, n, prof, c)
        cu = sum(float(r["cpu_util"]) for r in over) / len(over)
        nu = sum(float(r["nic_util"]) for r in over if r["nic_util"] != "") / max(1, sum(1 for r in over if r["nic_util"] != ""))
        bind = "+".join(x for x, u in (("cpu", cu), ("nic", nu)) if u >= 0.8) or "pipeline depth"
        lim = "supply" if float(top["pool_frac_below_K"]) >= 0.3 else "online"
        sat_rows.append(dict(
            param=p,
            n=n,
            cores=c,
            profile=prof,
            release=rel,
            analytic_bw_ceiling=round(bw_a, 3),
            analytic_cpu_ceiling=round(cpu_a, 3),
            inrun_bw_ceiling=top["bw_ceiling"],
            inrun_cpu_ceiling=top["cpu_ceiling"],
            saturation_rate=round(sat, 4),
            saturation_min=round(min(sups), 4),
            overloaded_points=len(over),
            stable_offered_rate=round(st, 3),
            cpu_util_overload=round(cu, 3),
            nic_util_overload=round(nu, 3),
            binding=bind,
            limited_by=lim,
            saturated_point=top["name"],
        ))
    return sat_rows


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: aggregate_sustained.py <points.csv> <saturation.csv> <raw_dir>...", file=sys.stderr)
        return 2
    points_out, sat_out = sys.argv[1], sys.argv[2]
    dirs = []
    for root in sys.argv[3:]:
        for m in sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True)):
            dirs.append(os.path.dirname(m))
    rows = []
    for d in dirs:
        try:
            rows.append(analyze_point(d))
        except Exception as exc:
            print(f"skip sustained point {d}: {exc}", file=sys.stderr)
    if not rows:
        print("No completed sustained points found.", file=sys.stderr)
        return 1
    rows.sort(key=lambda r: (int(r["param"]), int(r["n"]), int(r["cores"]), str(r["profile"]), str(r["release"]), float(r["rate"])))
    os.makedirs(os.path.dirname(os.path.abspath(points_out)), exist_ok=True)
    with open(points_out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sat_rows = summarize(rows)
    if sat_rows:
        os.makedirs(os.path.dirname(os.path.abspath(sat_out)), exist_ok=True)
        with open(sat_out, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(sat_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(sat_rows)
    print(f"Sustained: {len(rows)} points -> {points_out}; {len(sat_rows)} saturation rows -> {sat_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
