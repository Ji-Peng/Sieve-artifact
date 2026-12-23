#!/usr/bin/env python3
"""Aggregate signing-point directories into one CSV row per configuration.

Usage: aggregate_sign.py <out.csv> <job result dir>...

Per request k the completion latency is measured from request arrival (all
parties left the start barrier) to the signature, over all waves:
the slowest party (all-to-all release) or the leader (leader-only release).
Every statistic is over these per-request values; nothing is imputed.

  lat_req_*       all completed requests (observed values).
  lat_warm_*      only the requests without a presignature refill stall (no
                  on-demand preprocessing inside the request: req_latency minus
                  the request's wave wall time <= STALL_MS at every party);
                  lat_warm_n says how many requests that is.
  notice_wire_*   mean abort-notice wire bytes sent per signature.
  traffic_*       round payload bytes plus notice wire bytes sent per signature.

Points of one configuration run with different keys (names ending _k<key>)
are pooled; `keys` counts them. 95% confidence intervals for the mean and the
p95 come from a percentile bootstrap stratified by key (2000 resamples).
Planned/completed counts come from the job manifests (manifest.tsv).
"""
import csv, glob, json, os, random, re, statistics, sys
from collections import defaultdict

STALL_MS = 20.0
BOOT = 2000


def q(xs, p):
    xs = sorted(xs)
    pos = p * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def boot_ci(groups, stat, rng):
    vals = []
    for _ in range(BOOT):
        s = []
        for g in groups:
            s += [g[rng.randrange(len(g))] for _ in range(len(g))]
        vals.append(stat(s))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def read_point(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    n = meta["n"]
    ev, sg, rss = {}, {}, []
    for i in range(1, n + 1):
        f = os.path.join(d, f"party_{i}.eval.csv")
        ev[i] = [r for r in csv.DictReader(open(f)) if r["phase"] == "sign"] if os.path.exists(f) else []
        f = os.path.join(d, f"party_{i}.sig.csv")
        sg[i] = list(csv.DictReader(open(f))) if os.path.exists(f) else []
        rf = os.path.join(d, f"party_{i}.rss")
        if os.path.exists(rf):
            t = open(rf).read().split()
            if t and t[-1].isdigit():
                rss.append(int(t[-1]))
    done = min(min(len(ev[i]), len(sg[i])) for i in ev)
    for i in ev:
        if len(ev[i]) != meta["reps"] or len(sg[i]) != meta["reps"]:
            raise SystemExit(f"incomplete request log in {d}, party {i}")
        for k, r in enumerate(ev[i]):
            if int(r["verified"]) != 1 or int(r["rep_idx"]) != k or int(sg[i][k]["sig_idx"]) != k:
                raise SystemExit(f"unverified or misaligned request in {d}, party {i}")
    leader = meta["release"] == "leader"
    reqs = []
    for k in range(done):
        parts = [1] if leader else list(range(1, n + 1))
        lat = max(float(ev[i][k]["req_latency_ms"]) for i in parts)
        gap = max(float(ev[i][k]["req_latency_ms"]) - float(ev[i][k]["latency_ms"]) for i in ev)
        reqs.append({
            "lat": lat,
            "stall": gap > STALL_MS,
            "att": int(ev[1][k]["attempts"]),
            "waves": int(ev[1][k]["waves"]),
        })
    starts = []
    if all(sg[i] and "req_start_ns" in sg[i][0] and sg[i][0]["req_start_ns"] for i in sg):
        for k in range(done):
            v = [int(sg[i][k]["req_start_ns"]) for i in sg]
            starts.append((max(v) - min(v)) / 1e6)
    for k, r in enumerate(reqs):
        r["spread"] = starts[k] if starts else None
    per_party = {i: ev[i][:done] for i in ev}
    per_sig = {i: sg[i][:done] for i in sg}
    return meta, reqs, per_party, per_sig, rss


def main():
    out = sys.argv[1]
    man = {}
    for a in sys.argv[2:]:
        for mf in glob.glob(os.path.join(a, "**", "manifest.tsv"), recursive=True):
            for line in open(mf):
                f = line.rstrip("\n").split("\t")
                if len(f) >= 3:
                    if f[0] in man:
                        raise SystemExit(f"duplicate manifest point: {f[0]}")
                    man[f[0]] = {"planned": int(f[1]), "status": f[2], "note": f[4] if len(f) > 4 else ""}
    if not man:
        raise SystemExit("no planned points in manifest.tsv")
    incomplete = []
    for name, point in man.items():
        if point["status"].startswith("SKIP"):
            if not point["note"].strip():
                raise SystemExit(f"skip without a reason: {name}")
        elif point["status"] != "OK":
            incomplete.append(name)
    dirs = {
        os.path.basename(os.path.dirname(m)): os.path.dirname(m)
        for a in sys.argv[2:]
        for m in glob.glob(os.path.join(a, "**", "meta.json"), recursive=True)
    }
    missing = [name for name, p in man.items() if p["status"] == "OK" and name not in dirs]
    unexpected = set(dirs) - set(man)
    if missing or unexpected:
        raise SystemExit(f"missing point directories: {missing}; unplanned: {sorted(unexpected)}")
    groups = defaultdict(list)
    for name in dirs:
        if man[name]["status"] == "OK":
            groups[re.sub(r"_k\d+$", "", name)].append(name)
    rng = random.Random(20261130)
    rows = []
    for cfg in sorted(groups):
        names = sorted(groups[cfg])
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
            raise SystemExit(f"no completed requests: {cfg} ({status})")
        meta = pts[0][0]
        key_fields = ("param", "online", "n", "t", "bandwidth_mbps", "bw_model", "profile", "release", "K")
        if any(any(p[0][k] != meta[k] for k in key_fields) for p in pts):
            raise SystemExit(f"inconsistent configuration across keys: {cfg}")
        if not planned:
            raise SystemExit(f"missing planned request count: {cfg}")
        reqs = [r for p in pts for r in p[1]]
        lat = [r["lat"] for r in reqs]
        warm = [r["lat"] for r in reqs if not r["stall"]]
        lat_groups = [[r["lat"] for r in p[1]] for p in pts]
        n = meta["n"]

        def pmean(field, ids):
            return statistics.mean(float(r[field]) for p in pts for i in ids for r in p[2][i])

        def smean(field):
            return statistics.mean(float(r[field]) for p in pts for i in p[3] for r in p[3][i])

        def nmean(field, ids):
            vals = [float(r.get(field) or 0) for p in pts for i in ids for r in p[3][i]]
            return statistics.mean(vals) if vals else 0.0

        allp = list(range(1, n + 1))
        rest = allp[1:]
        rss = [x for p in pts for x in p[4]]
        att = [r["att"] for r in reqs]
        wv = [r["waves"] for r in reqs]
        mlo, mhi = boot_ci(lat_groups, statistics.mean, rng)
        plo, phi = boot_ci(lat_groups, lambda s: q(s, 0.95), rng)
        dlo, dhi = boot_ci(lat_groups, statistics.median, rng)
        has_ntc = "notice_wire_sent" in pts[0][3][1][0]
        spreads = [r["spread"] for r in reqs if r["spread"] is not None]
        r0 = [p[1][0]["lat"] for p in pts if p[1] and p[1][0]["waves"] == 1]
        ow = [r["lat"] for p in pts for r in p[1][1:] if r["waves"] == 1]
        late = max(int(r["ingress_late"] or 0) for p in pts for i in allp for r in p[2][i])
        ntc_all = nmean("notice_wire_sent", allp) if has_ntc else 0.0
        ntc_ldr = nmean("notice_wire_sent", [1]) if has_ntc else 0.0
        ntc_non = nmean("notice_wire_sent", rest) if has_ntc else 0.0
        row = {
            "param_set": f"ML-DSA-{meta['param']}",
            "online": meta["online"],
            "n": n,
            "t": meta["t"],
            "bandwidth_mbps": meta["bandwidth_mbps"],
            "bw_model": meta["bw_model"],
            "profile": meta["profile"],
            "release": meta["release"],
            "r1_header": pts[0][2][1][0]["r1_header"],
            "K": meta["K"],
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
            "lat_req_p95_ms": f"{q(lat, 0.95):.1f}",
            "lat_req_p95_ci95": f"{plo:.1f}-{phi:.1f}",
            "lat_req_p99_ms": f"{q(lat, 0.99):.1f}",
            "lat_req_max_ms": f"{max(lat):.1f}",
            "stall_requests": len(reqs) - len(warm),
            "lat_warm_n": len(warm),
            "lat_warm_mean_ms": f"{statistics.mean(warm):.1f}" if warm else "",
            "lat_warm_median_ms": f"{statistics.median(warm):.1f}" if warm else "",
            "lat_warm_p95_ms": f"{q(warm, 0.95):.1f}" if warm else "",
            "lat_warm_p99_ms": f"{q(warm, 0.99):.1f}" if warm else "",
            "attempts_per_sig_mean": f"{statistics.mean(att):.3f}",
            "attempts_per_sig_p95": f"{q(att, 0.95):.0f}",
            "waves_per_sig_mean": f"{statistics.mean(wv):.3f}",
            "waves_per_sig_p95": f"{q(wv, 0.95):.0f}",
            "waves_max": max(wv),
            "bytes_per_party": f"{pmean('bytes_sent', allp):.0f}",
            "bytes_leader": f"{pmean('bytes_sent', [1]):.0f}",
            "bytes_nonleader": f"{pmean('bytes_sent', rest):.0f}",
            "wire_bytes_per_party": f"{pmean('wire_bytes_sent', allp):.0f}",
            "r1_bytes_per_party": f"{smean('r1_bytes'):.0f}",
            "r2_bytes_per_party": f"{smean('r2_bytes'):.0f}",
            "r3_bytes_per_party": f"{smean('r3_bytes'):.0f}",
            "cpu_ms_per_party": f"{pmean('cpu_ms', allp):.3f}",
            "cpu_ms_leader": f"{pmean('cpu_ms', [1]):.3f}",
            "cpu_ms_nonleader": f"{pmean('cpu_ms', rest):.3f}",
            "peak_rss_mb": f"{max(rss) / 1024:.1f}" if rss else "",
            "ingress_late_max": late,
            "notice_wire_per_party": f"{ntc_all:.0f}" if has_ntc else "",
            "notice_wire_leader": f"{ntc_ldr:.0f}" if has_ntc else "",
            "notice_wire_nonleader": f"{ntc_non:.0f}" if has_ntc else "",
            "traffic_per_party": f"{pmean('bytes_sent', allp) + ntc_all:.0f}",
            "traffic_leader": f"{pmean('bytes_sent', [1]) + ntc_ldr:.0f}",
            "traffic_nonleader": f"{pmean('bytes_sent', rest) + ntc_non:.0f}",
            "start_spread_median_ms": f"{statistics.median(spreads):.3f}" if spreads else "",
            "start_spread_max_ms": f"{max(spreads):.3f}" if spreads else "",
            "req0_lat_ms": " ".join(f"{x:.1f}" for x in r0),
            "onewave_med_ms": f"{statistics.median(ow):.1f}" if ow else "",
            "points": " ".join(names),
        }
        rows.append(row)
    if not rows:
        raise SystemExit("no completed points")
    order = {"abort": 0, "a3": 1, "b5": 2}
    po = {"balanced": 0, "economy": 1, "tail": 2}
    rows.sort(key=lambda r: (order[r["online"]], r["param_set"], -int(r["bandwidth_mbps"]), r["release"], po[r["profile"]], r["n"]))
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["failed"] or r["ingress_late_max"] or r["status"] != "OK"]
    print(f"{len(rows)} rows -> {out}; flagged (failed / late ingress / status): {len(bad)}")
    for r in bad:
        print(f"  {r['points']}: status={r['status']} failed={r['failed']} late={r['ingress_late_max']}")
    if incomplete or any(r["failed"] or r["status"] != "OK" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
