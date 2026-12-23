#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate fault-injection robust-mode runs into a CSV summary.

Usage: aggregate_fault.py <out.csv> <result_dir>...

Per request k, completion latency is measured from agreed T_0 to signature
completion at the slowest honest party (all-to-all release). Bytes, CPU,
verification, and blame are aggregated across all honest parties.
"""
import csv
import glob
import json
import os
import random
import re
import statistics
import sys

STALL_MS = 20.0
BOOT = 2000
RNG_SEED = 20261201


def quantile(xs, p):
    ys = sorted(xs)
    pos = p * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def boot_ci(xs, stat, rng):
    n = len(xs)
    vals = []
    for _ in range(BOOT):
        s = [xs[rng.randrange(n)] for _ in range(n)]
        vals.append(stat(s))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def parse_id_set(field):
    return {int(x) for x in field.split(";") if x}


def read_point(point_dir):
    with open(os.path.join(point_dir, "meta.json"), encoding="utf-8") as fp:
        meta = json.load(fp)
    honest = meta["honest_ids"]
    corrupt = set(meta["corrupt_ids"])
    silent = set(meta["silent_ids"])
    injected = corrupt | silent
    honest_set = set(honest)

    ev, sg, rss = {}, {}, []
    for i in honest:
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

    done = min(min(len(ev[i]), len(sg[i])) for i in honest) if honest else 0
    reqs = []
    honest_blamed = 0
    blame_exact = 0
    blame_missing = 0
    blame_total = 0
    unverified = 0
    refused = 0
    noticed_any = 0

    for k in range(done):
        lat = max(float(ev[i][k]["req_latency_ms"]) for i in honest)
        gap = max(float(ev[i][k]["req_latency_ms"]) - float(ev[i][k]["latency_ms"]) for i in honest)
        att = int(ev[honest[0]][k]["attempts"])
        wv = int(ev[honest[0]][k]["waves"])
        reqs.append({"lat": lat, "stall": gap > STALL_MS, "att": att, "waves": wv})
        for i in honest:
            r = sg[i][k]
            if int(r["verified"]) != 1 or r["outcome"] != "sig":
                unverified += 1
            if r["note"]:
                refused += 1
            bl = parse_id_set(r["blamed_ids"])
            nt = parse_id_set(r["noticed_ids"])
            if nt:
                noticed_any += 1
            blame_total += 1
            if bl & honest_set:
                honest_blamed += 1
            if bl == injected:
                blame_exact += 1
            if not injected.issubset(bl):
                blame_missing += 1

    per_eval = {i: ev[i][:done] for i in honest}
    per_sig = {i: sg[i][:done] for i in honest}
    blame = {
        "total": blame_total,
        "honest_blamed": honest_blamed,
        "exact": blame_exact,
        "missing": blame_missing,
        "unverified": unverified,
        "refused": refused,
        "noticed": noticed_any,
    }
    return meta, reqs, per_eval, per_sig, rss, blame


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: aggregate_fault.py <out.csv> <result_dir>...")
    out = sys.argv[1]
    man = {}
    for root in sys.argv[2:]:
        for mf in sorted(glob.glob(os.path.join(root, "**", "manifest.tsv"), recursive=True)):
            with open(mf, encoding="utf-8") as fp:
                for line in fp:
                    f = line.rstrip("\n").split("\t")
                    if len(f) >= 3 and f[0]:
                        man[f[0]] = {
                            "planned": int(f[1]),
                            "status": f[2],
                            "wall_s": int(f[3]) if len(f) > 3 and f[3].isdigit() else 0,
                            "note": f[4] if len(f) > 4 else "",
                        }
    dirs = {}
    for root in sys.argv[2:]:
        for mp in sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True)):
            pdir = os.path.dirname(mp)
            dirs[os.path.basename(pdir)] = pdir

    rng = random.Random(RNG_SEED)
    rows = []
    for name in sorted(dirs):
        meta, reqs, per_eval, per_sig, rss, blame = read_point(dirs[name])
        if not reqs:
            print(f"no completed requests: {name}", file=sys.stderr)
            continue
        m = man.get(name, {})
        planned = m.get("planned", meta["reps"])
        status = m.get("status", "NO_MANIFEST")
        note = m.get("note", "")
        prep_m = re.search(r"prep_s=(\d+)", note)
        exh_m = re.search(r"exhaustions=(\d+)", note)
        prep_s = int(prep_m.group(1)) if prep_m else 0
        exh = int(exh_m.group(1)) if exh_m else 0

        lat = [r["lat"] for r in reqs]
        stalls = sum(1 for r in reqs if r["stall"])
        att = [r["att"] for r in reqs]
        wv = [r["waves"] for r in reqs]

        med_lo, med_hi = boot_ci(lat, statistics.median, rng)
        mean_lo, mean_hi = boot_ci(lat, statistics.mean, rng)
        p95_lo, p95_hi = boot_ci(lat, lambda s: quantile(s, 0.95), rng)

        honest = meta["honest_ids"]

        def emean(field):
            return statistics.mean(float(r[field]) for i in honest for r in per_eval[i])

        def smean(field):
            return statistics.mean(float(r[field]) for i in honest for r in per_sig[i])

        late = max(int(r.get("ingress_late") or 0) for i in honest for r in per_eval[i])
        bytes_party = emean("bytes_sent")
        wire_party = emean("wire_bytes_sent")
        cpu_party = emean("cpu_ms")

        row = {
            "point": name,
            "param_set": f"ML-DSA-{meta['param']}",
            "online": meta["online"],
            "n": meta["n"],
            "t": meta["t"],
            "fault_kind": meta["fault_kind"],
            "n_corrupt": len(meta["corrupt_ids"]),
            "n_silent": len(meta["silent_ids"]),
            "corrupt_round": meta["corrupt_round"] if meta["corrupt_ids"] else 0,
            "corrupt_ids": ";".join(map(str, meta["corrupt_ids"])),
            "silent_ids": ";".join(map(str, meta["silent_ids"])),
            "round_timeout_ms": meta["round_timeout_ms"],
            "t0_period_ms": meta["t0_period_ms"],
            "max_attempts": meta["max_attempts"],
            "planned": planned,
            "completed": len(reqs),
            "failed": planned - len(reqs),
            "status": status,
            "prep_wall_s": prep_s,
            "stalls": stalls,
            "exhaustions": exh,
            "lat_req_median_ms": f"{statistics.median(lat):.1f}",
            "lat_req_median_ci95": f"{med_lo:.1f}-{med_hi:.1f}",
            "lat_req_mean_ms": f"{statistics.mean(lat):.1f}",
            "lat_req_mean_ci95": f"{mean_lo:.1f}-{mean_hi:.1f}",
            "lat_req_p95_ms": f"{quantile(lat, 0.95):.1f}",
            "lat_req_p95_ci95": f"{p95_lo:.1f}-{p95_hi:.1f}",
            "lat_req_p99_ms": f"{quantile(lat, 0.99):.1f}",
            "lat_req_max_ms": f"{max(lat):.1f}",
            "attempts_per_sig_mean": f"{statistics.mean(att):.3f}",
            "attempts_per_sig_p95": f"{quantile(att, 0.95):.0f}",
            "waves_per_sig_mean": f"{statistics.mean(wv):.3f}",
            "waves_per_sig_p95": f"{quantile(wv, 0.95):.0f}",
            "waves_max": max(wv),
            "kb_per_party": f"{bytes_party / 1000.0:.2f}",
            "bytes_per_party": f"{bytes_party:.0f}",
            "wire_bytes_per_party": f"{wire_party:.0f}",
            "r1_bytes_per_party": f"{smean('r1_bytes'):.0f}",
            "r2_bytes_per_party": f"{smean('r2_bytes'):.0f}",
            "r3_bytes_per_party": f"{smean('r3_bytes'):.0f}",
            "cpu_ms_per_party": f"{cpu_party:.3f}",
            "peak_rss_mb": f"{max(rss) / 1024:.1f}" if rss else "",
            "unverified": blame["unverified"],
            "refused": blame["refused"],
            "honest_blamed": blame["honest_blamed"],
            "blame_exact": f"{blame['exact']}/{blame['total']}",
            "blame_missing": blame["missing"],
            "noticed_any": blame["noticed"],
            "ingress_late_max": late,
        }
        rows.append(row)

    if not rows:
        raise SystemExit("no completed fault-injection points to aggregate")

    forder = {
        "none": 0,
        "corrupt_1": 1,
        "corrupt_t": 2,
        "corrupt_1_r2": 3,
        "silent_1": 4,
        "silent_t": 5,
        "mixed_t": 6,
    }
    rows.sort(
        key=lambda r: (
            0 if r["param_set"] == "ML-DSA-65" else 1,
            0 if r["online"] == "a3" else 1,
            int(r["n"]),
            forder.get(r["fault_kind"], 99),
        )
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {out}")
    had_bad = False
    for r in rows:
        flag = []
        if r["status"] != "OK":
            flag.append(f"status={r['status']}")
            had_bad = True
        if r["failed"]:
            flag.append(f"failed={r['failed']}")
            had_bad = True
        if r["unverified"]:
            flag.append(f"unver={r['unverified']}")
            had_bad = True
        if r["honest_blamed"]:
            flag.append(f"hblm={r['honest_blamed']}")
            had_bad = True
        if r["blame_missing"]:
            flag.append(f"bmiss={r['blame_missing']}")
            had_bad = True
        if r["stalls"]:
            flag.append(f"stalls={r['stalls']}")
        if r["refused"]:
            flag.append(f"refused={r['refused']}")
            had_bad = True
        if r["ingress_late_max"]:
            flag.append(f"late={r['ingress_late_max']}")
        fstr = ("  [FLAG: " + ", ".join(flag) + "]") if flag else ""
        print(
            f"  {r['param_set']} {r['online']} n={r['n']:>2} {r['fault_kind']:<12} "
            f"N={r['completed']:>3}/{r['planned']:<3} "
            f"med={r['lat_req_median_ms']:>6} mean={r['lat_req_mean_ms']:>6} p95={r['lat_req_p95_ms']:>6} ms "
            f"att={r['attempts_per_sig_mean']:>6} wv={r['waves_per_sig_mean']:>5} "
            f"kB={r['kb_per_party']:>7} cpu={r['cpu_ms_per_party']:>6}ms "
            f"blame={r['blame_exact']}{fstr}"
        )
    if had_bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
