#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Reproducible runner for public threshold ML-DSA baselines (Beskar and Mithril)
# on localhost separate OS processes with user-space receive-side link
# emulation matching ../scripts/run_eval.sh and ../src/net/net.c: a uniform
# one-way delay, or with --wan the emulated WAN of scripts/wan/README.md
# (region round-trip-time matrix, jitter, and a bandwidth limit per party
# interface or, with --bw-model link, per directed link, both with FIFO
# queueing; parties placed round-robin over the regions).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_ROOT="${SCRIPT_DIR}"
GO_DIR="${SCRIPT_DIR}/go"
BESKAR_DIR="${SCRIPT_DIR}/beskar"
MITHRIL_DIR="${SCRIPT_DIR}/mithril"
OUT_DIR="${REPO_ROOT}/results/raw/baselines"

ONLY="all" # all | beskar | mithril
DELAYS_STR="0 25 50 100"
BESKAR_NS_STR="3 5 7"
BESKAR_K=8
BESKAR_REPEATS=10
MITHRIL_PARAMS_STR="44 65 87"
MITHRIL_PAIRS_STR="3,2 3,3 5,3 5,5 6,3 6,4 6,5 6,6"
MITHRIL_REPEATS=10
MITHRIL_HEAVY_REPEATS=5
SKIP_BUILD=0
WAN_MODE=0
WAN_MATRIX="${REPO_ROOT}/scripts/wan/aws7_rtt.csv"
BANDWIDTHS_STR="1000 100"
JITTER_MS="0"
JITTER_FRAC="0"
BW_MODEL="nic"
PIN_CORES=1
ALLOW_OVERSUBSCRIBE=0

usage() {
    cat >&2 <<EOF
Usage: $0 [options]
  --only <all|beskar|mithril>     Which baselines to run (default: all)
  --delays "<list>"               One-way delays in ms (default: "0 25 50 100")
  --beskar-ns "<list>"            Beskar party counts n (default: "3 5 7")
  --beskar-k <int>                Beskar parallel sessions K (default: 8)
  --beskar-repeats <int>          Beskar signatures per point (default: 10)
  --mithril-params "<list>"       Mithril ML-DSA sets (default: "44 65 87")
  --mithril-pairs "<list>"        Space-separated n*,n pairs (default: "3,2 3,3 5,3 5,5 6,3 6,4 6,5 6,6")
  --mithril-repeats <int>         Mithril signatures per point (default: 10)
  --mithril-heavy-repeats <int>   Mithril repeats for ML-DSA-65 (6,5) K=1200 (default: 5)
  --out-dir <dir>                 Directory for CSV outputs (default: results/raw/baselines)
  --skip-build                    Skip fetch/build check
  --src-dir <dir>                 Directory holding beskar/, mithril/ and optionally go/
  --wan                           Emulated WAN: network points are bandwidths over
                                  the region RTT matrix instead of uniform delays
  --wan-matrix <file>             Region RTT matrix in ms (implies --wan)
  --bandwidths "<list>"           Bandwidths in Mbit/s for --wan (default: "1000 100")
  --bw-model <nic|link>           Bandwidth per party interface (nic, default) or per
                                  directed link (link) for --wan
  --jitter <ms>                   Per-frame jitter std. dev. for --wan (default: 0)
  --jitter-frac <f>               Jitter std. dev. as a fraction of each link's
                                  one-way delay for --wan (default: 0)
  --pin                           Pin each party process to a distinct physical core (default)
  --no-pin                        Disable CPU core pinning
  --allow-oversubscribe           Allow party count n when n + 1 exceeds physical cores
  --quick                         Quick smoke test (n=3, param=44, pair=3,2, delays="0 25", repeats=2)
  -h, --help                      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        --delays) DELAYS_STR="${2//,/ }"; shift 2 ;;
        --beskar-ns) BESKAR_NS_STR="${2//,/ }"; shift 2 ;;
        --beskar-k) BESKAR_K="$2"; shift 2 ;;
        --beskar-repeats) BESKAR_REPEATS="$2"; shift 2 ;;
        --mithril-params) MITHRIL_PARAMS_STR="${2//,/ }"; shift 2 ;;
        --mithril-pairs) MITHRIL_PAIRS_STR="$2"; shift 2 ;;
        --mithril-repeats) MITHRIL_REPEATS="$2"; shift 2 ;;
        --mithril-heavy-repeats) MITHRIL_HEAVY_REPEATS="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --src-dir)
            SRC_ROOT="$2"
            GO_DIR="$2/go"; BESKAR_DIR="$2/beskar"; MITHRIL_DIR="$2/mithril"
            shift 2
            ;;
        --wan) WAN_MODE=1; shift ;;
        --wan-matrix) WAN_MODE=1; WAN_MATRIX="$2"; shift 2 ;;
        --bandwidths|--bandwidth) BANDWIDTHS_STR="${2//,/ }"; shift 2 ;;
        --jitter) JITTER_MS="$2"; shift 2 ;;
        --jitter-frac) JITTER_FRAC="$2"; shift 2 ;;
        --bw-model) BW_MODEL="$2"; shift 2 ;;
        --pin) PIN_CORES=1; shift ;;
        --no-pin) PIN_CORES=0; shift ;;
        --allow-oversubscribe) ALLOW_OVERSUBSCRIBE=1; shift ;;
        --quick)
            DELAYS_STR="0 25"
            BESKAR_NS_STR="3"
            BESKAR_REPEATS=2
            MITHRIL_PARAMS_STR="44"
            MITHRIL_PAIRS_STR="3,2"
            MITHRIL_REPEATS=2
            MITHRIL_HEAVY_REPEATS=2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

# Ensure baseline checkouts and binaries exist (fetches on fresh checkout, verifies if present).
if (( SKIP_BUILD == 0 )); then
    NEED_FETCH=0
    if [[ "${ONLY}" == "all" || "${ONLY}" == "beskar" ]]; then
        [[ ! -x "${BESKAR_DIR}/tmldsa" ]] && NEED_FETCH=1
    fi
    if [[ "${ONLY}" == "all" || "${ONLY}" == "mithril" ]]; then
        [[ ! -x "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" ]] && NEED_FETCH=1
    fi
    if (( NEED_FETCH == 1 )); then
        "${SCRIPT_DIR}/fetch.sh" --only "${ONLY}" --src-dir "${SRC_ROOT}"
    else
        "${SCRIPT_DIR}/fetch.sh" --verify --only "${ONLY}" --src-dir "${SRC_ROOT}"
    fi
fi

export PATH="${GO_DIR}/bin:${PATH}"
export GOTOOLCHAIN=local

mkdir -p "${OUT_DIR}"

# Discover physical CPU core IDs (one logical CPU per physical core).
read -r -a PHYS_CORE_LIST < <(python3 - <<'PY'
import os

seen = {}
# Only CPUs this process may run on (e.g. inside a batch-job cgroup).
try:
    allowed = os.sched_getaffinity(0)
except (AttributeError, OSError):
    allowed = set(range(os.cpu_count() or 1))
phys_id = 0
cpu_id = None
core_id = None
try:
    with open("/proc/cpuinfo", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                if cpu_id is not None and core_id is not None:
                    if cpu_id in allowed:
                        seen.setdefault((phys_id, core_id), cpu_id)
                phys_id = 0
                cpu_id = None
                core_id = None
                continue
            if ":" not in line:
                continue
            k, v = [p.strip() for p in line.split(":", 1)]
            if k == "processor":
                cpu_id = int(v)
            elif k == "physical id":
                phys_id = int(v)
            elif k == "core id":
                core_id = int(v)
        if cpu_id is not None and core_id is not None:
            if cpu_id in allowed:
                seen.setdefault((phys_id, core_id), cpu_id)
except OSError:
    pass

if seen:
    print(" ".join(str(c) for c in seen.values()))
else:
    print(" ".join(str(i) for i in sorted(allowed)))
PY
)
NUM_PHYS_CORES="${#PHYS_CORE_LIST[@]}"

HAS_TASKSET=0
if command -v taskset >/dev/null 2>&1; then
    HAS_TASKSET=1
fi
TIME_BIN=""
if [[ -x /usr/bin/time ]]; then
    TIME_BIN="/usr/bin/time"
fi

check_cores_for_n() {
    local n="$1"
    if (( ALLOW_OVERSUBSCRIBE == 0 && n + 1 > NUM_PHYS_CORES )); then
        echo "Error: n=${n} requires >= $((n + 1)) physical cores (detected ${NUM_PHYS_CORES}); pass --allow-oversubscribe to override" >&2
        exit 1
    fi
}

pin_prefix_for_idx() {
    local idx="$1"
    if (( PIN_CORES == 1 && HAS_TASKSET == 1 && NUM_PHYS_CORES > 0 )); then
        local core="${PHYS_CORE_LIST[$(( idx % NUM_PHYS_CORES ))]}"
        echo "taskset -c ${core}"
    else
        echo ""
    fi
}

write_provenance() {
    local prov_file="${OUT_DIR}/provenance.txt"
    local ver_str="artifact-v1"
    if [[ -f "${REPO_ROOT}/VERSION" ]]; then
        ver_str="$(tr -d '\r\n' < "${REPO_ROOT}/VERSION")"
    fi
    local sha_fn="sha256sum"
    command -v sha256sum >/dev/null 2>&1 || sha_fn="shasum -a 256"
    local bk_sha="n/a" mi_sha="n/a"
    [[ -f "${BESKAR_DIR}/tmldsa" ]] && bk_sha="$($sha_fn "${BESKAR_DIR}/tmldsa" | awk '{print $1}')"
    [[ -f "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" ]] && mi_sha="$($sha_fn "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" | awk '{print $1}')"
    cat > "${prov_file}" <<EOF
ARTIFACT_VERSION: ${ver_str}
UTC_DATE: $(date -u +%Y-%m-%dT%H:%M:%SZ)
KERNEL: $(uname -srm)
PHYSICAL_CORES: ${NUM_PHYS_CORES}
PINNING: $(( PIN_CORES == 1 && HAS_TASKSET == 1 ))
OVERSUBSCRIBE_ALLOWED: ${ALLOW_OVERSUBSCRIBE}
WAN_MODE: ${WAN_MODE}
BESKAR_BINARY_SHA256: ${bk_sha}
MITHRIL_BINARY_SHA256: ${mi_sha}
EOF
}
write_provenance

if (( WAN_MODE == 1 )); then
    if [[ ! -f "${WAN_MATRIX}" ]]; then
        echo "Error: WAN matrix not found: ${WAN_MATRIX}" >&2
        exit 1
    fi
    WAN_MATRIX="$(cd "$(dirname "${WAN_MATRIX}")" && pwd)/$(basename "${WAN_MATRIX}")"
    DELAYS_STR="${BANDWIDTHS_STR}"
fi
read -r -a DELAYS <<< "${DELAYS_STR}"

NET_ARGS=()
NET_TAG=""
point_setup() {
    if (( WAN_MODE == 1 )); then
        NET_ARGS=(-wan-matrix="${WAN_MATRIX}" -bandwidth="$1" -jitter="${JITTER_MS}" -jitter-frac="${JITTER_FRAC}" -bw-model="${BW_MODEL}")
        NET_TAG=",wan,$1,${JITTER_MS},${JITTER_FRAC},${BW_MODEL}"
    else
        NET_ARGS=(-delay-ms="$1")
        NET_TAG=""
    fi
}
NET_HDR=""
OUT_PREFIX=""
if (( WAN_MODE == 1 )); then
    NET_HDR=",network,bandwidth_mbps,jitter_ms,jitter_frac,bw_model"
    OUT_PREFIX="wan_"
fi
read -r -a BESKAR_NS <<< "${BESKAR_NS_STR}"
read -r -a MITHRIL_PARAMS <<< "${MITHRIL_PARAMS_STR}"
read -r -a MITHRIL_PAIRS <<< "${MITHRIL_PAIRS_STR}"

launch_wrapped() {
    local idx="$1" rss_file="$2"
    shift 2
    local pin_str
    pin_str="$(pin_prefix_for_idx "${idx}")"
    local cmd=()
    if [[ -n "${pin_str}" ]]; then
        read -r -a cmd <<< "${pin_str}"
    fi
    if [[ -n "${TIME_BIN}" ]]; then
        cmd+=("${TIME_BIN}" -f "%M" -o "${rss_file}")
    fi
    cmd+=("$@")
    "${cmd[@]}"
}

max_rss_in_dir() {
    local d="$1"
    python3 - "${d}" <<'PY'
import glob, os, sys
vals = []
for p in glob.glob(os.path.join(sys.argv[1], "rss_*")):
    try:
        for line in open(p, encoding="utf-8"):
            s = line.strip()
            if s.isdigit():
                vals.append(int(s))
    except OSError:
        pass
print(max(vals) if vals else 0)
PY
}

run_beskar_point() {
    local n="$1" t="$2" k="$3" delay="$4" reps="$5" raw_csv="$6"
    check_cores_for_n "${n}"
    local tmpd
    tmpd="$(mktemp -d "${OUT_DIR}/tmp_beskar.XXXXXX")"
    local pids=()
    point_setup "${delay}"
    launch_wrapped 0 "${tmpd}/rss_1" \
        "${BESKAR_DIR}/tmldsa" -n="${n}" -t="${t}" -sessions="${k}" -repeats="${reps}" \
        "${NET_ARGS[@]}" -retry -quiet -timeout=24h -listen=/ip4/127.0.0.1/tcp/0 \
        -addr-file="${tmpd}/a1" -eval-csv="${tmpd}/p1.csv" &
    pids+=($!)
    while [[ ! -f "${tmpd}/a1" ]]; do sleep 0.02; done
    local conn
    conn="$(cat "${tmpd}/a1")"
    local i
    for (( i = 2; i <= n; i++ )); do
        launch_wrapped $(( i - 1 )) "${tmpd}/rss_${i}" \
            "${BESKAR_DIR}/tmldsa" -n="${n}" -t="${t}" "${NET_ARGS[@]}" -quiet -timeout=24h \
            -listen=/ip4/127.0.0.1/tcp/0 -connect="${conn}" \
            -addr-file="${tmpd}/a${i}" -eval-csv="${tmpd}/p${i}.csv" &
        pids+=($!)
        while [[ ! -f "${tmpd}/a${i}" ]]; do sleep 0.02; done
        conn="${conn},$(cat "${tmpd}/a${i}")"
    done
    local fail=0 pid
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then fail=1; fi
    done
    if (( fail != 0 )); then
        rm -rf "${tmpd}"
        echo "Beskar failed for n=${n} t=${t} delay=${delay}ms" >&2
        exit 1
    fi
    local peak_rss
    peak_rss="$(max_rss_in_dir "${tmpd}")"
    for (( i = 1; i <= n; i++ )); do
        tail -n +2 "${tmpd}/p${i}.csv" | sed "s/\$/${NET_TAG},${peak_rss}/" >> "${raw_csv}"
    done
    rm -rf "${tmpd}"
    echo "  [Beskar ML-DSA-44 n=${n} t=${t} K=${k} point=${delay} reps=${reps} max_rss=${peak_rss}KB] done"
}

run_mithril_point() {
    local param="$1" ns="$2" n="$3" delay="$4" reps="$5" raw_csv="$6"
    check_cores_for_n "${n}"
    local tmpd
    tmpd="$(mktemp -d "${OUT_DIR}/tmp_mithril.XXXXXX")"
    python3 - "${tmpd}/peers.conf" "${n}" <<'PY'
import socket, sys
path, n = sys.argv[1], int(sys.argv[2])
socks, ports = [], []
for _ in range(n):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
with open(path, "w", encoding="utf-8") as f:
    for i, p in enumerate(ports):
        f.write(f"{i} 127.0.0.1 {p}\n")
PY
    local pids=() i
    point_setup "${delay}"
    for (( i = 0; i < n; i++ )); do
        launch_wrapped "${i}" "${tmpd}/rss_${i}" \
            "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" \
            -param="${param}" -n-star="${ns}" -n="${n}" -id="${i}" \
            -config="${tmpd}/peers.conf" "${NET_ARGS[@]}" -repeats="${reps}" \
            -eval-csv="${tmpd}/p${i}.csv" >/dev/null &
        pids+=($!)
    done
    local fail=0 pid
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then fail=1; fi
    done
    if (( fail != 0 )); then
        rm -rf "${tmpd}"
        echo "Mithril failed for param=${param} (${ns},${n}) delay=${delay}ms" >&2
        exit 1
    fi
    local peak_rss
    peak_rss="$(max_rss_in_dir "${tmpd}")"
    for (( i = 0; i < n; i++ )); do
        tail -n +2 "${tmpd}/p${i}.csv" | sed "s/\$/${NET_TAG},${peak_rss}/" >> "${raw_csv}"
    done
    rm -rf "${tmpd}"
    echo "  [Mithril ML-DSA-${param} (${ns},${n}) point=${delay} reps=${reps} max_rss=${peak_rss}KB] done"
}

if [[ "${ONLY}" == "all" || "${ONLY}" == "beskar" ]]; then
    BESKAR_RAW="${OUT_DIR}/${OUT_PREFIX}beskar_raw.csv"
    BESKAR_SUM="${OUT_DIR}/${OUT_PREFIX}beskar_summary.csv"
    echo "param_set,n,t,k,delay_ms,party_id,sig_idx,batch_idx,accepted,wall_ms,cpu_ms,payload_bytes_sent,wire_bytes_sent,rounds,verified${NET_HDR},peak_rss_kb" > "${BESKAR_RAW}"
    for n in "${BESKAR_NS[@]}"; do
        t=$(( (n - 1) / 2 ))
        for d in "${DELAYS[@]}"; do
            run_beskar_point "${n}" "${t}" "${BESKAR_K}" "${d}" "${BESKAR_REPEATS}" "${BESKAR_RAW}"
        done
    done
    python3 - "${BESKAR_RAW}" "${BESKAR_SUM}" <<'PY'
import csv, statistics, sys
from collections import defaultdict

raw_path, sum_path = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(raw_path, encoding="utf-8")))
NET_COLS = [c for c in ("network", "bandwidth_mbps", "jitter_ms", "jitter_frac", "bw_model") if rows and c in rows[0]]


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


groups = defaultdict(list)
for r in rows:
    key = (int(r["param_set"]), int(r["n"]), int(r["t"]), int(r["k"]), 0 if NET_COLS else int(r["delay_ms"])) + tuple(r.get(c, "") for c in NET_COLS)
    groups[key].append(r)

out_rows = []
for key in sorted(groups):
    p, n, t, k, d = key[:5]
    net = dict(zip(NET_COLS, key[5:]))
    g = groups[key]
    if NET_COLS:
        d = round(statistics.mean(int(r["delay_ms"]) for r in g))
    by_sig_party = defaultdict(list)
    for r in g:
        by_sig_party[(int(r["sig_idx"]), int(r["party_id"]))].append(r)
    sigs = sorted({int(r["sig_idx"]) for r in g})
    sig_lats, batch_lats, sig_cpus, sig_payloads, sig_wires = [], [], [], [], []
    sig_rounds, sig_batches, batch_payloads, batch_wires, batch_cpus = [], [], [], [], []
    lead_pay, lead_cpu, rest_pay, rest_cpu = [], [], [], []
    all_verified = 1
    max_rss = max(int(r.get("peak_rss_kb") or 0) for r in g)
    for s in sigs:
        leader_rows = by_sig_party[(s, 1)]
        if not any(int(r["verified"]) == 1 for r in leader_rows):
            all_verified = 0
        sig_lats.append(sum(float(r["wall_ms"]) for r in leader_rows))
        sig_batches.append(len(leader_rows))
        sig_rounds.append(sum(int(r["rounds"]) for r in leader_rows))
        for r in leader_rows:
            batch_lats.append(float(r["wall_ms"]))
        for pid in range(1, n + 1):
            prows = by_sig_party[(s, pid)]
            sig_cpus.append(sum(float(r["cpu_ms"]) for r in prows))
            sig_payloads.append(sum(float(r["payload_bytes_sent"]) for r in prows))
            (lead_pay if pid == 1 else rest_pay).append(sig_payloads[-1])
            (lead_cpu if pid == 1 else rest_cpu).append(sig_cpus[-1])
            sig_wires.append(sum(float(r["wire_bytes_sent"]) for r in prows))
            for r in prows:
                batch_cpus.append(float(r["cpu_ms"]))
                batch_payloads.append(float(r["payload_bytes_sent"]))
                batch_wires.append(float(r["wire_bytes_sent"]))
    med_ms = statistics.median(sig_lats)
    p25_ms = quantile(sig_lats, 0.25)
    p75_ms = quantile(sig_lats, 0.75)
    mean_ms = statistics.mean(sig_lats)
    pay_sig = statistics.mean(sig_payloads)
    wire_sig = statistics.mean(sig_wires)
    cpu_sig = statistics.mean(sig_cpus)
    rnd_mean = statistics.mean(sig_rounds)
    out_rows.append({
        "param_set": p, "n": n, "t": t, "k": k, "delay_ms": d, **net, "repeats": len(sigs),
        "sig_lat_median_ms": f"{med_ms:.3f}",
        "sig_lat_p25_ms": f"{p25_ms:.3f}",
        "sig_lat_p75_ms": f"{p75_ms:.3f}",
        "sig_lat_p95_ms": f"{quantile(sig_lats, 0.95):.3f}",
        "sig_lat_mean_ms": f"{mean_ms:.3f}",
        "batch_lat_median_ms": f"{statistics.median(batch_lats):.3f}",
        "batch_lat_mean_ms": f"{statistics.mean(batch_lats):.3f}",
        "payload_bytes_per_party_sig": f"{pay_sig:.1f}",
        "wire_bytes_per_party_sig": f"{wire_sig:.1f}",
        "payload_bytes_per_party_batch": f"{statistics.mean(batch_payloads):.1f}",
        "wire_bytes_per_party_batch": f"{statistics.mean(batch_wires):.1f}",
        "cpu_ms_per_party_sig": f"{cpu_sig:.3f}",
        "cpu_ms_per_party_batch": f"{statistics.mean(batch_cpus):.3f}",
        "mean_batches": f"{statistics.mean(sig_batches):.2f}",
        "mean_rounds": f"{rnd_mean:.2f}",
        "latency_median_ms": f"{med_ms:.3f}",
        "latency_p25_ms": f"{p25_ms:.3f}",
        "latency_p75_ms": f"{p75_ms:.3f}",
        "latency_mean_ms": f"{mean_ms:.3f}",
        "bytes_per_party": f"{pay_sig:.1f}",
        "wire_bytes_per_party": f"{wire_sig:.1f}",
        "cpu_ms_per_party": f"{cpu_sig:.3f}",
        "latency_p95_ms": f"{quantile(sig_lats, 0.95):.3f}",
        "bytes_leader": f"{statistics.mean(lead_pay):.1f}",
        "bytes_nonleader": f"{statistics.mean(rest_pay):.1f}" if rest_pay else "",
        "cpu_ms_leader": f"{statistics.mean(lead_cpu):.3f}",
        "cpu_ms_nonleader": f"{statistics.mean(rest_cpu):.3f}" if rest_cpu else "",
        "rounds": f"{rnd_mean:.2f}",
        "peak_rss_kb": max_rss,
        "verified": all_verified,
    })

with open(sum_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f"Wrote {sum_path} ({len(out_rows)} rows, all_verified={all(r['verified']==1 for r in out_rows)})")
PY
fi

if [[ "${ONLY}" == "all" || "${ONLY}" == "mithril" ]]; then
    MITHRIL_RAW="${OUT_DIR}/${OUT_PREFIX}mithril_raw.csv"
    MITHRIL_SUM="${OUT_DIR}/${OUT_PREFIX}mithril_summary.csv"
    echo "param_set,n_star,n,k,delay_ms,party_id,sig_idx,attempts,rounds,wall_ms,cpu_ms,r1_bytes_sent,r2_bytes_sent,r3_bytes_sent,payload_bytes_sent,wire_bytes_sent,verified,req_t0_real_ns,req_t1_real_ns${NET_HDR},peak_rss_kb" > "${MITHRIL_RAW}"
    for param in "${MITHRIL_PARAMS[@]}"; do
        for pair in "${MITHRIL_PAIRS[@]}"; do
            IFS=',' read -r ns n <<< "${pair}"
            reps="${MITHRIL_REPEATS}"
            if [[ "${param}" == "65" && "${ns}" == "6" && "${n}" == "5" ]]; then
                reps="${MITHRIL_HEAVY_REPEATS}"
            fi
            for d in "${DELAYS[@]}"; do
                run_mithril_point "${param}" "${ns}" "${n}" "${d}" "${reps}" "${MITHRIL_RAW}"
            done
        done
    done
    python3 - "${MITHRIL_RAW}" "${MITHRIL_SUM}" <<'PY'
import csv, statistics, sys
from collections import defaultdict

raw_path, sum_path = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(raw_path, encoding="utf-8")))
NET_COLS = [c for c in ("network", "bandwidth_mbps", "jitter_ms", "jitter_frac", "bw_model") if rows and c in rows[0]]


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


groups = defaultdict(list)
for r in rows:
    key = (int(r["param_set"]), int(r["n_star"]), int(r["n"]), int(r["k"]), 0 if NET_COLS else int(r["delay_ms"])) + tuple(r.get(c, "") for c in NET_COLS)
    groups[key].append(r)

out_rows = []
for key in sorted(groups):
    p, ns, n, k, d = key[:5]
    net = dict(zip(NET_COLS, key[5:]))
    g = groups[key]
    if NET_COLS:
        d = round(statistics.mean(int(r["delay_ms"]) for r in g))
    by_sig = defaultdict(list)
    for r in g:
        by_sig[int(r["sig_idx"])].append(r)
    sigs = sorted(by_sig.keys())
    all_ver = 1
    max_rss = max(int(r.get("peak_rss_kb") or 0) for r in g)
    sig_lats, sig_atts, sig_rounds = [], [], []
    party_cpus, party_payloads, party_wires, party_r1, party_r2, party_r3 = [], [], [], [], [], []
    for s in sigs:
        grp = by_sig[s]
        if any(int(r["verified"]) != 1 for r in grp):
            all_ver = 0
        sig_lats.append(max(float(r["wall_ms"]) for r in grp))
        sig_atts.append(int(grp[0]["attempts"]))
        sig_rounds.append(int(grp[0]["rounds"]))
        for r in grp:
            party_cpus.append(float(r["cpu_ms"]))
            party_payloads.append(float(r["payload_bytes_sent"]))
            party_wires.append(float(r["wire_bytes_sent"]))
            party_r1.append(float(r["r1_bytes_sent"]))
            party_r2.append(float(r["r2_bytes_sent"]))
            party_r3.append(float(r["r3_bytes_sent"]))
    med_ms = statistics.median(sig_lats)
    p25_ms = quantile(sig_lats, 0.25)
    p75_ms = quantile(sig_lats, 0.75)
    mean_ms = statistics.mean(sig_lats)
    pay_p = statistics.mean(party_payloads)
    wire_p = statistics.mean(party_wires)
    cpu_p = statistics.mean(party_cpus)
    rnd_m = statistics.mean(sig_rounds)
    out_rows.append({
        "param_set": p, "n_star": ns, "n": n, "k": k, "delay_ms": d, **net, "repeats": len(sigs),
        "lat_median_ms": f"{med_ms:.3f}",
        "lat_p25_ms": f"{p25_ms:.3f}",
        "lat_p75_ms": f"{p75_ms:.3f}",
        "lat_p95_ms": f"{quantile(sig_lats, 0.95):.3f}",
        "lat_mean_ms": f"{mean_ms:.3f}",
        "payload_bytes_per_party": f"{pay_p:.1f}",
        "wire_bytes_per_party": f"{wire_p:.1f}",
        "r1_bytes_per_party": f"{statistics.mean(party_r1):.1f}",
        "r2_bytes_per_party": f"{statistics.mean(party_r2):.1f}",
        "r3_bytes_per_party": f"{statistics.mean(party_r3):.1f}",
        "cpu_ms_per_party": f"{cpu_p:.3f}",
        "mean_attempts": f"{statistics.mean(sig_atts):.2f}",
        "mean_rounds": f"{rnd_m:.2f}",
        "latency_median_ms": f"{med_ms:.3f}",
        "latency_p25_ms": f"{p25_ms:.3f}",
        "latency_p75_ms": f"{p75_ms:.3f}",
        "latency_mean_ms": f"{mean_ms:.3f}",
        "bytes_per_party": f"{pay_p:.1f}",
        "latency_p95_ms": f"{quantile(sig_lats, 0.95):.3f}",
        "cpu_ms_per_party_sig": f"{cpu_p:.3f}",
        "rounds": f"{rnd_m:.2f}",
        "peak_rss_kb": max_rss,
        "verified": all_ver,
    })

with open(sum_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f"Wrote {sum_path} ({len(out_rows)} rows, all_verified={all(r['verified']==1 for r in out_rows)})")
PY
fi
