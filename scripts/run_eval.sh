#!/usr/bin/env bash
# End-to-end networked evaluation pipeline for threshold ML-DSA.
# Launches n party processes on localhost over TCP with user-space per-link
# one-way delay emulation across keygen, distributed preprocessing (prep),
# and online signing (sign), verifies every signature, writes aggregated CSVs
# under results/, and generates Markdown + LaTeX summary tables.
#
# With --wan, the network points are emulated WAN configurations instead of
# uniform delays: parties are placed round-robin over the regions of a
# round-trip-time matrix (default: scripts/wan/aws7_rtt.csv, seven AWS
# regions) and every directed link gets half the regional round-trip time
# and optional jitter. The bandwidth limits each party's network interface
# (one egress and one ingress queue shared by all its links; --bw-model nic,
# the default) or, for comparison, each directed link (--bw-model link).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PARAMS_STR="44 65 87"
NS_STR="3 5 7 15"
DELAYS_STR="0 25 50 100"
PREP_DELAYS_STR="0"
KEYGEN_REPEATS=3
PREP_REPEATS=3
SIGN_REPEATS=3
K_OVERRIDE=""
B_OVERRIDE=""
VERIFY_KAPPA=""
VERIFY_LEVELS=""
VERIFY_REPS=""
OPEN_MODE=""
LEADER_ONLY_R3=0
PROTOCOL="sieve"
POINTS_MODE=""
OUT_PREFIX=""
EVAL_MODE="standard"
SEED=""
BUILD_DIR="${REPO_ROOT}/build"
RESULTS_DIR="${REPO_ROOT}/results"
RAW_DIR=""
APPEND_CSV=0
RUN_PIPELINE_CHECK=0
QUIET=0
WAN_MODE=0
WAN_MATRIX="${SCRIPT_DIR}/wan/aws7_rtt.csv"
BANDWIDTHS_STR="1000 100"
JITTER_MS="0"
JITTER_FRAC="0"
BW_MODEL="nic"
ONLINE_MODE="abort"
SCHED_PROFILE="balanced"
SCHED_WAVES=""
R1_HEADER="legacy"
MAX_ATTEMPTS=""
SKIP_PREP=0
SKIP_SIGN=0
ROUND_TIMEOUT_MS=""
PREP_WAN=0
NS_SET=0
PIN_CORES=1
ALLOW_OVERSUBSCRIBE=0

usage() {
    cat >&2 <<EOF
Usage: $0 [options]
  -p, --params "<list>"       ML-DSA parameter sets (default: "44 65 87")
  -n, --ns "<list>"           Party counts n (default: "3 5 7 15")
  -d, --delays "<list>"       One-way delays in ms for sign/pipeline (default: "0 25 50 100")
  --prep-delays "<list|same>" One-way delays in ms for keygen/prep (default: "0")
  -K, --k <count|k44,k65,k87> Parallel signing attempts K (default: 9/11/8)
  -B, --batch <count|b44,b65,b87> Preprocessing batch size B (default: 9/11/8)
  --verify-kappa <k|k1,k2>    Coset-NTT verifier block size in [2, 4096] (default: auto)
  --verify-levels <count>     Target max verifier reduction stages L_red (default: auto)
  --verify-reps <count>       Parallel F_{q^4} verifier repetitions r (default: 2)
  --open-mode <mode>          Prep opening mode: auto, direct, or batched (default: auto)
  --protocol <sieve|quorus2|quorus2lut>  Protocol to evaluate (default: sieve)
  --points <seq|ntt>          Shamir evaluation points (default: seq)
  --out-prefix <prefix>       Output CSV prefix (default: mldsa, quorus2_mldsa, or quorus2lut_mldsa)
  --leader-only-r3            Send final release shares only to party 1 (designated leader)
  --mode <standard|pipeline>  Execution workflow: standard or pipeline (default: standard)
  --pipeline                  Shorthand for --mode pipeline
  -r, --repeats <count>       Set keygen, prep, and sign repetitions to <count>
  --keygen-repeats <count>    Keygen repetitions per point (default: 3)
  --prep-repeats <count>      Prep batch repetitions per point (default: 3)
  --sign-repeats <count>      Signatures per point (default: 3)
  --pipeline-check            Also run end-to-end --mode pipeline smoke check
  --seed <u64>                Optional deterministic seed base
  --build-dir <dir>           CMake build directory (default: ./build)
  --results-dir <dir>         Output results directory (default: ./results)
  --raw-dir <dir>             Directory for per-party raw CSV/RSS logs and provenance
  --pin                       Pin each party process to a distinct physical core (default)
  --no-pin                    Disable CPU core pinning
  --allow-oversubscribe       Allow party count n when n + 1 exceeds physical cores
  --append                    Append/update existing results CSVs instead of reset
  --wan                       Emulated WAN: network points are bandwidths over the
                              region RTT matrix (default n: "3 5 7 15 31 63 127")
  --wan-matrix <file>         Region RTT matrix in ms (implies --wan;
                              default: scripts/wan/aws7_rtt.csv)
  --bandwidths "<list>"       Bandwidths in Mbit/s for --wan (default: "1000 100")
  --bw-model <nic|link>       Bandwidth per party interface (nic, default) or per
                              directed link (link) for --wan
  --jitter <ms>               Per-frame delay jitter (std. dev.) for --wan (default: 0)
  --jitter-frac <f>           Per-frame jitter std. dev. as a fraction of each link's
                              one-way delay for --wan (default: 0)
  --online <abort|a3|b5>      Sieve online mode: abort (t = (n-1)/2), robust A3
                              (t = (n-1)/4) or robust B5 (t = (n-1)/3); robust
                              presignatures come from on-demand preprocessing
  --profile <name>            Sieve signing schedule: balanced (K every wave, default),
                              economy (first wave 3/4/3, then K), tail (12/14/11)
  --waves "<K0,K1,...>"       Explicit Sieve wave sizes (the last one repeats)
  --max-attempts <M>          Sieve attempt budget per request (default: 512)
  --r1-header <legacy|shared> Sieve Round-1 encoding: one tag per attempt (legacy,
                              default) or one shared header per wave
  --skip-prep                 Skip the measured prep phase (signing still
                              replenishes presignatures on demand, unmeasured)
  --skip-sign                 Skip online signing (evaluate keygen/prep only)
  --round-timeout-ms <ms>     Per-round deadline passed to every signing
                              party (default: derived from the network model)
  --prep-wan                  Also run keygen/prep over the emulated WAN (default: no
                              emulation for keygen/prep)
  -q, --quiet                 Suppress per-point progress lines
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--params|--param) PARAMS_STR="${2//,/ }"; shift 2 ;;
        -n|--ns) NS_STR="${2//,/ }"; NS_SET=1; shift 2 ;;
        -d|--delays|--delay-ms) DELAYS_STR="${2//,/ }"; shift 2 ;;
        --prep-delays) PREP_DELAYS_STR="${2//,/ }"; shift 2 ;;
        -K|--k) K_OVERRIDE="$2"; shift 2 ;;
        -B|--batch) B_OVERRIDE="$2"; shift 2 ;;
        --verify-kappa) VERIFY_KAPPA="$2"; shift 2 ;;
        --verify-levels) VERIFY_LEVELS="$2"; shift 2 ;;
        --verify-reps) VERIFY_REPS="$2"; shift 2 ;;
        --open-mode) OPEN_MODE="$2"; shift 2 ;;
        --protocol) PROTOCOL="$2"; shift 2 ;;
        --points) POINTS_MODE="$2"; shift 2 ;;
        --out-prefix) OUT_PREFIX="$2"; shift 2 ;;
        --leader-only-r3) LEADER_ONLY_R3=1; shift ;;
        --mode) EVAL_MODE="$2"; shift 2 ;;
        --pipeline) EVAL_MODE="pipeline"; shift ;;
        -r|--repeats)
            KEYGEN_REPEATS="$2"
            PREP_REPEATS="$2"
            SIGN_REPEATS="$2"
            shift 2
            ;;
        --keygen-repeats) KEYGEN_REPEATS="$2"; shift 2 ;;
        --prep-repeats) PREP_REPEATS="$2"; shift 2 ;;
        --sign-repeats) SIGN_REPEATS="$2"; shift 2 ;;
        --pipeline-check) RUN_PIPELINE_CHECK=1; shift ;;
        --seed) SEED="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --raw-dir) RAW_DIR="$2"; shift 2 ;;
        --pin) PIN_CORES=1; shift ;;
        --no-pin) PIN_CORES=0; shift ;;
        --allow-oversubscribe) ALLOW_OVERSUBSCRIBE=1; shift ;;
        --append) APPEND_CSV=1; shift ;;
        --wan) WAN_MODE=1; shift ;;
        --wan-matrix) WAN_MODE=1; WAN_MATRIX="$2"; shift 2 ;;
        --bandwidths|--bandwidth) BANDWIDTHS_STR="${2//,/ }"; shift 2 ;;
        --jitter) JITTER_MS="$2"; shift 2 ;;
        --jitter-frac) JITTER_FRAC="$2"; shift 2 ;;
        --bw-model) BW_MODEL="$2"; shift 2 ;;
        --online) ONLINE_MODE="$2"; shift 2 ;;
        --profile) SCHED_PROFILE="$2"; shift 2 ;;
        --waves) SCHED_WAVES="$2"; shift 2 ;;
        --r1-header) R1_HEADER="$2"; shift 2 ;;
        --max-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
        --skip-prep) SKIP_PREP=1; shift ;;
        --skip-sign) SKIP_SIGN=1; shift ;;
        --round-timeout-ms) ROUND_TIMEOUT_MS="$2"; shift 2 ;;
        --prep-wan) PREP_WAN=1; shift ;;
        -q|--quiet) QUIET=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "${EVAL_MODE}" != "standard" && "${EVAL_MODE}" != "pipeline" ]]; then
    echo "Error: invalid --mode '${EVAL_MODE}' (expected standard or pipeline)" >&2
    exit 1
fi
if [[ "${PROTOCOL}" != "sieve" && "${PROTOCOL}" != "quorus2" && "${PROTOCOL}" != "quorus2lut" ]]; then
    echo "Error: invalid --protocol '${PROTOCOL}' (expected sieve, quorus2, or quorus2lut)" >&2
    exit 1
fi
case "${SCHED_PROFILE}" in
    balanced|economy|tail) ;;
    *) echo "Error: invalid --profile '${SCHED_PROFILE}' (expected balanced, economy or tail)" >&2; exit 1 ;;
esac
case "${R1_HEADER}" in
    legacy|shared) ;;
    *) echo "Error: invalid --r1-header '${R1_HEADER}' (expected legacy or shared)" >&2; exit 1 ;;
esac
if [[ -n "${SCHED_WAVES}" ]] && ! [[ "${SCHED_WAVES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Error: invalid --waves '${SCHED_WAVES}' (expected K0,K1,...)" >&2
    exit 1
fi
if [[ "${PROTOCOL}" != "sieve" && ( "${SCHED_PROFILE}" != "balanced" || -n "${SCHED_WAVES}" || "${R1_HEADER}" != "legacy" ) ]]; then
    echo "Error: --profile, --waves and --r1-header apply to --protocol sieve only" >&2
    exit 1
fi
case "${ONLINE_MODE}" in
    abort|a3|b5) ;;
    *) echo "Error: invalid --online '${ONLINE_MODE}' (expected abort, a3 or b5)" >&2; exit 1 ;;
esac
if [[ "${ONLINE_MODE}" != "abort" ]]; then
    if [[ "${PROTOCOL}" != "sieve" || "${EVAL_MODE}" != "standard" || "${LEADER_ONLY_R3}" == "1" ]]; then
        echo "Error: --online a3|b5 needs --protocol sieve, standard mode, all-to-all release" >&2
        exit 1
    fi
    # Robust presignatures are not stored in bundle files.
    SKIP_PREP=1
fi
if [[ "${BW_MODEL}" != "nic" && "${BW_MODEL}" != "link" ]]; then
    echo "Error: invalid --bw-model '${BW_MODEL}' (expected nic or link)" >&2
    exit 1
fi
if [[ -n "${POINTS_MODE}" && "${POINTS_MODE}" != "seq" && "${POINTS_MODE}" != "ntt" ]]; then
    echo "Error: invalid --points '${POINTS_MODE}' (expected seq or ntt)" >&2
    exit 1
fi

if (( WAN_MODE == 1 )); then
    if [[ ! -f "${WAN_MATRIX}" ]]; then
        echo "Error: WAN matrix not found: ${WAN_MATRIX}" >&2
        exit 1
    fi
    if (( NS_SET == 0 )); then
        NS_STR="3 5 7 15 31 63 127"
    fi
    # Network points are bandwidths in Mbit/s; point 0 means no emulation.
    DELAYS_STR="${BANDWIDTHS_STR}"
    if (( PREP_WAN == 1 )); then
        PREP_DELAYS_STR="same"
    else
        PREP_DELAYS_STR="0"
    fi
fi

read -r -a PARAMS <<< "${PARAMS_STR}"
read -r -a NS <<< "${NS_STR}"
read -r -a SIGN_DELAYS <<< "${DELAYS_STR}"

if (( WAN_MODE == 1 )); then
    for bw in "${SIGN_DELAYS[@]}"; do
        if ! [[ "${bw}" =~ ^[0-9]+$ ]] || (( bw == 0 )); then
            echo "Error: --bandwidths expects positive integers in Mbit/s (got '${bw}')" >&2
            exit 1
        fi
    done
fi

if [[ "${PREP_DELAYS_STR}" == "same" ]]; then
    PREP_DELAYS=("${SIGN_DELAYS[@]}")
else
    read -r -a PREP_DELAYS <<< "${PREP_DELAYS_STR}"
fi

# Ensure at least one prep delay exists so distributed bundles are generated.
if [[ "${#PREP_DELAYS[@]}" -eq 0 ]]; then
    PREP_DELAYS=(0)
fi

for param in "${PARAMS[@]}"; do
    if [[ "${param}" != "44" && "${param}" != "65" && "${param}" != "87" ]]; then
        echo "Error: invalid parameter set '${param}' (expected 44, 65, or 87)" >&2
        exit 1
    fi
    if [[ ! -x "${BUILD_DIR}/sieve_party_${param}" ]]; then
        echo "Error: binary not found: ${BUILD_DIR}/sieve_party_${param}" >&2
        exit 1
    fi
done

mkdir -p "${RESULTS_DIR}" "${BUILD_DIR}"
if [[ -z "${RAW_DIR}" ]]; then
    RAW_DIR="${RESULTS_DIR}/raw"
fi
mkdir -p "${RAW_DIR}"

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

for n_chk in "${NS[@]}"; do
    if (( ALLOW_OVERSUBSCRIBE == 0 && n_chk + 1 > NUM_PHYS_CORES )); then
        echo "Error: n=${n_chk} requires >= $((n_chk + 1)) physical cores (detected ${NUM_PHYS_CORES}); pass --allow-oversubscribe to override" >&2
        exit 1
    fi
done

HAS_TASKSET=0
if command -v taskset >/dev/null 2>&1; then
    HAS_TASKSET=1
fi
TIME_BIN=""
if [[ -x /usr/bin/time ]]; then
    TIME_BIN="/usr/bin/time"
fi

write_provenance() {
    local prov_file="${RAW_DIR}/provenance.txt"
    local ver_str="artifact-v1"
    if [[ -f "${REPO_ROOT}/VERSION" ]]; then
        ver_str="$(tr -d '\r\n' < "${REPO_ROOT}/VERSION")"
    fi
    local sha_fn="sha256sum"
    command -v sha256sum >/dev/null 2>&1 || sha_fn="shasum -a 256"
    {
        echo "ARTIFACT_VERSION: ${ver_str}"
        echo "UTC_DATE: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "KERNEL: $(uname -srm)"
        echo "PHYSICAL_CORES: ${NUM_PHYS_CORES}"
        echo "PINNING: $(( PIN_CORES == 1 && HAS_TASKSET == 1 ))"
        echo "OVERSUBSCRIBE_ALLOWED: ${ALLOW_OVERSUBSCRIBE}"
        echo "PROTOCOL: ${PROTOCOL}"
        echo "ONLINE_MODE: ${ONLINE_MODE}"
        echo "EVAL_MODE: ${EVAL_MODE}"
        echo "WAN_MODE: ${WAN_MODE}"
        echo "SEED: ${SEED:-random}"
        for p in "${PARAMS[@]}"; do
            echo "PARTY_${p}_SHA256: $($sha_fn "${BUILD_DIR}/sieve_party_${p}" | awk '{print $1}')"
        done
    } > "${prov_file}"
}
write_provenance

WORK_ROOT="$(mktemp -d "${BUILD_DIR}/eval_tmp.XXXXXX")"
ACTIVE_PIDS=()

cleanup() {
    local pid
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    rm -rf "${WORK_ROOT}"
}
trap cleanup EXIT INT TERM

CSV_HEADER="param_set,n,t,kb,delay_ms,phase,repeats,latency_median_ms,latency_mean_ms,latency_p90_ms,bytes_per_party,bytes_per_peer,wire_bytes_per_party,cpu_ms_per_party,rounds,verified,peak_rss_kb"
if (( WAN_MODE == 1 )); then
    CSV_HEADER="param_set,online,n,t,kb,delay_ms,network,bandwidth_mbps,jitter_ms,jitter_frac,bw_model,phase,repeats,latency_median_ms,latency_mean_ms,latency_p90_ms,latency_p25_ms,latency_p75_ms,latency_p95_ms,bytes_per_party,bytes_per_peer,wire_bytes_per_party,cpu_ms_per_party,rounds,verified,peak_rss_kb"
fi

# Network point setup. Without --wan a point is a uniform one-way delay in
# ms written into the peer configuration. With --wan a point is a bandwidth
# in Mbit/s passed to the parties together with the RTT matrix and jitter;
# point 0 runs without emulation. Sets CONF_DELAY, NET_ARGS and NET_TAG.
CONF_DELAY=0
NET_ARGS=()
NET_TAG=()
point_setup() {
    local point="$1"
    if (( WAN_MODE == 0 )); then
        CONF_DELAY="${point}"
        NET_ARGS=()
        NET_TAG=()
    elif (( point == 0 )); then
        CONF_DELAY=0
        NET_ARGS=()
        NET_TAG=(lan 0 0 0 none)
    else
        CONF_DELAY=0
        NET_ARGS=(--wan-matrix "${WAN_MATRIX}" --bandwidth "${point}" --jitter "${JITTER_MS}" --bw-model "${BW_MODEL}")
        if [[ "${JITTER_FRAC}" != "0" ]]; then
            NET_ARGS+=(--jitter-frac "${JITTER_FRAC}")
        fi
        NET_TAG=(wan "${point}" "${JITTER_MS}" "${JITTER_FRAC}" "${BW_MODEL}")
    fi
}

sig_bytes_for_param() {
    case "$1" in
        44) echo 2420 ;;
        65) echo 3309 ;;
        87) echo 4627 ;;
    esac
}

default_kb_for_param() {
    case "$1" in
        44) echo 9 ;;
        65) echo 11 ;;
        87) echo 8 ;;
    esac
}

resolve_param_val() {
    local param="$1"
    local spec="$2"
    if [[ -z "${spec}" ]]; then
        default_kb_for_param "${param}"
        return
    fi
    if [[ "${spec}" == *","* || "${spec}" == *":"* ]]; then
        local norm="${spec//:/,}"
        local v44 v65 v87 extra
        IFS=',' read -r v44 v65 v87 extra <<< "${norm}"
        if [[ -z "${v44}" || -z "${v65}" || -z "${v87}" || -n "${extra}" ]]; then
            echo "Error: expected single integer or 3-tuple for 44,65,87 (got '${spec}')" >&2
            exit 1
        fi
        case "${param}" in
            44) echo "${v44}" ;;
            65) echo "${v65}" ;;
            87) echo "${v87}" ;;
        esac
    else
        echo "${spec}"
    fi
}

alloc_ports_and_write_conf() {
    local cfg_file="$1"
    local n="$2"
    local delay_ms="$3"
    python3 - "${cfg_file}" "${n}" "${delay_ms}" <<'PY'
import socket
import sys

cfg_path = sys.argv[1]
n = int(sys.argv[2])
delay_ms = int(sys.argv[3])

socks = []
ports = []
for _ in range(n):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()

with open(cfg_path, "w", encoding="utf-8") as fp:
    fp.write(f"# Localhost peer mesh (n={n}, one_way_delay_ms={delay_ms})\n")
    for idx, port in enumerate(ports, start=1):
        fp.write(f"{idx} 127.0.0.1 {port}\n")
    if delay_ms > 0:
        for src in range(1, n + 1):
            for dst in range(1, n + 1):
                if src != dst:
                    fp.write(f"delay {src} {dst} {delay_ms}\n")
PY
}

aggregate_phase_logs() {
    local out_csv="$1"
    local log_dir="$2"
    local n="$3"
    local phase="$4"
    local expected_reps="$5"
    python3 - "${out_csv}" "${log_dir}" "${n}" "${phase}" "${expected_reps}" "${LEADER_ONLY_R3}" "${PROTOCOL}" "${ONLINE_MODE}" "${RAW_DIR}" ${NET_TAG[@]+"${NET_TAG[@]}"} <<'PY'
import csv
import os
import shutil
import statistics
import sys

out_csv = sys.argv[1]
log_dir = sys.argv[2]
n = int(sys.argv[3])
target_phase = sys.argv[4]
expected_reps = int(sys.argv[5])
leader_only_r3 = int(sys.argv[6])
proto_name = sys.argv[7]
online_mode = sys.argv[8]
raw_root = sys.argv[9]
net_tag = sys.argv[10:15] if len(sys.argv) >= 15 else None

rows = []
rss_vals = []
for pid in range(1, n + 1):
    rfile = os.path.join(log_dir, f"party_{pid}.rss")
    if os.path.exists(rfile):
        rtxt = open(rfile, encoding="utf-8").read().strip().splitlines()
        if rtxt and rtxt[-1].strip().isdigit():
            rss_vals.append(int(rtxt[-1].strip()))
    pfile = os.path.join(log_dir, f"party_{pid}.eval.csv")
    with open(pfile, newline="", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if r["phase"].strip() == target_phase:
                rows.append(r)

for r in rows:
    if int(r["verified"]) != 1:
        raise SystemExit(f"Unverified row in {log_dir}: {r}")

by_rep = {}
for r in rows:
    rep_i = int(r["rep_idx"])
    by_rep.setdefault(rep_i, []).append(r)

actual_reps = len(by_rep)
if expected_reps > 0:
    if len(rows) != n * expected_reps or actual_reps != expected_reps:
        raise SystemExit(
            f"Expected {expected_reps} '{target_phase}' reps ({n * expected_reps} rows) "
            f"in {log_dir}, got {actual_reps} reps ({len(rows)} rows)"
        )
elif actual_reps < 1 or len(rows) != n * actual_reps:
    raise SystemExit(
        f"Invalid '{target_phase}' rows in {log_dir}: {actual_reps} reps, {len(rows)} rows"
    )

rep_lats = []
rep_rounds = []
for rep_i in sorted(by_rep.keys()):
    grp = by_rep[rep_i]
    if len(grp) != n:
        raise SystemExit(f"Repetition {rep_i} has {len(grp)} party rows, expected {n}")
    if target_phase in ("prep", "sign"):
        rnd_set = {int(g["rounds"]) for g in grp}
        if len(rnd_set) != 1:
            raise SystemExit(f"Round count mismatch across parties: {rnd_set}")
    if target_phase == "sign" and leader_only_r3 == 1:
        leaders = [g for g in grp if int(g["party_id"]) == 1]
        if len(leaders) != 1:
            raise SystemExit(f"Missing party 1 row in repetition {rep_i}")
        rep_lats.append(float(leaders[0]["latency_ms"]))
        waves = int(leaders[0]["items_ok"])
        if proto_name == "quorus2":
            rep_rounds.append(4.0 * waves)
        elif proto_name == "quorus2lut":
            rep_rounds.append(3.0 * waves)
        else:
            # The leader outputs in Round 3 of wave 0; a later output also
            # includes the wave-0 status round.
            rep_rounds.append(3.0 * waves + (1.0 if waves > 1 else 0.0))
    else:
        rep_lats.append(max(float(g["latency_ms"]) for g in grp))
        rep_rounds.append(statistics.mean(float(g["rounds"]) for g in grp))

rep_lats_sorted = sorted(rep_lats)
m = len(rep_lats_sorted)
lat_med = statistics.median(rep_lats_sorted)
lat_mean = statistics.mean(rep_lats_sorted)
pos90 = 0.9 * (m - 1)
lo90 = int(pos90)
hi90 = min(lo90 + 1, m - 1)
lat_p90 = rep_lats_sorted[lo90] + (pos90 - lo90) * (
    rep_lats_sorted[hi90] - rep_lats_sorted[lo90]
)


def quantile(xs, q):
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


lat_p25 = quantile(rep_lats_sorted, 0.25)
lat_p75 = quantile(rep_lats_sorted, 0.75)

bytes_party = statistics.mean(float(r["bytes_sent"]) for r in rows)
bytes_peer = statistics.mean(float(r["bytes_per_peer"]) for r in rows)
wire_party = statistics.mean(float(r["wire_bytes_sent"]) for r in rows)
cpu_party = statistics.mean(float(r["cpu_ms"]) for r in rows)
rounds_mean = statistics.mean(rep_rounds)

r0 = rows[0]
new_row = {"param_set": r0["param_set"]}
if net_tag is not None:
    new_row["online"] = online_mode if proto_name == "sieve" else proto_name
new_row.update({
    "n": str(int(r0["n"])),
    "t": str(int(r0["t"])),
    "kb": str(int(r0["kb"])),
    "delay_ms": str(int(r0["delay_ms"])),
})
if net_tag is not None:
    new_row["network"] = net_tag[0]
    new_row["bandwidth_mbps"] = net_tag[1]
    new_row["jitter_ms"] = net_tag[2]
    new_row["jitter_frac"] = net_tag[3]
    new_row["bw_model"] = net_tag[4]
new_row.update({
    "phase": target_phase,
    "repeats": str(actual_reps),
    "latency_median_ms": f"{lat_med:.3f}",
    "latency_mean_ms": f"{lat_mean:.3f}",
    "latency_p90_ms": f"{lat_p90:.3f}",
})
if net_tag is not None:
    new_row["latency_p25_ms"] = f"{lat_p25:.3f}"
    new_row["latency_p75_ms"] = f"{lat_p75:.3f}"
    new_row["latency_p95_ms"] = f"{quantile(rep_lats_sorted, 0.95):.3f}"
new_row.update({
    "bytes_per_party": f"{bytes_party:.1f}",
    "bytes_per_peer": f"{bytes_peer:.1f}",
    "wire_bytes_per_party": f"{wire_party:.1f}",
    "cpu_ms_per_party": f"{cpu_party:.3f}",
    "rounds": f"{rounds_mean:.2f}",
    "verified": "1",
    "peak_rss_kb": str(max(rss_vals)) if rss_vals else "",
})
if net_tag is not None:
    new_row["ingress_late_frames"] = str(
        max(int(r.get("ingress_late") or 0) for r in rows))
sched_cols = target_phase == "sign" and "attempts" in r0
if sched_cols:
    # Per completed signature: latency from request arrival (all parties
    # left the barrier) to the signature, including presignature waits;
    # attempts (presignatures) consumed; waves.
    req_lats = sorted(
        max(float(g["req_latency_ms"]) for g in by_rep[k]) for k in sorted(by_rep))
    atts = [float(by_rep[k][0]["attempts"]) for k in sorted(by_rep)]
    waves = [float(by_rep[k][0]["waves"]) for k in sorted(by_rep)]
    new_row["profile"] = r0.get("profile") or "balanced"
    new_row["r1_header"] = r0.get("r1_header") or "legacy"
    new_row["req_latency_median_ms"] = f"{statistics.median(req_lats):.3f}"
    new_row["req_latency_mean_ms"] = f"{statistics.mean(req_lats):.3f}"
    new_row["req_latency_p95_ms"] = f"{quantile(req_lats, 0.95):.3f}"
    new_row["req_latency_p99_ms"] = f"{quantile(req_lats, 0.99):.3f}"
    new_row["attempts_per_sig"] = f"{statistics.mean(atts):.3f}"
    new_row["waves_per_sig"] = f"{statistics.mean(waves):.3f}"
    new_row["presigs_consumed"] = f"{sum(atts):.0f}"

if raw_root:
    pt_tag = (f"bw{net_tag[1]}{'' if net_tag[4] in ('nic', 'none') else '_' + net_tag[4]}"
              if net_tag is not None else f"d{new_row['delay_ms']}")
    sub_name = f"{r0['param_set']}_{proto_name}_{online_mode}_n{n}_{pt_tag}_{target_phase}"
    dst_dir = os.path.join(raw_root, sub_name)
    os.makedirs(dst_dir, exist_ok=True)
    for pid in range(1, n + 1):
        for ext in ("eval.csv", "rss", "err"):
            src_f = os.path.join(log_dir, f"party_{pid}.{ext}")
            if os.path.exists(src_f):
                shutil.copy2(src_f, os.path.join(dst_dir, f"party_{pid}.{ext}"))
if leader_only_r3 == 1 and target_phase == "sign":
    # Leader-only release is asymmetric: report party 1 and the others apart.
    lead = [r for r in rows if int(r["party_id"]) == 1]
    rest = [r for r in rows if int(r["party_id"]) != 1]
    for tag, grp in (("leader", lead), ("nonleader", rest)):
        new_row[f"bytes_{tag}"] = (
            f"{statistics.mean(float(r['bytes_sent']) for r in grp):.1f}")
        new_row[f"wire_bytes_{tag}"] = (
            f"{statistics.mean(float(r['wire_bytes_sent']) for r in grp):.1f}")
        new_row[f"cpu_ms_{tag}"] = (
            f"{statistics.mean(float(r['cpu_ms']) for r in grp):.3f}")
key_cols = ["param_set", "n", "t", "kb", "delay_ms", "phase"]
if net_tag is not None:
    key_cols += ["online", "network", "bandwidth_mbps", "jitter_ms", "jitter_frac", "bw_model"]
key_defaults = {}
if sched_cols:
    key_cols += ["profile", "r1_header"]
    key_defaults = {"profile": "balanced", "r1_header": "legacy"}

fieldnames = list(new_row.keys())
existing = []
if os.path.exists(out_csv):
    with open(out_csv, newline="", encoding="utf-8") as fp:
        for er in csv.DictReader(fp):
            if all((er.get(c) or key_defaults.get(c)) == new_row[c] for c in key_cols):
                continue
            existing.append(er)

existing.append(new_row)
for er in existing:
    fieldnames += [c for c in er if c not in fieldnames]
with open(out_csv, "w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames, restval="", lineterminator="\n")
    writer.writeheader()
    writer.writerows(existing)

rss_msg = f"rss={max(rss_vals)/1024.0:.1f}MB | " if rss_vals else ""
print(
    f"  [{new_row['param_set']} n={new_row['n']} t={new_row['t']} "
    f"kb={new_row['kb']} "
    + (f"{net_tag[0]} bw={net_tag[1]}Mbit/s jitter={net_tag[2]}ms/{net_tag[3]} "
       if net_tag is not None else f"delay={new_row['delay_ms']}ms ")
    + f"{target_phase:6s}] "
    f"med={lat_med:.2f}ms mean={lat_mean:.2f}ms p90={lat_p90:.2f}ms | "
    f"cpu={cpu_party:.2f}ms | {rss_msg}sent/party={bytes_party:.0f}B "
    f"sent/peer={bytes_peer:.0f}B | rounds={rounds_mean:.2f}"
)
PY
}

run_party_mesh() {
    local party_bin="$1"
    local mode="$2"
    local n="$3"
    local cfg_file="$4"
    local bundle_dir="$5"
    local log_dir="$6"
    local repeats="$7"
    shift 7
    local extra_args=("$@")

    local proto_args=(--protocol "${PROTOCOL}")
    if [[ -n "${POINTS_MODE}" ]]; then
        proto_args+=(--points "${POINTS_MODE}")
    fi

    ACTIVE_PIDS=()
    local i id
    for (( i = 0; i < n; i++ )); do
        id=$(( i + 1 ))
        local sig_args=()
        if [[ "${mode}" == "sign" || "${mode}" == "pipeline" ]]; then
            sig_args+=(
                --sig-out "${log_dir}/party_${id}.sigs"
                --bench-reuse-pool
            )
            if [[ -n "${ROUND_TIMEOUT_MS}" ]]; then
                sig_args+=(--round-timeout-ms "${ROUND_TIMEOUT_MS}")
            fi
        fi
        local cmd_prefix=()
        if (( PIN_CORES == 1 && HAS_TASKSET == 1 && n <= NUM_PHYS_CORES )); then
            cmd_prefix+=(taskset -c "${PHYS_CORE_LIST[$i]}")
        fi
        if [[ -n "${TIME_BIN}" ]]; then
            cmd_prefix+=("${TIME_BIN}" -f "%M" -o "${log_dir}/party_${id}.rss")
        fi
        ${cmd_prefix[@]+"${cmd_prefix[@]}"} "${party_bin}" --insecure-plaintext \
            --mode "${mode}" \
            --id "${id}" \
            --config "${cfg_file}" \
            --bundle "${bundle_dir}/party_${id}.bin" \
            --pk "${bundle_dir}/pk.bin" \
            --repeats "${repeats}" \
            --eval-log "${log_dir}/party_${id}.eval.csv" \
            -q \
            "${proto_args[@]}" \
            "${sig_args[@]}" \
            "${NET_ARGS[@]}" \
            "${extra_args[@]}" \
            2>"${log_dir}/party_${id}.err" &
        ACTIVE_PIDS+=("$!")
    done

    local fail=0
    for (( i = 0; i < n; i++ )); do
        id=$(( i + 1 ))
        if ! wait "${ACTIVE_PIDS[$i]}"; then
            echo "Error: party ${id} failed in mode=${mode}:" >&2
            cat "${log_dir}/party_${id}.err" >&2 || true
            fail=1
        fi
    done
    ACTIVE_PIDS=()
    if (( fail != 0 )); then
        local failure_dir
        failure_dir="$(mktemp -d "${RAW_DIR}/failed-${mode}.XXXXXX")"
        cp -a "${log_dir}/." "${failure_dir}/"
        echo "Failure logs retained under $(basename "${failure_dir}")" >&2
        exit 1
    fi
}

verify_signatures_consistent() {
    local param="$1"
    local n="$2"
    local repeats="$3"
    local log_dir="$4"
    local sig_sz
    sig_sz="$(sig_bytes_for_param "${param}")"
    local expected_bytes=$(( repeats * sig_sz ))

    if [[ ! -f "${log_dir}/party_1.sigs" ]]; then
        echo "Error: missing ${log_dir}/party_1.sigs" >&2
        exit 1
    fi
    local actual_bytes
    actual_bytes="$(wc -c < "${log_dir}/party_1.sigs")"
    if (( actual_bytes != expected_bytes )); then
        echo "Error: expected ${expected_bytes} signature bytes, got ${actual_bytes}" >&2
        exit 1
    fi

    if (( LEADER_ONLY_R3 == 0 )); then
        local i id
        for (( i = 1; i < n; i++ )); do
            id=$(( i + 1 ))
            if ! cmp -s "${log_dir}/party_1.sigs" "${log_dir}/party_${id}.sigs"; then
                echo "Error: signature mismatch between party 1 and party ${id}" >&2
                exit 1
            fi
        done
    fi
}

CSV_FILES=()
if [[ -z "${OUT_PREFIX}" ]]; then
    if [[ "${PROTOCOL}" == "quorus2" ]]; then
        OUT_PREFIX="quorus2_mldsa"
    elif [[ "${PROTOCOL}" == "quorus2lut" ]]; then
        OUT_PREFIX="quorus2lut_mldsa"
    else
        OUT_PREFIX="mldsa"
    fi
    if [[ "${ONLINE_MODE}" != "abort" ]]; then
        OUT_PREFIX="${ONLINE_MODE}_${OUT_PREFIX}"
    fi
    if (( WAN_MODE == 1 )); then
        OUT_PREFIX="wan_${OUT_PREFIX}"
    fi
fi

for param in "${PARAMS[@]}"; do
    PARTY_BIN="${BUILD_DIR}/sieve_party_${param}"
    OUT_CSV="${RESULTS_DIR}/${OUT_PREFIX}${param}.csv"
    CSV_FILES+=("${OUT_CSV}")
    K_VAL="$(resolve_param_val "${param}" "${K_OVERRIDE}")"
    B_VAL="$(resolve_param_val "${param}" "${B_OVERRIDE}")"

    KG_EXTRA_ARGS=()
    PREP_EXTRA_ARGS=()
    if [[ -n "${VERIFY_REPS}" ]]; then
        KG_EXTRA_ARGS+=(--verify-reps "${VERIFY_REPS}")
        PREP_EXTRA_ARGS+=(--verify-reps "${VERIFY_REPS}")
    fi
    if [[ -n "${VERIFY_KAPPA}" ]]; then
        PREP_EXTRA_ARGS+=(--verify-kappa "${VERIFY_KAPPA}")
    fi
    if [[ -n "${VERIFY_LEVELS}" ]]; then
        PREP_EXTRA_ARGS+=(--verify-levels "${VERIFY_LEVELS}")
    fi
    if [[ -n "${OPEN_MODE}" ]]; then
        PREP_EXTRA_ARGS+=(--open-mode "${OPEN_MODE}")
    fi

    SIGN_MODE_ARGS=()
    if [[ "${ONLINE_MODE}" != "abort" ]]; then
        SIGN_MODE_ARGS+=(--online "${ONLINE_MODE}")
    fi
    if (( LEADER_ONLY_R3 == 1 )); then
        SIGN_MODE_ARGS+=(--leader-only-r3)
    fi
    if [[ "${SCHED_PROFILE}" != "balanced" ]]; then
        SIGN_MODE_ARGS+=(--profile "${SCHED_PROFILE}")
    fi
    if [[ -n "${SCHED_WAVES}" ]]; then
        SIGN_MODE_ARGS+=(--waves "${SCHED_WAVES}")
    fi
    if [[ "${R1_HEADER}" != "legacy" ]]; then
        SIGN_MODE_ARGS+=(--r1-header "${R1_HEADER}")
    fi
    if [[ -n "${MAX_ATTEMPTS}" ]]; then
        SIGN_MODE_ARGS+=(--max-attempts "${MAX_ATTEMPTS}")
    fi

    if (( APPEND_CSV == 0 )); then
        echo "${CSV_HEADER}" > "${OUT_CSV}"
    elif [[ ! -f "${OUT_CSV}" ]]; then
        echo "${CSV_HEADER}" > "${OUT_CSV}"
    fi

    for n in "${NS[@]}"; do
        case "${ONLINE_MODE}" in
            a3) t=$(( (n - 1) / 4 )) ;;
            b5) t=$(( (n - 1) / 3 )) ;;
            *) t=$(( (n - 1) / 2 )) ;;
        esac
        if (( n < 3 || t < 1 || 2 * t + 1 > n )); then
            echo "Error: invalid quorum n=${n}, t=${t} for --online ${ONLINE_MODE}" >&2
            exit 1
        fi

        if [[ "${PROTOCOL}" == "quorus2" || "${PROTOCOL}" == "quorus2lut" ]]; then
            BASE_POOL_DIR="${WORK_ROOT}/p${param}_n${n}_q2_keys"
            KG_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_q2_kg"
            mkdir -p "${BASE_POOL_DIR}" "${KG_LOG_DIR}"

            SEED_ARGS=()
            if [[ -n "${SEED}" ]]; then
                SEED_ARGS+=(--seed "$(( SEED + param * 1000 + n * 10 ))")
            fi

            CFG_KG="${KG_LOG_DIR}/peers.conf"
            point_setup "0"
            alloc_ports_and_write_conf "${CFG_KG}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "dealer-keygen" "${n}" "${CFG_KG}" \
                "${BASE_POOL_DIR}" "${KG_LOG_DIR}" "1" \
                -t "${t}" "${SEED_ARGS[@]}"

            for d_ms in "${SIGN_DELAYS[@]}"; do
                SIGN_BUNDLE_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_q2_sign"
                SG_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_q2_sg"
                mkdir -p "${SIGN_BUNDLE_DIR}" "${SG_LOG_DIR}"
                cp "${BASE_POOL_DIR}/pk.bin" "${SIGN_BUNDLE_DIR}/pk.bin"
                for (( i = 1; i <= n; i++ )); do
                    cp "${BASE_POOL_DIR}/party_${i}.bin" "${SIGN_BUNDLE_DIR}/party_${i}.bin"
                done

                S_SEED_ARGS=()
                if [[ -n "${SEED}" ]]; then
                    S_SEED_ARGS+=(--seed "$(( SEED + 500000 + param * 1000 + n * 10 + d_ms ))")
                fi

                CFG_SG="${SG_LOG_DIR}/peers.conf"
                point_setup "${d_ms}"
                alloc_ports_and_write_conf "${CFG_SG}" "${n}" "${CONF_DELAY}"
                run_party_mesh "${PARTY_BIN}" "sign" "${n}" "${CFG_SG}" \
                    "${SIGN_BUNDLE_DIR}" "${SG_LOG_DIR}" "${SIGN_REPEATS}" \
                    -K "${K_VAL}" -B "${B_VAL}" --replenish \
                    "${SIGN_MODE_ARGS[@]}" "${S_SEED_ARGS[@]}"
                verify_signatures_consistent "${param}" "${n}" "${SIGN_REPEATS}" "${SG_LOG_DIR}"

                if (( QUIET == 0 )); then
                    aggregate_phase_logs "${OUT_CSV}" "${SG_LOG_DIR}" "${n}" "sign" "${SIGN_REPEATS}"
                else
                    aggregate_phase_logs "${OUT_CSV}" "${SG_LOG_DIR}" "${n}" "sign" "${SIGN_REPEATS}" >/dev/null
                fi
                rm -rf "${SIGN_BUNDLE_DIR}" "${SG_LOG_DIR}"
            done

            rm -rf "${WORK_ROOT}/p${param}_n${n}_"*
            continue
        fi

        if [[ "${EVAL_MODE}" == "pipeline" ]]; then
            BASE_POOL_DIR="${WORK_ROOT}/p${param}_n${n}_base_keys"
            KG_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_kg"
            mkdir -p "${BASE_POOL_DIR}" "${KG_LOG_DIR}"

            SEED_ARGS=()
            if [[ -n "${SEED}" ]]; then
                SEED_ARGS+=(--seed "$(( SEED + param * 1000 + n * 10 ))")
            fi

            CFG_KG="${KG_LOG_DIR}/peers.conf"
            point_setup "0"
            alloc_ports_and_write_conf "${CFG_KG}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "keygen" "${n}" "${CFG_KG}" \
                "${BASE_POOL_DIR}" "${KG_LOG_DIR}" "${KEYGEN_REPEATS}" \
                -t "${t}" "${KG_EXTRA_ARGS[@]}" "${SEED_ARGS[@]}"
            if (( QUIET == 0 )); then
                aggregate_phase_logs "${OUT_CSV}" "${KG_LOG_DIR}" "${n}" "keygen" "${KEYGEN_REPEATS}"
            else
                aggregate_phase_logs "${OUT_CSV}" "${KG_LOG_DIR}" "${n}" "keygen" "${KEYGEN_REPEATS}" >/dev/null
            fi

            for d_ms in "${SIGN_DELAYS[@]}"; do
                PIPE_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_pipe"
                mkdir -p "${PIPE_DIR}"
                cp "${BASE_POOL_DIR}/pk.bin" "${PIPE_DIR}/pk.bin"
                for (( i = 1; i <= n; i++ )); do
                    cp "${BASE_POOL_DIR}/party_${i}.bin" "${PIPE_DIR}/party_${i}.bin"
                done

                P_SEED_ARGS=()
                if [[ -n "${SEED}" ]]; then
                    P_SEED_ARGS+=(--seed "$(( SEED + 700000 + param * 1000 + n * 10 + d_ms ))")
                fi

                CFG_PL="${PIPE_DIR}/peers.conf"
                point_setup "${d_ms}"
                alloc_ports_and_write_conf "${CFG_PL}" "${n}" "${CONF_DELAY}"
                run_party_mesh "${PARTY_BIN}" "pipeline" "${n}" "${CFG_PL}" \
                    "${PIPE_DIR}" "${PIPE_DIR}" "${SIGN_REPEATS}" \
                    -B "${B_VAL}" -K "${K_VAL}" \
                    "${PREP_EXTRA_ARGS[@]}" "${SIGN_MODE_ARGS[@]}" "${P_SEED_ARGS[@]}"
                verify_signatures_consistent "${param}" "${n}" "${SIGN_REPEATS}" "${PIPE_DIR}"

                if (( QUIET == 0 )); then
                    aggregate_phase_logs "${OUT_CSV}" "${PIPE_DIR}" "${n}" "prep" "0"
                    aggregate_phase_logs "${OUT_CSV}" "${PIPE_DIR}" "${n}" "sign" "${SIGN_REPEATS}"
                else
                    aggregate_phase_logs "${OUT_CSV}" "${PIPE_DIR}" "${n}" "prep" "0" >/dev/null
                    aggregate_phase_logs "${OUT_CSV}" "${PIPE_DIR}" "${n}" "sign" "${SIGN_REPEATS}" >/dev/null
                fi
                rm -rf "${PIPE_DIR}"
            done

            rm -rf "${WORK_ROOT}/p${param}_n${n}_"*
            continue
        fi

        BASE_POOL_DIR=""

        # 1. Keygen + distributed preprocessing across PREP_DELAYS.
        for d_ms in "${PREP_DELAYS[@]}"; do
            PREP_BUNDLE_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_pool"
            KG_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_kg"
            PR_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_pr"
            mkdir -p "${PREP_BUNDLE_DIR}" "${KG_LOG_DIR}" "${PR_LOG_DIR}"

            SEED_ARGS=()
            if [[ -n "${SEED}" ]]; then
                SEED_ARGS+=(--seed "$(( SEED + param * 1000 + n * 10 + d_ms ))")
            fi

            CFG_KG="${KG_LOG_DIR}/peers.conf"
            point_setup "${d_ms}"
            alloc_ports_and_write_conf "${CFG_KG}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "keygen" "${n}" "${CFG_KG}" \
                "${PREP_BUNDLE_DIR}" "${KG_LOG_DIR}" "${KEYGEN_REPEATS}" \
                -t "${t}" "${KG_EXTRA_ARGS[@]}" "${SEED_ARGS[@]}"
            if (( QUIET == 0 )); then
                aggregate_phase_logs "${OUT_CSV}" "${KG_LOG_DIR}" "${n}" "keygen" "${KEYGEN_REPEATS}"
            else
                aggregate_phase_logs "${OUT_CSV}" "${KG_LOG_DIR}" "${n}" "keygen" "${KEYGEN_REPEATS}" >/dev/null
            fi

            if (( SKIP_PREP == 0 )); then
            CFG_PR="${PR_LOG_DIR}/peers.conf"
            point_setup "${d_ms}"
            alloc_ports_and_write_conf "${CFG_PR}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "prep" "${n}" "${CFG_PR}" \
                "${PREP_BUNDLE_DIR}" "${PR_LOG_DIR}" "${PREP_REPEATS}" \
                -B "${B_VAL}" "${PREP_EXTRA_ARGS[@]}" "${SEED_ARGS[@]}"
            if (( QUIET == 0 )); then
                aggregate_phase_logs "${OUT_CSV}" "${PR_LOG_DIR}" "${n}" "prep" "${PREP_REPEATS}"
            else
                aggregate_phase_logs "${OUT_CSV}" "${PR_LOG_DIR}" "${n}" "prep" "${PREP_REPEATS}" >/dev/null
            fi
            fi

            if [[ -z "${BASE_POOL_DIR}" ]]; then
                BASE_POOL_DIR="${PREP_BUNDLE_DIR}"
            fi
        done

        # 2. Online threshold signing across SIGN_DELAYS using distributed bundles.
        if (( SKIP_SIGN == 0 )); then
        for d_ms in "${SIGN_DELAYS[@]}"; do
            SRC_POOL="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_pool"
            if [[ ! -d "${SRC_POOL}" ]]; then
                SRC_POOL="${BASE_POOL_DIR}"
            fi

            SIGN_BUNDLE_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_sign_bundles"
            SG_LOG_DIR="${WORK_ROOT}/p${param}_n${n}_d${d_ms}_sg"
            mkdir -p "${SIGN_BUNDLE_DIR}" "${SG_LOG_DIR}"
            cp "${SRC_POOL}/pk.bin" "${SIGN_BUNDLE_DIR}/pk.bin"
            for (( i = 1; i <= n; i++ )); do
                cp "${SRC_POOL}/party_${i}.bin" "${SIGN_BUNDLE_DIR}/party_${i}.bin"
            done

            SEED_ARGS=()
            if [[ -n "${SEED}" ]]; then
                SEED_ARGS+=(--seed "$(( SEED + 500000 + param * 1000 + n * 10 + d_ms ))")
            fi

            CFG_SG="${SG_LOG_DIR}/peers.conf"
            point_setup "${d_ms}"
            alloc_ports_and_write_conf "${CFG_SG}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "sign" "${n}" "${CFG_SG}" \
                "${SIGN_BUNDLE_DIR}" "${SG_LOG_DIR}" "${SIGN_REPEATS}" \
                -K "${K_VAL}" -B "${B_VAL}" --replenish \
                "${PREP_EXTRA_ARGS[@]}" "${SIGN_MODE_ARGS[@]}" "${SEED_ARGS[@]}"
            verify_signatures_consistent "${param}" "${n}" "${SIGN_REPEATS}" "${SG_LOG_DIR}"

            if (( QUIET == 0 )); then
                aggregate_phase_logs "${OUT_CSV}" "${SG_LOG_DIR}" "${n}" "sign" "${SIGN_REPEATS}"
            else
                aggregate_phase_logs "${OUT_CSV}" "${SG_LOG_DIR}" "${n}" "sign" "${SIGN_REPEATS}" >/dev/null
            fi
            rm -rf "${SIGN_BUNDLE_DIR}"
        done
        fi

        # Optional end-to-end pipeline mode check (prep -> sign in one mesh).
        if (( RUN_PIPELINE_CHECK == 1 )); then
            PIPE_DIR="${WORK_ROOT}/p${param}_n${n}_pipe"
            mkdir -p "${PIPE_DIR}"
            cp "${BASE_POOL_DIR}/pk.bin" "${PIPE_DIR}/pk.bin"
            for (( i = 1; i <= n; i++ )); do
                cp "${BASE_POOL_DIR}/party_${i}.bin" "${PIPE_DIR}/party_${i}.bin"
            done
            CFG_PL="${PIPE_DIR}/peers.conf"
            point_setup "0"
            alloc_ports_and_write_conf "${CFG_PL}" "${n}" "${CONF_DELAY}"
            run_party_mesh "${PARTY_BIN}" "pipeline" "${n}" "${CFG_PL}" \
                "${PIPE_DIR}" "${PIPE_DIR}" "2" -B "${B_VAL}" -K "${K_VAL}" \
                "${PREP_EXTRA_ARGS[@]}" "${SIGN_MODE_ARGS[@]}"
            verify_signatures_consistent "${param}" "${n}" "2" "${PIPE_DIR}"
            if (( QUIET == 0 )); then
                echo "  [ML-DSA-${param} n=${n} pipeline] verified 2 end-to-end signatures"
            fi
            rm -rf "${PIPE_DIR}"
        fi

        # Clean up large bundle pools for this (param, n) before moving on.
        rm -rf "${WORK_ROOT}/p${param}_n${n}_"*
    done
done

if (( WAN_MODE == 1 || SKIP_SIGN == 1 )); then
    # The summary tables are laid out for the uniform-delay grid with online signing.
    REL_CSVS=()
    for cf in "${CSV_FILES[@]}"; do
        REL_CSVS+=("${cf#"${REPO_ROOT}/"}")
    done
    if (( WAN_MODE == 1 )); then
        echo "Emulated WAN results: ${REL_CSVS[*]}"
    else
        echo "Prep/keygen results: ${REL_CSVS[*]}"
    fi
    exit 0
fi

SUMMARIZE_ARGS=(--results-dir "${RESULTS_DIR}")
if [[ "${PROTOCOL}" == "quorus2" ]]; then
    SUMMARIZE_ARGS+=(
        --out-md "${RESULTS_DIR}/quorus2_summary.md"
        --out-tex "${RESULTS_DIR}/quorus2_summary.tex"
    )
elif [[ "${PROTOCOL}" == "quorus2lut" ]]; then
    SUMMARIZE_ARGS+=(
        --out-md "${RESULTS_DIR}/quorus2lut_summary.md"
        --out-tex "${RESULTS_DIR}/quorus2lut_summary.tex"
    )
fi
if (( QUIET == 1 )); then
    SUMMARIZE_ARGS+=(-q)
fi
python3 "${SCRIPT_DIR}/summarize.py" "${SUMMARIZE_ARGS[@]}" "${CSV_FILES[@]}"
