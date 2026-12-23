#!/usr/bin/env bash
# Launch n threshold ML-DSA parties on localhost, run signing sessions,
# verify all generated signatures, and collect per-party metrics into a CSV.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

N=3
T=""
PARAM=44
K=""
REPEATS=1
DELAY_MS=0
PRESIGS=""
SEED=""
LEADER_ONLY_R3=0
USE_TLS=0
BENCH_REUSE_POOL=0
QUIET=0
CSV_OUT=""
RAW_DIR=""
BUILD_DIR="build"
WAN_ARGS=()
PIN_CORES=1
ALLOW_OVERSUBSCRIBE=0
CHECK_DETERMINISM=0
PROFILE="balanced"
WAVES=""
R1_HEADER="legacy"
MAX_ATTEMPTS=""
T0_PERIOD_MS=""
ROUND_TIMEOUT_MS=""
EXTRA_SPIN=()
T0_LEAD_MS=300

usage() {
    cat >&2 <<EOF
Usage: $0 [options]
  -n <parties>          Number of parties (default: 3)
  -t <threshold>        Corruption threshold t, 2*t + 1 <= n (default: (n-1)/2)
  -p, --param <44|65|87> ML-DSA parameter set (default: 44)
  -K <attempts>         Parallel attempts per round batch (default: 9/11/8)
  -r, --repeats <count> Number of signatures to generate (default: 1)
  -d, --delay-ms <ms>   Artificial one-way link delay in ms (default: 0)
  --wan-matrix <file>   Emulated WAN: region RTT matrix (e.g. scripts/wan/aws7_rtt.csv)
  --bandwidth <Mbit/s>  Emulated link bandwidth (default: unlimited)
  --jitter <ms>         Emulated per-frame delay jitter, std. dev. (default: 0)
  --leader-only-r3      Send Round-3 shares only to party 1
  --profile <name>      Scheduling profile: balanced (K every wave, default),
                        economy (first wave 3/4/3, then K), tail (12/14/11)
  --waves <K0,K1,...>   Explicit wave sizes (the last one repeats)
  --max-attempts <M>    Attempt budget per request (default: 512)
  --t0-period-ms <P>    Agreed request input: request k starts at
                        T_0 = base + k * P (CLOCK_REALTIME, base = launch
                        time + --t0-lead-ms) and owns pool positions
                        [k M, (k+1) M); the pool holds repeats * M
  --t0-lead-ms <ms>     Time from the last party's readiness to the first
                        T_0, at most 300 (default: 300)
                        P = auto takes the shortest period the parties
                        accept (needs --round-timeout-ms)
  --round-timeout-ms <ms> Round budget Delta passed to the parties
  --start-spin-ms <ms>  Busy-wait before each T_0 (default 2; a long spin
                        keeps idle cores from deep sleep states)
  --r1-header <mode>    Round-1 encoding: legacy (one tag per attempt,
                        default) or shared (one header per wave)
  --tls                 Use post-quantum TLS 1.3 (X25519MLKEM768 + ML-DSA-65;
                        requires OpenSSL >= 3.5 build and OPENSSL=<bin> if
                        system openssl < 3.5)
  --bench-reuse-pool    Disable durable reservation journal (benchmark only)
  --presigs <count>     Explicit presignature count per party
  --seed <u64>          Optional deterministic dealer seed
  --pin                 Pin each party process to a distinct physical core (default)
  --no-pin              Disable CPU core pinning
  --allow-oversubscribe Allow party count n when n + 1 exceeds physical cores
  --raw-dir <dir>       Save per-party CSVs, peak RSS logs, and neutral provenance
  --check-determinism   Run twice with a fixed seed and verify identical byte/retry counts
  -o, --out <csv_path>  Output CSV path
  --build-dir <dir>     CMake build directory (default: ./build)
  -q, --quiet           Suppress per-signature party stdout
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) N="$2"; shift 2 ;;
        -t) T="$2"; shift 2 ;;
        -p|--param) PARAM="$2"; shift 2 ;;
        -K) K="$2"; shift 2 ;;
        -r|--repeats) REPEATS="$2"; shift 2 ;;
        -d|--delay|--delay-ms) DELAY_MS="$2"; shift 2 ;;
        --wan-matrix|--bandwidth|--jitter|--jitter-frac) WAN_ARGS+=("$1" "$2"); shift 2 ;;
        --leader-only-r3) LEADER_ONLY_R3=1; shift ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --waves) WAVES="$2"; shift 2 ;;
        --r1-header) R1_HEADER="$2"; shift 2 ;;
        --max-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
        --t0-period-ms) T0_PERIOD_MS="$2"; shift 2 ;;
        --round-timeout-ms) ROUND_TIMEOUT_MS="$2"; shift 2 ;;
        --start-spin-ms) EXTRA_SPIN=(--start-spin-ms "$2"); shift 2 ;;
        --t0-lead-ms) T0_LEAD_MS="$2"; shift 2 ;;
        --tls) USE_TLS=1; shift ;;
        --bench-reuse-pool) BENCH_REUSE_POOL=1; shift ;;
        --presigs) PRESIGS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --pin) PIN_CORES=1; shift ;;
        --no-pin) PIN_CORES=0; shift ;;
        --allow-oversubscribe) ALLOW_OVERSUBSCRIBE=1; shift ;;
        --raw-dir) RAW_DIR="$2"; shift 2 ;;
        --check-determinism) CHECK_DETERMINISM=1; shift ;;
        -o|--out|--csv) CSV_OUT="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        -q|--quiet) QUIET=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "${PARAM}" != "44" && "${PARAM}" != "65" && "${PARAM}" != "87" ]]; then
    echo "Error: --param must be 44, 65, or 87 (got ${PARAM})" >&2
    exit 1
fi

if [[ -z "${T}" ]]; then
    T=$(( (N - 1) / 2 ))
fi

if (( N < 1 || N > 255 || 2 * T + 1 > N )); then
    echo "Error: invalid (n=${N}, t=${T}); require 1 <= n <= 255 and 2*t + 1 <= n" >&2
    exit 1
fi

if [[ -z "${K}" ]]; then
    case "${PARAM}" in
        44) K=9 ;;
        65) K=11 ;;
        87) K=8 ;;
    esac
fi

DEALER_BIN="${BUILD_DIR}/sieve_dealer_${PARAM}"
PARTY_BIN="${BUILD_DIR}/sieve_party_${PARAM}"
if [[ ! -x "${DEALER_BIN}" || ! -x "${PARTY_BIN}" ]]; then
    echo "Error: binaries not found in ${BUILD_DIR} (expected sieve_dealer_${PARAM}, sieve_party_${PARAM})" >&2
    exit 1
fi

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

if (( ALLOW_OVERSUBSCRIBE == 0 && N + 1 > NUM_PHYS_CORES )); then
    echo "Error: n=${N} requires >= $((N + 1)) physical cores (detected ${NUM_PHYS_CORES}); pass --allow-oversubscribe to override" >&2
    exit 1
fi

HAS_TASKSET=0
if command -v taskset >/dev/null 2>&1; then
    HAS_TASKSET=1
fi
TIME_BIN=""
if [[ -x /usr/bin/time ]]; then
    TIME_BIN="/usr/bin/time"
fi

if (( CHECK_DETERMINISM == 1 )); then
    DET_SEED="${SEED:-20261129}"
    DET_REPS="${REPEATS}"
    if (( DET_REPS < 3 )); then
        DET_REPS=3
    fi
    DET_DIR="$(mktemp -d "${BUILD_DIR}/det_check_tmp.XXXXXX")"
    trap 'rm -rf "${DET_DIR}"' EXIT INT TERM
    PIN_ARGS=(--pin)
    if (( PIN_CORES == 0 )); then
        PIN_ARGS=(--no-pin)
    fi
    if (( ALLOW_OVERSUBSCRIBE == 1 )); then
        PIN_ARGS+=(--allow-oversubscribe)
    fi
    "$0" --build-dir "${BUILD_DIR}" -p "${PARAM}" -n "${N}" -t "${T}" -K "${K}" \
        -r "${DET_REPS}" -d "${DELAY_MS}" --seed "${DET_SEED}" \
        -o "${DET_DIR}/run1.csv" -q "${PIN_ARGS[@]}" >/dev/null
    "$0" --build-dir "${BUILD_DIR}" -p "${PARAM}" -n "${N}" -t "${T}" -K "${K}" \
        -r "${DET_REPS}" -d "${DELAY_MS}" --seed "${DET_SEED}" \
        -o "${DET_DIR}/run2.csv" -q "${PIN_ARGS[@]}" >/dev/null
    python3 - "${DET_DIR}/run1.csv" "${DET_DIR}/run2.csv" "${DET_SEED}" <<'PY'
import csv
import sys

r1 = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
r2 = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
cols = (
    "party_id", "sig_idx", "batches", "winning_attempt",
    "r1_bytes", "r2_bytes", "r3_bytes", "total_bytes", "wire_bytes", "verified",
)
if len(r1) != len(r2) or any(tuple(a[c] for c in cols) != tuple(b[c] for c in cols) for a, b in zip(r1, r2)):
    raise SystemExit("DETERMINISM CHECK FAILED: byte/retry columns differed between seeded runs")
print(f"DETERMINISM CHECK PASS: {len(r1)} rows identical across two runs (seed={sys.argv[3]})")
PY
    exit 0
fi

mkdir -p "${BUILD_DIR}"
if [[ -z "${CSV_OUT}" ]]; then
    CSV_OUT="${BUILD_DIR}/run_local_mldsa${PARAM}_n${N}_d${DELAY_MS}.csv"
fi
mkdir -p "$(dirname "${CSV_OUT}")"
if [[ -n "${RAW_DIR}" ]]; then
    mkdir -p "${RAW_DIR}"
fi

WORK_DIR="$(mktemp -d "${BUILD_DIR}/run_local_tmp.XXXXXX")"
PIDS=()

cleanup() {
    local pid
    for pid in "${PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT INT TERM

# Pick N free localhost TCP ports and compute a safe presignature pool size
# (failure probability < 10^-10 across REPEATS signatures).
read -r COMPUTED_PRESIGS PORTS_LINE < <(python3 - "${PARAM}" "${N}" "${K}" "${REPEATS}" "${PROFILE}" "${WAVES}" <<'PY'
import math
import socket
import sys

param = int(sys.argv[1])
n = int(sys.argv[2])
k = int(sys.argv[3])
repeats = int(sys.argv[4])
profile = sys.argv[5]
waves_arg = sys.argv[6]

p_map = {44: 0.235, 65: 0.195, 87: 0.260}
p = p_map[param]
economy0 = {44: 3, 65: 4, 87: 3}[param]
tail_k = {44: 12, 65: 14, 87: 11}[param]
if waves_arg:
    waves = [int(x) for x in waves_arg.split(",")]
elif profile == "economy":
    waves = [economy0, k]
elif profile == "tail":
    waves = [tail_k]
else:
    waves = [k]
slack = 0
if waves != [k]:
    slack = sum(waves)
    # Wave sizes differ: bound the pool by the worst case of
    # ceil(repeats / P(success)) waves of the largest size plus slack, with
    # the per-request count of waves bounded as for a uniform profile of the
    # smallest wave size.
    k = min(waves)
p_batch = 1.0 - (1.0 - p) ** k

# Find minimal batch pool B such that Pr[Bin(B, p_batch) < repeats] <= 1e-10.
b = repeats
while True:
    # Exact binomial lower tail Pr[X < repeats]
    tail = 0.0
    for s in range(repeats):
        log_t = (
            math.lgamma(b + 1)
            - math.lgamma(s + 1)
            - math.lgamma(b - s + 1)
            + s * math.log(p_batch)
            + (b - s) * math.log(max(1e-300, 1.0 - p_batch))
        )
        tail += math.exp(log_t)
    if tail <= 1e-10:
        break
    b += 1

socks = []
ports = []
for _ in range(n):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks:
    s.close()

print(f"{b * max(waves) + slack} {' '.join(ports)}")
PY
)

if [[ -z "${PRESIGS}" ]]; then
    PRESIGS="${COMPUTED_PRESIGS}"
    if [[ -n "${T0_PERIOD_MS}" ]]; then
        # Each request owns a fixed allocation of its attempt budget.
        PRESIGS=$(( REPEATS * ${MAX_ATTEMPTS:-512} ))
    fi
fi

read -r -a PORTS <<< "${PORTS_LINE}"
CFG_FILE="${WORK_DIR}/peers.conf"
{
    echo "# Sieve localhost peer table (n=${N})"
    for (( i = 0; i < N; i++ )); do
        id=$(( i + 1 ))
        echo "${id} 127.0.0.1 ${PORTS[$i]}"
    done
} > "${CFG_FILE}"

DEALER_ARGS=(
    -n "${N}"
    -t "${T}"
    -K "${PRESIGS}"
    --config "${CFG_FILE}"
    --out-dir "${WORK_DIR}"
    -q
)
if [[ -n "${SEED}" ]]; then
    DEALER_ARGS+=(--seed "${SEED}")
fi

"${DEALER_BIN}" "${DEALER_ARGS[@]}"

EXTRA_PARTY_ARGS=()
if (( LEADER_ONLY_R3 == 1 )); then
    EXTRA_PARTY_ARGS+=(--leader-only-r3)
fi
if (( USE_TLS == 1 )); then
    "${SCRIPT_DIR}/gen_test_pki.sh" -n "${N}" --out-dir "${WORK_DIR}/pki"
    EXTRA_PARTY_ARGS+=(
        --tls
        --tls-ca "${WORK_DIR}/pki/ca.crt"
        --tls-peers "${WORK_DIR}/pki/tls_peers.conf"
    )
fi
if (( QUIET == 1 )); then
    EXTRA_PARTY_ARGS+=(-q)
fi
if (( ${#WAN_ARGS[@]} > 0 )); then
    EXTRA_PARTY_ARGS+=("${WAN_ARGS[@]}")
    if (( DELAY_MS > 0 )); then
        EXTRA_PARTY_ARGS+=(--delay-ms "${DELAY_MS}")
    fi
else
    EXTRA_PARTY_ARGS+=(--delay-ms "${DELAY_MS}")
fi

AGREED_ARGS=()
if [[ -n "${ROUND_TIMEOUT_MS}" ]]; then
    EXTRA_PARTY_ARGS+=(--round-timeout-ms "${ROUND_TIMEOUT_MS}")
fi
EXTRA_PARTY_ARGS+=(${EXTRA_SPIN[@]+"${EXTRA_SPIN[@]}"})
if [[ "${T0_PERIOD_MS}" == "auto" ]]; then
    if [[ -z "${ROUND_TIMEOUT_MS}" ]]; then
        echo "Error: --t0-period-ms auto needs --round-timeout-ms" >&2
        exit 1
    fi
    # The parties' own bound (skew + (j_max + 1) rounds for this profile,
    # budget and round timeout), printed by the party binary.
    PMIN_ARGS=(--print-min-period -K "${K}" --profile "${PROFILE}"
               --round-timeout-ms "${ROUND_TIMEOUT_MS}")
    [[ -n "${WAVES}" ]] && PMIN_ARGS+=(--waves "${WAVES}")
    [[ -n "${MAX_ATTEMPTS}" ]] && PMIN_ARGS+=(--max-attempts "${MAX_ATTEMPTS}")
    (( LEADER_ONLY_R3 == 1 )) && PMIN_ARGS+=(--leader-only-r3)
    T0_PERIOD_MS=$("${PARTY_BIN}" "${PMIN_ARGS[@]}")
fi
if [[ -n "${T0_PERIOD_MS}" ]]; then
    # All parties run on this host: T_0 is on CLOCK_MONOTONIC, and the
    # first T_0 is chosen once every party reported its setup complete.
    AGREED_ARGS=(--t0-clock mono --t0-base-file "${WORK_DIR}/t0base"
                 --t0-period-ms "${T0_PERIOD_MS}")
fi

for (( i = 0; i < N; i++ )); do
    id=$(( i + 1 ))
    CMD_PREFIX=()
    if (( PIN_CORES == 1 && HAS_TASKSET == 1 && N <= NUM_PHYS_CORES )); then
        CMD_PREFIX+=(taskset -c "${PHYS_CORE_LIST[$i]}")
    fi
    if [[ -n "${TIME_BIN}" ]]; then
        CMD_PREFIX+=("${TIME_BIN}" -f "%M" -o "${WORK_DIR}/party_${id}.rss")
    fi
    PARTY_TLS_ARGS=()
    if (( USE_TLS == 1 )); then
        PARTY_TLS_ARGS=(
            --tls-cert "${WORK_DIR}/pki/party_${id}.crt"
            --tls-key "${WORK_DIR}/pki/party_${id}.key"
        )
    fi
    PARTY_JOURNAL_ARGS=(--journal "${WORK_DIR}/party_${id}.journal" --journal-first-use)
    if (( BENCH_REUSE_POOL == 1 )); then
        PARTY_JOURNAL_ARGS=(--bench-reuse-pool)
    fi
    ${CMD_PREFIX[@]+"${CMD_PREFIX[@]}"} "${PARTY_BIN}" --insecure-plaintext \
        --id "${id}" \
        --config "${CFG_FILE}" \
        --bundle "${WORK_DIR}/party_${id}.bin" \
        --pk "${WORK_DIR}/pk.bin" \
        -K "${K}" \
        --profile "${PROFILE}" \
        ${WAVES:+--waves "${WAVES}"} \
        --r1-header "${R1_HEADER}" \
        ${MAX_ATTEMPTS:+--max-attempts "${MAX_ATTEMPTS}"} \
        --repeats "${REPEATS}" \
        --sig-out "${WORK_DIR}/party_${id}.sigs" \
        --log "${WORK_DIR}/party_${id}.csv" \
        "${PARTY_JOURNAL_ARGS[@]}" \
        ${AGREED_ARGS[@]+"${AGREED_ARGS[@]}"} \
        ${PARTY_TLS_ARGS[@]+"${PARTY_TLS_ARGS[@]}"} \
        "${EXTRA_PARTY_ARGS[@]}" \
        2>"${WORK_DIR}/party_${id}.err" &
    PIDS+=("$!")
done

if [[ -n "${T0_PERIOD_MS}" ]]; then
    python3 - "${WORK_DIR}/t0base" "${N}" "${T0_LEAD_MS}" <<'PY' &
import os
import sys
import time

path, n, lead_ms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
end = time.monotonic() + 600
while time.monotonic() < end:
    if all(os.path.exists(f"{path}.ready.{i}") for i in range(1, n + 1)):
        break
    time.sleep(0.005)
with open(path + ".tmp", "w") as f:
    f.write(f"{time.monotonic_ns() + min(lead_ms, 300) * 1000000}\n")
os.replace(path + ".tmp", path)
PY
fi

FAIL=0
for (( i = 0; i < N; i++ )); do
    id=$(( i + 1 ))
    if ! wait "${PIDS[$i]}"; then
        echo "Error: party ${id} exited with failure:" >&2
        cat "${WORK_DIR}/party_${id}.err" >&2 || true
        FAIL=1
    fi
done

if (( FAIL != 0 )); then
    exit 1
fi

# Verify signature outputs across parties.
if (( LEADER_ONLY_R3 == 0 )); then
    for (( i = 1; i < N; i++ )); do
        id=$(( i + 1 ))
        if ! cmp -s "${WORK_DIR}/party_1.sigs" "${WORK_DIR}/party_${id}.sigs"; then
            echo "Error: signature mismatch between party 1 and party ${id}" >&2
            exit 1
        fi
    done
else
    if [[ ! -s "${WORK_DIR}/party_1.sigs" ]]; then
        echo "Error: leader party 1 did not write signatures" >&2
        exit 1
    fi
    python3 - "${WORK_DIR}" "${N}" "${REPEATS}" <<'PYCODE'
import csv
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
n = int(sys.argv[2])
repeats = int(sys.argv[3])
leader = (work / "party_1.sigs").read_bytes()
if len(leader) % repeats:
    raise SystemExit("leader signature output has an invalid length")
sig_len = len(leader) // repeats
for party in range(2, n + 1):
    with (work / f"party_{party}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = b"".join(
        leader[int(row["sig_idx"]) * sig_len:(int(row["sig_idx"]) + 1) * sig_len]
        for row in rows if int(row["fallback_waves"]) > 0
    )
    path = work / f"party_{party}.sigs"
    actual = path.read_bytes() if path.exists() else b""
    if actual != expected:
        raise SystemExit(f"fallback signatures differ for party {party}")
PYCODE
fi

# Merge per-party CSV logs (including peak RSS) into CSV_OUT and summarize.
if [[ -n "${RAW_DIR}" ]]; then
    VER_STR="artifact-v1"
    if [[ -f "${REPO_ROOT}/VERSION" ]]; then
        VER_STR="$(tr -d '\r\n' < "${REPO_ROOT}/VERSION")"
    fi
    SHA_FN="sha256sum"
    command -v sha256sum >/dev/null 2>&1 || SHA_FN="shasum -a 256"
    PARTY_SHA="$($SHA_FN "${PARTY_BIN}" | awk '{print $1}')"
    DEALER_SHA="$($SHA_FN "${DEALER_BIN}" | awk '{print $1}')"
    cat > "${RAW_DIR}/provenance.txt" <<EOF
ARTIFACT_VERSION: ${VER_STR}
UTC_DATE: $(date -u +%Y-%m-%dT%H:%M:%SZ)
KERNEL: $(uname -srm)
PHYSICAL_CORES: ${NUM_PHYS_CORES}
PINNING: $(( PIN_CORES == 1 && HAS_TASKSET == 1 && N <= NUM_PHYS_CORES ))
OVERSUBSCRIBE_ALLOWED: ${ALLOW_OVERSUBSCRIBE}
PARAM_SET: ML-DSA-${PARAM}
N: ${N}
T: ${T}
K: ${K}
REPEATS: ${REPEATS}
DELAY_MS: ${DELAY_MS}
SEED: ${SEED:-random}
PARTY_BINARY_SHA256: ${PARTY_SHA}
DEALER_BINARY_SHA256: ${DEALER_SHA}
EOF
    for (( i = 1; i <= N; i++ )); do
        cp "${WORK_DIR}/party_${i}.csv" "${RAW_DIR}/party_${i}.csv"
        [[ -f "${WORK_DIR}/party_${i}.rss" ]] && cp "${WORK_DIR}/party_${i}.rss" "${RAW_DIR}/party_${i}.rss"
        [[ -s "${WORK_DIR}/party_${i}.err" ]] && cp "${WORK_DIR}/party_${i}.err" "${RAW_DIR}/party_${i}.err"
    done
fi

python3 - "${WORK_DIR}" "${CSV_OUT}" "${N}" "${REPEATS}" "${REPO_ROOT}" <<'PY'
import csv
import os
import statistics
import sys

work_dir = sys.argv[1]
csv_path = sys.argv[2]
n = int(sys.argv[3])
repeats = int(sys.argv[4])
repo_root = sys.argv[5]

rows = []
fieldnames = None
rss_vals = []
r0_keys = set()
for pid in range(1, n + 1):
    rss_kb = ""
    rpath = os.path.join(work_dir, f"party_{pid}.rss")
    if os.path.exists(rpath):
        txt = open(rpath, encoding="utf-8").read().strip().splitlines()
        if txt and txt[-1].strip().isdigit():
            rss_kb = txt[-1].strip()
            rss_vals.append(int(rss_kb))
    with open(os.path.join(work_dir, f"party_{pid}.csv"), newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        r0_keys |= set(reader.fieldnames or [])
        if fieldnames is None:
            fieldnames = list(reader.fieldnames or [])
            if "peak_rss_kb" not in fieldnames:
                fieldnames.append("peak_rss_kb")
        for r in reader:
            r["peak_rss_kb"] = rss_kb
            rows.append(r)

with open(csv_path, "w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

expected_rows = n * repeats
if len(rows) != expected_rows:
    raise SystemExit(f"Expected {expected_rows} CSV rows, got {len(rows)}")

if any(int(r["verified"]) != 1 for r in rows):
    raise SystemExit("Verification failure recorded in CSV")

p1 = [r for r in rows if int(r["party_id"]) == 1]
lats = [float(r["latency_ms"]) for r in p1]


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


req = [float(r["req_latency_ms"]) for r in p1] if "req_latency_ms" in r0_keys else []
cpus = [float(r["cpu_ms"]) for r in rows]
tot_bytes = [int(r["total_bytes"]) for r in rows]
wire_bytes = [int(r["wire_bytes"]) for r in rows]
batches = [int(r["batches"]) for r in p1]
r0 = p1[0]
rss_str = f"rss_max={max(rss_vals) / 1024.0:.1f}MB | " if rss_vals else ""
try:
    rel_csv = os.path.relpath(csv_path, repo_root)
except ValueError:
    rel_csv = os.path.basename(csv_path)

print(
    f"SUMMARY ML-DSA-{r0['param_set']} n={n} t={r0['t']} K={r0['K']} "
    f"repeats={repeats} delay={r0['delay_ms']}ms leader_r3={r0['leader_only_r3']} | "
    f"lat_med={statistics.median(lats):.2f}ms lat_mean={statistics.mean(lats):.2f}ms "
    f"(batches_mean={statistics.mean(batches):.2f}) | "
    f"cpu_mean={statistics.mean(cpus):.2f}ms | {rss_str}"
    f"payload_B/party/sig={statistics.mean(tot_bytes):.0f} "
    f"wire_B/party/sig={statistics.mean(wire_bytes):.0f} | "
    f"csv={rel_csv}"
)
if req:
    att = [int(r["attempts"]) for r in p1]
    print(
        f"PER_SIGNATURE profile={r0['profile']} r1_header={r0['r1_header']} "
        f"requests={len(p1)} | req_latency_ms median={statistics.median(req):.2f} "
        f"mean={statistics.mean(req):.2f} p95={quantile(req, 0.95):.2f} "
        f"p99={quantile(req, 0.99):.2f} | attempts/sig mean={statistics.mean(att):.3f} "
        f"| waves/sig mean={statistics.mean(batches):.3f} | "
        f"online_B/party/sig={statistics.mean(tot_bytes):.0f} "
        f"r1_B/party/sig={statistics.mean(int(r['r1_bytes']) for r in rows):.0f} | "
        f"presignatures consumed/sig={statistics.mean(att):.3f}"
    )
PY
