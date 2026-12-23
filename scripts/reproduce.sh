#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Master reproduction driver for the Sieve threshold ML-DSA artifact.
# Builds the C11 library and binaries, runs analytical certificates, empirical
# locality checks, microbenchmarks, local delay sweeps, and emulated-WAN sweeps,
# generates LaTeX tables and pgfplots figures, checks results against reference
# tolerances, and compiles results/repro.pdf.

set -euo pipefail
export TZ=UTC

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="quick"
MODE_EXPLICIT=0
MAX_N=0
ONLY_GROUPS=""
SKIP_GROUPS=""
ALLOW_OVERSUBSCRIBE=0
JOBS=0
RESULTS_DIR="${REPO_ROOT}/results"
BUILD_DIR="${REPO_ROOT}/build"
TEX_ONLY=0
FROM_EXPECTED=0
CHECK_ENV_ONLY=0
RUN_ANON=0
ANON_PATTERNS=""
FORCE=0
SEED=20261129
BW_MODEL="nic"

ALL_GROUPS=(model pool soundness locality kernels online prep keygen robust fault wan baselines neon)

usage() {
    cat >&2 <<EOF
Usage: $0 [options]

Modes (mutually exclusive; default: --quick):
  --smoke                   10-minute end-to-end validation (no Go/network needed)
  --quick                   Under 1 hour on 8 physical cores (small n, WAN included)
  --full                    Full paper parameters (up to n = 127 on 128+ cores)

Filtering and resource control:
  --max-n <N>               Drop configurations with party count n > N
  --only <g1,g2,...>        Run only the listed groups (${ALL_GROUPS[*]})
  --skip <g1,g2,...>        Skip the listed groups
  --allow-oversubscribe     Run points even when n + 1 exceeds physical core count
  --jobs <J>                Worker count for build and parallelizable tasks
  --bw-model <nic|link>     Bandwidth model (default: nic)

Directories and actions:
  --results-dir <DIR>       Output directory (default: ./results)
  --build-dir <DIR>         CMake build directory (default: ./build)
  --tex-only                Regenerate LaTeX, check report, and PDF from existing CSVs
  --from-expected           Copy repro/expected/ into results/csv/ before --tex-only
  --check-env               Check environment and write env.txt, then exit
  --anon                    Also run repro/anon_check.sh during --check-env
  --patterns <FILE>         External pattern file for --anon
  --force                   Archive existing results/ and re-run all selected steps
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke) MODE="smoke"; MODE_EXPLICIT=1; shift ;;
        --quick) MODE="quick"; MODE_EXPLICIT=1; shift ;;
        --full) MODE="full"; MODE_EXPLICIT=1; shift ;;
        --max-n) MAX_N="$2"; shift 2 ;;
        --only) ONLY_GROUPS="$2"; shift 2 ;;
        --skip) SKIP_GROUPS="$2"; shift 2 ;;
        --allow-oversubscribe) ALLOW_OVERSUBSCRIBE=1; shift ;;
        --jobs|-j) JOBS="$2"; shift 2 ;;
        --bw-model) BW_MODEL="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --tex-only) TEX_ONLY=1; shift ;;
        --from-expected) FROM_EXPECTED=1; shift ;;
        --check-env) CHECK_ENV_ONLY=1; shift ;;
        --anon) RUN_ANON=1; shift ;;
        --patterns) ANON_PATTERNS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown option '$1'" >&2; usage; exit 1 ;;
    esac
done

if (( FROM_EXPECTED == 1 )); then
    TEX_ONLY=1
    if (( MODE_EXPLICIT == 0 )); then
        MODE="full"
    fi
fi

if [[ "${MODE}" != "smoke" && "${CHECK_ENV_ONLY}" == 0 && "${TEX_ONLY}" == 0 ]]; then
    if [[ "${ALLOW_OVERSUBSCRIBE}" == 1 ]]; then
        echo "Final sweep does not support oversubscription." >&2
        exit 2
    fi
    (( JOBS > 0 )) || JOBS=8
    FINAL_EXTRA=()
    (( FORCE == 1 )) && FINAL_EXTRA+=(--force)
    [[ -n "${ONLY_GROUPS}" ]] && FINAL_EXTRA+=(--only "${ONLY_GROUPS}")
    [[ -n "${SKIP_GROUPS}" ]] && FINAL_EXTRA+=(--skip "${SKIP_GROUPS}")
    exec python3 "${REPO_ROOT}/repro/final_sweep.py" --mode "${MODE}" \
        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}" --jobs "${JOBS}" \
        --bw-model "${BW_MODEL}" --max-n "${MAX_N}" "${FINAL_EXTRA[@]}"
fi

START_EPOCH="$(date -u +%s)"

detect_physical_cores() {
    python3 - <<'PY'
import os
import subprocess

def linux_phys_cores():
    pairs = set()
    phys_id = 0
    core_id = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fp:
            for raw in fp:
                line = raw.strip()
                if not line:
                    if core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id = 0
                    core_id = None
                    continue
                if ":" not in line:
                    continue
                k, v = [p.strip() for p in line.split(":", 1)]
                if k == "physical id":
                    phys_id = int(v)
                elif k == "core id":
                    core_id = int(v)
            if core_id is not None:
                pairs.add((phys_id, core_id))
    except OSError:
        pass
    if pairs:
        return len(pairs)
    try:
        out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True)
        for line in out.splitlines():
            if line and not line.startswith("#"):
                pairs.add(tuple(line.split(",")[:2]))
        if pairs:
            return len(pairs)
    except Exception:
        pass
    return os.cpu_count() or 1

print(linux_phys_cores())
PY
}

PHYS_CORES="$(detect_physical_cores)"
if (( JOBS <= 0 )); then
    JOBS="${PHYS_CORES}"
fi

# Check environment Mode
if (( CHECK_ENV_ONLY == 1 )); then
    mkdir -p "${RESULTS_DIR}"
    "${REPO_ROOT}/repro/env_report.sh" --out "${RESULTS_DIR}/env.txt" --check
    if (( RUN_ANON == 1 )); then
        ANON_ARGS=(--results-dir "${RESULTS_DIR}")
        if [[ -n "${ANON_PATTERNS}" ]]; then
            ANON_ARGS+=(--patterns "${ANON_PATTERNS}")
        fi
        "${REPO_ROOT}/repro/anon_check.sh" "${ANON_ARGS[@]}"
    fi
    exit 0
fi

# Archive existing results directory on --force or mode change (unless --tex-only or --only).
if (( TEX_ONLY == 0 )) && [[ -d "${RESULTS_DIR}" ]]; then
    PREV_MODE=""
    if [[ -f "${RESULTS_DIR}/.mode" ]]; then
        PREV_MODE="$(cat "${RESULTS_DIR}/.mode" 2>/dev/null || true)"
    fi
    if (( FORCE == 1 )) || { [[ -z "${ONLY_GROUPS}" ]] && [[ -n "${PREV_MODE}" ]] && [[ "${PREV_MODE}" != "${MODE}" ]]; }; then
        STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
        ARCHIVE_DIR="${RESULTS_DIR}.old-${STAMP}"
        mv "${RESULTS_DIR}" "${ARCHIVE_DIR}"
        echo "Moved previous results directory to $(basename "${ARCHIVE_DIR}")"
    fi
fi

mkdir -p "${RESULTS_DIR}/raw" "${RESULTS_DIR}/csv" "${RESULTS_DIR}/tex"
if (( FROM_EXPECTED == 1 )); then
    echo "=== Copying reference expected data from repro/expected/ ==="
    cp "${REPO_ROOT}/repro/expected/"*.csv "${REPO_ROOT}/repro/expected/"*.json "${RESULTS_DIR}/csv/"
    if [[ ! -f "${RESULTS_DIR}/env.txt" ]]; then
        "${REPO_ROOT}/repro/env_report.sh" --out "${RESULTS_DIR}/env.txt" --build-dir "${BUILD_DIR}"
    fi
    if [[ ! -f "${RESULTS_DIR}/csv/cost_model_measured_check.json" ]]; then
        CM_CHK_OUT="$(python3 "${REPO_ROOT}/analysis/cost_model.py" --check "${REPO_ROOT}/analysis/measured/"local_r2_mldsa*.csv)"
        python3 - "${RESULTS_DIR}/csv/cost_model_measured_check.json" "${CM_CHK_OUT}" <<'PY'
import json, re, sys
out_p, txt = sys.argv[1], sys.argv[2]
m = re.search(r"(\d+)\s+rows compared,\s+tolerance\s+([\d.]+)%:\s+(PASS|FAIL)", txt)
rows = int(m.group(1)) if m else 0
tol = float(m.group(2)) / 100.0 if m else 0.02
status = m.group(3) if m else "FAIL"
with open(out_p, "w", encoding="utf-8") as fp:
    json.dump({"status": status, "rows_compared": rows, "tolerance": tol}, fp, indent=2)
    fp.write("\n")
if status != "PASS":
    sys.exit(1)
PY
    fi
fi
if (( TEX_ONLY == 0 )); then
    echo "${MODE}" > "${RESULTS_DIR}/.mode"
fi

group_enabled() {
    local g="$1"
    if [[ "${MODE}" == "smoke" && -z "${ONLY_GROUPS}" ]]; then
        case "${g}" in
            model|pool|soundness|locality|online|wan) ;;
            *) return 1 ;;
        esac
    fi
    if [[ -n "${ONLY_GROUPS}" ]]; then
        if [[ ",${ONLY_GROUPS}," != *",${g},"* ]]; then
            return 1
        fi
    fi
    if [[ -n "${SKIP_GROUPS}" ]]; then
        if [[ ",${SKIP_GROUPS}," == *",${g},"* ]]; then
            return 1
        fi
    fi
    return 0
}

SKIPPED_POINTS_FILE="${RESULTS_DIR}/csv/skipped_points.csv"
if (( TEX_ONLY == 0 )) && [[ ! -f "${SKIPPED_POINTS_FILE}" ]]; then
    echo "group,config,n,reason" > "${SKIPPED_POINTS_FILE}"
fi

record_skip() {
    local grp="$1" cfg="$2" n_val="$3" reason="$4"
    echo "${grp},${cfg},${n_val},${reason}" >> "${SKIPPED_POINTS_FILE}"
}

filter_ns() {
    local grp="$1" cfg="$2" ns_in="$3" need_plus_one="${4:-1}"
    local out=() n req
    for n in ${ns_in}; do
        if (( MAX_N > 0 && n > MAX_N )); then
            record_skip "${grp}" "${cfg}" "${n}" "max_n"
            continue
        fi
        req=$(( need_plus_one ? n + 1 : n ))
        if (( ALLOW_OVERSUBSCRIBE == 0 && req > PHYS_CORES )); then
            record_skip "${grp}" "${cfg}" "${n}" "cores"
            continue
        fi
        out+=("${n}")
    done
    echo "${out[*]:-}"
}

run_locality_split() {
    local param="$1" total_attempts="$2" out_json="$3"
    local bin="${BUILD_DIR}/tools/locality/locality_check_${param}"
    if [[ ! -x "${bin}" ]]; then
        bin="${BUILD_DIR}/locality_check_${param}"
    fi
    if (( total_attempts <= 1000000 || JOBS <= 1 )); then
        "${bin}" "${total_attempts}" --json "${out_json}" >/dev/null
        return 0
    fi
    # Split across cores on 1000-attempt key boundaries.
    local total_keys=$(( total_attempts / 1000 ))
    local workers="${JOBS}"
    if (( workers > total_keys )); then
        workers="${total_keys}"
    fi
    local tmpd="${RESULTS_DIR}/raw/locality/tmp_${param}"
    mkdir -p "${tmpd}"
    local pids=() w k0 k1 keys_w
    for (( w = 0; w < workers; w++ )); do
        k0=$(( (w * total_keys) / workers ))
        k1=$(( ((w + 1) * total_keys) / workers ))
        keys_w=$(( k1 - k0 ))
        if (( keys_w <= 0 )); then
            continue
        fi
        "${bin}" --first-key "${k0}" --keys "${keys_w}" --json "${tmpd}/part_${w}.json" >/dev/null &
        pids+=("$!")
    done
    local fail=0 pid
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            fail=1
        fi
    done
    if (( fail != 0 )); then
        echo "Error: locality_check_${param} worker failed" >&2
        exit 1
    fi
    python3 - "${out_json}" "${tmpd}"/part_*.json <<'PY'
import json
import sys

out_path = sys.argv[1]
parts = [json.load(open(p, encoding="utf-8")) for p in sys.argv[2:]]

sum_keys = [
    "attempts", "keypairs", "secret_accepts", "full_accepts",
    "post_check_failures", "ct0_failures", "hint_weight_failures",
    "disagreements", "highbits_mismatches", "slot_range_violations",
    "public_hint_mismatches", "make_hint_impl_mismatches",
    "verify_failures", "empty_at_risk_count",
]
merged = {"param_set": parts[0]["param_set"], "decompose_exhaustive_ok": all(
    bool(p.get("decompose_exhaustive_ok", True)) for p in parts
)}
for k in sum_keys:
    merged[k] = sum(int(p[k]) for p in parts)

att = float(merged["attempts"])
merged["secret_accept_rate"] = round(merged["secret_accepts"] / att, 6)
merged["full_accept_rate"] = round(merged["full_accepts"] / att, 6)
merged["empty_at_risk_fraction"] = round(merged["empty_at_risk_count"] / att, 6)

for tag in ("r_z", "r_r", "r_total"):
    hists = [p[f"hist_{tag}"] for p in parts]
    max_len = max(len(h) for h in hists)
    comb = [0] * max_len
    for h in hists:
        for i, c in enumerate(h):
            comb[i] += int(c)
    while len(comb) > 1 and comb[-1] == 0:
        comb.pop()
    total_sum = sum(i * c for i, c in enumerate(comb))
    merged[f"mean_{tag}"] = round(total_sum / att, 6)
    merged[f"max_{tag}"] = len(comb) - 1
    merged[f"hist_{tag}"] = comb

with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(merged, fp, indent=2)
    fp.write("\n")
PY
    rm -rf "${tmpd}"
}

run_determinism_check() {
    local out_json="${RESULTS_DIR}/csv/determinism.json"
    if [[ -f "${out_json}" && "${FORCE}" == "0" ]]; then
        return 0
    fi
    echo "=== Checking seeded byte/retry determinism ==="
    local ddir="${RESULTS_DIR}/raw/determinism"
    rm -rf "${ddir}"
    mkdir -p "${ddir}/run1" "${ddir}/run2"
    local pin_args=(--pin)
    if (( ALLOW_OVERSUBSCRIBE == 1 || PHYS_CORES < 4 )); then
        pin_args=(--allow-oversubscribe)
    fi
    "${REPO_ROOT}/scripts/run_local.sh" -p 44 -n 3 -r 3 -d 0 --seed "${SEED}" \
        --build-dir "${BUILD_DIR}" -o "${ddir}/run1/local.csv" -q "${pin_args[@]}" >/dev/null
    "${REPO_ROOT}/scripts/run_local.sh" -p 44 -n 3 -r 3 -d 0 --seed "${SEED}" \
        --build-dir "${BUILD_DIR}" -o "${ddir}/run2/local.csv" -q "${pin_args[@]}" >/dev/null
    python3 - "${ddir}/run1/local.csv" "${ddir}/run2/local.csv" "${out_json}" <<'PY'
import csv
import json
import sys

r1 = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
r2 = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
cols = (
    "party_id", "sig_idx", "batches", "winning_attempt",
    "r1_bytes", "r2_bytes", "r3_bytes", "total_bytes", "wire_bytes", "verified",
)
det = len(r1) == len(r2) and all(
    tuple(a[c] for c in cols) == tuple(b[c] for c in cols)
    for a, b in zip(r1, r2)
)
with open(sys.argv[3], "w", encoding="utf-8") as fp:
    json.dump({"deterministic": det, "rows_compared": len(r1), "seed": 20261129}, fp, indent=2)
    fp.write("\n")
print(f"  seeded determinism: {'PASS (exact)' if det else 'VARIED (fallback to class R)'}")
PY
}

if (( TEX_ONLY == 0 )); then
    echo "=== Step 1: Environment report (mode=${MODE}, physical_cores=${PHYS_CORES}) ==="
    "${REPO_ROOT}/repro/env_report.sh" --out "${RESULTS_DIR}/env.txt" --build-dir "${BUILD_DIR}"

    echo "=== Step 2: Building Sieve (Release) and running CTest ==="
    VALGRIND_OK=0
    VALGRIND_REASON=""
    if ! command -v valgrind >/dev/null 2>&1; then
        VALGRIND_REASON="valgrind not installed"
    elif ! printf '#include <valgrind/memcheck.h>\n' | "${CC:-cc}" -E -x c - >/dev/null 2>&1; then
        VALGRIND_REASON="valgrind/memcheck.h not installed"
    else
        VALGRIND_OK=1
    fi
    CT_FLAG="OFF"
    if (( VALGRIND_OK == 1 )); then
        CT_FLAG="ON"
    fi
    cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DSIEVE_BENCH_SWITCHES=ON -DSIEVE_CT_TEST="${CT_FLAG}"
    cmake --build "${BUILD_DIR}" -j "${JOBS}"
    if [[ "${MODE}" == "smoke" ]]; then
        ctest --test-dir "${BUILD_DIR}" -E "prep|keygen|run_local|test_sustained|test_ct" --output-on-failure -j "${JOBS}"
    else
        ctest --test-dir "${BUILD_DIR}" -E "^test_ct_(44|65|87)$" --output-on-failure
    fi
    if [[ -f "${BUILD_DIR}/Testing/Temporary/LastTest.log" ]]; then
        python3 - "${BUILD_DIR}/Testing/Temporary/LastTest.log" "${RESULTS_DIR}/ctest.log" "${REPO_ROOT}" "${BUILD_DIR}" <<'PY'
import os, re, sys, tempfile
src, dst, root, bd = sys.argv[1:5]
txt = open(src, errors="replace").read().replace(root, ".").replace(bd, "build")
td = re.escape(tempfile.gettempdir().rstrip(os.sep) + os.sep)
txt = re.sub(td + r"[^\s\"']+", "<tmp>", txt)
open(dst, "w", encoding="utf-8").write(txt)
PY
    fi
    if (( VALGRIND_OK == 1 )); then
        echo "=== Running Valgrind constant-time test (test_ct) ==="
        ctest --test-dir "${BUILD_DIR}" -R "^test_ct_(44|65|87)$" --output-on-failure
        if [[ -f "${BUILD_DIR}/Testing/Temporary/LastTest.log" ]]; then
            python3 - "${BUILD_DIR}/Testing/Temporary/LastTest.log" "${RESULTS_DIR}/ctest.log" "${REPO_ROOT}" "${BUILD_DIR}" <<'PY'
import os, re, sys, tempfile
src, dst, root, bd = sys.argv[1:5]
txt = open(src, errors="replace").read().replace(root, ".").replace(bd, "build")
td = re.escape(tempfile.gettempdir().rstrip(os.sep) + os.sep)
txt = re.sub(td + r"[^\s\"']+", "<tmp>", txt)
with open(dst, "a", encoding="utf-8") as fp:
    fp.write("\n" + txt)
PY
        fi
    else
        echo "  SKIP: test_ct (${VALGRIND_REASON})"
        record_skip "ctest" "test_ct" "0" "${VALGRIND_REASON}"
    fi
    # Update binary hashes in env.txt after build.
    "${REPO_ROOT}/repro/env_report.sh" --out "${RESULTS_DIR}/env.txt" --build-dir "${BUILD_DIR}"

    # Step 3: Fetch and build external baselines if needed.
    if group_enabled baselines || { group_enabled wan && [[ "${MODE}" != "smoke" ]] && [[ ",${SKIP_GROUPS}," != *",baselines,"* ]]; }; then
        if [[ "${MODE}" != "smoke" ]]; then
            echo "=== Step 3: Preparing external baselines (Beskar, Mithril) ==="
            "${REPO_ROOT}/baselines/fetch.sh"
        fi
    fi

    # Group: model + loc
    if group_enabled model; then
        echo "=== Group [model]: Analytical cost model, measured byte check, and line counts ==="
        if [[ ! -f "${RESULTS_DIR}/csv/cost_model.json" || "${FORCE}" == "1" ]]; then
            python3 "${REPO_ROOT}/analysis/cost_model.py" --json-only > "${RESULTS_DIR}/csv/cost_model.json"
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/cost_model_measured_check.json" || "${FORCE}" == "1" ]]; then
            CM_CHK_OUT="$(python3 "${REPO_ROOT}/analysis/cost_model.py" --check "${REPO_ROOT}/analysis/measured/"local_r2_mldsa*.csv)"
            echo "  cost_model --check: $(echo "${CM_CHK_OUT}" | tail -n 1)"
            python3 - "${RESULTS_DIR}/csv/cost_model_measured_check.json" "${CM_CHK_OUT}" <<'PY'
import json, re, sys
out_p, txt = sys.argv[1], sys.argv[2]
m = re.search(r"(\d+)\s+rows compared,\s+tolerance\s+([\d.]+)%:\s+(PASS|FAIL)", txt)
rows = int(m.group(1)) if m else 0
tol = float(m.group(2)) / 100.0 if m else 0.02
status = m.group(3) if m else "FAIL"
with open(out_p, "w", encoding="utf-8") as fp:
    json.dump({"status": status, "rows_compared": rows, "tolerance": tol}, fp, indent=2)
    fp.write("\n")
if status != "PASS":
    sys.exit(1)
PY
        fi
        python3 "${REPO_ROOT}/repro/loc.py" --json "${RESULTS_DIR}/csv/loc.json"
    fi

    # Group: pool
    if group_enabled pool; then
        echo "=== Group [pool]: Certified pool-size bounds ==="
        if [[ ! -f "${RESULTS_DIR}/csv/pool_bound.json" || "${FORCE}" == "1" ]]; then
            POOL_ARGS=(--json "${RESULTS_DIR}/csv/pool_bound.json")
            if [[ -f "${REPO_ROOT}/repro/expected/pool_bound.json" ]]; then
                POOL_ARGS+=(--check "${REPO_ROOT}/repro/expected/pool_bound.json")
            fi
            python3 "${REPO_ROOT}/analysis/pool_bound.py" "${POOL_ARGS[@]}" >/dev/null
        fi
    fi

    # Group: soundness (prep_soundness + uf_bounds)
    if group_enabled soundness; then
        echo "=== Group [soundness]: Preprocessing, keygen/import, and UF bounds ==="
        if [[ ! -f "${RESULTS_DIR}/csv/prep_soundness.json" || "${FORCE}" == "1" ]]; then
            PREP_SND_ARGS=(--json "${RESULTS_DIR}/csv/prep_soundness.json")
            if [[ -f "${REPO_ROOT}/repro/expected/prep_soundness.json" ]]; then
                PREP_SND_ARGS+=(--check "${REPO_ROOT}/repro/expected/prep_soundness.json")
            fi
            python3 "${REPO_ROOT}/analysis/prep_soundness.py" "${PREP_SND_ARGS[@]}" >/dev/null
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/uf_bounds.json" || "${FORCE}" == "1" ]]; then
            UF_ARGS=(--json "${RESULTS_DIR}/csv/uf_bounds.json")
            if [[ -f "${REPO_ROOT}/repro/expected/uf_bounds.json" ]]; then
                UF_ARGS+=(--check "${REPO_ROOT}/repro/expected/uf_bounds.json")
            fi
            python3 "${REPO_ROOT}/analysis/uf_bounds.py" "${UF_ARGS[@]}" >/dev/null
        fi
    fi

    # Group: locality
    if group_enabled locality; then
        echo "=== Group [locality]: Empirical rejection-locality validator ==="
        mkdir -p "${RESULTS_DIR}/raw/locality"
        if [[ "${MODE}" == "smoke" ]]; then
            if [[ ! -f "${RESULTS_DIR}/csv/locality_44.json" || "${FORCE}" == "1" ]]; then
                run_locality_split 44 200000 "${RESULTS_DIR}/csv/locality_44.json"
            fi
            python3 - "${RESULTS_DIR}/csv/locality_44.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"  locality ML-DSA-44: attempts={d['attempts']} disagreements={d['disagreements']} mean={d['mean_r_total']:.4f}")
PY
        else
            LOC_ATT=1000000
            if [[ "${MODE}" == "full" ]]; then
                LOC_ATT=100000000
            fi
            for p in 44 65 87; do
                if [[ ! -f "${RESULTS_DIR}/csv/locality_${p}.json" || "${FORCE}" == "1" ]]; then
                    run_locality_split "${p}" "${LOC_ATT}" "${RESULTS_DIR}/csv/locality_${p}.json"
                fi
            done
        fi
    fi

    # Group: kernels
    if group_enabled kernels; then
        echo "=== Group [kernels]: SIMD share-kernel and local online cycle benchmarks ==="
        KSAMPLES=11
        SIGN_CNT=201
        if [[ "${MODE}" == "full" ]]; then
            KSAMPLES=51
            SIGN_CNT=2001
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/kernels_x86.csv" || "${FORCE}" == "1" ]]; then
            SIEVE_BENCH_SAMPLES="${KSAMPLES}" SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/kernels_x86.csv" \
                "${BUILD_DIR}/bench_kernels" >/dev/null
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/bench_online.csv" || "${FORCE}" == "1" ]]; then
            rm -f "${RESULTS_DIR}/csv/bench_online.csv"
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_online.csv" \
                    "${BUILD_DIR}/bench_online_${p}" seq >/dev/null
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_online.csv" \
                    "${BUILD_DIR}/bench_online_${p}" ntt >/dev/null
            done
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/bench_sign.csv" || "${FORCE}" == "1" ]]; then
            rm -f "${RESULTS_DIR}/csv/bench_sign.csv"
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_sign.csv" \
                    "${BUILD_DIR}/bench_sign_${p}" "${SIGN_CNT}" >/dev/null
            done
        fi
    fi

    HARNESS_FLAGS=(--pin)
    if (( ALLOW_OVERSUBSCRIBE == 1 )); then
        HARNESS_FLAGS+=(--allow-oversubscribe)
    fi

    # Group: online (local delay sweeps)
    if group_enabled online; then
        run_determinism_check
        echo "=== Group [online]: Localhost TCP delay sweeps ==="
        mkdir -p "${RESULTS_DIR}/raw/online"
        if [[ "${MODE}" == "smoke" ]]; then
            NS_SMOKE="$(filter_ns online smoke_44 "3")"
            if [[ -n "${NS_SMOKE}" ]]; then
                "${REPO_ROOT}/scripts/run_local.sh" -p 44 -n 3 -r 5 -d 50 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" -o "${RESULTS_DIR}/raw/online/smoke_local_44.csv" \
                    "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" -p 44 -n "3" -d "0" \
                    --skip-prep --keygen-repeats 1 --sign-repeats 5 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/online/alltoall" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_alltoall" "${HARNESS_FLAGS[@]}" -q
                cp "${RESULTS_DIR}/raw/online/alltoall/mldsa44.csv" "${RESULTS_DIR}/csv/sieve_alltoall_mldsa44.csv"
            fi
        elif [[ "${MODE}" == "quick" ]]; then
            NS_BM="$(filter_ns online sieve_matched "3 5 7")"
            if [[ -n "${NS_BM}" && ( ! -f "${RESULTS_DIR}/csv/sieve_beskar_matched_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" -p 44 -n "${NS_BM}" -d "0 50" \
                    -K 8 -B 8 --leader-only-r3 --skip-prep --keygen-repeats 1 --sign-repeats 5 \
                    --seed "${SEED}" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/online/matched" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_matched" "${HARNESS_FLAGS[@]}"
                cp "${RESULTS_DIR}/raw/online/matched/mldsa44.csv" "${RESULTS_DIR}/csv/sieve_beskar_matched_mldsa44.csv"
            fi
            NS_A2A="$(filter_ns online sieve_alltoall "3 7")"
            if [[ -n "${NS_A2A}" && ( ! -f "${RESULTS_DIR}/csv/sieve_alltoall_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" -p "44 65 87" -n "${NS_A2A}" -d "0 50" \
                    --skip-prep --keygen-repeats 1 --sign-repeats 5 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/online/alltoall" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_alltoall" "${HARNESS_FLAGS[@]}"
                if [[ " ${NS_A2A} " == *" 3 "* ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" -p "44 65 87" -n "3" -d "25 100" \
                        --skip-prep --keygen-repeats 1 --sign-repeats 5 --append --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/online/alltoall" \
                        --raw-dir "${RESULTS_DIR}/raw/online/logs_alltoall" "${HARNESS_FLAGS[@]}"
                fi
                for p in 44 65 87; do
                    cp "${RESULTS_DIR}/raw/online/alltoall/mldsa${p}.csv" "${RESULTS_DIR}/csv/sieve_alltoall_mldsa${p}.csv"
                done
            fi
            NS_Q2="$(filter_ns online quorus2_local "3")"
            if [[ -n "${NS_Q2}" && ( ! -f "${RESULTS_DIR}/csv/quorus2_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --protocol quorus2 -p "44 65 87" -n "${NS_Q2}" -d "0 25 50 100" \
                    --sign-repeats 5 --seed "${SEED}" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/online/quorus2" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_quorus2" "${HARNESS_FLAGS[@]}"
                for p in 44 65 87; do
                    cp "${RESULTS_DIR}/raw/online/quorus2/quorus2_mldsa${p}.csv" "${RESULTS_DIR}/csv/quorus2_mldsa${p}.csv"
                done
            fi
        else
            # Full mode
            NS_BM="$(filter_ns online sieve_matched "3 5 7")"
            if [[ -n "${NS_BM}" && ( ! -f "${RESULTS_DIR}/csv/sieve_beskar_matched_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" -p 44 -n "${NS_BM}" -d "0 25 50 100" \
                    -K 8 -B 8 --leader-only-r3 --keygen-repeats 1 --prep-repeats 3 --sign-repeats 10 \
                    --seed "${SEED}" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/online/matched" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_matched" "${HARNESS_FLAGS[@]}"
                cp "${RESULTS_DIR}/raw/online/matched/mldsa44.csv" "${RESULTS_DIR}/csv/sieve_beskar_matched_mldsa44.csv"
            fi
            NS_A2A="$(filter_ns online sieve_alltoall "3 7 15")"
            if [[ -n "${NS_A2A}" && ( ! -f "${RESULTS_DIR}/csv/sieve_alltoall_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" -p "44 65 87" -n "${NS_A2A}" -d "0 50" \
                    --keygen-repeats 3 --prep-repeats 3 --sign-repeats 10 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/online/alltoall" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_alltoall" "${HARNESS_FLAGS[@]}"
                if [[ " ${NS_A2A} " == *" 3 "* ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" -p "44 65 87" -n "3" -d "25 100" \
                        --keygen-repeats 3 --prep-repeats 3 --sign-repeats 10 --append --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/online/alltoall" \
                        --raw-dir "${RESULTS_DIR}/raw/online/logs_alltoall" "${HARNESS_FLAGS[@]}"
                fi
                for p in 44 65 87; do
                    cp "${RESULTS_DIR}/raw/online/alltoall/mldsa${p}.csv" "${RESULTS_DIR}/csv/sieve_alltoall_mldsa${p}.csv"
                done
            fi
            NS_Q2="$(filter_ns online quorus2_local "3 7 15")"
            if [[ -n "${NS_Q2}" && ( ! -f "${RESULTS_DIR}/csv/quorus2_mldsa44.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --protocol quorus2 -p "44 65 87" -n "${NS_Q2}" -d "0 25 50 100" \
                    --sign-repeats 10 --seed "${SEED}" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/online/quorus2" \
                    --raw-dir "${RESULTS_DIR}/raw/online/logs_quorus2" "${HARNESS_FLAGS[@]}"
                for p in 44 65 87; do
                    cp "${RESULTS_DIR}/raw/online/quorus2/quorus2_mldsa${p}.csv" "${RESULTS_DIR}/csv/quorus2_mldsa${p}.csv"
                done
            fi
        fi
    fi

    # Group: baselines (local delay sweeps)
    if group_enabled baselines && [[ "${MODE}" != "smoke" ]]; then
        echo "=== Group [baselines]: Beskar and Mithril local delay sweeps ==="
        mkdir -p "${RESULTS_DIR}/raw/baselines"
        if [[ ! -f "${RESULTS_DIR}/csv/beskar_summary.csv" || "${FORCE}" == "1" ]]; then
            if [[ "${MODE}" == "quick" ]]; then
                NS_BK="$(filter_ns baselines beskar_local "3 7")"
                if [[ -n "${NS_BK}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --only beskar \
                        --beskar-ns "${NS_BK}" --delays "0 25 50 100" --beskar-repeats 5 \
                        --out-dir "${RESULTS_DIR}/raw/baselines" "${HARNESS_FLAGS[@]}"
                    cp "${RESULTS_DIR}/raw/baselines/beskar_summary.csv" "${RESULTS_DIR}/csv/beskar_summary.csv"
                fi
                NS_MI="$(filter_ns baselines mithril_local "3")"
                if [[ -n "${NS_MI}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --only mithril \
                        --mithril-params "44" --mithril-pairs "3,3" --delays "0 25 50 100" --mithril-repeats 5 \
                        --out-dir "${RESULTS_DIR}/raw/baselines" "${HARNESS_FLAGS[@]}"
                    cp "${RESULTS_DIR}/raw/baselines/mithril_summary.csv" "${RESULTS_DIR}/csv/mithril_summary.csv"
                fi
            else
                NS_BK="$(filter_ns baselines beskar_local "3 5 7")"
                if [[ -n "${NS_BK}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --only beskar \
                        --beskar-ns "${NS_BK}" --out-dir "${RESULTS_DIR}/raw/baselines" "${HARNESS_FLAGS[@]}"
                    cp "${RESULTS_DIR}/raw/baselines/beskar_summary.csv" "${RESULTS_DIR}/csv/beskar_summary.csv"
                fi
                # Filter Mithril pairs by active n.
                MI_PAIRS=()
                for pair in 3,2 3,3 5,3 5,5 6,3 6,4 6,5 6,6; do
                    act_n="${pair#*,}"
                    chk="$(filter_ns baselines "mithril_${pair}" "${act_n}")"
                    if [[ -n "${chk}" ]]; then
                        MI_PAIRS+=("${pair}")
                    fi
                done
                if (( ${#MI_PAIRS[@]} > 0 )); then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --only mithril \
                        --mithril-pairs "${MI_PAIRS[*]}" --out-dir "${RESULTS_DIR}/raw/baselines" "${HARNESS_FLAGS[@]}"
                    cp "${RESULTS_DIR}/raw/baselines/mithril_summary.csv" "${RESULTS_DIR}/csv/mithril_summary.csv"
                fi
            fi
        fi
    fi

    # Group: prep
    if group_enabled prep; then
        echo "=== Group [prep]: Distributed Mode V preprocessing ==="
        mkdir -p "${RESULTS_DIR}/raw/prep"
        if [[ ! -f "${RESULTS_DIR}/csv/bench_prep.csv" || "${FORCE}" == "1" ]]; then
            rm -f "${RESULTS_DIR}/csv/bench_prep.csv"
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_prep.csv" \
                    "${BUILD_DIR}/bench_prep_${p}" 3 3 >/dev/null
            done
        fi
        if [[ ! -f "${RESULTS_DIR}/csv/sieve_pipeline_mldsa44.csv" || "${FORCE}" == "1" ]]; then
            if [[ "${MODE}" == "quick" ]]; then
                NS_PR="$(filter_ns prep pipeline "3")"
                if [[ -n "${NS_PR}" ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" --pipeline -p "44 65 87" -n "${NS_PR}" -d "0" \
                        --keygen-repeats 1 --sign-repeats 1 --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/prep" \
                        --raw-dir "${RESULTS_DIR}/raw/prep/logs" "${HARNESS_FLAGS[@]}"
                    for p in 44 65 87; do
                        cp "${RESULTS_DIR}/raw/prep/mldsa${p}.csv" "${RESULTS_DIR}/csv/sieve_pipeline_mldsa${p}.csv"
                    done
                fi
            else
                NS_PR="$(filter_ns prep pipeline "3 7 15")"
                if [[ -n "${NS_PR}" ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" --pipeline -p "44 65 87" -n "${NS_PR}" -d "0 50" \
                        --keygen-repeats 1 --sign-repeats 3 --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/prep" \
                        --raw-dir "${RESULTS_DIR}/raw/prep/logs" "${HARNESS_FLAGS[@]}"
                    for p in 44 65 87; do
                        cp "${RESULTS_DIR}/raw/prep/mldsa${p}.csv" "${RESULTS_DIR}/csv/sieve_pipeline_mldsa${p}.csv"
                    done
                fi
            fi
        fi
    fi

    # Group: keygen
    if group_enabled keygen; then
        echo "=== Group [keygen]: Distributed key generation and exact key import ==="
        if [[ ! -f "${RESULTS_DIR}/csv/bench_keygen.csv" || "${FORCE}" == "1" ]]; then
            rm -f "${RESULTS_DIR}/csv/bench_keygen.csv"
            KG_MAX_N=3
            KG_ITERS=7
            if [[ "${MODE}" == "full" ]]; then
                KG_MAX_N=15
                KG_ITERS=21
            fi
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_keygen.csv" \
                    "${BUILD_DIR}/bench_keygen_${p}" "${KG_MAX_N}" "${KG_ITERS}" >/dev/null
            done
        fi
    fi

    # Group: robust
    if group_enabled robust; then
        echo "=== Group [robust]: Fault-tolerant online modes A3 and B5 ==="
        mkdir -p "${RESULTS_DIR}/raw/robust"
        if [[ ! -f "${RESULTS_DIR}/csv/bench_online_robust.csv" || "${FORCE}" == "1" ]]; then
            rm -f "${RESULTS_DIR}/csv/bench_online_robust.csv"
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/bench_online_robust.csv" \
                    "${BUILD_DIR}/bench_online_${p}" robust >/dev/null
            done
        fi
        if [[ "${MODE}" == "quick" ]]; then
            NS_A3="$(filter_ns robust wan_a3 "5")"
            if [[ -n "${NS_A3}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --online a3 -p "44" -n "${NS_A3}" \
                    --bandwidths "1000" --sign-repeats 5 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/robust" \
                    --raw-dir "${RESULTS_DIR}/raw/robust/logs_a3" "${HARNESS_FLAGS[@]}"
            fi
            NS_B5="$(filter_ns robust wan_b5 "4 7")"
            if [[ -n "${NS_B5}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --online b5 -p "44" -n "${NS_B5}" \
                    --bandwidths "1000" --sign-repeats 5 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/robust" \
                    --raw-dir "${RESULTS_DIR}/raw/robust/logs_b5" "${HARNESS_FLAGS[@]}"
            fi
        elif [[ "${MODE}" == "full" ]]; then
            NS_A3="$(filter_ns robust wan_a3 "5 13 31")"
            if [[ -n "${NS_A3}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --online a3 -p "44 65 87" -n "${NS_A3}" \
                    --bandwidths "1000" --sign-repeats 30 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/robust" \
                    --raw-dir "${RESULTS_DIR}/raw/robust/logs_a3" "${HARNESS_FLAGS[@]}"
            fi
            NS_B5="$(filter_ns robust wan_b5 "4 7 31")"
            if [[ -n "${NS_B5}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --online b5 -p "44 65 87" -n "${NS_B5}" \
                    --bandwidths "1000" --sign-repeats 30 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/robust" \
                    --raw-dir "${RESULTS_DIR}/raw/robust/logs_b5" "${HARNESS_FLAGS[@]}"
            fi
        fi
    fi

    # Group: fault (robust A3/B5 fault injection)
    if group_enabled fault; then
        echo "=== Group [fault]: Robust A3/B5 fault-injection emulated-WAN sweep ==="
        local_fault_dir="${RESULTS_DIR}/raw/wan_fault"
        local_fpool_dir="${RESULTS_DIR}/raw/fault_pools"
        rm -rf "${local_fault_dir}" "${local_fpool_dir}"
        mkdir -p "${local_fault_dir}" "${local_fpool_dir}"
        NS_FA3="$(filter_ns fault a3_silent "5")"
        if [[ -n "${NS_FA3}" ]]; then
            C="${REPO_ROOT}" BD="${BUILD_DIR}" OUT="${local_fault_dir}" POOLROOT="${local_fpool_dir}" \
                BW_MODEL="${BW_MODEL}" ALLOW_OVERSUBSCRIBE="${ALLOW_OVERSUBSCRIBE}" \
                bash -c 'source "$1"; make_pool 65 5 1 1 "$POOLROOT/p65_a3_n5" && fault_point f_65_a3_n5_silent_1 65 a3 5 "$POOLROOT/p65_a3_n5" 3 silent_1' \
                smoke_fault "${REPO_ROOT}/repro/final_common.sh"
        fi
        NS_FB5="$(filter_ns fault b5_corrupt "4")"
        if [[ -n "${NS_FB5}" ]]; then
            C="${REPO_ROOT}" BD="${BUILD_DIR}" OUT="${local_fault_dir}" POOLROOT="${local_fpool_dir}" \
                BW_MODEL="${BW_MODEL}" ALLOW_OVERSUBSCRIBE="${ALLOW_OVERSUBSCRIBE}" \
                bash -c 'source "$1"; make_pool 65 4 1 1 "$POOLROOT/p65_b5_n4" && fault_point f_65_b5_n4_corrupt_1 65 b5 4 "$POOLROOT/p65_b5_n4" 3 corrupt_1' \
                smoke_fault "${REPO_ROOT}/repro/final_common.sh"
        fi
        rm -rf "${local_fpool_dir}"
        if [[ -f "${local_fault_dir}/manifest.tsv" ]]; then
            python3 "${REPO_ROOT}/repro/aggregate_fault.py" "${RESULTS_DIR}/csv/wan_fault_sign.csv" "${local_fault_dir}"
        fi
    fi

    # Group: wan
    if group_enabled wan; then
        echo "=== Group [wan]: Seven-region paired emulated-WAN sweeps ==="
        mkdir -p "${RESULTS_DIR}/raw/wan"
        if [[ "${MODE}" == "smoke" ]]; then
            NS_W="$(filter_ns wan sieve_wan "3")"
            if [[ -n "${NS_W}" ]]; then
                local_paired_dir="${RESULTS_DIR}/raw/wan_paired"
                local_pool_dir="${RESULTS_DIR}/raw/wan_pools"
                rm -rf "${local_paired_dir}" "${local_pool_dir}"
                mkdir -p "${local_paired_dir}" "${local_pool_dir}"
                C="${REPO_ROOT}" BD="${BUILD_DIR}" OUT="${local_paired_dir}" POOLROOT="${local_pool_dir}" \
                    BW_MODEL="${BW_MODEL}" ALLOW_OVERSUBSCRIBE="${ALLOW_OVERSUBSCRIBE}" \
                    bash -c 'source "$1"; paired_point p 44 3 1000 "2 2 1"' smoke_wan "${REPO_ROOT}/repro/final_common.sh"
                rm -rf "${local_pool_dir}"
                python3 "${REPO_ROOT}/repro/aggregate_paired.py" "${RESULTS_DIR}/csv" "${local_paired_dir}"
            fi
        elif [[ "${MODE}" == "quick" ]]; then
            NS_SW="$(filter_ns wan sieve_wan "3 5 7")"
            if [[ -n "${NS_SW}" && ( ! -f "${RESULTS_DIR}/csv/wan_emulated_sieve.csv" || "${FORCE}" == "1" ) ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "44 65" -n "${NS_SW}" --bandwidths "1000" \
                    --skip-prep --keygen-repeats 1 --sign-repeats 10 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve" "${HARNESS_FLAGS[@]}"
            fi
            NS_SL="$(filter_ns wan sieve_leader_wan "3 7")"
            if [[ -n "${NS_SL}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --leader-only-r3 -p "44" -n "${NS_SL}" \
                    --bandwidths "1000" --skip-prep --keygen-repeats 1 --sign-repeats 10 --seed "${SEED}" \
                    --out-prefix "wan_leader_mldsa" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_leader" "${HARNESS_FLAGS[@]}"
            fi
            NS_Q2W="$(filter_ns wan quorus2_wan "3 7")"
            if [[ -n "${NS_Q2W}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "44 65" -n "${NS_Q2W}" \
                    --bandwidths "1000" --sign-repeats 10 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2" "${HARNESS_FLAGS[@]}"
            fi
            if [[ ",${SKIP_GROUPS}," != *",baselines,"* ]]; then
                NS_BKW="$(filter_ns wan beskar_wan "3 7")"
                if [[ -n "${NS_BKW}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --wan --only beskar \
                        --beskar-ns "${NS_BKW}" --bandwidths "1000" --beskar-repeats 10 \
                        --out-dir "${RESULTS_DIR}/raw/wan" "${HARNESS_FLAGS[@]}"
                fi
                NS_MIW="$(filter_ns wan mithril_wan "3")"
                if [[ -n "${NS_MIW}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --wan --only mithril \
                        --mithril-params "44" --mithril-pairs "3,3" --bandwidths "1000" --mithril-repeats 10 \
                        --out-dir "${RESULTS_DIR}/raw/wan" "${HARNESS_FLAGS[@]}"
                fi
            fi
        else
            # Full WAN sweep
            NS_SW_SMALL="$(filter_ns wan sieve_wan_small "3 5 7 15 31 63")"
            NS_SW_127="$(filter_ns wan sieve_wan_127 "127")"
            if [[ -n "${NS_SW_SMALL}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "44 65 87" -n "${NS_SW_SMALL}" \
                    --bandwidths "1000" --skip-prep --keygen-repeats 1 --sign-repeats 30 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve" "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "65" -n "${NS_SW_SMALL}" \
                    --bandwidths "100" --skip-prep --keygen-repeats 1 --sign-repeats 30 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve" "${HARNESS_FLAGS[@]}"
                if [[ " ${NS_SW_SMALL} " == *" 7 "* ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "65" -n "7" \
                        --bandwidths "1000" --jitter-frac 0.05 --skip-prep --keygen-repeats 1 \
                        --sign-repeats 30 --append --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                        --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve" "${HARNESS_FLAGS[@]}"
                fi
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "44 65 87" -n "${NS_SW_SMALL}" \
                    --bandwidths "1000" --sign-repeats 30 --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2" "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "65" -n "${NS_SW_SMALL}" \
                    --bandwidths "100" --sign-repeats 30 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2" "${HARNESS_FLAGS[@]}"
                if [[ " ${NS_SW_SMALL} " == *" 7 "* ]]; then
                    "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "65" -n "7" \
                        --bandwidths "1000" --jitter-frac 0.05 --sign-repeats 30 --append --seed "${SEED}" \
                        --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                        --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2" "${HARNESS_FLAGS[@]}"
                fi
            fi
            if [[ -n "${NS_SW_127}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "44 65 87" -n "127" \
                    --bandwidths "1000" --skip-prep --keygen-repeats 1 --sign-repeats 20 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve127" "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" --wan -p "65" -n "127" \
                    --bandwidths "100" --skip-prep --keygen-repeats 1 --sign-repeats 20 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_sieve127" "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "44 65 87" -n "127" \
                    --bandwidths "1000" --sign-repeats 20 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2_127" "${HARNESS_FLAGS[@]}"
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --protocol quorus2 -p "65" -n "127" \
                    --bandwidths "100" --sign-repeats 20 --append --seed "${SEED}" \
                    --build-dir "${BUILD_DIR}" --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_q2_127" "${HARNESS_FLAGS[@]}"
            fi
            NS_SL_SMALL="$(filter_ns wan sieve_leader_small "3 7 31 63")"
            if [[ -n "${NS_SL_SMALL}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --leader-only-r3 -p "44 65" -n "${NS_SL_SMALL}" \
                    --bandwidths "1000" --skip-prep --keygen-repeats 1 --sign-repeats 30 --seed "${SEED}" \
                    --out-prefix "wan_leader_mldsa" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_leader" "${HARNESS_FLAGS[@]}"
            fi
            if [[ -n "${NS_SW_127}" ]]; then
                "${REPO_ROOT}/scripts/run_eval.sh" --wan --leader-only-r3 -p "44 65" -n "127" \
                    --bandwidths "1000" --skip-prep --keygen-repeats 1 --sign-repeats 20 --append --seed "${SEED}" \
                    --out-prefix "wan_leader_mldsa" --build-dir "${BUILD_DIR}" \
                    --results-dir "${RESULTS_DIR}/raw/wan" \
                    --raw-dir "${RESULTS_DIR}/raw/wan/logs_leader127" "${HARNESS_FLAGS[@]}"
            fi
            if [[ ",${SKIP_GROUPS}," != *",baselines,"* ]]; then
                NS_BK_31="$(filter_ns wan beskar_wan_31 "3 5 7 15 31")"
                NS_BK_HI="$(filter_ns wan beskar_wan_hi "63 127")"
                if [[ -n "${NS_BK_31}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --wan --only beskar \
                        --beskar-ns "${NS_BK_31}" --bandwidths "1000" --beskar-repeats 30 \
                        --out-dir "${RESULTS_DIR}/raw/wan/bk_lo" "${HARNESS_FLAGS[@]}"
                fi
                if [[ -n "${NS_BK_HI}" ]]; then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --wan --only beskar \
                        --beskar-ns "${NS_BK_HI}" --bandwidths "1000" --beskar-repeats 10 \
                        --out-dir "${RESULTS_DIR}/raw/wan/bk_hi" "${HARNESS_FLAGS[@]}"
                fi
                MI_WAN_PAIRS=()
                for pair in 3,2 3,3 5,3 5,5 6,4 6,6; do
                    act_n="${pair#*,}"
                    chk="$(filter_ns wan "mithril_wan_${pair}" "${act_n}")"
                    if [[ -n "${chk}" ]]; then
                        MI_WAN_PAIRS+=("${pair}")
                    fi
                done
                if (( ${#MI_WAN_PAIRS[@]} > 0 )); then
                    "${REPO_ROOT}/baselines/run_baselines.sh" --wan --only mithril \
                        --mithril-pairs "${MI_WAN_PAIRS[*]}" --bandwidths "1000" --mithril-repeats 30 \
                        --mithril-heavy-repeats 30 --out-dir "${RESULTS_DIR}/raw/wan" "${HARNESS_FLAGS[@]}"
                fi
            fi
        fi
    fi

    # Merge any WAN outputs produced by robust or wan groups.
    if [[ -d "${RESULTS_DIR}/raw/wan" || -d "${RESULTS_DIR}/raw/robust" ]]; then
        python3 "${REPO_ROOT}/repro/merge_wan.py" \
            --raw-wan-dir "${RESULTS_DIR}/raw/wan" \
            --raw-robust-dir "${RESULTS_DIR}/raw/robust" \
            --out-dir "${RESULTS_DIR}/csv"
    fi

    # Group: neon (optional: native AArch64 timing, or QEMU correctness on x86-64)
    if group_enabled neon; then
        HOST_ARCH="$(uname -m)"
        if [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
            echo "=== Group [neon]: Native AArch64 NEON benchmarks ==="
            SIEVE_BENCH_SAMPLES=51 SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/kernels_neon.csv" \
                "${BUILD_DIR}/bench_kernels" >/dev/null
            rm -f "${RESULTS_DIR}/csv/neon_e2e.csv"
            for p in 44 65 87; do
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/neon_e2e.csv" "${BUILD_DIR}/bench_sign_${p}" 2001 >/dev/null
                SIEVE_BENCH_CSV="${RESULTS_DIR}/csv/neon_e2e.csv" "${BUILD_DIR}/bench_prep_${p}" 3 3 >/dev/null
            done
        elif command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 && command -v qemu-aarch64-static >/dev/null 2>&1; then
            if [[ "${MODE}" == "quick" ]]; then
                echo "=== Group [neon]: AArch64 cross-build + QEMU correctness check ==="
                cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}-aarch64" \
                    -DCMAKE_TOOLCHAIN_FILE="${REPO_ROOT}/cmake/aarch64-linux-gnu.cmake" \
                    -DCMAKE_BUILD_TYPE=Release -DSIEVE_BENCH_SWITCHES=ON
                cmake --build "${BUILD_DIR}-aarch64" -j "${JOBS}"
                ctest --test-dir "${BUILD_DIR}-aarch64" --output-on-failure -j "${JOBS}"
            fi
        else
            record_skip "neon" "aarch64" "0" "not_aarch64_host"
        fi
    fi
fi

echo "=== Generating LaTeX tables, pgfplots figures, and numbers.tex ==="
python3 "${REPO_ROOT}/repro/gen_tables.py" \
    --manifest "${REPO_ROOT}/repro/manifest.json" \
    --results-dir "${RESULTS_DIR}" \
    --quoted "${REPO_ROOT}/repro/quoted.csv" \
    --mode "${MODE}"

echo "=== Checking reproduced values against expected reference data ==="
python3 "${REPO_ROOT}/repro/check_results.py" \
    --manifest "${REPO_ROOT}/repro/manifest.json" \
    --expected-dir "${REPO_ROOT}/repro/expected" \
    --results-dir "${RESULTS_DIR}" \
    --mode "${MODE}" --strict

if (( TEX_ONLY == 1 )) && { [[ -f "${RESULTS_DIR}/csv/wan_paired_sign.csv" ]] || [[ -f "${RESULTS_DIR}/csv/wan_final_sign.csv" ]] || [[ -f "${RESULTS_DIR}/csv/wan_fault_sign.csv" ]]; }; then
    python3 "${REPO_ROOT}/repro/gen_tables.py" \
        --manifest "${REPO_ROOT}/repro/manifest.json" \
        --results-dir "${RESULTS_DIR}" \
        --quoted "${REPO_ROOT}/repro/quoted.csv" \
        --mode "${MODE}" --final >/dev/null
fi

cp "${REPO_ROOT}/repro/repro.tex.in" "${RESULTS_DIR}/repro.tex"
REL_RESULTS="${RESULTS_DIR#"${REPO_ROOT}/"}"
if command -v latexmk >/dev/null 2>&1; then
    echo "=== Compiling standalone reproduction report ${REL_RESULTS}/repro.pdf ==="
    if (cd "${RESULTS_DIR}" && latexmk -pdf -synctex=1 -interaction=nonstopmode repro.tex >/dev/null 2>&1); then
        echo "  Produced ${REL_RESULTS}/repro.pdf"
    else
        echo "  Warning: latexmk returned non-zero; check ${REL_RESULTS}/repro.log" >&2
        if [[ -f "${RESULTS_DIR}/repro.pdf" ]]; then
            echo "  Produced ${REL_RESULTS}/repro.pdf (with LaTeX warnings)"
        fi
    fi
    rm -f "${RESULTS_DIR}/repro.fls" "${RESULTS_DIR}/repro.fdb_latexmk"
    if [[ -f "${RESULTS_DIR}/final_tables.tex" ]]; then
        echo "=== Compiling measured final tables ${REL_RESULTS}/final_tables.pdf ==="
        if (cd "${RESULTS_DIR}" && latexmk -pdf -synctex=1 -interaction=nonstopmode final_tables.tex >/dev/null 2>&1); then
            echo "  Produced ${REL_RESULTS}/final_tables.pdf"
        else
            echo "  Warning: latexmk returned non-zero for final_tables.tex" >&2
        fi
        rm -f "${RESULTS_DIR}/final_tables.fls" "${RESULTS_DIR}/final_tables.fdb_latexmk"
    fi
else
    echo "=== latexmk not installed; generated ${REL_RESULTS}/repro.tex ==="
fi

END_EPOCH="$(date -u +%s)"
ELAPSED=$(( END_EPOCH - START_EPOCH ))
echo "=== Reproduction summary (mode=${MODE}, wall_time=${ELAPSED}s) ==="
if [[ -f "${RESULTS_DIR}/csv/check_summary.txt" ]]; then
    cat "${RESULTS_DIR}/csv/check_summary.txt"
fi
