#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Collects a strictly anonymous hardware and toolchain report into results/env.txt.
# Never records host names, user names, absolute filesystem paths, or local timezones.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_FILE="${REPO_ROOT}/results/env.txt"
BUILD_DIR="${REPO_ROOT}/build"
RUN_CHECK=0

usage() {
    cat >&2 <<EOF
Usage: $0 [--out <file>] [--build-dir <dir>] [--check]
  --out <file>       Output path (default: results/env.txt)
  --build-dir <dir>  Build directory for binary SHA-256s (default: build)
  --check            Also run repro/setup.sh dependency check
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_FILE="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --check) RUN_CHECK=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown option '$1'" >&2; usage; exit 1 ;;
    esac
done

mkdir -p "$(dirname "${OUT_FILE}")"

VER_STR="artifact-v1"
if [[ -f "${REPO_ROOT}/VERSION" ]]; then
    VER_STR="$(tr -d '\r\n' < "${REPO_ROOT}/VERSION")"
fi

export PATH="${REPO_ROOT}/baselines/go/bin:${PATH}"

python3 - "${OUT_FILE}" "${REPO_ROOT}" "${BUILD_DIR}" "${VER_STR}" <<'PY'
import datetime
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys

out_path, repo_root, build_dir, ver_str = sys.argv[1:5]


def run_quiet(cmd):
    try:
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def read_first_line(path):
    try:
        with open(path, encoding="utf-8") as fp:
            return fp.readline().strip()
    except OSError:
        return ""


utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
kernel = f"{platform.system()} {platform.release()} {platform.machine()}"

distro = "unknown"
if os.path.exists("/etc/os-release"):
    with open("/etc/os-release", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("PRETTY_NAME="):
                distro = line.split("=", 1)[1].strip().strip('"')
                break

cpu_model = "unknown"
sockets_set = set()
phys_pairs = set()
logical_cnt = 0
simd_flags = set()

if os.path.exists("/proc/cpuinfo"):
    phys_id = 0
    core_id = None
    with open("/proc/cpuinfo", encoding="utf-8") as fp:
        for raw in fp:
            s = raw.strip()
            if not s:
                if core_id is not None:
                    phys_pairs.add((phys_id, core_id))
                    sockets_set.add(phys_id)
                phys_id = 0
                core_id = None
                continue
            if ":" not in s:
                continue
            k, v = [p.strip() for p in s.split(":", 1)]
            if k == "processor":
                logical_cnt += 1
            elif k in ("model name", "Model", "Processor") and cpu_model == "unknown":
                cpu_model = v
            elif k == "physical id":
                phys_id = int(v)
            elif k == "core id":
                core_id = int(v)
            elif k in ("flags", "Features"):
                for tok in v.split():
                    tl = tok.lower()
                    if tl in ("avx2", "bmi2", "asimd", "asimddp", "sha3", "sve") or tl.startswith("avx512"):
                        simd_flags.add(tl)
        if core_id is not None:
            phys_pairs.add((phys_id, core_id))
            sockets_set.add(phys_id)

if cpu_model == "unknown":
    lscpu_out = run_quiet(["lscpu"])
    for line in lscpu_out.splitlines():
        if line.startswith("Model name:"):
            cpu_model = line.split(":", 1)[1].strip()
            break

sockets = len(sockets_set) if sockets_set else 1
phys_cores = len(phys_pairs) if phys_pairs else (os.cpu_count() or 1)
logical_cnt = logical_cnt or (os.cpu_count() or 1)
threads_per_core = max(1, round(logical_cnt / max(1, phys_cores)))

mem_gb = "unknown"
if os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("MemTotal:"):
                kb = int(re.findall(r"\d+", line)[0])
                mem_gb = f"{kb / (1024.0 * 1024.0):.1f} GiB"
                break

govs = set()
cur_khz = []
max_khz = []
for i in range(logical_cnt):
    g = read_first_line(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor")
    if g:
        govs.add(g)
    c = read_first_line(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq")
    if c.isdigit():
        cur_khz.append(int(c))
    m = read_first_line(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_max_freq")
    if m.isdigit():
        max_khz.append(int(m))

governor = ",".join(sorted(govs)) if govs else "unavailable"

no_turbo = read_first_line("/sys/devices/system/cpu/intel_pstate/no_turbo")
amd_boost = read_first_line("/sys/devices/system/cpu/cpufreq/boost")
if no_turbo in ("0", "1"):
    turbo_state = "disabled" if no_turbo == "1" else "enabled"
elif amd_boost in ("0", "1"):
    turbo_state = "enabled" if amd_boost == "1" else "disabled"
else:
    turbo_state = "unavailable"

if cur_khz or max_khz:
    c_str = f"{sum(cur_khz)/len(cur_khz)/1e6:.2f} GHz" if cur_khz else "n/a"
    m_str = f"{max(max_khz)/1e6:.2f} GHz" if max_khz else "n/a"
    freq_str = f"cur={c_str}, max={m_str}"
else:
    freq_str = "unavailable"

try:
    la = os.getloadavg()
    load_str = f"{la[0]:.2f} {la[1]:.2f} {la[2]:.2f}"
except OSError:
    load_str = "unavailable"


def clean_version(raw):
    if not raw:
        return "missing"
    line = raw.splitlines()[0].strip()
    # Strip any leading absolute path before the tool name.
    line = re.sub(r"^/\S+/([^/\s]+)", r"\1", line)
    return line


cc_bin = os.environ.get("CC", "cc")
cc_ver = clean_version(run_quiet([cc_bin, "--version"]))
cmake_ver = clean_version(run_quiet(["cmake", "--version"]))
py_ver = f"Python {platform.python_version()}"
go_ver = clean_version(run_quiet(["go", "version"])) if shutil.which("go") else "not installed"
tex_ver = clean_version(run_quiet(["pdflatex", "--version"])) if shutil.which("pdflatex") else "not installed"
vg_ver = clean_version(run_quiet(["valgrind", "--version"])) if shutil.which("valgrind") else "not installed"

# Hash built binaries using paths strictly relative to repo_root.
bin_candidates = [
    os.path.join(build_dir, "bench_kernels"),
    os.path.join(build_dir, "sieve_party_44"),
    os.path.join(build_dir, "sieve_party_65"),
    os.path.join(build_dir, "sieve_party_87"),
    os.path.join(build_dir, "sieve_dealer_44"),
    os.path.join(build_dir, "tools", "locality", "locality_check_44"),
    os.path.join(repo_root, "baselines", "beskar", "tmldsa"),
    os.path.join(repo_root, "baselines", "mithril", "threshold-mldsa-bench", "netbench"),
]

bin_hashes = []
for bp in bin_candidates:
    if os.path.isfile(bp) and os.access(bp, os.X_OK):
        h = hashlib.sha256(open(bp, "rb").read()).hexdigest()
        try:
            rel = os.path.relpath(bp, repo_root)
        except ValueError:
            rel = os.path.basename(bp)
        if rel.startswith(".."):
            rel = os.path.basename(bp)
        bin_hashes.append((rel, h))

lines = [
    f"VERSION: {ver_str}",
    f"UTC_DATE: {utc_now}",
    f"KERNEL: {kernel}",
    f"DISTRO: {distro}",
    f"CPU_MODEL: {cpu_model}",
    f"SOCKETS: {sockets}",
    f"PHYSICAL_CORES: {phys_cores}",
    f"THREADS_PER_CORE: {threads_per_core}",
    f"SIMD_FLAGS: {' '.join(sorted(simd_flags)) if simd_flags else 'none'}",
    f"MEMORY: {mem_gb}",
    f"GOVERNOR: {governor}",
    f"TURBO_STATE: {turbo_state}",
    f"CPU_FREQ: {freq_str}",
    f"LOAD_AVG: {load_str}",
    f"C_COMPILER: {cc_ver}",
    f"CMAKE_VERSION: {cmake_ver}",
    f"PYTHON_VERSION: {py_ver}",
    f"GO_VERSION: {go_ver}",
    f"GO_FLAGS: GOTOOLCHAIN=local -trimpath -mod=readonly",
    f"TEX_VERSION: {tex_ver}",
    f"VALGRIND_VERSION: {vg_ver}",
]
for rel, h in bin_hashes:
    lines.append(f"SHA256[{rel}]: {h}")

with open(out_path, "w", encoding="utf-8") as fp:
    fp.write("\n".join(lines) + "\n")
PY

if (( RUN_CHECK == 1 )); then
    "${SCRIPT_DIR}/setup.sh"
fi
