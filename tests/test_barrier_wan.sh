#!/usr/bin/env bash
# Barrier pacing on the emulated seven-region WAN (n = 3 and n = 7): every
# request starts when all parties leave the start barrier together. Checks
# that the parties' request start times agree within 2 ms (barrier frames
# bypass the link emulation, also when a request notice of the previous
# request is still in emulated flight) and that request 0, which follows
# the setup barrier, has the latency of the later one-wave requests within
# 3 ms.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"

for n in 3 7; do
    csv="${BUILD_DIR}/test_barrier_wan_n${n}.csv"
    "${REPO_ROOT}/scripts/run_local.sh" --build-dir "${BUILD_DIR}" -p 44 \
        -n "${n}" -r 12 --wan-matrix "${REPO_ROOT}/scripts/wan/aws7_rtt.csv" \
        --bench-reuse-pool --seed 4711 --allow-oversubscribe -q -o "${csv}" \
        >/dev/null
    python3 - "${csv}" "${n}" <<'PY'
import collections
import csv
import statistics
import sys

path, n = sys.argv[1], int(sys.argv[2])
by = collections.defaultdict(dict)
with open(path, newline="") as f:
    for r in csv.DictReader(f):
        by[int(r["sig_idx"])][int(r["party_id"])] = r
skew = max((max(int(r["req_start_ns"]) for r in req.values()) -
            min(int(r["req_start_ns"]) for r in req.values())) / 1e6
           for req in by.values())
later = [float(by[k][1]["req_latency_ms"]) for k in sorted(by)
         if k > 0 and by[k][1]["batches"] == "1"]
r0 = float(by[0][1]["req_latency_ms"])
med = statistics.median(later)
print(f"test_barrier_wan: n={n} start skew {skew:.3f} ms, request 0 "
      f"{r0:.2f} ms, later one-wave median {med:.2f} ms")
assert skew <= 2.0, f"request starts differ by {skew:.3f} ms"
assert abs(r0 - med) <= 3.0, f"request 0 {r0:.2f} vs later {med:.2f} ms"
PY
done
echo "test_barrier_wan: PASS"
