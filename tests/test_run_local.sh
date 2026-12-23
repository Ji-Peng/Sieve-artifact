#!/usr/bin/env bash
# End-to-end verification tests for networked threshold ML-DSA signing via
# scripts/run_local.sh:
#   1. n = 3 and n = 7 for ML-DSA-44, ML-DSA-65, and ML-DSA-87, 20 signatures
#      each, verifying every signature with mldsa-native.
#   2. Leader-only wave 0 and all-to-all fallback byte accounting.
#   3. Artificial 50 ms one-way link delay verification (each 3-round batch
#      takes 3 * 50 ms = 150 ms = 1.5 RTT plus computation, and 100 ms one-way
#      delay takes ~300 ms).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"
RUN_LOCAL="${REPO_ROOT}/scripts/run_local.sh"

for param in 44 65 87; do
    for n in 3 7; do
        csv="${BUILD_DIR}/test_mldsa${param}_n${n}.csv"
        "${RUN_LOCAL}" --build-dir "${BUILD_DIR}" -p "${param}" -n "${n}" \
            -r 20 --seed "$((1000 + param * 10 + n))" --allow-oversubscribe -q -o "${csv}"
    done
done

# Verify leader-only Round-3 mode (n = 5, ML-DSA-44, 10 signatures).
csv_leader="${BUILD_DIR}/test_leader_r3.csv"
"${RUN_LOCAL}" --build-dir "${BUILD_DIR}" -p 44 -n 5 -r 10 \
    --leader-only-r3 --seed 7777 --allow-oversubscribe -q -o "${csv_leader}"
python3 - "${csv_leader}" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    assert int(r["verified"]) == 1
    fallback = int(r["fallback_waves"])
    assert fallback == int(r["batches"]) - 1
    all_to_all = fallback * int(r["K"]) * 2944 * (int(r["n"]) - 1)
    first_wave = 0 if int(r["party_id"]) == 1 else int(r["K"]) * 2944
    assert int(r["r3_bytes"]) == first_wave + all_to_all, f"unexpected R3 bytes: {r}"
PY

# Verify 50 ms one-way artificial delay across 20 signatures (n = 3, ML-DSA-44).
# Each synchronous broadcast round is one one-way flight (50 ms = 0.5 RTT),
# so a single 3-round batch takes ~150 ms (1.5 RTT) + computation.
csv_delay50="${BUILD_DIR}/test_delay50.csv"
"${RUN_LOCAL}" --build-dir "${BUILD_DIR}" -p 44 -n 3 -r 20 \
    --delay-ms 50 --seed 8888 --allow-oversubscribe -q -o "${csv_delay50}"
python3 - "${csv_delay50}" <<'PY'
import csv
import statistics
import sys

with open(sys.argv[1], newline="") as f:
    rows = [r for r in csv.DictReader(f) if int(r["party_id"]) == 1]

assert len(rows) == 20
per_batch_ms = [float(r["latency_ms"]) / int(r["batches"]) for r in rows]
med_batch = statistics.median(per_batch_ms)
print(f"test_run_local: delay=50ms one-way -> median 3-round batch latency = {med_batch:.2f} ms")
assert 145.0 <= med_batch <= 190.0, f"unexpected 3-round batch latency: {med_batch:.2f} ms"
PY

echo "test_run_local: PASS"
