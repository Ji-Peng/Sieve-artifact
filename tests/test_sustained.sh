#!/usr/bin/env bash
# Sustained operation must not change what is signed: with one lane, one
# worker and fixed seeds, the spool-fed online process consumes the same
# presignatures in the same order as sequential `prep` followed by `sign`
# on the stored pool, so both produce byte-identical signatures and the
# same online bytes per request. A second run with two lanes, two workers
# per lane and the shared-interface WAN model checks that every request
# completes and verifies.
#
# Usage: test_sustained.sh <build_dir> [party_binary_for_reference]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"
REF_PARTY="${2:-${BUILD_DIR}/sieve_party_65}"
PARTY="${BUILD_DIR}/sieve_party_65"
DEALER="${BUILD_DIR}/sieve_dealer_65"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

N=3
REQ=12
DSEED=4242
PSEED=777
B=23

# Sustained run: one lane, one worker, closed loop.
"${REPO_ROOT}/scripts/run_sustained.sh" --build-dir "$BUILD_DIR" -p 65 \
    -n "$N" --lanes 1 --workers 1 --no-wan --repeats "$REQ" \
    --dealer-seed "$DSEED" --prep-seed "$PSEED" --keep-sigs \
    -o "$WORK/sus" >"$WORK/sus.log" 2>&1

# Reference: the same key, sequential preprocessing of enough batches, then
# signing from the stored pool.
used=$(python3 - "$WORK/sus/party_1_l0.req.csv" <<'PY'
import csv, sys
print(sum(int(r["attempts"]) for r in csv.DictReader(open(sys.argv[1]))))
PY
)
R=$(((used + B - 1) / B + 1))
mkdir -p "$WORK/ref"
cp "$WORK/sus/key/"*.bin "$WORK/ref/"
python3 - "$WORK/ref" "$N" <<'PY'
import socket, sys
d, n = sys.argv[1], int(sys.argv[2])
for name in ("prep", "sign"):
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket(); s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1]); socks.append(s)
    for s in socks: s.close()
    with open(f"{d}/{name}.conf", "w") as fp:
        for i, p in enumerate(ports, 1):
            fp.write(f"{i} 127.0.0.1 {p}\n")
PY
pids=()
for ((i = 1; i <= N; i++)); do
    "$REF_PARTY" --insecure-plaintext --mode prep --id "$i" --config "$WORK/ref/prep.conf" \
        --bundle "$WORK/ref/party_$i.bin" --out-bundle "$WORK/ref/pool_$i.bin" \
        -B "$B" --repeats "$R" --verify-kappa 256 --verify-levels 2 \
        --seed "$PSEED" -q </dev/null >/dev/null 2>"$WORK/ref/prep_$i.err" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
pids=()
for ((i = 1; i <= N; i++)); do
    "$REF_PARTY" --insecure-plaintext --mode sign --id "$i" --config "$WORK/ref/sign.conf" \
        --bundle "$WORK/ref/pool_$i.bin" --pk "$WORK/ref/pk.bin" \
        --bench-reuse-pool -K 11 -B "$B" --profile balanced \
        --r1-header shared --repeats "$REQ" --log "$WORK/ref/sign_$i.csv" \
        --sig-out "$WORK/ref/sigs_$i" -q </dev/null >/dev/null \
        2>"$WORK/ref/sign_$i.err" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

for ((i = 1; i <= N; i++)); do
    cmp "$WORK/ref/sigs_$i" "$WORK/sus/sigs/sigs_${i}_0" || {
        echo "FAIL: party $i signatures differ from the sequential run" >&2
        exit 1
    }
done
python3 - "$WORK/ref/sign_1.csv" "$WORK/sus/party_1_l0.req.csv" <<'PY'
import csv, sys
ref = list(csv.DictReader(open(sys.argv[1])))
sus = list(csv.DictReader(open(sys.argv[2])))
assert len(ref) == len(sus), (len(ref), len(sus))
for a, b in zip(ref, sus):
    assert a["total_bytes"] == b["payload_sent"], (a, b)
    assert a["attempts"] == b["attempts"] and a["batches"] == b["waves"], (a, b)
    assert b["verified"] == "1"
print(f"A/B OK: {len(ref)} requests, identical signatures and online bytes")
PY

# Concurrent run on the emulated WAN with shared interfaces.
"${REPO_ROOT}/scripts/run_sustained.sh" --build-dir "$BUILD_DIR" -p 65 \
    -n "$N" --lanes 2 --workers 2 --rate 2 --duration 6 \
    -o "$WORK/wan" >"$WORK/wan.log" 2>&1
python3 - "$WORK/wan" <<'PY'
import csv, glob, sys
rows = []
for f in glob.glob(sys.argv[1] + "/party_*_l*.req.csv"):
    rows += list(csv.DictReader(open(f)))
assert rows and all(r["verified"] == "1" for r in rows), "unverified request"
print(f"WAN run OK: {len(rows)} request rows")
PY
echo "test_sustained: PASS"
