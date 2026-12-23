#!/bin/bash
# Shared helpers for the final emulated-WAN sweep.
#   Online signing uses sieve_party so
#     that one presignature pool per (parameter set, n) serves every
#     profile / release / bandwidth configuration.
#   Preprocessing uses scripts/run_eval.sh --skip-sign.
set -euo pipefail
# The caller supplies the repository, build, output and pool directories.
: "${C:?}" "${BD:?}" "${OUT:?}" "${POOLROOT:?}"
MATRIX=$C/scripts/wan/aws7_rtt.csv
BW_MODEL=${BW_MODEL:-nic}
case "$BW_MODEL" in nic|link) ;; *) echo "invalid bandwidth model" >&2; return 1 ;; esac
mkdir -p "$OUT" "$POOLROOT"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
manifest() { printf '%s\t%s\t%s\t%s\t%s\n' "$@" >> "$OUT/manifest.tsv"; }

# One logical CPU per physical core of this job's affinity mask.
read -r -a PHYS < <(python3 - <<'PY'
import os
allowed = os.sched_getaffinity(0)
seen = {}
cpu = core = None
phys = 0
for raw in open("/proc/cpuinfo"):
    line = raw.strip()
    if not line:
        if cpu is not None and core is not None and cpu in allowed:
            seen.setdefault((phys, core), cpu)
        cpu = core = None; phys = 0
        continue
    if ":" not in line:
        continue
    k, v = [p.strip() for p in line.split(":", 1)]
    if k == "processor": cpu = int(v)
    elif k == "physical id": phys = int(v)
    elif k == "core id": core = int(v)
if cpu is not None and core is not None and cpu in allowed:
    seen.setdefault((phys, core), cpu)
print(" ".join(str(c) for c in seen.values()) if seen else " ".join(map(str, sorted(allowed))))
PY
)

write_conf() {  # write_conf <file> <n>
    python3 - "$1" "$2" <<'PY'
import socket, sys
path, n = sys.argv[1], int(sys.argv[2])
socks, ports = [], []
for _ in range(n):
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0)); ports.append(s.getsockname()[1]); socks.append(s)
for s in socks: s.close()
with open(path, "w") as fp:
    for i, p in enumerate(ports, 1):
        fp.write(f"{i} 127.0.0.1 {p}\n")
PY
}

kval() { case $1 in 44) echo 9 ;; 65) echo 11 ;; 87) echo 8 ;; esac; }
bchosen() { case $1 in 44) echo 31 ;; 65) echo 23 ;; 87) echo 18 ;; esac; }
sigbytes() { case $1 in 44) echo 2420 ;; 65) echo 3309 ;; 87) echo 4627 ;; esac; }
tval() {  # tval <online> <n>
    case $1 in a3) echo $(( ($2 - 1) / 4 )) ;; b5) echo $(( ($2 - 1) / 3 )) ;; *) echo $(( ($2 - 1) / 2 )) ;; esac
}
# Pool size for N requests under the tail profile (largest consumption).
pool_count() {  # pool_count <param> <N>
    python3 - "$1" "$2" <<'PY'
import math, sys
p = {"44": 1/4.25, "65": 1/5.1, "87": 1/3.85}[sys.argv[1]]
kt = {"44": 12, "65": 14, "87": 11}[sys.argv[1]]
N = int(sys.argv[2])
e = kt / (1 - (1 - p) ** kt)
print(math.ceil(N * e * 1.08) + 3 * kt)
PY
}

# make_pool <param> <n> <t> <count> <dir>: trusted-dealer key shares and
# presignature pool (the online phase does not depend on how the
# presignatures were generated).
make_pool() {
    local p=$1 n=$2 t=$3 cnt=$4 dir=$5 t0=$SECONDS
    rm -rf "$dir"; mkdir -p "$dir"
    /usr/bin/time -f "dealer_rss_kb=%M wall_s=%e" "$BD/sieve_dealer_$p" -n "$n" -t "$t" -K "$cnt" --out-dir "$dir" \
        > "$dir/dealer.log" 2>&1 || return 1
    log "pool ML-DSA-$p n=$n t=$t presigs=$cnt ($((SECONDS - t0)) s; $(tail -1 "$dir/dealer.log"))"
}

# sign_point <name> <param> <n> <pooldir> <reps> <bw> <online> <profile> <release> [extra...]
sign_point() {
    local name=$1 p=$2 n=$3 pool=$4 reps=$5 bw=$6 online=$7 prof=$8 rel=$9
    shift 9
    local d=$OUT/$name t0=$SECONDS t K B i
    t=$(tval "$online" "$n"); K=$(kval "$p"); B=$(bchosen "$p")
    if (( n > ${#PHYS[@]} )); then manifest "$name" "$reps" SKIP_CORES 0 "insufficient allocated physical cores"; log "SKIP $name: n=$n > ${#PHYS[@]} cores"; return 0; fi
    rm -rf "$d"; mkdir -p "$d"
    printf '{"name":"%s","param":%s,"n":%s,"t":%s,"reps":%s,"bandwidth_mbps":%s,"bw_model":"%s","online":"%s","profile":"%s","release":"%s","K":%s,"B_ondemand":%s,"pool":"%s","key_id":"%s","seed":"os-random","extra":"%s"}\n' \
        "$name" "$p" "$n" "$t" "$reps" "$bw" "$BW_MODEL" "$online" "$prof" "$rel" "$K" "$B" "$(basename "$pool")" "$(sha256sum "$pool/pk.bin" | cut -d' ' -f1)" "$*" > "$d/meta.json"
    write_conf "$d/peers.conf" "$n"
    local args=(--mode sign --protocol sieve -q --repeats "$reps" -K "$K" -B "$B"
        --verify-kappa 256 --verify-levels 2 --replenish --profile "$prof" --r1-header shared
        --wan-matrix "$MATRIX" --bandwidth "$bw" --jitter 0 --bw-model "$BW_MODEL" --bench-reuse-pool)
    # Request notices and per-request start barriers are enabled by default in sieve_party.
    # --leader-only-r3 runs leader fallback (wave-0 leader-only R3, all-to-all from wave 1).
    [[ $online != abort ]] && args+=(--online "$online")
    [[ $rel == leader ]] && args+=(--leader-only-r3)
    local pids=()
    for (( i = 1; i <= n; i++ )); do
        taskset -c "${PHYS[$((i - 1))]}" /usr/bin/time -f "%M" -o "$d/party_$i.rss" \
            "$BD/sieve_party_$p" --insecure-plaintext --id "$i" --config "$d/peers.conf" \
            --bundle "$pool/party_$i.bin" --pk "$pool/pk.bin" \
            --eval-log "$d/party_$i.eval.csv" --log "$d/party_$i.sig.csv" \
            --sig-out "$d/party_$i.sigs" "${args[@]}" "$@" \
            </dev/null >"$d/party_$i.out" 2>"$d/party_$i.err" &
        pids+=($!)
    done
    local fail=0
    for (( i = 0; i < n; i++ )); do wait "${pids[$i]}" || fail=1; done
    local exh
    exh=$(cat "$d"/party_*.err 2>/dev/null | grep -c "attempt budget" || true)
    if (( fail )); then
        manifest "$name" "$reps" FAILED "$((SECONDS - t0))" "exhaustions=$exh"
        log "FAILED $name"; tail -n 3 "$d"/party_*.err 2>/dev/null | tail -n 40 || true; return 1
    fi
    local want=$(( reps * $(sigbytes "$p") ))
    if [[ $(stat -c %s "$d/party_1.sigs") != "$want" ]]; then
        manifest "$name" "$reps" FAILED_SIGBYTES "$((SECONDS - t0))" "exhaustions=$exh"
        log "FAILED $name: sig bytes"; return 1
    fi
    if [[ $rel == all ]]; then
        for (( i = 2; i <= n; i++ )); do
            cmp -s "$d/party_1.sigs" "$d/party_$i.sigs" || {
                manifest "$name" "$reps" FAILED_SIGMISMATCH "$((SECONDS - t0))" "party=$i"
                log "FAILED $name: sig mismatch $i"; return 1; }
        done
    fi
    sha256sum "$d/party_1.sigs" | cut -c1-64 > "$d/sigs.sha256"
    rm -f "$d"/party_*.sigs
    # Drop empty logs.
    manifest "$name" "$reps" OK "$((SECONDS - t0))" "exhaustions=$exh"
    log "end $name ($((SECONDS - t0)) s)"
}

# abort_block <tag> <param> <n> <reps> "<bandwidths>": all profiles x
# release modes on one pool.
abort_block() {
    local tag=$1 p=$2 n=$3 reps=$4 bws=$5 t pool cnt
    t=$(tval abort "$n"); pool=$POOLROOT/p${p}_n${n}
    cnt=$(pool_count "$p" "$reps")
    if ! make_pool "$p" "$n" "$t" "$cnt" "$pool"; then
        log "FAILED pool $p n=$n"
        for bw in $bws; do for rel in all leader; do for prof in balanced economy tail; do
            manifest "${tag}_${p}_n${n}_bw${bw}_${rel}_${prof}" "$reps" POOL_FAILED 0 ""; done; done; done
        return 1
    fi
    for bw in $bws; do
        for rel in all leader; do
            for prof in balanced economy tail; do
                sign_point "${tag}_${p}_n${n}_bw${bw}_${rel}_${prof}" "$p" "$n" "$pool" "$reps" "$bw" abort "$prof" "$rel" || return 1
            done
        done
    done
    rm -rf "$pool"
}

# ldr_block <tag> <param> <n> <reps> "<bandwidths>": leader-fallback release
# (wave-0 leader-only R3, all-to-all from wave 1) under balanced/economy/tail,
# plus all-to-all balanced as the paired control, on one presignature pool.
ldr_block() {
    local tag=$1 p=$2 n=$3 reps=$4 bws=$5 t pool cnt
    t=$(tval abort "$n"); pool=$POOLROOT/p${p}_n${n}
    cnt=$(pool_count "$p" "$reps")
    if ! make_pool "$p" "$n" "$t" "$cnt" "$pool"; then
        log "FAILED pool $p n=$n"
        for bw in $bws; do
            manifest "${tag}_${p}_n${n}_bw${bw}_all_balanced" "$reps" POOL_FAILED 0 ""
            for prof in balanced economy tail; do
                manifest "${tag}_${p}_n${n}_bw${bw}_leader_${prof}" "$reps" POOL_FAILED 0 ""; done; done
        return 1
    fi
    for bw in $bws; do
        sign_point "${tag}_${p}_n${n}_bw${bw}_all_balanced" "$p" "$n" "$pool" "$reps" "$bw" abort balanced all || return 1
        for prof in balanced economy tail; do
            sign_point "${tag}_${p}_n${n}_bw${bw}_leader_${prof}" "$p" "$n" "$pool" "$reps" "$bw" abort "$prof" leader || return 1
        done
    done
    rm -rf "$pool"
}

# decisive_keys <tag> <param> <n> <reps> <first key> <last key>: extra
# independent keys (fresh dealer key and pool each) for the tail-sensitive
# points (leader-only, balanced and economy, 1 Gbit/s). Point names carry
# _k<key>; the aggregator pools the keys of one configuration.
decisive_keys() {
    local tag=$1 p=$2 n=$3 reps=$4 k0=$5 k1=$6 t pool cnt k
    t=$(tval abort "$n"); cnt=$(pool_count "$p" "$reps")
    for (( k = k0; k <= k1; k++ )); do
        pool=$POOLROOT/p${p}_n${n}_k$k
        if ! make_pool "$p" "$n" "$t" "$cnt" "$pool"; then
            for prof in balanced economy; do manifest "${tag}_${p}_n${n}_bw1000_leader_${prof}_k$k" "$reps" POOL_FAILED 0 ""; done
            return 1
        fi
        for prof in balanced economy; do
            sign_point "${tag}_${p}_n${n}_bw1000_leader_${prof}_k$k" "$p" "$n" "$pool" "$reps" 1000 abort "$prof" leader || return 1
        done
        rm -rf "$pool"
    done
}

# robust_point <tag> <param> <online> <n> <reps>: key shares from the dealer,
# presignatures from on-demand distributed preprocessing (chosen B).
robust_point() {
    local tag=$1 p=$2 on=$3 n=$4 reps=$5 t pool
    t=$(tval "$on" "$n"); pool=$POOLROOT/p${p}_n${n}_${on}
    make_pool "$p" "$n" "$t" 1 "$pool" || { log "FAILED pool $p n=$n $on"; manifest "${tag}_${p}_n${n}_bw1000_${on}" "$reps" POOL_FAILED 0 "dealer failed"; return 1; }
    sign_point "${tag}_${p}_n${n}_bw1000_${on}" "$p" "$n" "$pool" "$reps" 1000 "$on" balanced all || return 1
    rm -rf "$pool"
}

# Pool size for N_c balanced requests in paired chunks so stall count stays 0.
pool_count_balanced() {  # pool_count_balanced <param> <N_c>
    python3 - "$1" "$2" <<'PY'
import math, sys
p = {"44": 1/4.25, "65": 1/5.1, "87": 1/3.85}[sys.argv[1]]
K = {"44": 9, "65": 11, "87": 8}[sys.argv[1]]
N = int(sys.argv[2])
ew = 1.0 / (1.0 - (1.0 - p) ** K)
waves = math.ceil(N * ew * 1.45 + 15)
print(waves * K)
PY
}

# run_paired_system <name> <param> <n> <pool> <reps> <bw> <sys> <chunk> <order_pos>
# sys in {sieve_all, sieve_leader, quorus2}
run_paired_system() {
    local name=$1 p=$2 n=$3 pool=$4 reps=$5 bw=$6 sys=$7 chunk=$8 opos=$9
    local d=$OUT/$name t0=$SECONDS t K B i proto rel hdr
    t=$(( (n - 1) / 2 )); K=$(kval "$p"); B=$(bchosen "$p")
    if (( n > ${#PHYS[@]} && ${ALLOW_OVERSUBSCRIBE:-0} == 0 )); then
        manifest "$name" "$reps" SKIP_CORES 0 "insufficient allocated physical cores"
        log "SKIP $name: n=$n > ${#PHYS[@]} cores"
        return 0
    fi
    rm -rf "$d"; mkdir -p "$d"

    local args=()
    case "$sys" in
        sieve_all)
            proto=sieve; rel=all; hdr=shared
            args=(--mode sign --protocol sieve -q --repeats "$reps" -K "$K" -B "$B"
                --verify-kappa 256 --verify-levels 2 --replenish --profile balanced --r1-header shared
                --wan-matrix "$MATRIX" --bandwidth "$bw" --jitter 0 --bw-model "$BW_MODEL"
                --bench-reuse-pool)
            ;;
        sieve_leader)
            proto=sieve; rel=leader; hdr=shared
            args=(--mode sign --protocol sieve -q --repeats "$reps" -K "$K" -B "$B"
                --verify-kappa 256 --verify-levels 2 --replenish --profile balanced --r1-header shared
                --leader-only-r3
                --wan-matrix "$MATRIX" --bandwidth "$bw" --jitter 0 --bw-model "$BW_MODEL"
                --bench-reuse-pool)
            ;;
        quorus2)
            proto=quorus2; rel=all; hdr=legacy
            args=(--mode sign --protocol quorus2 -q --repeats "$reps" -K "$K" -B "$B"
                --verify-kappa 256 --verify-levels 2
                --wan-matrix "$MATRIX" --bandwidth "$bw" --jitter 0 --bw-model "$BW_MODEL"
                --bench-reuse-pool)
            ;;
        *)
            log "UNKNOWN SYSTEM $sys"; return 1 ;;
    esac

    if [[ -n ${ROUND_TIMEOUT_MS:-} ]]; then
        args+=(--round-timeout-ms "$ROUND_TIMEOUT_MS")
    elif (( bw <= 100 && n >= 63 )); then
        args+=(--round-timeout-ms 15000)
    fi

    printf '{"name":"%s","protocol":"%s","system":"%s","param":%s,"n":%s,"t":%s,"reps":%s,"bandwidth_mbps":%s,"bw_model":"%s","online":"abort","profile":"balanced","release":"%s","r1_header":"%s","K":%s,"B_ondemand":%s,"chunk":%s,"order_pos":%s,"pool":"%s"}\n' \
        "$name" "$proto" "$sys" "$p" "$n" "$t" "$reps" "$bw" "$BW_MODEL" "$rel" "$hdr" "$K" "$B" "$chunk" "$opos" "$(basename "$pool")" > "$d/meta.json"

    write_conf "$d/peers.conf" "$n"
    local pids=() cpu_idx
    for (( i = 1; i <= n; i++ )); do
        cpu_idx=$(( (i - 1) % ${#PHYS[@]} ))
        taskset -c "${PHYS[$cpu_idx]}" /usr/bin/time -f "%M" -o "$d/party_$i.rss" \
            "$BD/sieve_party_$p" --insecure-plaintext --id "$i" --config "$d/peers.conf" \
            --bundle "$pool/party_$i.bin" --pk "$pool/pk.bin" \
            --eval-log "$d/party_$i.eval.csv" --log "$d/party_$i.sig.csv" \
            --sig-out "$d/party_$i.sigs" "${args[@]}" \
            </dev/null >"$d/party_$i.out" 2>"$d/party_$i.err" &
        pids+=($!)
    done
    local fail=0
    for (( i = 0; i < n; i++ )); do wait "${pids[$i]}" || fail=1; done
    local exh
    exh=$(cat "$d"/party_*.err 2>/dev/null | grep -c "attempt budget" || true)
    if (( fail )); then
        manifest "$name" "$reps" FAILED "$((SECONDS - t0))" "exhaustions=$exh"
        log "FAILED $name ($((SECONDS - t0)) s)"
        tail -n 5 "$d"/party_*.err 2>/dev/null | tail -n 40 || true
        return 1
    fi
    local want=$(( reps * $(sigbytes "$p") ))
    if [[ ! -f $d/party_1.sigs || $(stat -c %s "$d/party_1.sigs") != "$want" ]]; then
        manifest "$name" "$reps" FAILED_SIGBYTES "$((SECONDS - t0))" "exhaustions=$exh"
        log "FAILED $name: sig bytes"; return 1
    fi
    if [[ $rel == all ]]; then
        for (( i = 2; i <= n; i++ )); do
            cmp -s "$d/party_1.sigs" "$d/party_$i.sigs" || {
                manifest "$name" "$reps" FAILED_SIGMISMATCH "$((SECONDS - t0))" "party=$i"
                log "FAILED $name: sig mismatch $i"; return 1; }
        done
    fi
    sha256sum "$d/party_1.sigs" | cut -c1-64 > "$d/sigs.sha256"
    rm -f "$d"/party_*.sigs
    manifest "$name" "$reps" OK "$((SECONDS - t0))" "exhaustions=$exh"
    log "end $name ($((SECONDS - t0)) s)"
}

# paired_point <tag> <param> <n> <bw> "<chunk_sizes_space_sep>"
# Interleaves sieve_all, sieve_leader, and quorus2 across chunks with rotating
# Latin-square order, sharing a fresh dealer key+pool and message sequence per chunk.
paired_point() {
    local tag=$1 p=$2 n=$3 bw=$4 chunks_str=$5
    local t=$(( (n - 1) / 2 ))
    local -a chunks order
    read -r -a chunks <<< "$chunks_str"
    local c reps cnt pool ptag="${tag}_${p}_n${n}_bw${bw}" rc=0

    for (( c = 0; c < ${#chunks[@]}; c++ )); do
        reps=${chunks[$c]}
        case $(( c % 3 )) in
            0) order=(sieve_all sieve_leader quorus2) ;;
            1) order=(sieve_leader quorus2 sieve_all) ;;
            2) order=(quorus2 sieve_all sieve_leader) ;;
        esac
        cnt=$(pool_count_balanced "$p" "$reps")
        pool="$POOLROOT/${ptag}_c${c}"
        log "start ${ptag} chunk=$c reps=$reps order=${order[0]},${order[1]},${order[2]} pool_cnt=$cnt"
        if ! make_pool "$p" "$n" "$t" "$cnt" "$pool"; then
            log "FAILED pool ${ptag}_c${c}"
            for sys in "${order[@]}"; do
                manifest "${ptag}_${sys}_c${c}" "$reps" POOL_FAILED 0 "dealer failed"
            done
            rm -rf "$pool"
            rc=1
            continue
        fi
        local opos=0
        for sys in "${order[@]}"; do
            if ! run_paired_system "${ptag}_${sys}_c${c}" "$p" "$n" "$pool" "$reps" "$bw" "$sys" "$c" "$opos"; then
                rc=1
            fi
            opos=$(( opos + 1 ))
        done
        rm -rf "$pool"
    done
    return "$rc"
}

# Uniform quorum-wide round deadline Delta (ms): exact net_derive_round_timeout_ms
# formula evaluated at the quorum-wide max one-way delay in aws7_rtt.csv.
derive_round_ms() {  # derive_round_ms <param> <n> <bw_mbps>
    python3 - "$MATRIX" "$1" "$2" "$3" <<'PY'
import sys
mat_path, param, n, bw_mbps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
rows = []
with open(mat_path, encoding="utf-8") as f:
    for line in f:
        if line.strip() and not line.startswith("#"):
            rows.append(line.strip().split(","))
mat = [[float(x) for x in r[1:]] for r in rows[1:]]
K = {44: 9, 65: 11, 87: 8}[param]
Z = {44: 4 * 256, 65: 5 * 256, 87: 7 * 256}[param]
r3 = (23 * Z + 7) // 8
max_wire = 20 + K * r3 + 108
bps = int(round(bw_mbps * 1e6))
ser_one = (max_wire * 8 * 10**9 + bps - 1) // bps if bps > 0 else 0
ser_bound = 2 * (n - 1) * ser_one
regs = [(i - 1) % len(mat) for i in range(1, n + 1)]
max_1w = 0
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        d_ns = int(round(mat[regs[i]][regs[j]] * 500.0)) * 1000
        if d_ns > max_1w:
            max_1w = d_ns
total_ns = 2 * max_1w + ser_bound + 200_000_000
print((total_ns + 999_999) // 1_000_000)
PY
}

# fault_point <name> <param> <online> <n> <pool> <reps> <fault_kind> [corrupt_round_override]
#   fault_kind: none | corrupt_1 | corrupt_t | silent_1 | silent_t | mixed_t | corrupt_1_r2
fault_point() {
    local name=$1 p=$2 online=$3 n=$4 pool=$5 reps=$6 fkind=$7
    local cr_override=${8:-}
    local d=$OUT/$name t0=$SECONDS t K B max_att round_ms period_ms bw=1000
    t=$(tval "$online" "$n"); K=$(kval "$p"); B=$(bchosen "$p")
    max_att=$(( 5 * K ))
    if (( n > ${#PHYS[@]} && ${ALLOW_OVERSUBSCRIBE:-0} == 0 )); then
        manifest "$name" "$reps" SKIP_CORES 0 "insufficient allocated physical cores"
        log "SKIP $name: n=$n > ${#PHYS[@]} cores"
        return 0
    fi
    local cr_round
    if [[ -n $cr_override ]]; then
        cr_round=$cr_override
    elif [[ $online == a3 ]]; then
        cr_round=3
    else
        cr_round=5
    fi

    # Resolve corrupt_ids and silent_ids (highest party IDs).
    local corrupt_csv="" silent_csv="" honest_csv=""
    eval "$(python3 - "$n" "$t" "$fkind" <<'PY'
import sys
n, t, fk = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
corrupt, silent = [], []
if fk == "none":
    pass
elif fk in ("corrupt_1", "corrupt_1_r2"):
    corrupt = [n]
elif fk == "corrupt_t":
    corrupt = list(range(n - t + 1, n + 1))
elif fk == "silent_1":
    silent = [n]
elif fk == "silent_t":
    silent = list(range(n - t + 1, n + 1))
elif fk == "mixed_t":
    s = t // 2
    silent = list(range(n - s + 1, n + 1))
    corrupt = list(range(n - t + 1, n - s + 1))
else:
    raise SystemExit(f"unknown fault_kind: {fk}")
faulty = set(corrupt) | set(silent)
honest = [i for i in range(1, n + 1) if i not in faulty]
print(f"corrupt_csv='{','.join(map(str, corrupt))}'")
print(f"silent_csv='{','.join(map(str, silent))}'")
print(f"honest_csv='{','.join(map(str, honest))}'")
PY
    )"

    round_ms=$(derive_round_ms "$p" "$n" "$bw")
    period_ms=$("$BD/sieve_party_$p" --print-min-period --profile balanced -K "$K" \
        --max-attempts "$max_att" --online "$online" --round-timeout-ms "$round_ms")

    rm -rf "$d"; mkdir -p "$d"
    python3 - "$d/meta.json" "$name" "$p" "$online" "$n" "$t" "$reps" "$bw" "$K" "$B" \
        "$max_att" "$round_ms" "$period_ms" "$fkind" "$cr_round" \
        "$corrupt_csv" "$silent_csv" "$honest_csv" "$(basename "$pool")" <<'PY'
import json, sys
def parse_ids(s): return [int(x) for x in s.split(",") if x]
meta = {
    "name": sys.argv[2],
    "param": int(sys.argv[3]),
    "online": sys.argv[4],
    "n": int(sys.argv[5]),
    "t": int(sys.argv[6]),
    "reps": int(sys.argv[7]),
    "bandwidth_mbps": int(sys.argv[8]),
    "profile": "balanced",
    "release": "all",
    "K": int(sys.argv[9]),
    "B_ondemand": int(sys.argv[10]),
    "max_attempts": int(sys.argv[11]),
    "round_timeout_ms": int(sys.argv[12]),
    "t0_period_ms": int(sys.argv[13]),
    "fault_kind": sys.argv[14],
    "corrupt_round": int(sys.argv[15]),
    "corrupt_ids": parse_ids(sys.argv[16]),
    "silent_ids": parse_ids(sys.argv[17]),
    "honest_ids": parse_ids(sys.argv[18]),
    "agreed": True,
    "pool": sys.argv[19],
}
with open(sys.argv[1], "w", encoding="utf-8") as fp:
    json.dump(meta, fp, indent=2)
    fp.write("\n")
PY

    write_conf "$d/peers.conf" "$n"
    local base_file="$d/t0.base"
    local base_args=(--mode sign --protocol sieve -q --repeats "$reps" -K "$K" -B "$B"
        --max-attempts "$max_att" --verify-kappa 256 --verify-levels 2 --replenish
        --bench-reuse-pool --profile balanced --r1-header shared --online "$online"
        --wan-matrix "$MATRIX" --bandwidth "$bw" --jitter 0 --bw-model "$BW_MODEL"
        --round-timeout-ms "$round_ms" --t0-clock mono --t0-base-file "$base_file"
        --t0-period-ms "$period_ms")

    log "start $name (ML-DSA-$p $online n=$n t=$t reps=$reps fault=$fkind Delta=${round_ms}ms P=${period_ms}ms corrupt=[$corrupt_csv] silent=[$silent_csv])"

    local pids=() i cpu_idx extra_args
    for (( i = 1; i <= n; i++ )); do
        extra_args=()
        if [[ ",$corrupt_csv," == *",$i,"* ]]; then
            extra_args+=(--test-corrupt "${cr_round}:0")
        fi
        if [[ ",$silent_csv," == *",$i,"* ]]; then
            extra_args+=(--test-stop-reading)
        fi
        cpu_idx=$(( (i - 1) % ${#PHYS[@]} ))
        taskset -c "${PHYS[$cpu_idx]}" /usr/bin/time -f "%M" -o "$d/party_$i.rss" \
            "$BD/sieve_party_$p" --insecure-plaintext --id "$i" --config "$d/peers.conf" \
            --bundle "$pool/party_$i.bin" --pk "$pool/pk.bin" \
            --eval-log "$d/party_$i.eval.csv" --log "$d/party_$i.sig.csv" \
            --sig-out "$d/party_$i.sigs" "${base_args[@]}" "${extra_args[@]}" \
            </dev/null >"$d/party_$i.out" 2>"$d/party_$i.err" &
        pids+=($!)
    done

    # Readiness handshake: wait for all n parties to finish pre-fill setup,
    # then write T_0 = CLOCK_MONOTONIC + 500 ms atomically.
    local prep_t0=$SECONDS
    local ready_ok=1
    if ! python3 - "$base_file" "$n" "${pids[@]}" <<'PY'
import os, sys, time
base_file = sys.argv[1]
n = int(sys.argv[2])
pids = [int(x) for x in sys.argv[3:]]
while True:
    if all(os.path.exists(f"{base_file}.ready.{i}") for i in range(1, n + 1)):
        t0 = time.monotonic_ns() + 500_000_000
        tmp = base_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            fp.write(f"{t0}\n")
        os.replace(tmp, base_file)
        sys.exit(0)
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            sys.exit(1)
        try:
            st = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()
            if len(st) > 2 and st[2] == "Z":
                sys.exit(1)
        except OSError:
            sys.exit(1)
    time.sleep(0.01)
PY
    then
        ready_ok=0
    fi
    local prep_s=$((SECONDS - prep_t0))
    log "  $name pre-fill done (${prep_s} s, ready_ok=$ready_ok)"

    local fail=0
    for (( i = 0; i < n; i++ )); do
        wait "${pids[$i]}" || fail=1
    done
    rm -f "$base_file" "$base_file".ready.*

    local exh
    exh=$(cat "$d"/party_*.err 2>/dev/null | grep -c "attempt budget" || true)
    if (( fail || !ready_ok )); then
        manifest "$name" "$reps" FAILED "$((SECONDS - t0))" "prep_s=$prep_s;exhaustions=$exh"
        log "FAILED $name (fail=$fail ready_ok=$ready_ok)"
        tail -n 5 "$d"/party_*.err 2>/dev/null | tail -n 40 || true
        return 1
    fi

    # Verify all honest parties produced identical FIPS-204-verified signatures.
    local want=$(( reps * $(sigbytes "$p") ))
    local hfirst="" h
    IFS=',' read -r -a HIDS <<< "$honest_csv"
    for h in "${HIDS[@]}"; do
        if [[ ! -f "$d/party_$h.sigs" || $(stat -c %s "$d/party_$h.sigs") != "$want" ]]; then
            manifest "$name" "$reps" FAILED_SIGBYTES "$((SECONDS - t0))" "party=$h;prep_s=$prep_s;exhaustions=$exh"
            log "FAILED $name: party $h sig bytes"
            return 1
        fi
        if [[ -z $hfirst ]]; then
            hfirst=$h
        else
            cmp -s "$d/party_$hfirst.sigs" "$d/party_$h.sigs" || {
                manifest "$name" "$reps" FAILED_SIGMISMATCH "$((SECONDS - t0))" "party=$h;prep_s=$prep_s;exhaustions=$exh"
                log "FAILED $name: sig mismatch at honest party $h"
                return 1
            }
        fi
    done
    sha256sum "$d/party_$hfirst.sigs" | cut -c1-64 > "$d/sigs.sha256"
    rm -f "$d"/party_*.sigs

    local check_note
    check_note=$(python3 - "$d" <<'PY'
import csv, json, os, sys
d = sys.argv[1]
meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
honest = set(meta["honest_ids"])
injected = set(meta["corrupt_ids"]) | set(meta["silent_ids"])
reps = meta["reps"]
honest_blamed = 0
missing_blame = 0
unverified = 0
refused = 0
for h in sorted(honest):
    rows = list(csv.DictReader(open(os.path.join(d, f"party_{h}.sig.csv"), encoding="utf-8")))
    if len(rows) != reps:
        print(f"ROWCOUNT_ERR:{h}:{len(rows)}!={reps}")
        sys.exit(0)
    for r in rows:
        if int(r["verified"]) != 1 or r["outcome"] != "sig":
            unverified += 1
        if r["note"]:
            refused += 1
        bl = {int(x) for x in r["blamed_ids"].split(";") if x}
        if bl & honest:
            honest_blamed += 1
        if not injected.issubset(bl):
            missing_blame += 1
print(f"unver={unverified};ref={refused};hblm={honest_blamed};miss={missing_blame}")
PY
    )
    if [[ "$check_note" != "unver=0;ref=0;hblm=0;miss=0" ]]; then
        manifest "$name" "$reps" FAILED_AUDIT "$((SECONDS - t0))" "prep_s=$prep_s;exhaustions=$exh;$check_note"
        log "FAILED $name audit: $check_note"
        return 1
    fi
    manifest "$name" "$reps" OK "$((SECONDS - t0))" "prep_s=$prep_s;exhaustions=$exh;$check_note"
    log "end $name ($((SECONDS - t0)) s; prep=${prep_s}s; $check_note)"
}

# prep_run <name> <run_eval args...>: keygen + preprocessing only.
prep_run() {
    local name=$1; shift
    local t0=$SECONDS
    log "start $name: $*"
    mkdir -p "$OUT/$name"
    "$C/scripts/run_eval.sh" --build-dir "$BD" --results-dir "$OUT/$name" --append \
        --raw-dir "$OUT/$name/raw" --keygen-repeats 1 --skip-sign --bw-model "$BW_MODEL" "$@" \
        > "$OUT/$name.log" 2>&1 || { manifest "$name" 1 FAILED "$((SECONDS - t0))" "see log"; log "FAILED $name (see $name.log)"; return 1; }
    manifest "$name" 1 OK "$((SECONDS - t0))" ""
    log "end $name ($((SECONDS - t0)) s)"
}
