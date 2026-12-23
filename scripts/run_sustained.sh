#!/usr/bin/env bash
# Sustained signing on one host: every party runs S signing instances
# (lanes), each made of one online process (open-loop Poisson arrivals or
# closed loop) and P preprocessing worker processes that refill the
# instance's presignature pool through a spool directory. All processes of
# one party share one emulated network interface (--nic-shared) and, with
# --cores-per-party, one fixed set of CPU cores (taskset).
#
# Output directory layout:
#   meta.json                 run parameters
#   party_<i>_l<l>.req.csv    per-request rows of lane l at party i
#   party_<i>_l<l>.pool.csv   pool-level events of lane l at party i
#   party_<i>_l<l>_w<w>.batch.csv  per-batch rows of worker w
#   *.err                     non-empty stderr logs only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${REPO_ROOT}/build"
PARAM=65
N=3
T=""
LANES=2
WORKERS=2
CORES=0
CORE_LIST=""
B=""
K=""
TARGET=""
WARMUP=""
RATE=0
DURATION=60
REPEATS=20
PROFILE=balanced
RELEASE=all
BW=1000
MATRIX="${REPO_ROOT}/scripts/wan/aws7_rtt.csv"
NO_WAN=0
OUT=""
SEED=1
DEALER_SEED=""
PREP_SEED=""
KEEP_SIGS=0
SCRATCH=""
PORT_BASE=""
PRIVATE_NIC=0
ONLINE_PRIO=1
NICE=0

usage() {
    cat >&2 <<EOF
Usage: $0 -o <out_dir> [options]
  --build-dir <dir>        build directory (default: build)
  -p <44|65|87>            parameter set (default: 65)
  -n <parties>             number of parties (default: 3); -t <t> threshold
  --lanes <S>              signing instances per party (default: 2)
  --workers <P>            preprocessing workers per instance (default: 2)
  --cores-per-party <c>    pin each party to c physical cores and set
                           SIEVE_PREP_THREADS=c (default: no pinning)
  --core-list <list>       CPUs to draw the per-party sets from (default:
                           one logical CPU per physical core of the mask)
  -B <batch>               preprocessing batch (default: 31/23/18)
  -K <attempts>            online wave size (default: 9/11/8)
  --pool-target <H>        pool target per instance (default: (P + 1) * B)
  --warmup <W>             presignatures per instance before the first
                           arrival (default: pool target)
  --rate <req/s>           total offered rate over all instances; 0 means
                           closed loop with --repeats requests per instance
  --duration <s>           arrival window in seconds (default: 60)
  --repeats <r>            closed-loop requests per instance (default: 20)
  --profile <name>         online scheduling profile (default: balanced)
  --release <all|leader>   all-to-all or leader-only release (default: all)
  --bandwidth <Mbit/s>     per-party interface rate (default: 1000)
  --wan-matrix <csv>       RTT matrix (default: seven-region matrix)
  --no-wan                 no delay and no bandwidth limit
  --seed <u64>             arrival seed (default: 1)
  --dealer-seed <u64>      deterministic dealer key (default: random)
  --prep-seed <u64>        deterministic preprocessing randomness; only
                           valid with one worker per instance
  --keep-sigs              keep the signature files
  --nice-workers <k>       run the workers at nice level k, so online
                           requests take precedence on the cores (default 0)
  --port-base <p>          first loopback port to try (default: a value
                           derived from the output path); ports are taken
                           below the ephemeral range, so outgoing
                           connections never hold them
  --private-nic            give every mesh its own interface queues
                           (comparison only)
  --online-priority        online meshes bypass the shared egress queue:
                           online frames never wait behind preprocessing
                           frames (strict priority for online traffic; the
                           online bytes are below 1% of the total; default)
  --online-fifo            online and preprocessing frames share one FIFO
                           egress queue per party (comparison only)
  --scratch <dir>          node-local directory for the spool, interface
                           and gate files (default: <out_dir>/run)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    -p) PARAM="$2"; shift 2 ;;
    -n) N="$2"; shift 2 ;;
    -t) T="$2"; shift 2 ;;
    --lanes) LANES="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --cores-per-party) CORES="$2"; shift 2 ;;
    --core-list) CORE_LIST="$2"; shift 2 ;;
    -B) B="$2"; shift 2 ;;
    -K) K="$2"; shift 2 ;;
    --pool-target) TARGET="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --release) RELEASE="$2"; shift 2 ;;
    --bandwidth) BW="$2"; shift 2 ;;
    --wan-matrix) MATRIX="$2"; shift 2 ;;
    --no-wan) NO_WAN=1; shift ;;
    -o) OUT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dealer-seed) DEALER_SEED="$2"; shift 2 ;;
    --prep-seed) PREP_SEED="$2"; shift 2 ;;
    --keep-sigs) KEEP_SIGS=1; shift ;;
    --scratch) SCRATCH="$2"; shift 2 ;;
    --port-base) PORT_BASE="$2"; shift 2 ;;
    --private-nic) PRIVATE_NIC=1; shift ;;
    --online-priority) ONLINE_PRIO=1; shift ;;
    --online-fifo) ONLINE_PRIO=0; shift ;;
    --nice-workers) NICE="$2"; shift 2 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown option $1" >&2; usage; exit 1 ;;
    esac
done
[[ -n $OUT ]] || { usage; exit 1; }
[[ -z $T ]] && T=$(((N - 1) / 2))
case $PARAM in
44) : "${B:=31}" "${K:=9}"; SIGB=2420 ;;
65) : "${B:=23}" "${K:=11}"; SIGB=3309 ;;
87) : "${B:=18}" "${K:=8}"; SIGB=4627 ;;
*) echo "bad -p" >&2; exit 1 ;;
esac
: "${TARGET:=$(((WORKERS + 1) * B))}"
: "${WARMUP:=$TARGET}"
if [[ -n $PREP_SEED && $WORKERS -ne 1 ]]; then
    echo "--prep-seed needs --workers 1" >&2; exit 1
fi
PARTY="${BUILD_DIR}/sieve_party_${PARAM}"
DEALER="${BUILD_DIR}/sieve_dealer_${PARAM}"

rm -rf "$OUT"
RUN="${SCRATCH:-$OUT/run}"
SPOOL="$RUN/spool"
rm -rf "$RUN"
mkdir -p "$OUT/key" "$SPOOL" "$RUN"

# Per-party core sets.
declare -a PSET
if ((CORES > 0)); then
    if [[ -z $CORE_LIST ]]; then
        CORE_LIST=$(python3 - <<'PY'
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
print(",".join(str(c) for c in (seen.values() if seen else sorted(allowed))))
PY
)
    fi
    IFS=, read -r -a CL <<<"$CORE_LIST"
    if ((${#CL[@]} < N * CORES)); then
        echo "need $((N * CORES)) cores, have ${#CL[@]}" >&2; exit 1
    fi
    for ((i = 1; i <= N; i++)); do
        PSET[$i]=$(IFS=,; echo "${CL[*]:$(((i - 1) * CORES)):$CORES}")
    done
fi

# Fresh port sets: one mesh per online lane and per worker.
NMESH=$((LANES * (WORKERS + 1)))
python3 - "$RUN" "$N" "$LANES" "$WORKERS" "${PORT_BASE:-}" "$OUT" <<'PY'
import socket, sys, zlib
run, n, lanes, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
lo, hi = 10000, 32000
base = int(sys.argv[5]) if sys.argv[5] else lo + zlib.crc32(sys.argv[6].encode()) % (hi - lo)
socks = []
nxt = [base]
def take():
    while True:
        p = nxt[0]
        nxt[0] = lo if p + 1 >= hi else p + 1
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
        except OSError:
            s.close()
            continue
        socks.append(s)
        return p
def conf(path):
    ports = [take() for _ in range(n)]
    with open(path, "w") as fp:
        for i, p in enumerate(ports, 1):
            fp.write(f"{i} 127.0.0.1 {p}\n")
for l in range(lanes):
    conf(f"{run}/online_l{l}.conf")
    for w in range(workers):
        conf(f"{run}/prep_l{l}_w{w}.conf")
for s in socks: s.close()
PY

dargs=(-n "$N" -t "$T" -K 1 --out-dir "$OUT/key" -q)
[[ -n $DEALER_SEED ]] && dargs+=(--seed "$DEALER_SEED")
"$DEALER" "${dargs[@]}" >"$OUT/key/dealer.log" 2>&1

NET=()
if ((NO_WAN == 0)); then
    NET=(--wan-matrix "$MATRIX" --bandwidth "$BW" --jitter 0 --bw-model nic)
fi
LANE_RATE=$(python3 -c "print(${RATE}/${LANES})")

cat >"$OUT/meta.json" <<EOF
{"param":$PARAM,"n":$N,"t":$T,"lanes":$LANES,"workers":$WORKERS,"cores_per_party":$CORES,"B":$B,"K":$K,"pool_target":$TARGET,"warmup":$WARMUP,"rate":$RATE,"lane_rate":$LANE_RATE,"duration_s":$DURATION,"repeats":$REPEATS,"nice_workers":$NICE,"online_priority":$ONLINE_PRIO,"private_nic":$PRIVATE_NIC,"profile":"$PROFILE","release":"$RELEASE","bandwidth_mbps":$([[ $NO_WAN == 1 ]] && echo 0 || echo "$BW"),"wan":$((1 - NO_WAN)),"seed":$SEED,"date":"$(date -Is)","host_cpus":"$(nproc)"}
EOF

pin() {  # pin <party> cmd...: exec, so that $! of `pin ... &` is the party
    if ((CORES > 0)); then
        exec taskset -c "${PSET[$1]}" "${@:2}"
    else
        exec "${@:2}"
    fi
}

WPIDS=()
OPIDS=()
for ((i = 1; i <= N; i++)); do
    rm -f "$RUN/nic_$i"
    NICARG=(--nic-shared "$RUN/nic_$i")
    ((PRIVATE_NIC)) && NICARG=()
    ONICARG=("${NICARG[@]}")
    ((ONLINE_PRIO)) && ONICARG=()
    for ((l = 0; l < LANES; l++)); do
        mkdir -p "$SPOOL/p$i/l$l"
        rm -f "$RUN/gate_${i}_$l"
        for ((w = 0; w < WORKERS; w++)); do
            wargs=(--mode prep --id "$i" --config "$RUN/prep_l${l}_w$w.conf"
                --bundle "$OUT/key/party_$i.bin" -B "$B" -q
                --verify-kappa 256 --verify-levels 2
                --spool "$SPOOL/p$i/l$l" --gate "$RUN/gate_${i}_$l"
                --pool-target "$TARGET" --batch-first "$w"
                --batch-stride "$WORKERS" --lane "$l" --lanes "$LANES"
                "${NICARG[@]}"
                --sustained-log "$OUT/party_${i}_l${l}_w$w" "${NET[@]}")
            [[ -n $PREP_SEED ]] && wargs+=(--seed "$PREP_SEED")
            SIEVE_PREP_THREADS=$((CORES > 0 ? CORES : 1)) \
                pin "$i" nice -n "$NICE" "$PARTY" --insecure-plaintext "${wargs[@]}" </dev/null \
                >"$OUT/party_${i}_l${l}_w$w.out" 2>"$OUT/party_${i}_l${l}_w$w.err" &
            WPIDS+=($!)
        done
        oargs=(--mode sign --id "$i" --config "$RUN/online_l$l.conf"
            --bundle "$OUT/key/party_$i.bin" --pk "$OUT/key/pk.bin"
            --bench-reuse-pool -q -K "$K" -B "$B" --profile "$PROFILE"
            --r1-header shared --round-timeout-ms 600000
            --spool "$SPOOL/p$i/l$l" --gate "$RUN/gate_${i}_$l"
            --warmup-presigs "$WARMUP" --lane "$l" --lanes "$LANES"
            --arrival-seed "$SEED" "${ONICARG[@]}"
            --sustained-log "$OUT/party_${i}_l$l"
            --sig-out "$RUN/sigs_${i}_$l" "${NET[@]}")
        if [[ $RATE != 0 ]]; then
            oargs+=(--arrival-rate "$LANE_RATE" --duration-s "$DURATION")
        else
            oargs+=(--repeats "$REPEATS")
        fi
        [[ $RELEASE == leader ]] && oargs+=(--leader-only-r3)
        pin "$i" "$PARTY" --insecure-plaintext "${oargs[@]}" </dev/null \
            >"$OUT/party_${i}_l$l.out" 2>"$OUT/party_${i}_l$l.err" &
        OPIDS+=($!)
    done
done

fail=0
for p in "${OPIDS[@]}"; do wait "$p" || fail=1; done
# Online processes set the stop flag; idle workers exit by themselves,
# workers inside a batch whose peers have left are stopped here.
sleep 2
for p in "${WPIDS[@]}"; do kill "$p" 2>/dev/null || true; done
for p in "${WPIDS[@]}"; do wait "$p" 2>/dev/null || true; done

# Signature check: every lane wrote one signature per request; with
# all-to-all release all parties hold identical files.
for ((l = 0; l < LANES; l++)); do
    nreq=$(($(wc -l <"$OUT/party_1_l$l.req.csv") - 1))
    sz=$(stat -c %s "$RUN/sigs_1_$l" 2>/dev/null || echo 0)
    if ((sz != nreq * SIGB)); then
        echo "lane $l: $sz signature bytes for $nreq requests" >&2; fail=1
    fi
    if [[ $RELEASE == all ]]; then
        for ((i = 2; i <= N; i++)); do
            cmp -s "$RUN/sigs_1_$l" "$RUN/sigs_${i}_$l" || {
                echo "lane $l: party $i signatures differ" >&2; fail=1; }
        done
    fi
    sha256sum "$RUN/sigs_1_$l" | cut -c1-64 >"$OUT/sigs_l$l.sha256"
done
if ((KEEP_SIGS)); then
    mkdir -p "$OUT/sigs"; cp "$RUN"/sigs_* "$OUT/sigs/"
fi
rm -rf "$SPOOL" "$RUN"/sigs_* "$RUN"/nic_* "$RUN"/gate_* || true
if [[ -n $SCRATCH ]]; then mkdir -p "$OUT/run"; cp "$RUN"/*.conf "$OUT/run/"; rm -rf "$RUN" || true; fi
find "$OUT" -maxdepth 1 \( -name '*.err' -o -name '*.out' \) -size 0 -delete
exit $fail
