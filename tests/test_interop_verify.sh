#!/usr/bin/env bash
# Export threshold-produced signatures from sieve_party_{44,65,87} across all
# three FIPS 204 parameter sets and verify them offline with independent
# ML-DSA verifiers (never accessing the network):
#   1. Standalone pure-Python FIPS 204 Algorithm 3 verifier
#      (tests/fips204_ref_verifier.py).
#   2. Cryspen libcrux-ml-dsa Rust verifier (tools/mldsa_verify_rs) via
#      `cargo run --offline` when cargo and cached crates are available.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"

WORK_DIR="$(mktemp -d "${BUILD_DIR}/interop_verify_tmp.XXXXXX")"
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

HAVE_LIBCRUX=0
RS_BIN=""
if command -v cargo >/dev/null 2>&1; then
    RS_WORK="${WORK_DIR}/rs_verify"
    mkdir -p "${RS_WORK}/src"
    cp "${REPO_ROOT}/tools/mldsa_verify_rs/Cargo.toml" "${RS_WORK}/Cargo.toml"
    cp "${REPO_ROOT}/tools/mldsa_verify_rs/src/main.rs" "${RS_WORK}/src/main.rs"
    if cargo build --offline --manifest-path "${RS_WORK}/Cargo.toml" >/dev/null 2>&1; then
        TARGET_BASE="${CARGO_TARGET_DIR:-${RS_WORK}/target}"
        if [[ -x "${TARGET_BASE}/debug/sieve_mldsa_verify_rs" ]]; then
            RS_BIN="${TARGET_BASE}/debug/sieve_mldsa_verify_rs"
            HAVE_LIBCRUX=1
        fi
    fi
fi

for param in 44 65 87; do
    DEALER_BIN="${BUILD_DIR}/sieve_dealer_${param}"
    PARTY_BIN="${BUILD_DIR}/sieve_party_${param}"
    if [[ ! -x "${DEALER_BIN}" || ! -x "${PARTY_BIN}" ]]; then
        echo "Error: missing ${DEALER_BIN} or ${PARTY_BIN}" >&2
        exit 1
    fi

    SUB="${WORK_DIR}/p${param}"
    mkdir -p "${SUB}"

    read -r -a PORTS < <(python3 - <<'PY'
import socket
socks, ports = [], []
for _ in range(3):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks:
    s.close()
print(" ".join(ports))
PY
    )

    CFG="${SUB}/peers.conf"
    {
        echo "1 127.0.0.1 ${PORTS[0]}"
        echo "2 127.0.0.1 ${PORTS[1]}"
        echo "3 127.0.0.1 ${PORTS[2]}"
    } > "${CFG}"

    MSG_FILE="${SUB}/msg.bin"
    printf "Sieve threshold ML-DSA-%d independent interoperability check" "${param}" > "${MSG_FILE}"

    "${DEALER_BIN}" -n 3 -t 1 -K 64 --config "${CFG}" --out-dir "${SUB}" --seed "$(( 9000 + param ))" -q

    PIDS=()
    for id in 1 2 3; do
        "${PARTY_BIN}" --insecure-plaintext \
            --id "${id}" \
            --config "${CFG}" \
            --bundle "${SUB}/party_${id}.bin" \
            --pk "${SUB}/pk.bin" \
            --journal "${SUB}/party_${id}.journal" --journal-first-use \
            --msg-file "${MSG_FILE}" \
            --repeats 1 \
            --sig-out "${SUB}/party_${id}.sig" \
            -q &
        PIDS+=("$!")
    done

    FAIL=0
    for pid in "${PIDS[@]}"; do
        if ! wait "${pid}"; then
            FAIL=1
        fi
    done
    PIDS=()

    if (( FAIL != 0 )); then
        echo "Error: sieve_party_${param} failed" >&2
        exit 1
    fi

    cmp -s "${SUB}/party_1.sig" "${SUB}/party_2.sig"
    cmp -s "${SUB}/party_1.sig" "${SUB}/party_3.sig"

    python3 "${REPO_ROOT}/tests/fips204_ref_verifier.py" \
        "${param}" "${SUB}/pk.bin" "${SUB}/party_1.sig" "${MSG_FILE}"

    if (( HAVE_LIBCRUX == 1 )); then
        "${RS_BIN}" "${param}" "${SUB}/pk.bin" "${SUB}/party_1.sig" "${MSG_FILE}"
        echo "  ML-DSA-${param}: threshold sig verified by Python FIPS 204 ref + libcrux-ml-dsa (offline)"
    else
        echo "  ML-DSA-${param}: threshold sig verified by Python FIPS 204 ref (offline)"
    fi
done

echo "test_interop_verify: PASS (libcrux_offline=${HAVE_LIBCRUX})"
