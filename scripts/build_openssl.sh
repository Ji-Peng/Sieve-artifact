#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download, verify, and build a pinned OpenSSL 3.5 LTS release with shared
# libraries (no docs) for post-quantum TLS 1.3 (X25519MLKEM768 + ML-DSA-65).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OPENSSL_VERSION="3.5.10"
OPENSSL_SHA256="809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03"
OPENSSL_TARBALL="openssl-${OPENSSL_VERSION}.tar.gz"
OPENSSL_URL="https://github.com/openssl/openssl/releases/download/openssl-${OPENSSL_VERSION}/${OPENSSL_TARBALL}"

BASE_DIR="${REPO_ROOT}/third_party/openssl-3.5"
PREFIX="${OPENSSL_PREFIX:-${BASE_DIR}/install}"
JOBS=""
FORCE=0

usage() {
    cat >&2 <<EOF
Usage: $0 [options]
  --prefix <dir>   Install prefix (default: third_party/openssl-3.5/install,
                   or \$OPENSSL_PREFIX if set)
  -j, --jobs <N>   Parallel build jobs (default: available CPU count)
  --force          Rebuild even if OpenSSL ${OPENSSL_VERSION} is already installed
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        -j|--jobs) JOBS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument '$1'" >&2; usage; exit 1 ;;
    esac
done

mkdir -p "$(dirname "${PREFIX}")"
PREFIX="$(cd "$(dirname "${PREFIX}")" && pwd)/$(basename "${PREFIX}")"

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=4
    fi
fi

if (( FORCE == 0 )) && [[ -x "${PREFIX}/bin/openssl" ]]; then
    EXISTING_VER="$("${PREFIX}/bin/openssl" version 2>/dev/null || true)"
    if [[ "${EXISTING_VER}" == "OpenSSL ${OPENSSL_VERSION} "* ]]; then
        echo "OpenSSL ${OPENSSL_VERSION} already installed at ${PREFIX}"
        echo "Configure CMake with: -DOPENSSL_ROOT_DIR=${PREFIX}"
        exit 0
    fi
fi

for tool in curl perl make tar sha256sum; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "Error: required build tool not found: ${tool}" >&2
        exit 1
    fi
done

WORK_DIR="${BASE_DIR}/build"
TARBALL_PATH="${BASE_DIR}/${OPENSSL_TARBALL}"
SRC_DIR="${WORK_DIR}/openssl-${OPENSSL_VERSION}"

mkdir -p "${BASE_DIR}" "${WORK_DIR}"

if [[ -f "${TARBALL_PATH}" ]]; then
    if ! echo "${OPENSSL_SHA256}  ${TARBALL_PATH}" | sha256sum -c - >/dev/null 2>&1; then
        echo "Existing tarball failed SHA-256 verification; re-downloading..." >&2
        rm -f "${TARBALL_PATH}"
    fi
fi

if [[ ! -f "${TARBALL_PATH}" ]]; then
    echo "Downloading ${OPENSSL_URL} ..."
    curl -fsSL "${OPENSSL_URL}" -o "${TARBALL_PATH}.part"
    mv "${TARBALL_PATH}.part" "${TARBALL_PATH}"
fi

echo "Verifying SHA-256 of ${OPENSSL_TARBALL} ..."
echo "${OPENSSL_SHA256}  ${TARBALL_PATH}" | sha256sum -c -

rm -rf "${SRC_DIR}"
tar -C "${WORK_DIR}" -xzf "${TARBALL_PATH}"

echo "Configuring OpenSSL ${OPENSSL_VERSION} (prefix=${PREFIX}) ..."
(
    cd "${SRC_DIR}"
    ./Configure \
        --prefix="${PREFIX}" \
        --openssldir="${PREFIX}/ssl" \
        --libdir=lib \
        shared \
        no-docs \
        "-Wl,-rpath,${PREFIX}/lib"
    make -j"${JOBS}"
    make install_sw install_ssldirs
)

echo "Installed: $("${PREFIX}/bin/openssl" version)"
echo "Configure CMake with: -DOPENSSL_ROOT_DIR=${PREFIX}"
