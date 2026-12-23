#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Idempotent fetcher and builder for external public threshold ML-DSA baselines:
#   - Beskar (skolby/Beskar-Threshold-ML-DSA @ ae6a645099c0bc6aeb45c801d1206f717a5d59c4)
#   - Mithril (Threshold-ML-DSA/Threshold-ML-DSA @ 66e269e75dd8f5d722675a3d276a1aedc58bc4ef)
# Installs Go 1.26.11 into baselines/go/ without root privileges when needed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BESKAR_REPO="https://github.com/skolby/Beskar-Threshold-ML-DSA"
BESKAR_COMMIT="ae6a645099c0bc6aeb45c801d1206f717a5d59c4"
BESKAR_TGZ_URL="https://codeload.github.com/skolby/Beskar-Threshold-ML-DSA/tar.gz/${BESKAR_COMMIT}"
BESKAR_TGZ_SHA256="65a60631d1a94a02c0ab1b589ac760c6cc572e042ef3c05e9a5db3659eeff4e8"

MITHRIL_REPO="https://github.com/Threshold-ML-DSA/Threshold-ML-DSA"
MITHRIL_COMMIT="66e269e75dd8f5d722675a3d276a1aedc58bc4ef"
MITHRIL_TGZ_URL="https://codeload.github.com/Threshold-ML-DSA/Threshold-ML-DSA/tar.gz/${MITHRIL_COMMIT}"
MITHRIL_TGZ_SHA256="3fb0409074d93949e4aec10379a8ca9ad729683c3d40c0b83f2835877159f450"

GO_VERSION="1.26.11"
GO_AMD64_SHA256="9849f4e04ee35303714e34fbc3ac8ab44ea3e448a95aa182f91e3b9b79c710ec"
GO_ARM64_SHA256="6c2f29b458b5add0835f18b776f69c8881a6d88428f1484a6da55755e620757e"

BESKAR_DIR="${SCRIPT_DIR}/beskar"
MITHRIL_DIR="${SCRIPT_DIR}/mithril"
GO_DIR="${SCRIPT_DIR}/go"
MODCACHE_DIR="${SCRIPT_DIR}/.gomodcache"
BUILD_INFO="${SCRIPT_DIR}/build-info.txt"

VERIFY_ONLY=0
FORCE_TARBALL=0
ONLY="all"

usage() {
    cat >&2 <<EOF
Usage: $0 [options]
  --verify                Verify existing baseline checkouts and binaries without downloading
  --tarball               Force checksummed tarball download instead of git clone
  --only <all|beskar|mithril>  Fetch/build only the selected baseline (default: all)
  --src-dir <dir>         Target directory for beskar/, mithril/, go/ (default: baselines/)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) VERIFY_ONLY=1; shift ;;
        --tarball) FORCE_TARBALL=1; shift ;;
        --only) ONLY="$2"; shift 2 ;;
        --src-dir)
            BESKAR_DIR="$2/beskar"
            MITHRIL_DIR="$2/mithril"
            GO_DIR="$2/go"
            MODCACHE_DIR="$2/.gomodcache"
            BUILD_INFO="$2/build-info.txt"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument '$1'" >&2; usage; exit 1 ;;
    esac
done

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

download_checked() {
    local url="$1" dest="$2" expected_sha="$3"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "${url}" -o "${dest}"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "${dest}" "${url}"
    else
        python3 - "${url}" "${dest}" <<'PY'
import sys, urllib.request
urllib.request.urlretrieve(sys.argv[1], sys.argv[2])
PY
    fi
    local actual_sha
    actual_sha="$(sha256_file "${dest}")"
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
        echo "Error: SHA-256 mismatch for ${url}" >&2
        echo "  expected: ${expected_sha}" >&2
        echo "  actual:   ${actual_sha}" >&2
        rm -f "${dest}"
        exit 1
    fi
}

go_version_ok() {
    local gobin="$1"
    if [[ ! -x "${gobin}" ]]; then
        return 1
    fi
    local ver_raw
    ver_raw="$("${gobin}" version 2>/dev/null | awk '{print $3}' | sed 's/^go//')"
    python3 - "${ver_raw}" <<'PY'
import sys
parts = []
for tok in sys.argv[1].split("."):
    digits = "".join(c for c in tok if c.isdigit())
    parts.append(int(digits) if digits else 0)
while len(parts) < 3:
    parts.append(0)
sys.exit(0 if tuple(parts[:3]) >= (1, 25, 7) else 1)
PY
}

ensure_go() {
    if go_version_ok "${GO_DIR}/bin/go"; then
        export PATH="${GO_DIR}/bin:${PATH}"
        return 0
    fi
    local sys_go
    sys_go="$(command -v go 2>/dev/null || true)"
    if [[ -n "${sys_go}" ]] && go_version_ok "${sys_go}"; then
        return 0
    fi
    if (( VERIFY_ONLY == 1 )); then
        echo "Error: Go >= 1.25.7 not found in ${GO_DIR}/bin/go or PATH" >&2
        exit 1
    fi

    local arch go_arch expected_sha
    arch="$(uname -m)"
    case "${arch}" in
        x86_64|amd64) go_arch="amd64"; expected_sha="${GO_AMD64_SHA256}" ;;
        aarch64|arm64) go_arch="arm64"; expected_sha="${GO_ARM64_SHA256}" ;;
        *) echo "Error: unsupported architecture '${arch}' for Go binary install" >&2; exit 1 ;;
    esac

    local url="https://go.dev/dl/go${GO_VERSION}.linux-${go_arch}.tar.gz"
    local tmp_tgz
    tmp_tgz="$(mktemp "${SCRIPT_DIR}/go_dl.XXXXXX.tar.gz")"
    echo "Downloading Go ${GO_VERSION} (${go_arch})..."
    download_checked "${url}" "${tmp_tgz}" "${expected_sha}"
    rm -rf "${GO_DIR}"
    mkdir -p "$(dirname "${GO_DIR}")"
    tar -C "$(dirname "${GO_DIR}")" -xzf "${tmp_tgz}"
    rm -f "${tmp_tgz}"
    export PATH="${GO_DIR}/bin:${PATH}"
    if ! go_version_ok "${GO_DIR}/bin/go"; then
        echo "Error: installed Go binary failed version check" >&2
        exit 1
    fi
}

fetch_repo_at_commit() {
    local name="$1" repo_url="$2" commit="$3" tgz_url="$4" tgz_sha="$5" dest_dir="$6"
    if [[ -d "${dest_dir}" ]]; then
        if [[ -d "${dest_dir}/.git" ]]; then
            local head_rev
            head_rev="$(git -C "${dest_dir}" rev-parse HEAD)"
            if [[ "${head_rev}" != "${commit}" ]]; then
                echo "Error: ${name} at ${dest_dir} is at ${head_rev}, expected ${commit}" >&2
                exit 1
            fi
            return 0
        elif [[ -f "${dest_dir}/.pinned_commit" ]]; then
            if [[ "$(cat "${dest_dir}/.pinned_commit")" == "${commit}" ]]; then
                return 0
            fi
        fi
    fi

    if (( VERIFY_ONLY == 1 )); then
        echo "Error: ${name} checkout missing at ${dest_dir}" >&2
        exit 1
    fi

    rm -rf "${dest_dir}"
    mkdir -p "$(dirname "${dest_dir}")"
    if (( FORCE_TARBALL == 0 )) && command -v git >/dev/null 2>&1; then
        echo "Cloning ${name} (${commit:0:7})..."
        if git clone --quiet "${repo_url}" "${dest_dir}" 2>/dev/null; then
            git -C "${dest_dir}" checkout --quiet "${commit}"
            local actual_rev
            actual_rev="$(git -C "${dest_dir}" rev-parse HEAD)"
            if [[ "${actual_rev}" != "${commit}" ]]; then
                echo "Error: ${name} HEAD ${actual_rev} != ${commit}" >&2
                exit 1
            fi
            return 0
        fi
        echo "git clone failed; falling back to checksummed archive..."
        rm -rf "${dest_dir}"
    fi

    local tmp_tgz tmp_extract
    tmp_tgz="$(mktemp "${SCRIPT_DIR}/${name}_dl.XXXXXX.tar.gz")"
    tmp_extract="$(mktemp -d "${SCRIPT_DIR}/${name}_ex.XXXXXX")"
    echo "Downloading ${name} archive (${commit:0:7})..."
    download_checked "${tgz_url}" "${tmp_tgz}" "${tgz_sha}"
    tar -C "${tmp_extract}" -xzf "${tmp_tgz}"
    rm -f "${tmp_tgz}"
    local inner_dir
    inner_dir="$(find "${tmp_extract}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    mv "${inner_dir}" "${dest_dir}"
    rmdir "${tmp_extract}"
    echo "${commit}" > "${dest_dir}/.pinned_commit"
}

apply_beskar_patch() {
    if [[ -f "${BESKAR_DIR}/src/network/wan.go" ]]; then
        return 0
    fi
    if (( VERIFY_ONLY == 1 )); then
        echo "Error: beskar.patch has not been applied to ${BESKAR_DIR}" >&2
        exit 1
    fi
    echo "Applying beskar.patch..."
    if [[ -d "${BESKAR_DIR}/.git" ]] && command -v git >/dev/null 2>&1; then
        git -C "${BESKAR_DIR}" apply --check "${SCRIPT_DIR}/beskar.patch"
        git -C "${BESKAR_DIR}" apply "${SCRIPT_DIR}/beskar.patch"
    else
        (cd "${BESKAR_DIR}" && patch -p1 --forward < "${SCRIPT_DIR}/beskar.patch")
    fi
    if [[ ! -f "${BESKAR_DIR}/src/network/wan.go" ]]; then
        echo "Error: beskar.patch failed to create src/network/wan.go" >&2
        exit 1
    fi
}

install_mithril_driver() {
    local dst="${MITHRIL_DIR}/threshold-mldsa-bench/cmd/netbench/main.go"
    if [[ -f "${dst}" ]] && cmp -s "${SCRIPT_DIR}/mithril-netbench/main.go" "${dst}"; then
        return 0
    fi
    if (( VERIFY_ONLY == 1 )); then
        echo "Error: Mithril netbench driver missing or out of date at ${dst}" >&2
        exit 1
    fi
    mkdir -p "$(dirname "${dst}")"
    cp "${SCRIPT_DIR}/mithril-netbench/main.go" "${dst}"
    rm -f "${MITHRIL_DIR}/threshold-mldsa-bench/netbench"
}

detect_goamd64() {
    if [[ "$(uname -m)" != "x86_64" && "$(uname -m)" != "amd64" ]]; then
        echo ""
        return 0
    fi
    if grep -qi "avx2" /proc/cpuinfo 2>/dev/null && grep -qi "bmi2" /proc/cpuinfo 2>/dev/null; then
        echo "v3"
    else
        echo "v1"
    fi
}

ensure_go
export GOTOOLCHAIN=local
export GOFLAGS="-mod=readonly"
export GOMODCACHE="${MODCACHE_DIR}"
mkdir -p "${MODCACHE_DIR}"

GO_AMD64_LEVEL="${GOAMD64:-$(detect_goamd64)}"

if [[ "${ONLY}" == "all" || "${ONLY}" == "beskar" ]]; then
    fetch_repo_at_commit "beskar" "${BESKAR_REPO}" "${BESKAR_COMMIT}" \
        "${BESKAR_TGZ_URL}" "${BESKAR_TGZ_SHA256}" "${BESKAR_DIR}"
    apply_beskar_patch
    if (( VERIFY_ONLY == 1 )); then
        if [[ ! -x "${BESKAR_DIR}/tmldsa" ]]; then
            echo "Error: Beskar binary missing at ${BESKAR_DIR}/tmldsa" >&2
            exit 1
        fi
    elif [[ ! -x "${BESKAR_DIR}/tmldsa" ]]; then
        echo "Building Beskar (CGO_ENABLED=0 ${GO_AMD64_LEVEL:+GOAMD64=${GO_AMD64_LEVEL}})..."
        if [[ -n "${GO_AMD64_LEVEL}" ]]; then
            (cd "${BESKAR_DIR}" && CGO_ENABLED=0 GOAMD64="${GO_AMD64_LEVEL}" go build -trimpath -o ./tmldsa ./src/network/cmd/)
        else
            (cd "${BESKAR_DIR}" && CGO_ENABLED=0 go build -trimpath -o ./tmldsa ./src/network/cmd/)
        fi
    fi
fi

if [[ "${ONLY}" == "all" || "${ONLY}" == "mithril" ]]; then
    fetch_repo_at_commit "mithril" "${MITHRIL_REPO}" "${MITHRIL_COMMIT}" \
        "${MITHRIL_TGZ_URL}" "${MITHRIL_TGZ_SHA256}" "${MITHRIL_DIR}"
    install_mithril_driver
    if (( VERIFY_ONLY == 1 )); then
        if [[ ! -x "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" ]]; then
            echo "Error: Mithril netbench binary missing at ${MITHRIL_DIR}/threshold-mldsa-bench/netbench" >&2
            exit 1
        fi
    elif [[ ! -x "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" ]]; then
        echo "Building Mithril netbench (CGO_ENABLED=0 ${GO_AMD64_LEVEL:+GOAMD64=${GO_AMD64_LEVEL}})..."
        if [[ -n "${GO_AMD64_LEVEL}" ]]; then
            (cd "${MITHRIL_DIR}/threshold-mldsa-bench" && CGO_ENABLED=0 GOAMD64="${GO_AMD64_LEVEL}" go build -trimpath -o ./netbench ./cmd/netbench)
        else
            (cd "${MITHRIL_DIR}/threshold-mldsa-bench" && CGO_ENABLED=0 go build -trimpath -o ./netbench ./cmd/netbench)
        fi
    fi
fi

if (( VERIFY_ONLY == 0 )); then
    BESKAR_BIN_SHA="not_built"
    MITHRIL_BIN_SHA="not_built"
    if [[ -f "${BESKAR_DIR}/tmldsa" ]]; then
        BESKAR_BIN_SHA="$(sha256_file "${BESKAR_DIR}/tmldsa")"
    fi
    if [[ -f "${MITHRIL_DIR}/threshold-mldsa-bench/netbench" ]]; then
        MITHRIL_BIN_SHA="$(sha256_file "${MITHRIL_DIR}/threshold-mldsa-bench/netbench")"
    fi
    cat > "${BUILD_INFO}" <<EOF
UTC_DATE: $(date -u +%Y-%m-%dT%H:%M:%SZ)
GO_VERSION: $(go version)
GOFLAGS: -mod=readonly -trimpath
CGO_ENABLED: 0
GOAMD64: ${GO_AMD64_LEVEL:-default}
BESKAR_COMMIT: ${BESKAR_COMMIT}
BESKAR_PATCH_SHA256: $(sha256_file "${SCRIPT_DIR}/beskar.patch")
BESKAR_BINARY_SHA256: ${BESKAR_BIN_SHA}
MITHRIL_COMMIT: ${MITHRIL_COMMIT}
MITHRIL_DRIVER_SHA256: $(sha256_file "${SCRIPT_DIR}/mithril-netbench/main.go")
MITHRIL_BINARY_SHA256: ${MITHRIL_BIN_SHA}
EOF
fi

echo "Baselines ready (Beskar=${BESKAR_COMMIT:0:7}, Mithril=${MITHRIL_COMMIT:0:7}, $(go version))"
