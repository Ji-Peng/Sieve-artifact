#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Non-container dependency checker and rootless setup guide for shared servers
# or workstations where Docker is unavailable.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MISSING_REQ=0
MISSING_OPT=0

echo "=== Sieve Artifact Dependency Check ==="

check_cmd() {
    local cmd="$1" label="$2" req="$3"
    if command -v "${cmd}" >/dev/null 2>&1; then
        local ver
        ver="$("${cmd}" --version 2>&1 | head -n 1 || true)"
        printf "  [OK]      %-18s (%s)\n" "${label}" "${ver}"
        return 0
    else
        if [[ "${req}" == "req" ]]; then
            printf "  [MISSING] %-18s (REQUIRED)\n" "${label}"
            MISSING_REQ=$(( MISSING_REQ + 1 ))
        else
            printf "  [MISSING] %-18s (optional)\n" "${label}"
            MISSING_OPT=$(( MISSING_OPT + 1 ))
        fi
        return 1
    fi
}

# C11 compiler check (also warn about GCC 15 AVX-512 inline-asm register allocator regression).
CC_CMD="${CC:-cc}"
if command -v "${CC_CMD}" >/dev/null 2>&1; then
    CC_VER="$("${CC_CMD}" --version 2>&1 | head -n 1)"
    printf "  [OK]      %-18s (%s)\n" "C11 compiler" "${CC_VER}"
    if "${CC_CMD}" -dM -E - </dev/null 2>/dev/null | grep -q '^#define __GNUC__ 15$' && \
       ! "${CC_CMD}" -dM -E - </dev/null 2>/dev/null | grep -q '__clang__'; then
        echo "  [INFO]    GCC 15 detected: CMakeLists.txt automatically enables SIEVE_GCC15_AUTOVEC_256=ON"
        echo "            (-mprefer-vector-width=256 for auto-vectorized loops; hand-written AVX-512 stays 512-bit)."
    fi
else
    printf "  [MISSING] %-18s (REQUIRED: gcc 11-14/16+ or clang 15+)\n" "C11 compiler"
    MISSING_REQ=$(( MISSING_REQ + 1 ))
fi

check_cmd cmake "CMake (>= 3.16)" req || true
check_cmd python3 "Python (>= 3.8)" req || true
check_cmd curl "curl" opt || true
check_cmd git "git" opt || true
check_cmd taskset "taskset (util-linux)" opt || true
if command -v valgrind >/dev/null 2>&1 && printf '#include <valgrind/memcheck.h>\n' | "${CC_CMD}" -E -x c - >/dev/null 2>&1; then
    VG_VER="$(valgrind --version 2>&1 | head -n 1 || true)"
    printf "  [OK]      %-18s (%s + memcheck.h)\n" "Valgrind" "${VG_VER}"
else
    printf "  [MISSING] %-18s (optional: enables SIEVE_CT_TEST=ON constant-time taint test)\n" "Valgrind"
    MISSING_OPT=$(( MISSING_OPT + 1 ))
fi

if [[ -x /usr/bin/time ]]; then
    printf "  [OK]      %-18s (/usr/bin/time)\n" "GNU time"
else
    printf "  [MISSING] %-18s (optional: records per-party peak RSS)\n" "GNU time"
    MISSING_OPT=$(( MISSING_OPT + 1 ))
fi

# Go (>= 1.25.7) — baselines/fetch.sh installs Go 1.26.11 locally if missing.
export PATH="${REPO_ROOT}/baselines/go/bin:${PATH}"
if command -v go >/dev/null 2>&1; then
    GO_VER="$(go version 2>/dev/null || true)"
    printf "  [OK]      %-18s (%s)\n" "Go toolchain" "${GO_VER}"
else
    printf "  [INFO]    %-18s (not in PATH; ./baselines/fetch.sh downloads Go 1.26.11 locally)\n" "Go toolchain"
fi

# LaTeX (latexmk + tabularray + pgfplots)
if command -v latexmk >/dev/null 2>&1 && command -v kpsewhich >/dev/null 2>&1; then
    if kpsewhich tabularray.sty >/dev/null 2>&1 && kpsewhich pgfplots.sty >/dev/null 2>&1; then
        printf "  [OK]      %-18s (latexmk + tabularray + pgfplots)\n" "TeX Live"
    else
        printf "  [MISSING] %-18s (latexmk found, missing tabularray.sty or pgfplots.sty)\n" "TeX packages"
        MISSING_OPT=$(( MISSING_OPT + 1 ))
    fi
else
    printf "  [MISSING] %-18s (optional: needed to compile results/repro.pdf; CSV/TeX still generated)\n" "latexmk / TeX"
    MISSING_OPT=$(( MISSING_OPT + 1 ))
fi

if command -v pdfinfo >/dev/null 2>&1; then
    PDFINFO_VER="$(pdfinfo -v 2>&1 | head -n 1 || true)"
    printf "  [OK]      %-18s (%s)\n" "pdfinfo (poppler)" "${PDFINFO_VER}"
else
    printf "  [MISSING] %-18s (optional)\n" "pdfinfo (poppler)"
    MISSING_OPT=$(( MISSING_OPT + 1 ))
fi

echo ""
if (( MISSING_REQ > 0 )); then
    cat <<'EOF'
Required tools are missing (or an unsupported compiler is active).

Ubuntu / Debian (with root):
  sudo apt-get update && sudo apt-get install -y \
      build-essential gcc-13 cmake ninja-build python3 git curl ca-certificates \
      util-linux time poppler-utils latexmk texlive-latex-extra \
      texlive-pictures texlive-fonts-recommended

Without root on a shared Linux server:
  1. Compiler / CMake / Python: load environment modules if available (e.g., module load gcc/13 cmake python),
     or use a user-space conda/micromamba prefix.
  2. Go 1.26.11 (for Beskar and Mithril): installed automatically without root into baselines/go/ by:
       ./baselines/fetch.sh
  3. TeX Live (for compiling results/repro.pdf): install minimal user-space TeX Live with install-tl
     (--no-doc-install --no-src-install --scheme=basic) and:
       tlmgr install latexmk tabularray ninecolors pgfplots environ trimspaces etoolbox
     Without TeX, scripts/reproduce.sh still generates all CSVs, results/check_report.md, and results/repro.tex.
EOF
    exit 1
fi

echo "Environment ready for ./scripts/reproduce.sh (--smoke, --quick, or --full)."
if (( MISSING_OPT > 0 )); then
    echo "(${MISSING_OPT} optional tool(s) missing; run './baselines/fetch.sh' to bootstrap Go 1.26.11 without root.)"
fi
