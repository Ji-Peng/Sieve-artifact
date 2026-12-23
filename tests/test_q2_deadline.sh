#!/usr/bin/env bash
# Quorus 2.0 signing: the per-round deadline must cover only the online
# rounds. The dealer's distribution, which the other parties wait out while
# the dealer computes, and the barrier before each request run under the
# setup deadline. A dealer that takes 300 ms per attempt, with a 100 ms
# per-round deadline, must still produce every signature (three requests,
# so the second and third distributions follow online rounds).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"
WORK_DIR="$(mktemp -d "${BUILD_DIR}/q2_deadline_tmp.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT INT TERM
SIEVE_TEST_DEALER_DELAY_MS=300 bash "${REPO_ROOT}/scripts/run_eval.sh" \
    --protocol quorus2 -p 44 -n 3 -d 0 -K 2 --sign-repeats 3 \
    --round-timeout-ms 100 --no-pin \
    --build-dir "${BUILD_DIR}" --results-dir "${WORK_DIR}/res" \
    --raw-dir "${WORK_DIR}/raw" > "${WORK_DIR}/log.txt" 2>&1 || {
    cat "${WORK_DIR}/log.txt" >&2
    echo "test_q2_deadline: FAIL" >&2
    exit 1
}
echo "test_q2_deadline: PASS"
