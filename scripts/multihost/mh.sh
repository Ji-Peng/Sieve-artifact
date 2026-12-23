#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Multi-host evaluation runner for Sieve, Quorus 2.0, Beskar, and Mithril.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/mh_driver.py" "$@"
