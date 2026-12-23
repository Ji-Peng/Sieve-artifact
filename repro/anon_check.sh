#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Scans repository files, relative paths, generated results/, and PDF metadata
# for non-anonymous, host-specific, or non-self-contained references.
#
# Usage:
#   ./repro/anon_check.sh [--patterns <external-pattern-file>] [--results-dir <dir>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PATTERN_FILE=""
RESULTS_DIR="${REPO_ROOT}/results"

usage() {
    cat >&2 <<EOF
Usage: $0 [--patterns <file>] [--results-dir <dir>]
  --patterns <file>     Newline-separated case-insensitive regex patterns (kept outside repo)
  --results-dir <dir>   Generated results directory to inspect (default: ./results)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --patterns) PATTERN_FILE="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown option '$1'" >&2; usage; exit 1 ;;
    esac
done

if [[ -n "${PATTERN_FILE}" && ! -f "${PATTERN_FILE}" ]]; then
    echo "Error: pattern file not found: ${PATTERN_FILE}" >&2
    exit 1
fi

python3 - "${REPO_ROOT}" "${RESULTS_DIR}" "${PATTERN_FILE}" <<'PY'
import os
import re
import shutil
import subprocess
import sys

repo_root, results_dir, pattern_file = sys.argv[1:4]

URL_ALLOWLIST = (
    "github.com/pq-code-package/mldsa-native",
    "github.com/openssl/openssl",
    "github.com/skolby/Beskar-Threshold-ML-DSA",
    "github.com/Threshold-ML-DSA/Threshold-ML-DSA",
    "codeload.github.com/skolby/Beskar-Threshold-ML-DSA",
    "codeload.github.com/Threshold-ML-DSA/Threshold-ML-DSA",
    "eprint.iacr.org",
    "go.dev",
    "csrc.nist.gov",
    "doi.org",
    "apache.org/licenses",
    "spdx.org/licenses",
)

GENERIC_RULES = [
    ("abs_path", re.compile(r"(/home/|/Users/|/root/|C:\\Users|~/|/tmp/|/scratch/)")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    (
        "scheduler_host",
        re.compile(
            r"\b(slurm|sbatch|srun|SLURM_\w*|squeue|hostname|node[0-9]+)\b|\.(local|lan)\b",
            re.IGNORECASE,
        ),
    ),
    ("timezone", re.compile(r"(\+08:00|\bSGT\b|Asia/)")),
    (
        "agent_trace",
        re.compile(
            r"\b(agy|claude|codex|gemini|AGENTS|milestone|mock review)\b|CLAUDE\.md|\.claude",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_id",
        re.compile(r"(\bM[0-9]+\b|\bP[0-9]+_|\bTODO\b|\bFIXME\b|\bXXX\b|\\todo\{)"),
    ),
    (
        "dev_history",
        re.compile(
            r"((optim\w*|perf\w*|revision|review|engineering)\s+round\s+[0-9]+|\(\s*round\s+[0-9]+\s*\))",
            re.IGNORECASE,
        ),
    ),
    (
        "external_doc",
        re.compile(r"(\bagent/|\bpaper/|\bdesign/|\.\./paper|\.\./agent|README_wan)"),
    ),
]

EXT_PATTERNS = []
if pattern_file:
    with open(pattern_file, encoding="utf-8") as fp:
        for idx, raw in enumerate(fp, 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            EXT_PATTERNS.append((f"ext#{idx}", re.compile(s, re.IGNORECASE)))


def collect_repo_files():
    git_dir = os.path.join(repo_root, ".git")
    if os.path.exists(git_dir):
        try:
            out = subprocess.check_output(
                ["git", "-C", repo_root, "ls-files", "--cached", "--others", "--exclude-standard"], text=True
            )
            return [f for f in out.splitlines() if f]
        except Exception:
            pass
    rels = []
    skip_prefixes = (
        ".git/",
        "build/",
        "build-",
        "results/",
        "results.old-",
        "baselines/beskar/",
        "baselines/mithril/",
        "baselines/go/",
        "baselines/.gomodcache/",
    )
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [
            d
            for d in dirs
            if d not in (".git", "__pycache__", ".gomodcache")
            and not d.startswith("build")
            and not d.startswith("results")
        ]
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, repo_root).replace("\\", "/")
            if any(rel.startswith(p) for p in skip_prefixes):
                continue
            if rel == "baselines/build-info.txt":
                continue
            rels.append(rel)
    return sorted(rels)


def collect_result_files():
    if not os.path.isdir(results_dir):
        return [], []
    text_exts = (".txt", ".md", ".csv", ".tsv", ".json", ".tex", ".dat", ".conf", ".log", ".err", ".out")
    text_files = []
    pdf_files = []
    for root, _, files in os.walk(results_dir):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            try:
                disp = "results/" + os.path.relpath(full, results_dir).replace("\\", "/")
            except ValueError:
                disp = os.path.basename(full)
            low = fn.lower()
            if low.endswith(".pdf"):
                pdf_files.append((disp, full))
            elif low.endswith(text_exts):
                text_files.append((disp, full))
    return text_files, pdf_files


hits = []


def scan_text_file(disp_path, full_path, is_self=False, is_third_party=False):
    # Check relative path itself against all rules except self.
    for tag, rx in EXT_PATTERNS:
        if rx.search(disp_path):
            hits.append(f"{disp_path}:0 [path:{tag}] path matched external pattern")
    for tag, rx in GENERIC_RULES:
        if rx.search(disp_path):
            hits.append(f"{disp_path}:0 [path:{tag}] path matched '{tag}'")

    try:
        raw = open(full_path, "rb").read()
    except OSError:
        return
    if b"\x00" in raw[:4096]:
        return
    text = raw.decode("utf-8", errors="replace")

    for lineno, line in enumerate(text.splitlines(), 1):
        for tag, rx in EXT_PATTERNS:
            m = rx.search(line)
            if m:
                hits.append(f"{disp_path}:{lineno} [{tag}] matched '{m.group(0)}'")
        if is_self:
            continue
        for tag, rx in GENERIC_RULES:
            if is_third_party and tag in ("email", "internal_id", "abs_path"):
                continue
            m = rx.search(line)
            if m:
                hits.append(f"{disp_path}:{lineno} [{tag}] matched '{m.group(0)}'")
        if not is_third_party:
            for url in re.findall(r"https?://[^\s)\]>\"'`]+", line):
                if not any(allowed in url for allowed in URL_ALLOWLIST):
                    hits.append(f"{disp_path}:{lineno} [url] unapproved URL '{url}'")


repo_files = collect_repo_files()
for rel in repo_files:
    full = os.path.join(repo_root, rel)
    scan_text_file(
        rel,
        full,
        is_self=(rel == "repro/anon_check.sh"),
        is_third_party=rel.startswith("third_party/"),
    )

res_texts, res_pdfs = collect_result_files()
for disp, full in res_texts:
    scan_text_file(disp, full, is_self=False, is_third_party=False)

if shutil.which("pdfinfo"):
    pdf_env = dict(os.environ, TZ="UTC")
    for disp, full in res_pdfs:
        try:
            pinfo = subprocess.check_output(
                ["pdfinfo", full], text=True, stderr=subprocess.STDOUT, env=pdf_env
            )
            raw_pdf = open(full, "rb").read()
            if re.search(rb"/(CreationDate|ModDate)\s*\(D:\d+[+-](?!00')", raw_pdf):
                hits.append(f"{disp}:meta [timezone] embedded PDF date carries non-UTC offset")
        except Exception as exc:
            hits.append(f"{disp}:0 [pdfinfo] failed to inspect PDF metadata: {exc}")
            continue
        for lineno, line in enumerate(pinfo.splitlines(), 1):
            key = line.split(":", 1)[0].strip() if ":" in line else ""
            val = line.split(":", 1)[1].strip() if ":" in line else ""
            if key in ("Author", "Subject", "Keywords") and val:
                hits.append(f"{disp}:meta [{key}] non-empty PDF metadata '{val}'")
            for tag, rx in EXT_PATTERNS:
                if rx.search(line):
                    hits.append(f"{disp}:meta [{tag}] PDF metadata matched '{line.strip()}'")
            for tag, rx in GENERIC_RULES:
                if rx.search(line):
                    hits.append(f"{disp}:meta [{tag}] PDF metadata matched '{line.strip()}'")
            if key in ("CreationDate", "ModDate") and re.search(r"[+-](?!00\b)[0-9]{2}", val):
                hits.append(f"{disp}:meta [timezone] non-UTC PDF timestamp '{val}'")

if hits:
    print(f"ANON CHECK FAILED ({len(hits)} hit(s)):", file=sys.stderr)
    for h in hits[:100]:
        print(f"  {h}", file=sys.stderr)
    if len(hits) > 100:
        print(f"  ... and {len(hits) - 100} more", file=sys.stderr)
    sys.exit(1)

print(
    f"ANON CHECK PASS: scanned {len(repo_files)} repository files, "
    f"{len(res_texts)} result files, and {len(res_pdfs)} PDF(s) "
    f"({'with' if EXT_PATTERNS else 'without'} external pattern list)."
)
PY
