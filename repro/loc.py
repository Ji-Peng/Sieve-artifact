#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Count non-comment, non-blank source lines across the Sieve C11 modules and support files."""

from __future__ import annotations

import argparse
import glob
import json
import os


def count_ncnb_c(path: str) -> int:
    """Count non-comment, non-blank lines in a C source or header file."""
    in_block = False
    count = 0
    with open(path, encoding="utf-8", errors="replace") as fp:
        for raw in fp:
            s = raw.strip()
            if not s:
                continue
            idx = 0
            has_code = False
            while idx < len(s):
                if in_block:
                    end = s.find("*/", idx)
                    if end == -1:
                        break
                    in_block = False
                    idx = end + 2
                elif s.startswith("//", idx):
                    break
                elif s.startswith("/*", idx):
                    in_block = True
                    idx += 2
                else:
                    if not s[idx].isspace():
                        has_code = True
                    idx += 1
            if has_code:
                count += 1
    return count


def count_ncnb_script(path: str) -> int:
    """Count non-comment, non-blank lines in Python or shell scripts."""
    count = 0
    with open(path, encoding="utf-8", errors="replace") as fp:
        for raw in fp:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            count += 1
    return count


def compute_loc(repo_root: str) -> dict[str, object]:
    """Compute per-module C11 line counts and test/benchmark/script totals."""
    def rel_glob(pattern: str) -> list[str]:
        return sorted(glob.glob(os.path.join(repo_root, pattern)))

    modules = {
        "fq": rel_glob("src/fq/*.[ch]") + [
            p for p in (
                os.path.join(repo_root, "src/sieve_simd.c"),
                os.path.join(repo_root, "src/sieve_simd.h"),
            ) if os.path.exists(p)
        ],
        "shamir": rel_glob("src/shamir/*.[ch]"),
        "gate_sparse_pack": (
            rel_glob("src/gate/*.[ch]")
            + rel_glob("src/sparse/*.[ch]")
            + rel_glob("src/pack/*.[ch]")
        ),
        "mpc": rel_glob("src/mpc/*.[ch]"),
        "prep_keygen": rel_glob("src/prep/*.[ch]"),
        "protocol": rel_glob("src/protocol/*.[ch]") + [
            p for p in (os.path.join(repo_root, "src/sieve_profile.h"),)
            if os.path.exists(p)
        ],
        "net": rel_glob("src/net/*.[ch]"),
        "apps": rel_glob("apps/*.[ch]"),
    }

    mod_counts: dict[str, int] = {}
    for name, files in modules.items():
        mod_counts[name] = sum(count_ncnb_c(f) for f in files if os.path.exists(f))

    c_support_files = (
        rel_glob("tests/*.[ch]")
        + rel_glob("bench/*.[ch]")
        + rel_glob("tools/locality/*.[ch]")
        + rel_glob("baselines/quorus2/*.[ch]")
    )
    script_files = (
        rel_glob("tests/*.sh")
        + rel_glob("scripts/*.sh")
        + rel_glob("scripts/*.py")
        + rel_glob("analysis/*.py")
        + rel_glob("baselines/*.sh")
        + rel_glob("repro/*.py")
        + rel_glob("repro/*.sh")
    )
    support_c = sum(count_ncnb_c(f) for f in c_support_files if os.path.exists(f))
    support_scripts = sum(count_ncnb_script(f) for f in script_files if os.path.exists(f))

    return {
        "modules": mod_counts,
        "core_c_total": sum(mod_counts.values()),
        "support_c_lines": support_c,
        "support_script_lines": support_scripts,
        "support_total": support_c + support_scripts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Count Sieve non-comment non-blank source lines.")
    parser.add_argument("--json", help="Write JSON output to file.")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data = compute_loc(repo_root)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
