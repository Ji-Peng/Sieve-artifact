#!/usr/bin/env python3
"""Check an immutable point plan against the results recorded by a sweep.

Plan CSV columns: point, requests, skip_reason. A nonempty skip_reason means
that the point is intentionally unavailable. Results use the tab-separated
manifest written by the sweep helpers: point, requests, status, seconds, note.
"""
import argparse
import csv
from pathlib import Path


def check(plan_path, result_path):
    with Path(plan_path).open(newline="", encoding="utf-8") as stream:
        plan_rows = list(csv.DictReader(stream))
    if not plan_rows:
        raise ValueError("empty plan")
    plan = {}
    for row in plan_rows:
        name = row["point"]
        if not name or name in plan or int(row["requests"]) <= 0:
            raise ValueError(f"invalid or duplicate planned point: {name}")
        plan[name] = row
    actual = {}
    with Path(result_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) != 5 or row[0] in actual:
                raise ValueError(f"malformed or duplicate result: {row}")
            actual[row[0]] = row
    errors = []
    for name, row in plan.items():
        result = actual.get(name)
        if result is None:
            errors.append(f"missing: {name}")
            continue
        _, requests, status, _, note = result
        if int(requests) != int(row["requests"]):
            errors.append(f"request count differs: {name}")
        reason = row["skip_reason"].strip()
        if reason:
            if not status.startswith("SKIP") or not note.strip():
                errors.append(f"invalid skip: {name}")
        elif status != "OK":
            errors.append(f"failed or unapproved skip: {name} ({status})")
    errors.extend(f"unplanned result: {name}" for name in actual.keys() - plan.keys())
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("results")
    args = parser.parse_args()
    try:
        errors = check(args.plan, args.results)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"invalid point manifest: {exc}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("All planned points are accounted for.")


if __name__ == "__main__":
    main()
