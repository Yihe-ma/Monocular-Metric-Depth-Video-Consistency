"""Read-only comparison of two saved runs; optional JSON audit output."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_diff(a, b, prefix=""):
    differences = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            differences.extend(json_diff(a.get(key), b.get(key), f"{prefix}.{key}".strip(".")))
    elif a != b:
        differences.append({"field": prefix, "first": a, "second": b})
    return differences


def compare(first, second):
    files_a = {p.relative_to(first).as_posix(): p for p in first.rglob("*") if p.is_file()}
    files_b = {p.relative_to(second).as_posix(): p for p in second.rglob("*") if p.is_file()}
    result = {"first": str(first.resolve()), "second": str(second.resolve()),
              "file_counts": [len(files_a), len(files_b)],
              "only_in_first": sorted(files_a.keys() - files_b.keys()),
              "only_in_second": sorted(files_b.keys() - files_a.keys()),
              "identical_files": 0, "different_files": [], "npz_files": 0,
              "arrays_compared": 0, "array_elements_compared": 0, "array_differences": [],
              "csv_checks": [], "timing_summary": {}}
    for relative in sorted(files_a.keys() & files_b.keys()):
        a, b = files_a[relative], files_b[relative]
        identical = digest(a) == digest(b)
        if identical:
            result["identical_files"] += 1
        else:
            result["different_files"].append(relative)
        if a.suffix == ".npz":
            result["npz_files"] += 1
            with np.load(a) as left, np.load(b) as right:
                if set(left.files) != set(right.files):
                    result["array_differences"].append({"file": relative, "reason": "array keys differ"})
                for key in sorted(set(left.files) & set(right.files)):
                    x, y = left[key], right[key]
                    result["arrays_compared"] += 1
                    result["array_elements_compared"] += int(x.size)
                    if x.shape != y.shape or x.dtype != y.dtype:
                        result["array_differences"].append({"file": relative, "array": key, "reason": "shape/dtype differ"})
                    elif not np.array_equal(x, y, equal_nan=True):
                        same = (x == y) | (np.isnan(x) & np.isnan(y))
                        finite = np.isfinite(x) & np.isfinite(y)
                        maximum = float(np.max(np.abs(x[finite].astype(float) - y[finite].astype(float)))) if finite.any() else None
                        result["array_differences"].append({"file": relative, "array": key,
                            "different_elements": int((~same).sum()), "max_abs_difference_finite": maximum})
        if a.suffix == ".csv":
            with a.open(encoding="utf-8-sig", newline="") as f:
                left = list(csv.DictReader(f))
            with b.open(encoding="utf-8-sig", newline="") as f:
                right = list(csv.DictReader(f))
            result["csv_checks"].append({"file": relative, "row_counts": [len(left), len(right)],
                                         "same_values_and_order": left == right, "same_bytes": identical})
            if a.name == "timings.csv":
                for method in sorted({r["method"] for r in left + right}):
                    result["timing_summary"][method] = {
                        "first_mean_pipeline_ms": float(np.mean([float(r["pipeline_ms"]) for r in left if r["method"] == method])),
                        "second_mean_pipeline_ms": float(np.mean([float(r["pipeline_ms"]) for r in right if r["method"] == method]))}
        if a.name == "run_manifest.json":
            result["manifest_differences"] = json_diff(json.loads(a.read_text()), json.loads(b.read_text()))
        if a.name == "REPORT.md":
            left = a.read_text(encoding="utf-8").splitlines()
            right = b.read_text(encoding="utf-8").splitlines()
            result["report_only_in_first"] = [line for line in left if line not in right]
            result["report_only_in_second"] = [line for line in right if line not in left]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.first.is_dir() or not args.second.is_dir():
        parser.error("Both input run directories must exist")
    result = compare(args.first, args.second)
    formatted = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
