#!/usr/bin/env python3
"""Run already-built old/new Rust test binaries, alternating process order."""

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import tempfile

MARKER = re.compile(
    r"BEM_BENCH case=(\w+) n=(\d+) seconds=([0-9.]+)"
    r" residual=([0-9.eE+\-]+) solution_error=([0-9.eE+\-]+)"
)
CASES = ("dense_3840", "dense_240", "burton_miller_240")
# 450 MiB is the exact 2n-by-2n f64 allocation at n=3840. Allow for
# process allocator, dependency, and workspace differences; still require
# that well over two thirds of the matrix allocation disappears.
MIN_SAVED_KIB = 320 * 1024
# Large-case runtime excludes assembly and independent validation. This is
# a regression ceiling, not a promise of an exact theoretical speed-up.
MAX_DENSE_LARGE_TIME_RATIO = 1.25


def run_one(executable, case, rss_path):
    completed = subprocess.run(
        [
            "/usr/bin/time",
            "--format=%M",
            "--output",
            str(rss_path),
            str(executable),
            case,
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=300,
    )
    print(completed.stdout, flush=True)
    completed.check_returncode()
    matches = MARKER.findall(completed.stdout)
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one benchmark result for {case}: {matches!r}")
    name, size, seconds, residual, error = matches[0]
    expected_name, expected_size = case.rsplit("_", 1)
    if name != expected_name or size != expected_size:
        raise RuntimeError(f"wrong benchmark fixture: {matches!r}")
    row = {
        "seconds": float(seconds),
        "relative_residual": float(residual),
        "relative_solution_error": float(error),
        "peak_rss_kib": int(rss_path.read_text(encoding="utf-8").strip()),
    }
    if not (
        row["seconds"] > 0
        and row["peak_rss_kib"] > 0
        and 0 <= row["relative_residual"] <= 1e-10
        and 0 <= row["relative_solution_error"] < 1e-7
    ):
        raise RuntimeError(f"invalid benchmark result: {row!r}")
    return row


def compare(base, candidate, base_sha, candidate_sha, output):
    report = {
        "predecessor_sha": base_sha,
        "candidate_sha": candidate_sha,
        "cases": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        rss = pathlib.Path(tmp) / "peak-rss.txt"
        for case in CASES:
            results = {"predecessor": [], "candidate": []}
            executables = {"predecessor": base, "candidate": candidate}
            # Four paired measurements with complementary order, each in
            # a fresh process so RSS cannot inherit prior workload peaks.
            for rep in range(4):
                order = list(executables)
                if rep % 2:
                    order.reverse()
                for variant in order:
                    print(f"{case}: {variant}, repeat {rep + 1}", flush=True)
                    results[variant].append(run_one(executables[variant], case, rss))
            median = {
                variant: {
                    metric: statistics.median(row[metric] for row in rows)
                    for metric in ("seconds", "peak_rss_kib")
                }
                for variant, rows in results.items()
            }
            report["cases"][case] = {
                "samples": results,
                "median": median,
                "candidate_to_predecessor_time_ratio": (
                    median["candidate"]["seconds"] / median["predecessor"]["seconds"]
                ),
                "peak_rss_saved_kib": (
                    median["predecessor"]["peak_rss_kib"]
                    - median["candidate"]["peak_rss_kib"]
                ),
            }
    large = report["cases"]["dense_3840"]
    report["gates"] = {
        "min_saved_kib": MIN_SAVED_KIB,
        "max_dense_large_time_ratio": MAX_DENSE_LARGE_TIME_RATIO,
        "memory_passed": large["peak_rss_saved_kib"] >= MIN_SAVED_KIB,
        "runtime_passed": large["candidate_to_predecessor_time_ratio"] <= MAX_DENSE_LARGE_TIME_RATIO,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not (report["gates"]["memory_passed"] and report["gates"]["runtime_passed"]):
        raise SystemExit("same-runner BEM release benchmark gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--candidate", type=pathlib.Path, required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    compare(args.base, args.candidate, args.base_sha, args.candidate_sha, args.output)
