"""Paired, isolated process runs. Allocation traffic and peak RSS are distinct."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


def trial(binary, n, mode, tmp):
    fields, rss = tmp / "fields", tmp / "rss"
    output = subprocess.check_output(
        ["/usr/bin/time", "-f", "%M", "-o", rss, binary, str(n), mode, fields],
        text=True,
    )
    line, = [s for s in output.splitlines() if s.startswith("PSTD ")]
    setup, total, allocated, calls = map(int, line.split()[1:])
    expected_bytes = 8 * (8 * n**3 + (n - 10) * 600)
    if fields.stat().st_size != expected_bytes:
        raise RuntimeError("Incomplete pressure field or sensor trace")
    with fields.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(setup_ms=setup/1e6, solve_ms=total/1e6, setup_bytes=allocated,
                  setup_allocations=calls, peak_rss_kib=int(rss.read_text()))
    if min(result.values()) <= 0:
        raise RuntimeError("Invalid process or allocator measurement")
    return result, digest


def compare(binary, n, tmp):
    samples = {"fresh": [], "reuse": []}
    reference = None
    for pair in range(6):
        for mode in (("fresh", "reuse") if pair % 2 == 0 else ("reuse", "fresh")):
            row, digest = trial(binary, n, mode, tmp)
            reference = reference or digest
            if digest != reference:
                raise RuntimeError(f"Pressure fields or sensor traces differ at {n}, {mode}, {pair}")
            if pair:
                samples[mode].append(row)
    metrics = samples["fresh"][0].keys()
    med = {mode: {k: median(r[k] for r in rows) for k in metrics}
           for mode, rows in samples.items()}
    savings = {k: round(100 * (1 - med["reuse"][k] / med["fresh"][k]), 2) for k in metrics}
    passed = (savings["setup_bytes"] > 0 and savings["setup_ms"] > 0
              and savings["solve_ms"] >= -5 and savings["peak_rss_kib"] >= -10)
    report = dict(n=n, medians=med, reduction_percent=savings, sha256=reference,
                  passed=passed, samples=samples)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        reports = [compare(sys.argv[1], n, Path(directory)) for n in (32, 48)]
    Path("pstd-results.json").write_text(json.dumps(reports, indent=2))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print("Eight synthetic targets, five paired release trials after warm-up. "
                  "Solve time includes setup, stepping and teardown. Positive values indicate savings. "
                  "Setup bytes count calling-thread allocation traffic. RSS covers the process.\n", file=summary)
            print("| Grid | Metric | Fresh | Reused | Reduction |\n|---|---|---:|---:|---:|", file=summary)
            for report in reports:
                for key, value in report["reduction_percent"].items():
                    m = report["medians"]
                    print(f"| {report['n']}³ | {key} | {m['fresh'][key]:,.3f} | "
                          f"{m['reuse'][key]:,.3f} | {value}% |", file=summary)
    if not all(report["passed"] for report in reports):
        sys.exit("PSTD reuse failed setup, solve-time or RSS qualification")
