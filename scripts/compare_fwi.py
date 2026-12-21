"""Alternate warmed release binaries on the same host, checking every solve."""

import statistics
import subprocess
import sys
import time

CASES = [
    "lbfgs_reduces_misfit_and_recovers_anomaly",
    "self_adjoint_engine_lbfgs_reduces_misfit_and_recovers_anomaly",
]


def sample(binary, case):
    name = "inverse::fwi::time_domain::tests::lbfgs::" + case
    start = time.perf_counter()
    result = subprocess.run(
        [binary, name, "--exact", "--test-threads=1"],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    elapsed = time.perf_counter() - start
    if "1 passed" not in result.stdout:
        raise RuntimeError(result.stdout)
    return elapsed


for workload in CASES:
    timings = [[], []]
    for index in range(8):
        for side in (index % 2, 1 - index % 2):
            seconds = sample(sys.argv[side + 1], workload)
            if index:
                timings[side].append(seconds)
    before, after = map(statistics.median, timings)
    print(workload, "seconds", timings, "medians", before, after, "ratio", after / before)
    if after > 1.25 * before:
        raise SystemExit("FWI median runtime regression exceeds 25%")
