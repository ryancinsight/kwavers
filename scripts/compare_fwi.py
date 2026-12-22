"""Compare release binaries on one host at equal objective and at full budget."""

import math
import os
import re
import statistics
import subprocess
import sys

TEST = "inverse::fwi::time_domain::tests::lbfgs::fwi_budget_probe"
BUDGET = 8
LIMIT = 1.25


def sample(side, engine, budget):
    result = subprocess.run(
        [sys.argv[side + 1], TEST, "--exact", "--ignored", "--nocapture"],
        env=dict(os.environ, FWI_ENGINE=engine, FWI_BUDGET=str(budget)),
        capture_output=True, text=True,
    )
    match = re.search(r"FWI_SAMPLE (\S+) (\S+)", result.stderr)
    if result.returncode or not match or "1 passed" not in result.stdout:
        raise RuntimeError(result.stdout + result.stderr)
    return tuple(map(float, match.groups()))


def compare(engine):
    # Each successive budget adds at most one accepted update. Check the
    # whole curve, including flat tails, before attributing extra work to
    # recovery. Initial problem, memory and convergence settings are fixed.
    curves = [[sample(side, engine, n)[0] for n in range(1, BUDGET + 1)]
              for side in (0, 1)]
    print(engine, "relative objective by iteration budget", curves, flush=True)
    target = curves[0][-1] * (1 + 1e-9)
    steps = []
    for curve in curves:
        if curve[-1] > target or any(b > a * (1 + 1e-9) for a, b in zip(curve, curve[1:])):
            raise RuntimeError("objective regression")
        steps.append(next(i for i, value in enumerate(curve, 1) if value <= target))

    def benchmark(label, budgets):
        samples = [[], []]
        for index in range(8):
            for side in (index % 2, 1 - index % 2):
                budget = budgets[side]
                value, seconds = sample(side, engine, budget)
                if not math.isclose(value, curves[side][budget - 1], rel_tol=1e-9):
                    raise RuntimeError("non-reproducible objective")
                if index:
                    samples[side].append(seconds)
        before, after = map(statistics.median, samples)
        print(engine, label, budgets, "seconds", samples, "medians", before, after,
              "ratio", after / before, flush=True)
        return after / before

    ratio = benchmark("full", [BUDGET, BUDGET])
    matched = benchmark("matched", steps) if steps != [BUDGET, BUDGET] else ratio
    # Retain the 25% limit at equal accuracy. Longer full runs must show
    # both a materially lower objective and additional accepted updates.
    counts = [1 + sum(b < a for a, b in zip(c, c[1:])) for c in curves]
    print(engine, "accepted updates", counts, flush=True)
    if matched > LIMIT:
        raise RuntimeError("time to predecessor accuracy regressed by over 25%")
    if ratio > LIMIT and (counts[1] <= counts[0] or curves[1][-1] >= 0.99 * curves[0][-1]):
        raise RuntimeError("full runtime regressed without measurable recovery")


for workload in ("solver", "exact"):
    compare(workload)
