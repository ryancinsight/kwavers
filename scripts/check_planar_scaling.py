"""Qualify the measured growth of fixed-tolerance products on one Linux runner."""
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

SIZES = (100_000, 200_000, 400_000, 800_000, 1_600_000)


def summarize(rows):
    medians = []
    for n in SIZES:
        runs = [row for row in rows if row["n"] == n]
        if len(runs) != 3:
            raise ValueError(f"expected three observations at {n}")
        median = statistics.median(r["seconds"] for r in runs)
        rss = max(r["rss_kib"] for r in runs)
        if not all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in runs):
            raise ValueError("invalid time")
        if rss > 512 * 1024 or min(r["rss_kib"] for r in runs) <= 0:
            raise ValueError(f"RSS outside the 512 MiB budget at {n}")
        medians.append(median)
        print(f"n={n} median_s={median:.6f} max_rss_mib={rss/1024:.2f} "
              f"ns_per_nlogn={1e9*median/(n*math.log2(n)):.2f}", flush=True)
    # Compare like occupancy across two quadtree refinements. The intermediate
    # half-full levels also contribute to the log-log slope over all five sizes.
    x = [math.log(n) for n in SIZES]
    x0 = statistics.mean(x)
    def slope(y):
        return sum((a-x0)*math.log(b) for a, b in zip(x, y)) / sum((a-x0)**2 for a in x)
    model = [n * math.log2(n) for n in SIZES]
    ratio = medians[-1]/medians[0]
    limit = model[-1]/model[0]
    print(f"endpoint_ratio={ratio:.4f} n_log_n_ratio={limit:.4f} "
          f"slope={slope(medians):.4f} n_log_n_slope={slope(model):.4f}", flush=True)
    if ratio > 1.15 * limit or slope(medians) > slope(model) + 0.05:
        raise ValueError("growth exceeds the fixed-tolerance N log N envelope")


def measure(executable, case):
    impedance = case == "image"
    k = 10 if impedance else int(case)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    print(f"cpu={os.sched_getaffinity(0)} k={k} impedance={impedance}", flush=True)
    rows = []
    for rep, sizes in enumerate((SIZES, SIZES[::-1], SIZES[2:] + SIZES[:2])):
        for n in sizes:
            env = dict(os.environ, BEM_K=str(k), BEM_N=str(n))
            env.pop("BEM_ETA", None)
            test = "impedance_scale" if impedance else "scale"
            # time(1) measures each fresh process. Rust times the product alone.
            cmd = ["/usr/bin/time", "-f", "rss_kib=%M", executable,
                   "--ignored", "--exact", test, "--nocapture"]
            p = subprocess.run(cmd, env=env, text=True, stderr=subprocess.STDOUT,
                               stdout=subprocess.PIPE, check=False)
            print(p.stdout, flush=True)
            p.check_returncode()
            hit = re.search(rf"n={n} k={k} eta=\S+ setup=([\d.]+) apply=([\d.]+) (relative8|norm)=(\S+)", p.stdout)
            if not hit or "1 passed" not in p.stdout:
                raise RuntimeError("missing measurement")
            value = float(hit[4])
            if not math.isfinite(value) or (impedance and value <= 0) or (not impedance and not 0 <= value < 1e-5):
                raise ValueError("invalid product")
            rss = int(re.search(r"rss_kib=(\d+)", p.stdout)[1])
            rows.append(dict(n=n, rep=rep, setup=float(hit[1]), seconds=float(hit[2]),
                             rss_kib=rss, **{hit[3]: value}))
            Path("observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    summarize(rows)


if __name__ == "__main__":
    measure(*sys.argv[1:])
