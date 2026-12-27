"""Compare two isolated release packages on the same CPU and checkpoints."""

import csv
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_pstd_restart_window import DT, simulation  # noqa: E402


def worker(build, mode):
    import pykwavers._pykwavers as native

    assert Path(native.__file__).resolve().is_relative_to(Path(sys.argv[4]).resolve())
    inside = mode == "inside"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "restart.bin"
        expected = simulation(inside=inside).run(80, DT).sensor_data[20:]
        assert np.isfinite(expected).all() and np.ptp(expected) > 0
        simulation(21, inside=inside).run_to_checkpoint(80, 37, str(path), DT)
        data = path.read_bytes()
        print("ready", flush=True)
        for _ in sys.stdin:
            path.write_bytes(data)
            sim = simulation(inside=inside)
            start = time.perf_counter_ns()
            result = sim.run_from_checkpoint(80, str(path), DT)
            elapsed = time.perf_counter_ns() - start
            np.testing.assert_array_equal(result.sensor_data, expected)
            if build == "candidate":
                np.testing.assert_array_equal(result.time, np.arange(20, 80) * DT)
                assert result.sensor_data_shape == (1, 60)
            status = Path("/proc/self/status").read_text().splitlines()
            anon = next(int(s.split()[1]) for s in status if s.startswith("RssAnon:"))
            print(json.dumps([elapsed / 1e6, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              anon, result.time.nbytes, len(data)]), flush=True)
            del result


def measure(mode, builds, writer):
    processes = {}
    samples = {name: [] for name in builds}
    try:
        for name, package in builds.items():
            proc = subprocess.Popen(
                [sys.executable, __file__, "worker", name, mode, package],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                env=dict(os.environ, PYTHONPATH=package),
            )
            processes[name] = proc
            assert proc.stdout.readline().strip() == "ready"
        for i in range(33):
            order = list(builds) if i % 2 else list(reversed(builds))
            for name in order:
                proc = processes[name]
                proc.stdin.write("go\n")
                proc.stdin.flush()
                row = json.loads(proc.stdout.readline())
                if i >= 2:
                    writer.writerow([mode, i - 1, name, *row])
                    samples[name].append(row)
    finally:
        for proc in processes.values():
            proc.stdin.close()
        for proc in processes.values():
            assert proc.wait(timeout=30) == 0
    for name, rows in samples.items():
        print(mode, name, "median ms, peak RSS KiB, anonymous KiB, clock bytes, file bytes",
              [median(values) for values in zip(*rows)])
    if len(builds) == 2:
        ratios = [b[0] / a[0] for a, b in zip(samples["base"], samples["candidate"])]
        print("Paired wall time ratio, median and quartiles", median(ratios),
              np.percentile(ratios, [25, 75]))
        assert all(a[4] == b[4] for a, b in zip(samples["base"], samples["candidate"]))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        with open("restart.csv", "w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["mode", "round", "build", "ms", "peak_kib", "anon_kib",
                             "clock_bytes", "file_bytes"])
            measure("inside", {"base": sys.argv[1], "candidate": sys.argv[2]}, writer)
            # The original reader rejects exterior padding before it starts the solver.
            measure("outside", {"candidate": sys.argv[2]}, writer)
