"""Run the unchanged size sweeps in alternating order. Keep every time and allocation result."""

import subprocess, sys, csv, io, statistics, pathlib

old, new, directory = sys.argv[1:4]
d = pathlib.Path(directory)
d.mkdir(parents=True, exist_ok=True)
data = {}
for mode in ("reuse", "owned"):
    for trial in range(5):
        for name, binary in (
            [("before", old), ("candidate", new)]
            if trial % 2 == 0
            else [("candidate", new), ("before", old)]
        ):
            run = subprocess.run([binary, mode], capture_output=True, text=True)
            p = d / f"{mode}-{trial}-{name}"
            p.with_suffix(".csv").write_text(run.stdout)
            p.with_suffix(".log").write_text(run.stderr)
            if run.returncode:
                print(run.stderr, file=sys.stderr)
            run.check_returncode()
            for row in csv.DictReader(io.StringIO(run.stdout)):
                assert int(row["core_bytes"]) == int(row["core_allocs"]) == 0
                data[mode, trial, name, int(row["elements"])] = row
    for n in (256, 1024, 2048, 4096):
        a, b = (
            [float(data[mode, i, name, n]["median_ns"]) / 1000 for i in range(5)]
            for name in ("before", "candidate")
        )
        ratio = [y / x for x, y in zip(a, b)]
        print(
            mode,
            n,
            "us/frame before",
            statistics.median(a),
            "candidate",
            statistics.median(b),
            "median paired ratio",
            statistics.median(ratio),
            "ratios",
            ratio,
            flush=True,
        )
        assert all(
            int(data[mode, i, "candidate", n]["frame_bytes"])
            <= int(data[mode, i, "before", n]["frame_bytes"])
            for i in range(5)
        )
