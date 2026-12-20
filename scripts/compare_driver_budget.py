"""Compare prebuilt release probes on one runner, keeping metering out of timing."""
import statistics
import subprocess
import sys

base, head = sys.argv[1:]


def samples(binary):
    lines = subprocess.check_output([binary], text=True).splitlines()
    return {part: tuple(map(float, fields)) for part, *fields in map(str.split, lines)}


before, after = [samples(path + "-meter") for path in (base, head)]
assert set(before) == set(after) == {"HV7355K6-G", "STHVUP32"}
timings = {path: {part: [] for part in before} for path in (base, head)}
for i in range(10):
    for path in ((base, head) if i % 2 == 0 else (head, base)):
        row = samples(path)
        for part in before:
            ns, = row[part]
            timings[path][part].append(ns)

for part in before:
    print(part, "allocations and requested bytes per report", before[part], "->", after[part])
    for path in (base, head):
        print(path, "ns/report", timings[path][part])
    a, b = [statistics.median(timings[path][part]) for path in (base, head)]
    print(f"median {a:.2f} -> {b:.2f} ns/report, candidate/base {b/a:.3f}")
    assert all(0 <= y <= x for x, y in zip(before[part], after[part], strict=True))
