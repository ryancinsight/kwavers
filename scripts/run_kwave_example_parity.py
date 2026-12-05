#!/usr/bin/env python3
"""Run fresh k-Wave example comparisons.

Both solvers run in this process. The script writes a text report of the
metrics. It does not read or write a pressure archive, and it does not trust
a saved PASS line.

The reference is k-wave-python's NumPy CPU backend (``backend="python"``).
That backend does not need the kspaceFirstOrder-OMP binary or the HDF5 1.10
libraries that binary links. Exit status is 0 when every requested example
meets the PSTD gate, and 1 when any example misses it. A miss is a finding;
the gate is not relaxed here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "crates" / "kwavers-python"))

from kwave_examples.cases import RUNNERS, run_example  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "example_id",
        nargs="*",
        help="Example ids to run. Default: every id with a fresh runner.",
    )
    args = parser.parse_args(argv)
    example_ids = args.example_id or sorted(RUNNERS)
    unknown = [example_id for example_id in example_ids if example_id not in RUNNERS]
    if unknown:
        print("no runner for: " + ", ".join(unknown), file=sys.stderr)
        return 2

    misses = 0
    for example_id in example_ids:
        comparison = run_example(example_id)
        status = "PASS" if comparison.report.passed else "FAIL"
        if status == "FAIL":
            misses += 1
        print(f"{example_id}: {status}")
        print(f"  k-wave-python {comparison.reference_version}")
        print(f"  sensors {comparison.n_sensors}  steps {comparison.n_time}  dt {comparison.dt:.6e}")
        print(f"  {comparison.report.summary()}")
        print(
            "  negative controls:"
            f" 2x={'rejected' if comparison.gain_rejected else 'ACCEPTED'}"
            f"  0.5x={'rejected' if comparison.half_gain_rejected else 'ACCEPTED'}"
            f"  delay={'rejected' if comparison.delay_rejected else 'ACCEPTED'}"
        )
        for note in comparison.notes:
            print(f"  note: {note}")
    print(f"{len(example_ids) - misses} passed, {misses} failed the PSTD gate")
    return 1 if misses else 0


if __name__ == "__main__":
    raise SystemExit(main())
