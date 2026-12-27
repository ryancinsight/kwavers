"""Run all checked-in KWave.jl drivers with fresh outputs and strict exits."""

from pathlib import Path
import subprocess
import sys
import time

EXAMPLES = Path(__file__).resolve().parent
OPTIONS = {
    "ewp_elastic_2d": ["--pstd", "--strict"],
    "diff_homogeneous_medium_source_2d": ["--no-cache"],
}


def main() -> int:
    drivers = sorted(EXAMPLES.glob("run_kwave_julia_*.jl"))
    names = {d.stem.removeprefix("run_kwave_julia_") for d in drivers}
    comparators = {p.name.removesuffix("_jl_compare.py") for p in EXAMPLES.glob("*_jl_compare.py")}
    if len(names) < 6 or names != comparators or not OPTIONS.keys() <= names:
        raise RuntimeError(f"Unpaired drivers or missing inputs: {names} vs {comparators}")
    failed = []
    for name in sorted(names):
        script = EXAMPLES / f"{name}_jl_compare.py"
        start = time.perf_counter()
        try:
            subprocess.run([sys.executable, str(script), *OPTIONS.get(name, [])],
                           check=True, timeout=1200)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(error, flush=True)
            failed.append(name)
        print(f"{name}: {time.perf_counter() - start:.2f} s", flush=True)
    if failed:
        print("Failed comparisons:", *failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
