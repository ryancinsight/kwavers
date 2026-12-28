"""Run fresh CPU comparison modules. A skipped comparison is a failed check."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "media": [],
    "solvers": [],
    "sensors": ["sd_*", "ivp_*", "checkpointing"],
    "reconstruction": ["pr*", "na_*"],
    "arrays": ["at_array*", "at_linear*", "us_defining*"],
    "focused": ["at_circular*", "at_focused*"],
}


PROGRAMS = {
    "transducers": ["us_beam_patterns", "us_bmode_phased_array_tiny", "at_focused_annular_array_3D"],
    "supplement": [
        "ivp_opposing_corners_sensor_mask", "na_modelling_absorption", "ivp_axisymmetric_simulation",
        "sd_directional_array_elements", "tvsp_angular_spectrum_method", "tvsp_steering_linear_array",
        "tvsp_transducer_field_patterns",
    ],
}


def modules(group):
    groups = {k: {path for pattern in patterns for path in
                  (ROOT / "tests").glob(f"test_kwave_example_{pattern}_parity.py")}
              for k, patterns in GROUPS.items()}
    groups["reconstruction"].add(ROOT / "tests/test_kwave_example_parity.py")
    # This test requires GpuPstdSession on an NVIDIA runner.
    cpu = set((ROOT / "tests").glob("test_kwave_example*parity.py"))
    cpu.remove(ROOT / "tests/test_kwave_example_us_bmode_phased_array_parity.py")
    if set.union(*groups.values()) != cpu or sum(map(len, groups.values())) != len(cpu):
        raise ValueError(f"Unassigned or duplicate parity modules: {cpu ^ set.union(*groups.values())}")
    if group == "media":
        return [ROOT / "tests" / f"test_{name}_parity.py" for name in
                ("ivp", "absorption", "heterogeneous_medium", "heterogeneous")]
    if group == "solvers":
        return [ROOT / "tests/test_examples_parity.py", ROOT / "tests/test_solver_parity.py"]
    return sorted(groups[group])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS.keys() | PROGRAMS.keys())
    args = parser.parse_args()
    import pykwavers._pykwavers as native
    import kwave

    print(native.__file__, kwave.__file__, flush=True)
    if args.group in PROGRAMS:
        for name in PROGRAMS[args.group]:
            path = ROOT / "examples" / f"{name}_compare.py"
            options = [] if name == "tvsp_angular_spectrum_method" else ["--no-cache"]
            subprocess.run([sys.executable, str(path), *options], check=True, timeout=1800)
        return 0
    failed = []
    for path in modules(args.group):
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "tests.xml"
            try:
                subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short",
                                "--timeout=1200", "--disable-warnings", f"--junitxml={report}",
                                str(path)], cwd=ROOT, timeout=1800, check=True)
                results = ET.parse(report)
                if not results.findall(".//testcase") or results.findall(".//skipped"):
                    failed.append(path.name)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(error)
                failed.append(path.name)
        print(f"{path.name}: {time.perf_counter() - start:.2f} s", flush=True)
    if failed:
        print("Failed or skipped:", *failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
