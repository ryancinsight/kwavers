"""Run pinned upstream Julia programs and compare exported drives and observations."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pykwavers as kw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'examples'))
from diff_bioheat_1d_jl_compare import run_pykwavers  # noqa: E402
from kwave_examples.metrics import evaluate_field_parity, evaluate_parity  # noqa: E402


def compare(directory, name):
    base = directory / name
    config = json.loads(base.with_suffix(".json").read_text())
    shape = tuple(config["shape"])
    volume = shape + (1,) * (3 - len(shape))
    dt, dx, speed = (config[key] for key in ("dt", "dx", "speed"))

    def mask(suffix):
        return np.fromfile(base.with_suffix(suffix), dtype=np.uint8).reshape(volume, order="F")

    drive = np.fromfile(base.with_suffix(".drive"))
    assert drive.size == config["steps"]
    # KWave.jl adds a pressure increment. Rust scales its input by 2*c*dt/dx.
    source = kw.Source.from_mask(mask(".source").astype(float), drive * (dx / (2 * speed * dt)),
                                 1e6, mode="additive_no_correction")
    sim = kw.Simulation(kw.Grid(*volume, dx, dx, dx), kw.Medium.homogeneous(speed, 1000.),
                        source, kw.Sensor.from_mask(mask(".sensor").astype(bool)),
                        solver=kw.SolverType.PSTD, pml_size=20)
    sim.set_pml_inside(True)
    sim.set_pml_alpha(2 * 2.0 * dx / speed)  # KWave.jl get_pml uses 2/s per half-step.
    data = np.asarray(sim.run(config["steps"], dt=dt).sensor_data)
    expected = np.fromfile(base.with_suffix(".pressure"))
    if config["history"]:
        report = evaluate_parity(expected.reshape(data.shape, order="F"), data)
    else:
        report = evaluate_field_parity(expected, np.max(data, axis=1))
    print(name, report.summary(), flush=True)
    assert report.passed


def main():
    project = ROOT.parents[1] / "external/k-wave-julia/KWave.jl"
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        subprocess.run(["julia", f"--project={project}", str(ROOT / "tests/upstream_examples.jl"),
                        work], check=True, timeout=1200)
        julia = np.fromfile(directory / "temperature")
        _, rust = run_pykwavers()
        np.testing.assert_allclose(julia, rust[::100], rtol=0, atol=0.005)
        for name in ("tvsp_homogeneous_medium_2d", "us_phased_array_3d"):
            compare(directory, name)


if __name__ == "__main__":
    main()
