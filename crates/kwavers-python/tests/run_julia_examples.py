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


def modal_solution(source, sensor, drive, courant, *, julia):
    """Independent periodic, homogeneous solution for a common pressure drive.

    Eliminating staggered velocity gives p[n] = (2 - omega^2) p[n-1]
    - p[n-2] + gain * (q[n] - q[n-1]) per Fourier mode. KWave.jl
    applies sinc once in the equation of state, including the source.
    Kwavers applies it to each derivative and injects q unfiltered.
    The Julia default damping of 2/s is negligible over these microsecond
    windows. This check is restricted to those two lossless setups.
    """
    shape = source.shape
    axes = np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij", sparse=True)
    phase = 2 * np.pi * courant * np.sqrt(sum(axis**2 for axis in axes))
    kappa = np.sinc(phase / (2 * np.pi))
    multiplier = 2 - phase**2 * (kappa if julia else kappa**2)
    spectrum = np.fft.fftn(source)
    if julia:
        spectrum *= kappa
    previous = np.zeros_like(spectrum)
    current = np.zeros_like(spectrum)
    values = np.empty((np.count_nonzero(sensor), drive.size))
    for t, increment in enumerate(np.diff(drive, prepend=0.0)):
        previous, current = current, multiplier * current - previous + increment * spectrum
        values[:, t] = np.fft.ifftn(current).real.T[sensor.T]
    return values


def initial_solution(p0, sensor, steps, courant, *, julia):
    """Propagate free Fourier modes with each solver's initial half-step.

    Julia initializes u to -dt*grad(p0)/(2*rho), advances it a full
    step, then records pressure. Rust records p0 first and staggers the
    velocity to recover the zero initial derivative cosine solution.
    """
    axes = np.meshgrid(*(np.fft.fftfreq(n) for n in p0.shape), indexing="ij", sparse=True)
    phase = 2 * np.pi * courant * np.sqrt(sum(axis**2 for axis in axes))
    kappa = np.sinc(phase / (2 * np.pi))
    spectrum = np.fft.fftn(p0)
    if julia:
        multiplier = 2 - phase**2 * kappa
        previous = kappa * spectrum
        current = previous * (1 - 1.5 * phase**2)
    else:
        multiplier = 2 * np.cos(phase)
        previous = np.cos(phase) * spectrum
        current = spectrum
    samples = np.empty((np.count_nonzero(sensor), steps))
    for t in range(steps):
        samples[:, t] = np.fft.ifftn(current).real.T[sensor.T]
        previous, current = current, multiplier * current - previous
    return samples


def compare(directory, name, *, refined=False):
    base = directory / name
    config = json.loads(base.with_suffix(".json").read_text())
    shape = tuple(config["shape"])
    volume = shape + (1,) * (3 - len(shape))
    dt, dx, speed = (config[key] for key in ("dt", "dx", "speed"))

    def mask(suffix):
        return np.fromfile(base.with_suffix(suffix), dtype=np.uint8).reshape(volume, order="F")

    prefix = ".fine_" if refined else "."
    factor = config["refinement"] if refined else 1
    initial = base.with_suffix(".p0").exists()
    # Rust samples the homogeneous cosine solution at 0, dt, 2dt, ...
    # Compare at the original physical sample times for histories.
    native_factor = 1 if initial and config["history"] else factor
    dt /= native_factor
    steps = config["steps"] * native_factor
    if initial:
        p0 = np.fromfile(base.with_suffix(".p0")).reshape(shape, order="F")
        source = kw.Source.from_initial_pressure(np.ascontiguousarray(p0.reshape(volume)))
    else:
        drive = np.fromfile(base.with_suffix(prefix + "drive"))
        assert drive.size == steps
        # KWave.jl adds a pressure increment. Rust scales its input by 2*c*dt/dx.
        source = kw.Source.from_mask(mask(".source").astype(float), drive * (dx / (2 * speed * dt)),
                                     1e6, mode="additive_no_correction")
    sim = kw.Simulation(kw.Grid(*volume, dx, dx, dx), kw.Medium.homogeneous(speed, 1000.),
                        source, kw.Sensor.from_mask(mask(".sensor").astype(bool)),
                        solver=kw.SolverType.PSTD, pml_size=20)
    sim.set_pml_inside(True)
    sim.set_pml_alpha(2 * 2.0 * dx / speed)  # KWave.jl get_pml uses 2/s per half-step.
    data = np.asarray(sim.run(steps, dt=dt).sensor_data)
    expected = np.fromfile(base.with_suffix(prefix + "pressure"))

    def observable(traces):
        if config["history"]:
            return traces
        return np.max(traces, axis=1).reshape(shape[1:], order="F")

    evaluate = evaluate_parity if config["history"] else evaluate_field_parity
    native = observable(np.atleast_2d(data))
    if initial and refined and config["history"]:
        native = native[:, 1:]
    upstream = expected.reshape(native.shape, order="F")
    direct = evaluate(upstream, native)
    print(name, f"Julia dt/{factor} vs Rust dt/{native_factor}", direct.summary(), flush=True)
    if refined:
        assert direct.passed, direct.summary()
        return
    for engine, measurement in (("Julia", upstream), ("Rust", native)):
        sensor = mask(".sensor").reshape(shape).astype(bool)
        if initial:
            predicted = initial_solution(p0, sensor, steps, speed * dt / dx, julia=engine == "Julia")
        else:
            predicted = modal_solution(mask(".source").reshape(shape), sensor, drive,
                                       speed * dt / dx, julia=engine == "Julia")
        report = evaluate(observable(predicted), measurement)
        print(name, engine, "vs modal solution", report.summary(), flush=True)
        assert report.passed and report.l2 < 1e-4, report.summary()


def main():
    project = ROOT.parents[1] / "external/k-wave-julia/KWave.jl"
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        subprocess.run(["julia", f"--project={project}", str(ROOT / "tests/upstream_examples.jl"),
                        work], check=True, timeout=1200)
        julia = np.fromfile(directory / "temperature")
        _, rust = run_pykwavers()
        np.testing.assert_allclose(julia, rust[::100], rtol=0, atol=0.005)
        fields = sorted(directory.glob("*.p0"))
        assert len(fields) == 6
        for path in fields:
            compare(directory, path.stem)
            compare(directory, path.stem, refined=True)
        for name in ("tvsp_homogeneous_medium_2d", "us_phased_array_3d"):
            compare(directory, name)
            compare(directory, name, refined=True)


if __name__ == "__main__":
    main()
