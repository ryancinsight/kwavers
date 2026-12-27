"""Compare heterogeneous PSTD on the same materials, excitation and sensors."""
import sys
from pathlib import Path

import numpy as np
import pytest

import pykwavers as kw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kwave_examples.metrics import evaluate_parity  # noqa: E402

pytest.importorskip("kwave")
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.filters import smooth
from kwave.utils.signals import tone_burst


@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize("case,n,dx,nt,dt,freq,cycles", [
    ("layer", 64, 1e-4, 500, 1e-8, 1e6, 5),
    ("gradient", 48, 1.5e-4, 400, 2e-8, 5e5, 3),
    ("inclusion", 56, 1.2e-4, 600, 1e-8, 2e6, 4),
])
def test_heterogeneous_pstd(case, n, dx, nt, dt, freq, cycles):
    shape = (n, n, n)
    c = np.full(shape, 1500.0)
    rho = np.full(shape, 1000.0)
    loss = np.zeros(shape)
    emitter = np.zeros(shape)
    receivers = np.zeros(shape, bool)
    if case == "gradient":
        c += np.arange(n) * (500.0 / n)
        emitter[:, :, 0] = 1.0
        # Only the central depth line is compared. Avoid a 48^3 x 400 history.
        receivers[n // 2, n // 2, :] = True
    else:
        emitter[(int(0.002 / dx),) * 3] = 1
        if case == "layer":
            tissue = np.arange(n) * dx >= 0.005
            c[:, :, tissue] = 1540
            rho[:, :, tissue] = 1060
            loss[:, :, tissue] = 0.5
            receivers[(int(0.006 / dx),) * 3] = True
        else:
            r2 = (np.arange(n) - n // 2) ** 2
            inside = r2[:, None, None] + r2[None, :, None] + r2[None, None, :] <= 100
            c = smooth(np.where(inside, 1600.0, 1540.0), restore_max=True)
            rho = smooth(np.where(inside, 1100.0, 1060.0), restore_max=True)
            loss = np.where(inside, 1.0, 0.5)
            for i in (int(0.003 / dx), int(0.004 / dx), n // 2):
                receivers[i, i, i] = True

    grid = kWaveGrid(shape, (dx,) * 3)
    grid.setTime(nt, dt)
    drive = np.zeros(nt)
    burst = tone_burst(1 / dt, freq, cycles).ravel()[:nt]
    drive[:burst.size] = burst * 1e5
    source = kSource()
    source.p_mask = emitter
    source.p = drive[None, :]
    medium = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=loss, alpha_power=1.5)
    ref = kspaceFirstOrder(
        grid, medium, source, kSensor(mask=receivers, record=["p"]),
        backend="python", device="cpu", quiet=True, pml_size=10, pml_inside=True,
    )
    sim = kw.Simulation(
        kw.Grid(*shape, dx, dx, dx), kw.Medium(c, rho, loss, alpha_power=1.5),
        kw.Source.from_mask(emitter, drive, freq), kw.Sensor.from_mask(receivers),
        solver=kw.SolverType.PSTD,
    )
    sim.set_pml_size(10)
    sim.set_pml_inside(True)
    sim.set_pml_alpha(2.0)
    sim.set_power_law_dispersion(kw.PowerLawDispersion.Causal)
    sim.set_compatibility_mode("reference")
    # Both the line and diagonal masks are monotone in either memory order.
    actual = np.atleast_2d(sim.run(nt, dt).sensor_data)
    assert ref["p"].shape == actual.shape == (receivers.sum(), nt)
    report = evaluate_parity(ref["p"], actual)
    print(case, report.summary())
    assert report.passed and report.correlation > 0.90, report.summary()


def test_heterogeneous_medium_basic():
    """Basic test that heterogeneous medium can be created and used."""
    nx, ny, nz = 32, 32, 32
    dx = dy = dz = 0.2e-3

    grid = kw.Grid(nx, ny, nz, dx, dy, dz)

    # Create simple heterogeneous medium
    c = np.ones((nx, ny, nz)) * 1500.0
    c[16:, :, :] = 1600.0  # Lower half has higher sound speed

    rho = np.ones((nx, ny, nz)) * 1000.0
    rho[16:, :, :] = 1050.0

    medium = kw.Medium(c, rho)

    # Verify medium properties
    assert not medium.is_homogeneous
    assert medium.sound_speed == 1600.0  # max sound speed

    # Create source and sensor
    source = kw.Source.point((0.001, 0.001, 0.001), 1e6, 1e5)
    sensor = kw.Sensor.point((0.003, 0.003, 0.003))

    # Create and run simulation
    sim = kw.Simulation(grid, medium, source, sensor)
    result = sim.run(time_steps=100, dt=1e-8)

    # Verify we got results
    assert result.sensor_data is not None
    assert len(result.sensor_data) > 0
