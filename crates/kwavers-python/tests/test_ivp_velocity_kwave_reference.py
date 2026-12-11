"""Original k-Wave IVP disc example, with explicit physical output semantics."""
from importlib.metadata import version

import numpy as np
import pytest
import pykwavers as kw


def test_original_ivp_velocity_example():
    pytest.importorskip("kwave")
    assert version("k-wave-python") == "0.6.2", "run with pinned reference 0.6.2"
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    from kwave.utils.filters import smooth
    from kwave.utils.mapgen import make_disc

    nx = ny = 128
    dx = dy = 1e-4
    grid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    grid.makeTime(1500, t_end=6e-6)
    nt, dt = int(grid.Nt), float(grid.dt)
    raw = 5.0 * make_disc(Vector([nx, ny]), Vector([nx // 2, ny // 2]), 5)
    p0 = np.asarray(smooth(np.asarray(raw, dtype=np.float64), restore_max=True))
    source = kSource()
    source.p0 = p0
    mask = np.zeros((nx, ny), dtype=bool)
    cx = cy = nx // 2 - 1
    for i, j in [(cx + 40, cy), (cx - 40, cy), (cx, cy + 40), (cx, cy - 40)]:
        mask[i, j] = True
    sensor = kSensor(mask=mask)
    sensor.record = ["p", "ux_staggered", "uy_staggered", "ux", "uy"]
    reference = kspaceFirstOrder(
        grid, medium, source, sensor, backend="python", device="cpu",
        quiet=True, pml_inside=True, pml_size=20, smooth_p0=False,
    )
    sim = kw.Simulation(
        kw.Grid(nx, ny, 1, dx, dy, dx),
        kw.Medium.homogeneous(sound_speed=1500.0, density=1000.0,
                              absorption=0.75, alpha_power=1.5),
        kw.Source.from_initial_pressure(np.ascontiguousarray(p0[:, :, None])),
        kw.Sensor.from_mask(np.ascontiguousarray(mask[:, :, None])),
        solver=kw.SolverType.PSTD,
    )
    sim.set_pml_size(20)
    sim.set_pml_inside(True)
    sim.set_compatibility_mode("reference")
    sim.set_power_law_dispersion(kw.PowerLawDispersion.Causal)
    sim.set_alpha_coeff(0.75)
    sim.set_alpha_power(1.5)
    result = sim.run(
        time_steps=nt, dt=dt,
        record_modes=["p", "ux", "uy", "ux_non_staggered", "uy_non_staggered",
                      "Ix", "Iy", "I_avg_x", "I_avg_y"],
    )
    # Reference returns C-order rows; Kwavers returns x-fastest F-order rows.
    coords_c = [tuple(x) for x in np.argwhere(mask)]
    coords_f = sorted(coords_c, key=lambda ij: ij[0] + nx * ij[1])
    f_to_c = [coords_f.index(ij) for ij in coords_c]

    def matrix(a):
        a = np.asarray(a)
        if a.shape == (nt, 4):
            a = a.T
        assert a.shape == (4, nt)
        assert np.isfinite(a).all()
        return a

    def compare(name, a, b, threshold):
        error = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"{name}: relative L2 = {error:.12g}")
        assert error <= threshold, (name, error, threshold)
        return error

    p = matrix(reference["p"])
    compare("pressure", matrix(result.sensor_data)[f_to_c], p, 1e-8)
    for axis in ("x", "y"):
        raw_ref = matrix(reference["u" + axis + "_staggered"])
        coll_ref = matrix(reference["u" + axis])
        raw_result = matrix(getattr(result, "u" + axis))[f_to_c]
        coll_result = matrix(getattr(result, "u" + axis + "_non_staggered"))[f_to_c]
        compare("u" + axis + " raw", raw_result, raw_ref, 0.01)
        compare("u" + axis + " collocated", coll_result, coll_ref, 0.01)
        wrong = np.linalg.norm(raw_result - coll_ref) / np.linalg.norm(coll_ref)
        print(f"u{axis} wrong-location negative control: {wrong:.12g}")
        assert wrong > 0.05

        # Independent NumPy oracle for the reference's temporal half-step shift.
        phase = np.exp(1j * np.pi * np.fft.fftfreq(nt))
        collocated_t = np.fft.ifft(np.fft.fft(coll_ref, axis=1) * phase, axis=1).real
        intensity = p * collocated_t
        compare("I" + axis, matrix(getattr(result, "i" + axis))[f_to_c], intensity, 0.01)
        compare("I_avg_" + axis, np.asarray(getattr(result, "i_avg_" + axis))[f_to_c],
                intensity.mean(axis=1), 0.01)
