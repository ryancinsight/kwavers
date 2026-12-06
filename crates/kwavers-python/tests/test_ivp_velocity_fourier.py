"""Independent periodic standing-mode oracle for the IVP recording contract."""

import numpy as np
import pykwavers as kw


def test_ivp_pressure_and_raw_velocity_use_matching_leapfrog_levels():
    nx, ny, nz = 64, 32, 1
    dx, c, rho = 1e-4, 1500.0, 1000.0
    dt = 0.3 * dx / c
    nt = 48
    k = 2 * np.pi * 4 / (nx * dx)
    x = np.arange(nx) * dx
    p0 = np.broadcast_to(np.cos(k * x)[:, None, None], (nx, ny, nz)).copy()
    # Deliberately asymmetric coordinates; F-order differs from C-order.
    coords = [(11, 2, 0), (3, 7, 0), (21, 9, 0)]
    mask = np.zeros((nx, ny, nz), dtype=bool)
    for coord in coords:
        mask[coord] = True

    grid = kw.Grid(nx, ny, nz, dx, dx, dx)
    # Explicit zero-valued coefficients: the homogeneous Python constructor
    # currently retains the Rust default water loss when absorption=0.0.
    # Uniform arrays preserve homogeneous physics without inheriting that loss.
    shape = (nx, ny, nz)
    medium = kw.Medium(
        np.full(shape, c),
        np.full(shape, rho),
        absorption=np.zeros(shape),
        alpha_power=2.0,
        nonlinearity=np.zeros(shape),
    )
    source = kw.Source.from_initial_pressure(p0)
    sim = kw.Simulation(grid, medium, source, kw.Sensor.from_mask(mask), solver=kw.SolverType.PSTD)
    sim.set_pml_alpha(0.0)
    sim.set_pml_inside(True)
    sim.set_compatibility_mode("reference")
    result = sim.run(time_steps=nt, dt=dt, record_modes=["p", "ux", "uy", "ux_non_staggered"])

    t = np.arange(nt) * dt
    xs = np.array([i for i, _, _ in coords])[:, None] * dx
    p_expected = np.cos(k * xs) * np.cos(c * k * t)
    ux_expected = np.sin(k * (xs + dx / 2)) * np.sin(c * k * (t - dt / 2)) / (rho * c)
    for name, actual, expected in (
        ("Fourier pressure", result.sensor_data, p_expected),
        ("Fourier raw ux", result.ux, ux_expected),
    ):
        print(f"{name}: relative L2 = {np.linalg.norm(actual - expected) / np.linalg.norm(expected):.12g}")
    np.testing.assert_allclose(result.sensor_data, p_expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.ux, ux_expected, rtol=0, atol=1e-12 / (rho * c))
    np.testing.assert_allclose(result.uy, 0, rtol=0, atol=1e-12 / (rho * c))
    assert np.max(np.abs(ux_expected[:, 0])) > 1e-8
    ux_collocated = np.sin(k * xs) * np.sin(c * k * (t - dt / 2)) / (rho * c)
    np.testing.assert_allclose(result.ux_non_staggered, ux_collocated, rtol=0, atol=1e-12 / (rho * c))
    assert np.linalg.norm(result.ux - result.ux_non_staggered) / np.linalg.norm(result.ux) > 0.05
