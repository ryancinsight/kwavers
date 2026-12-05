#!/usr/bin/env python3
"""
k-Wave Python Comparison Tests

These tests validate pykwavers simulations against k-wave-python for
consistent numerical behavior in matched scenarios. The tests are
expected to run by default when k-wave-python is available. To temporarily
skip these tests, set:
  KWAVERS_SKIP_KWAVE=1

Author: Ryan Clanton (@ryancinsight)
Date: 2026-02-06
"""

import os

import numpy as np
import pytest

kw = pytest.importorskip("pykwavers")

from pykwavers.comparison import (
    SimulationConfig,
    config_to_pykwavers,
    get_solver_tolerance_profile,
    run_kwave_python,
    run_pykwavers,
)
from pykwavers.kwave_python_bridge import KWAVE_PYTHON_AVAILABLE, compute_error_metrics


requires_kwave = pytest.mark.skipif(
    not KWAVE_PYTHON_AVAILABLE
    or os.getenv("KWAVERS_SKIP_KWAVE", "0") == "1"
    or os.getenv("KWAVERS_RUN_SLOW", "0") != "1",
    reason="Requires k-wave-python and KWAVERS_RUN_SLOW=1 without KWAVERS_SKIP_KWAVE=1",
)

def _build_config(
    grid_shape=(32, 32, 32),
    spacing=0.2e-3,
    sound_speed=1500.0,
    density=1000.0,
    frequency=1e6,
    amplitude=1e5,
    duration=6e-6,
    source_position=None,
    sensor_position=(3.2e-3, 3.2e-3, 3.2e-3),
    pml_size=6,
):
    dx = spacing
    cfl = 0.3
    dt = cfl * dx / sound_speed

    return SimulationConfig(
        grid_shape=grid_shape,
        grid_spacing=(dx, dx, dx),
        sound_speed=sound_speed,
        density=density,
        source_frequency=frequency,
        source_amplitude=amplitude,
        duration=duration,
        source_position=source_position,
        sensor_position=sensor_position,
        pml_size=pml_size,
        dt=dt,
    )


def _assert_metrics(metrics, solver_type="fdtd"):
    """Assert parity metrics using solver-specific tolerances."""
    tolerance = get_solver_tolerance_profile(solver_type)

    assert metrics["l2_error"] < tolerance.l2_max, (
        f"L2 error {metrics['l2_error']:.3f} exceeds {tolerance.l2_max:.3f}"
    )
    assert metrics["linf_error"] < tolerance.linf_max, (
        f"Linf error {metrics['linf_error']:.3f} exceeds {tolerance.linf_max:.3f}"
    )
    assert metrics["correlation"] > tolerance.corr_min, (
        f"Correlation {metrics['correlation']:.3f} below {tolerance.corr_min:.3f}"
    )


@pytest.mark.parametrize(
    ("solver_type", "native_solver", "first_sample"),
    [("pstd", kw.SolverType.PSTD, 0), ("fdtd", kw.SolverType.FDTD, 1)],
)
@pytest.mark.parametrize("source_position", [None, (1.6e-3, 1.6e-3, 0.6e-3)], ids=["plane", "point"])
def test_comparison_preserves_driven_recording_alignment(
    solver_type, native_solver, first_sample, source_position
):
    """Exercise both recorder conventions with the installed native extension."""
    config = _build_config(
        grid_shape=(16, 16, 16),
        duration=6e-7,
        source_position=source_position,
        sensor_position=(1.6e-3, 1.6e-3, 0.6e-3),
        pml_size=3,
    )
    grid, medium, source, sensor, nt, dt = config_to_pykwavers(config)
    native = kw.Simulation(
        grid, medium, source, sensor, solver=native_solver, pml_size=config.pml_size
    ).run(time_steps=nt, dt=dt)

    comparison = run_pykwavers(config, solver_type=solver_type)

    assert native.sensor_data.shape == native.time.shape == (nt,)
    assert np.ptp(native.sensor_data) > 0.0
    np.testing.assert_array_equal(comparison.pressure, native.sensor_data[first_sample:])
    np.testing.assert_array_equal(comparison.time, native.time[: nt - first_sample])


@requires_kwave
def test_plane_wave_fdtd_vs_kwave_python():
    """Compare plane wave propagation between pykwavers (FDTD) and k-wave-python."""
    # Source is placed at z = pml_size (z=6 for pml_size=6) by comparison framework.
    # Sensor at z=20 (4.0e-3/0.2e-3) measures the propagated wave.
    config = _build_config(
        grid_shape=(32, 32, 32),
        spacing=0.2e-3,
        duration=6e-6,
        source_position=None,  # plane wave at z = pml_size
        sensor_position=(3.2e-3, 3.2e-3, 4.0e-3),
    )

    result_kw = run_kwave_python(config)
    result_py = run_pykwavers(config, solver_type="fdtd")

    metrics = compute_error_metrics(result_kw.pressure, result_py.pressure)
    _assert_metrics(metrics)


@requires_kwave
def test_point_source_fdtd_vs_kwave_python():
    """Compare point source propagation between pykwavers (FDTD) and k-wave-python."""
    dx = 0.2e-3
    source_pos = (4 * dx, 16 * dx, 16 * dx)
    sensor_pos = (24 * dx, 16 * dx, 16 * dx)

    config = _build_config(
        grid_shape=(32, 32, 32),
        spacing=dx,
        duration=8e-6,
        source_position=source_pos,
        sensor_position=sensor_pos,
    )

    result_kw = run_kwave_python(config)
    result_py = run_pykwavers(config, solver_type="fdtd")

    metrics = compute_error_metrics(result_kw.pressure, result_py.pressure)
    _assert_metrics(metrics, solver_type="fdtd")


@requires_kwave
def test_plane_wave_pstd_vs_kwave_python():
    """Compare plane wave propagation between pykwavers (PSTD) and k-wave-python."""
    config = _build_config(
        grid_shape=(32, 32, 32),
        spacing=0.2e-3,
        duration=6e-6,
        source_position=None,
        sensor_position=(3.2e-3, 3.2e-3, 4.0e-3),
    )

    result_kw = run_kwave_python(config)
    result_py = run_pykwavers(config, solver_type="pstd")

    assert result_py.pressure.shape == result_py.time.shape == result_kw.pressure.shape
    np.testing.assert_allclose(result_py.time, result_kw.time, rtol=1e-14, atol=0.0)
    metrics = compute_error_metrics(result_kw.pressure, result_py.pressure)
    _assert_metrics(metrics, solver_type="pstd")
    # A one-step shift used to yield roughly 0.25 L2 on this lossless fixture.
    assert metrics["l2_error"] < 1e-3
