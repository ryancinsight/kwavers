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
    failures = tolerance.failures(metrics)
    assert not failures, f"{solver_type} parity: " + "; ".join(failures)


def _tone_burst_trace():
    t = np.arange(600) * 4e-8
    return 1e5 * np.sin(2 * np.pi * 1e6 * (t - 6e-6)) * np.exp(-(((t - 6e-6) / 1.5e-6) ** 2))


_PURE_GAIN_CORRELATION_MIN = 0.999


def _gain_metrics(gain):
    reference = _tone_burst_trace()
    metrics = compute_error_metrics(reference, gain * reference)
    assert metrics["correlation"] > _PURE_GAIN_CORRELATION_MIN
    assert np.isclose(metrics["rms_ratio"], gain)
    return metrics


@pytest.mark.parametrize("solver_type", ["fdtd", "pstd", "hybrid"])
@pytest.mark.parametrize("gain", [0.001, 0.1, 0.5, 2.0, 10.0])
def test_profiles_reject_a_pure_gain_error(solver_type, gain):
    """A correctly shaped trace with the wrong amplitude must fail every profile.

    Relative L2 and L∞ of ``s·ref`` are ``|s - 1|`` and its correlation is 1, so
    the old FDTD profile (L2 < 1.5) passed any gain from 0 to 2.5 and the old
    PSTD profile (L2 < 0.9) any gain from 0.1 to 1.9 (#1512).
    """
    assert not get_solver_tolerance_profile(solver_type).accepts(_gain_metrics(gain))


@pytest.mark.parametrize("solver_type", ["pstd", "hybrid"])
@pytest.mark.parametrize("gain", [0.95, 1.05])
def test_spectral_profiles_reject_a_five_percent_gain_error(solver_type, gain):
    """The documented criterion admits no more than a 2 % amplitude error."""
    assert not get_solver_tolerance_profile(solver_type).accepts(_gain_metrics(gain))


@pytest.mark.parametrize("gain", [0.8, 1.2])
def test_fdtd_amplitude_bound_alone_rejects_a_twenty_percent_gain(gain):
    """Only ``amplitude_ratio_tol`` stands between FDTD and a 20 % gain error.

    ``s·ref`` scores L2 = L∞ = 0.2 and r = 1, inside the FDTD L2 (0.25), L∞
    (0.40) and correlation (0.98) bounds, so the rejection must come from the
    15 % amplitude bound and from nothing else. For PSTD and hybrid the 2 %
    bound is implied by L2 < 0.01 (|‖t‖ - ‖r‖| ≤ ‖t - r‖), so FDTD is where the
    amplitude check carries weight (#1512).
    """
    profile = get_solver_tolerance_profile("fdtd")
    metrics = _gain_metrics(gain)
    assert metrics["l2_error"] < profile.l2_max
    assert metrics["linf_error"] < profile.linf_max
    assert metrics["correlation"] > profile.corr_min
    failures = profile.failures(metrics)
    assert len(failures) == 1, failures
    assert failures[0].startswith("|rms ratio - 1|"), failures
    assert not profile.accepts(metrics)


@pytest.mark.parametrize("solver_type", ["fdtd", "pstd", "hybrid"])
def test_profiles_accept_the_reference_itself(solver_type):
    """The bounds are not so tight that an exact match fails them."""
    reference = _tone_burst_trace()
    metrics = compute_error_metrics(reference, reference.copy())
    assert get_solver_tolerance_profile(solver_type).accepts(metrics)


@pytest.mark.parametrize(
    ("solver_type", "native_solver"),
    [("pstd", kw.SolverType.PSTD), ("fdtd", kw.SolverType.FDTD)],
)
@pytest.mark.parametrize("source_position", [None, (1.6e-3, 1.6e-3, 0.6e-3)], ids=["plane", "point"])
def test_comparison_preserves_driven_recording_alignment(
    solver_type, native_solver, source_position
):
    """Verify both solvers keep every driven sample through the comparison runner."""
    config = _build_config(
        grid_shape=(16, 16, 16),
        duration=6e-7,
        source_position=source_position,
        sensor_position=(1.6e-3, 1.6e-3, 0.6e-3),
        pml_size=3,
    )
    grid, medium, source, sensor, nt, dt = config_to_pykwavers(config)
    native_sim = kw.Simulation(
        grid, medium, source, sensor, solver=native_solver, pml_size=config.pml_size
    )
    native_sim.set_pml_alpha(2.0)
    native = native_sim.run(time_steps=nt, dt=dt)

    comparison = run_pykwavers(config, solver_type=solver_type)

    assert native.sensor_data.shape == native.time.shape == (nt,)
    assert np.ptp(native.sensor_data) > 0.0
    np.testing.assert_array_equal(comparison.pressure, native.sensor_data)
    np.testing.assert_array_equal(comparison.time, native.time)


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
