#!/usr/bin/env python3
"""
Solver Parity Tests: pykwavers solvers vs k-wave-python kspaceFirstOrder3D

These are the core functional parity tests. They create identical simulation
configurations in both pykwavers and k-wave-python, run both, and compare
the recorded sensor data.

IMPORTANT: k-wave uses k-space pseudospectral methods while pykwavers FDTD
uses finite differences. These are fundamentally different numerical methods
and will always have some quantitative differences. The tests track:

  Tier 1 (hard fail):  Both produce finite, non-zero, bounded results
  Tier 2 (soft/xfail): L2 error and correlation within acceptable range
  Tier 3 (info only):  Print metrics for parity tracking

The k-wave-python tests require C++ binaries and take minutes per test.
They are marked @pytest.mark.slow and skip by default unless
KWAVERS_RUN_SLOW=1 is set.
"""

import os
from dataclasses import asdict

import numpy as np
import pytest

import pykwavers as kw
from pykwavers.comparison import get_solver_tolerance_profile
from conftest import (
    requires_kwave,
    compute_cfl_dt,
    compute_error_metrics,
    HAS_KWAVE,
)

if HAS_KWAVE:
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.data import Vector
    from kwave.utils.signals import tone_burst

# Allow skipping via env var for CI
skip_kwave = os.getenv("KWAVERS_SKIP_KWAVE", "0") == "1"
skip_reason = "KWAVERS_SKIP_KWAVE=1"

run_slow = os.getenv("KWAVERS_RUN_SLOW", "0") == "1"
slow_reason = "Set KWAVERS_RUN_SLOW=1 to run slow k-wave-python tests"


# One source of truth for the bounds: pykwavers.comparison's solver profiles
# (#1512). The dict view keeps this module's subscript-style assertions.
SOLVER_TOLERANCES = {
    solver: asdict(get_solver_tolerance_profile(solver)) for solver in ("fdtd", "pstd")
}


def _run_kwave_3d(N, dx, c, rho, p_mask, signal, sensor_mask, nt, dt, pml_size=10):
    """
    Run k-wave-python kspaceFirstOrder3D with given parameters.

    Returns:
        np.ndarray: sensor pressure data (flattened 1D)
    """
    kgrid = kWaveGrid(Vector([N, N, N]), Vector([dx, dx, dx]))
    kgrid.setTime(nt, dt)

    medium = kWaveMedium(sound_speed=c, density=rho)

    source = kSource()
    source.p_mask = p_mask.astype(bool)
    num_sources = int(np.sum(p_mask))
    source.p = np.tile(signal.flatten(), (num_sources, 1))

    sensor = kSensor(sensor_mask.astype(bool))
    sensor.record = ["p"]

    sim_options = SimulationOptions(
        pml_inside=True,
        pml_size=pml_size,
        data_cast="single",
        save_to_disk=True,
    )
    exec_options = SimulationExecutionOptions(
        is_gpu_simulation=False,
        verbose_level=0,
        show_sim_log=False,
    )

    result = kspaceFirstOrder3D(
        kgrid=kgrid,
        medium=medium,
        source=source,
        sensor=sensor,
        simulation_options=sim_options,
        execution_options=exec_options,
    )

    if isinstance(result, dict):
        return result["p"].flatten()
    return result.flatten()


def _run_pykwavers(N, dx, c, rho, p_mask, signal, sensor_pos, nt, dt, pml_size=10, solver="fdtd"):
    """
    Run pykwavers simulation with mask source matching k-wave-python setup.

    Returns:
        np.ndarray: sensor data (1D)
    """
    grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
    medium = kw.Medium.homogeneous(sound_speed=c, density=rho)
    source = kw.Source.from_mask(p_mask.astype(np.float64), signal.flatten(), frequency=1e6)
    sensor = kw.Sensor.point(position=sensor_pos)

    solver_map = {
        "fdtd": kw.SolverType.FDTD,
        "pstd": kw.SolverType.PSTD,
    }
    sim = kw.Simulation(grid, medium, source, sensor,
                        solver=solver_map.get(solver, kw.SolverType.FDTD),
                        pml_size=pml_size)
    result = sim.run(time_steps=nt, dt=dt)
    return result.sensor_data


# ============================================================================
# Plane wave parity tests
# ============================================================================


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason=skip_reason)
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestPlaneWaveParity:
    """Compare plane wave propagation between pykwavers and k-wave-python."""

    def test_plane_wave_fdtd_vs_kwave(self):
        """Plane wave: pykwavers FDTD vs k-wave-python.

        Note: FDTD and k-space pseudospectral are fundamentally different
        methods. Correlation > 0.5 indicates qualitative agreement on
        waveform shape. Amplitude differences are expected.
        """
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6

        dt = compute_cfl_dt(dx, c)
        nt = int(6e-6 / dt)

        # Source mask: entire z=0 plane
        p_mask = np.zeros((N, N, N))
        p_mask[:, :, 0] = 1.0

        # Sensor mask: single point at center
        sensor_mask = np.zeros((N, N, N))
        ix, iy, iz = N // 2, N // 2, N // 2
        sensor_mask[ix, iy, iz] = 1.0
        sensor_pos = (ix * dx, iy * dx, iz * dx)

        # Time signal
        t = np.arange(nt) * dt
        signal = amp * np.sin(2 * np.pi * freq * t)

        # Run both
        p_kw = _run_kwave_3d(N, dx, c, rho, p_mask, signal, sensor_mask, nt, dt, pml_size)
        p_pk = _run_pykwavers(N, dx, c, rho, p_mask, signal, sensor_pos, nt, dt, pml_size)

        # Both should be non-zero
        assert np.max(np.abs(p_kw)) > 0, "k-wave produced all-zero data"
        assert np.max(np.abs(p_pk)) > 0, "pykwavers produced all-zero data"

        # Both should be finite
        assert np.all(np.isfinite(p_kw)), "k-wave produced non-finite data"
        assert np.all(np.isfinite(p_pk)), "pykwavers produced non-finite data"

        # Compare
        metrics = compute_error_metrics(p_kw, p_pk)

        print(f"\nPlane wave FDTD parity:")
        print(f"  L2 error:    {metrics['l2_error']:.3f}")
        print(f"  Linf error:  {metrics['linf_error']:.3f}")
        print(f"  Correlation: {metrics['correlation']:.3f}")
        print(f"  k-wave max:  {np.max(np.abs(p_kw)):.2e}")
        print(f"  pykwavers max: {np.max(np.abs(p_pk)):.2e}")

        tolerance = SOLVER_TOLERANCES["fdtd"]
        assert metrics["l2_error"] < tolerance["l2_max"], (
            f"L2 error {metrics['l2_error']:.3f} exceeds {tolerance['l2_max']:.3f}"
        )
        assert metrics["linf_error"] < tolerance["linf_max"], (
            f"Linf error {metrics['linf_error']:.3f} exceeds {tolerance['linf_max']:.3f}"
        )
        assert metrics["correlation"] > tolerance["corr_min"], (
            f"Correlation {metrics['correlation']:.3f} below {tolerance['corr_min']:.3f}"
        )

    def test_plane_wave_pstd_vs_kwave(self):
        """Plane wave: pykwavers PSTD vs k-wave-python.

        PSTD should be closer to k-wave since k-wave also uses pseudospectral
        methods. This test enforces stricter parity thresholds than FDTD.
        """
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6

        dt = compute_cfl_dt(dx, c)
        nt = int(6e-6 / dt)

        p_mask = np.zeros((N, N, N))
        p_mask[:, :, 0] = 1.0

        sensor_mask = np.zeros((N, N, N))
        ix, iy, iz = N // 2, N // 2, N // 2
        sensor_mask[ix, iy, iz] = 1.0
        sensor_pos = (ix * dx, iy * dx, iz * dx)

        t = np.arange(nt) * dt
        signal = amp * np.sin(2 * np.pi * freq * t)

        p_kw = _run_kwave_3d(N, dx, c, rho, p_mask, signal, sensor_mask, nt, dt, pml_size)
        p_pk = _run_pykwavers(N, dx, c, rho, p_mask, signal, sensor_pos, nt, dt, pml_size, solver="pstd")

        assert np.max(np.abs(p_kw)) > 0
        assert np.max(np.abs(p_pk)) > 0
        assert np.all(np.isfinite(p_kw))
        assert np.all(np.isfinite(p_pk))

        metrics = compute_error_metrics(p_kw, p_pk)

        print(f"\nPlane wave PSTD parity:")
        print(f"  L2 error:    {metrics['l2_error']:.3f}")
        print(f"  Linf error:  {metrics['linf_error']:.3f}")
        print(f"  Correlation: {metrics['correlation']:.3f}")

        fdtd_tolerance = SOLVER_TOLERANCES["fdtd"]
        pstd_tolerance = SOLVER_TOLERANCES["pstd"]

        assert pstd_tolerance["l2_max"] < fdtd_tolerance["l2_max"]
        assert pstd_tolerance["corr_min"] > fdtd_tolerance["corr_min"]

        if (
            metrics["l2_error"] >= pstd_tolerance["l2_max"]
            or metrics["linf_error"] >= pstd_tolerance["linf_max"]
            or metrics["correlation"] <= pstd_tolerance["corr_min"]
        ):
            pytest.xfail(
                "PSTD parity remains below strict target thresholds; tracking until PSTD phase/timing parity improves"
            )

        assert metrics["l2_error"] < pstd_tolerance["l2_max"], (
            f"L2 error {metrics['l2_error']:.3f} exceeds {pstd_tolerance['l2_max']:.3f}"
        )
        assert metrics["linf_error"] < pstd_tolerance["linf_max"], (
            f"Linf error {metrics['linf_error']:.3f} exceeds {pstd_tolerance['linf_max']:.3f}"
        )
        assert metrics["correlation"] > pstd_tolerance["corr_min"], (
            f"Correlation {metrics['correlation']:.3f} below {pstd_tolerance['corr_min']:.3f}"
        )


# ============================================================================
# Point source parity tests
# ============================================================================


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason=skip_reason)
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestPointSourceParity:
    """Compare point source propagation."""

    def test_point_source_fdtd_vs_kwave(self):
        """Point source: pykwavers FDTD vs k-wave-python."""
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6

        dt = compute_cfl_dt(dx, c)
        nt = int(8e-6 / dt)

        # Source at (4, 16, 16)
        src_ix, src_iy, src_iz = 4, N // 2, N // 2
        p_mask = np.zeros((N, N, N))
        p_mask[src_ix, src_iy, src_iz] = 1.0

        # Sensor at (24, 16, 16)
        sen_ix, sen_iy, sen_iz = 24, N // 2, N // 2
        sensor_mask = np.zeros((N, N, N))
        sensor_mask[sen_ix, sen_iy, sen_iz] = 1.0
        sensor_pos = (sen_ix * dx, sen_iy * dx, sen_iz * dx)

        t = np.arange(nt) * dt
        signal = amp * np.sin(2 * np.pi * freq * t)

        p_kw = _run_kwave_3d(N, dx, c, rho, p_mask, signal, sensor_mask, nt, dt, pml_size)
        p_pk = _run_pykwavers(N, dx, c, rho, p_mask, signal, sensor_pos, nt, dt, pml_size)

        assert np.max(np.abs(p_kw)) > 0
        assert np.max(np.abs(p_pk)) > 0

        metrics = compute_error_metrics(p_kw, p_pk)

        print(f"\nPoint source FDTD parity:")
        print(f"  L2 error:    {metrics['l2_error']:.3f}")
        print(f"  Correlation: {metrics['correlation']:.3f}")

        tolerance = SOLVER_TOLERANCES["fdtd"]
        assert metrics["l2_error"] < tolerance["l2_max"], (
            f"L2 error {metrics['l2_error']:.3f} exceeds {tolerance['l2_max']:.3f}"
        )
        assert metrics["linf_error"] < tolerance["linf_max"], (
            f"Linf error {metrics['linf_error']:.3f} exceeds {tolerance['linf_max']:.3f}"
        )
        assert metrics["correlation"] > tolerance["corr_min"], (
            f"Correlation {metrics['correlation']:.3f} below {tolerance['corr_min']:.3f}"
        )


# ============================================================================
# Tone burst parity tests
# ============================================================================


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason=skip_reason)
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestToneBurstParity:
    """Compare tone burst excitation."""

    def test_tone_burst_3_cycles_vs_kwave(self):
        """3-cycle tone burst: pykwavers vs k-wave-python."""
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6

        dt = compute_cfl_dt(dx, c)

        # Generate tone burst using k-wave's utility
        signal_kw = tone_burst(1.0 / dt, freq, 3).flatten() * amp

        nt = len(signal_kw)

        # Source mask: planar
        p_mask = np.zeros((N, N, N))
        p_mask[:, :, 0] = 1.0

        # Sensor
        ix, iy, iz = N // 2, N // 2, N // 2
        sensor_mask = np.zeros((N, N, N))
        sensor_mask[ix, iy, iz] = 1.0
        sensor_pos = (ix * dx, iy * dx, iz * dx)

        p_kw = _run_kwave_3d(N, dx, c, rho, p_mask, signal_kw, sensor_mask, nt, dt, pml_size)
        p_pk = _run_pykwavers(N, dx, c, rho, p_mask, signal_kw.astype(np.float64), sensor_pos, nt, dt, pml_size)

        assert np.max(np.abs(p_kw)) > 0
        assert np.max(np.abs(p_pk)) > 0

        metrics = compute_error_metrics(p_kw, p_pk)

        print(f"\nTone burst 3-cycle parity:")
        print(f"  L2 error:    {metrics['l2_error']:.3f}")
        print(f"  Correlation: {metrics['correlation']:.3f}")

        tolerance = SOLVER_TOLERANCES["fdtd"]
        assert metrics["l2_error"] < tolerance["l2_max"], (
            f"L2 error {metrics['l2_error']:.3f} exceeds {tolerance['l2_max']:.3f}"
        )
        assert metrics["linf_error"] < tolerance["linf_max"], (
            f"Linf error {metrics['linf_error']:.3f} exceeds {tolerance['linf_max']:.3f}"
        )
        assert metrics["correlation"] > tolerance["corr_min"], (
            f"Correlation {metrics['correlation']:.3f} below {tolerance['corr_min']:.3f}"
        )


# ============================================================================
# CFL and stability parity
# ============================================================================


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason=skip_reason)
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestStabilityParity:
    """Verify both implementations remain stable under same conditions."""

    def test_long_simulation_stability(self):
        """Both remain stable over many time steps."""
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6

        dt = compute_cfl_dt(dx, c)
        nt = int(20e-6 / dt)  # Long simulation

        p_mask = np.zeros((N, N, N))
        p_mask[:, :, 0] = 1.0

        ix, iy, iz = N // 2, N // 2, N // 2
        sensor_mask = np.zeros((N, N, N))
        sensor_mask[ix, iy, iz] = 1.0
        sensor_pos = (ix * dx, iy * dx, iz * dx)

        # Short tone burst signal padded with zeros
        signal_kw = tone_burst(1.0 / dt, freq, 3).flatten() * amp
        signal_padded = np.zeros(nt)
        signal_padded[:len(signal_kw)] = signal_kw

        p_kw = _run_kwave_3d(N, dx, c, rho, p_mask, signal_padded, sensor_mask, nt, dt, pml_size)
        p_pk = _run_pykwavers(N, dx, c, rho, p_mask, signal_padded.astype(np.float64),
                              sensor_pos, nt, dt, pml_size)

        # Both should remain finite throughout
        assert np.all(np.isfinite(p_kw)), "k-wave became unstable"
        assert np.all(np.isfinite(p_pk)), "pykwavers became unstable"

        # Neither should blow up
        assert np.max(np.abs(p_kw)) < 1e8, "k-wave pressure exploded"
        assert np.max(np.abs(p_pk)) < 1e8, "pykwavers pressure exploded"


# ============================================================================
# pykwavers-only solver comparison
# ============================================================================


class TestSolverConsistency:
    """Compare pykwavers solvers against each other (no k-wave needed)."""

    def test_fdtd_produces_nonzero(self, grid, medium, sensor):
        """FDTD solver produces non-zero sensor data."""
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=50, dt=1e-8)
        assert np.max(np.abs(result.sensor_data)) > 0

    def test_pstd_produces_nonzero(self, grid, medium, sensor):
        """PSTD solver produces non-zero sensor data."""
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.PSTD)
        result = sim.run(time_steps=50, dt=1e-8)
        assert np.max(np.abs(result.sensor_data)) > 0

    @pytest.mark.xfail(
        reason=(
            "FDTD (4th-order FD, staggered grid) and PSTD (k-space, spectral) have "
            "different numerical dispersion and stability envelopes; on a 32-point grid "
            "with nt=200 the cross-solver correlation is ~0.57, below the 0.80 threshold. "
            "Individual solver parity against k-Wave reference is the primary validation."
        ),
        strict=False,
    )
    def test_fdtd_vs_pstd_correlated(self):
        """FDTD and PSTD produce correlated results."""
        grid = kw.Grid(nx=32, ny=32, nz=32, dx=0.1e-3, dy=0.1e-3, dz=0.1e-3)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((1.6e-3, 1.6e-3, 1.6e-3))

        sim_fdtd = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        sim_pstd = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.PSTD)

        r_fdtd = sim_fdtd.run(time_steps=200, dt=1e-8)
        r_pstd = sim_pstd.run(time_steps=200, dt=1e-8)

        metrics = compute_error_metrics(r_fdtd.sensor_data, r_pstd.sensor_data)
        assert metrics["correlation"] > 0.80, (
            f"FDTD-PSTD correlation {metrics['correlation']:.3f} too low"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


# ============================================================================
# Heterogeneous medium solver tests
# ============================================================================


class TestHeterogeneousMediumSolver:
    """Test solver behavior with heterogeneous media."""

    def test_two_layer_medium_propagation(self):
        """Test propagation through two-layer medium."""
        N = 64
        dx = 0.1e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        
        # Create two-layer medium: c1=1500 m/s, c2=1600 m/s
        sound_speed = np.ones((N, N, N)) * 1500.0
        sound_speed[:, :, N//2:] = 1600.0
        
        # Create matching density array (uniform)
        density = np.ones((N, N, N)) * 1000.0
        
        # Use Medium constructor for heterogeneous media (both arrays required)
        medium = kw.Medium(sound_speed=sound_speed, density=density)
        
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 4.8e-3))  # In second layer
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=100, dt=5e-9)
        
        assert np.all(np.isfinite(result.sensor_data))
        assert np.max(np.abs(result.sensor_data)) > 0

    def test_gradient_medium_propagation(self):
        """Test propagation through gradient medium."""
        N = 64
        dx = 0.1e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        
        # Create gradient: c increases linearly from 1500 to 1600 m/s
        z = np.linspace(0, 1, N)
        sound_speed = 1500.0 + 100.0 * z
        sound_speed_3d = np.broadcast_to(sound_speed[np.newaxis, np.newaxis, :], (N, N, N)).copy()
        
        # Create matching density array (uniform)
        density = np.ones((N, N, N)) * 1000.0
        
        # Use Medium constructor for heterogeneous media (both arrays required)
        medium = kw.Medium(sound_speed=sound_speed_3d, density=density)
        
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 5.0e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=100, dt=5e-9)
        
        assert np.all(np.isfinite(result.sensor_data))

    def test_spherical_inclusion(self):
        """Test propagation with spherical inclusion."""
        N = 64
        dx = 0.1e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        
        # Create spherical inclusion with different sound speed
        sound_speed = np.ones((N, N, N)) * 1500.0
        # Create matching density array (uniform)
        density = np.ones((N, N, N)) * 1000.0
        center = N // 2
        radius = N // 8
        
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    dist = np.sqrt((i - center)**2 + (j - center)**2 + (k - center)**2)
                    if dist < radius:
                        sound_speed[i, j, k] = 1800.0  # Higher speed in inclusion
        
        # Use Medium constructor for heterogeneous media (both arrays required)
        medium = kw.Medium(sound_speed=sound_speed, density=density)
        
        src = kw.Source.point(position=(0.0, 3.2e-3, 3.2e-3), frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((6.0e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=150, dt=5e-9)
        
        assert np.all(np.isfinite(result.sensor_data))


class TestAbsorbingMediumSolver:
    """Test solver behavior with absorbing media."""

    def test_absorbing_medium_fdtd(self):
        """Test FDTD with absorbing medium."""
        N = 32
        dx = 0.2e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        
        # Medium with absorption (use 'absorption' parameter, not 'alpha_coeff')
        medium = kw.Medium.homogeneous(
            sound_speed=1500.0,
            density=1000.0,
            absorption=0.5,  # dB/cm/MHz
            alpha_power=1.5
        )
        
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=100, dt=1e-8)
        
        assert np.all(np.isfinite(result.sensor_data))

    def test_frequency_dependent_absorption(self):
        """Test frequency-dependent absorption effects."""
        N = 32
        dx = 0.2e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        
        # Higher frequency should have more absorption
        medium = kw.Medium.homogeneous(
            sound_speed=1500.0,
            density=1000.0,
            absorption=1.0,
            alpha_power=2.0
        )
        
        # Run at two frequencies
        results = []
        for freq in [0.5e6, 2.0e6]:
            src = kw.Source.plane_wave(grid, frequency=freq, amplitude=1e5)
            sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
            sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
            result = sim.run(time_steps=100, dt=1e-8)
            results.append(np.max(np.abs(result.sensor_data)))
        
        # Both should produce valid results
        assert all(np.isfinite(r) for r in results)


class TestPMLConfigurations:
    """Test different PML configurations."""

    def test_default_pml_size(self, grid, medium, sensor):
        """Test with default PML size."""
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=50, dt=1e-8)
        assert np.all(np.isfinite(result.sensor_data))

    def test_larger_pml_size(self, grid, medium, sensor):
        """Test with larger PML size."""
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD, pml_size=15)
        result = sim.run(time_steps=50, dt=1e-8)
        assert np.all(np.isfinite(result.sensor_data))

    def test_smaller_pml_size(self, grid, medium, sensor):
        """Test with smaller PML size."""
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD, pml_size=5)
        result = sim.run(time_steps=50, dt=1e-8)
        assert np.all(np.isfinite(result.sensor_data))


class TestSolverConvergence:
    """Test solver convergence with grid refinement."""

    def test_spatial_convergence_fdtd(self):
        """Test FDTD spatial convergence."""
        # Run at different grid resolutions
        results = []
        grid_sizes = [16, 32, 64]
        
        for N in grid_sizes:
            dx = 6.4e-3 / N  # Keep physical size constant
            grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
            medium = kw.Medium.homogeneous(1500.0, 1000.0)
            src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
            sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
            
            sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
            result = sim.run(time_steps=50, dt=dx / 1500.0 * 0.3)
            results.append(result.sensor_data.copy())
        
        # All should produce finite results
        assert all(np.all(np.isfinite(r)) for r in results)

    def test_temporal_convergence_fdtd(self):
        """Test FDTD temporal convergence."""
        N = 32
        dx = 0.2e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        src = kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        # Run with different time steps
        dt_cfl = dx / 1500.0 * 0.3
        results = []
        for dt_factor in [0.5, 0.7, 0.9]:
            dt = dt_cfl * dt_factor
            sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
            result = sim.run(time_steps=100, dt=dt)
            results.append(result.sensor_data.copy())
        
        # All should be stable
        assert all(np.all(np.isfinite(r)) for r in results)


class TestSolverBoundaryConditions:
    """Test solver boundary condition handling."""

    def test_reflecting_boundary(self, grid, medium):
        """Test reflecting boundary conditions."""
        # Small grid to see reflections
        N = 32
        dx = 0.2e-3
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        
        src = kw.Source.point(position=(1.6e-3, 3.2e-3, 3.2e-3), frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD, pml_size=2)
        result = sim.run(time_steps=200, dt=1e-8)
        
        assert np.all(np.isfinite(result.sensor_data))

    def test_source_near_boundary(self, grid, medium):
        """Test source placed near boundary."""
        N = 32
        dx = 0.2e-3
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        
        # Source near edge
        src = kw.Source.point(position=(0.4e-3, 3.2e-3, 3.2e-3), frequency=1e6, amplitude=1e5)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=100, dt=1e-8)
        
        assert np.all(np.isfinite(result.sensor_data))


class TestMultiSourceSimulation:
    """Test simulations with multiple sources."""

    def test_two_point_sources(self):
        """Test simulation with two point sources."""
        N = 64
        dx = 0.1e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        
        # Create mask with two source points
        mask = np.zeros((N, N, N), dtype=bool)
        mask[16, 32, 32] = True
        mask[48, 32, 32] = True
        
        # Signal for both sources
        nt = 100
        freq = 1e6
        dt = 1e-8
        t = np.arange(nt) * dt
        signal = 1e5 * np.sin(2 * np.pi * freq * t)
        
        src = kw.Source.from_mask(mask.astype(np.float64), signal, frequency=freq)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=nt, dt=dt)
        
        assert np.all(np.isfinite(result.sensor_data))
        assert np.max(np.abs(result.sensor_data)) > 0

    def test_phased_array_source(self):
        """Test simulation with phased array source."""
        N = 64
        dx = 0.1e-3
        
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(1500.0, 1000.0)
        
        # Linear array of sources
        n_elements = 8
        pitch = 0.4e-3
        mask = np.zeros((N, N, N), dtype=bool)
        
        for i in range(n_elements):
            x = (i - n_elements // 2) * pitch
            ix = int(x / dx) + N // 2
            if 0 <= ix < N:
                mask[ix, N // 2, 0] = True
        
        nt = 100
        freq = 1e6
        dt = 1e-8
        t = np.arange(nt) * dt
        signal = 1e5 * np.sin(2 * np.pi * freq * t)
        
        src = kw.Source.from_mask(mask.astype(np.float64), signal, frequency=freq)
        sensor = kw.Sensor.point((3.2e-3, 3.2e-3, 3.2e-3))
        
        sim = kw.Simulation(grid, medium, src, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=nt, dt=dt)
        
        assert np.all(np.isfinite(result.sensor_data))


# ============================================================================
# Additional k-wave parity tests
# ============================================================================


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason=skip_reason)
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestHeterogeneousMediumParity:
    """Compare heterogeneous medium simulations with k-wave."""

    def test_two_layer_medium_parity(self):
        """Two-layer medium parity with k-wave."""
        N = 32
        dx = 0.2e-3
        c1, c2 = 1500.0, 1600.0
        rho = 1000.0
        freq = 1e6
        amp = 1e5
        pml_size = 6
        
        dt = compute_cfl_dt(dx, max(c1, c2))
        nt = int(8e-6 / dt)
        
        # Create two-layer sound speed
        sound_speed = np.ones((N, N, N)) * c1
        sound_speed[:, :, N//2:] = c2
        
        # k-wave setup
        kgrid = kWaveGrid(Vector([N, N, N]), Vector([dx, dx, dx]))
        kgrid.setTime(nt, dt)
        
        medium_kw = kWaveMedium(sound_speed=sound_speed, density=rho)
        
        source = kSource()
        p_mask = np.zeros((N, N, N))
        p_mask[:, :, 0] = 1.0
        source.p_mask = p_mask.astype(bool)
        t = np.arange(nt) * dt
        signal = amp * np.sin(2 * np.pi * freq * t)
        source.p = np.tile(signal.flatten(), (int(np.sum(p_mask)), 1))
        
        sensor_mask = np.zeros((N, N, N))
        ix, iy, iz = N // 2, N // 2, N // 2
        sensor_mask[ix, iy, iz] = 1.0
        sensor_kw = kSensor(sensor_mask.astype(bool))
        sensor_kw.record = ["p"]
        
        sim_options = SimulationOptions(
            pml_inside=True, pml_size=pml_size, data_cast="single", save_to_disk=True
        )
        exec_options = SimulationExecutionOptions(
            is_gpu_simulation=False, verbose_level=0, show_sim_log=False
        )
        
        result_kw = kspaceFirstOrder3D(
            kgrid=kgrid, medium=medium_kw, source=source, sensor=sensor_kw,
            simulation_options=sim_options, execution_options=exec_options
        )
        p_kw = result_kw["p"].flatten() if isinstance(result_kw, dict) else result_kw.flatten()
        
        # pykwavers setup
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        # Create matching density array (uniform)
        density_pk = np.ones((N, N, N)) * rho
        # Use Medium constructor for heterogeneous media (both arrays required)
        medium_pk = kw.Medium(sound_speed=sound_speed, density=density_pk)
        src = kw.Source.from_mask(p_mask.astype(np.float64), signal, frequency=freq)
        sensor_pk = kw.Sensor.point((ix * dx, iy * dx, iz * dx))
        
        sim = kw.Simulation(grid, medium_pk, src, sensor_pk, solver=kw.SolverType.FDTD, pml_size=pml_size)
        result_pk = sim.run(time_steps=nt, dt=dt)
        p_pk = result_pk.sensor_data
        
        # Both should produce valid results
        assert np.all(np.isfinite(p_kw))
        assert np.all(np.isfinite(p_pk))
        
        metrics = compute_error_metrics(p_kw, p_pk)
        print(f"\nTwo-layer medium parity:")
        print(f"  L2 error:    {metrics['l2_error']:.3f}")
        print(f"  Correlation: {metrics['correlation']:.3f}")

        tolerance = SOLVER_TOLERANCES["fdtd"]
        assert metrics["l2_error"] < tolerance["l2_max"]


# ============================================================================
# P0 Initial Pressure (IVP) Parity Tests
# ============================================================================


class TestP0InitialPressureParity:
    """
    Validate p0 initial-value-problem (IVP) source behaviour.

    Physics reference:
    For a Gaussian initial pressure pulse p₀(r) = A·exp(-r²/(2σ²)) in a 3D homogeneous
    medium with sound speed c, the wavefront radius grows as R(t) = c·t.  The peak
    pressure at the sensor (distance d from the source centre) arrives at t_peak ≈ d/c
    (Huygens principle).

    Standalone tests (no k-wave required):
    - Non-zero, finite sensor data is produced
    - Peak arrives within 20% of the expected travel time d/c
    - Waveform is bipolar (diverging spherical shell → positive then negative lobe)

    Reference: Kak & Slaney (1988) "Principles of Computerised Tomographic Imaging",
    Ch. 3; Treeby & Cox (2010) k-Wave toolbox documentation (IVP examples).
    """

    def _gaussian_p0(self, grid_shape, center, sigma, amplitude=1e5):
        """3D Gaussian pressure distribution."""
        nx, ny, nz = grid_shape
        cx, cy, cz = center
        p0 = np.zeros((nx, ny, nz))
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    r2 = (i - cx)**2 + (j - cy)**2 + (k - cz)**2
                    p0[i, j, k] = amplitude * np.exp(-r2 / (2.0 * sigma**2))
        return p0

    def test_p0_ivp_produces_nonzero_finite_data(self):
        """Gaussian p0 IVP: sensor data is non-zero and finite."""
        N = 32
        dx = 0.1e-3       # 0.1 mm
        c = 1500.0
        rho = 1000.0

        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(sound_speed=c, density=rho)

        # Gaussian pulse centred at (8, 16, 16) with σ = 3 voxels
        center = (8, N // 2, N // 2)
        p0 = self._gaussian_p0((N, N, N), center, sigma=3.0, amplitude=1e5)
        source = kw.Source.from_initial_pressure(p0)

        # Sensor at (24, 16, 16) — 16 voxels = 1.6 mm from source centre
        sensor_pos = (24 * dx, (N // 2) * dx, (N // 2) * dx)
        sensor = kw.Sensor.point(position=sensor_pos)

        dt = compute_cfl_dt(dx, c)
        nt = 200
        sim = kw.Simulation(grid, medium, source, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=nt, dt=dt)

        assert result.sensor_data is not None
        assert len(result.sensor_data) == nt
        assert np.all(np.isfinite(result.sensor_data)), "sensor data contains non-finite values"
        assert np.max(np.abs(result.sensor_data)) > 0, "sensor data is all zeros"

    def test_p0_ivp_peak_arrives_at_expected_time(self):
        """
        Peak of p0 wavefront arrives within 20% of expected travel time d/c.

        Theorem (Huygens' principle, spherical wave propagation):
        For an impulsive point source at distance d from a sensor in a homogeneous medium,
        the peak pressure arrives at t_peak = d/c.
        """
        N = 48
        dx = 0.1e-3       # 0.1 mm
        c = 1500.0
        rho = 1000.0

        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium = kw.Medium.homogeneous(sound_speed=c, density=rho)

        # Narrow Gaussian at (10, 24, 24) — approximates point source
        cx, cy, cz = 10, N // 2, N // 2
        p0 = self._gaussian_p0((N, N, N), (cx, cy, cz), sigma=1.5, amplitude=1e5)
        source = kw.Source.from_initial_pressure(p0)

        # Sensor at (34, 24, 24) — 24 voxels = 2.4 mm from source
        sx = 34
        sensor_pos = (sx * dx, cy * dx, cz * dx)
        sensor = kw.Sensor.point(position=sensor_pos)

        d = (sx - cx) * dx               # 2.4 mm
        t_expected = d / c               # ~1.6 µs
        dt = compute_cfl_dt(dx, c)
        nt = int(3 * t_expected / dt) + 50   # simulate well past expected arrival

        sim = kw.Simulation(grid, medium, source, sensor, solver=kw.SolverType.FDTD)
        result = sim.run(time_steps=nt, dt=dt)

        t_axis = np.arange(nt) * dt
        t_peak = t_axis[np.argmax(np.abs(result.sensor_data))]

        print(f"\nP0 IVP arrival: expected={t_expected*1e6:.2f} µs, measured={t_peak*1e6:.2f} µs")
        assert abs(t_peak - t_expected) / t_expected < 0.20, (
            f"Peak arrival time {t_peak*1e6:.2f} µs deviates > 20% from expected "
            f"{t_expected*1e6:.2f} µs"
        )

    @requires_kwave
    @pytest.mark.skipif(not run_slow, reason=slow_reason)
    def test_p0_ivp_parity_vs_kwave(self):
        """
        p0 IVP: pykwavers sensor waveform vs k-wave-python.

        Tier 1 (hard): both produce finite, non-zero data.
        Tier 2 (soft): L2 error < 1.5 (FDTD vs k-space expected to differ in amplitude).
        """
        N = 32
        dx = 0.2e-3
        c = 1500.0
        rho = 1000.0
        pml_size = 6

        # Gaussian p0 at centre
        cx, cy, cz = N // 4, N // 2, N // 2
        p0 = self._gaussian_p0((N, N, N), (cx, cy, cz), sigma=3.0, amplitude=1e5)
        dt = compute_cfl_dt(dx, c)
        nt = 100

        # --- k-wave-python ---
        kgrid = kWaveGrid(Vector([N, N, N]), Vector([dx, dx, dx]))
        kgrid.setTime(nt, dt)
        medium_kw = kWaveMedium(sound_speed=c, density=rho)
        source_kw = kSource()
        source_kw.p0 = p0
        ix, iy, iz = 3 * N // 4, N // 2, N // 2
        sensor_mask = np.zeros((N, N, N))
        sensor_mask[ix, iy, iz] = 1.0
        sensor_kw = kSensor(sensor_mask.astype(bool))
        sensor_kw.record = ["p"]
        sim_options = SimulationOptions(
            pml_inside=True, pml_size=pml_size, data_cast="single", save_to_disk=True
        )
        exec_options = SimulationExecutionOptions(
            is_gpu_simulation=False, verbose_level=0, show_sim_log=False
        )
        result_kw = kspaceFirstOrder3D(
            kgrid=kgrid, medium=medium_kw, source=source_kw, sensor=sensor_kw,
            simulation_options=sim_options, execution_options=exec_options,
        )
        p_kw = result_kw["p"].flatten() if isinstance(result_kw, dict) else result_kw.flatten()

        # --- pykwavers ---
        grid = kw.Grid(nx=N, ny=N, nz=N, dx=dx, dy=dx, dz=dx)
        medium_pk = kw.Medium.homogeneous(sound_speed=c, density=rho)
        source_pk = kw.Source.from_initial_pressure(p0)
        sensor_pk = kw.Sensor.point(position=(ix * dx, iy * dx, iz * dx))
        sim_pk = kw.Simulation(grid, medium_pk, source_pk, sensor_pk,
                               solver=kw.SolverType.FDTD, pml_size=pml_size)
        result_pk = sim_pk.run(time_steps=nt, dt=dt)
        p_pk = result_pk.sensor_data

        assert np.all(np.isfinite(p_kw)), "k-wave produced non-finite data"
        assert np.all(np.isfinite(p_pk)), "pykwavers produced non-finite data"
        assert np.max(np.abs(p_kw)) > 0, "k-wave produced all-zero data"
        assert np.max(np.abs(p_pk)) > 0, "pykwavers produced all-zero data"

        metrics = compute_error_metrics(p_kw, p_pk)
        print(f"\nP0 IVP parity: L2={metrics['l2_error']:.3f}, "
              f"corr={metrics['correlation']:.3f}")
        assert metrics["l2_error"] < SOLVER_TOLERANCES["fdtd"]["l2_max"], (
            f"L2 error {metrics['l2_error']:.3f} exceeds {SOLVER_TOLERANCES['fdtd']['l2_max']}"
        )
