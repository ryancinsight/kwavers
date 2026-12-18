"""Installed-wheel contracts for automatic timesteps and the sampled medium."""

import math

import numpy as np
import pytest
import pykwavers as kw


SHAPE = (32, 32, 32)
SPACING = (0.1e-3, 0.2e-3, 0.3e-3)
NSTEPS = 4
# Independent numerical oracle: the fastest voxel is 3000 m/s, not 1500.
EXPECTED_DT = 0.3 * min(SPACING) / (3000.0 * math.sqrt(3.0))


def _simulation(solver, medium_shape=SHAPE):
    grid = kw.Grid(nx=32, ny=32, nz=32, dx=SPACING[0], dy=SPACING[1], dz=SPACING[2])
    speeds = np.full(medium_shape, 1500.0, dtype=np.float64)
    speeds[1, 1, 1] = 3000.0
    medium = kw.Medium(sound_speed=speeds, density=np.full(medium_shape, 1000.0))
    p0 = np.zeros(SHAPE, dtype=np.float64)
    p0[2, 2, 2] = 1.0
    mask = np.zeros(SHAPE, dtype=bool)
    mask[1, 1, 1] = True
    return kw.Simulation(
        grid,
        medium,
        kw.Source.from_initial_pressure(p0),
        kw.Sensor.from_mask(mask),
        solver=solver,
        pml_size=0,
    )


@pytest.mark.parametrize("solver", [kw.SolverType.FDTD, kw.SolverType.PSTD])
def test_auto_dt_accounts_for_fast_voxel(solver):
    result = _simulation(solver).run(time_steps=NSTEPS)
    assert result.dt == pytest.approx(EXPECTED_DT, rel=1e-14, abs=0.0)
    assert result.sensor_data.shape == (NSTEPS,)
    assert np.all(np.isfinite(result.sensor_data))


@pytest.mark.parametrize("auto_save", [True, False])
def test_pstd_checkpoint_default_matches_independent_dt(tmp_path, auto_save):
    # Exercise each automatic-dt checkpoint direction separately, holding
    # the other side to the independent formula rather than another auto call.
    path = str(tmp_path / "checkpoint.bin")
    _simulation(kw.SolverType.PSTD).run_to_checkpoint(
        time_steps=NSTEPS,
        checkpoint_steps=2,
        checkpoint_path=path,
        dt=None if auto_save else EXPECTED_DT,
    )
    result = _simulation(kw.SolverType.PSTD).run_from_checkpoint(
        time_steps=NSTEPS,
        checkpoint_path=path,
        dt=EXPECTED_DT if auto_save else None,
    )
    assert result.dt == pytest.approx(EXPECTED_DT, rel=1e-14, abs=0.0)
    reference = _simulation(kw.SolverType.PSTD).run(time_steps=NSTEPS, dt=EXPECTED_DT)
    # Both lossless, PML-free paths record the initial IVP sample and trim
    # at k-Wave record_start_index=1. Checkpoint save/restore preserves the
    # pressure/velocity/split-density and recorder state exactly.
    assert result.sensor_data.shape == reference.sensor_data.shape == (NSTEPS,)
    assert np.all(np.isfinite(result.sensor_data))
    assert np.max(np.abs(reference.sensor_data)) > 0.0
    np.testing.assert_array_equal(result.time, reference.time)
    np.testing.assert_array_equal(result.sensor_data, reference.sensor_data)


@pytest.mark.parametrize("location", [(0, 0, 0), (1, 1, 1), (3, 3, 3)])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0])
def test_constructor_refuses_invalid_speed_at_any_voxel(location, invalid):
    speeds = np.full((4, 4, 4), 1500.0)
    speeds[location] = invalid
    with pytest.raises(ValueError, match="sound_speed"):
        kw.Medium(sound_speed=speeds, density=np.full(speeds.shape, 1000.0))


def test_constructor_refuses_empty_speed_field():
    speeds = np.empty((0, 4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="sound_speed"):
        kw.Medium(sound_speed=speeds, density=np.empty_like(speeds))


def test_auto_dt_refuses_medium_grid_shape_mismatch():
    with pytest.raises((ValueError, RuntimeError), match="(?i)(shape|dimension)"):
        _simulation(kw.SolverType.PSTD, medium_shape=(31, 32, 32)).run(
            time_steps=NSTEPS
        )
