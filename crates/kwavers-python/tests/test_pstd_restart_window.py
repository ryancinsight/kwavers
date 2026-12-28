"""External PML, KWCP v1 and the absolute recording clock (#2311, #2312)."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kwave_examples.metrics import delay_trace, evaluate_parity  # noqa: E402


SHAPE = (16, 16, 16)
DX = 1.0e-4
DT = 1.0e-8
NT = 80


def fields(rows):
    i, j, k = np.ogrid[:16, :16, :16]
    p0 = np.exp(-((i - 7)**2 + (j - 8)**2 + (k - 9)**2) / 4.0)
    mask = np.zeros(SHAPE, dtype=bool)
    mask[8, 8, 9] = True
    if rows == 2:
        mask[11, 9, 8] = True
    return p0, mask


def simulation(start=1, rows=1, inside=False, widths=(4, 4, 4), stats=False):
    import pykwavers as kw

    p0, mask = fields(rows)
    sensor = kw.Sensor.from_mask(mask)
    sensor.set_record_start_index(start)
    if stats:
        sensor.set_record(["p", "p_rms", "p_final"])
    sim = kw.Simulation(
        kw.Grid(*SHAPE, DX, DX, DX),
        kw.Medium.homogeneous(sound_speed=1500.0, density=1000.0),
        kw.Source.from_initial_pressure(p0),
        sensor,
        solver=kw.SolverType.PSTD,
    )
    sim.set_pml_size_xyz(*widths)
    sim.set_pml_inside(inside)
    sim.set_pml_alpha(2.0)
    sim.set_compatibility_mode("reference")
    return sim


def check_window(result, expected, start, rows):
    assert result.shape == SHAPE
    assert result.time_steps == NT
    assert result.sensor_data_shape == (rows, NT - start + 1)
    assert result.num_sensors == rows
    assert result.dt == DT
    assert result.final_time == (NT - 1) * DT
    np.testing.assert_array_equal(result.time, np.arange(start - 1, NT) * DT)
    assert np.isfinite(result.sensor_data).all()
    assert np.abs(expected).max() > 0
    np.testing.assert_array_equal(result.sensor_data, expected)


@pytest.mark.parametrize("inside,widths,rows,start,split", [
    (False, (4, 4, 4), 1, 21, 10),
    (False, (4, 3, 2), 2, 21, 37),
    (True, (4, 4, 4), 1, 1, 30),
    (False, (0, 0, 0), 2, NT, 20),
])
def test_restart_window(tmp_path, inside, widths, rows, start, split):
    path = tmp_path / "pstd.bin"
    full = simulation(1, rows, inside, widths).run(time_steps=NT, dt=DT)
    expected = full.sensor_data[..., start - 1:]
    direct = simulation(start, rows, inside, widths).run(time_steps=NT, dt=DT)
    check_window(direct, expected, start, rows)
    if start == 21 and rows == 1:
        override = simulation().run(time_steps=NT, dt=DT, record_start_index=start)
        check_window(override, expected, start, rows)
    simulation(start, rows, inside, widths).run_to_checkpoint(NT, split, str(path), DT)
    # Decode the fixed v1 header independently of both Rust readers.
    with path.open("rb") as handle:
        magic, version, *dims = struct.unpack("<4sI3Q", handle.read(32))
    assert (magic, version) == (b"KWCP", 1)
    assert dims == [n if inside else n + 2 * w for n, w in zip(SHAPE, widths)]
    # Fresh object with the default start. Only the file knows which columns to keep.
    resumed = simulation(1, rows, inside, widths).run_from_checkpoint(NT, str(path), DT)
    check_window(resumed, expected, start, rows)


def test_kwcp_v1_legacy_and_rejected_restore(tmp_path):
    path = tmp_path / "v1.bin"
    simulation().run_to_checkpoint(NT, 8, str(path), DT)
    original = path.read_bytes()
    # The pressure-only fixture has no accumulators or extra time series.
    # Verify the explicit cursor (#2324) against the pressure header before
    # removing all optional sections to reproduce a legacy v1 EOF.
    sensors = struct.Struct("<BQQQ")
    present, rows, recorded, capacity = sensors.unpack_from(original, 56)
    assert (present, rows, capacity) == (1, 1, NT)
    assert 0 < recorded <= capacity
    # skip, accumulator flag, cursor flag, next sample, capacity, series flag
    trailer = struct.Struct("<QBBQQB")
    assert trailer.unpack_from(original, -trailer.size) == (0, 0, 1, recorded, NT, 0)
    # Pre-#2308 Python writers reserved an extra IVP column in the header.
    legacy = (
        original[:56]
        + sensors.pack(present, rows, recorded, NT + 1)
        + original[56 + sensors.size:-trailer.size]
    )
    path.write_bytes(legacy)
    for sim, steps, dt, reason in [
        (simulation(inside=True), NT, DT, "checkpoint grid"),
        (simulation(widths=(4, 3, 4)), NT, DT, "checkpoint grid"),
        (simulation(), NT + 1, DT, "checkpoint total_steps"),
        (simulation(), NT, DT * 0.9, "checkpoint dt"),
    ]:
        with pytest.raises(RuntimeError, match=reason):
            sim.run_from_checkpoint(steps, str(path), dt)
        assert path.read_bytes() == legacy
    result = simulation(21).run_from_checkpoint(NT, str(path), DT)
    check_window(result, simulation().run(NT, DT).sensor_data, 1, 1)


def test_restart_accumulators_and_window_agree(tmp_path):
    path = str(tmp_path / "stats.bin")
    simulation(21, stats=True).run_to_checkpoint(NT, 37, path, DT)
    result = simulation(stats=True).run_from_checkpoint(NT, path, DT)
    pressure = simulation().run(NT, DT).sensor_data[20:]
    check_window(result, pressure, 21, 1)
    np.testing.assert_allclose(result.p_rms, [np.sqrt(np.mean(pressure**2))], rtol=1e-12)
    np.testing.assert_array_equal(result.p_final, [pressure[-1]])


def kwave_pressure(start):
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    grid = kWaveGrid(SHAPE, (DX,) * 3)
    grid.setTime(NT, DT)
    p0, mask = fields(1)
    source = kSource()
    source.p0 = p0
    sensor = kSensor(mask=mask, record=["p"])
    sensor.record_start_index = start
    result = kspaceFirstOrder(
        grid, kWaveMedium(sound_speed=1500.0, density=1000.0), source, sensor,
        pml_inside=False, pml_size=4, pml_alpha=2.0, smooth_p0=False,
        backend="python", device="cpu", quiet=True,
    )
    return np.asarray(result["p"]).reshape(-1)


def test_kwave_recording_window():
    full = kwave_pressure(1)
    trimmed = kwave_pressure(21)
    assert full.shape == (NT,)
    assert trimmed.shape == (60,)
    assert np.isfinite(trimmed).all() and np.ptp(trimmed) > 0.1
    np.testing.assert_array_equal(trimmed, full[20:])
    assert not evaluate_parity(trimmed, delay_trace(trimmed, 1)).passed
    assert not evaluate_parity(trimmed, 2.0 * trimmed).passed


def test_external_restart_against_kwave(tmp_path):
    path = str(tmp_path / "external.bin")
    simulation(21).run_to_checkpoint(NT, 31, path, DT)
    resumed = simulation().run_from_checkpoint(NT, path, DT)
    reference = kwave_pressure(21)
    assert resumed.sensor_data.shape == reference.shape == (60,)
    assert np.isfinite(reference).all() and np.ptp(reference) > 0.1
    # Absolute scale and phase, without fitting a gain, shift or time origin.
    report = evaluate_parity(reference, resumed.sensor_data)
    print(report.summary())
    assert report.passed, report.summary()
