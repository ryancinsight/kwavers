"""Time-varying k-Wave examples beyond the single monopole.

Dipole uses a particle-velocity source. The array examples drive one pressure
waveform per element. k-wave-python accepts a signal shorter than ``Nt`` and
pads the tail with zeros; pykwavers requires the padded length, so the Rust
side receives that same tail of zeros.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from kwave_examples.cases import (
    ExampleComparison,
    _finish,
    _run_kwave,
    _run_pykwavers,
)


def _pad_time(signal: np.ndarray, n_time: int) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    padded = np.zeros((rows.shape[0], n_time), dtype=np.float64)
    count = min(n_time, rows.shape[1])
    padded[:, :count] = rows[:, :count]
    return padded


def _final_pressure(
    kwave_final: np.ndarray, py_final: np.ndarray, shape: tuple[int, int], pml: int
) -> tuple[np.ndarray, np.ndarray]:
    """Both final fields as ``(nx, ny)`` with x along axis 0.

    k-wave-python returns ``p_final`` with the interior PML stripped. pykwavers
    returns the whole grid. The comparison uses that shared interior.
    """
    nx, ny = shape
    ref = np.asarray(kwave_final, dtype=np.float64)
    cand = np.asarray(py_final, dtype=np.float64)
    if cand.shape == (nx, ny, 1):
        cand = cand[:, :, 0]
    if ref.ndim == 1 and ref.size == nx * ny:
        ref = ref.reshape(nx, ny)
    if cand.shape == (nx, ny) and ref.shape == (nx - 2 * pml, ny - 2 * pml):
        cand = cand[pml:-pml, pml:-pml]
    if ref.shape != cand.shape:
        raise AssertionError(f"final-pressure shapes ref {ref.shape} cand {cand.shape}")
    return ref, cand


def tvsp_homogeneous_medium_dipole() -> ExampleComparison:
    """``example_tvsp_homogeneous_medium_dipole``: one ux tone, one sensor."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.utils.filters import filter_time_series

    import pykwavers as kw

    nx = ny = 128
    dx = 50e-3 / nx
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dx]))
    medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    kgrid.makeTime(medium.sound_speed)
    u_mask = np.zeros((nx, ny), dtype=np.float64)
    u_mask[95, 63] = 1.0
    source_mag = 2.0 / (1500.0 * 1000.0)
    t_array = np.asarray(kgrid.t_array, dtype=np.float64)
    ux = -source_mag * np.sin(2.0 * np.pi * 0.25e6 * t_array)
    ux = np.asarray(filter_time_series(kgrid, medium, ux), dtype=np.float64)
    source = kSource()
    source.u_mask = u_mask
    source.ux = ux
    sensor_mask = np.zeros((nx, ny), dtype=bool)
    sensor_mask[31, 63] = True
    kwave = _run_kwave(kgrid, medium, source, kSensor(mask=sensor_mask.astype(float), record=["p"]))

    py_source = kw.Source.from_velocity_mask(
        np.ascontiguousarray(u_mask[:, :, None]),
        ux=np.ascontiguousarray(np.asarray(ux).ravel()),
    )
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dx, dx),
        medium=kw.Medium.homogeneous(
            sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
        ),
        source=py_source,
        sensor_mask=sensor_mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
    )
    return _finish(
        "tvsp_homogeneous_medium_dipole",
        sensor_mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("ux dipole at (95, 63), sensor at (31, 63), shared filtered tone",),
    )


def _array_source(
    nx: int,
    ny: int,
    num_elements: int,
    x_offset: int,
    y_offset: int,
    layered: bool,
    steering_deg: float,
    offset0: float,
    cycles: int,
):
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.utils.signals import tone_burst

    dx = 50e-3 / nx
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dx]))
    c = np.full((nx, ny), 1500.0)
    if layered:
        # MATLAB Nx/2:end is 0-based index Nx/2 - 1.
        c[nx // 2 - 1 :, :] = 3000.0
    medium = kWaveMedium(sound_speed=c, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    kgrid.makeTime(c)
    start = ny // 2 - (num_elements + 1) // 2 + 1 - y_offset
    mask = np.zeros((nx, ny), dtype=np.float64)
    mask[x_offset - 1, start - 1 : start - 1 + num_elements] = 1.0
    element_index = np.arange(-(num_elements - 1) / 2.0, (num_elements - 1) / 2.0 + 1.0)
    c_delay = 1500.0
    delays = offset0 + element_index * dx * np.sin(np.deg2rad(steering_deg)) / (c_delay * float(kgrid.dt))
    signals = tone_burst(
        1.0 / float(kgrid.dt),
        1.0e6,
        cycles,
        signal_offset=np.round(delays).astype(int),
    )
    source = kSource()
    source.p_mask = mask
    source.p = signals
    return kgrid, medium, source, mask, c


def _run_array(
    example_id: str,
    *,
    num_elements: int,
    y_offset: int,
    layered: bool,
    steering_deg: float,
    offset0: float,
    cycles: int,
    note: str,
) -> ExampleComparison:
    from kwave.ksensor import kSensor

    import pykwavers as kw

    nx = ny = 128
    kgrid, medium, source, mask, sound_speed = _array_source(
        nx, ny, num_elements, 25, y_offset, layered, steering_deg, offset0, cycles
    )
    # One on-axis point plus the final field. The full-grid time series is the
    # same field the example plots at the last step; p_final is that step.
    sensor_mask = np.zeros((nx, ny), dtype=bool)
    sensor_mask[nx // 2, ny // 2] = True
    kwave = _run_kwave(
        kgrid,
        medium,
        source,
        kSensor(mask=np.ones((nx, ny), dtype=bool), record=["p_final"]),
    )
    n_time = int(kgrid.Nt)
    padded = _pad_time(source.p, n_time)
    if sound_speed.shape == ():
        py_medium = kw.Medium.homogeneous(
            sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
        )
    else:
        c3 = np.ascontiguousarray(sound_speed[:, :, None])
        py_medium = kw.Medium(c3, np.full_like(c3, 1000.0))
    py_source = kw.Source.from_mask(
        np.ascontiguousarray(mask[:, :, None]),
        np.ascontiguousarray(padded),
        1.0e6,
        mode="additive",
    )
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(50e-3 / nx, 50e-3 / nx, 50e-3 / nx),
        medium=py_medium,
        source=py_source,
        sensor_mask=sensor_mask,
        n_time=n_time,
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
        record_modes=["p", "p_final"],
    )
    ref, cand = _final_pressure(kwave["p_final"], py.p_final_field, (nx, ny), 20)
    # Reuse the trace metrics on the whole field. One row, so order is irrelevant.
    return _finish(
        example_id,
        np.ones((1,), dtype=bool),
        ref.ravel(),
        cand.ravel(),
        ref.size,
        float(kgrid.dt),
        (note,),
    )


def tvsp_steering_linear_array() -> ExampleComparison:
    """``example_tvsp_steering_linear_array``: 21 elements, 30 degrees."""
    return _run_array(
        "tvsp_steering_linear_array",
        num_elements=21,
        y_offset=0,
        layered=False,
        steering_deg=30.0,
        offset0=40.0,
        cycles=8,
        note="final pressure of a 21-element array steered to 30 degrees",
    )


def tvsp_snells_law() -> ExampleComparison:
    """``example_tvsp_snells_law``: 61 elements, 35 degrees, into 3000 m/s."""
    return _run_array(
        "tvsp_snells_law",
        num_elements=61,
        y_offset=20,
        layered=True,
        steering_deg=35.0,
        offset0=200.0,
        cycles=8,
        note="final pressure of a 61-element array at 35 degrees across a 1500/3000 interface",
    )


TVSP_RUNNERS: dict[str, Callable[[], ExampleComparison]] = {
    "tvsp_homogeneous_medium_dipole": tvsp_homogeneous_medium_dipole,
    "tvsp_steering_linear_array": tvsp_steering_linear_array,
    "tvsp_snells_law": tvsp_snells_law,
}
