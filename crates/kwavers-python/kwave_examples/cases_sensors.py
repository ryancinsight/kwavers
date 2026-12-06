"""Heterogeneous initial pressure and particle-velocity recording.

Both use the same disc geometry as the homogeneous example. The velocity
example records staggered ``ux`` and ``uy`` at four cardinal nodes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from kwave_examples.cases import ExampleComparison, _discs, _finish, _run_kwave, _run_pykwavers


def ivp_heterogeneous_medium() -> ExampleComparison:
    """``example_ivp_heterogeneous_medium``: layered sound speed and density."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.utils.conversion import cart2grid
    from kwave.utils.mapgen import make_cart_circle

    import pykwavers as kw

    nx = ny = 128
    dx = dy = 0.1e-3
    sound_speed = np.full((nx, ny), 1500.0)
    sound_speed[:64, :] = 1800.0
    density = np.full((nx, ny), 1000.0)
    density[:, 31:] = 1200.0
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    medium = kWaveMedium(sound_speed=sound_speed, density=density)
    kgrid.makeTime(sound_speed)
    p0 = _discs(nx, ny)
    source = kSource()
    source.p0 = p0
    mask, _, _ = cart2grid(kgrid, make_cart_circle(4e-3, 50), order="C")
    mask = np.asarray(mask, dtype=bool)
    sensor = kSensor(mask=mask)
    sensor.record = ["p"]
    kwave = _run_kwave(kgrid, medium, source, sensor)
    c3 = np.ascontiguousarray(sound_speed[:, :, None])
    rho3 = np.ascontiguousarray(density[:, :, None])
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dy, dx),
        medium=kw.Medium(c3, rho3),
        source=kw.Source.from_initial_pressure(np.ascontiguousarray(p0[:, :, None])),
        sensor_mask=mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.0,
        alpha_power=1.5,
    )
    return _finish(
        "ivp_heterogeneous_medium",
        mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("cart2grid snap of the 50-point circle; c = 1800 on x < 64, rho = 1200 on y >= 31",),
    )


def ivp_recording_particle_velocity() -> ExampleComparison:
    """``example_ivp_recording_particle_velocity``: p, ux, and uy at four nodes."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.utils.filters import smooth
    from kwave.utils.mapgen import make_disc

    import pykwavers as kw

    nx = ny = 128
    dx = dy = 0.1e-3
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    kgrid.makeTime(1500, t_end=6e-6)
    raw = 5.0 * make_disc(Vector([nx, ny]), Vector([nx // 2, ny // 2]), 5)
    p0 = np.asarray(smooth(np.asarray(raw, dtype=np.float64), restore_max=True), dtype=np.float64)
    source = kSource()
    source.p0 = p0
    mask = np.zeros((nx, ny), dtype=bool)
    cx, cy = nx // 2 - 1, ny // 2 - 1
    mask[cx + 40, cy] = True
    mask[cx - 40, cy] = True
    mask[cx, cy + 40] = True
    mask[cx, cy - 40] = True
    sensor = kSensor(mask=mask)
    # k-wave-python 0.6.2 calls spatially collocated velocity "ux"/"uy".
    # The MATLAB example and Kwavers use raw half-cell staggered velocity.
    sensor.record = ["p", "ux_staggered", "uy_staggered", "ux", "uy"]
    kwave = _run_kwave(kgrid, medium, source, sensor)
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dy, dx),
        medium=kw.Medium.homogeneous(
            sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
        ),
        source=kw.Source.from_initial_pressure(np.ascontiguousarray(p0[:, :, None])),
        sensor_mask=mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
        record_modes=["p", "ux", "uy"],
    )
    pressure = _finish(
        "ivp_recording_particle_velocity",
        mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("pressure at the four cardinal nodes",),
    )
    parts = [pressure.report.summary()]
    worst = pressure
    for name, reference, candidate in (
        ("ux", kwave["ux_staggered"], py.ux),
        ("uy", kwave["uy_staggered"], py.uy),
    ):
        component = _finish(
            "ivp_recording_particle_velocity",
            mask,
            reference,
            candidate,
            int(kgrid.Nt),
            float(kgrid.dt),
            (name,),
        )
        parts.append(f"{name}: {component.report.summary()}")
        # Report the mismatched spatial convention as a diagnostic only.
        # Never use a fitted shift or the better of two references as the gate.
        spatial_mismatch = _finish(
            "ivp_recording_particle_velocity",
            mask,
            kwave[name],
            candidate,
            int(kgrid.Nt),
            float(kgrid.dt),
            (f"{name}: collocated negative control",),
        )
        parts.append(f"{name} collocated negative control: {spatial_mismatch.report.summary()}")
        if not component.report.passed and (
            worst.report.passed or component.report.l2 > worst.report.l2
        ):
            worst = component
    # The returned comparison is the worst component, with every summary kept.
    return ExampleComparison(
        example_id=pressure.example_id,
        reference=worst.reference,
        candidate=worst.candidate,
        dt=worst.dt,
        reference_version=worst.reference_version,
        n_sensors=worst.n_sensors,
        n_time=worst.n_time,
        report=worst.report,
        gain_rejected=pressure.gain_rejected and worst.gain_rejected,
        half_gain_rejected=pressure.half_gain_rejected and worst.half_gain_rejected,
        delay_rejected=pressure.delay_rejected and worst.delay_rejected,
        notes=tuple(parts),
    )


SENSOR_RUNNERS: dict[str, Callable[[], ExampleComparison]] = {
    "ivp_heterogeneous_medium": ivp_heterogeneous_medium,
    "ivp_recording_particle_velocity": ivp_recording_particle_velocity,
}
