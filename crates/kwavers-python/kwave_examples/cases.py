"""Reimplementations of the first k-Wave examples.

Each runner builds one grid, medium, source, sensor, and time axis and gives
that discrete problem to k-wave-python and to pykwavers. The k-wave-python
call is the NumPy CPU backend of ``kspaceFirstOrder`` (the same update as the
OMP binary; the native fixture in the solver tests measured their final fields
at relative L2 2.9e-6). pykwavers is always the process that imported this
module. No pressure archive is read or written.

Sensor rows are paired by grid coordinate. k-wave-python emits binary-mask
rows in C order. pykwavers emits them in Fortran order. Both series are
sorted by ``(y, x)`` before the metric, so a wrong assumed order cannot be
rescued by picking the permutation with the smaller error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from kwave_examples.metrics import PSTD_GATE, ParityGate, ParityReport, delay_trace, evaluate_parity

# Homogeneous PSTD cases reproduced k-wave-python to about 1e-14. The bound
# sits four orders above that measurement, so a regression to 1e-6 fails.
# The 1-D layered fluid was measured at L2 3.30e-3; its bound is twice that.
ROUNDOFF_GATE = ParityGate(
    name="pstd-roundoff",
    l2_max=1e-8,
    linf_max=1e-8,
    rms_ratio_min=1.0 - 1e-6,
    rms_ratio_max=1.0 + 1e-6,
)
_LAYERED_1D = ParityGate(
    name="pstd-layered-1d",
    l2_max=6e-3,
    linf_max=6e-3,
    rms_ratio_min=1.0 - 1e-5,
    rms_ratio_max=1.0 + 1e-5,
)
EXAMPLE_GATES: dict[str, ParityGate] = {
    "ivp_homogeneous_medium": ROUNDOFF_GATE,
    "ivp_binary_sensor_mask": ROUNDOFF_GATE,
    "ivp_1D_simulation": _LAYERED_1D,
    "tvsp_homogeneous_medium_monopole": ROUNDOFF_GATE,
    "tvsp_steering_linear_array": ROUNDOFF_GATE,
    "tvsp_snells_law": ROUNDOFF_GATE,
}


@dataclass(frozen=True)
class ExampleComparison:
    example_id: str
    reference: NDArray[np.float64]
    candidate: NDArray[np.float64]
    dt: float
    reference_version: str
    n_sensors: int
    n_time: int
    report: ParityReport
    gain_rejected: bool
    half_gain_rejected: bool
    delay_rejected: bool
    notes: tuple[str, ...]


def _versions() -> str:
    from importlib.metadata import version

    return version("k-wave-python")


def _pad_time(signal: np.ndarray, n_time: int) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    padded = np.zeros((rows.shape[0], n_time), dtype=np.float64)
    count = min(n_time, rows.shape[1])
    padded[:, :count] = rows[:, :count]
    return padded


def _sensor_matrix(data: np.ndarray, n_sensors: int, n_time: int, label: str) -> NDArray[np.float64]:
    array = np.asarray(data, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.shape == (n_time, n_sensors) and n_sensors != n_time:
        array = array.T
    if array.shape != (n_sensors, n_time):
        raise AssertionError(
            f"{label} sensor shape {array.shape} is not ({n_sensors}, {n_time})"
        )
    if not np.all(np.isfinite(array)):
        raise AssertionError(f"{label} sensor trace is not finite")
    return array


def _sorted_rows(mask: NDArray[np.bool_], pressure: NDArray[np.float64], order: str) -> NDArray[np.float64]:
    """Reorder sensor rows so both solvers are sorted by ``(y, x)``."""
    if mask.ndim == 1:
        coords = np.argwhere(mask)
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords), dtype=int)])
    else:
        coords = np.argwhere(mask)
    if order == "C":
        paired = coords
    elif order == "F":
        paired = coords[np.lexsort((coords[:, 0], coords[:, 1]))]
    else:
        raise ValueError(order)
    if paired.shape[0] != pressure.shape[0]:
        raise AssertionError(
            f"{order}-order mask has {paired.shape[0]} sensors, trace has {pressure.shape[0]}"
        )
    sort_key = np.lexsort((paired[:, 0], paired[:, 1]))
    return pressure[sort_key]


def _run_kwave(kgrid, medium, source, sensor) -> dict:
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    result = kspaceFirstOrder(
        kgrid,
        medium,
        source,
        sensor,
        backend="python",
        device="cpu",
        quiet=True,
        pml_inside=True,
        pml_size=20,
        smooth_p0=False,
    )
    if not isinstance(result, dict) or ("p" not in result and "p_final" not in result):
        raise AssertionError(
            f"k-wave-python returned {type(result).__name__} without pressure"
        )
    return result


def _run_pykwavers(
    *,
    grid_shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    medium,
    source,
    sensor_mask: NDArray[np.bool_],
    n_time: int,
    dt: float,
    absorption: float,
    alpha_power: float,
    pml_alpha: float | None = None,
    record_modes: list[str] | None = None,
):
    import pykwavers as kw

    grid = kw.Grid(*grid_shape, *spacing)
    if sensor_mask.ndim == 1:
        mask3 = sensor_mask.reshape(grid_shape[0], 1, 1)
    elif sensor_mask.ndim == 2:
        mask3 = sensor_mask[:, :, None]
    else:
        mask3 = sensor_mask
    sensor = kw.Sensor.from_mask(np.ascontiguousarray(mask3))
    sim = kw.Simulation(grid, medium, source, sensor, solver=kw.SolverType.PSTD)
    sim.set_pml_size(20)
    sim.set_pml_inside(True)
    # Match k-Wave's default pml_alpha (2.0) explicitly even though kwavers'
    # native default is 3.0 (#1808/#1809, 7341fae13). A caller-supplied value
    # is a kwavers-only change that the reference run does not see.
    sim.set_pml_alpha(2.0 if pml_alpha is None else pml_alpha)
    # Reference mode selects the Treeby & Cox 2010 k-space correction, which is
    # also the solver default. Setting it keeps the example on that correction
    # if the default later changes.
    sim.set_compatibility_mode("reference")
    # k-wave-python leaves medium.alpha_mode unset, which keeps both the
    # power-law loss and its Kramers-Kronig companion. Causal is that companion.
    sim.set_power_law_dispersion(kw.PowerLawDispersion.Causal)
    if absorption > 0.0:
        sim.set_alpha_coeff(absorption)
        sim.set_alpha_power(alpha_power)
    result = sim.run(time_steps=n_time, dt=dt, record_modes=record_modes)
    return result


def _finish(
    example_id: str,
    mask: NDArray[np.bool_],
    kwave_p: np.ndarray,
    py_p: np.ndarray,
    n_time: int,
    dt: float,
    notes: tuple[str, ...],
) -> ExampleComparison:
    n_sensors = int(np.count_nonzero(mask))
    reference = _sorted_rows(mask, _sensor_matrix(kwave_p, n_sensors, n_time, "k-wave-python"), "C")
    candidate = _sorted_rows(mask, _sensor_matrix(py_p, n_sensors, n_time, "pykwavers"), "F")
    gate = EXAMPLE_GATES.get(example_id, PSTD_GATE)
    report = evaluate_parity(reference, candidate, gate)
    gain = evaluate_parity(reference, 2.0 * reference, gate)
    half = evaluate_parity(reference, 0.5 * reference, gate)
    delayed = evaluate_parity(reference, delay_trace(reference, 1), gate)
    return ExampleComparison(
        example_id=example_id,
        reference=reference,
        candidate=candidate,
        dt=dt,
        reference_version=_versions(),
        n_sensors=n_sensors,
        n_time=n_time,
        report=report,
        gain_rejected=not gain.passed,
        half_gain_rejected=not half.passed,
        delay_rejected=not delayed.passed,
        notes=notes,
    )


def _discs(nx: int, ny: int) -> NDArray[np.float64]:
    from kwave.data import Vector
    from kwave.utils.filters import smooth
    from kwave.utils.mapgen import make_disc

    disc_1 = 5.0 * make_disc(Vector([nx, ny]), Vector([50, 50]), 8)
    disc_2 = 3.0 * make_disc(Vector([nx, ny]), Vector([80, 60]), 5)
    raw = np.asarray(disc_1 + disc_2, dtype=np.float64)
    # kspaceFirstOrder smooths 2-D p0 with restore_max=True before the first
    # step. The reference call below passes smooth_p0=False because this is
    # that same field, so it is not smoothed twice. pykwavers does not smooth.
    return np.asarray(smooth(raw, restore_max=True), dtype=np.float64)


def ivp_homogeneous_medium() -> ExampleComparison:
    """``example_ivp_homogeneous_medium``: two discs, power-law loss, circular sensor.

    The example's sensor is a 50-point Cartesian circle. pykwavers records grid
    nodes, so both solvers record the nodes ``cart2grid`` returns for that
    circle. Off-grid interpolation is not part of the comparison.
    """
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
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    kgrid.makeTime(medium.sound_speed)
    p0 = _discs(nx, ny)
    source = kSource()
    source.p0 = p0
    cart = make_cart_circle(4e-3, 50)
    mask, _, _ = cart2grid(kgrid, cart, order="C")
    mask = np.asarray(mask, dtype=bool)
    sensor = kSensor(mask=mask)
    sensor.record = ["p"]
    kwave = _run_kwave(kgrid, medium, source, sensor)

    py_medium = kw.Medium.homogeneous(
        sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
    )
    py_source = kw.Source.from_initial_pressure(np.ascontiguousarray(p0[:, :, None]))
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dy, dx),
        medium=py_medium,
        source=py_source,
        sensor_mask=mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
    )
    return _finish(
        "ivp_homogeneous_medium",
        mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("sensor is the cart2grid snap of the example's 50-point Cartesian circle",),
    )


def ivp_binary_sensor_mask(*, pml_alpha: float | None = None) -> ExampleComparison:
    """``example_ivp_binary_sensor_mask``: the same discs sampled on a binary arc."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.utils.mapgen import make_circle

    import pykwavers as kw

    nx = ny = 128
    dx = dy = 0.1e-3
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.75, alpha_power=1.5)
    kgrid.makeTime(1500)
    p0 = _discs(nx, ny)
    source = kSource()
    source.p0 = p0
    mask = np.asarray(
        make_circle(Vector([nx, ny]), Vector([nx // 2, ny // 2]), nx // 2 - 22, 3 * np.pi / 2),
        dtype=bool,
    )
    sensor = kSensor(mask=mask)
    sensor.record = ["p"]
    kwave = _run_kwave(kgrid, medium, source, sensor)

    py_medium = kw.Medium.homogeneous(
        sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
    )
    py_source = kw.Source.from_initial_pressure(np.ascontiguousarray(p0[:, :, None]))
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dy, dx),
        medium=py_medium,
        source=py_source,
        sensor_mask=mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
        pml_alpha=pml_alpha,
    )
    return _finish(
        "ivp_binary_sensor_mask",
        mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("binary arc from make_circle, shared by both solvers",),
    )


def ivp_1d_simulation() -> ExampleComparison:
    """``example_ivp_1D_simulation``: a smooth pulse in a 1-D layered fluid.

    The example places Cartesian sensors at ±10 mm. Both solvers record the
    nearest grid nodes. ``kspaceFirstOrder`` does not smooth a 1-D ``p0``.
    """
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource

    import pykwavers as kw

    nx = 512
    dx = 0.05e-3
    sound_speed = np.full(nx, 1500.0)
    sound_speed[: round(nx / 3)] = 2000.0
    density = np.full(nx, 1000.0)
    density[round(4 * nx / 5) - 1 :] = 1500.0
    kgrid = kWaveGrid(Vector([nx]), Vector([dx]))
    medium = kWaveMedium(sound_speed=sound_speed, density=density)
    width = 100
    x_pos = 280
    pulse = 0.5 * np.sin(np.linspace(0.0, 2.0 * np.pi, width + 1) - np.pi / 2.0) + 0.5
    p0 = np.concatenate([np.zeros(x_pos), pulse, np.zeros(nx - x_pos - (width + 1))])
    t_end = 2.5 * (nx * dx) / float(np.max(sound_speed))
    kgrid.makeTime(sound_speed, t_end=t_end)
    source = kSource()
    source.p0 = p0

    x_vec = np.asarray(kgrid.x_vec, dtype=np.float64).ravel()
    targets = (-10e-3, 10e-3)
    indices = [int(np.argmin(np.abs(x_vec - target))) for target in targets]
    snap = tuple(float(x_vec[index] - target) for index, target in zip(indices, targets))
    if any(abs(offset) > 0.5 * dx for offset in snap):
        raise AssertionError(f"±10 mm sensors are more than half a cell off a node: {snap}")
    mask = np.zeros(nx, dtype=bool)
    mask[indices] = True
    sensor = kSensor(mask=mask)
    sensor.record = ["p"]
    kwave = _run_kwave(kgrid, medium, source, sensor)

    c3 = sound_speed.reshape(nx, 1, 1)
    rho3 = density.reshape(nx, 1, 1)
    py_medium = kw.Medium(np.ascontiguousarray(c3), np.ascontiguousarray(rho3))
    py_source = kw.Source.from_initial_pressure(np.ascontiguousarray(p0.reshape(nx, 1, 1)))
    py = _run_pykwavers(
        grid_shape=(nx, 1, 1),
        spacing=(dx, dx, dx),
        medium=py_medium,
        source=py_source,
        sensor_mask=mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.0,
        alpha_power=1.5,
    )
    return _finish(
        "ivp_1D_simulation",
        mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        (
            "1-D p0 is unsmoothed, matching kspaceFirstOrder for dim < 2",
            f"sensor snap error (m) at ±10 mm: {snap[0]:.3e}, {snap[1]:.3e}",
        ),
    )


def tvsp_homogeneous_medium_monopole() -> ExampleComparison:
    """``example_tvsp_homogeneous_medium_monopole``: one filtered tone, one sensor."""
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
    source_mask = np.zeros((nx, ny), dtype=np.float64)
    source_mask[95, 63] = 1.0
    # t_array is (1, Nt). filter_time_series requires that row shape.
    t_array = np.asarray(kgrid.t_array, dtype=np.float64)
    signal = np.asarray(
        filter_time_series(kgrid, medium, 2.0 * np.sin(2.0 * np.pi * 0.25e6 * t_array)),
        dtype=np.float64,
    )
    source = kSource()
    source.p_mask = source_mask
    source.p = signal
    sensor_mask = np.zeros((nx, ny), dtype=bool)
    sensor_mask[31, 63] = True
    sensor = kSensor(mask=sensor_mask.astype(float), record=["p"])
    kwave = _run_kwave(kgrid, medium, source, sensor)

    py_medium = kw.Medium.homogeneous(
        sound_speed=1500.0, density=1000.0, absorption=0.75, alpha_power=1.5
    )
    py_source = kw.Source.from_mask(
        np.ascontiguousarray(source_mask[:, :, None]),
        np.ascontiguousarray(signal),
        0.25e6,
        mode="additive",
    )
    py = _run_pykwavers(
        grid_shape=(nx, ny, 1),
        spacing=(dx, dx, dx),
        medium=py_medium,
        source=py_source,
        sensor_mask=sensor_mask,
        n_time=int(kgrid.Nt),
        dt=float(kgrid.dt),
        absorption=0.75,
        alpha_power=1.5,
    )
    return _finish(
        "tvsp_homogeneous_medium_monopole",
        sensor_mask,
        kwave["p"],
        py.sensor_data,
        int(kgrid.Nt),
        float(kgrid.dt),
        ("source signal is filter_time_series of the 0.25 MHz tone, shared by both solvers",),
    )


RUNNERS: dict[str, Callable[[], ExampleComparison]] = {
    "ivp_homogeneous_medium": ivp_homogeneous_medium,
    "ivp_binary_sensor_mask": ivp_binary_sensor_mask,
    "ivp_1D_simulation": ivp_1d_simulation,
    "tvsp_homogeneous_medium_monopole": tvsp_homogeneous_medium_monopole,
}


def _register_later_runners() -> None:
    from kwave_examples.cases_sensors import SENSOR_RUNNERS
    from kwave_examples.cases_tvsp import TVSP_RUNNERS

    RUNNERS.update(TVSP_RUNNERS)
    RUNNERS.update(SENSOR_RUNNERS)


_register_later_runners()


def run_example(example_id: str) -> ExampleComparison:
    try:
        runner = RUNNERS[example_id]
    except KeyError as exc:
        raise KeyError(f"no fresh runner for {example_id}") from exc
    comparison = runner()
    if comparison.example_id != example_id:
        raise AssertionError(f"runner for {example_id} returned {comparison.example_id}")
    return comparison
