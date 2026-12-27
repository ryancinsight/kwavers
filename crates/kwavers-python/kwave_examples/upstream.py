"""Compare the actual pinned k-wave-python example entry points to Rust PSTD.

Only simulator arguments cross the boundary. The upstream call runs unchanged,
including its sensor interpolation. Kwavers gets the same physical inputs. No
external result or fitted alignment enters the candidate solve.
"""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from kwave_examples.cases import ROUNDOFF_GATE, _pad_time
from kwave_examples.metrics import evaluate_field_parity, evaluate_parity


def _volume(field, shape, dtype=np.float64):
    return np.ascontiguousarray(np.asarray(field, dtype=dtype).reshape(shape + (1,) * (3 - len(shape))))


def _sensor(grid, raw, histories):
    """Return a binary recording mask and a map back to the original points."""
    shape = tuple(grid.N)
    mask = np.asarray(raw)
    if not histories:
        # Request the entire field via p_final, without an Nx*Ny*Nz*Nt history.
        probe = np.zeros(shape, bool)
        probe[tuple(grid.N // 2)] = True
        return probe, None
    if mask.size == np.prod(shape):
        mask = mask.reshape(shape).astype(bool)
        # Assign a row to each active point in the native Fortran order.
        rows = np.zeros(shape, int, order="F")
        rows.T[mask.T] = np.arange(mask.sum())
        order = rows[mask]
        return mask, lambda values, block=slice(None): values[order[block]]

    # Record only the interpolation stencil, once per distinct grid point.
    points = mask.T / grid.spacing + grid.N // 2
    if not np.all((points >= 0) & (points <= grid.N - 1)):
        raise ValueError("Cartesian detector outside grid")
    lower = np.minimum(np.floor(points).astype(int), grid.N - 2)
    delta = points - lower
    stencil = np.zeros(shape, bool)
    corners = []
    for bits in product((0, 1), repeat=len(shape)):
        pos = tuple((lower + bits).T)
        weight = np.prod(np.where(bits, delta, 1 - delta), axis=1)
        stencil[pos] = True
        corners.append((pos, weight))
    rows = np.zeros(shape, int, order="F")
    rows.T[stencil.T] = np.arange(np.count_nonzero(stencil))
    def interpolate(values, block=slice(None)):
        return sum(w[block, None] * values[rows[pos][block]] for pos, w in corners)

    return stencil, interpolate


def _history_report(reference, native, gather):
    """Gate every time series, limiting row reordering and lag scratch to a block."""
    reference = np.atleast_2d(reference)
    native = np.atleast_2d(native)
    batch = max(1, 1_000_000 // reference.shape[1])
    reports = []
    for start in range(0, reference.shape[0], batch):
        block = slice(start, start + batch)
        report = evaluate_parity(reference[block], gather(native, block), ROUNDOFF_GATE)
        assert report.passed, f"rows starting at {start}: {report.summary()}"
        reports.append(report)
    return max(reports, key=lambda report: report.l2)


def _source(kw, source, grid, options):
    from kwave.utils.filters import smooth

    shape = tuple(grid.N)
    if source.p0 is not None:
        initial = np.asarray(source.p0, dtype=float).reshape(shape)
        if options.get("smooth_p0", True) and grid.dim > 1:
            if not options["pml_inside"]:
                raise ValueError("External PML smoothing must be performed on the expanded grid")
            initial = smooth(initial, restore_max=True)
        return kw.Source.from_initial_pressure(_volume(initial, shape))
    if source.ux is not None:
        return kw.Source.from_velocity_mask(
            _volume(source.u_mask, shape), ux=_pad_time(source.ux, grid.Nt).ravel()
        )
    signal = _pad_time(source.p, grid.Nt)
    if signal.shape[0] > 1:
        indices = np.nonzero(np.asarray(source.p_mask).reshape(shape))
        signal = signal[np.argsort(np.ravel_multi_index(indices, shape, order="F"))]
    return kw.Source.from_mask(_volume(source.p_mask, shape), signal, 1e6,
                               mode=source.p_mode or "additive")


def _run(grid, medium, source, sensor, options, histories, final):
    import pykwavers as kw

    shape = tuple(grid.N)
    spacing = tuple(grid.spacing) + (grid.dx,) * (3 - grid.dim)
    speed = np.asarray(medium.sound_speed)
    rho = 1000.0 if medium.density is None else medium.density
    alpha = float(medium.alpha_coeff or 0)
    power = float(medium.alpha_power or 1.5)
    bon_a = float(medium.BonA or 0)
    if speed.size == 1 and np.size(rho) == 1:
        material = kw.Medium.homogeneous(
            sound_speed=speed.item(), density=float(np.asarray(rho).item()),
            absorption=alpha, alpha_power=power, nonlinearity=bon_a,
        )
    else:
        material = kw.Medium(*[
            _volume(np.full(shape, np.asarray(x).item()) if np.size(x) == 1 else x, shape)
            for x in (speed, rho)
        ])
    mask, gather = _sensor(grid, sensor.mask, histories)
    receiver = kw.Sensor.from_mask(_volume(mask, shape, bool))
    receiver.set_record_start_index(int(sensor.record_start_index or 1))
    dimensions = shape + (1,) * (3 - grid.dim)
    sim = kw.Simulation(
        kw.Grid(*dimensions, *spacing), material,
        _source(kw, source, grid, options), receiver, solver=kw.SolverType.PSTD,
    )
    sim.set_compatibility_mode("reference")
    sim.set_pml_size(int(options.get("pml_size", 20)))
    sim.set_pml_inside(options["pml_inside"])
    damping = options.get("pml_alpha", 2.0)
    if np.isscalar(damping):
        sim.set_pml_alpha(float(damping))
    else:
        sim.set_pml_alpha_xyz(*damping, *((0.0,) * (3 - len(damping))))
    if alpha:
        sim.set_alpha_coeff(alpha)
        sim.set_alpha_power(power)
        sim.set_power_law_dispersion(kw.PowerLawDispersion.Causal)
    if bon_a:
        sim.set_nonlinear(True)
    modes = ["p", "p_final"] if final else ["p"]
    result = sim.run(int(grid.Nt), float(grid.dt), record_modes=modes)
    return result, gather


def compare(path: Path):
    import resource  # Linux hosted runner

    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    upstream = module.kspaceFirstOrder
    count = 0

    def paired(kgrid, medium, source, sensor, **options):
        nonlocal count
        start = perf_counter()
        ref = upstream(kgrid, medium, source, sensor, **options)
        split = perf_counter()
        traces = "p" in ref
        final = "p_final" in ref
        assert traces or final, ref.keys()
        result, gather = _run(kgrid, medium, source, sensor, options, traces, final)
        elapsed = perf_counter() - split
        reports = {}
        if traces:
            reports["p"] = _history_report(ref["p"], result.sensor_data, gather)
        if final:
            # Rust exposes the computational domain, including exterior
            # strips. NumPy returns the interior on each damped axis.
            width = int(options.get("pml_size", 20))
            shape = kgrid.N if options["pml_inside"] else kgrid.N + 2 * width
            field = np.asarray(result.p_final_field).reshape(tuple(shape))
            damping = np.broadcast_to(options.get("pml_alpha", 2.0), (kgrid.dim,))
            if width:
                field = field[tuple(slice(width, -width) if a else slice(None) for a in damping)]
            reports["p_final"] = evaluate_field_parity(
                np.atleast_2d(ref["p_final"]), np.atleast_2d(field), ROUNDOFF_GATE
            )
        count += 1
        print(f"{path.stem} #{count}: reference={split-start:.3f}s rust={elapsed:.3f}s",
              f"peak_KiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)
        for key, report in reports.items():
            print(key, report.summary(), flush=True)
            assert report.passed, report.summary()
        return ref

    module.kspaceFirstOrder = paired
    module.run(backend="python", device="cpu", quiet=True)
    expected = {
        "sd_focussed_detector_2D": 2,
        "sd_focussed_detector_3D": 2,
        "na_source_smoothing": 3,
        "sd_directivity_modelling_2D": 11,
        "sd_directivity_modelling_3D": 11,
    }.get(path.stem, 1)
    assert count == expected, f"{path.stem} executed {count} of {expected} comparisons"
