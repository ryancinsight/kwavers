#!/usr/bin/env python3
"""Generate a live independent k-Wave reference for the GPU XYZ test.

Use the pinned upstream k-wave-python 0.6.2 NumPy backend, no PML damping
and no smoothing. This is intentionally a driven-source case rather than
the archived layered IVP: GPU PSTD does not accept an initial-pressure seed.
"""

from pathlib import Path
import sys

import numpy as np
from kwave import __version__
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder


def main():
    if __version__ != "0.6.2":
        raise RuntimeError(f"expected k-wave-python 0.6.2, got {__version__}")
    shape = (16, 12, 8)
    dx = 1.0e-3
    c0 = 1500.0
    dt = 0.2 * dx / c0
    nt = 12
    i, j, k = np.indices(shape)
    rho = 1000.0 + 500.0 * (i >= 8) + 300.0 * (j >= 6) + 200.0 * (k >= 4)
    grid = kWaveGrid(list(shape), [dx] * 3)
    grid.setTime(nt, dt)
    medium = kWaveMedium(sound_speed=np.full(shape, c0), density=rho)
    source = kSource()
    mask = np.zeros(shape, dtype=bool)
    mask[7, 5, 3] = True
    source.p_mask = mask
    source.p = np.zeros((1, nt), dtype=np.float64)
    source.p[0, 1] = 1.0
    source.p_mode = "additive"
    sensor = kSensor(mask=np.ones(shape, dtype=bool), record=["p_final"])
    result = kspaceFirstOrder(
        grid,
        medium,
        source,
        sensor,
        pml_inside=True,
        pml_size=2,
        pml_alpha=0.0,
        smooth_p0=False,
        backend="python",
        device="cpu",
        quiet=True,
    )
    pressure = np.asarray(result["p_final"], dtype=np.float64)
    if pressure.shape != shape or not np.isfinite(pressure).all():
        raise RuntimeError(f"invalid independent final pressure shape {pressure.shape}")
    if np.max(np.abs(pressure)) == 0.0:
        raise RuntimeError("zero independent pressure field")
    path = Path(sys.argv[1])
    np.savetxt(path, pressure.ravel(order="C"), fmt="%.17g")
    print(f"k-Wave {__version__}: {shape}, dt={dt}, Nt={nt}, pressure peak={np.max(np.abs(pressure))}, reference={path}")


if __name__ == "__main__":
    main()
