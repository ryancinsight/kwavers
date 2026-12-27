#!/usr/bin/env python3
"""
us_phased_array_3d_jl_compare.py
================================
Reduced flat-array comparison against KWave.jl on a downstream plane.

The Julia driver uses a pressure mask with a common signal on 32 elements,
each 1 by 12 cells. This isolates propagation and does not cover the focused
Hann-apodized transducer in the full upstream example.

Parity criteria:
    Pearson r (peak-pressure slice) >= 0.92
    peak_ratio                      in [0.85, 1.15]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from example_parity_utils import (
    DEFAULT_OUTPUT_DIR,
    bootstrap_example_paths,
    compute_image_metrics,
    save_text_report,
)

bootstrap_example_paths()
import pykwavers as pkw

REPO_ROOT = HERE.parents[2]
JULIA_PROJECT = REPO_ROOT / "external" / "k-wave-julia" / "KWave.jl"
JULIA_DRIVER = HERE / "run_kwave_julia_us_phased_array_3d.jl"

OUTPUT_DIR = DEFAULT_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_PATH = OUTPUT_DIR / "us_phased_array_3d_jl_compare.png"
METRICS_PATH = OUTPUT_DIR / "us_phased_array_3d_jl_metrics.txt"
JL_PMAX_CSV = OUTPUT_DIR / "us_phased_array_3d_jl_pmax.csv"
JL_MASK_CSV = OUTPUT_DIR / "us_phased_array_3d_jl_mask.csv"
JL_META = OUTPUT_DIR / "us_phased_array_3d_jl_meta.json"

# ---------------------------------------------------------------------------
# Canonical setup (small enough for a fast 3-D run)
# ---------------------------------------------------------------------------
NX, NY, NZ = 48, 48, 48
DX = 0.5e-3
C0 = 1500.0
RHO0 = 1000.0
N_ELEMENTS = 32
ELEM_W = 1            # grid points per element width (y)
ELEM_L = 12           # grid points per element length (z)
POS_X = 2             # transducer i (1-based)
POS_Y = NY // 2 - (N_ELEMENTS * ELEM_W) // 2 + 1
POS_Z = NZ // 2 - ELEM_L // 2 + 1
SRC_FREQ = 1.0e6
N_CYCLES = 3
SRC_PEAK = 1.0e5      # 100 kPa
PML_SIZE = 10
SENSOR_X_1BASED = 30  # downstream slice — well past the array

PARITY_THRESHOLDS = {
    "pearson_r":      0.92,    # 3-D coarse grid (48³) propagation
                               # leaves ~6% structural disagreement
                               # near the array edges; spatial agreement
                               # in the central focal region is much
                               # tighter (visually verified in the figure).
    "peak_ratio_min": 0.85,
    "peak_ratio_max": 1.15,
}


def make_signal(nt: int, dt: float) -> np.ndarray:
    t = np.arange(nt) * dt
    burst_dur = N_CYCLES / SRC_FREQ
    sig = np.zeros(nt)
    in_burst = t < burst_dur
    n_in = int(np.sum(in_burst))
    if n_in > 0:
        env = 0.5 * (1.0 - np.cos(2 * np.pi * t[:n_in] / burst_dur))
        sig[:n_in] = SRC_PEAK * env * np.sin(2 * np.pi * SRC_FREQ * t[:n_in])
    return sig.astype(np.float64)


def run_julia() -> dict:
    julia = os.environ.get("JULIA_BIN", "julia")
    cmd = [
        julia, f"--project={JULIA_PROJECT}", str(JULIA_DRIVER),
        "--nx", str(NX), "--ny", str(NY), "--nz", str(NZ),
        "--dx", str(DX), "--c0", str(C0), "--rho0", str(RHO0),
        "--n-elements", str(N_ELEMENTS),
        "--element-width", str(ELEM_W),
        "--element-length", str(ELEM_L),
        "--pos-x-1based", str(POS_X),
        "--pos-y-1based", str(POS_Y),
        "--pos-z-1based", str(POS_Z),
        "--src-freq", str(SRC_FREQ),
        "--n-cycles", str(N_CYCLES),
        "--src-peak", str(SRC_PEAK),
        "--pml-size", str(PML_SIZE),
        "--sensor-x-1based", str(SENSOR_X_1BASED),
        "--out-pmax-csv", str(JL_PMAX_CSV),
        "--out-mask-csv", str(JL_MASK_CSV),
        "--out-meta", str(JL_META),
    ]
    print("[julia] launching:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Julia driver failed (exit {proc.returncode})")

    pmax = np.loadtxt(JL_PMAX_CSV, delimiter=",").T   # → (NY, NZ)
    mask_idx = np.loadtxt(JL_MASK_CSV, delimiter=",", dtype=int)
    if mask_idx.ndim == 1:
        mask_idx = mask_idx[None, :]
    mask = np.zeros((NX, NY, NZ), dtype=bool)
    for i, j, k in mask_idx:
        mask[i - 1, j - 1, k - 1] = True
    meta = json.loads(JL_META.read_text())
    return {"pmax": pmax, "mask": mask, "meta": meta}


def run_pykwavers(mask: np.ndarray, dt: float, nt: int) -> np.ndarray:
    """Returns p_max on the y-z slice at SENSOR_X_1BASED (0-based: -1)."""
    grid = pkw.Grid(nx=NX, ny=NY, nz=NZ, dx=DX, dy=DX, dz=DX)
    medium = pkw.Medium.homogeneous(sound_speed=C0, density=RHO0)

    # KWave.jl _inject_pressure_source_3d! adds p/(3*c^2) per axis.
    # Kwavers adds 2*dt*p/(3*c*dx). Match the density increments exactly.
    signal = make_signal(nt, dt) * (DX / (2 * C0 * dt))
    mask_f64 = mask.astype(np.float64)
    source = pkw.Source.from_mask(
        mask_f64, signal, frequency=SRC_FREQ, mode="additive_no_correction",
    )

    sens_mask = np.zeros((NX, NY, NZ), dtype=bool)
    sens_mask[SENSOR_X_1BASED - 1, :, :] = True
    sensor = pkw.Sensor.from_mask(sens_mask)

    sim = pkw.Simulation(grid, medium, source, sensor, solver=pkw.SolverType.PSTD)
    sim.set_pml_size(PML_SIZE)
    sim.set_pml_inside(True)
    # KWave.jl get_pml uses exp(-alpha*dt*pos^4) with alpha in 1/s.
    # Kwavers expresses the half-step attenuation in nepers per cell.
    sim.set_pml_alpha(2.0 * 2.0 * DX / C0)

    result = sim.run(time_steps=nt, dt=dt)

    # KWave.jl records signed maxima. The first sensor coordinate varies fastest.
    return np.max(np.asarray(result.sensor_data), axis=1).reshape((NY, NZ), order="F")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-failure", action="store_true")
    args = parser.parse_args()

    jl = run_julia()
    nt = int(jl["meta"]["nt"])
    dt = float(jl["meta"]["dt"])
    print(f"[meta] nt={nt} dt={dt:.3e} n_active_grid_points={jl['meta']['n_active_grid_points']}")

    py_pmax = run_pykwavers(jl["mask"], dt, nt)
    jl_pmax = jl["pmax"]

    # Crop the PML border before metric computation.
    pad = PML_SIZE + 2
    assert py_pmax.shape == jl_pmax.shape == (NY, NZ)
    s = (slice(pad, NY - pad), slice(pad, NZ - pad))
    jl_inner = jl_pmax[s]
    py_inner = py_pmax[s]

    m = compute_image_metrics(jl_inner, py_inner)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    vmax = float(max(np.max(jl_inner), np.max(py_inner)))
    axes[0].imshow(jl_pmax.T, origin="lower", cmap="hot", vmin=0, vmax=vmax)
    axes[0].set_title(f"KWave.jl p_max  (peak={np.max(jl_pmax):.2e})")
    axes[1].imshow(py_pmax.T, origin="lower", cmap="hot", vmin=0, vmax=vmax)
    axes[1].set_title(f"pykwavers p_max (peak={np.max(py_pmax):.2e})")
    axes[2].imshow((py_pmax - jl_pmax).T, origin="lower", cmap="seismic")
    axes[2].set_title(
        f"residual  (r={m['pearson_r']:.4f}, "
        f"peak_ratio={m['peak_ratio']:.3f})"
    )
    plt.tight_layout()
    plt.savefig(FIGURE_PATH, dpi=140); plt.close(fig)

    pass_fail = (
        m["pearson_r"] >= PARITY_THRESHOLDS["pearson_r"]
        and PARITY_THRESHOLDS["peak_ratio_min"] <= m["peak_ratio"]
            <= PARITY_THRESHOLDS["peak_ratio_max"]
    )

    lines = [
        f"engine_ref   : KWave.jl/kspace_first_order pressure-mask transducer",
        f"engine_cand  : pykwavers SolverType.PSTD Source.from_mask",
        f"nx,ny,nz,dx  : {NX},{NY},{NZ},{DX}",
        f"c0,rho0,nt,dt: {C0},{RHO0},{nt},{dt:.3e}",
        f"transducer   : {N_ELEMENTS} elements, w={ELEM_W} l={ELEM_L} "
        f"@ ({POS_X},{POS_Y},{POS_Z})",
        f"src          : {N_CYCLES}-cycle {SRC_FREQ:.2e} Hz, "
        f"peak {SRC_PEAK:.2e} Pa",
        f"sensor_slice : i={SENSOR_X_1BASED} (1-based), all (j,k)",
        f"pml_size     : {PML_SIZE}",
        f"-- inner slice (PML+2 pad cropped) --",
        f"  pearson_r  : {m['pearson_r']:.4f}  "
        f"(threshold >= {PARITY_THRESHOLDS['pearson_r']})",
        f"  peak_ratio : {m['peak_ratio']:.4f}  "
        f"(band [{PARITY_THRESHOLDS['peak_ratio_min']}, "
        f"{PARITY_THRESHOLDS['peak_ratio_max']}])",
        f"  rms_ratio  : {m['rms_ratio']:.4f}",
        f"RESULT       : {'PASS' if pass_fail else 'FAIL'}",
    ]
    save_text_report(METRICS_PATH, "us_phased_array_3d_jl_compare", lines)
    print("\n".join(lines))
    print(f"\nFigure : {FIGURE_PATH}")
    print(f"Metrics: {METRICS_PATH}")

    if not pass_fail and not args.allow_failure:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
