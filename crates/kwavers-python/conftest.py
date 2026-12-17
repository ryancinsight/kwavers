"""
Shared pytest fixtures for pykwavers validation test suite.

Provides common grid, medium, source, and sensor configurations
used across all parity and validation tests.
"""

from pathlib import Path
import os
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
python_package_mode = os.getenv("KWAVERS_PYTHON_PACKAGE", "source")
if python_package_mode == "source":
    for path in (
        ROOT / "python",
        ROOT / "examples",
        ROOT.parent / "external" / "k-wave-python",
    ):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

# On Windows, the _pykwavers extension depends on MSYS2 UCRT64 runtime DLLs.
# Add the standard MSYS2 ucrt64 bin path so the venv CPython can resolve them.
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _msys2_ucrt64_bin = Path("D:/msys64/ucrt64/bin")
    if _msys2_ucrt64_bin.exists():
        os.add_dll_directory(str(_msys2_ucrt64_bin))

try:
    import pykwavers as kw
    _HAS_EXTENSION = True
except ImportError:
    # The compiled _pykwavers extension is not importable (bare source tree
    # without a built wheel). Tests that need the extension are skipped via
    # requires_extension; pure-Python surface/staleness tests still run.
    kw = None
    _HAS_EXTENSION = False

requires_extension = pytest.mark.skipif(
    not _HAS_EXTENSION, reason="pykwavers._pykwavers extension not importable"
)

# ---------------------------------------------------------------------------
# k-wave-python availability
# ---------------------------------------------------------------------------

try:
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.data import Vector
    from kwave.utils.mapgen import make_disc, make_ball
    from kwave.utils.signals import tone_burst

    HAS_KWAVE = True
except ImportError:
    HAS_KWAVE = False

# Marker for tests requiring k-wave-python
requires_kwave = pytest.mark.skipif(not HAS_KWAVE, reason="k-wave-python not installed")


# ---------------------------------------------------------------------------
# Small grid fixtures (fast, for unit tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def grid():
    """32^3 grid with 0.1 mm spacing."""
    return kw.Grid(nx=32, ny=32, nz=32, dx=0.1e-3, dy=0.1e-3, dz=0.1e-3)


@pytest.fixture
def medium():
    """Homogeneous water medium: c=1500 m/s, rho=1000 kg/m^3."""
    return kw.Medium.homogeneous(sound_speed=1500.0, density=1000.0)


@pytest.fixture
def source(grid):
    """1 MHz, 100 kPa plane wave source."""
    return kw.Source.plane_wave(grid, frequency=1e6, amplitude=1e5)


@pytest.fixture
def sensor():
    """Point sensor at center of 32^3 grid with 0.1mm spacing."""
    return kw.Sensor.point(position=(0.0016, 0.0016, 0.0016))


# ---------------------------------------------------------------------------
# Medium-sized grid fixtures (for parity tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def grid_64():
    """64^3 grid with 0.1 mm spacing."""
    return kw.Grid(nx=64, ny=64, nz=64, dx=0.1e-3, dy=0.1e-3, dz=0.1e-3)


@pytest.fixture
def grid_2d():
    """64x64x1 quasi-2D grid with 0.1 mm spacing."""
    return kw.Grid(nx=64, ny=64, nz=1, dx=0.1e-3, dy=0.1e-3, dz=0.1e-3)


# ---------------------------------------------------------------------------
# Simulation parameter fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def water_params():
    """Standard water acoustic parameters."""
    return {
        "sound_speed": 1500.0,
        "density": 1000.0,
        "frequency": 1e6,
        "amplitude": 1e5,
    }


@pytest.fixture
def bone_params():
    """Cortical bone acoustic parameters."""
    return {
        "sound_speed": 3000.0,
        "density": 1850.0,
    }


@pytest.fixture
def soft_tissue_params():
    """Soft tissue acoustic parameters."""
    return {
        "sound_speed": 1540.0,
        "density": 1050.0,
    }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compute_cfl_dt(dx, sound_speed, cfl=0.3):
    """Compute CFL-stable time step."""
    return cfl * dx / sound_speed


# Import the same metric implementation as the installed comparison bridge.
# A source-only pytest run may not have the compiled extension. Load the pure
# NumPy module directly in that case without importing pykwavers.__init__.
if _HAS_EXTENSION:
    from pykwavers._comparison_metrics import compute_error_metrics
else:
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "_comparison_metrics",
        ROOT / "python" / "pykwavers" / "_comparison_metrics.py",
    )
    assert spec is not None and spec.loader is not None
    metrics_module = module_from_spec(spec)
    spec.loader.exec_module(metrics_module)
    compute_error_metrics = metrics_module.compute_error_metrics
