from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


BOOK_DIR = Path(__file__).resolve().parents[1] / "examples" / "book"
sys.path.insert(0, str(BOOK_DIR))


def test_chapter08_spreading_uses_rust_helper():
    source = (BOOK_DIR / "ch08_acoustic_propagation.py").read_text(encoding="utf-8")

    assert "kw.geometric_spreading_intensity_envelopes" in source
    assert "kw.spherical_wave_pressure" not in source
    assert "pykwavers optional" not in source


def test_geometric_spreading_binding_matches_normalized_laws():
    import pykwavers as kw

    radii = np.asarray([0.01, 0.02, 0.04], dtype=np.float64)
    spherical, cylindrical = (
        np.asarray(values, dtype=float)
        for values in kw.geometric_spreading_intensity_envelopes(radii)
    )

    assert np.array_equal(spherical, np.asarray([1.0, 0.25, 0.0625]))
    assert np.array_equal(cylindrical, np.asarray([1.0, 0.5, 0.25]))


def test_geometric_spreading_binding_rejects_invalid_radii():
    import pykwavers as kw

    with pytest.raises(ValueError):
        kw.geometric_spreading_intensity_envelopes(np.asarray([], dtype=np.float64))
    with pytest.raises(ValueError):
        kw.geometric_spreading_intensity_envelopes(np.asarray([0.0], dtype=np.float64))
    with pytest.raises(ValueError):
        kw.geometric_spreading_intensity_envelopes(np.asarray([1.0, np.nan], dtype=np.float64))

@pytest.mark.parametrize("cfl", [0.3, 0.5])
def test_dispersion_bindings_distinguish_plain_pstd_and_kspace(cfl):
    import pykwavers as kw

    kh = np.asarray([0.0, 1.0, 2.0, np.pi], dtype=np.float64)
    x = cfl * kh[1:] / 2.0
    expected = np.concatenate(([0.0], np.arcsin(x) / x - 1.0))
    np.testing.assert_allclose(kw.pstd_phase_error(kh, cfl), expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(kw.kspace_correction_error(kh, cfl), np.zeros_like(kh))
