"""Absolute OMLC checks through the installed extension."""

import numpy as np
import pykwavers as kw


def test_tetramer_absorption_and_absolute_concentrations():
    nm = np.array([760.0, 800.0, 850.0])
    oxy = kw.hbo2_molar_absorption(nm)
    deoxy = kw.hb_molar_absorption(nm)
    np.testing.assert_allclose(
        [oxy[1], deoxy[1]], [187890.94358831413, 175392.51170354245], rtol=2e-13
    )
    mu = np.array([402.8400251214199, 368.28282804576525, 436.5682915635967])
    fit = kw.spectroscopic_unmixing_lstsq(np.column_stack((oxy, deoxy)), mu)
    np.testing.assert_allclose(fit, [0.0014, 0.0006], rtol=2e-12, atol=0.0)


def test_wheel_spectra_and_transmission():
    # OMLC decadic values. 760.5 nm lies 1/4 of the way from 760 to 762.
    nm = np.array([800.0, 760.5, 980.0, 649.0, 1001.0], dtype=np.float64)
    for lookup, decadic in (
        (kw.hbo2_molar_absorption, [816.0, 589.0, 1128.0, 368.0, 1024.0]),
        (kw.hb_molar_absorption, [761.72, 1538.5, 359.656, 3750.12, 206.784]),
    ):
        k = lookup(nm)
        assert k.shape == nm.shape and k.dtype == np.float64
        # One millimolar tetramers through a 1 cm path.
        np.testing.assert_allclose(
            np.exp(-k * 0.001 * 0.01),
            np.power(10.0, -0.001 * np.array(decadic)),
            rtol=2e-13,
            atol=0.0,
        )
        assert np.isnan(lookup(np.array([np.nan, np.inf, -np.inf]))).all()
        assert lookup(nm[:0]).shape == (0,)
        for invalid in (nm.astype(np.float32), nm.reshape(1, -1)):
            with np.testing.assert_raises(TypeError):
                lookup(invalid)
        with np.testing.assert_raises(RuntimeError):
            lookup(nm[::2])


if __name__ == "__main__":
    from importlib.machinery import EXTENSION_SUFFIXES
    from pathlib import Path
    import sys

    from pykwavers import _pykwavers

    native = Path(_pykwavers.__file__).resolve()
    assert native.is_relative_to(Path(sys.prefix).resolve())
    assert native.name.endswith(tuple(EXTENSION_SUFFIXES))
    print("Testing installed extension", native)
    test_tetramer_absorption_and_absolute_concentrations()
    test_wheel_spectra_and_transmission()
