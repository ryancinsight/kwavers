"""Public installed-wheel regression for checked attenuation conversion."""

import numpy as np
import pytest


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("index", [(0, 0, 0), (3, 3, 3)])
def test_rejects_finite_attenuation_that_overflows_conversion(order, index):
    import pykwavers as kw

    shape = (4, 4, 4)
    c = np.full(shape, 1500.0)
    rho = np.full(shape, 1000.0)
    alpha = np.full(shape, 0.75, order=order)
    alpha[index] = np.finfo(np.float64).max
    alpha.setflags(write=False)
    original = alpha.tobytes(order="A")
    with pytest.raises(ValueError, match="Absorption conversion to Np/m"):
        kw.Medium(c, rho, absorption=alpha)
    assert alpha.tobytes(order="A") == original
    assert not alpha.flags.writeable
    valid = np.full(shape, 0.75, order=order)
    valid[index] = 1e100
    assert not kw.Medium(c, rho, absorption=valid).is_homogeneous
