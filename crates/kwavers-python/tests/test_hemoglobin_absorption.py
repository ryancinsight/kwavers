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
