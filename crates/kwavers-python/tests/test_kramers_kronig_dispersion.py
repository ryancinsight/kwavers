"""Kramers–Kronig values through the public Python binding."""

import numpy as np
import pytest

from pykwavers import kramers_kronig_sound_speed


@pytest.mark.parametrize(
    ("alpha_db_cm_mhzy", "exponent", "speed_2_mhz", "speed_5_mhz"),
    [
        (2.0, 1.5, 1543.61, 1550.82),  # Cartilage
        (0.57, 1.0, 1541.09, 1542.54),  # Muscle
    ],
)
def test_kramers_kronig_sound_speed(alpha_db_cm_mhzy, exponent, speed_2_mhz, speed_5_mhz):
    speed_ref = 1540.0
    frequency_ref = 1e6
    alpha_np_m_hzy = alpha_db_cm_mhzy * 100.0 * np.log(10.0) / (20.0 * frequency_ref**exponent)
    speeds = kramers_kronig_sound_speed(
        np.array([0.5e6, frequency_ref, 2e6, 5e6]),
        alpha_np_m_hzy,
        exponent,
        frequency_ref,
        speed_ref,
    )
    assert speeds[0] < speed_ref
    assert speeds[1] == speed_ref
    np.testing.assert_allclose(speeds[2:], [speed_2_mhz, speed_5_mhz], rtol=0.0, atol=0.01)
