"""Negative controls for the parity gate. No solver is involved."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from kwave_examples.metrics import (  # noqa: E402
    PSTD_GATE,
    delay_trace,
    evaluate_parity,
    relative_l2,
)


def _tone() -> np.ndarray:
    time = np.arange(600) * 4e-8
    return 1e5 * np.sin(2 * np.pi * 1e6 * (time - 6e-6)) * np.exp(-(((time - 6e-6) / 1.5e-6) ** 2))


def test_identical_trace_passes() -> None:
    tone = _tone()
    report = evaluate_parity(tone, tone.copy())
    assert report.passed
    assert report.best_lag == 0
    assert report.l2 == 0.0
    assert report.rms_ratio == 1.0


def test_small_noise_under_the_documented_bound_passes() -> None:
    tone = _tone()
    report = evaluate_parity(tone, tone * (1.0 + 1e-4))
    assert report.passed
    assert report.l2 < 1e-3


def test_two_percent_gain_fails() -> None:
    tone = _tone()
    report = evaluate_parity(tone, 1.02 * tone)
    assert not report.passed
    assert report.l2 == pytest.approx(0.02)


def test_doubled_halved_and_tenth_amplitude_fail() -> None:
    tone = _tone()
    for scale in (2.0, 0.5, 0.1, 0.001):
        report = evaluate_parity(tone, scale * tone)
        assert not report.passed, scale
        assert report.l2 == pytest.approx(abs(scale - 1.0))
        assert abs(report.rms_ratio - scale) < 1e-12


def test_one_step_delay_fails_and_is_detected_as_a_lag() -> None:
    tone = _tone()
    delayed = delay_trace(tone, 1)
    report = evaluate_parity(tone, delayed)
    assert not report.passed
    assert report.best_lag == 1
    assert report.l2 > PSTD_GATE.l2_max


def test_reversed_shape_fails_even_though_the_amplitude_matches() -> None:
    tone = _tone()
    flipped = tone[::-1].copy()
    report = evaluate_parity(tone, flipped)
    assert not report.passed
    assert report.rms_ratio == pytest.approx(1.0)
    assert report.l2 > PSTD_GATE.l2_max


def test_relative_l2_of_a_pure_scale_is_the_gain_error() -> None:
    reference = np.array([0.0, 1.0, -2.0, 0.5])
    assert relative_l2(reference, 3.0 * reference) == pytest.approx(2.0)


def test_zero_reference_is_rejected() -> None:
    zeros = np.zeros(8)
    try:
        evaluate_parity(zeros, zeros)
    except ValueError as exc:
        assert "zero" in str(exc)
    else:
        raise AssertionError("a zero reference must not pass")

