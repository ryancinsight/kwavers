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
    KnownFailureSignature,
    classify_comparison,
    delay_trace,
    evaluate_field_parity,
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


def test_field_parity_preserves_geometry_without_spurious_lag() -> None:
    reference = np.arange(1, 201, dtype=np.float64).reshape(10, 20)
    candidate = np.arange(0, 200, dtype=np.float64).reshape(10, 20)
    # Flattening into the trace scorer finds a spurious +1 lag across voxels.
    flattened = evaluate_parity(reference.ravel(), candidate.ravel())
    assert flattened.best_lag == 1
    # Geometry-preserving field parity never fabricates a time-lag score.
    field_report = evaluate_field_parity(reference, candidate)
    assert field_report.passed
    assert field_report.best_lag is None
    assert field_report.lag_l2 is None
    assert "lag=n/a (spatial field)" in field_report.summary()


def test_field_parity_negative_controls_fail() -> None:
    reference = np.arange(1, 201, dtype=np.float64).reshape(10, 20)
    for bad in (np.zeros_like(reference), -reference, 2.0 * reference, 0.5 * reference):
        report = evaluate_field_parity(reference, bad)
        assert not report.passed
        assert report.best_lag is None
    with pytest.raises(ValueError, match="at least 2-D"):
        evaluate_field_parity(reference.ravel(), reference.ravel())
    with pytest.raises(ValueError, match="shape"):
        evaluate_field_parity(reference, reference.T)


def test_classify_comparison_only_xfails_known_signature() -> None:
    tone = _tone()
    dipole_sig = KnownFailureSignature(
        l2_min=0.01,
        l2_max=0.05,
        linf_min=0.01,
        linf_max=0.06,
        rms_ratio_min=0.95,
        rms_ratio_max=0.99,
        correlation_min=0.999,
        expected_best_lag=0,
    )
    matching = evaluate_parity(tone, 0.976 * tone)
    passing = evaluate_parity(tone, tone.copy())
    zero = evaluate_parity(tone, np.zeros_like(tone))
    inverted = evaluate_parity(tone, -tone)
    delayed = evaluate_parity(tone, delay_trace(tone, 1))

    assert classify_comparison("pass", passing) == "pass"
    for bad in (zero, inverted, delayed, matching):
        assert classify_comparison("pass", bad) == "fail"
        assert classify_comparison("pass", bad, dipole_sig) == "fail"

    assert classify_comparison("fail", matching, dipole_sig) == "xfail"
    assert classify_comparison("fail", matching, None) == "fail"
    assert classify_comparison("fail", passing, dipole_sig) == "fail"
    for bad in (zero, inverted, delayed):
        assert classify_comparison("fail", bad, dipole_sig) == "fail"


def test_score_array_comparison_gates_field_and_trace_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    import kwave_examples.cases_tvsp as cases_tvsp

    monkeypatch.setattr(cases_tvsp, "_versions", lambda: "test-0.0")
    field = np.arange(1, 201, dtype=np.float64).reshape(10, 20)
    trace = _tone()
    ok = cases_tvsp._score_array_comparison(
        "tvsp_steering_linear_array",
        field,
        field.copy(),
        trace,
        trace.copy(),
        (10, 20),
        0,
        trace.size,
        1e-7,
        ("ok",),
    )
    assert ok.report.passed
    assert ok.report.best_lag == 0
    assert ok.gain_rejected and ok.half_gain_rejected and ok.delay_rejected

    # Field mismatch fails even when the on-axis pressure trace matches.
    bad_field = cases_tvsp._score_array_comparison(
        "tvsp_steering_linear_array",
        field,
        field - 1.0,
        trace,
        trace.copy(),
        (10, 20),
        0,
        trace.size,
        1e-7,
        ("bad field",),
    )
    assert not bad_field.report.passed
    assert any(r.startswith("p_final:") for r in bad_field.report.reasons)

    # Trace delay fails even when the 2-D final field matches.
    bad_trace = cases_tvsp._score_array_comparison(
        "tvsp_steering_linear_array",
        field,
        field.copy(),
        trace,
        delay_trace(trace, 1),
        (10, 20),
        0,
        trace.size,
        1e-7,
        ("bad trace",),
    )
    assert not bad_trace.report.passed
    assert any(r.startswith("p:") for r in bad_trace.report.reasons)

