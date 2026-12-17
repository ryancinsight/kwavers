"""Parity metric contracts including zero and constant references."""

import numpy as np
import pytest

from conftest import compute_error_metrics


def test_zero_reference_is_not_a_false_pass():
    zeros = np.zeros(8)
    match = compute_error_metrics(zeros, zeros)
    assert match["l2_error"] == match["linf_error"] == 0.0
    assert match["rms_ratio"] == match["correlation"] == 1.0
    miss = compute_error_metrics(zeros, np.ones(8))
    assert all(np.isinf(miss[k]) for k in ("l2_error", "linf_error", "rms_ratio"))
    assert miss["correlation"] == 0.0
    assert miss["rmse"] == miss["max_abs_error"] == 1.0


def test_metric_gain_and_constant_inputs():
    ref = np.arange(8, dtype=float)
    metrics = compute_error_metrics(ref, 2 * ref)
    assert metrics["l2_error"] == metrics["linf_error"] == 1.0
    assert metrics["rms_ratio"] == 2.0
    assert np.isclose(metrics["correlation"], 1.0)
    same = compute_error_metrics(np.ones(8), np.ones(8))
    assert same["correlation"] == 1.0


@pytest.mark.parametrize("test", [[], [np.nan], [np.inf]])
def test_metric_rejects_empty_or_nonfinite_comparison(test):
    with pytest.raises(ValueError):
        compute_error_metrics([1.0], test)

@pytest.mark.parametrize("value", [1e-200, 1e200])
def test_metric_identical_extreme_values(value):
    result = compute_error_metrics([value], [value])
    assert result["l2_error"] == result["linf_error"] == 0.0
    assert result["rms_ratio"] == result["correlation"] == 1.0


def test_metric_rejects_a_hidden_tail():
    with pytest.raises(ValueError):
        compute_error_metrics([0.0], [0.0, 1.0])
