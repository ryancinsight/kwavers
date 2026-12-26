#!/usr/bin/env python3
"""
Direct k-wave-python example parity tests for pykwavers.

This suite exercises exact example reproductions against the vendored
k-wave-python examples and asserts on metrics, not only on successful execution.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from conftest import requires_kwave
from parity_test_utils import load_example_module


skip_kwave = os.getenv("KWAVERS_SKIP_KWAVE", "0") == "1"
run_slow = os.getenv("KWAVERS_RUN_SLOW", "0") == "1"
slow_reason = "Set KWAVERS_RUN_SLOW=1 to run slow k-wave-python tests"


def _load_example_module():
    return load_example_module("compare_pr_3D_FFT_planar_sensor.py")


@requires_kwave
@pytest.mark.skipif(skip_kwave, reason="KWAVERS_SKIP_KWAVE=1")
@pytest.mark.skipif(not run_slow, reason=slow_reason)
class TestKWaveExampleParity:
    """Metrics-based parity coverage for vendored k-wave-python examples."""

    def test_pr_3d_fft_planar_sensor_metrics(self):
        """Exact planar-sensor initial-pressure example matches on trace metrics."""
        module = _load_example_module()
        result = module.run_comparison(use_cache=False)

        kw_pressure = np.asarray(result["kwave"]["pressure"], dtype=np.float64)
        py_pressure = np.asarray(result["pykwavers"]["pressure"], dtype=np.float64)
        summary = result["summary"]
        trace_metrics = result["trace_metrics"]

        assert kw_pressure.shape == py_pressure.shape, (
            f"shape mismatch: {kw_pressure.shape} != {py_pressure.shape}"
        )
        assert np.all(np.isfinite(kw_pressure))
        assert np.all(np.isfinite(py_pressure))
        assert np.max(np.abs(kw_pressure)) > 0.0
        assert np.max(np.abs(py_pressure)) > 0.0

        assert summary["n_sensors"] == kw_pressure.shape[0]
        assert len(trace_metrics) == 3
        checks = module.evaluate_parity_contract(result)
        assert all(checks.values()), checks
