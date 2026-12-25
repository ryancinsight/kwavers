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


def _load_comparison_report_generator(monkeypatch):
    """Load ComparisonReportGenerator in both normal and --import-mode=importlib runs."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    if "pykwavers.comparison" not in sys.modules:
        try:
            import pykwavers.comparison  # noqa: F401
        except ImportError:
            pkg_root = tests_dir.parent / "python" / "pykwavers"
            fake_pkg = types.ModuleType("pykwavers")
            fake_pkg.__path__ = [str(pkg_root)]
            monkeypatch.setitem(sys.modules, "pykwavers", fake_pkg)

            comp_spec = importlib.util.spec_from_file_location(
                "pykwavers.comparison", pkg_root / "comparison.py"
            )
            assert comp_spec is not None and comp_spec.loader is not None
            comp_mod = importlib.util.module_from_spec(comp_spec)
            monkeypatch.setitem(sys.modules, "pykwavers.comparison", comp_mod)
            comp_spec.loader.exec_module(comp_mod)

    if "comparison_report" in sys.modules:
        return sys.modules["comparison_report"].ComparisonReportGenerator

    report_spec = importlib.util.spec_from_file_location(
        "comparison_report", tests_dir / "comparison_report.py"
    )
    assert report_spec is not None and report_spec.loader is not None
    report_mod = importlib.util.module_from_spec(report_spec)
    sys.modules["comparison_report"] = report_mod
    report_spec.loader.exec_module(report_mod)
    return report_mod.ComparisonReportGenerator


@pytest.mark.parametrize(
    ("solver_type", "gain", "expected"),
    [
        ("fdtd", 1.0, True),
        ("fdtd", 0.8, False),
        ("fdtd", 1.2, False),
        ("FDTD", 0.9, True),
        ("pstd", 1.0, True),
        ("pstd", 0.95, False),
        ("pstd", 1.05, False),
        ("hybrid", 0.95, False),
        ("unknown", 0.95, False),
    ],
)
def test_comparison_report_enforces_tolerance_profiles(solver_type, gain, expected, monkeypatch):
    """ComparisonReportGenerator must enforce the shared tolerance profile (#1512)."""
    ComparisonReportGenerator = _load_comparison_report_generator(monkeypatch)

    t = np.arange(600) * 4e-8
    ref = 1e5 * np.sin(2 * np.pi * 1e6 * (t - 6e-6)) * np.exp(-(((t - 6e-6) / 1.5e-6) ** 2))
    gen = ComparisonReportGenerator()
    result = gen.compute_metrics(ref, gain * ref, name="gain_check", solver_type=solver_type)
    assert result.passed is expected
    assert isinstance(result.passed, bool)
    if solver_type == "fdtd" and gain in (0.8, 1.2):
        # For FDTD, 0.8x and 1.2x satisfy L2/Linf/correlation and must fail ONLY amplitude_ratio_tol.
        assert result.l2_error < 0.25
        assert result.linf_error < 0.40
        assert result.correlation > 0.98
        assert abs(result.rms_ratio - 1.0) > 0.15


def test_comparison_report_edge_cases(monkeypatch):
    """ComparisonReportGenerator handles empty and constant inputs and mirrors all profiles."""
    ComparisonReportGenerator = _load_comparison_report_generator(monkeypatch)

    gen = ComparisonReportGenerator()
    assert {"fdtd", "pstd", "hybrid"}.issubset(gen.SOLVER_TOLERANCES.keys())

    empty = gen.compute_metrics(np.array([]), np.array([]), name="empty")
    assert empty.passed is False

    const = gen.compute_metrics(np.ones(8), np.ones(8), name="const", solver_type="pstd")
    assert const.passed is True
    assert const.correlation == 1.0
    assert const.l2_error == 0.0
