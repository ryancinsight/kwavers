"""Shared numerical metrics for solver and reference comparisons."""

import numpy as np


def compute_error_metrics(reference, test):
    """Compare the aligned common prefix of two flattened signals.

    Relative errors and amplitude ratio are zero/one for two exactly zero
    traces, respectively. A nonzero candidate against a zero reference is a
    failure, not a perfect match; its relative metrics are infinite.
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    tst = np.asarray(test, dtype=np.float64).ravel()
    n = min(ref.size, tst.size)
    if n == 0:
        raise ValueError("comparison requires non-empty reference and test")
    ref, tst = ref[:n], tst[:n]
    if not (np.isfinite(ref).all() and np.isfinite(tst).all()):
        raise ValueError("comparison requires finite signals")

    diff = tst - ref
    ref_norm = np.linalg.norm(ref)
    tst_norm = np.linalg.norm(tst)
    ref_peak = np.max(np.abs(ref))
    max_error = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    if ref_peak == 0.0:
        relative = 0.0 if max_error == 0.0 else float("inf")
        ratio = 1.0 if max_error == 0.0 else float("inf")
        correlation = 1.0 if max_error == 0.0 else 0.0
        l2_error = linf_error = relative
    else:
        l2_error = float(np.linalg.norm(diff) / ref_norm)
        linf_error = max_error / float(ref_peak)
        ratio = float(tst_norm / ref_norm)
        if np.std(ref) > 0.0 and np.std(tst) > 0.0:
            correlation = float(np.corrcoef(ref, tst)[0, 1])
        else:
            correlation = 1.0 if np.array_equal(ref, tst) else 0.0
    return {
        "l2_error": l2_error,
        "linf_error": linf_error,
        "rmse": rmse,
        "max_abs_error": max_error,
        "correlation": correlation,
        "rms_ratio": ratio,
    }
