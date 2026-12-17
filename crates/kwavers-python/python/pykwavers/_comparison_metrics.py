"""Shared numerical metrics for solver and reference comparisons."""

import numpy as np


def compute_error_metrics(reference, test):
    """Compare flattened, time-aligned signals of equal length.

    Two exactly zero traces agree perfectly. A nonzero candidate against a
    zero reference has infinite relative errors and amplitude ratio.
    Callers requiring temporal alignment must perform it before comparison.
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    tst = np.asarray(test, dtype=np.float64).ravel()
    if ref.size != tst.size or ref.size == 0:
        raise ValueError("comparison requires non-empty signals of equal length")
    if not (np.isfinite(ref).all() and np.isfinite(tst).all()):
        raise ValueError("comparison requires finite signals")

    ref_peak = float(np.max(np.abs(ref)))
    tst_peak = float(np.max(np.abs(tst)))
    scale = max(ref_peak, tst_peak)
    # Scale before subtraction or squaring, including for finite extreme
    # values for which the ordinary norm would underflow or overflow.
    if scale:
        with np.errstate(over="ignore"):
            raw_difference = tst - ref
        difference = np.where(
            np.isfinite(raw_difference),
            raw_difference / scale,
            tst / scale - ref / scale,
        )
        abs_scaled = float(np.max(np.abs(difference)))
        max_error = scale * abs_scaled
        rmse = scale * float(np.sqrt(np.mean(difference**2)))
    else:
        difference = np.zeros_like(ref)
        abs_scaled = max_error = rmse = 0.0

    if ref_peak == 0.0:
        relative = 0.0 if tst_peak == 0.0 else float("inf")
        ratio = 1.0 if tst_peak == 0.0 else float("inf")
        correlation = 1.0 if tst_peak == 0.0 else 0.0
        l2_error = linf_error = relative
    else:
        ref_unit = ref / ref_peak
        ref_norm = float(np.linalg.norm(ref_unit))
        relative_scale = scale / ref_peak
        l2_error = relative_scale * (float(np.linalg.norm(difference)) / ref_norm)
        linf_error = relative_scale * abs_scaled
        if tst_peak:
            tst_unit = tst / tst_peak
            ratio = (tst_peak / ref_peak) * (float(np.linalg.norm(tst_unit)) / ref_norm)
            if np.std(ref_unit) > 0.0 and np.std(tst_unit) > 0.0:
                correlation = float(np.corrcoef(ref_unit, tst_unit)[0, 1])
            else:
                correlation = 1.0 if np.array_equal(ref, tst) else 0.0
        else:
            ratio = correlation = 0.0
    return {
        "l2_error": l2_error,
        "linf_error": linf_error,
        "rmse": rmse,
        "max_abs_error": max_error,
        "correlation": correlation,
        "rms_ratio": ratio,
    }
