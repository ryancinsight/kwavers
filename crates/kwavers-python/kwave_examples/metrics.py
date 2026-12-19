"""Parity metrics that fail on gain, delay, and shape error.

Relative L2 of a pure scale ``s`` is ``|s - 1|``, so an L2 bound of 0.01
rejects a 1% gain by itself. The RMS-ratio band is the same statement written
on the amplitudes, so a later change that normalizes the traces before the
L2 cannot make a 2× waveform pass. The lag check fails when shifting the
candidate by one sample fits the reference better than the recorded alignment.
That is the one-step delay from the sensor-recording bugs: a lossless
homogeneous PSTD trace sits near L2 1e-4 when the samples line up, and near
0.25 when they do not.

k-Wave's own examples are k-space PSTD. This gate is the PSTD gate. It is the
documented comparison criterion (relative L2 below 0.01, relative L∞ below
0.05), not the loose solver profiles that accepted a 2× waveform. FDTD
dispersion is a different error and is not given this bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ParityGate:
    """Bounds a fresh PSTD comparison must satisfy."""

    name: str
    l2_max: float
    linf_max: float
    rms_ratio_min: float
    rms_ratio_max: float


@dataclass(frozen=True)
class KnownFailureSignature:
    """Narrow signature for a tracked known failure allowed to xfail."""

    l2_min: float
    l2_max: float
    linf_min: float
    linf_max: float
    rms_ratio_min: float
    rms_ratio_max: float
    correlation_min: float
    expected_best_lag: int | None = 0

    def matches(self, report: ParityReport) -> bool:
        return (
            not report.passed
            and self.l2_min <= report.l2 <= self.l2_max
            and self.linf_min <= report.linf <= self.linf_max
            and self.rms_ratio_min <= report.rms_ratio <= self.rms_ratio_max
            and report.correlation >= self.correlation_min
            and report.best_lag == self.expected_best_lag
        )


# Documented criterion in pykwavers.comparison.DEFAULT_TOLERANCE_PROFILE.
# A lossless homogeneous PSTD case has been measured at L2 ≈ 1e-4 against
# k-wave-python; absorption and heterogeneity are held to this same published
# bound until a case shows the solvers agree more tightly. Failures stay
# failures.
PSTD_GATE = ParityGate(
    name="pstd",
    l2_max=0.01,
    linf_max=0.05,
    rms_ratio_min=0.99,
    rms_ratio_max=1.01,
)


@dataclass(frozen=True)
class ParityReport:
    l2: float
    linf: float
    rms_ratio: float
    correlation: float
    best_lag: int | None
    lag_l2: tuple[float, float, float] | None
    passed: bool
    reasons: tuple[str, ...]

    def summary(self) -> str:
        reason = "; ".join(self.reasons) if self.reasons else "within gate"
        if self.best_lag is None or self.lag_l2 is None:
            lag_part = "lag=n/a (spatial field)"
        else:
            lag_text = ", ".join(
                f"{lag:+d}:{value:.6g}" for lag, value in zip((-1, 0, 1), self.lag_l2)
            )
            lag_part = f"best_lag={self.best_lag:+d} lag_l2=[{lag_text}]"
        return (
            f"L2={self.l2:.6g} Linf={self.linf:.6g} "
            f"rms_ratio={self.rms_ratio:.6g} r={self.correlation:.6g} "
            f"{lag_part} {reason}"
        )


def classify_comparison(
    status: str,
    report: ParityReport,
    known_failure: KnownFailureSignature | None = None,
) -> Literal["pass", "xfail", "fail"]:
    """Classify a comparison without turning arbitrary regressions into xfail."""
    if status == "pass":
        return "pass" if report.passed else "fail"
    if status == "fail":
        if not report.passed and known_failure is not None and known_failure.matches(report):
            return "xfail"
        return "fail"
    return "fail"


def _as_float_vector(name: str, values: Array) -> Array:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite sample")
    return array


def relative_l2(reference: Array, candidate: Array) -> float:
    """``||candidate - reference||_2 / ||reference||_2``."""
    ref = _as_float_vector("reference", reference).ravel()
    cand = _as_float_vector("candidate", candidate).ravel()
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        raise ValueError("reference has zero L2 norm")
    return float(np.linalg.norm(cand - ref) / denom)


def relative_linf(reference: Array, candidate: Array) -> float:
    """``||candidate - reference||_∞ / ||reference||_∞``."""
    ref = _as_float_vector("reference", reference).ravel()
    cand = _as_float_vector("candidate", candidate).ravel()
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    scale = float(np.max(np.abs(ref)))
    if scale == 0.0:
        raise ValueError("reference has zero L∞ norm")
    return float(np.max(np.abs(cand - ref)) / scale)


def rms_ratio(reference: Array, candidate: Array) -> float:
    """``rms(candidate) / rms(reference)``. A pure gain ``s`` returns ``|s|``."""
    ref = _as_float_vector("reference", reference).ravel()
    cand = _as_float_vector("candidate", candidate).ravel()
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    ref_rms = float(np.sqrt(np.mean(ref * ref)))
    if ref_rms == 0.0:
        raise ValueError("reference has zero RMS")
    return float(np.sqrt(np.mean(cand * cand)) / ref_rms)


def correlation(reference: Array, candidate: Array) -> float:
    """Pearson correlation. Reported, and not a pass criterion: a scaled copy scores 1."""
    ref = _as_float_vector("reference", reference).ravel()
    cand = _as_float_vector("candidate", candidate).ravel()
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    ref_c = ref - ref.mean()
    cand_c = cand - cand.mean()
    denom = float(np.linalg.norm(ref_c) * np.linalg.norm(cand_c))
    if denom == 0.0:
        return 1.0 if np.array_equal(ref, cand) else 0.0
    return float(np.dot(ref_c, cand_c) / denom)


def _overlap_l2(reference: Array, candidate: Array, lag: int) -> float:
    """L2 on the overlap. Positive ``lag`` means the candidate is that many samples late."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    if ref.ndim == 1:
        ref = ref.reshape(1, -1)
        cand = cand.reshape(1, -1)
    n_time = ref.shape[-1]
    if abs(lag) >= n_time:
        raise ValueError(f"lag {lag} leaves no overlapping samples in length {n_time}")
    if lag > 0:
        return relative_l2(ref[..., :-lag], cand[..., lag:])
    if lag < 0:
        return relative_l2(ref[..., -lag:], cand[..., :lag])
    return relative_l2(ref, cand)


def delay_trace(reference: Array, steps: int) -> Array:
    """Return ``reference`` delayed by ``steps`` (leading samples become 0).

    This is the recording bug's shape: a pre-step zero in front and the last
    real sample dropped. It is not a circular shift.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    out = np.zeros_like(reference, dtype=np.float64)
    if steps == 0:
        out[...] = reference
        return out
    if reference.shape[-1] <= steps:
        return out
    out[..., steps:] = np.asarray(reference, dtype=np.float64)[..., :-steps]
    return out


def evaluate_parity(reference: Array, candidate: Array, gate: ParityGate = PSTD_GATE) -> ParityReport:
    """Score ``candidate`` against ``reference`` and apply ``gate``."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    lag_scores = tuple(_overlap_l2(ref, cand, lag) for lag in (-1, 0, 1))
    # A tie goes to lag 0. A one-step delay only wins when it is strictly closer.
    best_lag = min((-1, 0, 1), key=lambda lag: (lag_scores[lag + 1], abs(lag)))
    l2 = lag_scores[1]
    linf = relative_linf(ref, cand)
    ratio = rms_ratio(ref, cand)
    corr = correlation(ref, cand)
    reasons: list[str] = []
    if l2 >= gate.l2_max:
        reasons.append(f"relative L2 {l2:.6g} >= {gate.l2_max:.6g}")
    if linf >= gate.linf_max:
        reasons.append(f"relative L∞ {linf:.6g} >= {gate.linf_max:.6g}")
    if not gate.rms_ratio_min <= ratio <= gate.rms_ratio_max:
        reasons.append(
            f"RMS ratio {ratio:.6g} outside [{gate.rms_ratio_min:.6g}, {gate.rms_ratio_max:.6g}]"
        )
    if best_lag != 0:
        reasons.append(
            f"best integer lag is {best_lag:+d} "
            f"(L2 {lag_scores[best_lag + 1]:.6g} < aligned {l2:.6g})"
        )
    return ParityReport(
        l2=l2,
        linf=linf,
        rms_ratio=ratio,
        correlation=corr,
        best_lag=best_lag,
        lag_l2=lag_scores,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def evaluate_field_parity(
    reference: Array,
    candidate: Array,
    gate: ParityGate = PSTD_GATE,
) -> ParityReport:
    """Score a 2-D or 3-D spatial field snapshot without flattening into a lag search."""
    ref = _as_float_vector("reference", reference)
    cand = _as_float_vector("candidate", candidate)
    if ref.ndim < 2:
        raise ValueError(f"reference field must be at least 2-D, got {ref.ndim}-D")
    if cand.ndim < 2:
        raise ValueError(f"candidate field must be at least 2-D, got {cand.ndim}-D")
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} does not match reference {ref.shape}")
    l2 = relative_l2(ref, cand)
    linf = relative_linf(ref, cand)
    ratio = rms_ratio(ref, cand)
    corr = correlation(ref, cand)
    reasons: list[str] = []
    if l2 >= gate.l2_max:
        reasons.append(f"relative L2 {l2:.6g} >= {gate.l2_max:.6g}")
    if linf >= gate.linf_max:
        reasons.append(f"relative L∞ {linf:.6g} >= {gate.linf_max:.6g}")
    if not gate.rms_ratio_min <= ratio <= gate.rms_ratio_max:
        reasons.append(
            f"RMS ratio {ratio:.6g} outside [{gate.rms_ratio_min:.6g}, {gate.rms_ratio_max:.6g}]"
        )
    return ParityReport(
        l2=l2,
        linf=linf,
        rms_ratio=ratio,
        correlation=corr,
        best_lag=None,
        lag_l2=None,
        passed=not reasons,
        reasons=tuple(reasons),
    )
