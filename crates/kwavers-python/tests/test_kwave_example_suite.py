"""Fresh k-Wave example comparisons.

Each test runs k-wave-python and pykwavers. A ``pass`` row must meet the PSTD
gate. A ``fail`` row must miss it: the miss is the finding, and a later match
fails this test until the catalog is promoted. Gain, half-gain, and a one-step
delay of the reference itself must miss the gate on that example's waveform.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from kwave_examples.cases import RUNNERS, ivp_binary_sensor_mask, run_example  # noqa: E402
from kwave_examples.inventory import BY_ID  # noqa: E402
from kwave_examples.metrics import (  # noqa: E402
    KnownFailureSignature,
    classify_comparison,
    relative_l2,
)

# Narrow signatures for catalog rows currently expected to fail. Any other
# failure mode (zero output, sign inversion, timing shift, or drift outside the
# tracked signature) fails CI normally instead of being hidden as xfail.
KNOWN_FAILURES: dict[str, KnownFailureSignature] = {
    # Pending #1622: k-wave-python 0.6.2 returns collocated ux/uy whereas
    # kwavers records raw staggered ux/uy (L2 0.197, Linf 0.233, RMS 1.000, r 0.981, lag 0).
    "ivp_recording_particle_velocity": KnownFailureSignature(
        l2_min=0.15,
        l2_max=0.25,
        linf_min=0.18,
        linf_max=0.30,
        rms_ratio_min=0.98,
        rms_ratio_max=1.02,
        correlation_min=0.97,
        expected_best_lag=0,
    ),
}

_HAVE_KWAVE = True
try:
    import kwave  # noqa: F401
except ImportError:
    _HAVE_KWAVE = False

_HAVE_PYKWAVERS = True
try:
    import pykwavers  # noqa: F401
except ImportError:
    _HAVE_PYKWAVERS = False

requires_solvers = pytest.mark.skipif(
    not _HAVE_KWAVE
    or not _HAVE_PYKWAVERS
    or os.getenv("KWAVERS_SKIP_KWAVE", "0") == "1"
    or os.getenv("KWAVERS_RUN_SLOW", "0") != "1",
    reason="Requires pykwavers, k-wave-python, and KWAVERS_RUN_SLOW=1",
)


@requires_solvers
@pytest.mark.slow
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("example_id", sorted(RUNNERS))
def test_fresh_example_parity(example_id: str) -> None:
    record = BY_ID[example_id]
    comparison = run_example(example_id)
    assert comparison.reference_version
    assert comparison.n_sensors >= 1
    assert comparison.n_time >= 2
    assert comparison.reference.shape == comparison.candidate.shape
    assert comparison.dt > 0.0
    assert comparison.gain_rejected, "doubling the reference must fail the gate"
    assert comparison.half_gain_rejected, "halving the reference must fail the gate"
    assert comparison.delay_rejected, "a one-step delay of the reference must fail the gate"
    summary = comparison.report.summary()
    outcome = classify_comparison(
        record.status,
        comparison.report,
        KNOWN_FAILURES.get(example_id),
    )
    if outcome == "pass":
        return
    if outcome == "xfail":
        pytest.xfail(f"{record.note}\n{summary}")
    if record.status == "fail" and comparison.report.passed:
        pytest.fail(f"{example_id} now meets the PSTD gate; promote it to pass\n{summary}")
    if record.status == "fail":
        pytest.fail(f"{example_id} failed outside its tracked failure signature\n{summary}")
    if record.status == "pass":
        pytest.fail(summary)
    pytest.fail(f"{example_id} was measured and is still not_covered\n{summary}")


@requires_solvers
def test_pykwavers_solver_entry_is_the_rust_extension() -> None:
    """The comparison calls the extension, not a Python re-export of k-wave."""
    import pykwavers
    import pykwavers._pykwavers as extension

    assert pykwavers.Simulation is extension.Simulation
    # PyO3 exposes #[pymethods] as a method_descriptor, not a Python function.
    assert type(pykwavers.Simulation.run).__name__ == "method_descriptor"
    held = np.ones((8, 8, 1), dtype=np.float64)
    source = pykwavers.Source.from_initial_pressure(held)
    held[:] = 0.0
    stored = np.asarray(source.initial_pressure)
    assert stored.shape == (8, 8, 1)
    assert np.all(stored == 1.0)


@requires_solvers
@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_pml_alpha_changes_only_the_rust_side() -> None:
    """A kwavers-only PML change moves pykwavers and leaves k-wave-python alone.

    The binary-arc example agrees at ~1e-15 with the default PML. Setting
    pykwavers ``pml_alpha`` to 0 removes its absorbing layer. k-wave-python
    is still called once, for the reference, and that reference matches the
    unperturbed run. The Rust trace does not.
    """
    import kwave.kspaceFirstOrder as kwave_first_order

    baseline = ivp_binary_sensor_mask()
    assert baseline.report.l2 < 1e-8

    calls = {"n": 0}
    real = kwave_first_order.kspaceFirstOrder

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    kwave_first_order.kspaceFirstOrder = _counting
    try:
        perturbed = ivp_binary_sensor_mask(pml_alpha=0.0)
    finally:
        kwave_first_order.kspaceFirstOrder = real

    assert calls["n"] == 1
    np.testing.assert_array_equal(baseline.reference, perturbed.reference)
    assert not np.shares_memory(baseline.candidate, perturbed.candidate)
    moved = relative_l2(baseline.candidate, perturbed.candidate)
    # Measured: baseline L2 3.23e-15, pml_alpha=0 raises both comparisons to 1.22.
    assert moved > 0.5, moved
    assert perturbed.report.l2 > 0.5
    assert baseline.report.l2 < 1e-12
