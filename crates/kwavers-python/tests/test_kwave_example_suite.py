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

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from kwave_examples.cases import RUNNERS, run_example  # noqa: E402
from kwave_examples.inventory import BY_ID  # noqa: E402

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
    if record.status == "pass":
        assert comparison.report.passed, summary
        return
    if record.status == "fail":
        if comparison.report.passed:
            pytest.fail(f"{example_id} now meets the PSTD gate; promote it to pass\n{summary}")
        pytest.xfail(f"{record.note}\n{summary}")
    pytest.fail(f"{example_id} was measured and is still not_covered\n{summary}")
