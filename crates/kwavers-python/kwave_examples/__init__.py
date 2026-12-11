"""Fresh k-Wave example parity.

The catalog lists every official MATLAB example and every k-wave-python
example. Runners execute the current pykwavers build against a k-wave-python
run started in this process. Nothing here reads a stored pressure archive or
a saved PASS line.
"""

from kwave_examples.inventory import CATALOG, ExampleRecord
from kwave_examples.metrics import PSTD_GATE, ParityGate, evaluate_parity

__all__ = [
    "CATALOG",
    "ExampleRecord",
    "PSTD_GATE",
    "ParityGate",
    "evaluate_parity",
]
