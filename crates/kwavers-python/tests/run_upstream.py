"""Hosted comparison of all top-level upstream example programs."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kwave_examples.upstream import compare  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[3] / "external/k-wave-python/examples"
PROGRAMS = sorted(EXAMPLES.glob("*.py"))
if len(PROGRAMS) != 29:
    raise RuntimeError(f"Expected 29 upstream Python examples, found {len(PROGRAMS)}")


def group(path):
    if path.stem == "sd_directivity_modelling_3D":
        return "upstream-directivity"
    if "3D" in path.stem:
        return "upstream-3d"
    return "upstream-2d"


if "KWAVE_GROUP" in os.environ:
    PROGRAMS = [p for p in PROGRAMS if group(p) == os.environ["KWAVE_GROUP"]]
    if not PROGRAMS:
        raise RuntimeError("Empty upstream comparison group")


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.stem)
def test_upstream(path):
    compare(path)
