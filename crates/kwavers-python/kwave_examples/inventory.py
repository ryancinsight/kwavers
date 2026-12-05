"""Inventory of the official k-Wave example sets.

MATLAB filenames are the ``k-Wave/examples/example_*.m`` files added in
``ucl-bug/k-wave`` commit ``41c8d07b6f66d5533ed9255b180541fcb486f425``.
That set matches the example index published at k-wave.org.

k-wave-python paths are relative to ``examples/`` on master commit
``8a01d50d049a7c294d3084e0cff77e4acc1176f7``. A notebook is listed only when
the directory has no sibling ``.py`` (the legacy PML notebook). Notebooks
that mirror a ``.py`` are the same example and are not a second row.
``legacy/us_bmode_linear_transducer/example_utils.py`` is a helper imported
by the B-mode script, not an example.

k-Wave.jl equivalents are the five named by
``crates/kwavers-python/examples/README_jl_parity.md``. ``JClingo/k-wave-julia``
was not readable from this environment, so this is not a claim that those
five are the whole Julia example tree.
"""

from __future__ import annotations

from kwave_examples.record import EXCLUDED_HELPERS, ExampleRecord, KWAVE_PYTHON_TREE, MATLAB_TREE
from kwave_examples.records_devices import _AT, _PR, _US
from kwave_examples.records_physics import _CPP, _DIFF, _EWP, _EXTRAS, _NA
from kwave_examples.records_propagation import _IVP, _SD, _TVSP

__all__ = [
    "BY_ID",
    "CATALOG",
    "EXCLUDED_HELPERS",
    "FROZEN_KWAVE_PYTHON",
    "FROZEN_MATLAB",
    "KWAVE_PYTHON_TREE",
    "MATLAB_TREE",
    "ExampleRecord",
]

CATALOG: tuple[ExampleRecord, ...] = (
    _IVP + _TVSP + _SD + _PR + _AT + _US + _NA + _CPP + _EWP + _DIFF + _EXTRAS
)

BY_ID: dict[str, ExampleRecord] = {record.example_id: record for record in CATALOG}
if len(BY_ID) != len(CATALOG):
    raise RuntimeError("duplicate example_id in the catalog")


def _frozen_matlab() -> tuple[str, ...]:
    files = tuple(record.matlab_file for record in CATALOG if record.matlab_file is not None)
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate MATLAB filename in the catalog")
    return files


def _frozen_python() -> tuple[str, ...]:
    files = tuple(path for record in CATALOG for path in record.kwave_python)
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate k-wave-python path in the catalog")
    return files


FROZEN_MATLAB: tuple[str, ...] = _frozen_matlab()
FROZEN_KWAVE_PYTHON: tuple[str, ...] = _frozen_python()
