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

k-Wave.jl examples are every ``KWave.jl/examples/*.jl`` file on
``JClingo/k-wave-julia`` commit ``dc5649fb768b18d10c2705fbbd491cfc70437825``.
A Julia file that the upstream comment ties to a MATLAB example is that
row's Julia column. A file with no MATLAB original is its own row.
Legacy k-wave-python copies of the same example are aliases, not extra rows.
"""

from __future__ import annotations

from kwave_examples.record import (
    EXCLUDED_HELPERS,
    ExampleRecord,
    JULIA_NOT_IN_CI,
    KWAVE_JULIA_TREE,
    KWAVE_PYTHON_TREE,
    MATLAB_TREE,
)
from kwave_examples.records_devices import _AT, _PR, _US
from kwave_examples.records_physics import _CPP, _DIFF, _EWP, _EXTRAS, _NA
from kwave_examples.records_propagation import _IVP, _SD, _TVSP

__all__ = [
    "BY_ID",
    "CATALOG",
    "EXCLUDED_HELPERS",
    "FROZEN_JULIA",
    "FROZEN_KWAVE_PYTHON",
    "FROZEN_MATLAB",
    "FROZEN_PYTHON_ALIASES",
    "JULIA_NOT_IN_CI",
    "KWAVE_JULIA_TREE",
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


def _paths(aliases: bool) -> tuple[str, ...]:
    if aliases:
        files = tuple(path for record in CATALOG for path in record.python_aliases)
    else:
        files = tuple(path for record in CATALOG for path in record.kwave_python)
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate k-wave-python path in the catalog")
    return files


def _frozen_julia() -> tuple[str, ...]:
    files = tuple(record.kwave_jl for record in CATALOG if record.kwave_jl is not None)
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate k-Wave.jl path in the catalog")
    return files


FROZEN_MATLAB: tuple[str, ...] = _frozen_matlab()
FROZEN_PYTHON_CANONICAL: tuple[str, ...] = _paths(False)
FROZEN_PYTHON_ALIASES: tuple[str, ...] = _paths(True)
FROZEN_KWAVE_PYTHON: tuple[str, ...] = FROZEN_PYTHON_CANONICAL + FROZEN_PYTHON_ALIASES
FROZEN_JULIA: tuple[str, ...] = _frozen_julia()
if set(FROZEN_PYTHON_CANONICAL) & set(FROZEN_PYTHON_ALIASES):
    raise RuntimeError("a k-wave-python path is both canonical and an alias")
