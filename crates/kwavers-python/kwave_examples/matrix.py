"""Render the example inventory as a markdown table."""

from __future__ import annotations

from kwave_examples.inventory import (
    CATALOG,
    EXCLUDED_HELPERS,
    FROZEN_KWAVE_PYTHON,
    FROZEN_MATLAB,
    KWAVE_PYTHON_TREE,
    MATLAB_TREE,
    ExampleRecord,
)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _paths(record: ExampleRecord) -> str:
    if not record.kwave_python:
        return "—"
    return "<br>".join(f"`{path}`" for path in record.kwave_python)


def _row(record: ExampleRecord) -> str:
    matlab = f"`{record.matlab_file}`" if record.matlab_file else "—"
    julia = f"`{record.kwave_jl}`" if record.kwave_jl else "—"
    features = ", ".join(record.features)
    runner = f"`{record.runner}`" if record.runner else "missing"
    note = record.note if record.note else "—"
    return "| " + " | ".join(
        [
            f"`{record.example_id}`",
            _cell(record.title),
            record.category,
            matlab,
            _paths(record),
            julia,
            _cell(features),
            runner,
            record.status,
            record.tier,
            _cell(note),
        ]
    ) + " |"


def render_matrix() -> str:
    """Return the checked-in matrix. The catalog test compares this text to the file."""
    header = (
        "# k-Wave example parity matrix",
        "",
        "Every official MATLAB example and every k-wave-python example is one row.",
        "A row is `pass` or `fail` only when a fresh comparison ran: k-wave-python's",
        "NumPy `kspaceFirstOrder` and the current pykwavers PSTD, scored in this",
        "process. `gap` means kwavers does not have the feature the example exists",
        "to exercise. `not_covered` is not a pass.",
        "",
        "The default PSTD gate is relative L2 < 0.01, relative L∞ < 0.05, and an RMS",
        "ratio inside [0.99, 1.01]. A one-sample delay fails because the best integer",
        "lag must be 0. That is the documented comparison criterion. A measured row",
        "can carry a tighter bound, stated in its note: the homogeneous cases below",
        "reproduced k-wave-python to about 1e-14 and are held to 1e-8. That",
        "agreement is two float64 k-space updates: `Simulation.run` is the Rust",
        "extension, initial pressure is copied into it, and setting pykwavers",
        "`pml_alpha` to 0 moves only that side (L2 1.22) while k-wave-python is",
        "still called once. FDTD dispersion is not given this bound, and this",
        "suite does not use the loose solver profiles.",
        "",
        f"MATLAB filenames: `ucl-bug/k-wave` `{MATLAB_TREE}`.",
        f"k-wave-python paths: `waltsims/k-wave-python` `{KWAVE_PYTHON_TREE}`"
        f" ({len(FROZEN_KWAVE_PYTHON)} example files).",
        f"MATLAB example files: {len(FROZEN_MATLAB)}.",
        "",
        "Excluded, because it is a helper imported by the B-mode script and not an example:",
        "",
    )
    excluded = "\n".join(f"- `{path}`" for path in EXCLUDED_HELPERS)
    counts = {status: sum(record.status == status for record in CATALOG) for status in ("pass", "fail", "gap", "not_covered")}
    summary = (
        "",
        "## Counts",
        "",
        f"- pass: {counts['pass']}",
        f"- fail: {counts['fail']}",
        f"- gap: {counts['gap']}",
        f"- not covered: {counts['not_covered']}",
        f"- rows: {len(CATALOG)}",
        "",
        "Regenerate a comparison with `scripts/run_kwave_example_parity.py`.",
        "The script runs both solvers. It does not read a stored pressure file.",
        "",
        "## Matrix",
        "",
        "| id | title | category | MATLAB | k-wave-python | k-Wave.jl | features | kwavers runner | status | tier | note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    )
    rows = "\n".join(_row(record) for record in CATALOG)
    return "\n".join((*header, excluded, *summary, rows, ""))
