"""Render the example inventory as a markdown table."""

from __future__ import annotations

from kwave_examples.inventory import (
    CATALOG,
    EXCLUDED_HELPERS,
    FROZEN_JULIA,
    FROZEN_KWAVE_PYTHON,
    FROZEN_MATLAB,
    FROZEN_PYTHON_ALIASES,
    JULIA_COVERAGE,
    KWAVE_JULIA_TREE,
    KWAVE_PYTHON_TREE,
    MATLAB_TREE,
    ExampleRecord,
)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _one(paths: tuple[str, ...]) -> str:
    if not paths:
        return "none"
    if len(paths) != 1:
        raise RuntimeError(f"a canonical port must be a single path, got {paths}")
    return f"`{paths[0]}`"


def _row(record: ExampleRecord) -> str:
    matlab = f"`{record.matlab_file}`" if record.matlab_file else "none"
    julia = f"`{record.kwave_jl}`" if record.kwave_jl else "none"
    features = ", ".join(record.features)
    runner = f"`{record.runner}`" if record.runner else "missing"
    hosted = []
    if record.kwave_python and "/" not in record.kwave_python[0]:
        hosted.append("Python pressure")
    if record.kwave_jl and "/vis_" not in record.kwave_jl:
        hosted.append("Julia run")
    note = record.note if record.note else "—"
    return "| " + " | ".join(
        [
            f"`{record.example_id}`",
            _cell(record.title),
            record.category,
            matlab,
            _one(record.kwave_python),
            julia,
            ", ".join(hosted) or "—",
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
        "One row is one example. The key is the MATLAB original. The k-wave-python",
        "and k-Wave.jl columns are ports of that example, or `none`. A port is not",
        "a second row. A k-wave-python file or a Julia file with no MATLAB original",
        "is its own row.",
        "",
        "The status column tracks the dedicated canonical runners. A gap names a",
        "missing capability. The hosted column separately tracks unmodified upstream",
        "programs. Python pressure covers the solver calls in 29 Python programs,",
        "including 53 solves. It does not certify every downstream plotting or",
        "reconstruction operation in those examples. Julia run means the original",
        "script executed and produced a finite, nonzero observation.",
        "",
        "See [hosted validation](kwave_hosted_validation.md) for the independent",
        "comparisons, legacy CPU suites, cache policy and numerical limits.",
        "",
        JULIA_COVERAGE,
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
        f"MATLAB filenames: `ucl-bug/k-wave` `{MATLAB_TREE}` ({len(FROZEN_MATLAB)} files).",
        f"k-wave-python: `waltsims/k-wave-python` `{KWAVE_PYTHON_TREE}`"
        f" ({len(FROZEN_KWAVE_PYTHON)} example files,"
        f" {len(FROZEN_PYTHON_ALIASES)} of them legacy copies).",
        f"k-Wave.jl: `JClingo/k-wave-julia` `{KWAVE_JULIA_TREE}`"
        f" ({len(FROZEN_JULIA)} example files).",
        "",
        "Legacy copies, each an alias of the row above and not a second example:",
        "",
    )
    excluded_helpers = "\n".join(f"- `{path}`" for path in EXCLUDED_HELPERS)
    aliases = "\n".join(f"- `{path}`" for path in FROZEN_PYTHON_ALIASES)
    matlab_rows = [record for record in CATALOG if record.matlab_file]
    python_ports = sum(1 for record in matlab_rows if record.kwave_python)
    julia_ports = sum(1 for record in matlab_rows if record.kwave_jl)
    both_ports = sum(1 for record in matlab_rows if record.kwave_python and record.kwave_jl)
    python_only = sum(1 for record in CATALOG if record.matlab_file is None and record.kwave_python)
    julia_only = sum(
        1 for record in CATALOG if record.matlab_file is None and record.kwave_jl and not record.kwave_python
    )
    counts = {
        status: sum(record.status == status for record in CATALOG)
        for status in ("pass", "fail", "gap", "not_covered")
    }
    summary = (
        "",
        "Excluded, because it is a helper imported by the B-mode script and not an example:",
        "",
        excluded_helpers,
        "",
        "## Counts",
        "",
        f"- unique examples: {len(CATALOG)}",
        f"- MATLAB originals: {len(matlab_rows)}",
        f"- with a k-wave-python port: {python_ports}",
        f"- with a k-Wave.jl port: {julia_ports}",
        f"- with both ports: {both_ports}",
        f"- k-wave-python only: {python_only}",
        f"- k-Wave.jl only: {julia_only}",
        f"- pass: {counts['pass']}",
        f"- fail: {counts['fail']}",
        f"- gap: {counts['gap']}",
        f"- not covered: {counts['not_covered']}",
        "",
        "Regenerate a comparison with `scripts/run_kwave_example_parity.py`.",
        "The script runs both solvers. It does not read a stored pressure file.",
        "",
        "## Matrix",
        "",
        "| id | title | category | MATLAB | k-wave-python | k-Wave.jl | hosted | features | kwavers runner | status | tier | note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    )
    rows = "\n".join(_row(record) for record in CATALOG)
    return "\n".join((*header, aliases, *summary, rows, ""))
