"""One row of the k-Wave example inventory."""

from __future__ import annotations

from dataclasses import dataclass

MATLAB_TREE = "41c8d07b6f66d5533ed9255b180541fcb486f425"
KWAVE_PYTHON_TREE = "8a01d50d049a7c294d3084e0cff77e4acc1176f7"
# HEAD of JClingo/k-wave-julia main. KWave.jl requires Julia >= 1.12.
KWAVE_JULIA_TREE = "dc5649fb768b18d10c2705fbbd491cfc70437825"

JULIA_COVERAGE = (
    "CI runs six paired KWave.jl drivers on Julia 1.12.6. The full suite also "
    "executes 14 upstream programs and checks their numerical output. Three "
    "interactive visualization examples require separate front ends. The Julia "
    "drivers have their own criteria and do not establish MATLAB parity."
)

# Not an example. The B-mode script imports it.
EXCLUDED_HELPERS = ("legacy/us_bmode_linear_transducer/example_utils.py",)

DIRECTIVITY_GAP = (
    "pykwavers.Sensor now exposes directivity_angle, directivity_pattern "
    "('pressure'/'gradient'), and directivity_size (wired into the PSTD solver), "
    "but live k-Wave parity runners for these examples are not yet wired (#1577)."
)


@dataclass(frozen=True)
class ExampleRecord:
    example_id: str
    title: str
    category: str
    matlab_file: str | None
    kwave_python: tuple[str, ...]
    kwave_jl: str | None
    features: tuple[str, ...]
    status: str
    tier: str
    note: str
    runner: str | None = None
    python_aliases: tuple[str, ...] = ()
    # True only when the Julia script is the same discrete problem as the
    # MATLAB example. None of the pinned scripts are.
    julia_same_problem: bool = False

    def __post_init__(self) -> None:
        if self.status not in {"pass", "fail", "gap", "not_covered"}:
            raise ValueError(f"{self.example_id}: unknown status {self.status}")
        if self.tier not in {"fast", "scheduled", "none"}:
            raise ValueError(f"{self.example_id}: unknown tier {self.tier}")
        if self.status == "gap" and not self.note.strip():
            raise ValueError(f"{self.example_id}: a gap needs a reason")
        if self.status in {"pass", "fail"} and self.runner is None:
            raise ValueError(f"{self.example_id}: {self.status} requires a runner")
        if self.status == "gap" and self.runner is not None:
            raise ValueError(f"{self.example_id}: a gap cannot claim a runner")
        overlap = set(self.kwave_python) & set(self.python_aliases)
        if overlap:
            raise ValueError(f"{self.example_id}: alias repeats the canonical path {overlap}")
        if self.julia_same_problem and self.kwave_jl is None:
            raise ValueError(f"{self.example_id}: same-problem Julia port is missing")


def row(
    example_id: str,
    title: str,
    category: str,
    matlab_file: str | None,
    kwave_python: tuple[str, ...],
    features: tuple[str, ...],
    status: str,
    tier: str,
    note: str,
    *,
    kwave_jl: str | None = None,
    runner: str | None = None,
    python_aliases: tuple[str, ...] = (),
    julia_same_problem: bool = False,
) -> ExampleRecord:
    return ExampleRecord(
        example_id=example_id,
        title=title,
        category=category,
        matlab_file=matlab_file,
        kwave_python=kwave_python,
        kwave_jl=kwave_jl,
        features=features,
        status=status,
        tier=tier,
        note=note,
        runner=runner,
        python_aliases=python_aliases,
        julia_same_problem=julia_same_problem,
    )
