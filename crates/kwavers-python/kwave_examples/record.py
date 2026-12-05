"""One row of the k-Wave example inventory."""

from __future__ import annotations

from dataclasses import dataclass

MATLAB_TREE = "41c8d07b6f66d5533ed9255b180541fcb486f425"
KWAVE_PYTHON_TREE = "8a01d50d049a7c294d3084e0cff77e4acc1176f7"

# Not an example. The B-mode script imports it.
EXCLUDED_HELPERS = ("legacy/us_bmode_linear_transducer/example_utils.py",)

DIRECTIVITY_GAP = (
    "Requires sensor.directivity_angle, the frequency-dependent directional "
    "response of a finite element. pykwavers.Sensor records omnidirectional "
    "nodal pressure and has no directivity angle or size."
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
    )
