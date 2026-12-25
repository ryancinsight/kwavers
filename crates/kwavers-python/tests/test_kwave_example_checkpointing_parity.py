"""Regression test for the vendored checkpointing example."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from parity_test_utils import assert_decodable_nonblank_png, load_example_module


run_slow = os.getenv("KWAVERS_RUN_SLOW", "0") == "1"
slow_reason = "Set KWAVERS_RUN_SLOW=1 to run slow checkpointing tests"


def _load_module():
    return load_example_module("checkpointing_compare.py")


@pytest.mark.skipif(not run_slow, reason=slow_reason)
@pytest.mark.timeout(180)
class TestCheckpointingParity:
    """Exact parity coverage for PSTD checkpoint save/resume."""

    def test_checkpointing_run_comparison(self):
        module = _load_module()
        result = module.run_comparison()
        report_lines = module.build_report_lines(result)

        assert result["status"] == "PASS"
        assert all(result["contract_checks"].values())
        assert report_lines[0] == "checkpoint_status: PASS"
        assert any(
            line.startswith(
                "max_absolute_error: "
                f"{module.CHECKPOINT_CONTRACT['max_absolute_error']:.6e}"
            )
            for line in report_lines
        )
        assert any(
            line == f"bit_exact: {module.CHECKPOINT_CONTRACT['bit_exact']}"
            for line in report_lines
        )
        assert Path(result["metrics_path"]).exists()
        assert Path(result["plot_path"]).exists()
        assert_decodable_nonblank_png(Path(result["plot_path"]))


if __name__ == "__main__":
    pytest.main(["-v", __file__])
