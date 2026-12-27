"""Coordinate and storage checks independent of either solver."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kwave_examples.upstream import _sensor  # noqa: E402


@pytest.mark.parametrize("shape", [(11,), (5, 7), (5, 7, 3)])
def test_physical_sensor_order(shape):
    sizes = np.array(shape)
    grid = SimpleNamespace(N=sizes, spacing=np.arange(1, len(shape) + 1) * 0.3)
    image = np.arange(np.prod(shape)).reshape(shape)
    sparse = image % 3 != 0
    mask, gather = _sensor(grid, sparse, True)
    np.testing.assert_array_equal(gather(image.T[mask.T][:, None])[:, 0], image[sparse])
    points = np.array([sizes / 3, sizes - 1, sizes / 3, sizes * 0])
    mask, gather = _sensor(grid, ((points - sizes // 2) * grid.spacing).T, True)
    strides = np.array(image.strides) / image.itemsize
    np.testing.assert_allclose(gather(image.T[mask.T][:, None])[:, 0], points @ strides, atol=1e-13)
    assert mask.sum() <= 3 * 2 ** len(shape)


def test_final_field_uses_constant_recorder_rows():
    grid = SimpleNamespace(N=np.array([64, 64, 64]))
    probe, gather = _sensor(grid, np.ones(grid.N), False)
    assert probe.sum() == 1 and gather is None


def test_blocked_comparison_checks_the_last_detector():
    from kwave_examples.upstream import _history_report

    reference = np.broadcast_to(np.sin(np.arange(1000)), (1001, 1000))
    native = reference.copy()
    blocks = []

    def gather(values, block):
        blocks.append(block.start)
        return values[block]

    assert _history_report(reference, native, gather).passed
    assert blocks == [0, 1000]
    native[-1] *= 0.5
    with pytest.raises(AssertionError, match="rows starting at 1000"):
        _history_report(reference, native, gather)
