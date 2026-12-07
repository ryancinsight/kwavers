"""Installed-wheel regression for the shared Rust subspot raster."""

import numpy as np
import pykwavers as kw


def test_hollow_mask_centroid_is_not_a_target():
    mask = np.zeros((5, 5, 3), dtype=bool)
    mask[1:4, 1:4, 1] = True
    mask[2, 2, 1] = False
    result = kw.gbm_subspot_raster_py(mask, (1e-3,) * 3, 1e-3)
    np.testing.assert_array_equal(result["indices"], np.argwhere(mask))
    assert result["covered_fraction"] == 1.0


def test_sparse_mask_fallback_and_filled_control():
    mask = np.zeros((5, 5, 3), dtype=bool)
    mask[1, 2, 1] = mask[2, 1, 1] = True
    result = kw.gbm_subspot_raster_py(mask, (1e-3,) * 3, 4e-3)
    np.testing.assert_array_equal(result["indices"], [[1, 2, 1]])
    assert mask[tuple(result["indices"][0])]
    mask[1:4, 1:4, 1] = True
    result = kw.gbm_subspot_raster_py(mask, (1e-3,) * 3, 4e-3)
    np.testing.assert_array_equal(result["indices"], [[1, 1, 1], [2, 2, 1]])
