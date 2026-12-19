"""Mode-specific thermal-index bindings and removal of invalid scalar APIs."""

import pytest

import pykwavers as kw


def test_scanning_tib_and_tis_use_bounded_square_power():
    assert kw.thermal_index_soft_tissue(wstp_mw=70.0, f_mhz=3.0) == pytest.approx(1.0)
    assert kw.thermal_index_bone_scanning(
        bounded_square_power_mw=70.0, f_mhz=3.0
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        kw.thermal_index_bone_scanning(70.0, 0.0)


def test_non_scanning_selects_the_product_maximum_and_returns_depth():
    samples = [
        (1.49, 1000.0, 2000.0),
        (1.5, 4.0, 1600.0),
        (2.0, 2.0, 2500.0),
        (3.0, 44.0, 100.0),
    ]
    assert kw.thermal_index_bone_non_scanning(samples, 1.0) == pytest.approx(
        (4.0 / 4.4, 1.5)
    )
    assert kw.thermal_index_bone_non_scanning([(2.0, 100.0, 25.0)], 1.0) == pytest.approx(
        (1.0, 2.0)
    )
    with pytest.raises(ValueError, match="break-point"):
        kw.thermal_index_bone_non_scanning([(1.0, 4.0, 1600.0)], 1.0)


def test_combined_tib_compares_sums_of_mode_contributions():
    assert kw.thermal_index_bone_combined(
        scanning_tib=[1.0, 0.5],
        non_scanning_tis_tib=[(0.5, 2.0), (3.0, 1.0)],
    ) == pytest.approx(5.0)
    assert kw.thermal_index_bone_combined([1.5], [(0.5, 2.0), (1.0, 1.0)]) == pytest.approx(
        4.5
    )


def test_invalid_scalar_bone_index_is_not_exported():
    from pykwavers import _pykwavers

    assert not hasattr(kw, "thermal_index_bone")
    assert not hasattr(_pykwavers, "thermal_index_bone")
    assert "thermal_index_bone" not in kw.__all__


def test_thermal_index_unit_boundary_reference_values():
    assert kw.thermal_index_soft_tissue(210.0, 1.0) == pytest.approx(1.0)
    assert kw.thermal_index_soft_tissue(0.21, 1.0) == pytest.approx(0.001)
    assert kw.thermal_index_bone_non_scanning([(2.0, 40.0, 250.0)], 1.0) == pytest.approx(
        (2.0, 2.0)
    )
    assert kw.thermal_index_bone_non_scanning([(2.0, 4.4, 2500.0)], 1.0) == pytest.approx(
        (1.0, 2.0)
    )
    assert kw.thermal_index_cranial(80.0, 2.0) == pytest.approx(1.0)
    for function, args in [
        (kw.thermal_index_soft_tissue, (-1.0, 1.0)),
        (kw.thermal_index_soft_tissue, (210.0, 0.0)),
        (kw.thermal_index_cranial, (80.0, 0.0)),
        (kw.thermal_index_cranial, (float("nan"), 2.0)),
    ]:
        with pytest.raises(ValueError):
            function(*args)
