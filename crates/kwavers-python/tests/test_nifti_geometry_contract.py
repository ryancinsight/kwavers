"""Independent NIfTI header fixtures with no imaging dependency."""

import gzip
import struct

import numpy as np
import pykwavers as kw
import pytest


def write_nifti(path, data, ras_affine, *, spatial_unit=2, sform_code=1, qform=False):
    data = np.asarray(data, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", header, 70, 16, 32)
    spacing = np.linalg.norm(ras_affine[:3, :3], axis=0)
    struct.pack_into("<8f", header, 76, 1.0, *spacing, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    header[123] = spatial_unit
    struct.pack_into("<2h", header, 252, int(qform), sform_code)
    if qform:
        # A 180-degree rotation around X gives RPI from RAS with qfac=+1.
        struct.pack_into("<6f", header, 256, 1.0, 0.0, 0.0, *ras_affine[:3, 3])
    struct.pack_into("<12f", header, 280, *ras_affine[:3].ravel())
    header[344:348] = b"n+1\0"
    payload = header + data.tobytes(order="F")
    path.write_bytes(gzip.compress(payload) if path.suffix == ".gz" else payload)


def sagittal_storage(data, affine):
    permuted = data.transpose(2, 0, 1)[::-1]
    other = affine.copy()
    other[:3, :3] = affine[:3, [2, 0, 1]]
    other[:3, 0] *= -1
    other[:3, 3] += affine[:3, 2] * (data.shape[2] - 1)
    return permuted, other


def test_axis_permutation_and_flip_preserve_anatomical_volume(tmp_path):
    data = np.arange(24).reshape(4, 3, 2)
    affine = np.diag([1.0, -2.0, -3.0, 1.0])
    affine[:3, 3] = [11.0, 12.0, 13.0]
    axial = tmp_path / "axial.nii"
    write_nifti(axial, data, affine)
    sagittal = tmp_path / "sagittal.nii"
    write_nifti(sagittal, *sagittal_storage(data, affine))
    a, spacing_a = kw.load_ct_nifti(str(axial))
    b, spacing_b = kw.load_ct_nifti(str(sagittal))
    np.testing.assert_array_equal(a, data)
    np.testing.assert_array_equal(b, data)
    assert spacing_a == spacing_b == (1.0, 2.0, 3.0)


def test_planner_rejects_shifted_segmentation_and_oblique_images(tmp_path):
    data = np.full((4, 3, 2), 40.0)
    affine = np.diag([1.0, -2.0, -3.0, 1.0])
    ct = tmp_path / "ct.nii"
    write_nifti(ct, data, affine)
    seg = tmp_path / "seg.nii"
    shifted = affine.copy()
    shifted[0, 3] = 6.0
    write_nifti(seg, np.ones_like(data), shifted)
    with pytest.raises(ValueError, match="geometry differs"):
        kw.run_transcranial_fus_planning_from_ritk_ct(str(ct), str(seg), element_count=1)
    write_nifti(seg, np.ones((4, 2, 2)), affine)
    with pytest.raises(ValueError, match="shapes differ"):
        kw.run_transcranial_fus_planning_from_ritk_ct(str(ct), str(seg), element_count=1)
    oblique = tmp_path / "oblique.nii"
    angle = 0.2
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    rotated = affine.copy()
    rotated[:3, :3] = rotation @ affine[:3, :3]
    write_nifti(oblique, data, rotated)
    with pytest.raises(ValueError, match="axis-aligned"):
        kw.load_ct_nifti(str(oblique))


@pytest.fixture
def planning_volume():
    marker = (1, 2, 1)
    ct = np.full((4, 3, 3), -1000.0)
    ct[marker] = 40.0
    mask = np.zeros_like(ct)
    mask[marker] = 1.0
    affine = np.diag([1.0, -2.0, -3.0, 1.0])
    affine[:3, 3] = [11.0, 12.0, 13.0]
    return ct, mask, affine, marker


@pytest.mark.parametrize("role", ["ct", "segmentation"])
def test_planner_rejects_missing_anatomical_transform(tmp_path, planning_volume, role):
    ct, mask, _, _ = planning_volume
    # The active CT sform agrees numerically with the fallback that an old
    # reader would invent from the segmentation's pixdim and zero origin.
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    ct_path = tmp_path / "ct.nii"
    seg_path = tmp_path / "seg.nii.gz"
    write_nifti(ct_path, ct, affine, sform_code=int(role != "ct"))
    write_nifti(seg_path, mask, affine, sform_code=0)
    seg_argument = None if role == "ct" else str(seg_path)
    with pytest.raises(ValueError, match="no anatomical transform"):
        kw.run_transcranial_fus_planning_from_ritk_ct(
            str(ct_path), seg_argument, element_count=1
        )


@pytest.mark.parametrize("unit, message", [(1, "geometry differs"), (0, "spatial units")])
def test_planner_rejects_identical_affines_with_mismatched_units(
    tmp_path, planning_volume, unit, message
):
    ct, mask, affine, _ = planning_volume
    ct_path = tmp_path / "ct.nii"
    seg_path = tmp_path / "seg.nii"
    write_nifti(ct_path, ct, affine)
    write_nifti(seg_path, mask, affine, spatial_unit=unit)
    with pytest.raises(ValueError, match=message):
        kw.run_transcranial_fus_planning_from_ritk_ct(
            str(ct_path), str(seg_path), element_count=1
        )


@pytest.mark.parametrize("unit, units_per_mm", [(2, 1.0), (1, 0.001), (3, 1000.0)])
def test_planner_accepts_equivalent_grids_and_places_superior_cap(
    tmp_path, planning_volume, unit, units_per_mm
):
    ct, mask, affine, marker = planning_volume
    ct_path = tmp_path / "ct.nii"
    seg_path = tmp_path / "seg.nii.gz"
    write_nifti(ct_path, *sagittal_storage(ct, affine))
    equivalent = affine.copy()
    equivalent[:3] *= units_per_mm
    # The temporal-unit bits (seconds) must not affect spatial interpretation.
    write_nifti(seg_path, mask, equivalent, spatial_unit=unit | 8)

    radius_m = 0.02
    plan = kw.run_transcranial_fus_planning_from_ritk_ct(
        str(ct_path), str(seg_path), element_count=1, radius_m=radius_m, samples_per_ray=8
    )
    assert plan["voxel_orientation"] == "RPI"
    assert tuple(plan["focus_index"]) == marker
    np.testing.assert_array_equal(plan["subspot_indices"], [marker])
    voxel_to_lps = np.asarray(plan["voxel_to_lps_mm"])
    focus_lps = (voxel_to_lps @ np.array([*marker, 1]))[:3]
    np.testing.assert_allclose(focus_lps, [-12.0, -8.0, 10.0], rtol=0, atol=1e-6)

    element_offset_m = plan["element_positions_m"][0]
    assert element_offset_m[2] < 0.0
    assert np.linalg.norm(element_offset_m) == pytest.approx(radius_m)
    # Map an RPI offset in metres into LPS using the returned grid directions.
    directions_lps = voxel_to_lps[:3, :3] / [1.0, 2.0, 3.0]
    element_lps = focus_lps + directions_lps @ element_offset_m * 1000.0
    assert element_lps[2] > focus_lps[2]


def test_qform_only_metres_are_loaded_as_millimetres(tmp_path, planning_volume):
    ct, _, affine, _ = planning_volume
    path = tmp_path / "qform.nii.gz"
    affine[:3] *= 0.001
    write_nifti(path, ct, affine, spatial_unit=1, sform_code=0, qform=True)
    voxels, spacing = kw.load_ct_nifti(str(path))
    np.testing.assert_array_equal(voxels, ct)
    np.testing.assert_allclose(spacing, [1.0, 2.0, 3.0], rtol=0, atol=1e-6)


@pytest.mark.parametrize("external_geometry", [False, True])
def test_transcranial_volume_reslices_sheared_sform_in_patient_space(tmp_path, external_geometry):
    # Stored XYZ axes are RPI with 0.5 mm of posterior drift per slice.
    affine = np.diag([1.0, -1.0, -2.0, 1.0])
    affine[1, 2] = -0.5
    i, j, k = np.indices((21, 17, 11))
    ct = 40.0 + i + 0.25 * (j + 0.5 * k) + 0.5 * (2 * k)
    path = tmp_path / "sheared.nii"
    if external_geometry:
        write_nifti(path, ct, np.eye(4), sform_code=0, spatial_unit=0)
        measured = (np.diag([-1., -1., 1., 1.]) @ affine).tolist()
    else:
        write_nifti(path, ct, affine)
        measured = None
    result = kw.run_transcranial_ust_volume_inversion_from_ritk_ct(
        str(path), grid_size=16, element_count=8, iterations=1,
        receiver_offsets=[2], frequencies_hz=[250_000.0], measured_voxel_to_lps_mm=measured,
    )
    assert result["used_measured_nifti_affine"] == external_geometry
    pitch_mm = 1000.0 * result["spacing_m"]
    rpi_to_lps = np.asarray(result["source_rpi_affine_lps_mm"])
    first = (rpi_to_lps @ [*result["source_origin_index"], 1])[:3]
    x, y, z = np.indices((16, 16, 16)) * pitch_mm
    x, y, z = x - first[0], y + first[1], z - first[2]
    # Test the acquired interior, away from air padding at either interpolation.
    interior = ((x > 2) & (x < 18) & (y - z / 4 > 2) & (y - z / 4 < 14)
                & (z > 2) & (z < 18))
    assert interior.sum() > 100
    np.testing.assert_allclose(
        np.asarray(result["ct_hu"])[interior],
        (40 + x + 0.25 * y + 0.5 * z)[interior], atol=1e-7, rtol=0,
    )
