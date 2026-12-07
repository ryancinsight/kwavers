"""Independent NIfTI sform fixtures; no additional imaging dependency."""

import struct

import numpy as np
import pykwavers as kw
import pytest


def write_nifti(path, data, ras_affine):
    data = np.asarray(data, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", header, 70, 16, 32)
    spacing = np.linalg.norm(ras_affine[:3, :3], axis=0)
    struct.pack_into("<8f", header, 76, 1.0, *spacing, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    header[123] = 2  # mm
    struct.pack_into("<2h", header, 252, 0, 1)
    struct.pack_into("<12f", header, 280, *ras_affine[:3].ravel())
    header[344:348] = b"n+1\0"
    path.write_bytes(header + data.tobytes(order="F"))


def test_axis_permutation_and_flip_preserve_anatomical_volume(tmp_path):
    data = np.arange(24).reshape(4, 3, 2)
    affine = np.diag([1.0, -2.0, -3.0, 1.0])
    affine[:3, 3] = [11.0, 12.0, 13.0]
    axial = tmp_path / "axial.nii"
    write_nifti(axial, data, affine)
    permuted = data.transpose(2, 0, 1)[::-1]
    other = affine.copy()
    other[:3, :3] = affine[:3, [2, 0, 1]]
    other[:3, 0] *= -1
    other[:3, 3] += affine[:3, 2] * (data.shape[2] - 1)
    sagittal = tmp_path / "sagittal.nii"
    write_nifti(sagittal, permuted, other)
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
    shifted[0, 3] = 1.0
    write_nifti(seg, np.ones_like(data), shifted)
    with pytest.raises(ValueError, match="geometry differs"):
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
