"""Opt-in qualification against neurolabusc/dcm_qa_ct (external fixture checkout)."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import pykwavers as kw

ROOT = os.getenv("KWAVERS_DCM_QA_CT")
pytestmark = pytest.mark.skipif(not ROOT, reason="set KWAVERS_DCM_QA_CT to the external fixture checkout")
SERIES = [
    "GE", "Philips/S21610/S2010", "Philips/S21610/S3010",
    *("Synthetic/" + name for name in (
        "tilt_classic_nospacing_0", "tilt_classic_nospacing_20",
        "tilt_classic_nospacing_m20", "tilt_classic_descending_20",
        "tilt_classic_ffs_20", "tilt_classic_ffsdescending_20",
        "tilt_classic_permuted_20", "unequal_classic_0", "unequal_classic_descending_0",
    )),
]


@pytest.mark.parametrize("series", SERIES)
def test_rectified_hu_at_world_positions(series):
    # Independent read and projection. Check the decoded HU at physical points
    # in the acquired FOV, including between unequally spaced planes.
    import pydicom

    folder = Path(ROOT) / "In" / series
    slices = [pydicom.dcmread(p) for p in folder.iterdir() if p.is_file()]
    x, y = np.asarray(slices[0].ImageOrientationPatient, float).reshape(2, 3)
    n = np.cross(x, y)
    n /= np.linalg.norm(n)
    slices.sort(key=lambda d: np.dot(n, d.ImagePositionPatient))
    pos = np.array([d.ImagePositionPatient for d in slices])
    depths = pos @ n
    gaps = np.diff(depths)
    dy, dx = slices[0].PixelSpacing
    pixels = np.stack([d.pixel_array.astype(float) * float(d.get("RescaleSlope", 1))
                       + float(d.get("RescaleIntercept", 0)) for d in slices])
    out = kw.load_transcranial_ct(str(folder))
    affine = np.asarray(out["voxel_to_lps_mm"])
    image = np.asarray(out["ct_hu"])
    np.testing.assert_allclose(out["slice_spacing_range_mm"], [min(gaps), max(gaps)], atol=1e-5)
    assert out["acquired_plane_count"] == len(slices)
    expected_angles = np.rad2deg(np.arctan2([x @ (pos[-1]-pos[0]), y @ (pos[-1]-pos[0])], depths[-1]-depths[0]))
    np.testing.assert_allclose(out["stack_shear_deg_xy"], expected_angles, atol=1e-5)
    np.testing.assert_allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-12)
    np.testing.assert_array_equal(np.sign(affine.diagonal()[:3]), [-1, 1, -1])

    rows, cols = pixels.shape[1:]
    # Check the physical cell edges at every acquired plane plus the two end
    # caps. The GE acquisition has different first and last slice intervals.
    edges = np.vstack([pos, pos[0] - (pos[1] - pos[0]) / 2, pos[-1] + (pos[-1] - pos[-2]) / 2])
    corners = np.array([edges + col * dx * x + row * dy * y
                        for col in (-0.5, cols - 0.5) for row in (-0.5, rows - 0.5)])
    output_index = (corners - affine[:3, 3]) / np.diag(affine[:3, :3])
    assert (output_index >= -0.5 - 1e-5).all()
    assert (output_index <= np.asarray(image.shape) - 0.5 + 1e-5).all()

    # Compare every node on tiny synthetic grids; use a reproducible sample on scans.
    if image.size < 2048:
        ijk = np.indices(image.shape).reshape(3, -1).T
    else:
        ijk = np.random.default_rng(1730).integers(0, image.shape, size=(4096, 3))
    world = ijk @ affine[:3, :3].T + affine[:3, 3]
    z = world @ n
    hi = np.searchsorted(depths, z).clip(1, len(slices) - 1)
    lo = hi - 1
    t = (z - depths[lo]) / (depths[hi] - depths[lo])
    offset = world - (pos[lo] + t[:, None] * (pos[hi] - pos[lo]))
    # DS direction cosines are rounded. Solve for pixel indices in the
    # actual encoded basis; a transpose assumes an exactly unit basis.
    col, row = np.linalg.lstsq(np.column_stack((x * dx, y * dy)), offset.T, rcond=None)[0]
    inside = ((t >= -1e-8) & (t <= 1+1e-8) & (col >= -1e-7) & (col <= cols-1+1e-7)
              & (row >= -1e-7) & (row <= rows-1+1e-7))
    assert inside.sum() >= 3
    col, row = col[inside].clip(0,cols-1), row[inside].clip(0,rows-1)
    c, r = col.astype(int), row.astype(int)
    c1, r1 = np.minimum(cols-1,c+1), np.minimum(rows-1,r+1)
    u, v = col-c, row-r
    def bilinear(frame):
        return ((1-v)*((1-u)*pixels[frame,r,c]+u*pixels[frame,r,c1])
                + v*((1-u)*pixels[frame,r1,c]+u*pixels[frame,r1,c1]))
    expected = (1-t[inside])*bilinear(lo[inside]) + t[inside]*bilinear(hi[inside])
    np.testing.assert_allclose(image[tuple(ijk[inside].T)], expected, rtol=0, atol=0.05)
    if series.startswith("Synthetic/tilt_classic"):
        # dcm2niix raw sform maps each NIfTI plane corner to an original pixel
        # centre (including row flips and reversed source order).
        import struct
        raw = next(p for p in (Path(ROOT) / "Ref").glob(folder.name + "_[0-9]*.nii") if "_Tilt_" not in p.name)
        header = raw.read_bytes()[:348]
        ras = np.array(struct.unpack_from("<12f", header, 280)).reshape(3, 4)
        lps = np.diag([-1., -1., 1.]) @ ras
        corners = np.array([pos, pos + (cols-1)*dx*x, pos + (rows-1)*dy*y,
                            pos + (cols-1)*dx*x + (rows-1)*dy*y])
        for k in range(len(slices)):
            world0 = lps @ [0., 0., k, 1.]
            assert np.linalg.norm(corners-world0, axis=2).min() < 0.001
    if series == "GE":
        ref = json.loads((Path(ROOT) / "Ref" / "_2.json").read_text())
        # dcm2niix sidecar distances follow the bed trajectory.
        np.testing.assert_allclose(np.linalg.norm(pos - pos[0], axis=1), ref["SlicePositions"], atol=0.001)
        assert out["stack_shear_magnitude_deg"] == pytest.approx(18.5, abs=0.001)


def test_repeated_spatial_positions_require_separate_volumes():
    with pytest.raises(ValueError):
        kw.load_transcranial_ct(str(Path(ROOT) / "In/Synthetic/overlay_4d"))


@pytest.mark.parametrize("header_state", ["missing", "incorrect"])
def test_measured_landmarks_recover_aliza_ge_geometry(tmp_path, header_state):
    import pydicom

    source = Path(ROOT) / "In/GE"
    original = tmp_path / "original"
    altered = tmp_path / "altered"
    original.mkdir()
    altered.mkdir()
    landmarks = {}
    for i, path in enumerate(sorted(p for p in source.iterdir() if p.is_file())[:6]):
        dcm = pydicom.dcmread(path)
        x, y = np.asarray(dcm.ImageOrientationPatient, float).reshape(2, 3)
        origin = np.asarray(dcm.ImagePositionPatient, float)
        dy, dx = dcm.PixelSpacing
        landmarks[dcm.SOPInstanceUID] = [
            origin.tolist(),
            (origin + x * dx * (dcm.Columns - 1)).tolist(),
            (origin + y * dy * (dcm.Rows - 1)).tolist(),
        ]
        name = f"{i}.dcm"
        shutil.copyfile(path, original / name)
        if header_state == "missing":
            del dcm.ImagePositionPatient, dcm.ImageOrientationPatient, dcm.PixelSpacing
        else:
            # Consistent translation cannot be inferred from the pixels alone.
            dcm.ImagePositionPatient = [f"{value:.8f}" for value in origin + [20, 0, 0]]
        dcm.save_as(altered / name)

    expected = kw.load_transcranial_ct(str(original))
    if header_state == "missing":
        with pytest.raises(ValueError, match="supply independent landmarks"):
            kw.load_transcranial_ct(str(altered))
    else:
        translated = kw.load_transcranial_ct(str(altered))
        delta = np.asarray(translated["voxel_to_lps_mm"]) - expected["voxel_to_lps_mm"]
        np.testing.assert_allclose(delta[:3, 3], [20, 0, 0], atol=1e-8)
    recovered = kw.load_transcranial_ct(str(altered), plane_landmarks_lps_mm=landmarks)
    assert recovered["used_plane_landmarks"]
    np.testing.assert_allclose(recovered["voxel_to_lps_mm"], expected["voxel_to_lps_mm"], atol=1e-8)
    np.testing.assert_allclose(recovered["ct_hu"], expected["ct_hu"], rtol=0, atol=1e-7)
