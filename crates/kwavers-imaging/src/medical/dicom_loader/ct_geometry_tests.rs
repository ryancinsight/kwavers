//! End-to-end Part 10 fixtures. HU is a linear function of LPS position, so
//! an incorrect shear sign, slice order, or pixel spacing changes the oracle.
use super::{load_head_ct_dicom, CtPlaneLandmarks};
use ritk_io::format::dicom::{write_dicom_object, DicomObjectModel, DicomObjectNode, DicomTag};
use std::path::Path;

fn series(dir: &Path, drift: i32, nominal: Option<&str>, plane_headers: bool) -> CtPlaneLandmarks {
    let mut measured = CtPlaneLandmarks::new();
    for k in 0..5_i32 {
        let uid = format!("2.25.98101.{k}");
        let y = drift * k;
        let z = 2 * k;
        measured.insert(
            uid.clone(),
            [
                [0., y as f64, z as f64],
                [8., y as f64, z as f64],
                [0., (y + 6) as f64, z as f64],
            ],
        );
        let mut obj = DicomObjectModel::new();
        let mut text =
            |g, e, vr, v: &str| obj.insert(DicomObjectNode::text(DicomTag::new(g, e), vr, v));
        text(8, 0x16, "UI", "1.2.840.10008.5.1.4.1.1.2");
        text(8, 0x18, "UI", &uid);
        text(8, 0x60, "CS", "CT");
        text(0x20, 0x0d, "UI", "2.25.98102");
        text(0x20, 0x0e, "UI", "2.25.98103");
        text(0x20, 0x13, "IS", &(5 - k).to_string());
        text(0x28, 4, "CS", "MONOCHROME2");
        if plane_headers {
            text(0x20, 0x32, "DS", &format!("0\\{y}\\{z}"));
            text(0x20, 0x37, "DS", "1\\0\\0\\0\\1\\0");
            text(0x28, 0x30, "DS", "1\\2");
        }
        if let Some(angle) = nominal {
            text(0x18, 0x1120, "DS", angle);
        }
        for (tag, v) in [
            (0x10, 7_u16),
            (0x11, 5),
            (2, 1),
            (0x100, 16),
            (0x101, 16),
            (0x102, 15),
            (0x103, 0),
        ] {
            obj.insert(DicomObjectNode::with_value(
                DicomTag::new(0x28, tag),
                "US",
                v,
            ));
        }
        let mut pixels = Vec::new();
        for row in 0..7 {
            for col in 0..5 {
                let hu = 100 + 2 * col + 2 * (y + row) + 3 * z;
                pixels.extend((hu as u16).to_le_bytes());
            }
        }
        obj.insert(DicomObjectNode::bytes(
            DicomTag::new(0x7fe0, 0x10),
            "OW",
            pixels,
        ));
        write_dicom_object(&obj, &dir.join(format!("{}.dcm", 5 - k))).unwrap();
    }
    measured
}

fn assert_world_samples(v: &crate::medical::RitkVolume, drift: i32) {
    let drift = drift as f64;
    let y_begin = -0.5 * drift;
    let y_end = 4.5 * drift;
    let expected_edges = [
        [-1., 9.],
        [y_begin.min(y_end) - 0.5, y_begin.max(y_end) + 6.5],
        [-1., 9.],
    ];
    for (axis, [low, high]) in expected_edges.into_iter().enumerate() {
        let pitch = v.affine[axis][axis];
        let first = v.affine[axis][3] - 0.5 * pitch;
        let last = first + v.voxels.shape()[axis] as f64 * pitch;
        assert!(first.min(last) <= low + 1e-9);
        assert!(first.max(last) >= high - 1e-9);
    }

    let mut acquired = 0;
    let mut edge = 0;
    let mut padded = 0;
    for ([i, j, k], value) in v.voxels.indexed_iter() {
        let x = v.affine[0][3] + i as f64 * v.affine[0][0];
        let y = v.affine[1][3] + j as f64 * v.affine[1][1];
        let z = v.affine[2][3] + k as f64 * v.affine[2][2];
        let row = y - z * drift / 2.;
        if (-1.0..=9.0).contains(&x) && (-1.0..=9.0).contains(&z) && (-0.5..=6.5).contains(&row) {
            let sample_z = z.clamp(0.0, 8.0);
            let sample_y = row.clamp(0.0, 6.0) + sample_z * drift / 2.0;
            assert!(
                (value - (100. + x.clamp(0.0, 8.0) + 2. * sample_y + 3. * sample_z)).abs() < 1e-8
            );
            acquired += 1;
            edge += usize::from(!(0.0..=6.0).contains(&row) || !(0.0..=8.0).contains(&z));
        } else {
            assert_eq!(*value, -1000.0);
            padded += 1;
        }
    }
    assert!(acquired >= 100);
    if drift != 0.0 {
        assert!(edge > 0);
        assert!(padded > 0);
    }
}

#[test]
fn measures_both_shear_signs_without_trusting_nominal_angle() {
    for (drift, nominal, mismatch) in [
        (1, None, None),
        (-1, Some("0"), Some(true)),
        (0, Some("15"), Some(true)),
        (1, Some("26.565"), Some(false)),
    ] {
        let dir = tempfile::tempdir().unwrap();
        series(dir.path(), drift, nominal, true);
        let (volume, tilt) = load_head_ct_dicom(dir.path(), None).unwrap();
        assert_eq!(tilt.nominal_disagrees, mismatch);
        assert_eq!(tilt.plane_count, 5);
        assert!((tilt.shear_deg_xy[1] - (drift as f64 / 2.).atan().to_degrees()).abs() < 1e-10);
        assert_world_samples(&volume, drift);
    }
}

#[test]
fn independent_landmarks_recover_missing_geometry_and_reject_inconsistent_planes() {
    let dir = tempfile::tempdir().unwrap();
    let mut points = series(dir.path(), -1, Some("15"), false);
    assert!(load_head_ct_dicom(dir.path(), None).is_err());
    let (volume, tilt) = load_head_ct_dicom(dir.path(), Some(&points)).unwrap();
    assert!(tilt.used_landmarks);
    assert_world_samples(&volume, -1);
    for p in points.get_mut("2.25.98101.2").unwrap() {
        p[1] += 0.5;
    }
    assert!(load_head_ct_dicom(dir.path(), Some(&points)).is_err());
    points.remove("2.25.98101.2");
    assert!(load_head_ct_dicom(dir.path(), Some(&points)).is_err());
}
