//! Real NIfTI-1 scans and interval checks for CT admission.
use kwavers_imaging::medical::{CTImageLoader, MedicalImageLoader};
use tracing::info_span;
use tracing_subscriber::fmt::format::FmtSpan;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

// Little-endian float volume with a translated RAS sform and x-fastest data.
fn scan(pitch: f32, sample: f32) -> Vec<u8> {
    let mut bytes = vec![0; 352];
    bytes[..4].copy_from_slice(&348_i32.to_le_bytes());
    for (offset, value) in [
        (40, 3_i16),
        (42, 2),
        (44, 2),
        (46, 2),
        (70, 16),
        (72, 32),
        (254, 1),
    ] {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    for (offset, value) in [
        (76, 1.),
        (80, pitch),
        (84, 2. * pitch),
        (88, 4. * pitch),
        (108, 352.),
        (112, 1.),
        (280, -pitch),
        (292, -8. * pitch),
        (300, -2. * pitch),
        (320, 4. * pitch),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[123] = 2; // millimetres
    bytes[344..348].copy_from_slice(b"n+1\0");
    for hu in [-1000., -20., 10., sample, 512., 800., 900., 1100.] {
        bytes.extend(hu.to_le_bytes());
    }
    bytes
}

#[test]
fn rejects_invalid_ct_without_replacing_previous_scan() {
    let _guard = trace();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("ct.nii");
    let path = file.to_str().unwrap();
    let mut loader = CTImageLoader::new();
    let valid = info_span!("arrange").in_scope(|| {
        std::fs::write(&file, scan(1., 50.)).unwrap();
        loader.load(path).unwrap()
    });
    assert_eq!(CTImageLoader::compute_hu_range(&valid), (-1000., 1100.));
    assert_eq!(valid[[1, 1, 0]], 50.);
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        (-2000_f32).next_down(),
        4000_f32.next_up(),
    ] {
        let result = info_span!("act", bad).in_scope(|| {
            std::fs::write(&file, scan(2., bad)).unwrap();
            loader.load(path)
        });
        info_span!("assert", bad).in_scope(|| {
            assert!(result.is_err(), "{bad} admitted");
            assert_eq!(loader.data().unwrap(), &valid);
            assert_eq!(loader.metadata().affine[0][3], 8.);
            assert_eq!(loader.metadata().voxel_spacing_mm, (1., 2., 4.));
            assert_eq!(loader.ct_metadata().unwrap().hu_range, (-1000., 1100.));
        });
    }
}

#[test]
fn accepts_exactly_ordered_intervals_inside_the_hu_limits() {
    let _guard = trace();
    let endpoints = info_span!("arrange").in_scope(|| {
        let low = -2000.0_f64;
        let high = 4000.0_f64;
        [
            f64::NEG_INFINITY,
            low.next_down(),
            low,
            low.next_up(),
            -0.,
            0.,
            high.next_down(),
            high,
            high.next_up(),
            f64::INFINITY,
            f64::NAN,
        ]
    });
    for lo in endpoints {
        for hi in endpoints {
            let result =
                info_span!("act", lo, hi).in_scope(|| CTImageLoader::validate_hu_range(lo, hi));
            info_span!("assert", lo, hi).in_scope(|| {
                let allowed = (-2000.0..=4000.0).contains(&lo) && (lo..=4000.0).contains(&hi);
                assert_eq!(result.is_ok(), allowed, "[{lo}, {hi}]");
            });
        }
    }
}

#[test]
fn range_preserves_invalid_samples_in_every_position() {
    let _guard = trace();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..3 {
            let input = info_span!("arrange", bad, i).in_scope(|| {
                let mut values = vec![10., -50., 1500.];
                values[i] = bad;
                leto::Array3::from_shape_vec([1, 3, 1], values).unwrap()
            });
            let (min, max) = info_span!("act").in_scope(|| CTImageLoader::compute_hu_range(&input));
            info_span!("assert").in_scope(|| {
                if bad.is_nan() {
                    assert!(min.is_nan() && max.is_nan());
                } else {
                    assert!(min == bad || max == bad);
                }
                assert!(
                    CTImageLoader::validate_hu_range(min, max).is_err(),
                    "{bad} at {i}"
                );
            });
        }
    }
}

#[test]
fn spatial_reader_reports_extrema_without_applying_ct_limits() {
    let _guard = trace();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("spatial.nii");
    for sample in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -2001., 4001.] {
        info_span!("arrange", sample).in_scope(|| {
            std::fs::write(&file, scan(1., sample)).unwrap();
        });
        let volume = info_span!("act", sample)
            .in_scope(|| kwavers_imaging::medical::read_spatial_nifti(&file).unwrap());
        info_span!("assert", sample).in_scope(|| {
            let voxel = volume.voxels[[1, 1, 0]];
            let (min, max) = volume.intensity_range;
            if sample.is_nan() {
                assert!(voxel.is_nan() && min.is_nan() && max.is_nan());
            } else {
                let expected = f64::from(sample);
                assert_eq!(voxel, expected);
                assert_eq!((min, max), (expected.min(-1000.), expected.max(1100.)));
            }
        });
    }
}
