//! NIfTI file boundary for geometry-sensitive image resampling.
use super::{native_image_to_volume, RitkVolume};
use coeus_core::SequentialBackend;
use kwavers_core::error::{KwaversError, KwaversResult};
use ritk_nifti::{NiftiDocument, NiftiDocumentHeader};
use std::path::Path;
const SPATIAL_UNIT_MASK: i32 = 0x07;

/// Read a NIfTI volume ordered XYZ with its full voxel-to-LPS transform in millimetres.
/// # Errors
/// Requires declared spatial units and an active, consistent anatomical transform.
pub fn read_spatial_nifti(path: &Path) -> KwaversResult<RitkVolume> {
    read_calibrated_nifti(path, None)
}

/// Read a NIfTI with an optional independently calibrated XYZ voxel-centre to
/// LPS millimetre transform. The caller owns the external spatial reference.
/// # Errors
/// Rejects unreadable image data or a non-finite, singular or non-affine calibration.
pub fn read_calibrated_nifti(
    path: &Path,
    measured: Option<[[f64; 4]; 4]>,
) -> KwaversResult<RitkVolume> {
    let load_error = |err: &dyn std::fmt::Display| {
        KwaversError::InternalError(format!(
            "RITK NIfTI load failed for '{}': {err}",
            path.display()
        ))
    };
    let document = NiftiDocument::read(path).map_err(|err| load_error(&err))?;
    let mm_per_unit = if let Some(affine) = measured {
        let linear = ritk_spatial::Direction::<3>::from_row_major(std::array::from_fn(|i| {
            affine[i / 3][i % 3]
        }));
        if affine[3] != [0., 0., 0., 1.]
            || !affine.iter().flatten().all(|v| v.is_finite())
            || linear.try_inverse().is_none()
        {
            return Err(KwaversError::InvalidInput(
                "invalid independently measured voxel-to-LPS affine".into(),
            ));
        }
        1.0
    } else {
        spatial_scale_to_mm(document.header(), path)?
    };
    // Decode the same bytes whose header was checked, inflating gzip only once.
    let image =
        ritk_io::read_nifti_from_bytes_native(document.uncompressed_bytes(), &SequentialBackend)
            .map_err(|err| load_error(&err))?;
    drop(document);
    let mut volume = native_image_to_volume(&image)?;

    if let Some(affine) = measured {
        volume.affine = affine;
        volume.voxel_spacing_mm = std::array::from_fn::<_, 3, _>(|a| {
            affine[0][a].hypot(affine[1][a]).hypot(affine[2][a])
        })
        .into();
        return Ok(volume);
    }
    // The native reader converts RAS to LPS but leaves the file's length unit.
    // Convert the linear part and translation together, leaving the homogeneous row intact.
    for row in &mut volume.affine[..3] {
        for value in row {
            *value *= mm_per_unit;
        }
    }
    let (dx, dy, dz) = volume.voxel_spacing_mm;
    volume.voxel_spacing_mm = (dx * mm_per_unit, dy * mm_per_unit, dz * mm_per_unit);
    Ok(volume)
}

fn spatial_scale_to_mm(header: &NiftiDocumentHeader, path: &Path) -> KwaversResult<f64> {
    if header.spatial_forms == ritk_nifti::SpatialFormRelation::HandednessConflict {
        return Err(KwaversError::InvalidInput(
            "NIfTI sform and qform disagree about anatomical handedness".into(),
        ));
    }
    if header.sform_code <= 0 && header.qform_code <= 0 {
        return Err(KwaversError::InvalidInput(format!(
            "NIfTI '{}' has no anatomical transform: an active sform or qform is required",
            path.display()
        )));
    }
    match header.xyzt_units & SPATIAL_UNIT_MASK {
        1 => Ok(1_000.0), // metres
        2 => Ok(1.0),     // millimetres
        3 => Ok(0.001),   // micrometres
        code => Err(KwaversError::InvalidInput(format!(
            "NIfTI '{}' has unspecified or unsupported spatial units (xyzt_units spatial code {code}); declare metres, millimetres, or micrometres",
            path.display()
        ))),
    }
}
