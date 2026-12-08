//! Shared RITK NIfTI boundary for axis-aligned planning and inversion.
//!
//! NIfTI world coordinates are converted to LPS millimetres. Canonical
//! simulation indices increase toward right, posterior, inferior (RPI).
//! The transcranial cap lies on the superior (negative-z) side of the focus.
//! Signed permutations/flips are lossless. Oblique/sheared acquisitions
//! require explicit registration/resampling; this boundary refuses them.

use coeus_core::SequentialBackend;
use kwavers_imaging::medical::{native_image_to_volume, RitkVolume};
use leto::Array3;
use numpy::{PyArray3, ToPyArray};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use ritk_nifti::{NiftiDocument, NiftiDocumentHeader};
use std::path::Path;

// Tolerance for floating-point direction cosines, not a resampling rule.
const AXIS_TOLERANCE: f64 = 1e-6;
// Maximum accepted difference in corresponding voxel world coordinates (mm).
const GRID_TOLERANCE_MM: f64 = 1e-3;
// The low three bits encode space independently of the temporal unit.
const SPATIAL_UNIT_MASK: i32 = 0x07;

/// Load a NIfTI volume through RITK, in canonical RPI anatomical axis order.
///
/// Returns (volume, spacing_mm), with array axes increasing toward right,
/// posterior and inferior. Axis-aligned permutations/flips are lossless;
/// oblique/sheared images raise ValueError and must be resampled first.
/// Requires an active sform or qform and declared spatial units (m, mm, or µm).
/// The RITK document reader limits decoded NIfTI input to 1 GiB.
/// The tuple is a local-grid interface, not an absolute patient transform.
/// The file-based FUS planner also returns its voxel-to-LPS affine.
#[pyfunction]
#[pyo3(signature = (path,))]
pub fn load_ct_nifti(py: Python<'_>, path: &str) -> PyResult<(Py<PyArray3<f64>>, (f64, f64, f64))> {
    let (volume, spacing) = load_ritk_nifti(Path::new(path))?;
    Ok((
        crate::array_utils::owned::into_ndarray(volume)
            .to_pyarray(py)
            .unbind(),
        (spacing[0], spacing[1], spacing[2]),
    ))
}

pub fn load_ritk_nifti(path: &Path) -> PyResult<(Array3<f64>, [f64; 3])> {
    let volume = load_canonical_nifti(path)?;
    let (dx, dy, dz) = volume.voxel_spacing_mm;
    Ok((volume.voxels, [dx, dy, dz]))
}

pub(super) fn load_canonical_nifti(path: &Path) -> PyResult<RitkVolume> {
    let load_error = |err: &dyn std::fmt::Display| {
        PyRuntimeError::new_err(format!(
            "RITK NIfTI load failed for '{}': {err}",
            path.display()
        ))
    };
    let document = NiftiDocument::read(path).map_err(|err| load_error(&err))?;
    let mm_per_unit = spatial_scale_to_mm(document.header(), path)?;
    // Decode the same bytes whose header was checked, inflating gzip only once.
    let image =
        ritk_io::read_nifti_from_bytes_native(document.uncompressed_bytes(), &SequentialBackend)
            .map_err(|err| load_error(&err))?;
    drop(document);
    let mut volume =
        native_image_to_volume(&image).map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

    // The native reader converts RAS to LPS but leaves the file's length unit.
    // Convert the linear part and translation together, leaving the homogeneous row intact.
    for row in &mut volume.affine[..3] {
        for value in row {
            *value *= mm_per_unit;
        }
    }
    let (dx, dy, dz) = volume.voxel_spacing_mm;
    volume.voxel_spacing_mm = (dx * mm_per_unit, dy * mm_per_unit, dz * mm_per_unit);
    canonical_rpi(volume)
}

fn spatial_scale_to_mm(header: &NiftiDocumentHeader, path: &Path) -> PyResult<f64> {
    if header.sform_code <= 0 && header.qform_code <= 0 {
        return Err(PyValueError::new_err(format!(
            "NIfTI '{}' has no anatomical transform: an active sform or qform is required",
            path.display()
        )));
    }
    match header.xyzt_units & SPATIAL_UNIT_MASK {
        1 => Ok(1_000.0), // metres
        2 => Ok(1.0),     // millimetres
        3 => Ok(0.001),   // micrometres
        code => Err(PyValueError::new_err(format!(
            "NIfTI '{}' has unspecified or unsupported spatial units (xyzt_units spatial code {code}); declare metres, millimetres, or micrometres",
            path.display()
        ))),
    }
}

fn canonical_rpi(mut volume: RitkVolume) -> PyResult<RitkVolume> {
    let old_shape = volume.voxels.shape();
    let (dx, dy, dz) = volume.voxel_spacing_mm;
    let old_spacing = [dx, dy, dz];
    let old_affine = volume.affine;
    let invalid = || {
        PyValueError::new_err(
        "NIfTI geometry must be finite, nonempty and axis-aligned; resample oblique/sheared images before simulation",
    )
    };
    if old_shape.contains(&0)
        || old_spacing.iter().any(|h| !h.is_finite() || *h <= 0.0)
        || old_affine.iter().flatten().any(|value| !value.is_finite())
    {
        return Err(invalid());
    }

    // RPI in LPS coordinates: right=-L, posterior=+P, inferior=-S.
    let signs = [-1.0, 1.0, -1.0];
    let mut source_axis = [0_usize; 3];
    let mut reverse = [false; 3];
    let mut used = [false; 3];
    for (world, &sign) in signs.iter().enumerate() {
        let axis = (0..3)
            .find(|&axis| {
                (old_affine[world][axis].abs() / old_spacing[axis] - 1.0).abs() <= AXIS_TOLERANCE
            })
            .ok_or_else(&invalid)?;
        if used[axis]
            || (0..3).any(|row| {
                row != world && old_affine[row][axis].abs() / old_spacing[axis] > AXIS_TOLERANCE
            })
        {
            return Err(invalid());
        }
        used[axis] = true;
        source_axis[world] = axis;
        reverse[world] = old_affine[world][axis] * sign < 0.0;
    }
    if source_axis == [0, 1, 2] && reverse == [false; 3] {
        return Ok(volume);
    }

    let shape = source_axis.map(|axis| old_shape[axis]);
    let spacing = source_axis.map(|axis| old_spacing[axis]);
    let mut affine = old_affine;
    for (row, new_row) in affine.iter_mut().take(3).enumerate() {
        for world in 0..3 {
            let axis = source_axis[world];
            let coefficient = old_affine[row][axis];
            if reverse[world] {
                new_row[world] = -coefficient;
                new_row[3] += coefficient * (old_shape[axis] - 1) as f64;
            } else {
                new_row[world] = coefficient;
            }
        }
    }
    if affine.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid());
    }
    let voxels = Array3::from_shape_fn(shape, |index| {
        let mut old = [0; 3];
        for world in 0..3 {
            let axis = source_axis[world];
            old[axis] = if reverse[world] {
                old_shape[axis] - 1 - index[world]
            } else {
                index[world]
            };
        }
        volume.voxels[old]
    });
    volume.voxels = voxels;
    volume.dimensions = (shape[0], shape[1], shape[2]);
    volume.voxel_spacing_mm = (spacing[0], spacing[1], spacing[2]);
    volume.affine = affine;
    Ok(volume)
}

/// Check correspondence over the full field of view rather than comparing
/// spacing alone. Affine disagreement can grow across large volumes.
pub(super) fn require_same_grid(ct: &RitkVolume, seg: &RitkVolume) -> PyResult<()> {
    let shape = ct.voxels.shape();
    if shape != seg.voxels.shape() {
        return Err(PyValueError::new_err(
            "CT and segmentation shapes differ after canonical reorientation",
        ));
    }
    for corner in 0..8 {
        let index = std::array::from_fn::<_, 3, _>(|axis| {
            if corner & (1 << axis) != 0 {
                (shape[axis] - 1) as f64
            } else {
                0.0
            }
        });
        for row in 0..3 {
            let delta = (0..3).fold(ct.affine[row][3] - seg.affine[row][3], |d, axis| {
                (ct.affine[row][axis] - seg.affine[row][axis]).mul_add(index[axis], d)
            });
            if !delta.is_finite() || delta.abs() > GRID_TOLERANCE_MM {
                return Err(PyValueError::new_err(
                    "CT and segmentation voxel-to-LPS geometry differs; register/resample segmentation onto CT grid",
                ));
            }
        }
    }
    // Corner checks cannot detect spacing differences on singleton axes.
    let ct_spacing = ct.voxel_spacing_mm;
    let seg_spacing = seg.voxel_spacing_mm;
    if [
        ct_spacing.0 - seg_spacing.0,
        ct_spacing.1 - seg_spacing.1,
        ct_spacing.2 - seg_spacing.2,
    ]
    .iter()
    .any(|delta| delta.abs() > GRID_TOLERANCE_MM)
    {
        return Err(PyValueError::new_err(
            "CT and segmentation voxel spacing differs",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_and_flip_preserve_voxel_world_points() {
        let original = RitkVolume {
            voxels: Array3::from_shape_fn([2, 3, 4], |[i, j, k]| (100 * i + 10 * j + k) as f64),
            dimensions: (2, 3, 4),
            voxel_spacing_mm: (3.0, 1.0, 2.0),
            affine: [
                [0.0, 1.0, 0.0, 10.0],
                [0.0, 0.0, 2.0, 20.0],
                [3.0, 0.0, 0.0, 30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            intensity_range: (0.0, 123.0),
        };
        let canonical = canonical_rpi(original).unwrap();
        assert_eq!(canonical.voxels.shape(), [3, 4, 2]);
        assert_eq!(canonical.voxel_spacing_mm, (1.0, 2.0, 3.0));
        assert_eq!(canonical.voxels[[0, 3, 0]], 123.0);
        assert_eq!(
            canonical.affine,
            [
                [-1.0, 0.0, 0.0, 12.0],
                [0.0, 2.0, 0.0, 20.0],
                [0.0, 0.0, -3.0, 33.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        );
        let mut shifted = canonical.clone();
        shifted.affine[0][3] += 1.0;
        assert!(require_same_grid(&canonical, &shifted).is_err());
        require_same_grid(&canonical, &canonical).unwrap();
        let mut oblique = canonical;
        oblique.affine[0][1] = 0.1;
        assert!(canonical_rpi(oblique).is_err());
    }
}
