//! Canonical ritk-io → kwavers volume bridge.
//!
//! Medical image formats are decoded by ritk-io — ritk is the single source of
//! truth for medical image I/O. This module owns the conversion from RITK image
//! metadata and row-major `[depth, rows, cols]` host data into kwavers'
//! canonical `(x, y, z)` `Array3<f64>` plus voxel spacing and affine.
//!
//! NIfTI and DICOM route through the native Coeus-backed RITK image path.

use coeus_core::SequentialBackend;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;
use ritk_image::Image as NativeImage;
use ritk_spatial::{Direction, Point, Spacing};

/// A ritk-decoded volume in kwavers' canonical conventions.
#[derive(Debug, Clone)]
pub struct RitkVolume {
    /// Voxels in kwavers `(x, y, z)` ordering as `f64`.
    pub voxels: Array3<f64>,
    /// `(nx, ny, nz)`.
    pub dimensions: (usize, usize, usize),
    /// Voxel spacing in millimetres `(dx, dy, dz)`.
    pub voxel_spacing_mm: (f64, f64, f64),
    /// 4×4 affine from kwavers XYZ voxel indices to world millimetres,
    /// with the RITK world origin as the translation column.
    pub affine: [[f64; 4]; 4],
    /// `(min, max)` intensity over the volume.
    pub intensity_range: (f64, f64),
}

/// Convert a native Coeus-backed RITK image into a kwavers [`RitkVolume`].
///
/// # Errors
///
/// Returns [`KwaversError::InternalError`] if the native RITK image is not
/// contiguous host-addressable data or if its length does not match the shape.
pub fn native_image_to_volume(
    image: &NativeImage<f32, SequentialBackend, 3>,
) -> KwaversResult<RitkVolume> {
    let [depth, rows, cols] = image.shape();
    let values = image.data_slice().map_err(|err| {
        KwaversError::InternalError(format!(
            "native ritk image data is not contiguous f32: {err}"
        ))
    })?;
    image_components_to_volume(
        [depth, rows, cols],
        image.spacing(),
        image.origin(),
        image.direction(),
        values,
        "native ritk image",
    )
}

fn image_components_to_volume(
    [depth, rows, cols]: [usize; 3],
    spacing: &Spacing<3>,
    origin: &Point<3>,
    direction: &Direction<3>,
    values: &[f32],
    source_label: &str,
) -> KwaversResult<RitkVolume> {
    let tensor_spacing_mm = spacing.to_array();
    let origin_mm = origin.to_array();

    let expected_len = depth * rows * cols;
    if values.len() != expected_len {
        return Err(KwaversError::InternalError(format!(
            "{source_label} length {} does not match {depth}×{rows}×{cols} = {expected_len}",
            values.len()
        )));
    }

    // Repack ritk-io's `[depth, rows, cols]` (z, y, x) layout into kwavers'
    // `(x, y, z)` indexing while tracking the intensity range.
    let mut voxels = Array3::<f64>::zeros([cols, rows, depth]);
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for z in 0..depth {
        for y in 0..rows {
            for x in 0..cols {
                let v = f64::from(values[z * rows * cols + y * cols + x]);
                voxels[[x, y, z]] = v;
                if v < min_val {
                    min_val = v;
                }
                if v > max_val {
                    max_val = v;
                }
            }
        }
    }
    if !min_val.is_finite() || !max_val.is_finite() {
        min_val = 0.0;
        max_val = 0.0;
    }

    // The voxel transpose permutes the input axes (direction columns and
    // spacing), not the world axes (direction rows and origin components).
    let xyz_to_tensor = [2, 1, 0];
    let [dx, dy, dz] = xyz_to_tensor.map(|axis| tensor_spacing_mm[axis]);
    let mut affine = [[0.0_f64; 4]; 4];
    for i in 0..3 {
        for (xyz_axis, tensor_axis) in xyz_to_tensor.into_iter().enumerate() {
            affine[i][xyz_axis] = direction.0[(i, tensor_axis)] * tensor_spacing_mm[tensor_axis];
        }
        affine[i][3] = origin_mm[i];
    }
    affine[3] = [0.0, 0.0, 0.0, 1.0];

    Ok(RitkVolume {
        voxels,
        dimensions: (cols, rows, depth),
        voxel_spacing_mm: (dx, dy, dz),
        affine,
        intensity_range: (min_val, max_val),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ritk_spatial::{ContinuousIndex, TensorOrder};

    #[test]
    fn native_anisotropic_volume_preserves_world_geometry() {
        let image = NativeImage::<f32, SequentialBackend, 3>::from_flat(
            (0_u8..24).map(f32::from).collect(),
            [2, 3, 4],
            Point::new([10.0, -20.0, 30.0]),
            Spacing::new([2.5, 1.5, 0.5]),
            Direction::from_row_major([0.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0]),
        )
        .unwrap();
        let volume = native_image_to_volume(&image).unwrap();
        assert_eq!(volume.dimensions, (4, 3, 2));
        assert_eq!(volume.voxels[[3, 2, 1]], 23.0);
        assert_eq!(volume.voxel_spacing_mm, (0.5, 1.5, 2.5));

        for (index_xyz, expected_world) in [
            ([0.0, 0.0, 0.0], [10.0, -20.0, 30.0]),
            ([1.0, 0.0, 0.0], [10.0, -20.5, 30.0]),
            ([0.0, 1.0, 0.0], [11.5, -20.0, 30.0]),
            ([0.0, 0.0, 1.0], [10.0, -20.0, 27.5]),
            ([3.0, 2.0, 1.0], [13.0, -21.5, 27.5]),
        ] {
            let [x, y, z] = index_xyz;
            let ritk_world =
                image.continuous_index_to_physical_point(&ContinuousIndex::<3, TensorOrder>::new(
                    [z, y, x],
                ));
            let kwavers_world = std::array::from_fn(|i| {
                volume.affine[i][0] * x
                    + volume.affine[i][1] * y
                    + volume.affine[i][2] * z
                    + volume.affine[i][3]
            });
            assert_eq!(kwavers_world, expected_world);
            assert_eq!(kwavers_world, ritk_world.to_array());
        }
    }

    #[test]
    fn dicom_and_nifti_loaders_export_matching_anisotropic_geometry() {
        use crate::medical::{CTImageLoader, DicomImageLoader, MedicalImageLoader};
        use coeus_core::MoiraiBackend;
        use ritk_io::format::nifti::native::NiftiWriter;
        use ritk_io::{write_dicom_series_native, ImageWriter};

        let samples: Vec<f32> = (0_u8..24).map(f32::from).collect();
        let origin = Point::new([10.0, -20.0, 30.0]);
        let spacing = Spacing::new([2.5, 1.5, 0.5]);
        // Column axis = -Y, row axis = +X, slice axis = column × row = +Z.
        let direction = Direction::from_row_major([0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]);
        let ct = NativeImage::<f32, SequentialBackend, 3>::from_flat(
            samples.clone(),
            [2, 3, 4],
            origin,
            spacing,
            direction,
        )
        .unwrap();
        let dicom = NativeImage::<f32, MoiraiBackend, 3>::from_flat(
            samples,
            [2, 3, 4],
            origin,
            spacing,
            direction,
        )
        .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let ct_path = temp.path().join("ct.nii");
        let dicom_path = temp.path().join("dicom");
        std::fs::create_dir(&dicom_path).unwrap();
        ImageWriter::write(&NiftiWriter::new(SequentialBackend), &ct_path, &ct).unwrap();
        write_dicom_series_native(&dicom_path, &dicom).unwrap();

        let mut ct_loader = CTImageLoader::new();
        let mut dicom_loader = DicomImageLoader::new();
        let loaders: [(&mut dyn MedicalImageLoader, &std::path::Path); 2] =
            [(&mut ct_loader, &ct_path), (&mut dicom_loader, &dicom_path)];
        for (loader, path) in loaders {
            let voxels = loader.load(path.to_str().unwrap()).unwrap();
            let metadata = loader.metadata();
            assert_eq!(voxels.shape(), [4, 3, 2]);
            assert!((voxels[[3, 2, 1]] - 23.0).abs() < 1e-3);
            assert_eq!(metadata.dimensions, (4, 3, 2));
            assert_eq!(metadata.voxel_spacing_mm, (0.5, 1.5, 2.5));
            assert_eq!(metadata.voxel_spacing_m, (0.0005, 0.0015, 0.0025));
            assert_eq!(
                metadata.affine,
                [
                    [0.0, 1.5, 0.0, 10.0],
                    [-0.5, 0.0, 0.0, -20.0],
                    [0.0, 0.0, 2.5, 30.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            );
        }
    }
}
