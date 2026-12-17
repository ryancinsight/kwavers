//! Resampling of the floating image onto the reference grid (kwavers#1315).
//!
//! `Overlay` with `blend_weight = 1` returns the resampled floating image
//! itself, so these tests read the resampler through the public `fuse` API.

use super::{
    FusionEngine, FusionParameters, ImageData, ImageModality, MultimodalityFusionMethod,
    RegistrationTransform, TransformationType,
};
use leto::{Array2, Array3};

fn image(data: Array3<f64>, spacing: (f64, f64, f64), origin: (f64, f64, f64)) -> ImageData {
    let [nx, ny, nz] = data.shape();
    ImageData {
        modality: ImageModality::Other,
        data,
        voxel_spacing_mm: spacing,
        origin_mm: origin,
        intensity_range: (0.0, 1.0),
        dimensions: (nx, ny, nz),
    }
}

fn resample(reference: &ImageData, floating: &ImageData, matrix: [f64; 16]) -> Array3<f64> {
    resample_as(reference, floating, matrix, TransformationType::Rigid)
}

fn resample_as(
    reference: &ImageData,
    floating: &ImageData,
    matrix: [f64; 16],
    transform_type: TransformationType,
) -> Array3<f64> {
    let mut transform = RegistrationTransform::identity();
    transform.transform_type = transform_type;
    transform.matrix = Array2::from_shape_vec([4, 4], matrix.to_vec()).unwrap();
    let engine = FusionEngine::new(FusionParameters {
        method: MultimodalityFusionMethod::Overlay,
        blend_weight: 1.0,
        ..FusionParameters::default()
    });
    engine.fuse(reference, floating, &transform).unwrap()
}

fn translation(t: [f64; 3]) -> [f64; 16] {
    [
        1.0, 0.0, 0.0, t[0], 0.0, 1.0, 0.0, t[1], 0.0, 0.0, 1.0, t[2], 0.0, 0.0, 0.0, 1.0,
    ]
}

/// A +2 mm shift on 1 mm grids leaves the first two reference voxels outside
/// the floating field of view: [0, 0, 7, 8], not the clamped [7, 7, 7, 8].
#[test]
fn outside_voxels_are_filled_not_clamped_to_the_edge() {
    let values = Array3::from_shape_vec([4, 1, 1], vec![7.0, 8.0, 9.0, 10.0]).unwrap();
    let floating = image(values, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0));
    let reference = image(Array3::zeros([4, 1, 1]), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0));
    let out = resample(&reference, &floating, translation([2.0, 0.0, 0.0]));
    assert_eq!(
        out.iter().copied().collect::<Vec<_>>(),
        vec![0.0, 0.0, 7.0, 8.0]
    );
}

/// Unequal shapes, anisotropic spacings and distinct origins: the output has
/// the reference shape and each voxel holds the nearest floating sample at
/// the same physical point (reference x = 10 + 0.5·i maps to floating index
/// 0.5·i − 0.7; reference y = −3 + j maps to 0.6 + 2·j).
#[test]
fn output_lives_on_the_reference_grid_with_origins() {
    let floating = image(
        Array3::from_shape_fn([3, 3, 1], |[i, j, _]| (10 * i + j + 1) as f64),
        (1.0, 0.5, 1.0),
        (10.7, -3.3, 0.0),
    );
    let reference = image(Array3::zeros([5, 2, 1]), (0.5, 1.0, 1.0), (10.0, -3.0, 0.0));
    let out = resample(&reference, &floating, translation([0.0; 3]));
    assert_eq!(out.shape(), [5, 2, 1]);
    let row: Vec<f64> = (0..5).map(|i| out[[i, 0, 0]]).collect();
    assert_eq!(row, vec![0.0, 2.0, 2.0, 12.0, 12.0]);
    assert!((0..5).all(|i| out[[i, 1, 0]] == 0.0));
}

/// A 90° rotation about z (floating → reference: x_ref = −y_f, y_ref = x_f)
/// with a shifted reference origin pulls back to floating (j, 2 − i).
#[test]
fn rotation_pulls_back_through_the_inverse_transform() {
    let floating = image(
        Array3::from_shape_fn([3, 3, 1], |[i, j, _]| (10 * i + j) as f64),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
    );
    let reference = image(Array3::zeros([3, 3, 1]), (1.0, 1.0, 1.0), (-2.0, 0.0, 0.0));
    let rz90 = [
        0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let out = resample(&reference, &floating, rz90);
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                out[[i, j, 0]],
                floating.data[[j, 2 - i, 0]],
                "voxel ({i}, {j})"
            );
        }
    }
}

/// An affine floating → reference map x_ref = 2·x_f pulls back through its
/// general inverse x_f = x_ref/2: reference voxel i samples floating index
/// round(i/2) = [0, 1, 1, 2, 2, 3] (half away from zero). The rigid-only
/// inverse [Rᵀ, −Rᵀt] gave x_f = 2·x_ref, i.e. [10, 12, 14, 0, 0, 0].
#[test]
fn scaled_affine_pulls_back_through_the_general_inverse() {
    let values =
        Array3::from_shape_vec([6, 1, 1], vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]).unwrap();
    let floating = image(values, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0));
    let reference = image(Array3::zeros([6, 1, 1]), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0));
    let scale_x = [
        2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let out = resample_as(&reference, &floating, scale_x, TransformationType::Affine);
    assert_eq!(
        out.iter().copied().collect::<Vec<_>>(),
        vec![10.0, 11.0, 11.0, 12.0, 12.0, 13.0]
    );
}
