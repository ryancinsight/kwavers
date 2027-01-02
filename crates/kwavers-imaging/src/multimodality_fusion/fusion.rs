use super::{FusionParameters, ImageData, MultimodalityFusionMethod, RegistrationTransform};
use eunomia::FloatElement;
use gaia_cartesian::{nearest_sample_index, sample_coordinate, AxisSpacing, WorldPosition};
use kwavers_core::error::KwaversResult;
use kwavers_grid::sample_index;
use leto::Array3;

/// Value of a resampled voxel whose pre-image lies outside the floating
/// image (background, as ITK's `ResampleImageFilter` default pixel value).
pub const OUTSIDE_FILL: f64 = 0.0;

/// Per-axis `(spacing, origin)` in mm.
fn axes(image: &ImageData) -> [(f64, f64); 3] {
    [
        (image.voxel_spacing_mm.0, image.origin_mm.0),
        (image.voxel_spacing_mm.1, image.origin_mm.1),
        (image.voxel_spacing_mm.2, image.origin_mm.2),
    ]
}

/// Image fusion engine
#[derive(Debug)]
pub struct FusionEngine {
    /// Fusion parameters
    params: FusionParameters,
}

impl FusionEngine {
    /// Create new fusion engine
    #[must_use]
    pub fn new(params: FusionParameters) -> Self {
        Self { params }
    }

    /// Perform image fusion
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn fuse(
        &self,
        reference: &ImageData,
        floating: &ImageData,
        transform: &RegistrationTransform,
    ) -> KwaversResult<Array3<f64>> {
        // Apply transformation to floating image
        let transformed = Self::apply_transform(reference, floating, transform)?;

        // Perform fusion based on method
        let fused = match self.params.method {
            MultimodalityFusionMethod::Overlay => {
                self.fusion_overlay(&reference.data, &transformed)
            }
            MultimodalityFusionMethod::Checkerboard => {
                Self::fusion_checkerboard(&reference.data, &transformed)
            }
            MultimodalityFusionMethod::Difference => {
                Self::fusion_difference(&reference.data, &transformed)
            }
            MultimodalityFusionMethod::FalseColor => {
                self.fusion_false_color(&reference.data, &transformed)
            }
            MultimodalityFusionMethod::MultiChannel => {
                Self::fusion_multi_channel(&reference.data, &transformed)
            }
        };

        Ok(fused)
    }

    /// Resample the floating image onto the reference grid (nearest neighbour).
    ///
    /// `transform` maps floating physical coordinates (mm) to reference
    /// physical coordinates. Each reference voxel is pulled back: its centre
    /// `x_ref = origin_ref + i·Δ_ref` is mapped by `transform⁻¹` into floating
    /// space and rounded to the nearest floating sample through
    /// `kwavers_grid::sample_index` and gaia-cartesian's
    /// `nearest_sample_index`. A pre-image outside the floating field of view
    /// (beyond the outer half-sample edges) gets [`OUTSIDE_FILL`] instead of
    /// a clamped edge voxel. The output has the reference shape, so the
    /// fusion methods combine voxels that share a physical location
    /// (kwavers#1315; resampling by pull-back as in Ibáñez et al., *The ITK
    /// Software Guide*, 2005, §8.9 "Resample Image Filter").
    /// # Errors
    /// - Propagates any `KwaversError` from inverting `transform`.
    ///
    pub(super) fn apply_transform(
        reference: &ImageData,
        floating: &ImageData,
        transform: &RegistrationTransform,
    ) -> KwaversResult<Array3<f64>> {
        let inverse = transform.invert()?;
        let reference_axes = axes(reference);
        let floating_axes = axes(floating);
        let floating_shape = floating.data.shape();

        Ok(Array3::from_shape_fn(reference.data.shape(), |index| {
            let position: [f64; 3] = core::array::from_fn(|axis| {
                let (spacing, origin) = reference_axes[axis];
                sample_coordinate(
                    f64::from_count(index[axis]),
                    WorldPosition::from_base(origin),
                    AxisSpacing::from_base(spacing),
                )
                .base()
            });
            let (x, y, z) = inverse.apply_to_point((position[0], position[1], position[2]));
            let mapped = [x, y, z];
            let mut source = [0; 3];
            for axis in 0..3 {
                let (spacing, origin) = floating_axes[axis];
                let continuous = sample_index(mapped[axis], spacing, origin);
                match nearest_sample_index(floating_shape[axis], continuous) {
                    Some(sample) => source[axis] = sample,
                    None => return OUTSIDE_FILL,
                }
            }
            floating.data[source]
        }))
    }

    /// Overlay fusion: weighted blend
    fn fusion_overlay(&self, reference: &Array3<f64>, floating: &Array3<f64>) -> Array3<f64> {
        reference.zip_map(floating, |reference_value, floating_value| {
            reference_value * (1.0 - self.params.blend_weight)
                + floating_value * self.params.blend_weight
        })
    }

    /// Checkerboard fusion: alternating tiles
    fn fusion_checkerboard(reference: &Array3<f64>, floating: &Array3<f64>) -> Array3<f64> {
        let [nx, ny, nz] = reference.shape();
        let tile_size = 32; // 32×32 voxel tiles

        let mut result = reference.clone();
        for i in (0..nx).step_by(tile_size) {
            for j in (0..ny).step_by(tile_size) {
                // Alternate tiles
                if ((i / tile_size) + (j / tile_size)) % 2 == 0 {
                    let i_end = (i + tile_size).min(nx);
                    let j_end = (j + tile_size).min(ny);
                    for ii in i..i_end {
                        for jj in j..j_end {
                            for kk in 0..nz {
                                result[[ii, jj, kk]] = floating[[ii, jj, kk]];
                            }
                        }
                    }
                }
            }
        }

        result
    }

    /// Difference fusion: subtraction (change detection)
    fn fusion_difference(reference: &Array3<f64>, floating: &Array3<f64>) -> Array3<f64> {
        floating.zip_map(reference, |floating_value, reference_value| {
            (floating_value - reference_value).abs()
        })
    }

    /// False color fusion: color-coded composite
    ///
    /// Proper false-color fusion requires mapping each modality to a separate
    /// color channel (e.g., R=CT, G=PET, B=MRI) and returning a 4D RGBA array.
    /// Current 3D output format cannot represent color information.
    fn fusion_false_color(&self, reference: &Array3<f64>, floating: &Array3<f64>) -> Array3<f64> {
        // Approximate: intensity-weighted blend (true color requires 4D output)
        let ref_scale = reference
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(1e-10);
        let flt_scale = floating
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(1e-10);
        reference.zip_map(floating, |reference_value, floating_value| {
            let ref_norm = reference_value / ref_scale;
            let flt_norm = floating_value / flt_scale;
            ref_norm * (1.0 - self.params.blend_weight) + flt_norm * self.params.blend_weight
        })
    }

    /// Multi-channel fusion: R=ref, G=float, B=diff
    ///
    /// True multi-channel output requires a 4D array [nx, ny, nz, 3].
    /// This returns a 3D weighted combination as an approximation.
    fn fusion_multi_channel(reference: &Array3<f64>, floating: &Array3<f64>) -> Array3<f64> {
        // Weighted combination (true RGB requires 4D output format)
        reference.zip_map(floating, |reference_value, floating_value| {
            reference_value * 0.4
                + floating_value * 0.4
                + (floating_value - reference_value).abs() * 0.2
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fusion_engine_creation() {
        let params = FusionParameters::default();
        let _engine = FusionEngine::new(params);
        // Engine created successfully
    }
}
