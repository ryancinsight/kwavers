use super::{FusionEngine, FusionParameters, ImageData, RegistrationTransform, TransformationType};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;
use ritk_registration::{AffineTransform as RitkAffineTransform, ImageRegistration};
use std::collections::HashMap;

/// Multi-modality imaging session
#[derive(Debug, Clone)]
pub struct MultimodalitySession {
    /// Session identifier
    pub session_id: String,
    /// Reference image (CT or MR)
    pub reference_image: Option<ImageData>,
    /// Floating image (ultrasound, PET, or other)
    pub floating_image: Option<ImageData>,
    /// Registration transformation
    pub transformation: Option<RegistrationTransform>,
    /// Fusion parameters
    pub fusion_params: FusionParameters,
}

/// Multimodality fusion session manager
#[derive(Debug)]
pub struct MultimodalityFusionManager {
    /// Active sessions
    sessions: HashMap<String, MultimodalitySession>,
    /// Registration engine
    registration_engine: ImageRegistration,
    /// Fusion engine
    fusion_engine: FusionEngine,
}

impl MultimodalityFusionManager {
    /// Create new fusion manager
    #[must_use]
    pub fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            registration_engine: ImageRegistration::default(),
            fusion_engine: FusionEngine::new(FusionParameters::default()),
        }
    }

    /// Create new fusion session
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn create_session(&mut self, session_id: String) -> KwaversResult<()> {
        let session = MultimodalitySession {
            session_id: session_id.clone(),
            reference_image: None,
            floating_image: None,
            transformation: None,
            fusion_params: FusionParameters::default(),
        };
        self.sessions.insert(session_id, session);

        Ok(())
    }

    /// Load reference image into session
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn load_reference(&mut self, session_id: &str, image_data: ImageData) -> KwaversResult<()> {
        let session = self.sessions.get_mut(session_id).ok_or_else(|| {
            KwaversError::InvalidInput(format!("Session {} not found", session_id))
        })?;

        session.reference_image = Some(image_data);
        Ok(())
    }

    /// Load floating image into session
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn load_floating(&mut self, session_id: &str, image_data: ImageData) -> KwaversResult<()> {
        let session = self.sessions.get_mut(session_id).ok_or_else(|| {
            KwaversError::InvalidInput(format!("Session {} not found", session_id))
        })?;

        session.floating_image = Some(image_data);
        Ok(())
    }

    /// Register images in session
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn register(&mut self, session_id: &str) -> KwaversResult<()> {
        let session = self.sessions.get_mut(session_id).ok_or_else(|| {
            KwaversError::InvalidInput(format!("Session {} not found", session_id))
        })?;

        let reference = session
            .reference_image
            .as_ref()
            .ok_or_else(|| KwaversError::InvalidInput("Reference image not loaded".to_owned()))?;

        let floating = session
            .floating_image
            .as_ref()
            .ok_or_else(|| KwaversError::InvalidInput("Floating image not loaded".to_owned()))?;

        // `ritk` requires identical array shapes and computes an index-space
        // transform on the shared grid. When `floating` differs in shape,
        // spacing, or origin, resample it onto `reference`'s physical grid
        // under the identity transform first so unequal, anisotropic, and
        // cropped volumes register cleanly (kwavers#1315).
        let same_grid = reference.data.shape() == floating.data.shape()
            && reference.voxel_spacing_mm == floating.voxel_spacing_mm
            && reference.origin_mm == floating.origin_mm;
        let moving_on_ref_grid = if same_grid {
            std::borrow::Cow::Borrowed(&floating.data)
        } else {
            let resampled = FusionEngine::apply_transform(
                reference,
                floating,
                &RegistrationTransform::identity(),
            )?;
            std::borrow::Cow::Owned(resampled)
        };

        let transform_result = self
            .registration_engine
            .rigid_registration_mutual_info(
                &reference.data,
                moving_on_ref_grid.as_ref(),
                &RitkAffineTransform::IDENTITY,
            )
            .map_err(|e| {
                KwaversError::InvalidInput(format!("RITK Registration failed: {:?}", e))
            })?;

        // ritk returns an index-space transform in [col, row, slice] (= [z, y, x]) order.
        // Because `moving_on_ref_grid` shares the reference grid's spacing and origin,
        // convert once to kwavers physical [x, y, z] mm space:
        //   T_phys = D_fixed * P * T_idx * P^-1 * D_fixed^-1
        // where P swaps axes 0 <-> 2 and D = diag(spacing_mm) + origin_mm.
        let t_idx = transform_result.transform.as_array();
        let idx_mat = |r: usize, c: usize| t_idx[r * 4 + c];
        let perm = [2_usize, 1, 0];
        let sf = [
            reference.voxel_spacing_mm.0,
            reference.voxel_spacing_mm.1,
            reference.voxel_spacing_mm.2,
        ];
        let of = [
            reference.origin_mm.0,
            reference.origin_mm.1,
            reference.origin_mm.2,
        ];

        let mut phys = [0.0_f64; 16];
        phys[15] = 1.0;
        for r in 0..3 {
            let mut lin_om = 0.0_f64;
            for c in 0..3 {
                let a = if sf[c] != 0.0 {
                    sf[r] * idx_mat(perm[r], perm[c]) / sf[c]
                } else {
                    0.0
                };
                phys[r * 4 + c] = a;
                lin_om += a * of[c];
            }
            phys[r * 4 + 3] = of[r] + sf[r] * idx_mat(perm[r], 3) - lin_om;
        }
        let matrix = leto::Array2::from_shape_vec([4, 4], phys.to_vec()).map_err(|e| {
            KwaversError::InvalidInput(format!("RITK Transform generation failed: {:?}", e))
        })?;

        let transform = RegistrationTransform {
            transform_type: TransformationType::Rigid,
            matrix,
            // ritk only reports dimensionless normalized cross-correlation,
            // not a geometric distance error in mm.
            registration_error_mm: None,
            ncc_deficit: Some(1.0 - transform_result.quality.normalized_cross_correlation),
            iterations: transform_result.quality.iterations,
        };
        session.transformation = Some(transform);

        Ok(())
    }

    /// Perform fusion in session
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn fuse(&self, session_id: &str) -> KwaversResult<Array3<f64>> {
        let session = self.sessions.get(session_id).ok_or_else(|| {
            KwaversError::InvalidInput(format!("Session {} not found", session_id))
        })?;

        let reference = session
            .reference_image
            .as_ref()
            .ok_or_else(|| KwaversError::InvalidInput("Reference image not loaded".to_owned()))?;

        let floating = session
            .floating_image
            .as_ref()
            .ok_or_else(|| KwaversError::InvalidInput("Floating image not loaded".to_owned()))?;

        let transform = session
            .transformation
            .as_ref()
            .ok_or_else(|| KwaversError::InvalidInput("Images not yet registered".to_owned()))?;

        self.fusion_engine.fuse(reference, floating, transform)
    }

    /// Get session
    #[must_use]
    pub fn get_session(&self, session_id: &str) -> Option<&MultimodalitySession> {
        self.sessions.get(session_id)
    }
}

impl Default for MultimodalityFusionManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multimodality_fusion_manager() {
        let mut manager = MultimodalityFusionManager::new();
        manager.create_session("test_session".to_string()).unwrap();
        let session = manager.get_session("test_session").unwrap();
        assert_eq!(session.session_id, "test_session");
    }

    #[test]
    fn register_and_fuse_handles_unequal_cropped_volumes() {
        use super::super::ImageModality;

        let reference = ImageData {
            modality: ImageModality::CT,
            data: Array3::from_shape_fn([12, 12, 12], |[i, j, k]| {
                if (4..8).contains(&i) && (4..8).contains(&j) && (4..8).contains(&k) {
                    1.0
                } else {
                    0.0
                }
            }),
            voxel_spacing_mm: (1.0, 1.0, 1.0),
            origin_mm: (0.0, 0.0, 0.0),
            intensity_range: (0.0, 1.0),
            dimensions: (12, 12, 12),
        };
        let floating = ImageData {
            modality: ImageModality::Ultrasound,
            data: Array3::from_elem([4, 4, 4], 1.0),
            voxel_spacing_mm: (1.0, 1.0, 1.0),
            origin_mm: (4.0, 4.0, 4.0),
            intensity_range: (0.0, 1.0),
            dimensions: (4, 4, 4),
        };

        let mut manager = MultimodalityFusionManager::new();
        manager.create_session("cropped".to_string()).unwrap();
        manager.load_reference("cropped", reference).unwrap();
        manager.load_floating("cropped", floating).unwrap();
        manager
            .register("cropped")
            .expect("unequal cropped volumes must register cleanly");

        let fused = manager.fuse("cropped").expect("fuse must succeed");
        assert_eq!(fused.shape(), [12, 12, 12]);
        assert!(fused.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn register_and_fuse_handles_anisotropic_spacings_and_origins() {
        use super::super::ImageModality;

        let reference = ImageData {
            modality: ImageModality::MR,
            data: Array3::from_shape_fn([10, 8, 6], |[i, j, k]| {
                let x = 2.0 + i as f64 * 0.5;
                let y = -1.0 + j as f64 * 1.0;
                let z = 0.0 + k as f64 * 1.5;
                let r2 = (x - 4.0).powi(2) + (y - 3.0).powi(2) + (z - 3.0).powi(2);
                (-r2 / 4.0).exp()
            }),
            voxel_spacing_mm: (0.5, 1.0, 1.5),
            origin_mm: (2.0, -1.0, 0.0),
            intensity_range: (0.0, 1.0),
            dimensions: (10, 8, 6),
        };
        let floating = ImageData {
            modality: ImageModality::Ultrasound,
            data: Array3::from_shape_fn([6, 10, 8], |[i, j, k]| {
                let x = 1.5 + i as f64 * 1.0;
                let y = -2.0 + j as f64 * 0.8;
                let z = 0.5 + k as f64 * 1.0;
                let r2 = (x - 4.0).powi(2) + (y - 3.0).powi(2) + (z - 3.0).powi(2);
                (-r2 / 4.0).exp()
            }),
            voxel_spacing_mm: (1.0, 0.8, 1.0),
            origin_mm: (1.5, -2.0, 0.5),
            intensity_range: (0.0, 1.0),
            dimensions: (6, 10, 8),
        };

        let mut manager = MultimodalityFusionManager::new();
        manager.create_session("aniso".to_string()).unwrap();
        manager.load_reference("aniso", reference).unwrap();
        manager.load_floating("aniso", floating).unwrap();
        manager
            .register("aniso")
            .expect("anisotropic volumes with distinct origins must register cleanly");

        let registration = manager
            .get_session("aniso")
            .unwrap()
            .transformation
            .as_ref()
            .unwrap();
        assert!(registration.matrix.iter().all(|v| v.is_finite()));
        assert_eq!(registration.registration_error_mm, None);
        assert!(registration.registration_error_typed().is_none());
        let ncc_deficit = registration
            .ncc_deficit
            .expect("ritk registration must populate ncc_deficit");
        assert!(
            ncc_deficit.is_finite() && (0.0..=2.0).contains(&ncc_deficit),
            "unexpected ncc_deficit: {ncc_deficit}"
        );

        let fused = manager.fuse("aniso").expect("fuse must succeed");
        assert_eq!(fused.shape(), [10, 8, 6]);
        assert!(fused.iter().all(|v| v.is_finite()));
    }
}
