use super::super::types::{ClinicalAnalysis, FeatureMap, LesionDetection, TissueClassification};
use super::NeuralClinicalDecisionSupport;
use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use leto::{Array3, ArrayView3};

impl NeuralClinicalDecisionSupport {
    /// Perform comprehensive clinical analysis: lesion detection, tissue classification,
    /// recommendations, and overall diagnostic confidence.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn analyze_clinical(
        &self,
        volume: ArrayView3<f32>,
        features: &FeatureMap,
        uncertainty: ArrayView3<f32>,
        confidence: ArrayView3<f32>,
    ) -> KwaversResult<ClinicalAnalysis> {
        if volume.size() == 0
            || uncertainty.shape() != volume.shape()
            || confidence.shape() != volume.shape()
            || features
                .morphological
                .get("gradient_magnitude")
                .is_some_and(|g| g.shape() != volume.shape() || g.iter().any(|x| !x.is_finite()))
            || confidence.iter().any(|x| !(0.0..=1.0).contains(x))
            || uncertainty.iter().any(|x| !x.is_finite())
        {
            return Err(KwaversError::InvalidInput(
                "invalid neural volume, feature grid or confidence".to_owned(),
            ));
        }
        let tissue_classification = Self::classify_tissues(volume, features)?;
        let lesions = self.detect_lesions(volume, features, uncertainty, confidence)?;
        let recommendations = Self::generate_recommendations(&lesions, &tissue_classification);
        let diagnostic_confidence = Self::compute_diagnostic_confidence(&lesions, confidence);

        Ok(ClinicalAnalysis {
            lesions,
            tissue_classification,
            recommendations,
            diagnostic_confidence,
        })
    }

    /// Voxel-wise tissue classification: Fat, Muscle, Blood.
    ///
    /// Reference: Noble & Boukerroui (2006), "Ultrasound image segmentation: a survey".
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn classify_tissues(
        volume: ArrayView3<f32>,
        features: &FeatureMap,
    ) -> KwaversResult<TissueClassification> {
        let [nx, ny, nz] = volume.shape();

        let speckle = features.texture.get("speckle_variance");
        if volume.size() == 0
            || volume.iter().any(|x| !x.is_finite())
            || speckle.is_some_and(|v| {
                v.shape() != volume.shape() || v.iter().any(|x| !x.is_finite() || *x < 0.)
            })
        {
            return Err(KwaversError::InvalidInput(
                "invalid intensity or speckle variance grid".to_owned(),
            ));
        }
        let mut dominant_tissue = Array3::from_elem([nx, ny, nz], "Unknown");
        let mut boundary_smoothness = Array3::<f32>::zeros([nx, ny, nz]);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let intensity = volume[[x, y, z]];
                    if let Some(v) = speckle {
                        let variance = v[[x, y, z]];
                        dominant_tissue[[x, y, z]] = if intensity < 0.7 && variance > 0.8 {
                            "Blood"
                        } else if intensity > 1.2 && variance < 0.4 {
                            "Fat"
                        } else {
                            "Muscle"
                        };
                    }
                    let grad_x = if x > 0 && x < nx - 1 {
                        (volume[[x + 1, y, z]] - volume[[x - 1, y, z]]) / 2.0
                    } else {
                        0.0
                    };
                    let grad_y = if y > 0 && y < ny - 1 {
                        (volume[[x, y + 1, z]] - volume[[x, y - 1, z]]) / 2.0
                    } else {
                        0.0
                    };
                    let grad_z = if z > 0 && z < nz - 1 {
                        (volume[[x, y, z + 1]] - volume[[x, y, z - 1]]) / 2.0
                    } else {
                        0.0
                    };
                    let grad_mag = (grad_x * grad_x + grad_y * grad_y + grad_z * grad_z).sqrt();
                    boundary_smoothness[[x, y, z]] = 1.0 / 5.0f32.mul_add(grad_mag, 1.0);
                }
            }
        }

        Ok(TissueClassification {
            probabilities: None,
            dominant_tissue,
            boundary_smoothness,
        })
    }

    /// Generate clinical recommendations: routine follow-up or lesion correlation + urgency.
    pub(super) fn generate_recommendations(
        lesions: &[LesionDetection],
        _tissue_classification: &TissueClassification,
    ) -> Vec<String> {
        let mut recommendations = Vec::new();

        if lesions.is_empty() {
            recommendations.push(
                "No significant lesions detected. Consider follow-up imaging if clinically indicated.".to_owned(),
            );
        } else {
            recommendations.push(format!(
                "Detected {} potential lesion(s). Recommend clinical correlation and possible biopsy.",
                lesions.len()
            ));

            let high_confidence_lesions = lesions.iter().filter(|l| l.confidence > 0.9).count();
            if high_confidence_lesions > 0 {
                recommendations.push(format!(
                    "{} high-confidence lesion(s) identified. Urgent clinical evaluation recommended.",
                    high_confidence_lesions
                ));
            }
        }

        recommendations.push(
            "Neural network analysis is supportive only. Clinical judgment required for final diagnosis.".to_owned(),
        );

        recommendations
    }

    /// Aggregate lesion and volumetric confidence into overall diagnostic confidence [0, 1].
    ///
    /// With no lesions only the supplied image score contributes.
    pub(super) fn compute_diagnostic_confidence(
        lesions: &[LesionDetection],
        confidence: ArrayView3<f32>,
    ) -> f32 {
        let image =
            confidence.iter().map(|&x| f64::from(x)).sum::<f64>() / confidence.size() as f64;
        if lesions.is_empty() {
            return image as f32;
        }
        let detected =
            lesions.iter().map(|l| f64::from(l.confidence)).sum::<f64>() / lesions.len() as f64;
        ((image + detected) * 0.5) as f32
    }
}
