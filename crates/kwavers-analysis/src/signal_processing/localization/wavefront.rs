//! Wavefront Analysis for Source Localization
//!
//! Detects and characterizes acoustic wavefronts to estimate source distance
//! and distinguish between plane waves (far-field) and spherical waves (near-field).

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

/// Wavefront type detection
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WavefrontType {
    /// Spherical wavefront (near-field point source)
    Spherical,

    /// Plane wavefront (far-field or beam)
    Plane,

    /// Uncertain
    Unknown,
}

/// Wavefront analysis result
#[derive(Debug, Clone)]
pub struct WavefrontAnalysis {
    /// Detected wavefront type
    pub wavefront_type: WavefrontType,

    /// Estimated source distance (m) (for spherical waves)
    pub source_distance: Option<f64>,

    /// Wavefront propagation direction [x, y, z]
    pub propagation_direction: [f64; 3],

    /// Wavefront curvature [1/m]
    pub curvature: f64,

    /// Confidence in detection (0.0-1.0)
    pub confidence: f64,
}

/// Wavefront analyzer
#[derive(Debug)]
pub struct WavefrontAnalyzer {
    /// Grid spacing (m)
    grid_spacing: f64,

    /// Plane wave detection threshold
    plane_wave_threshold: f64,
}

impl WavefrontAnalyzer {
    /// Create new wavefront analyzer
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn new(grid_spacing: f64) -> KwaversResult<Self> {
        if !grid_spacing.is_finite() || grid_spacing <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Invalid grid spacing".to_owned(),
            ));
        }

        Ok(Self {
            grid_spacing,
            plane_wave_threshold: 0.9,
        })
    }

    /// Detect wavefront type from pressure field
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn detect_wavefront(
        &self,
        pressure_field: &Array3<f64>,
    ) -> KwaversResult<WavefrontAnalysis> {
        let [nx, ny, nz] = pressure_field.shape();

        if nx < 3 || ny < 3 || nz < 3 {
            return Err(KwaversError::InvalidInput(
                "Field must be at least 3x3x3".to_owned(),
            ));
        }

        // Estimate spatial gradients and amplitude-invariant mean curvature:
        //   κ = |∇·(∇p/|∇p|)| / 2 = |∇²p |∇p|² - ∇p·(Hp)∇p| / (2 |∇p|³)  [m⁻¹]
        let mut grad_sum = [0.0_f64; 3];
        let mut curvature_sum = 0.0;
        let mut valid_count = 0usize;
        let h = self.grid_spacing;
        let h2 = h * h;
        let two_h = 2.0 * h;
        let four_h2 = 4.0 * h2;

        for i in 1..nx - 1 {
            for j in 1..ny - 1 {
                for k in 1..nz - 1 {
                    let center = pressure_field[[i, j, k]];

                    let gx =
                        (pressure_field[[i + 1, j, k]] - pressure_field[[i - 1, j, k]]) / two_h;
                    let gy =
                        (pressure_field[[i, j + 1, k]] - pressure_field[[i, j - 1, k]]) / two_h;
                    let gz =
                        (pressure_field[[i, j, k + 1]] - pressure_field[[i, j, k - 1]]) / two_h;

                    grad_sum[0] += gx;
                    grad_sum[1] += gy;
                    grad_sum[2] += gz;

                    let g2 = gx * gx + gy * gy + gz * gz;
                    let g = g2.sqrt();
                    if g > 1e-12 {
                        let dxx = (2.0f64.mul_add(-center, pressure_field[[i + 1, j, k]])
                            + pressure_field[[i - 1, j, k]])
                            / h2;
                        let dyy = (2.0f64.mul_add(-center, pressure_field[[i, j + 1, k]])
                            + pressure_field[[i, j - 1, k]])
                            / h2;
                        let dzz = (2.0f64.mul_add(-center, pressure_field[[i, j, k + 1]])
                            + pressure_field[[i, j, k - 1]])
                            / h2;

                        let dxy = (pressure_field[[i + 1, j + 1, k]]
                            - pressure_field[[i + 1, j - 1, k]]
                            - pressure_field[[i - 1, j + 1, k]]
                            + pressure_field[[i - 1, j - 1, k]])
                            / four_h2;
                        let dxz = (pressure_field[[i + 1, j, k + 1]]
                            - pressure_field[[i + 1, j, k - 1]]
                            - pressure_field[[i - 1, j, k + 1]]
                            + pressure_field[[i - 1, j, k - 1]])
                            / four_h2;
                        let dyz = (pressure_field[[i, j + 1, k + 1]]
                            - pressure_field[[i, j + 1, k - 1]]
                            - pressure_field[[i, j - 1, k + 1]]
                            + pressure_field[[i, j - 1, k - 1]])
                            / four_h2;

                        let lap = dxx + dyy + dzz;
                        let g_h_g = gx * gx * dxx
                            + gy * gy * dyy
                            + gz * gz * dzz
                            + 2.0 * (gx * gy * dxy + gx * gz * dxz + gy * gz * dyz);
                        let num = (lap * g2 - g_h_g).abs();
                        curvature_sum += num / (2.0 * g * g2);
                        valid_count += 1;
                    }
                }
            }
        }

        let curvature = if valid_count > 0 {
            curvature_sum / valid_count as f64
        } else {
            0.0
        };

        // Detect wavefront type
        let (wavefront_type, source_distance, confidence) = if curvature < self.plane_wave_threshold
        {
            // Plane wave: low curvature
            (WavefrontType::Plane, None, 0.8)
        } else {
            // Spherical wave: high curvature
            // Estimate distance from radius of curvature: R = 1/κ
            let distance = if curvature > 1e-6 {
                Some(1.0 / curvature)
            } else {
                None
            };
            (WavefrontType::Spherical, distance, 0.7)
        };

        // Estimate propagation direction from mean pressure gradient.
        // The wavefront propagates in the direction of ∇p (high→low pressure).
        let grad_norm = grad_sum[2]
            .mul_add(
                grad_sum[2],
                grad_sum[0].mul_add(grad_sum[0], grad_sum[1] * grad_sum[1]),
            )
            .sqrt();
        let propagation_direction = if grad_norm > 1e-30 {
            [
                grad_sum[0] / grad_norm,
                grad_sum[1] / grad_norm,
                grad_sum[2] / grad_norm,
            ]
        } else {
            [0.0, 0.0, 0.0]
        };

        Ok(WavefrontAnalysis {
            wavefront_type,
            source_distance,
            propagation_direction,
            curvature,
            confidence,
        })
    }

    /// Detect plane waves in pressure field
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn detect_plane_wave(&self, pressure_field: &Array3<f64>) -> KwaversResult<bool> {
        let analysis = self.detect_wavefront(pressure_field)?;
        Ok(analysis.wavefront_type == WavefrontType::Plane && analysis.confidence > 0.7)
    }

    /// Estimate source distance from spherical wavefront
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn estimate_source_distance(
        &self,
        pressure_field: &Array3<f64>,
    ) -> KwaversResult<Option<f64>> {
        let analysis = self.detect_wavefront(pressure_field)?;
        Ok(analysis.source_distance)
    }

    /// Set plane wave detection threshold
    pub fn set_plane_wave_threshold(&mut self, threshold: f64) {
        self.plane_wave_threshold = threshold.clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wavefront_analyzer_creation() {
        let _analyzer = WavefrontAnalyzer::new(0.001).unwrap();
    }

    #[test]
    fn test_wavefront_analyzer_invalid_spacing() {
        WavefrontAnalyzer::new(-0.001).expect_err("negative spacing must be rejected");
    }

    #[test]
    fn test_wavefront_detection_small_field() {
        let analyzer = WavefrontAnalyzer::new(0.001).unwrap();
        let field = Array3::zeros((2, 2, 2));

        analyzer
            .detect_wavefront(&field)
            .expect_err("wavefront detection on a flat zero field must be rejected");
    }

    #[test]
    fn test_wavefront_detection_uniform_field() {
        let analyzer = WavefrontAnalyzer::new(0.001).unwrap();
        let field = Array3::ones((10, 10, 10));

        let analysis = analyzer.detect_wavefront(&field).unwrap();
        assert_eq!(analysis.wavefront_type, WavefrontType::Plane);
    }

    #[test]
    fn test_plane_wave_detection() {
        let analyzer = WavefrontAnalyzer::new(0.001).unwrap();
        let field = Array3::ones((10, 10, 10));

        let is_plane = analyzer.detect_plane_wave(&field).unwrap();
        assert!(is_plane);
    }
}
