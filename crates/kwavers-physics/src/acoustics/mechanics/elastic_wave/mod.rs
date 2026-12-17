//! Elastic wave propagation module
//!
//! This module implements elastic wave physics in heterogeneous media,
//! following SOLID/CUPID principles with proper domain separation.

pub mod fields;
pub mod metrics;
pub mod mode_conversion;
pub mod parameters;
pub mod properties;
pub mod spectral_fields;
#[cfg(test)]
mod tests;

use kwavers_core::error::{KwaversResult, PhysicsError};
use kwavers_grid::Grid;
use kwavers_math::fft::KSpaceCalculator;
use kwavers_medium::Medium;

use leto::{Array3, Array4};
use metrics::ElasticWaveMetrics;
use properties::AnisotropicElasticProperties;

#[derive(Debug, Clone)]
pub enum ElasticBodyForceConfig {
    GaussianImpulse {
        center_m: [f64; 3],
        sigma_m: [f64; 3],
        direction: [f64; 3],
        t0_s: f64,
        sigma_t_s: f64,
        impulse_n_per_m3_s: f64,
    },
}

/// Core elastic wave solver implementing spectral methods
/// Follows SOLID principles with clear separation of concerns
#[derive(Debug, Clone)]
pub struct ElasticWave {
    pub kx: Array3<f64>,
    pub ky: Array3<f64>,
    pub kz: Array3<f64>,
    pub metrics: ElasticWaveMetrics,
    pub is_anisotropic: bool,
    pub anisotropic_properties: Option<AnisotropicElasticProperties>,
    /// Mode conversion configuration
    pub mode_conversion: Option<mode_conversion::ModeConversionConfig>,
    /// Viscoelastic damping configuration
    pub viscoelastic: Option<mode_conversion::ViscoelasticConfig>,
    /// Material stiffness tensors (spatially varying)
    pub stiffness_tensors: Option<Array4<f64>>,
    /// Interface detection mask
    pub interface_mask: Option<Array3<bool>>,
}

impl ElasticWave {
    /// Create a new elastic wave solver
    /// Follows GRASP Creator principle
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(grid: &Grid) -> KwaversResult<Self> {
        let (nx, ny, nz) = grid.dimensions();
        let (dx, dy, dz) = grid.spacing();

        // Validate grid dimensions
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(PhysicsError::InvalidParameter {
                parameter: "ElasticWave".to_owned(),
                value: 0.0,
                reason: "Grid dimensions must be positive".to_owned(),
            }
            .into());
        }

        if dx <= 0.0 || dy <= 0.0 || dz <= 0.0 {
            return Err(PhysicsError::InvalidParameter {
                parameter: "ElasticWave".to_owned(),
                value: dx.min(dy).min(dz),
                reason: "Grid spacing must be positive".to_owned(),
            }
            .into());
        }

        // Create wavenumber arrays
        let kx = KSpaceCalculator::generate_k_axis(nx, dx);
        let ky = KSpaceCalculator::generate_k_axis(ny, dy);
        let kz = KSpaceCalculator::generate_k_axis(nz, dz);

        Ok(Self {
            kx,
            ky,
            kz,
            metrics: ElasticWaveMetrics::new(),
            is_anisotropic: false,
            anisotropic_properties: None,
            mode_conversion: None,
            viscoelastic: None,
            stiffness_tensors: None,
            interface_mask: None,
        })
    }

    /// Enable anisotropic mode with given properties
    pub fn set_anisotropic(&mut self, properties: AnisotropicElasticProperties) {
        self.is_anisotropic = true;
        self.anisotropic_properties = Some(properties);
    }

    /// Enable mode conversion at interfaces
    pub fn enable_mode_conversion(&mut self, config: mode_conversion::ModeConversionConfig) {
        self.mode_conversion = Some(config);
    }

    /// Enable viscoelastic damping
    pub fn enable_viscoelastic(&mut self, config: mode_conversion::ViscoelasticConfig) {
        self.viscoelastic = Some(config);
    }

    /// Set spatially varying stiffness tensors
    pub fn set_stiffness_tensors(&mut self, tensors: Array4<f64>) {
        self.stiffness_tensors = Some(tensors);
    }

    /// Detect interfaces based on material property jumps
    pub fn detect_interfaces(&mut self, medium: &dyn Medium, grid: &Grid, threshold: f64) {
        let (nx, ny, nz) = grid.dimensions();
        let mut mask = grid.array_fill(false);

        // Detect interfaces based on density jumps
        for k in 1..nz - 1 {
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let center = medium.density(i, j, k).into_base();

                    // Check neighbors
                    let neighbors = [
                        medium.density(i + 1, j, k).into_base(),
                        medium.density(i.saturating_sub(1), j, k).into_base(),
                        medium.density(i, j + 1, k).into_base(),
                        medium.density(i, j.saturating_sub(1), k).into_base(),
                        medium.density(i, j, k + 1).into_base(),
                        medium.density(i, j, k.saturating_sub(1)).into_base(),
                    ];

                    // Check for significant jumps
                    for &neighbor in &neighbors {
                        if (neighbor - center).abs() / center > threshold {
                            mask[[i, j, k]] = true;
                            break;
                        }
                    }
                }
            }
        }

        self.interface_mask = Some(mask);
    }

    /// Get current metrics
    #[must_use]
    pub fn metrics(&self) -> &ElasticWaveMetrics {
        &self.metrics
    }

    /// Reset metrics
    pub fn reset_metrics(&mut self) {
        self.metrics.reset();
    }
}
