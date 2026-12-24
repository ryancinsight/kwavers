//! Spectral Solver Configuration
//!
//! This module contains all configuration structures and enums for the generalized
//! spectral solver.

use super::numerics::spectral_correction::SpectralCorrectionConfig;
use leto::Array3;
use serde::{Deserialize, Serialize};

use kwavers_boundary::{CPMLConfig, DomainPmlConfig};
use kwavers_core::error::{KwaversError, KwaversResult};
pub use kwavers_math::fft::ReferenceSoundSpeed;

/// Whether a power-law absorption carries its causal dispersion term.
///
/// Mirrors k-Wave's `medium.alpha_mode`: `Causal` is k-Wave's default
/// (Treeby & Cox 2010, Eqs. 19–20, with `η ∝ tan(πy/2)`), and `Omitted` is
/// `alpha_mode = 'no_dispersion'`, which keeps the absorption term `τ` and
/// drops `η`. `η` diverges as `y → 1`, so the causal form rejects `y = 1` and
/// distorts the phase speed near it; tissues tabulated with `y ≈ 1` use
/// `Omitted`, exactly as k-Wave requires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PowerLawDispersion {
    /// Absorption with its Kramers–Kronig dispersion (k-Wave default).
    #[default]
    Causal,
    /// Absorption without dispersion (k-Wave `alpha_mode = 'no_dispersion'`).
    Omitted,
}

/// Compatibility modes for the spectral solver
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatibilityMode {
    /// Optimal mode using latest literature approaches (default)
    Optimal,
    /// Reference parity mode (legacy compatibility)
    Reference,
}

/// Governing-equation and time-propagation choice for Fourier acoustic solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KSpaceMethod {
    /// Coupled first-order pressure, density and particle-velocity system.
    /// Uses the k-space temporal correction when enabled; disabling it gives
    /// conventional Fourier PSTD. This is the general heterogeneous solver.
    #[serde(alias = "StandardPSTD")]
    KSpaceFirstOrder,
    /// Second-order scalar pressure cosine recurrence. Exact modal evolution
    /// only for the homogeneous linear lossless source-free periodic problem.
    /// Sources, absorption and boundaries need separate qualification.
    /// Not equivalent to all capabilities of k-Wave's kspaceSecondOrder.
    #[serde(alias = "FullKSpace")]
    KSpaceSecondOrder,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum BoundaryConfig {
    /// Perfectly Matched Layer
    PML(DomainPmlConfig),
    /// Convolutional Perfectly Matched Layer
    CPML(CPMLConfig),
    /// No absorbing boundary
    None,
}

impl Default for BoundaryConfig {
    fn default() -> Self {
        Self::CPML(CPMLConfig::default())
    }
}

/// Configuration for the generalized PSTD solver
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PSTDConfig {
    /// Number of time steps
    pub nt: usize,
    /// Time step size (s)
    pub dt: f64,
    /// Compatibility mode for solver logic
    pub compatibility_mode: CompatibilityMode,
    /// Spectral (k-space) correction configuration
    pub spectral_correction: SpectralCorrectionConfig,
    /// Absorption mode
    pub absorption_mode: AbsorptionMode,
    /// Dispersion of a power-law absorption (k-Wave `alpha_mode`); read only
    /// when `absorption_mode` is `PowerLaw`.
    #[serde(default)]
    pub power_law_dispersion: PowerLawDispersion,
    /// Enable nonlinear acoustics
    pub nonlinearity: bool,
    /// Boundary condition configuration
    pub boundary: BoundaryConfig,
    /// Data recording options
    pub sensor_mask: Option<Array3<bool>>,
    /// Perfectly matched layer inside domain
    pub pml_inside: bool,
    /// Smooth source terms
    pub smooth_sources: bool,
    /// Anti-aliasing filter configuration
    pub anti_aliasing: AntiAliasingConfig,
    /// Governing-equation and time-propagation method
    pub kspace_method: KSpaceMethod,
    /// Spatial coordinate geometry (Cartesian 3-D or axisymmetric cylindrical).
    pub geometry: SolverGeometry,
    /// Reference sound speed `c_ref` of the κ correction, the C-PML profile
    /// and the source scaling (k-Wave `medium.sound_speed_ref`); the default
    /// is the maximum of `c0`, the same policy FDTD defaults to (#1865).
    #[serde(default)]
    pub reference_sound_speed: ReferenceSoundSpeed,
}

impl PSTDConfig {
    /// Refuse a time step that is zero, negative or not finite.
    ///
    /// `PSTDSolver::new` builds the k-space correction and the CPML profiles
    /// from `dt`, and each step advances the fields by `dt`.
    ///
    /// # Errors
    ///
    /// [`KwaversError::InvalidInput`] naming the value.
    pub(crate) fn validate_time_step(&self) -> KwaversResult<()> {
        if self.dt.is_finite() && self.dt > 0.0 {
            Ok(())
        } else {
            Err(KwaversError::InvalidInput(format!(
                "PSTDConfig.dt must be finite and positive; got {}",
                self.dt
            )))
        }
    }
}

impl Default for PSTDConfig {
    fn default() -> Self {
        Self {
            nt: 1000,
            dt: 1e-7, // 100 ns default time step
            compatibility_mode: CompatibilityMode::Optimal,
            spectral_correction: SpectralCorrectionConfig::default(),
            absorption_mode: AbsorptionMode::Lossless,
            power_law_dispersion: PowerLawDispersion::Causal,
            nonlinearity: false,
            boundary: BoundaryConfig::default(),
            sensor_mask: None,
            pml_inside: true,
            smooth_sources: true,
            anti_aliasing: AntiAliasingConfig::default(),
            kspace_method: KSpaceMethod::KSpaceFirstOrder,
            geometry: SolverGeometry::Cartesian3D,
            reference_sound_speed: ReferenceSoundSpeed::Max,
        }
    }
}

/// Anti-aliasing filter configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AntiAliasingConfig {
    /// Enable anti-aliasing filter
    pub enabled: bool,
    /// Cutoff frequency as fraction of Nyquist (0.0 to 1.0)
    pub cutoff: f64,
    /// Filter order/steepness
    pub order: u32,
}

impl Default for AntiAliasingConfig {
    fn default() -> Self {
        Self {
            // Disabled by default: k-Wave does not apply a per-step spatial
            // anti-aliasing filter for linear simulations. Enable only for
            // nonlinear simulations where high-k aliasing causes instability.
            enabled: false,
            cutoff: 0.95,
            order: 8,
        }
    }
}

use crate::geometry::SolverGeometry;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;

#[cfg(test)]
mod method_selection_tests {
    use super::KSpaceMethod;

    #[test]
    fn canonical_method_names_and_serialized_migration() {
        for (method, canonical, previous) in [
            (
                KSpaceMethod::KSpaceFirstOrder,
                "\"KSpaceFirstOrder\"",
                "\"StandardPSTD\"",
            ),
            (
                KSpaceMethod::KSpaceSecondOrder,
                "\"KSpaceSecondOrder\"",
                "\"FullKSpace\"",
            ),
        ] {
            assert_eq!(serde_json::to_string(&method).unwrap(), canonical);
            assert_eq!(
                serde_json::from_str::<KSpaceMethod>(canonical).unwrap(),
                method
            );
            assert_eq!(
                serde_json::from_str::<KSpaceMethod>(previous).unwrap(),
                method
            );
        }
        assert!(serde_json::from_str::<KSpaceMethod>("\"Hybrid\"").is_err());
    }
}
