#![doc = include_str!("../README.md")]

use kwavers_core::error::KwaversResult;
use kwavers_core::ComponentBase;
use kwavers_grid::Grid;
use leto::Array1;
use leto::{Array3, ArrayViewMut3};
use std::any::Any;

pub mod bem;
pub mod coupling;
pub mod cpml;
pub mod fem;
pub mod field_updater;
pub mod periodic;
pub mod pml;
pub mod smoothing;
pub mod traits;
pub mod types;
mod validation;
pub mod zero_state;

pub use bem::{BemBoundaryCondition, BemBoundaryManager};
pub use coupling::{
    AdaptiveBoundary, BoundaryMultiPhysicsInterface, ImpedanceBoundary, MaterialInterface,
    SchwarzBoundary,
};
pub use fem::{BoundaryMassScheme, FemBoundaryCondition, FemBoundaryFace, FemBoundaryManager};
pub use field_updater::{FieldUpdater, GradientFieldUpdater};
pub use periodic::{PeriodicBoundaryCondition, PeriodicConfig};
pub use traits::{
    AbsorbingBoundary, BoundaryCondition, BoundaryDirections, BoundaryDomain, BoundaryFieldType,
    BoundaryLayer, BoundaryLayerManager, PeriodicBoundary, ReflectiveBoundary,
};
pub use types::BoundaryType;
pub use types::{
    BoundaryFace, BoundarySpec, DomainAcousticBoundaryType, ElasticBoundaryType,
    ElectromagneticBoundaryType, FaceBoundaryComponent,
};

/// Precomputed per-index PML damping factors for the CPML split-field formulation.
///
/// Both velocity (staggered-sigma) and density (collocated-sigma) sets are provided.
/// Each `vel_*`i`` = `exp(-σ_sg`i` · Δt/2)` and `den_*`i`` = `exp(-σ`i` · Δt/2)`.
///
/// The fused update `u = pml · (pml · u_old − (Δt/ρ) · grad_p)` requires only
/// O(N) multiplications per step instead of O(N) transcendental evaluations.
#[derive(Debug, Clone)]
pub struct PmlExpFactors {
    /// `exp(-σ_x_sgx`i` · Δt/2)` — staggered-grid PML factor for `ux`.
    pub vel_x: Array1<f64>,
    /// `exp(-σ_y_sgy`J` · Δt/2)` — staggered-grid PML factor for `uy`.
    pub vel_y: Array1<f64>,
    /// `exp(-σ_z_sgz`K` · Δt/2)` — staggered-grid PML factor for `uz`.
    pub vel_z: Array1<f64>,
    /// `exp(-σ_x`i` · Δt/2)` — collocated PML factor for `rhox`.
    pub den_x: Array1<f64>,
    /// `exp(-σ_y`J` · Δt/2)` — collocated PML factor for `rhoy`.
    pub den_y: Array1<f64>,
    /// `exp(-σ_z`K` · Δt/2)` — collocated PML factor for `rhoz`.
    pub den_z: Array1<f64>,
}

/// Trait for runtime boundary condition implementations.
///
/// ## Multi-physics note
/// Kwavers supports optics in addition to acoustics. The runtime boundary trait
/// therefore includes `apply_light(...)` for fluence/fluence-rate boundary handling.
// dyn: used as `Box<dyn Boundary>` (open, plugin-extensible implementor set --
// the plugin-based solver supplies its own). Per the zero-cost policy
// (ADR 012) this is a sanctioned dynamic-dispatch boundary: boundary
// application runs once per timestep per boundary, never per-cell.
pub trait Boundary: ComponentBase {
    /// Downcast support for boundary-specific logic in solver internals.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Applies boundary conditions to the acoustic field in spatial domain.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_acoustic(
        &mut self,
        field: ArrayViewMut3<f64>,
        grid: &Grid,
        time_step: usize,
    ) -> KwaversResult<()>;

    /// Applies boundary conditions to the acoustic field in frequency domain (k-space).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_acoustic_freq(
        &mut self,
        field: &mut Array3<kwavers_math::fft::Complex64>,
        grid: &Grid,
        time_step: usize,
    ) -> KwaversResult<()>;

    /// Applies boundary conditions to the acoustic field with a scaling factor.
    ///
    /// Default implementation applies regular boundary conditions.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_acoustic_with_factor(
        &mut self,
        field: ArrayViewMut3<f64>,
        grid: &Grid,
        time_step: usize,
        _factor: f64,
    ) -> KwaversResult<()> {
        self.apply_acoustic(field, grid, time_step)
    }

    /// Applies directional (split-field) PML damping to a single field component.
    ///
    /// `axis` selects which PML profile is applied:
    /// - 0 → x-direction sigma only (for ux, rhox)
    /// - 1 → y-direction sigma only (for uy, rhoy)
    /// - 2 → z-direction sigma only (for uz, rhoz)
    ///
    /// This is required for the PSTD split-density formulation to match k-Wave's
    /// per-direction PML: `rho_x *= pml_x`, `rho_y *= pml_y`, `rho_z *= pml_z`.
    ///
    /// Default implementation falls back to the full (all-direction) apply_acoustic.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_acoustic_directional(
        &mut self,
        field: ArrayViewMut3<f64>,
        grid: &Grid,
        time_step: usize,
        _axis: usize,
    ) -> KwaversResult<()> {
        self.apply_acoustic(field, grid, time_step)
    }

    /// Applies directional PML damping to a velocity component using the staggered-grid
    /// sigma profile.
    ///
    /// Velocity fields in k-Wave are staggered by half a grid cell relative to pressure/density.
    /// K-Wave therefore uses a separate `pml_x_sgx` / `pml_y_sgy` / `pml_z_sgz` array computed
    /// at the half-cell-shifted positions. This produces a slightly different (generally smaller)
    /// sigma at PML boundary cells, particularly at the deepest left-PML cell where the
    /// staggered sigma is `(pml_size − 0.5)⁴ / pml_size⁴` rather than `1`.
    ///
    /// Using the same non-staggered sigma for velocity as for density causes systematic
    /// over-damping of velocity by ≈ 20% at the deepest cell, which propagates to a
    /// ≈ 20% amplitude error at the sensor.
    ///
    /// Default: falls back to `apply_acoustic_directional` (non-staggered), which is exact
    /// for boundaries that do not distinguish collocated from staggered fields.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_velocity_pml_directional(
        &mut self,
        field: ArrayViewMut3<f64>,
        grid: &Grid,
        time_step: usize,
        axis: usize,
    ) -> KwaversResult<()> {
        self.apply_acoustic_directional(field, grid, time_step, axis)
    }

    /// Return precomputed per-index PML damping factors for use in fused updates.
    ///
    /// Returns `Some(PmlExpFactors)` for CPML boundaries that precompute
    /// `exp(-σ·Δt/2)` arrays at construction.  Returns `None` for all other
    /// boundary kinds; callers must fall back to `apply_acoustic_directional` /
    /// `apply_velocity_pml_directional` in that case.
    ///
    /// The returned arrays are owned clones (one allocation at solver construction
    /// time); no allocation occurs per step when the fused path is active.
    fn pml_exp_factors_owned(&self) -> Option<PmlExpFactors> {
        None
    }

    /// Applies boundary conditions to the light fluence rate field (spatial domain).
    fn apply_light(&mut self, field: ArrayViewMut3<f64>, grid: &Grid, time_step: usize);

    /// Reset any accumulated boundary-layer memory so a solver can be reused cleanly.
    fn reset(&mut self) {}
}

// Time-domain boundary conditions (FDTD, PSTD)
pub use cpml::{CPMLBoundary, CPMLConfig, PerDimensionAlpha, PerDimensionPML};
pub use pml::{DomainPMLBoundary, DomainPmlConfig};
pub use smoothing::{BoundarySmoothing, BoundarySmoothingConfig, SmoothingMethod};
pub use zero_state::{ZeroStateConfig, ZeroStateLayer};
