//! Core FDTD solver implementation
//!
//! # Theorem: Yee (1966) Staggered-Grid FDTD for Acoustic Waves
//!
//! The linearized Euler equations for acoustic wave propagation are:
//! ```text
//!   ρ₀ ∂u/∂t = −∇p                       (momentum conservation)
//!   ∂p/∂t    = −ρ₀c₀² ∇·u                (mass conservation + EOS)
//! ```
//!
//! Yee's staggered-grid FDTD discretizes these in a leapfrog (velocity–pressure)
//! update order. Pressure lives at integer time steps `t^n = nΔt`; velocity
//! at half-integer steps `t^{n+½} = (n+½)Δt`:
//!
//! ```text
//!   u^{n+½} = u^{n−½} − (Δt/ρ₀) · ∇p^n             [velocity update]
//!   p^{n+1} = p^n     − ρ₀c₀²Δt · ∇·u^{n+½}        [pressure update]
//! ```
//!
//! Spatial derivatives use centered finite differences on a staggered Cartesian grid:
//! pressure at cell centers `(i, j, k)`, velocity components at half-shifted faces
//! `(i+½, j, k)`, `(i, j+½, k)`, `(i, j, k+½)`.
//!
//! ## Stability: CFL Condition
//!
//! The FDTD scheme is stable only when the Courant-Friedrichs-Lewy (CFL) condition is met:
//! ```text
//!   c₀ · Δt · √(1/Δx² + 1/Δy² + 1/Δz²) ≤ 1
//! ```
//! In 3D with uniform spacing Δx = Δy = Δz:
//! ```text
//!   Δt_max = Δx / (c₀ · √3) ≈ 0.577 · Δx / c₀
//! ```
//! CFL safety factor 0.95 is applied by default.
//!
//! ## Spatial Accuracy
//!
//! | Stencil order | Accuracy | PPW required |
//! |---------------|----------|--------------|
//! | 2nd           | O(Δx²)   | ~10          |
//! | 4th (default) | O(Δx⁴)   | ~5           |
//! | 6th           | O(Δx⁶)   | ~4           |
//! | 8th           | O(Δx⁸)   | ~3           |
//!
//! Orders 2–8 are available on the staggered path through
//! `leto_ops::StaggeredLeapfrog3D`; the collocated path keeps 2–6, the range its
//! CFL table covers.
//!
//! PPW = points per wavelength at the maximum frequency of interest.
//!
//! ## Boundary Conditions
//!
//! Absorbing boundaries use CPML (Convolutional PML, Roden & Gedney 2000).
//! See `domain/boundary/cpml/` for the recursive-convolution memory update.
//!
//! ## Module layout
//!
//! - the collocated derivative is `SummationByPartsOperator` from kwavers-math, used by the
//!   leapfrog; see its module docs for why the general central difference is
//!   not usable here.
//! - `construction`: `new` constructor — material precomputation, source
//!   scaling, k-space ops, scratch-buffer pre-allocation.
//! - `stepping`: Yee leapfrog `step_forward`, debug-only NaN scans.
//! - `sources`: dynamic pressure / velocity source dispatch and
//!   `add_source_arc` injection-mode classification.
//! - `accessors`: GPU accelerator hookup, CPML enable, CFL helpers,
//!   metrics, sensor data extraction, orchestrated run loop.
//! - `gpu_accelerator`: external GPU-backend trait surface.
//! - `interface`: `solver::interface::Solver` trait bridge.
//!
//! ## References
//! - Yee, K.S. (1966). Numerical solution of initial boundary value problems
//!   involving Maxwell's equations in isotropic media.
//!   IEEE Trans. Antennas Propag. 14(3), 302–307.
//! - Taflove, A. & Hagness, S.C. (2005). Computational Electrodynamics:
//!   The Finite-Difference Time-Domain Method, 3rd ed. Artech House.
//! - Virieux, J. (1986). P-SV wave propagation in heterogeneous media:
//!   Velocity-stress finite-difference method. Geophysics 51(4), 889–901.

mod accessors;
mod construction;
mod gpu_accelerator;
mod interface;
mod sources;
mod stepping;
#[cfg(test)]
mod tests;
mod time_contract;

pub use gpu_accelerator::FdtdGpuAccelerator;
pub(crate) use kwavers_math::numerics::operators::differential::summation_by_parts::SummationByPartsOperator;

use kwavers_boundary::cpml::CPMLBoundary;
use kwavers_grid::Grid;
use kwavers_source::{Source, SourceInjectionMode};
use leto::Array3;
use leto_ops::StaggeredLeapfrog3D;
use std::sync::Arc;

use super::config::FdtdConfig;
use super::kspace_correction::KSpaceFdtdOperators;
use super::source_handler::SourceHandler;
use kwavers_receiver::recorder::simple::SensorRecorder;

/// FDTD solver for acoustic wave propagation
///
/// Supports both linear and nonlinear (Westervelt) wave propagation, CPML absorbing
/// boundaries, staggered-grid spatial operators (2nd / 4th / 6th order), and optional
/// AVX-512 SIMD pressure update kernels.
///
/// `FdtdConfig::enable_nonlinear` enables the first-order Westervelt pressure
/// correction from the change in squared pressure over each sub-step.
///
/// Reference: Westervelt (1963), Hamilton & Blackstock (1998) Ch. 4.
pub struct GenericFdtdSolver<T> {
    /// Configuration. Staggering, integration scheme and timestep are fixed
    /// by construction: stepping refuses a changed `dt` (#1762).
    pub config: FdtdConfig,
    time_contract: time_contract::TimeStepContract,
    /// Grid reference
    pub(crate) grid: Grid,
    /// Skew-symmetric collocated operator used by the leapfrog when the
    /// staggered grid is off; see `conservative_diff`.
    pub(crate) conservative_operator: SummationByPartsOperator,
    /// Staggered gradient/divergence pair, of the configured order. Its two
    /// halves are negative adjoints, which is what makes the leapfrog
    /// conserve energy (KW-SOL-081).
    pub(crate) leapfrog_operator: StaggeredLeapfrog3D<f64>,
    /// C-PML boundary (if enabled)
    pub(crate) cpml_boundary: Option<CPMLBoundary>,
    /// Spatial order enum (validated at construction)
    /// Configured spatial accuracy order (2, 4, 6, or 8 on the staggered
    /// path; 2, 4, or 6 collocated).
    pub(crate) spatial_order: usize,
    pub(crate) gpu_accelerator: Option<Arc<dyn FdtdGpuAccelerator>>,

    // Shared components for source handling and sensor recording
    pub(crate) source_handler: SourceHandler,
    pub(crate) dynamic_sources: Vec<(Arc<dyn Source>, Array3<f64>)>,
    pub(crate) source_injection_modes: Vec<SourceInjectionMode>,
    pub(crate) temporal_sources: Vec<Option<kwavers_source::PreparedChannels>>,
    pub(crate) boundary_samples: Vec<f64>,
    pub sensor_recorder: SensorRecorder,

    // State
    pub(crate) time_step_index: usize,

    // Wave Fields (p, ux, uy, uz)
    pub fields: kwavers_field::wave::WaveFields,

    /// Material fields sampled at construction (#1761). Every coefficient
    /// (`ρ₀c₀²`, staggered face densities, relaxation and nonlinear terms,
    /// source scaling) and the cached CFL bound are built from this one
    /// sample, and the collocated, spectral and GPU velocity updates read
    /// `ρ₀` from it, so it is not writable from outside the crate: an edit
    /// would mix two media and bypass the stability gate. Read it through
    /// [`GenericFdtdSolver::materials`]; construct a new solver for a new
    /// medium.
    pub(crate) materials: kwavers_medium::material_fields::GenericMaterialFields<T>,

    // Precomputed fields
    pub(crate) rho_c_squared: T,

    /// Relaxation absorption state, `None` for a lossless configuration.
    ///
    /// When present its unrelaxed modulus replaces `rho_c_squared` in the
    /// pressure update and its memory fields are advanced each step.
    pub(crate) absorption: Option<super::absorption::RelaxationAbsorption>,

    /// DRP derivative operator (Pinton 2026), `None` for the classical
    /// Taylor path. When present it replaces `leapfrog_operator` in the
    /// staggered gradient/divergence calls; the pair is an exact
    /// negative-adjoint pair, so the leapfrog's energy property is
    /// preserved.
    pub(crate) drp_operator: Option<super::drp_derivative::DrpDerivative>,

    /// SPLAT absorption state, `None` unless
    /// `FdtdAbsorption::Splat` is configured on a lossy medium. Carries
    /// no persistent full-grid fields; its filter is applied to the
    /// pressure after each staggered pressure update.
    pub(crate) splat_absorption: Option<super::absorption::SplatAbsorption>,

    // Nonlinear Westervelt fields
    pub(crate) p_prev: Option<T>,
    pub(crate) nl_scratch: Option<T>,
    pub(crate) nl_coeff: Option<T>,

    pub(crate) kspace_ops: Option<KSpaceFdtdOperators>,

    // Extracted Divergence terms
    pub(crate) dvx_scratch: T,
    pub(crate) dvy_scratch: T,
    pub(crate) divergence_scratch: T,

    /// Half-cell densities `½(ρ[i] + ρ[i+1])` on the three staggered velocity
    /// faces (the far face averaged with itself), computed once at
    /// construction: the staggered velocity update then zips slices instead
    /// of gathering a neighbour per component per step. Uniform density
    /// aliases the node tensor without allocating three grid-sized arrays.
    pub(crate) staggered_density: kwavers_medium::material_fields::StaggeredDensity<T>,
}

pub type FdtdSolver = GenericFdtdSolver<Array3<f64>>;

impl<T> GenericFdtdSolver<T> {
    /// The material fields the solver was constructed with, read-only.
    ///
    /// They are frozen at construction (#1761): the coefficients and the CFL
    /// bound are built from them, so they cannot be edited in place.
    ///
    /// ```compile_fail
    /// fn edit(solver: &mut kwavers_solver::fdtd::FdtdSolver) {
    ///     solver.materials.rho0.fill(0.1);
    /// }
    /// ```
    #[must_use]
    pub fn materials(&self) -> &kwavers_medium::material_fields::GenericMaterialFields<T> {
        &self.materials
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for GenericFdtdSolver<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenericFdtdSolver")
            .field("config", &self.config)
            .field("time_contract", &self.time_contract)
            .field("grid", &self.grid)
            .field("conservative_operator", &self.conservative_operator)
            .field("leapfrog_operator", &self.leapfrog_operator)
            .field("cpml_boundary", &self.cpml_boundary)
            .field("spatial_order", &self.spatial_order)
            .field(
                "gpu_accelerator",
                &self.gpu_accelerator.as_ref().map(|_| "GpuAccelerator"),
            )
            .field("source_handler", &self.source_handler)
            .field("dynamic_sources", &(self.dynamic_sources.len()))
            .field("source_injection_modes", &self.source_injection_modes)
            .field("temporal_sources", &self.temporal_sources.len())
            .field("boundary_samples", &self.boundary_samples.len())
            .field("sensor_recorder", &self.sensor_recorder)
            .field("time_step_index", &self.time_step_index)
            .field("fields", &self.fields)
            .field("materials", &self.materials)
            .field("rho_c_squared", &self.rho_c_squared)
            .field("absorption", &self.absorption)
            .field("drp_operator", &self.drp_operator)
            .field("splat_absorption", &self.splat_absorption)
            .field("p_prev", &self.p_prev)
            .field("nl_scratch", &self.nl_scratch)
            .field("nl_coeff", &self.nl_coeff)
            .field("kspace_ops", &self.kspace_ops)
            .field("dvx_scratch", &self.dvx_scratch)
            .field("dvy_scratch", &self.dvy_scratch)
            .field("divergence_scratch", &self.divergence_scratch)
            .field("staggered_density", &self.staggered_density)
            .finish()
    }
}
