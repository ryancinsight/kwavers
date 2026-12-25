//! `ConservationDiagnostics` trait impl for the Westervelt FDTD solver.
//!
//! ## Acoustic energy
//!
//! Total acoustic potential energy density (Hamilton & Blackstock 1998 §1.3):
//!
//! ```text
//! e(x) = p²(x) / (2·ρ₀·c₀²)    [J m⁻³]
//! E = ∫∫∫ e(x) dV              `J`
//! ```
//!
//! Kinetic energy is not tracked here because the Westervelt FDTD stores only
//! the scalar pressure field. The potential-energy proxy is sufficient for
//! detecting non-physical growth (instability) or excessive decay (over-damping).
//!
//! ## Acoustic momentum
//!
//! Linear-acoustic momentum density `g = ρ₀·u` where `u ≈ ∇Ψ` and `Ψ` is the
//! velocity potential. From the linearized momentum equation `ρ₀·∂u/∂t = −∇p`,
//! the time-integrated gradient gives `ρ₀·u ≈ −∫∇p dt`. For a single time step,
//! the central-difference estimate of `u` at the current instant is
//! `u ≈ ∇Ψ ≈ (1/ρ₀)·∇p / (iω)` (frequency domain). Here we track the
//! instantaneous pressure-gradient components as a proxy for detecting asymmetric
//! wave distortion.
//!
//! ## Acoustic mass perturbation
//!
//! From the linear equation of state `p = c₀²·ρ′` where `ρ′ = ρ − ρ₀`:
//! ```text
//! ρ′(x) = p(x) / c₀²
//! M′ = ∫∫∫ ρ′(x) dV = (1/c₀²) ∫∫∫ p(x) dV
//! ```
//!
//! For a closed domain `M′` should vanish at all times (mass conservation).
//!
//! ## Parallelism
//!
//! All three integrals use Moirai indexed reductions to amortize summation cost
//! on large 3D grids while keeping the solver on the Atlas execution provider.

use super::WesterveltFdtd;
use crate::forward::nonlinear::conservation::{
    acoustic_mass_integral, potential_energy_integral, ConservationDiagnostics,
};

impl ConservationDiagnostics for WesterveltFdtd {
    /// Total acoustic potential energy `E = ∫ p²/(2ρ₀c₀²) dV`.
    fn calculate_total_energy(&self) -> f64 {
        let dv = self.grid.dx * self.grid.dy * self.grid.dz;
        potential_energy_integral(
            &self.pressure,
            self.medium_properties.rho0,
            self.medium_properties.c0,
            dv,
        )
    }

    /// Acoustic momentum is unavailable in pressure-only Westervelt FDTD
    /// (the former `∫ ρ₀·∇p dV` proxy telescoped to ≈0 and was not momentum; #1429).
    fn calculate_total_momentum(&self) -> (f64, f64, f64) {
        (0.0, 0.0, 0.0)
    }

    /// Acoustic mass `M = ∫ (ρ₀ + p/c₀²) dV`.
    fn calculate_total_mass(&self) -> f64 {
        let dv = self.grid.dx * self.grid.dy * self.grid.dz;
        acoustic_mass_integral(
            &self.pressure,
            self.medium_properties.rho0,
            self.medium_properties.c0,
            dv,
        )
    }
}
