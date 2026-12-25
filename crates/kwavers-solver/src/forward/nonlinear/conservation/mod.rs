//! Conservation Diagnostics for Nonlinear Solvers
//!
//! This module implements conservation law monitoring and diagnostics for nonlinear
//! acoustic solvers (KZK, Westervelt, Kuznetsov equations). It provides real-time
//! tracking of energy, momentum, and mass conservation violations to ensure physical
//! correctness of numerical solutions.
//!
//! # Mathematical Foundation
//!
//! ## Energy Conservation (Acoustic)
//!
//! Total acoustic energy density:
//! ```text
//! E = E_kinetic + E_potential
//!   = (ρ₀/2)|u|² + p²/(2ρ₀c₀²)
//! ```
//!
//! Energy balance equation:
//! ```text
//! ∂E/∂t + ∇·S = -αE + Q_source
//! ```
//!
//! Where:
//! - S = p·u: Energy flux (acoustic Poynting vector)
//! - α: Absorption coefficient
//! - Q_source: External energy input
//!
//! ## Momentum Conservation
//!
//! Momentum density: ρu
//! ```text
//! ∂(ρu)/∂t + ∇·(ρu⊗u + pI) = f_body + f_viscous
//! ```
//!
//! ## Mass Conservation
//!
//! Continuity equation:
//! ```text
//! ∂ρ/∂t + ∇·(ρu) = S_mass
//! ```
//!
//! # Numerical Conservation
//!
//! For a well-posed numerical scheme, conservation errors should satisfy:
//! - Absolute error: |ΔE| < ε_abs (typically 10⁻⁸ per step)
//! - Relative error: |ΔE/E₀| < ε_rel (typically 10⁻⁶ cumulative)
//! - Rate: |dE/dt| should match analytical predictions
//!
//! # References
//!
//! - LeVeque (2002) "Finite Volume Methods for Hyperbolic Problems"
//! - Toro (2009) "Riemann Solvers and Numerical Methods"
//! - Hamilton & Blackstock (1998) "Nonlinear Acoustics"
//! - Pierce (1989) "Acoustics: An Introduction to Its Physical Principles"

use std::fmt;

/// Conservation law types being monitored
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonlinearConservationLaw {
    /// Energy conservation (kinetic + potential)
    Energy,
    /// Momentum conservation (x, y, z components)
    Momentum,
    /// Mass conservation (continuity)
    Mass,
}

impl fmt::Display for NonlinearConservationLaw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Energy => write!(f, "Energy"),
            Self::Momentum => write!(f, "Momentum"),
            Self::Mass => write!(f, "Mass"),
        }
    }
}

/// Conservation violation severity levels
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ViolationSeverity {
    /// Acceptable (within numerical tolerance)
    Acceptable,
    /// Warning (approaching tolerance limits)
    Warning,
    /// Error (exceeds acceptable tolerance)
    Error,
    /// Critical (solution likely invalid)
    Critical,
}

impl fmt::Display for ViolationSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Acceptable => write!(f, "ACCEPTABLE"),
            Self::Warning => write!(f, "WARNING"),
            Self::Error => write!(f, "ERROR"),
            Self::Critical => write!(f, "CRITICAL"),
        }
    }
}

/// Conservation diagnostic result
#[derive(Debug, Clone)]
pub struct ConservationDiagnostic {
    /// Conservation law being checked
    pub law: NonlinearConservationLaw,
    /// Initial value (reference)
    pub initial_value: f64,
    /// Current value
    pub current_value: f64,
    /// Absolute change: ΔQ = Q_current - Q_initial
    pub absolute_change: f64,
    /// Relative change: ΔQ/Q_initial
    pub relative_change: f64,
    /// Severity of violation
    pub severity: ViolationSeverity,
    /// Time step number
    pub step: usize,
    /// Simulation time
    pub time: f64,
}

/// Conservation tolerance parameters
#[derive(Debug, Clone, Copy)]
pub struct ConservationTolerances {
    /// Absolute tolerance for conservation errors
    pub absolute_tolerance: f64,
    /// Relative tolerance for conservation errors
    pub relative_tolerance: f64,
    /// Check interval (number of time steps)
    pub check_interval: usize,
}

/// Trait for conservation diagnostics in nonlinear solvers
pub trait ConservationDiagnostics {
    /// Calculate total acoustic energy
    ///
    /// For solvers with velocity tracking (`tracks_kinetic_energy() == true`):
    /// E = ∫∫∫ [ρ₀/2 |u|² + p²/(2ρ₀c₀²)] dV
    ///
    /// For pressure-only solvers (`tracks_kinetic_energy() == false`), this
    /// returns potential energy only (`∫∫∫ p²/(2ρ₀c₀²) dV`), which is **not**
    /// conserved on its own (e.g. a lossless pulse released from rest converts
    /// 50% of its initial potential energy into kinetic energy; #1429).
    ///
    /// # Returns
    ///
    /// Total (or potential-only) energy in Joules
    fn calculate_total_energy(&self) -> f64;

    /// Returns `true` when the solver tracks (or models) the kinetic energy
    /// term `ρ₀/2 |u|²` in [`Self::calculate_total_energy`] and momentum in
    /// [`Self::calculate_total_momentum`].
    ///
    /// Pressure-only formulations return `false` so
    /// [`Self::check_all_conservation`] skips the non-conserved potential-only
    /// energy check and unavailable momentum check (#1429).
    fn tracks_kinetic_energy(&self) -> bool {
        true
    }

    /// Calculate total momentum
    ///
    /// P = ∫∫∫ ρ₀ u dV
    ///
    /// # Returns
    ///
    /// Total momentum (Px, Py, Pz) in kg·m/s
    fn calculate_total_momentum(&self) -> (f64, f64, f64);

    /// Calculate total mass
    ///
    /// M = ∫∫∫ ρ dV
    ///
    /// # Returns
    ///
    /// Total mass in kg
    fn calculate_total_mass(&self) -> f64;

    /// Check energy conservation
    ///
    /// Compares current energy to initial reference value.
    fn check_energy_conservation(
        &self,
        initial_energy: f64,
        step: usize,
        time: f64,
        tolerances: &ConservationTolerances,
    ) -> ConservationDiagnostic {
        let current_energy = self.calculate_total_energy();
        ConservationDiagnostic::new(
            NonlinearConservationLaw::Energy,
            initial_energy,
            current_energy,
            step,
            time,
            tolerances,
        )
    }

    /// Check all conservation laws
    ///
    /// Returns diagnostics for energy, momentum, and mass conservation.
    /// For pressure-only solvers (`tracks_kinetic_energy() == false`), only
    /// mass conservation is checked because potential energy alone is not
    /// conserved and vector particle velocity is unavailable (#1429).
    fn check_all_conservation(
        &self,
        initial_energy: f64,
        initial_momentum: (f64, f64, f64),
        initial_mass: f64,
        step: usize,
        time: f64,
        tolerances: &ConservationTolerances,
    ) -> Vec<ConservationDiagnostic> {
        let mut diagnostics = Vec::new();

        if self.tracks_kinetic_energy() {
            diagnostics.push(self.check_energy_conservation(
                initial_energy,
                step,
                time,
                tolerances,
            ));

            let current_momentum = self.calculate_total_momentum();
            let initial_momentum_mag = initial_momentum
                .2
                .mul_add(
                    initial_momentum.2,
                    initial_momentum
                        .1
                        .mul_add(initial_momentum.1, initial_momentum.0.powi(2)),
                )
                .sqrt();
            let current_momentum_mag = current_momentum
                .2
                .mul_add(
                    current_momentum.2,
                    current_momentum
                        .1
                        .mul_add(current_momentum.1, current_momentum.0.powi(2)),
                )
                .sqrt();
            diagnostics.push(ConservationDiagnostic::new(
                NonlinearConservationLaw::Momentum,
                initial_momentum_mag,
                current_momentum_mag,
                step,
                time,
                tolerances,
            ));
        }

        let current_mass = self.calculate_total_mass();
        diagnostics.push(ConservationDiagnostic::new(
            NonlinearConservationLaw::Mass,
            initial_mass,
            current_mass,
            step,
            time,
            tolerances,
        ));

        diagnostics
    }
}

/// Conservation tracking state
#[derive(Debug, Clone)]
pub struct ConservationTracker {
    /// Initial energy (reference)
    pub initial_energy: f64,
    /// Initial momentum (reference)
    pub initial_momentum: (f64, f64, f64),
    /// Initial mass (reference)
    pub initial_mass: f64,
    /// History of diagnostics
    pub history: Vec<ConservationDiagnostic>,
    /// Tolerance settings
    pub tolerances: ConservationTolerances,
    /// Maximum violation severity encountered
    pub max_severity: ViolationSeverity,
}

/// Conservation summary statistics
#[derive(Debug, Clone)]
pub struct ConservationSummary {
    /// Total number of conservation checks performed
    pub total_checks: usize,
    /// Maximum violation severity encountered
    pub max_severity: ViolationSeverity,
    /// Maximum energy conservation error (relative)
    pub max_energy_error: f64,
    /// Final energy conservation error (relative)
    pub final_energy_error: f64,
}

impl fmt::Display for ConservationSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Conservation Summary: {} checks, Max severity: {}, Max energy error: {:.2e}%, Final energy error: {:.2e}%",
            self.total_checks,
            self.max_severity,
            self.max_energy_error * 100.0,
            self.final_energy_error * 100.0
        )
    }
}

/// Compute the linear acoustic potential-energy integral
/// `E_pot = ∫∫∫ p² / (2 ρ₀ c₀²) dV` using a single contiguous pass.
///
/// Note: pressure-only formulations (Westervelt, Kuznetsov) do not track the
/// vector particle velocity `u`, so this is the potential-energy component
/// only (not total kinetic + potential energy).
#[inline]
pub(crate) fn potential_energy_integral(
    pressure: &leto::Array3<f64>,
    rho0: f64,
    c0: f64,
    dv: f64,
) -> f64 {
    let scale = dv / (2.0 * rho0 * c0 * c0);
    pressure.iter().map(|&p| p * p).sum::<f64>() * scale
}

/// Compute the linearized acoustic mass integral
/// `M = ∫∫∫ ρ₀ (1 + p / (ρ₀ c₀²)) dV` using a single contiguous pass.
#[inline]
pub(crate) fn acoustic_mass_integral(
    pressure: &leto::Array3<f64>,
    rho0: f64,
    c0: f64,
    dv: f64,
) -> f64 {
    let inv_bulk = 1.0 / (rho0 * c0 * c0);
    let mass_scale = rho0 * dv;
    pressure
        .iter()
        .map(|&p| p.mul_add(inv_bulk, 1.0))
        .sum::<f64>()
        * mass_scale
}

mod diagnostic;
pub mod energy;
#[cfg(test)]
mod tests;
mod tolerances;
mod tracker;
