//! # Heterogeneous Nucleation Models
//!
//! [PHASE-2: SPEC-DRIVEN IMPLEMENTATION]
//!
//! This module provides mathematical formulations for stiffness-coupled
//! heterogeneous cavitation nucleation. This is vital for simulating
//! targeted oncological treatments where circulating tumor cells (CTCs)
//! or solid tumors exhibit differential mechanical stiffness, thereby
//! altering the localized cavitation threshold.
//!
//! ## Mathematical Specifications
//!
//! ### Theorem: Stiffness-Coupled Classical Nucleation
//! The heterogeneous nucleation rate $J$ ($events \cdot m^{-3} \cdot s^{-1}$)
//! is defined by modifying the critical free energy barrier $\Delta G_c$
//! with an elasticity-dependent activation factor $f(E)$, where $E$ is the
//! local Young's modulus of the tissue:
//!
//! $$ J = J_0 \exp\left( - \frac{\Delta G_c f(E)}{k_B T} \right) $$
//!
//! where the uncoupled barrier is:
//! $$ \Delta G_c = \frac{16 \pi \gamma^3}{3 (P_v - P_l)^2} $$
//!
//! for local fluid pressure $P_l$ and vapor pressure $P_v$.
//!
//! ### Invariants
//! 1. Nucleation rate $J \ge 0.0$.
//! 2. Nucleation only occurs under tension ($P_l < P_v$).
//! 3. Asymptotic limit: if $P_l \ge P_v$, $J \to 0.0$.
//!
//! ## Literature
//! - Church, C. C. (2002). Spontaneous homogeneous nucleation, inertial cavitation and the tensile strength of water.

use kwavers_core::constants::fundamental::BOLTZMANN;

/// Trait defining the contract for calculating heterogeneous nucleation.
pub trait HeterogeneousNucleationModel {
    /// Mathematical floating-point type parameter.
    type Scalar;

    /// Calculates the instantaneous geometric and mechanical reduction factor $f(E)$.
    ///
    /// # Parameters
    /// - `youngs_modulus`: Elastic modulus $E$ of the specific tissue cell limit ($Pa$).
    ///
    /// # Returns
    /// Scaling parameter $f \in [0.0, 1.0]$.
    fn calculate_stiffness_factor(&self, youngs_modulus: Self::Scalar) -> Self::Scalar;

    /// Calculates the absolute bubble nucleation rate events per volume per second.
    ///
    /// # Parameters
    /// - `pressure`: Local absolute acoustic pressure $P_l$ ($Pa$).
    /// - `temperature`: Local tissue temperature $T$ ($K$).
    /// - `stiffness_factor`: Mechanical reduction factor $f$.
    ///
    /// # Returns
    /// Nucleation rate $J$.
    fn calculate_nucleation_rate(
        &self,
        pressure: Self::Scalar,
        temperature: Self::Scalar,
        stiffness_factor: Self::Scalar,
    ) -> Self::Scalar;
}

/// Stiffness-coupled classical heterogeneous nucleation model.
///
/// Provides generic implementation for variant-agnostic operation. The
/// Boltzmann constant `k_B` is sourced from the SSOT
/// [`kwavers_core::constants::fundamental::BOLTZMANN`] and is not a
/// configurable parameter — physical universal constants are not callable
/// inputs in this codebase.
#[derive(Debug, Clone)]
pub struct ClassicalHeterogeneousNucleation<T: std::fmt::Debug + Clone> {
    /// Surface tension $\gamma$ ($N/m$).
    pub surface_tension: T,
    /// Vapor pressure $P_v$ ($Pa$).
    pub vapor_pressure: T,
    /// Pre-exponential factor $J_0$ ($m^{-3} s^{-1}$).
    pub pre_exponential_factor: T,
    /// Reference stiffness $E_{ref}$ at (and above) which the stiffness
    /// factor reaches 1.0, the homogeneous-barrier limit.
    pub reference_stiffness: T,
}

impl<T: eunomia::FloatElement + std::fmt::Debug + Clone + std::ops::Neg<Output = T>>
    HeterogeneousNucleationModel for ClassicalHeterogeneousNucleation<T>
{
    type Scalar = T;

    #[inline(always)]
    fn calculate_stiffness_factor(&self, youngs_modulus: T) -> T {
        let one = T::ONE;
        let zero = T::ZERO;
        if youngs_modulus < zero {
            // A negative (invalid) modulus retains the homogeneous barrier.
            return one;
        }
        if youngs_modulus == zero {
            // Continuous zero-stiffness limit of the law for positive E.
            return zero;
        }

        // f(E) = min(1, (E/E_ref)²): as local cell stiffness increases, the
        // factor scales quadratically up to 1.0 (the homogeneous limit,
        // reached at E = E_ref). Tumor cells (lower stiffness) yield lower
        // factors, reducing the barrier ΔG_c·f(E) and increasing nucleation.
        let ratio = youngs_modulus / self.reference_stiffness;
        let factor = ratio * ratio;

        // Clamp to [0, 1] without trait missing issues
        if factor > one {
            one
        } else if factor < zero {
            zero
        } else {
            factor
        }
    }

    #[inline(always)]
    fn calculate_nucleation_rate(&self, pressure: T, temperature: T, stiffness_factor: T) -> T {
        let zero = T::ZERO;

        // Nucleation only occurs under negative acoustic pressure (tension)
        // pulling the fluid apart relative to vapor pressure.
        if pressure >= self.vapor_pressure {
            return zero;
        }

        // Classical Nucleation Theory geometric prefactor: 16π/3.
        // Sourced from std::f64::consts::PI to avoid drifting from the
        // canonical value via a hand-computed decimal literal.
        let sixteen_pi_over_three = T::from_f64(16.0 * std::f64::consts::PI / 3.0);
        let p_diff = self.vapor_pressure - pressure;

        let surface_tension_cubed =
            self.surface_tension * self.surface_tension * self.surface_tension;
        let p_diff_squared = p_diff * p_diff;

        // Prevent div by zero inherently covered by if check above but explicit
        if p_diff_squared <= zero {
            return zero;
        }

        let delta_g_c = (sixteen_pi_over_three * surface_tension_cubed) / p_diff_squared;

        let k_b = T::from_f64(BOLTZMANN);
        let k_t = k_b * temperature;
        if k_t <= zero {
            return zero;
        }

        let exponent = -(delta_g_c * stiffness_factor) / k_t;

        self.pre_exponential_factor * exponent.exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::thermodynamic::ROOM_TEMPERATURE_K;

    fn test_model() -> ClassicalHeterogeneousNucleation<f64> {
        use kwavers_core::constants::cavitation::{SURFACE_TENSION_WATER, VAPOR_PRESSURE_WATER};
        ClassicalHeterogeneousNucleation {
            surface_tension: SURFACE_TENSION_WATER,
            vapor_pressure: VAPOR_PRESSURE_WATER,
            pre_exponential_factor: 1.0e33,
            reference_stiffness: 1e5, // Nominal
        }
    }

    #[test]
    fn test_nucleation_tension_invariant() {
        let model = test_model();
        let temp = ROOM_TEMPERATURE_K;
        let factor = 1.0;

        // P_l > P_v => Positive/Compressive => Zero rate
        assert_eq!(model.calculate_nucleation_rate(100000.0, temp, factor), 0.0);

        // P_l = P_v => Zero rate
        assert_eq!(model.calculate_nucleation_rate(2330.0, temp, factor), 0.0);

        // Tension => Non-zero positive.
        //
        // At −1 MPa tension, the classical CNT barrier for water (γ = 0.072 N/m)
        // gives ΔG_c/k_BT ≈ 1.54×10⁶, which underflows to 0.0 in f64 (f64 minimum
        // representable exp argument ≈ −745). The invariant can only be verified
        // numerically at tensions where the barrier is comparable to k_BT.
        //
        // At −100 MPa (ΔP ≈ 10⁸ Pa):
        //   ΔG_c = 16π·γ³ / (3·ΔP²) ≈ 6.25×10⁻¹⁹ J
        //   ΔG_c / k_BT ≈ 154   →   exp(−154) ≈ 1.4×10⁻⁶⁷   (f64-representable)
        //   J ≈ J₀ · exp(−154) ≈ 1.4×10⁻³⁴ m⁻³ s⁻¹  > 0
        //
        // Reference: Church (2002) Eq. 7; physically accessible only at cavitation
        // inception in focused ultrasound — used here to validate code invariant.
        let rate = model.calculate_nucleation_rate(-1e8, temp, factor);
        assert!(
            rate > 0.0,
            "CNT rate at −100 MPa tension must be positive (got {rate:.3e})"
        );
    }

    #[test]
    fn test_negative_modulus_retains_homogeneous_barrier() {
        let model = test_model();
        let negative_factor = model.calculate_stiffness_factor(-1e4);
        assert_eq!(negative_factor, 1.0);
        assert_eq!(
            model.calculate_nucleation_rate(-1e8, ROOM_TEMPERATURE_K, negative_factor),
            model.calculate_nucleation_rate(-1e8, ROOM_TEMPERATURE_K, 1.0),
        );
    }

    #[test]
    fn test_stiffness_factor_logic() {
        let model = test_model();
        let temp = ROOM_TEMPERATURE_K;

        // f(E) = min(1, (E/E_ref)²) with E_ref = 1e5: soft tissue sits
        // below the reference and gets a quadratically small factor;
        // at and above E_ref the factor is the homogeneous limit 1.0.
        let soft_factor = model.calculate_stiffness_factor(1e4);
        assert!(
            (soft_factor - 0.01).abs() < 1e-12,
            "f(1e4) should be (1e4/1e5)^2 = 0.01, got {soft_factor}"
        );
        assert_eq!(model.calculate_stiffness_factor(1e5), 1.0);
        assert_eq!(model.calculate_stiffness_factor(1e6), 1.0);
        // Zero stiffness takes the E → 0⁺ limit of the law, f = 0.
        assert_eq!(model.calculate_stiffness_factor(0.0), 0.0);

        // The mechanism, end to end: under tension the barrier is
        // ΔG_c·f(E), so softer tissue nucleates faster than stiff tissue,
        // J(E_soft) > J(E_stiff). At −100 MPa both rates are
        // f64-representable (see test_nucleation_tension_invariant).
        let j_zero =
            model.calculate_nucleation_rate(-1e8, temp, model.calculate_stiffness_factor(0.0));
        assert_eq!(j_zero, model.pre_exponential_factor);
        let j_soft = model.calculate_nucleation_rate(-1e8, temp, soft_factor);
        assert!(j_soft < j_zero);
        let j_stiff =
            model.calculate_nucleation_rate(-1e8, temp, model.calculate_stiffness_factor(1e6));
        assert!(
            j_stiff > 0.0,
            "stiff rate must be positive, got {j_stiff:.3e}"
        );
        assert!(
            j_soft > j_stiff,
            "soft tissue must nucleate faster: J_soft = {j_soft:.3e}, J_stiff = {j_stiff:.3e}"
        );
    }
}
