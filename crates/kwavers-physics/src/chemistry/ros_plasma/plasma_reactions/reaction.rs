//! Plasma reaction type definitions
//!
//! High-temperature reactions occurring in the bubble interior during collapse.
//!
//! # Mathematical Specification
//!
//! ## Theorem: Modified Arrhenius Rate Law
//! The temperature-dependent rate constant for elementary reactions follows
//! the modified Arrhenius form:
//!
//! $$ k(T) = A \cdot T^n \cdot \exp\left(-\frac{E_a}{R \cdot T}\right) $$
//!
//! where $A$ is the pre-exponential factor, $n$ the temperature exponent,
//! $E_a$ the activation energy [J/mol], and $R$ the universal gas constant.
//!
//! **Invariant:** $k(T) > 0$ for all $T > 0$ (rate constants are strictly positive).
//!
//! ## Theorem: Zeldovich Thermal NO Mechanism
//! Thermal NO production proceeds via the extended Zeldovich mechanism:
//! 1. $N_2 + O \rightleftharpoons NO + N$ (rate-limiting)
//! 2. $N + O_2 \rightleftharpoons NO + O$
//!
//! The onset temperature threshold ($T \ge 1800\,\text{K}$) derives from
//! the high activation energy of N₂ triple-bond dissociation ($E_a \approx 315\,\text{kJ/mol}$).
//!
//! # References
//! - Zeldovich, Y. B. (1946). "The oxidation of nitrogen in combustion and explosions"
//! - Eller & Flynn (1965). "Rectified diffusion during nonlinear pulsations"

use kwavers_core::constants::GAS_CONSTANT;

/// Plasma reaction types
#[derive(Debug, Clone)]
pub struct PlasmaReaction {
    /// Reaction name
    pub name: String,
    /// Reactants and their stoichiometric coefficients
    pub reactants: Vec<(String, f64)>,
    /// Products and their stoichiometric coefficients
    pub products: Vec<(String, f64)>,
    /// Activation energy (J/mol)
    pub activation_energy: f64,
    /// Pre-exponential factor (units depend on reaction order)
    pub pre_exponential: f64,
    /// Temperature exponent for modified Arrhenius
    pub temperature_exponent: f64,
}

impl PlasmaReaction {
    /// Calculate rate constant at given temperature
    ///
    /// Modified Arrhenius: k(T) = A·T^n·exp(-Ea/(R·T))
    #[must_use]
    pub fn rate_constant(&self, temperature: f64) -> f64 {
        self.pre_exponential
            * temperature.powf(self.temperature_exponent)
            * (-self.activation_energy / (GAS_CONSTANT * temperature)).exp()
    }
}

/// Calculate NO production rate (Zeldovich mechanism) in mol/(m³·s) from SI
/// molar concentrations `o2_conc`, `n2_conc` [mol/m³].
///
/// Reference: Zeldovich (1946) - thermal NO formation
/// N₂ + O ⇌ NO + N (rate-limiting step), assuming equilibrium O₂ ⇌ 2O.
#[must_use]
pub fn zeldovich_no_rate(temperature: f64, o2_conc: f64, n2_conc: f64) -> f64 {
    if temperature < 1800.0 || !temperature.is_finite() || o2_conc <= 0.0 || n2_conc <= 0.0 {
        return 0.0; // Too cold or invalid state for thermal NO
    }

    // Thermodynamic equilibrium constant K_c [mol/m³] for O₂ ⇌ 2O:
    // ΔH° ≈ 498.4 kJ/mol, ΔS° ≈ 116.5 J/(mol·K), P° = 101325 Pa.
    const P_STD_PA: f64 = 101_325.0;
    const DELTA_H_O2: f64 = 498.4e3;
    const DELTA_S_O2: f64 = 116.5;
    let rt = GAS_CONSTANT * temperature;
    let k_c_o2 = (P_STD_PA / rt) * ((DELTA_S_O2 * temperature - DELTA_H_O2) / rt).exp();
    let o_eq = (k_c_o2 * o2_conc).sqrt();

    // Extended Zeldovich rate constant (SI: m³/(mol·s), converted from 1.8e14 cm³/(mol·s))
    let k_no = 1.8e8 * (-318e3 / rt).exp();
    2.0 * k_no * o_eq * n2_conc
}
