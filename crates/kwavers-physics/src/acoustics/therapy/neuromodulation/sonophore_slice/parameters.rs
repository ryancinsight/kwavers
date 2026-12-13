//! The NICE parameter set (Plaksin et al. 2014, Table SI) with its explicit
//! viscosity slot, and the intensity conversion it defines (Eq. A2).

use super::super::bls::FlowParameters;
use super::super::cortical::CorticalNeuron;

/// The fitted surrounding-medium viscosity `μ_L = 0.27 Pa·s` of the npj
/// viscosity-augmented NICE model (fitted once to the Ye et al. thresholds,
/// then corroborated by Kubankova et al. 2019 microviscosity data).
pub const MU_L_FITTED_PA_S: f64 = 0.27;

/// Sensitivity band for `μ_L` over which the npj Supplementary Note 3 finds
/// the threshold–frequency trend and curvature preserved (the acceptance
/// sweep, not a second fit).
pub const MU_L_SENSITIVITY_BAND_PA_S: (f64, f64) = (0.20, 0.35);

/// The NICE parameter set: Plaksin et al. (2014) Supplemental Table SI,
/// transcribed in full, with the viscosity slot carried explicitly so the
/// published and the viscosity-augmented models are distinct values of one
/// type rather than two code paths.
///
/// The geometry/mechanics members (`a`, `Δ*`, `A_r`, exponents, `δ₀`,
/// `k_s`, `ε_r`, `T`) are the same constants the equilibrium pressure terms
/// of [`super::bls::pressures`](super::super::bls::pressures) are compiled with (a unit test pins the two
/// together); the transport members are carried by
/// [`FlowParameters`] into the transient ODE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NiceParameters {
    /// Leaflet thickness `δ₀` \[m\] (Table SI: 2 nm).
    pub leaflet_thickness_m: f64,
    /// No-charge inter-leaflet gap `Δ*` \[m\] (Table SI: 1.4 nm).
    pub gap_no_charge_m: f64,
    /// Charged-equilibrium inter-leaflet gap `Δ` \[m\] (Table SI: 1.26 nm;
    /// informational — the rest gap is solved from the charge balance).
    pub gap_charged_m: f64,
    /// Attraction/repulsion pressure coefficient `A_r` \[Pa\] (Table SI: 10⁵).
    pub attraction_repulsion_pa: f64,
    /// Repulsion exponent `x` (Table SI: 5).
    pub repulsion_exponent: f64,
    /// Attraction exponent `y` (Table SI: 3.3).
    pub attraction_exponent: f64,
    /// Leaflet viscosity `μ_S` [Pa·s] (Table SI: 0.035, "educated guess").
    pub mu_s_pa_s: f64,
    /// Surrounding-medium viscosity `μ_L` [Pa·s] — **the augmented slot**:
    /// 0.7×10⁻³ as printed in Table SI, 0.27 in the viscosity-augmented
    /// model. Never conflated with `μ_S`.
    pub mu_l_pa_s: f64,
    /// Air diffusion coefficient `D_a` [m²/s] (Table SI: 3×10⁻⁹).
    pub diffusion_m2_s: f64,
    /// Surrounding-medium density `ρ_L` [kg/m³] (Table SI: 1028).
    pub rho_l_kg_m3: f64,
    /// Surrounding-medium sound speed `c` [m/s] (Table SI: 1515).
    pub sound_speed_m_s: f64,
    /// Dissolved-air molar concentration `C_a` [mol/m³] (Table SI: 0.62).
    pub air_concentration_mol_m3: f64,
    /// Henry constant `k_a` [Pa·m³/mol] (Table SI: 1.63×10⁵).
    pub henry_pa_m3_mol: f64,
    /// Static pressure `P₀` \[Pa\] (Table SI: 10⁵).
    pub static_pressure_pa: f64,
    /// Sonophore (leaflet-patch) radius `a` \[m\] (Table SI: 32 nm).
    pub radius_m: f64,
    /// Boundary-layer length `ξ` \[m\] (Table SI: 0.5 nm).
    pub boundary_layer_m: f64,
    /// Bilayer areal modulus `k_s` [N/m] (Table SI: 0.24).
    pub area_modulus_n_m: f64,
    /// Temperature `T_em` \[K\] (Table SI: 309.15).
    pub temperature_k: f64,
    /// Intramembrane-cavity relative permittivity `ε_r` (Table SI: 1).
    pub epsilon_r: f64,
    /// Resting specific membrane capacitance `C_m0` [µF/cm²] (Table SI: 1).
    pub cm0_uf_cm2: f64,
    /// Resting membrane potential `V_m0` \[mV\] (Table SI: −71.9).
    pub v_rest_mv: f64,
    /// Success-rate logistic intercept `β₀` (Table SI: 4.08).
    pub beta0: f64,
    /// Success-rate logistic slope `β₁` per AP (Table SI: −0.093).
    pub beta1: f64,
}

impl NiceParameters {
    /// The parameter set exactly as printed in Plaksin Table SI
    /// (`μ_L = 0.7×10⁻³ Pa·s`). This is the *prediction-side* control: no
    /// member of this set was fitted to Ye et al.
    #[must_use]
    pub fn table_si() -> Self {
        Self {
            leaflet_thickness_m: 2.0e-9,
            gap_no_charge_m: 1.4e-9,
            gap_charged_m: 1.26e-9,
            attraction_repulsion_pa: 1.0e5,
            repulsion_exponent: 5.0,
            attraction_exponent: 3.3,
            mu_s_pa_s: 0.035,
            mu_l_pa_s: 0.7e-3,
            diffusion_m2_s: 3.0e-9,
            rho_l_kg_m3: 1028.0,
            sound_speed_m_s: 1515.0,
            air_concentration_mol_m3: 0.62,
            henry_pa_m3_mol: 1.63e5,
            static_pressure_pa: 1.0e5,
            radius_m: 32.0e-9,
            boundary_layer_m: 0.5e-9,
            area_modulus_n_m: 0.24,
            temperature_k: 309.15,
            epsilon_r: 1.0,
            cm0_uf_cm2: 1.0,
            v_rest_mv: -71.9,
            beta0: 4.08,
            beta1: -0.093,
        }
    }

    /// The viscosity-augmented set of the npj regime paper: Table SI with
    /// `μ_L = 0.27 Pa·s` in the surrounding-medium slot (fitted once to
    /// the Ye et al. thresholds, then corroborated; see the module note).
    /// `μ_S = 0.035 Pa·s` is unchanged.
    #[must_use]
    pub fn viscosity_augmented() -> Self {
        Self {
            mu_l_pa_s: MU_L_FITTED_PA_S,
            ..Self::table_si()
        }
    }

    /// Copy with the surrounding-medium viscosity replaced (sensitivity
    /// analyses over [`MU_L_SENSITIVITY_BAND_PA_S`]).
    #[must_use]
    pub fn with_mu_l(self, mu_l_pa_s: f64) -> Self {
        Self { mu_l_pa_s, ..self }
    }

    /// The [`FlowParameters`] the transient leaflet ODE consumes.
    #[must_use]
    pub fn flow_parameters(&self) -> FlowParameters {
        FlowParameters {
            rho_l_kg_m3: self.rho_l_kg_m3,
            mu_s_pa_s: self.mu_s_pa_s,
            mu_l_pa_s: self.mu_l_pa_s,
            d_gl_m2_s: self.diffusion_m2_s,
            k_h_pa_m3_mol: self.henry_pa_m3_mol,
            c0_mol_m3: self.air_concentration_mol_m3,
            xi_m: self.boundary_layer_m,
        }
    }

    /// The NBLS neuron: the Pospischil regular-spiking cortical preset,
    /// whose conductances, reversals, `V_T`, `τ_max`, `C_m0` and rest
    /// potential are the HH block of Table SI.
    #[must_use]
    pub fn membrane(&self) -> CorticalNeuron {
        CorticalNeuron::regular_spiking()
    }

    /// Acoustic impedance `ρ_L·c` [Pa·s/m] of the surrounding medium, for
    /// the plane-wave intensity conversion (Plaksin Eq. A2).
    #[must_use]
    pub fn impedance_pa_s_m(&self) -> f64 {
        self.rho_l_kg_m3 * self.sound_speed_m_s
    }
}

/// Spatial-peak pulse-average intensity of a propagating wave of peak
/// pressure amplitude `pressure_pa` (Plaksin Eq. A2):
/// `I_SPPA = P_A²/(2·ρ_L·c)`, returned in W/cm².
#[must_use]
pub fn intensity_w_cm2(pressure_pa: f64, params: &NiceParameters) -> f64 {
    pressure_pa * pressure_pa / (2.0 * params.impedance_pa_s_m()) * 1.0e-4
}
