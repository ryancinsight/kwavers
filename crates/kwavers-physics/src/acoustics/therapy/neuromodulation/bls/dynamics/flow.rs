//! Flow (transport / dissipation) parameter sets of the transient leaflet ODE.

use super::super::pressures::{
    C0_MOL_M3, DGL_M2_S, KH_PA_M3_MOL, MU_L_PA_S, MU_S_PA_S, RHO_L_KG_M3, XI_M,
};

/// Flow (transport / dissipation) parameters of the transient leaflet ODE —
/// the subset of the BLS parameter set that enters the *rate* terms
/// (inertia, viscous loss, gas exchange), as opposed to the equilibrium
/// pressure terms of [`super::pressures`](super::super::pressures), whose constants are shared.
///
/// Three named parameter sets are provided:
///
/// - [`FlowParameters::reference`] — the PySONIC reference-implementation
///   values compiled into [`super::pressures`](super::super::pressures) (`μ_L = 7×10⁻⁴ Pa·s`,
///   `ρ_L = 1075 kg/m³`, `D_gl = 3.68×10⁻⁹ m²/s`,
///   `k_H = 1.613×10⁵ Pa·m³/mol`). This is the default and preserves the
///   behaviour validated against Plaksin Fig. 1.
/// - [`FlowParameters::table_si`] — the values printed in Plaksin et al.
///   (2014) Supplemental Table SI (`μ_L = 0.7×10⁻³ Pa·s`,
///   `ρ_L = 1028 kg/m³`, `D_a = 3×10⁻⁹ m²/s`,
///   `k_a = 1.63×10⁵ Pa·m³/mol`).
/// - [`FlowParameters::viscosity_augmented`] — Table SI with the
///   surrounding-medium viscosity slot `μ_L` set to **0.27 Pa·s**, the
///   value fitted once to the Ye et al. thresholds and then independently
///   corroborated by bilayer-core microviscosity measurements (Plaksin,
///   Kimmel & Shoham, npj Acoustics 2, 45 (2026)). The leaflet viscosity
///   `μ_S = 0.035 Pa·s` is a *different* slot and is never rescaled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowParameters {
    /// Surrounding-medium density `ρ_L` [kg/m³] (inertial term).
    pub rho_l_kg_m3: f64,
    /// Leaflet dynamic viscosity `μ_S` [Pa·s] (leaflet viscous loss).
    pub mu_s_pa_s: f64,
    /// Surrounding-medium dynamic viscosity `μ_L` [Pa·s] (fluid viscous
    /// loss). This is the slot the npj viscosity augmentation occupies.
    pub mu_l_pa_s: f64,
    /// Dissolved-gas diffusivity `D_gl` [m²/s] (gas exchange).
    pub d_gl_m2_s: f64,
    /// Henry constant `k_H` [Pa·m³/mol] (gas exchange equilibrium).
    pub k_h_pa_m3_mol: f64,
    /// Dissolved-gas molar concentration `C₀` [mol/m³].
    pub c0_mol_m3: f64,
    /// Gas boundary-layer thickness `ξ` `m`.
    pub xi_m: f64,
}

impl FlowParameters {
    /// PySONIC reference-implementation values (the historical defaults).
    #[must_use]
    pub fn reference() -> Self {
        Self {
            rho_l_kg_m3: RHO_L_KG_M3,
            mu_s_pa_s: MU_S_PA_S,
            mu_l_pa_s: MU_L_PA_S,
            d_gl_m2_s: DGL_M2_S,
            k_h_pa_m3_mol: KH_PA_M3_MOL,
            c0_mol_m3: C0_MOL_M3,
            xi_m: XI_M,
        }
    }

    /// Plaksin et al. (2014) Supplemental Table SI values, as printed
    /// (`μ_L = 0.7×10⁻³ Pa·s` in the surrounding-medium slot).
    #[must_use]
    pub fn table_si() -> Self {
        Self {
            rho_l_kg_m3: 1028.0,
            mu_s_pa_s: 0.035,
            mu_l_pa_s: 0.7e-3,
            d_gl_m2_s: 3.0e-9,
            k_h_pa_m3_mol: 1.63e5,
            c0_mol_m3: 0.62,
            xi_m: 0.5e-9,
        }
    }

    /// Table SI with the viscosity augmentation of the npj Acoustics
    /// regime paper: `μ_L = 0.27 Pa·s` in the surrounding-medium slot
    /// (fitted once to the Ye et al. thresholds, then corroborated by
    /// Kubankova et al. 2019 microviscosity measurements); `μ_S` and all
    /// transport values remain at their Table SI values.
    #[must_use]
    pub fn viscosity_augmented() -> Self {
        Self {
            mu_l_pa_s: 0.27,
            ..Self::table_si()
        }
    }

    /// Copy with the surrounding-medium viscosity `μ_L` replaced (the
    /// sensitivity-band constructor: the npj Supplementary Note 3 band is
    /// `μ_L ∈ [0.20, 0.35] Pa·s`).
    #[must_use]
    pub fn with_mu_l(self, mu_l_pa_s: f64) -> Self {
        Self { mu_l_pa_s, ..self }
    }

    /// Physical-consistency predicate.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.rho_l_kg_m3 > 0.0
            && self.mu_s_pa_s > 0.0
            && self.mu_l_pa_s > 0.0
            && self.d_gl_m2_s > 0.0
            && self.k_h_pa_m3_mol > 0.0
            && self.c0_mol_m3 > 0.0
            && self.xi_m > 0.0
    }
}
