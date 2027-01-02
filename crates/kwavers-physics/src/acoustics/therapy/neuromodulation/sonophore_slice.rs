//! First regime-map slice: the viscosity-augmented NICE sonophore chain,
//! scored against the Ye et al. in vivo thresholds.
//!
//! This module assembles the components of the ultrasonic-neuromodulation
//! regime framework (Plaksin, Kimmel & Shoham, npj Acoustics 2, 45 (2026))
//! into one validated chain:
//!
//! ```text
//!  acoustic carrier (f, P_A)
//!       │  leaflet Rayleigh–Plesset ODE (Plaksin Eq. 2, Table SI parameters)
//!       ▼
//!  Z(t) ──► C_m(t)  (curved-dome geometry, Eq. 8) ──► displacement current
//!       │                                                   │
//!       └──► leaflet tension T(Z) = k_s·(Z/a)² ──► tension-gated (MSC) current
//!       ▼                                                   ▼
//!        Pospischil RS cortical neuron (Plaksin Eq. 1) → AP spike count N
//!       ▼
//!  success rate R_sr(N) = 100/(1 + e^{β₀+β₁N})   (Plaksin Appendix, Eq. A1)
//! ```
//!
//! # The viscosity slot (read before changing any value)
//!
//! The BLS equations carry two viscosities. `μ_S = 0.035 Pa·s` is the
//! *leaflet* viscosity. `μ_L` is the *surrounding-medium* viscosity: Plaksin
//! Table SI prints `μ_L = 0.7×10⁻³ Pa·s`, and the npj viscosity augmentation
//! replaces **that slot** with `μ_L = 0.27 Pa·s`, all other parameters
//! unchanged. The 0.27 value was **fitted once** to the Ye et al.
//! frequency-dependent thresholds and **then independently corroborated** by
//! fluorescence-lifetime microviscosity measurements of the bilayer
//! hydrophobic core in live neurons (0.27 Pa·s at 23 °C, 0.193–0.307 Pa·s
//! across physiological temperatures and cell states; Kubankova et al.
//! 2019). Every threshold this module produces with the augmented parameter
//! set is therefore *fitted-then-corroborated*, not a pure prediction; the
//! unaugmented Table SI set ([`NiceParameters::table_si`]) is the
//! prediction-side control. The SLS tissue dashpot `μ_SLS = 21.81 kPa·s`
//! belongs to the separate ARP pathway and is never used here.
//!
//! # Validity regime
//!
//! The NICE mechanism as scored here is the low-intensity conventional
//! regime of the npj framework: `I_SPPA ≲ 10 W/cm²` and `f ≲ 1 MHz`, with
//! thresholds rising steeply (parabolically) above it; at `f ≳ 10 MHz` the
//! model's thresholds exceed any practical intensity and the ARP mechanism
//! dominates instead. The slice is a single representative RS pyramidal
//! neuron with one sonophore patch; population spread enters only through
//! the calibrated `R_sr(N)` logistic (Plaksin Eq. A1, calibrated on King
//! et al. 2013 data, *not* on Ye).
//!
//! # What the slice does not yet model
//!
//! - The ARP pathway (radiation-pressure / SLS tissue route) — separate
//!   component, not part of this slice.
//! - Cell-type populations beyond the single RS neuron (the FS class exists
//!   in [`super::cortical`] but the Ye scoring uses the RS neuron of the
//!   source model).
//! - Skull propagation / derating: thresholds are in-situ intensities at
//!   the neuron, as in Ye et al.'s skull-corrected reporting.
//!
//! # References
//!
//! - Krasovitski, B. et al. (2011). *PNAS* 108(8), 3258-3263.
//! - Plaksin, M., Shoham, S. & Kimmel, E. (2014). *Phys. Rev. X* 4, 011004
//!   (Eqs. 1–8; Appendix Eq. A1 success-rate logistic, Eq. A2 intensity).
//! - Plaksin, M., Kimmel, E. & Shoham, S. (2016). *eNeuro* 3, ENEURO.0136-15.
//! - Ye, P.P., Brown, J.R. & Pauly, K.B. (2016). *Ultrasound Med. Biol.* 42,
//!   1512-1530 (80 ms CW pulses; 25/30/35 % success-rate intensities).
//! - Plaksin, M., Kimmel, E. & Shoham, S. (2026). *npj Acoustics* 2, 45
//!   (viscosity-augmented NICE, `μ_L = 0.27 Pa·s`).

use super::bls::{BilayerSonophoreDynamic, FlowParameters};
use super::cortical::CorticalNeuron;
use super::hodgkin_huxley::{HhTrace, SPIKE_THRESHOLD_MV};
use super::intramembrane_cavitation::CapacitanceSource;
use super::membrane::{axpy_gates, rk4_combine_gates, Gates, Membrane};

/// The fitted surrounding-medium viscosity `μ_L = 0.27 Pa·s` of the npj
/// viscosity-augmented NICE model (fitted once to the Ye et al. thresholds,
/// then corroborated by Kubankova et al. 2019 microviscosity data).
pub const MU_L_FITTED_PA_S: f64 = 0.27;

/// Sensitivity band for `μ_L` over which the npj Supplementary Note 3 finds
/// the threshold–frequency trend and curvature preserved (the acceptance
/// sweep, not a second fit).
pub const MU_L_SENSITIVITY_BAND_PA_S: (f64, f64) = (0.20, 0.35);

/// Ye et al. (2016) sonication duration: fixed 80 ms CW pulses
/// (experiments B–E).
pub const YE_PULSE_MS: f64 = 80.0;

/// The NICE parameter set: Plaksin et al. (2014) Supplemental Table SI,
/// transcribed in full, with the viscosity slot carried explicitly so the
/// published and the viscosity-augmented models are distinct values of one
/// type rather than two code paths.
///
/// The geometry/mechanics members (`a`, `Δ*`, `A_r`, exponents, `δ₀`,
/// `k_s`, `ε_r`, `T`) are the same constants the equilibrium pressure terms
/// of [`super::bls::pressures`] are compiled with (a unit test pins the two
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

/// Population success rate [%] for a model response of `n_spikes` action
/// potentials, through the calibrated logistic of Plaksin et al. (2014,
/// Appendix Eq. A1): `R_sr(N) = 100/(1 + e^{β₀+β₁N})`, with `β₀, β₁` from
/// Table SI. The calibration was performed on King et al. (2013) data at
/// 0.5 MHz (points (28.7 %, N = 34) and (52.9 %, N = 45)); it is *not*
/// fitted to Ye et al.
#[must_use]
pub fn success_rate_percent(n_spikes: usize, params: &NiceParameters) -> f64 {
    let x = params.beta0 + params.beta1 * n_spikes as f64;
    100.0 / (1.0 + x.exp())
}

/// Smallest AP count whose success rate reaches `rate_percent`, under the
/// Eq. A1 logistic. `None` if the rate is outside (0, 100) or unreachable.
#[must_use]
pub fn spikes_for_success_rate(rate_percent: f64, params: &NiceParameters) -> Option<usize> {
    if !(rate_percent > 0.0 && rate_percent < 100.0) || params.beta1 >= 0.0 {
        return None;
    }
    // Solve β₀+β₁N = ln(100/rate − 1) for N, then take the ceiling and
    // verify against the logistic itself (guards the rounding direction).
    let n_real = ((100.0 / rate_percent - 1.0).ln() - params.beta0) / params.beta1;
    let mut n = n_real.ceil().max(0.0) as usize;
    while success_rate_percent(n, params) < rate_percent {
        n += 1;
    }
    while n > 0 && success_rate_percent(n - 1, params) >= rate_percent {
        n -= 1;
    }
    Some(n)
}

/// A tension-gated (mechanosensitive) channel driven by the sonophore's
/// leaflet tension — the MSC route of the npj framework, through which
/// NICE oscillations are argued to gate Piezo1-class channels in parallel
/// with the capacitance route.
///
/// Gating is the two-state Boltzmann form used across the atlas
/// (`sonogenetics` channels): `P_open(T) = 1/(1 + e^{−(T−T_half)/s})`.
/// The current is ohmic, `I = ḡ·P_open(T)·(V − E_rev)`, with a
/// non-selective-cation reversal at 0 mV.
///
/// **Parameter provenance (stated plainly):** the half-activation tension
/// is set to 2.5 mN/m, the midpoint of the 1–5 mN/m range reported for
/// Piezo1 in reconstituted bilayers (Syeda et al. 2016, as cited by the
/// npj paper); the slope 0.5 mN/m is a representative steep Boltzmann
/// slope. Neither is fitted to Ye et al. — and for that reason the scored
/// Ye thresholds are produced with the channel *off* (the source model's
/// own threshold predictions are capacitance-route), with the channel's
/// effect reported separately as a sensitivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensionGatedChannel {
    /// Maximal conductance density `ḡ` [mS/cm²].
    pub g_max_ms_cm2: f64,
    /// Half-activation tension `T_half` [N/m].
    pub half_tension_n_m: f64,
    /// Boltzmann slope `s` [N/m] (tension change per e-fold of the odds).
    pub slope_n_m: f64,
    /// Reversal potential `E_rev` \[mV\] (0 for a non-selective cation channel).
    pub reversal_mv: f64,
}

impl TensionGatedChannel {
    /// Nominal Piezo1-class channel (see the provenance note on the type).
    #[must_use]
    pub fn piezo1_nominal() -> Self {
        Self {
            g_max_ms_cm2: 0.05,
            half_tension_n_m: 2.5e-3,
            slope_n_m: 0.5e-3,
            reversal_mv: 0.0,
        }
    }

    /// Open probability at leaflet tension `tension_n_m` [N/m].
    #[inline]
    #[must_use]
    pub fn open_probability(&self, tension_n_m: f64) -> f64 {
        let x = (tension_n_m - self.half_tension_n_m) / self.slope_n_m;
        // Overflow-safe logistic: for x << 0 the exponential overflows.
        if x < -40.0 {
            0.0
        } else if x > 40.0 {
            1.0
        } else {
            1.0 / (1.0 + (-x).exp())
        }
    }

    /// Current density [µA/cm²] at tension [N/m] and potential \[mV\]
    /// (outward positive, the membrane-equation sign convention).
    #[inline]
    #[must_use]
    pub fn current_ua_cm2(&self, tension_n_m: f64, v_mv: f64) -> f64 {
        self.g_max_ms_cm2 * self.open_probability(tension_n_m) * (v_mv - self.reversal_mv)
    }

    /// Physical-consistency predicate.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.g_max_ms_cm2 >= 0.0 && self.half_tension_n_m > 0.0 && self.slope_n_m > 0.0
    }
}

/// Configuration for the coupled sonophore slice: a [`Membrane`] driven by
/// a transient bilayer sonophore through *both* NICE routes — the
/// capacitance (displacement-current) route and, when `channel` is set,
/// the tension-gated channel route. Generic over the membrane model so
/// the integration monomorphises per neuron type.
#[derive(Debug, Clone)]
pub struct SliceConfig<M: Membrane> {
    /// Membrane model (baseline capacitance must equal the source's).
    pub membrane: M,
    /// Resting potential / initial condition \[mV\].
    pub v_rest_mv: f64,
    /// Tension-gated channel, or `None` for the capacitance route alone.
    pub channel: Option<TensionGatedChannel>,
    /// Constant bias current density [µA/cm²].
    pub i_bias_ua_cm2: f64,
    /// Integration step \[ms\] (must resolve the carrier).
    pub dt_ms: f64,
    /// Sonication onset \[ms\].
    pub onset_ms: f64,
    /// Sonication offset \[ms\].
    pub offset_ms: f64,
    /// Total simulated duration \[ms\].
    pub t_end_ms: f64,
}

/// Run the coupled slice for one sonophore source, returning the voltage
/// trace and spike times. The integration is the carrier-resolved RK4 of
/// [`super::nice::simulate_nice`] with the additional tension-gated
/// current, which depends on time (through the steady-cycle leaflet
/// tension) but not on the gating state, so it enters each RK4 stage as a
/// known forcing term.
///
/// # Panics (debug)
///
/// Panics in debug builds on an inconsistent configuration.
#[must_use]
pub fn simulate_sonophore_slice<M: Membrane>(
    cfg: &SliceConfig<M>,
    source: &BilayerSonophoreDynamic,
) -> HhTrace {
    debug_assert!(
        cfg.dt_ms > 0.0
            && cfg.t_end_ms > 0.0
            && cfg.onset_ms <= cfg.offset_ms
            && cfg.membrane.is_membrane_valid()
            && source.is_source_valid()
            && (cfg.membrane.cm0_uf_cm2() - source.baseline_capacitance()).abs()
                <= 1e-12 * cfg.membrane.cm0_uf_cm2().max(1.0)
            && cfg.channel.is_none_or(|c| c.is_valid()),
        "SliceConfig failed validity check"
    );
    let mem = &cfg.membrane;
    let cm0 = source.baseline_capacitance();
    let n_steps = ((cfg.t_end_ms / cfg.dt_ms).ceil() as usize).max(1);
    let mut v = cfg.v_rest_mv;
    let mut gates: Gates = mem.resting_gates(cfg.v_rest_mv);

    let mut time_ms = Vec::with_capacity(n_steps + 1);
    let mut voltage_mv = Vec::with_capacity(n_steps + 1);
    let mut charge_nc_cm2 = Vec::with_capacity(n_steps + 1);
    let mut spike_times_ms = Vec::new();
    time_ms.push(0.0);
    voltage_mv.push(v);
    charge_nc_cm2.push(cm0 * v);

    // (C_m, dC_m/dt, I_msc coefficient tension) at absolute time t; outside
    // the sonication window the membrane is at baseline and the cavity is
    // flat (zero tension).
    let state_at = |t: f64| -> (f64, f64, f64) {
        if t >= cfg.onset_ms && t <= cfg.offset_ms {
            (
                source.capacitance(t),
                source.capacitance_rate(t),
                source.leaflet_tension_n_m(t),
            )
        } else {
            (cm0, 0.0, 0.0)
        }
    };
    let deriv = |v: f64, g: &Gates, cm: f64, dcm: f64, tension: f64| -> (f64, Gates) {
        let mut i_ionic = mem.ionic_current(g, v);
        if let Some(ch) = cfg.channel {
            i_ionic += ch.current_ua_cm2(tension, v);
        }
        let dv = (cfg.i_bias_ua_cm2 - i_ionic - v * dcm) / cm;
        (dv, mem.gate_rates(g, v))
    };

    let dt = cfg.dt_ms;
    for k in 0..n_steps {
        let t = k as f64 * dt;
        let v_prev = v;
        let (cm1, dcm1, tn1) = state_at(t);
        let (cm2, dcm2, tn2) = state_at(t + 0.5 * dt);
        let (cm4, dcm4, tn4) = state_at(t + dt);
        let (dv1, dg1) = deriv(v, &gates, cm1, dcm1, tn1);
        let (dv2, dg2) = deriv(
            v + 0.5 * dt * dv1,
            &axpy_gates(&gates, &dg1, 0.5 * dt),
            cm2,
            dcm2,
            tn2,
        );
        let (dv3, dg3) = deriv(
            v + 0.5 * dt * dv2,
            &axpy_gates(&gates, &dg2, 0.5 * dt),
            cm2,
            dcm2,
            tn2,
        );
        let (dv4, dg4) = deriv(v + dt * dv3, &axpy_gates(&gates, &dg3, dt), cm4, dcm4, tn4);
        v += dt / 6.0 * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4);
        gates = rk4_combine_gates(&gates, &dg1, &dg2, &dg3, &dg4, dt);

        let t_next = t + dt;
        if v_prev < SPIKE_THRESHOLD_MV && v >= SPIKE_THRESHOLD_MV {
            spike_times_ms.push(t_next);
        }
        let (cm_next, _, _) = state_at(t_next);
        time_ms.push(t_next);
        voltage_mv.push(v);
        charge_nc_cm2.push(cm_next * v);
    }

    HhTrace {
        time_ms,
        voltage_mv,
        charge_nc_cm2,
        spike_times_ms,
    }
}

/// Configuration for the cycle-averaged (SONIC) slice integrator.
#[derive(Debug, Clone)]
pub struct SonicSliceConfig {
    /// Tension-gated channel, or `None` for the capacitance route alone.
    pub channel: Option<TensionGatedChannel>,
    /// Constant bias current density [µA/cm²].
    pub i_bias_ua_cm2: f64,
    /// Slow integration step \[ms\] (millisecond-scale dynamics; the carrier
    /// is averaged out, so this need not resolve it).
    pub dt_ms: f64,
    /// Samples per carrier cycle for the cycle averages.
    pub cycle_samples: usize,
    /// Sonication onset \[ms\].
    pub onset_ms: f64,
    /// Sonication offset \[ms\].
    pub offset_ms: f64,
    /// Total simulated duration \[ms\].
    pub t_end_ms: f64,
}

/// Cycle-averaged (SONIC; Lemaire et al. 2019) integration of the slice —
/// the production engine for threshold work.
///
/// The membrane is integrated in the charge variable `Q = C_m·V_m`, which
/// is slow: over one carrier cycle `Q` is quasi-constant, `V_m` tracks
/// `Q/C_m(t)`, and the dynamics are the cycle averages
///
/// ```text
/// dQ/dt = I_ext − ⟨I_ionic⟩ − ⟨I_msc⟩,   ⟨V_m⟩ = Q·⟨1/C_m⟩,
/// dx/dt = ⟨α_x(Q/C_m(t))⟩·(1−x) − ⟨β_x(Q/C_m(t))⟩·x,
/// ⟨I_msc⟩ = ḡ·(Q·⟨P_open/C_m⟩ − E_rev·⟨P_open⟩).
/// ```
///
/// This is not merely an optimisation: the carrier-resolved `V`-form
/// equation is numerically unstable at the augmented cycle's capacitance
/// swing (`C_m` spans 0.17–1.33 µF/cm² per cycle; in probes the explicit
/// RK4 drove `V_m` to −12.9 kV and `Q` to NaN at 0.5 MHz / 500 kPa),
/// because the `−V·dC_m/dt` term is a stiff multiplicative forcing. The
/// `Q`-form absorbs that term identically, exactly as in the published
/// SONIC model. Cross-checked against the carrier-resolved integrator at
/// the benign Plaksin Fig. 2 condition (0.35 MHz, 100 kPa, 40 ms), where
/// both produce the single post-stimulus AP.
#[must_use]
pub fn simulate_sonophore_sonic<M: Membrane>(
    cfg: &SonicSliceConfig,
    membrane: &M,
    v_rest_mv: f64,
    source: &BilayerSonophoreDynamic,
) -> HhTrace {
    debug_assert!(
        cfg.dt_ms > 0.0
            && cfg.t_end_ms > 0.0
            && cfg.cycle_samples >= 8
            && cfg.onset_ms <= cfg.offset_ms
            && membrane.is_membrane_valid()
            && source.is_source_valid()
            && cfg.channel.is_none_or(|c| c.is_valid()),
        "SonicSliceConfig failed validity check"
    );
    let cm0 = source.baseline_capacitance();
    let period_ms = 2.0 * std::f64::consts::PI / source.carrier_omega_rad_ms();
    // Cycle constants (independent of Q): 1/C_m samples and their mean,
    // plus the tension-gated channel's two averages.
    let n = cfg.cycle_samples;
    let mut inv_cm: Vec<f64> = Vec::with_capacity(n);
    let mut p_open_mean = 0.0;
    let mut p_open_inv_mean = 0.0;
    for i in 0..n {
        let t = (i as f64 + 0.5) / n as f64 * period_ms;
        let inv = 1.0 / source.capacitance(t);
        inv_cm.push(inv);
        if let Some(ch) = cfg.channel {
            let p = ch.open_probability(source.leaflet_tension_n_m(t));
            p_open_mean += p / n as f64;
            p_open_inv_mean += p * inv / n as f64;
        }
    }
    let inv_cm_mean = inv_cm.iter().sum::<f64>() / n as f64;

    let n_steps = ((cfg.t_end_ms / cfg.dt_ms).ceil() as usize).max(1);
    let dt = cfg.dt_ms;
    let mut q = cm0 * v_rest_mv;
    let mut gates: Gates = membrane.resting_gates(v_rest_mv);
    let mut time_ms = Vec::with_capacity(n_steps + 1);
    let mut voltage_mv = Vec::with_capacity(n_steps + 1);
    let mut charge_nc_cm2 = Vec::with_capacity(n_steps + 1);
    let mut spike_times_ms = Vec::new();
    let vmean_of = |q: f64, on: bool| q * if on { inv_cm_mean } else { 1.0 / cm0 };
    time_ms.push(0.0);
    voltage_mv.push(vmean_of(q, false));
    charge_nc_cm2.push(q);

    let deriv = |q: f64, g: &Gates, on: bool| -> (f64, Gates) {
        if on {
            let i_ionic = membrane.ionic_current(g, q * inv_cm_mean);
            let i_msc = match cfg.channel {
                Some(ch) => ch.g_max_ms_cm2 * (q * p_open_inv_mean - ch.reversal_mv * p_open_mean),
                None => 0.0,
            };
            let mut dg = [0.0_f64; 4];
            for &inv in &inv_cm {
                let r = membrane.gate_rates(g, q * inv);
                for j in 0..4 {
                    dg[j] += r[j];
                }
            }
            for v in &mut dg {
                *v /= n as f64;
            }
            (cfg.i_bias_ua_cm2 - i_ionic - i_msc, dg)
        } else {
            let v = q / cm0;
            (
                cfg.i_bias_ua_cm2 - membrane.ionic_current(g, v),
                membrane.gate_rates(g, v),
            )
        }
    };

    for k in 0..n_steps {
        let t = k as f64 * dt;
        let on0 = t >= cfg.onset_ms && t <= cfg.offset_ms;
        let on_mid = (t + 0.5 * dt) >= cfg.onset_ms && (t + 0.5 * dt) <= cfg.offset_ms;
        let on_end = (t + dt) >= cfg.onset_ms && (t + dt) <= cfg.offset_ms;
        let v_prev = vmean_of(q, on0);
        let (dq1, dg1) = deriv(q, &gates, on0);
        let (dq2, dg2) = deriv(
            q + 0.5 * dt * dq1,
            &axpy_gates(&gates, &dg1, 0.5 * dt),
            on_mid,
        );
        let (dq3, dg3) = deriv(
            q + 0.5 * dt * dq2,
            &axpy_gates(&gates, &dg2, 0.5 * dt),
            on_mid,
        );
        let (dq4, dg4) = deriv(q + dt * dq3, &axpy_gates(&gates, &dg3, dt), on_end);
        q += dt / 6.0 * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4);
        gates = rk4_combine_gates(&gates, &dg1, &dg2, &dg3, &dg4, dt);
        let t_next = t + dt;
        let v_next = vmean_of(q, on_end);
        if v_prev < SPIKE_THRESHOLD_MV && v_next >= SPIKE_THRESHOLD_MV {
            spike_times_ms.push(t_next);
        }
        time_ms.push(t_next);
        voltage_mv.push(v_next);
        charge_nc_cm2.push(q);
    }

    HhTrace {
        time_ms,
        voltage_mv,
        charge_nc_cm2,
        spike_times_ms,
    }
}

/// Sonication onset used for the Ye protocol runs \[ms\] (a short rest
/// window precedes the pulse so the neuron starts from its resting state).
pub const YE_ONSET_MS: f64 = 5.0;

/// Total simulated duration for the Ye protocol runs \[ms\]: the 80 ms pulse
/// plus a post-stimulus window in which the characteristic post-stimulus
/// AP and the during-pulse spike train complete.
pub const YE_T_END_MS: f64 = 150.0;

/// Surrounding-medium viscosity above which the sonophore is integrated
/// with the overdamped reduction rather than the full ODE [Pa·s]. The
/// reduction is the validated production integrator in the augmented
/// regime (see [`BilayerSonophoreDynamic::with_flow_parameters_overdamped`]);
/// the full ODE degenerating at high viscosity was the original reason
/// for the split, and although its exponential stepper now resolves
/// that regime too (kwavers #1736), the routing is retained unchanged —
/// the reduction is the singular-perturbation limit the augmented
/// regime sits in, and it is cheaper. The reduction's stepper is
/// wall-pinned at low viscosity. 0.05 Pa·s sits between the Table SI
/// value (7×10⁻⁴) and the fitted band (0.20–0.35).
pub const OVERDAMPED_MU_L_MIN_PA_S: f64 = 0.05;

/// Build the Ye-protocol sonophore source for `params`, selecting the
/// mechanical integrator by viscosity regime (full ODE at Table
/// SI/reference viscosities, overdamped reduction for the augmented
/// set).
fn ye_source(params: &NiceParameters, freq_mhz: f64, pressure_pa: f64) -> BilayerSonophoreDynamic {
    let flow = params.flow_parameters();
    if flow.mu_l_pa_s >= OVERDAMPED_MU_L_MIN_PA_S {
        BilayerSonophoreDynamic::with_flow_parameters_overdamped(
            params.cm0_uf_cm2,
            freq_mhz,
            pressure_pa,
            params.v_rest_mv,
            flow,
        )
    } else {
        BilayerSonophoreDynamic::with_flow_parameters(
            params.cm0_uf_cm2,
            freq_mhz,
            pressure_pa,
            params.v_rest_mv,
            flow,
        )
    }
}

/// AP count of the Table SI RS neuron under the Ye et al. protocol
/// (80 ms CW pulse) at carrier `freq_mhz` and peak pressure
/// `pressure_pa`, with the sonophore integrated under `params`.
///
/// The membrane engine is the cycle-averaged SONIC integrator
/// ([`simulate_sonophore_sonic`], slow step 5 µs, 64 samples per cycle):
/// the carrier-resolved `V`-form integration is numerically unstable at
/// the augmented capacitance swing (see that function's note).
#[must_use]
pub fn ye_spike_count(
    params: &NiceParameters,
    freq_mhz: f64,
    pressure_pa: f64,
    channel: Option<TensionGatedChannel>,
) -> usize {
    let source = ye_source(params, freq_mhz, pressure_pa);
    let cfg = SonicSliceConfig {
        channel,
        i_bias_ua_cm2: 0.0,
        dt_ms: 5.0e-3,
        cycle_samples: 64,
        onset_ms: YE_ONSET_MS,
        offset_ms: YE_ONSET_MS + YE_PULSE_MS,
        t_end_ms: YE_T_END_MS,
    };
    let trace = simulate_sonophore_sonic(&cfg, &params.membrane(), params.v_rest_mv, &source);
    trace
        .spike_times_ms
        .iter()
        .filter(|&&t| t >= YE_ONSET_MS)
        .count()
}

/// Carrier-resolved variant of [`ye_spike_count`] (`samples_per_cycle`
/// sets the step, `dt = period / samples_per_cycle`). Retained for
/// cross-checks at benign conditions, where it agrees with the SONIC
/// engine; at strong drives its explicit `V`-form integration can
/// diverge (see [`simulate_sonophore_sonic`]).
#[must_use]
pub fn ye_spike_count_carrier_resolved(
    params: &NiceParameters,
    freq_mhz: f64,
    pressure_pa: f64,
    channel: Option<TensionGatedChannel>,
    samples_per_cycle: f64,
) -> usize {
    let source = ye_source(params, freq_mhz, pressure_pa);
    let period_ms = 1.0 / (1.0e3 * freq_mhz);
    let cfg = SliceConfig {
        membrane: params.membrane(),
        v_rest_mv: params.v_rest_mv,
        channel,
        i_bias_ua_cm2: 0.0,
        dt_ms: period_ms / samples_per_cycle,
        onset_ms: YE_ONSET_MS,
        offset_ms: YE_ONSET_MS + YE_PULSE_MS,
        t_end_ms: YE_T_END_MS,
    };
    let trace = simulate_sonophore_slice(&cfg, &source);
    trace
        .spike_times_ms
        .iter()
        .filter(|&&t| t >= YE_ONSET_MS)
        .count()
}

/// Excitation threshold under the Ye protocol: the smallest peak pressure
/// \[Pa\] at which the model AP count reaches `n_target`, found by
/// bisection (the dose–response is assumed monotone, as in
/// [`super::analysis::ThresholdQuery`]). The bracket is expanded
/// geometrically from 100 kPa up to a 6 MPa ceiling. Returns the
/// threshold pressure and the AP count at it, or `None` if the ceiling
/// does not reach `n_target` spikes.
#[must_use]
pub fn ye_threshold_pressure_pa(
    params: &NiceParameters,
    freq_mhz: f64,
    n_target: usize,
    channel: Option<TensionGatedChannel>,
) -> Option<(f64, usize)> {
    let count = |p: f64| ye_spike_count(params, freq_mhz, p, channel);
    let mut lo = 1.0e3;
    if count(lo) >= n_target {
        return Some((lo, count(lo)));
    }
    let mut hi = 1.0e5;
    let ceiling = 6.0e6;
    while count(hi) < n_target {
        lo = hi;
        hi *= 2.0;
        if hi > ceiling {
            return None;
        }
    }
    // Invariant: count(lo) < n_target <= count(hi).
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if count(mid) >= n_target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some((hi, count(hi)))
}

#[cfg(test)]
mod tests {
    use super::super::bls::pressures::{
        A_RADIUS_M, DELTA0_M, DELTA_STAR_M, EPS_R, KA_N_M, M_REPULSION, N_ATTRACTION, P_DELTA_PA,
        TEMP_K,
    };
    use super::*;

    #[test]
    fn viscosity_slots_are_not_conflated() {
        let si = NiceParameters::table_si();
        let aug = NiceParameters::viscosity_augmented();
        // Table SI as printed: mu_L = 0.7e-3 (surrounding medium), mu_S = 0.035 (leaflets).
        assert_eq!(si.mu_l_pa_s, 0.7e-3);
        assert_eq!(si.mu_s_pa_s, 0.035);
        // Augmented: the 0.27 occupies the mu_L slot only; mu_S untouched.
        assert_eq!(aug.mu_l_pa_s, MU_L_FITTED_PA_S);
        assert_eq!(aug.mu_s_pa_s, 0.035);
        // Everything else is identical between the two sets.
        assert_eq!(aug.rho_l_kg_m3, si.rho_l_kg_m3);
        assert_eq!(aug.diffusion_m2_s, si.diffusion_m2_s);
        // The flow parameters carry the same slots into the ODE.
        let flow = aug.flow_parameters();
        assert_eq!(flow.mu_l_pa_s, 0.27);
        assert_eq!(flow.mu_s_pa_s, 0.035);
        assert_eq!(flow.rho_l_kg_m3, 1028.0);
        assert!(flow.is_valid());
    }

    #[test]
    fn parameter_pack_matches_compiled_bls_constants() {
        // The equilibrium pressure terms of bls::pressures are compiled
        // constants; pin them to the Table SI parameter pack so the two
        // cannot drift apart silently.
        let si = NiceParameters::table_si();
        assert_eq!(A_RADIUS_M, si.radius_m);
        assert_eq!(DELTA_STAR_M, si.gap_no_charge_m);
        assert_eq!(DELTA0_M, si.leaflet_thickness_m);
        assert_eq!(P_DELTA_PA, si.attraction_repulsion_pa);
        assert_eq!(M_REPULSION, si.repulsion_exponent);
        assert_eq!(N_ATTRACTION, si.attraction_exponent);
        assert_eq!(KA_N_M, si.area_modulus_n_m);
        assert_eq!(TEMP_K, si.temperature_k);
        assert_eq!(EPS_R, si.epsilon_r);
    }

    #[test]
    fn logistic_reproduces_plaksin_calibration_points() {
        // Plaksin 2014 Appendix: beta0/beta1 estimated from the King et al.
        // points (Rsr, N) = (28.7%, 34) and (52.9%, 45).
        let p = NiceParameters::table_si();
        assert!((success_rate_percent(34, &p) - 28.7).abs() < 0.6);
        assert!((success_rate_percent(45, &p) - 52.9).abs() < 0.6);
        // Monotone in N, bounded in (0, 100).
        assert!(success_rate_percent(0, &p) > 0.0);
        assert!(success_rate_percent(200, &p) < 100.0);
        assert!(success_rate_percent(50, &p) > success_rate_percent(40, &p));
    }

    #[test]
    fn spikes_for_ye_levels() {
        let p = NiceParameters::table_si();
        assert_eq!(spikes_for_success_rate(25.0, &p), Some(33));
        assert_eq!(spikes_for_success_rate(30.0, &p), Some(35));
        assert_eq!(spikes_for_success_rate(35.0, &p), Some(38));
        assert_eq!(spikes_for_success_rate(0.0, &p), None);
        assert_eq!(spikes_for_success_rate(100.0, &p), None);
    }

    #[test]
    fn intensity_conversion_matches_eq_a2() {
        // 585 kPa in the Table SI medium is ~11 W/cm^2 (the Ye 30% level
        // at 1.0 MHz), via I = P^2/(2*rho*c), rho*c = 1028*1515.
        let p = NiceParameters::table_si();
        let i = intensity_w_cm2(585.0e3, &p);
        assert!((i - 11.0).abs() < 0.15, "I = {i}");
        // Quadratic in pressure.
        let i2 = intensity_w_cm2(2.0 * 585.0e3, &p);
        assert!((i2 / i - 4.0).abs() < 1e-9);
    }

    #[test]
    fn tension_channel_boltzmann_and_current() {
        let ch = TensionGatedChannel::piezo1_nominal();
        assert!(ch.is_valid());
        assert!((ch.open_probability(ch.half_tension_n_m) - 0.5).abs() < 1e-12);
        assert!(ch.open_probability(0.0) < 0.01);
        assert!(ch.open_probability(20.0e-3) > 0.99);
        assert!(
            ch.open_probability(3.0e-3) > ch.open_probability(2.0e-3),
            "monotone in tension"
        );
        // Ohmic: zero at reversal, outward (positive) above it.
        assert_eq!(ch.current_ua_cm2(5.0e-3, ch.reversal_mv), 0.0);
        assert!(ch.current_ua_cm2(5.0e-3, 50.0) > 0.0);
    }

    #[test]
    fn augmented_dynamics_are_more_damped_than_reference() {
        // Same drive (0.5 MHz, 500 kPa): the viscosity-augmented set
        // (mu_L = 0.27, overdamped integrator — its regime) must deflect
        // less than the reference set (mu_L = 7e-4, full ODE), stay
        // finite, still deflect, and produce a non-degenerate (swinging)
        // capacitance cycle.
        let cm0 = 1.0;
        let v_rest = CorticalNeuron::V_REST_RS_MV;
        let reference = BilayerSonophoreDynamic::new(cm0, 0.5, 500.0e3, v_rest);
        let augmented = BilayerSonophoreDynamic::with_flow_parameters_overdamped(
            cm0,
            0.5,
            500.0e3,
            v_rest,
            FlowParameters::viscosity_augmented(),
        );
        let z_ref = reference.peak_deflection_m();
        let z_aug = augmented.peak_deflection_m();
        assert!(z_ref.is_finite() && z_aug.is_finite());
        assert!(z_aug > 0.2e-9, "augmented deflection vanished: {z_aug}");
        assert!(
            z_aug < z_ref,
            "augmented {z_aug} should be below reference {z_ref}"
        );
        // Non-degenerate cycle: C_m must swing across the carrier period
        // (the full-ODE stepper at mu_L = 0.27 silently records a
        // constant cycle — this assertion is the regression guard).
        let period_ms = 1.0 / (1.0e3 * 0.5);
        let (mut cmin, mut cmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..200 {
            let c = augmented.capacitance(period_ms * i as f64 / 200.0);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        assert!(
            cmin < 0.3 && cmax > 1.2,
            "augmented C_m cycle degenerate: [{cmin}, {cmax}]"
        );
        // Tension accessor: sampled peak over one period matches the retained peak.
        assert!(augmented.peak_tension_n_m() > 0.0);
        let period_ms = 1.0 / (1.0e3 * 0.5);
        let mut max_sampled = 0.0_f64;
        for i in 0..200 {
            let t = period_ms * i as f64 / 200.0;
            max_sampled = max_sampled.max(augmented.leaflet_tension_n_m(t));
        }
        assert!(
            (max_sampled / augmented.peak_tension_n_m() - 1.0).abs() < 0.05,
            "sampled tension peak {max_sampled} vs retained {}",
            augmented.peak_tension_n_m()
        );
    }

    #[test]
    fn sonic_matches_carrier_resolved_at_plaksin_fig2_condition() {
        // Plaksin Fig. 2 condition: 0.35 MHz, 100 kPa, 40 ms CW — the
        // paper's canonical response is a single post-stimulus AP. The
        // carrier-resolved slice produces it; the SONIC engine (the
        // production threshold engine) must agree.
        let params = NiceParameters::viscosity_augmented();
        let source = ye_source(&params, 0.35, 100.0e3);
        let period_ms = 1.0 / (1.0e3 * 0.35);
        let carrier_cfg = SliceConfig {
            membrane: params.membrane(),
            v_rest_mv: params.v_rest_mv,
            channel: None,
            i_bias_ua_cm2: 0.0,
            dt_ms: period_ms / 50.0,
            onset_ms: 5.0,
            offset_ms: 45.0,
            t_end_ms: 110.0,
        };
        let n_carrier = simulate_sonophore_slice(&carrier_cfg, &source).spike_count();
        assert_eq!(n_carrier, 1, "carrier-resolved Fig. 2 response");
        let sonic_cfg = SonicSliceConfig {
            channel: None,
            i_bias_ua_cm2: 0.0,
            dt_ms: 5.0e-3,
            cycle_samples: 64,
            onset_ms: 5.0,
            offset_ms: 45.0,
            t_end_ms: 110.0,
        };
        let n_sonic =
            simulate_sonophore_sonic(&sonic_cfg, &params.membrane(), params.v_rest_mv, &source)
                .spike_count();
        assert!(
            (1..=3).contains(&n_sonic),
            "SONIC Fig. 2 response {n_sonic}, carrier-resolved {n_carrier}"
        );
    }
}
