//! Tension-gated (mechanosensitive) channel driven by the sonophore's leaflet
//! tension — the MSC route of the npj framework.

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
