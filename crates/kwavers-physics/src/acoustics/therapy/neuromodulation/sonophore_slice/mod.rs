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
mod channel;
mod parameters;
mod slice;
mod sonic_slice;
mod success_rate;
mod ye;

pub use channel::TensionGatedChannel;
pub use parameters::{
    intensity_w_cm2, NiceParameters, MU_L_FITTED_PA_S, MU_L_SENSITIVITY_BAND_PA_S,
};
pub use slice::{simulate_sonophore_slice, SliceConfig};
pub use sonic_slice::{simulate_sonophore_sonic, SonicSliceConfig};
pub use success_rate::{spikes_for_success_rate, success_rate_percent};
pub use ye::{
    ye_spike_count, ye_spike_count_carrier_resolved, ye_threshold_pressure_pa,
    OVERDAMPED_MU_L_MIN_PA_S, YE_ONSET_MS, YE_PULSE_MS, YE_T_END_MS,
};

#[cfg(test)]
mod tests;
