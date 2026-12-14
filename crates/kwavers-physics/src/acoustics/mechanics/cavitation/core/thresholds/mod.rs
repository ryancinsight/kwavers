//! Cavitation threshold models
//!
//! # Mathematical Specifications
//!
//! ## Theorem 1: Blake Threshold (Static Stability)
//! A gas bubble of undeformed radius $R_0$ in a liquid subjected to decreasing
//! ambient pressure becomes mechanically unstable and grows explosively when
//! the local static pressure drops below the Blake critical pressure $P_B$.
//!
//! **Derivation:**
//! The initial gas pressure satisfies the Young-Laplace condition:
//! $P_{g0} = P_0 - P_v + 2\sigma/R_0$
//! Instability occurs at the saddle point of the pressure-radius curve, giving
//! the critical radius $R_c = R_0\sqrt{3P_{g0}R_0/(2\sigma)}$ and
//! $$ P_B = P_v - \frac{4\sigma}{3R_0}\sqrt{\frac{2\sigma}{3P_{g0}R_0}} $$
//!
//! The **acoustic amplitude threshold** returned by [`blake_threshold`] is:
//! $$ P_\text{Blake} = P_0 - P_B $$
//!
//! ## Theorem 2: Transient Cavitation (Flynn/Neppiras)
//! For acoustic fields, transient (inertial) cavitation occurs when the mechanical
//! energy imparted to the bubble overcomes both hydrostatic and surface tension
//! forces, leading to a violent subsequent collapse ($R_{max}/R_0 \ge 2$).
//!
//! ## Theorem 3: Mechanical Index (MI)
//! MI is an empirical risk parameter correlating directly with the probability of
//! non-thermal bio-effects (inertial cavitation) under diagnostic ultrasound pulses.
//!
//! $$ MI = \frac{P_{neg, MPa}}{\sqrt{f_{c, MHz}}} $$
//! Regulatory FDA limits restrict $MI \le 1.9$ for human imaging.
//!
//! ## Theorem 4: Incubation-Time Criterion (Petrov et al. 2026)
//! The static criteria above ignore the loading history. The fracture-mechanics
//! incubation-time criterion (Petrov, Volkov, Yakupov & Gruzdkov, *Cybernetics
//! and Physics* 15(3):300–305, 2026) declares cavitation when the signed,
//! power-weighted pressure history over a trailing window of length $\tau$
//! (the incubation time) reaches the static threshold $P_s$:
//! $$ \frac{1}{\tau}\int_{t-\tau}^{t} \operatorname{sign}(P(t'))\,
//! \left|P(t')/P_s\right|^{\alpha} dt' \ge 1 $$
//! The inequality is a supremum over window placement: it must hold for
//! *some* trailing window. Compression and tension enter with opposite
//! signs. With $\tau$ identified
//! from pulse tests on water ($\tau \in [15.5, 16.8]\,\mu$s at 95 % confidence,
//! $\alpha = 1/2$), the criterion predicts a cavitation threshold that *grows
//! with frequency*, where the Blake threshold (Theorem 1, evaluated at the
//! resonant nucleus radius) is almost frequency-independent. See
//! [`IncubationTimeParams`], [`incubation_time_pulse_threshold`],
//! [`incubation_time_ultrasonic_threshold`], and the regime selector
//! [`select_threshold`], which resolves the Blake-vs-incubation-time variant
//! automatically from the excitation regime.

mod incubation;
mod resonance;
mod selection;
mod static_criteria;

pub use incubation::{
    incubation_time_pulse_threshold, incubation_time_pulse_threshold_band,
    incubation_time_ultrasonic_threshold, incubation_time_ultrasonic_threshold_article_eq7,
    IncubationTimeParams, PETROV_2026_MAX_FREQUENCY_HZ, PETROV_2026_MIN_FREQUENCY_HZ,
    PETROV_2026_PULSE_STATIC_THRESHOLD_PA, PETROV_2026_ULTRASONIC_STATIC_THRESHOLD_PA,
    PETROV_2026_WATER_ALPHA, PETROV_2026_WATER_TAU_MAX_S, PETROV_2026_WATER_TAU_MIN_S,
};
pub use resonance::resonant_radius_for_frequency;
pub use selection::{select_threshold, BlakeParams, Excitation, SelectedThreshold};
pub use static_criteria::{
    blake_critical_radius, blake_threshold, flynn_criterion, flynn_threshold, neppiras_threshold,
    ThresholdModel,
};

#[cfg(test)]
mod tests;
