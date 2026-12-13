//! Regime selection across the threshold family: Blake (static) versus the
//! incubation-time criterion (dynamic), resolved from the excitation regime.

use super::incubation::{
    incubation_time_pulse_threshold, incubation_time_ultrasonic_threshold, IncubationTimeParams,
    PETROV_2026_MIN_FREQUENCY_HZ,
};
use super::static_criteria::blake_threshold;

// ============================================================================
// Regime selection across the threshold family
// ============================================================================
//
// The incubation-time criterion and the Blake criterion are sibling variants
// of one threshold family: Blake is the *static* threshold for a specified
// nucleus; the incubation-time criterion is the *dynamic* threshold, a
// functional of the loading history. Which one governs is a property of the
// excitation regime, not a call-site preference, so the choice is made here,
// once, by [`select_threshold`], and resolved into the closed enum
// [`SelectedThreshold`] whose `threshold_amplitude` dispatches by `match` —
// the same statically-dispatched closed-enum idiom as [`ThresholdModel`] /
// `CavitationModel::compute_threshold` in this module family. No trait
// objects, no vtable: the variant is fixed at construction time and each arm
// inlines its concrete criterion function.

/// Blake criterion parameters, bundled for the regime selector. Evaluation
/// delegates to [`blake_threshold`] unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlakeParams {
    /// Surface tension σ [N/m].
    pub surface_tension: f64,
    /// Nucleus (undeformed) radius $R_0$ [\m].
    pub initial_radius: f64,
    /// Ambient pressure $P_0$ [\Pa].
    pub ambient_pressure: f64,
    /// Vapour pressure $P_v$ [\Pa].
    pub vapor_pressure: f64,
}

impl BlakeParams {
    /// Blake threshold amplitude [\Pa] via [`blake_threshold`].
    #[must_use]
    pub fn threshold_amplitude(&self) -> f64 {
        blake_threshold(
            self.surface_tension,
            self.initial_radius,
            self.ambient_pressure,
            self.vapor_pressure,
        )
    }
}

/// The excitation regime that decides which threshold criterion governs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Excitation {
    /// Static or quasi-static loading: no finite tension-phase timescale.
    /// The static (Blake) criterion governs.
    QuasiStatic,
    /// A single triangular pulse of the given duration [\s] (the article's
    /// pulse loading, Eqs. (4)–(6)).
    Pulse {
        /// Pulse duration $T$ [\s].
        duration_s: f64,
    },
    /// Continuous harmonic loading at the given frequency [\Hz] (the
    /// article's ultrasonic loading, Eq. (7)).
    Harmonic {
        /// Frequency $f$ [\Hz].
        frequency_hz: f64,
    },
}

/// A threshold criterion resolved from the excitation regime by
/// [`select_threshold`]: a closed enum whose variants are the concrete
/// criteria, with statically dispatched evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectedThreshold {
    /// Static criterion: Blake threshold for the bundled nucleus.
    Blake(BlakeParams),
    /// Dynamic criterion under pulse loading (Eqs. (5)–(6)). The single
    /// value is evaluated at `params.tau_max`, the upper end of the
    /// identified interval. Because the pulse threshold increases with τ,
    /// this is the **highest** value in the identified band — the least
    /// conservative end for a cavitation-safety check, which is governed
    /// by the band's lower end. [`incubation_time_pulse_threshold_band`](super::incubation_time_pulse_threshold_band)
    /// exposes the full interval; safety consumers should use its lower
    /// end (issue #1685).
    IncubationTimePulse {
        /// Pulse duration $T$ [\s].
        duration_s: f64,
        /// Criterion parameters.
        params: IncubationTimeParams,
    },
    /// Dynamic criterion under harmonic loading (Theorem 4: supremum over
    /// window placement, minimum over the τ interval; see
    /// [`incubation_time_ultrasonic_threshold`]).
    IncubationTimeUltrasonic {
        /// Frequency $f$ [\Hz].
        frequency_hz: f64,
        /// Criterion parameters.
        params: IncubationTimeParams,
    },
}

impl SelectedThreshold {
    /// Threshold amplitude [\Pa] of the selected criterion (statically
    /// dispatched `match`; each arm calls its concrete criterion function).
    #[must_use]
    pub fn threshold_amplitude(&self) -> f64 {
        match self {
            Self::Blake(p) => p.threshold_amplitude(),
            Self::IncubationTimePulse { duration_s, params } => {
                incubation_time_pulse_threshold(*duration_s, params.tau_max, params)
            }
            Self::IncubationTimeUltrasonic {
                frequency_hz,
                params,
            } => incubation_time_ultrasonic_threshold(*frequency_hz, params),
        }
    }

    /// Whether the dynamic (incubation-time) criterion was selected.
    #[must_use]
    pub fn is_incubation_time(&self) -> bool {
        !matches!(self, Self::Blake(_))
    }
}

/// Select the governing threshold criterion from the excitation regime.
///
/// # Regime boundary
///
/// The article states no explicit numeric Blake↔ITC boundary; the rule below
/// is built from its own validity statements — the comparison of the
/// tension-phase timescale with the incubation time — and is documented here
/// as a modelling decision:
///
/// - **Quasi-static** excitation → **Blake** (the static criterion).
/// - **Pulse** of duration $T$: the incubation-time criterion governs while
///   the pulse is short on the incubation scale, $T \le τ_{max}$ (the
///   article's identification data all have $T < τ_{min}$). For
///   $T > τ_{max}$ the pulse is quasi-static relative to the incubation time
///   and the static nucleus criterion (Blake) governs. **The boundary
///   $T = τ_{max}$ is owned by the incubation-time side.**
/// - **Harmonic** loading: the incubation-time criterion is the article's
///   model across its whole validated ultrasonic band, so it governs for
///   $f \ge$ [`PETROV_2026_MIN_FREQUENCY_HZ`] (1 kHz, the band edge in the
///   article's Fig. 2, owned by the incubation-time side). Below 1 kHz the
///   tension half-period exceeds 500 µs ≈ 30τ, each half-cycle is
///   quasi-static, and Blake governs. (Within the band, the criterion's
///   frequency dependence is strongest where the tension half-period
///   $1/(2f)$ is comparable to or shorter than τ, i.e. $f \gtrsim 1/(2τ)$;
///   below that the window spans the full tension phase and the criterion
///   limits to $P_s$, as the article's curve shows.)
///
/// # Behaviour at the boundary — the criteria do NOT agree there
///
/// The switch is **discontinuous**, and this is a finding, not something to
/// smooth over. The criteria agree in the quasi-static limit only if
/// $P_s = P_B$. Measured with the article's own inputs (validation report):
/// at the pulse boundary $T = τ_{max}$ the incubation-time value is
/// $P_s(\alpha+1)^{1/\alpha}$ = 225.0 kPa against a Blake value of
/// ≈ 101–144 kPa (nucleus-dependent); at the harmonic band edge (1 kHz) the
/// incubation-time value is $P_s$ = 15.0 kPa against Blake's ≈ 101.3 kPa at
/// the resonant radius — a ≈ 6.8× downward jump, dominated by the article's
/// two different $P_s$ identifications (0.1 MPa pulse vs 0.015 MPa
/// ultrasonic). Callers crossing the boundary must expect the jump.
#[must_use]
pub fn select_threshold(
    excitation: &Excitation,
    blake: BlakeParams,
    incubation: IncubationTimeParams,
) -> SelectedThreshold {
    match *excitation {
        Excitation::QuasiStatic => SelectedThreshold::Blake(blake),
        Excitation::Pulse { duration_s } => {
            if duration_s <= incubation.tau_max {
                SelectedThreshold::IncubationTimePulse {
                    duration_s,
                    params: incubation,
                }
            } else {
                SelectedThreshold::Blake(blake)
            }
        }
        Excitation::Harmonic { frequency_hz } => {
            if frequency_hz >= PETROV_2026_MIN_FREQUENCY_HZ {
                SelectedThreshold::IncubationTimeUltrasonic {
                    frequency_hz,
                    params: incubation,
                }
            } else {
                SelectedThreshold::Blake(blake)
            }
        }
    }
}
