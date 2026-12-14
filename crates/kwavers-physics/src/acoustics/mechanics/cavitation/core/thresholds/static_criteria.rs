//! Static and empirical nucleus criteria: Blake (Theorem 1), Neppiras and
//! Flynn (Theorem 2), and the [`ThresholdModel`] selector of the
//! per-cell cavitation model.

/// Cavitation threshold models
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdModel {
    /// Blake threshold (Static pressure instability point)
    Blake,
    /// Neppiras threshold (Acoustic pressure transient limit)
    Neppiras,
    /// Apfel-Holland mechanical index (Empirical bio-effect risk)
    MechanicalIndex,
    /// Flynn threshold (Violent collapse criterion, $R_{max}/R_0 \ge 2$)
    Flynn,
}

/// Calculate the Blake threshold: the acoustic rarefaction amplitude `Pa` at
/// which a gas nucleus of radius `initial_radius` undergoes unbounded growth.
///
/// # Derivation (Blake 1949; Apfel 1984)
///
/// For a spherical nucleus in mechanical equilibrium with the surrounding liquid,
/// the total pressure that must be overcome to cause unbounded growth is found by
/// locating the saddle-point of the Rayleigh-Plesset pressure curve:
///
/// ```text
/// P_g0 = P_0 − P_v + 2σ/R_0                 [Young-Laplace equilibrium]
/// R_c  = R_0 · √(3 P_g0 R_0 / (2σ))          [critical radius]
/// P_B  = P_v − (4σ/(3R_0)) · √(2σ/(3 P_g0 R_0))   [Blake static pressure]
/// ```
///
/// The function returns the **acoustic amplitude threshold** (positive, Pa):
///
/// ```text
/// P_Blake = P_0 − P_B = (P_0 − P_v) + (4σ/(3R_0)) · √(2σ/(3 P_g0 R_0))
/// ```
///
/// Cavitation is initiated when the local acoustic pressure `p` satisfies
/// `p < −P_Blake` (rarefaction exceeds the threshold).
///
/// # Physical limits
/// - R_0 → ∞: P_Blake → P_0 − P_v  (surface tension negligible)
/// - R_0 → 0: P_Blake → ∞  (tiny nuclei are very stable)
///
/// Returns `f64::INFINITY` for a non-positive nucleus radius or a negative
/// surface tension (no finite threshold), following the guard convention of
/// [`blake_critical_radius`]; σ = 0 stays on the formula path. The tests are
/// carry explicit NaN disjuncts so they also return `INFINITY` for NaN radius or
/// surface tension: a plain `<= 0.0` test is false for NaN, which then
/// propagated through the formula and was masked by the trailing
/// `.max(0.0)` into a returned 0.0 — a threshold of zero, falsely claiming
/// cavitation at zero acoustic amplitude (physics review 2026-11-27; the
/// R₀ = 0 instance of the same mask was the libR19 fix).
#[must_use]
pub fn blake_threshold(
    surface_tension: f64,  // [N/m]
    initial_radius: f64,   // [m]
    ambient_pressure: f64, // [Pa]
    vapor_pressure: f64,   // [Pa]
) -> f64 {
    if initial_radius <= 0.0
        || initial_radius.is_nan()
        || surface_tension < 0.0
        || surface_tension.is_nan()
    {
        return f64::INFINITY;
    }

    // Equilibrium gas pressure (Young-Laplace)
    let p_g0 = (ambient_pressure - vapor_pressure + 2.0 * surface_tension / initial_radius)
        .max(f64::EPSILON);

    // Blake critical static pressure:  P_B = P_v − (4σ/(3R_0)) · √(2σ/(3 P_g0 R_0))
    let p_blake = vapor_pressure
        - (4.0 * surface_tension / (3.0 * initial_radius))
            * (2.0 * surface_tension / (3.0 * p_g0 * initial_radius)).sqrt();

    // Return acoustic amplitude threshold (always non-negative)
    (ambient_pressure - p_blake).max(0.0)
}

/// Blake critical radius `R_c` \`m`: the radius at which a gas nucleus of
/// undeformed radius `initial_radius` crosses the static-stability saddle point
/// and begins unbounded growth (Chapter 5 Theorem 5.3). Companion to
/// [`blake_threshold`], which returns the pressure at the same saddle point.
///
/// ```text
/// P_g0 = P_0 − P_v + 2σ/R_0           [Young-Laplace equilibrium gas pressure]
/// R_c  = R_0 · √(3 P_g0 R_0 / (2σ))
/// ```
///
/// `R_c > R_0` whenever `P_0 > P_v` (the bubble must grow past equilibrium to go
/// unstable). Returns `f64::INFINITY` for non-positive surface tension or radius
/// (no restoring curvature ⇒ no finite saddle).
#[must_use]
pub fn blake_critical_radius(
    surface_tension: f64,  // [N/m]
    initial_radius: f64,   // [m]
    ambient_pressure: f64, // [Pa]
    vapor_pressure: f64,   // [Pa]
) -> f64 {
    if surface_tension <= 0.0 || initial_radius <= 0.0 {
        return f64::INFINITY;
    }
    let p_g0 = (ambient_pressure - vapor_pressure + 2.0 * surface_tension / initial_radius)
        .max(f64::EPSILON);
    initial_radius * (3.0 * p_g0 * initial_radius / (2.0 * surface_tension)).sqrt()
}

/// Calculate Neppiras threshold
/// Based on Neppiras (1980): "Acoustic cavitation"
///
/// Returns `f64::INFINITY` for a non-positive nucleus radius (no nucleus ⇒ no
/// finite threshold), following the guard convention of [`blake_critical_radius`].
#[must_use]
pub fn neppiras_threshold(
    ambient_pressure: f64, // [Pa]
    vapor_pressure: f64,   // [Pa]
    surface_tension: f64,  // [N/m]
    nucleus_radius: f64,   // [m]
) -> f64 {
    if nucleus_radius <= 0.0 {
        return f64::INFINITY;
    }

    // Threshold for transient cavitation
    let hydrostatic = ambient_pressure - vapor_pressure;
    let surface = 2.0 * surface_tension / nucleus_radius;

    0.5 * (hydrostatic + surface)
}

/// Calculate Flynn threshold for violent cavitation
/// Based on Flynn (1964): "Physics of Acoustic Cavitation in Liquids"
///
/// Returns `f64::INFINITY` for a non-positive nucleus radius (no nucleus ⇒ no
/// finite threshold), following the guard convention of [`blake_critical_radius`].
#[must_use]
pub fn flynn_threshold(
    ambient_pressure: f64, // [Pa]
    vapor_pressure: f64,   // [Pa]
    surface_tension: f64,  // [N/m]
    nucleus_radius: f64,   // [m]
) -> f64 {
    use kwavers_core::constants::cavitation::FLYNN_COLLAPSE_COEFFICIENT;

    if nucleus_radius <= 0.0 {
        return f64::INFINITY;
    }

    // P_Flynn = α * (P_0 + 2σ/R_n) - P_v, where α ≈ 0.83 (Flynn 1964)
    FLYNN_COLLAPSE_COEFFICIENT.mul_add(
        ambient_pressure + 2.0 * surface_tension / nucleus_radius,
        -vapor_pressure,
    )
}

/// Flynn's criterion for violent collapse
/// Based on Flynn (1964): "Physics of acoustic cavitation in liquids"
#[must_use]
pub fn flynn_criterion(
    max_radius: f64,     // [m]
    initial_radius: f64, // [m]
) -> bool {
    // Violent collapse when R_max/R_0 > 2
    max_radius / initial_radius > 2.0
}
