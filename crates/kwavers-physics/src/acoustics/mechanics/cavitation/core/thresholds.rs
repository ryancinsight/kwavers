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

// ============================================================================
// Incubation-time criterion (Petrov et al. 2026)
// ============================================================================
//
// Source: D. A. Petrov, A. A. Volkov, V. S. Yakupov, D. A. Gruzdkov,
// "Cavitation threshold of water: fracture mechanics model with an identified
// incubation time versus formal and data-driven models", Cybernetics and
// Physics 15(3), 300–305 (2026), DOI 10.35470/2226-4116-2026-15-3-300-305.
//
// Threshold definition (pinned): every function in this section returns a
// **peak tensile (rarefaction) acoustic pressure amplitude** in Pa — a
// positive magnitude, with cavitation when the rarefaction exceeds it. This
// is the same convention as [`blake_threshold`]'s return value. The article's
// Blake formula (its Eq. (1)) is exactly `blake_threshold(σ, R₀, P₀, 0)`: the
// article neglects vapour pressure, so its curve sits ≈ 2.4 kPa above the
// canonical kwavers value (which carries P_v) at 1 MHz — a documented offset,
// not a discrepancy (see the tests).
//
// Convention finding for issue #1249 (recorded, not resolved): the article is
// unambiguously in the *amplitude* convention. kwavers also carries a second
// convention elsewhere — `kwavers_core`'s thermo `cavitation_threshold`
// returns a *negative tension* (an absolute-liquid-pressure-style signed
// value, `-(P₀ - P_v - √(2σ/3R))`). The incubation-time functions here follow
// the amplitude convention of this module, matching the article.

/// Identified incubation time for water, lower end of the 95 % confidence
/// interval: τ = 15.5 µs (Petrov et al. 2026, §3.2; SPS construction with
/// m = 100 sums, q = 5, exact on the T < τ branch of Eq. (5)).
pub const PETROV_2026_WATER_TAU_MIN_S: f64 = 15.5e-6;
/// Identified incubation time for water, upper end of the 95 % confidence
/// interval: τ = 16.8 µs (Petrov et al. 2026, §3.2).
pub const PETROV_2026_WATER_TAU_MAX_S: f64 = 16.8e-6;
/// Criterion exponent for water: α = 1/2 (Gruzdkov & Petrov 2008, via
/// Petrov et al. 2026, §3.2).
pub const PETROV_2026_WATER_ALPHA: f64 = 0.5;
/// Static threshold used for the pulse identification: P_s = 0.1 MPa
/// (Petrov et al. 2026, §3.2).
pub const PETROV_2026_PULSE_STATIC_THRESHOLD_PA: f64 = 0.1e6;
/// Static threshold used for the ultrasonic application: P_s = 0.015 MPa,
/// set equal to the low-frequency limit of the lower Esche curve
/// (Petrov et al. 2026, §3.3).
pub const PETROV_2026_ULTRASONIC_STATIC_THRESHOLD_PA: f64 = 0.015e6;
/// Lowest frequency of the article's ultrasonic application (Fig. 2):
/// 1 kHz. Also the regime selector's harmonic boundary (see
/// [`select_threshold`]).
pub const PETROV_2026_MIN_FREQUENCY_HZ: f64 = 1.0e3;
/// Highest frequency of the article's ultrasonic application (Fig. 2): 1 MHz.
pub const PETROV_2026_MAX_FREQUENCY_HZ: f64 = 1.0e6;

/// Parameters of the incubation-time criterion (Petrov et al. 2026, Eq. (3)).
///
/// The criterion treats the liquid as a continuum: there is no nuclei
/// population. Nuclei content enters only implicitly through the
/// sample-dependent static threshold `static_threshold` (the article's
/// $P_s$). The identified incubation time is an interval
/// $[τ_{min}, τ_{max}]$ (a 95 % confidence interval from the pulse tests),
/// not a point value; the pulse threshold is therefore a band and the
/// ultrasonic threshold (Eq. (7)) is the minimum over the interval.
///
/// Validity regime (as stated by the article): water at room temperature;
/// identification from triangular pulses of 2.9–6 µs (all with $T < τ$);
/// ultrasonic application for harmonic loading at 1 kHz–1 MHz with the
/// pulse-identified τ carried over unchanged. The article's identified values
/// are inputs here — they are not refitted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncubationTimeParams {
    /// Lower end of the identified incubation-time interval τ [\s].
    pub tau_min: f64,
    /// Upper end of the identified incubation-time interval τ [\s].
    pub tau_max: f64,
    /// Static cavitation threshold $P_s$ [\Pa] (amplitude convention).
    pub static_threshold: f64,
    /// Dimensionless criterion exponent α.
    pub alpha: f64,
}

impl IncubationTimeParams {
    /// The article's water parameters with the pulse-identification static
    /// threshold $P_s$ = 0.1 MPa (§3.2).
    #[must_use]
    pub fn petrov_2026_water_pulse() -> Self {
        Self {
            tau_min: PETROV_2026_WATER_TAU_MIN_S,
            tau_max: PETROV_2026_WATER_TAU_MAX_S,
            static_threshold: PETROV_2026_PULSE_STATIC_THRESHOLD_PA,
            alpha: PETROV_2026_WATER_ALPHA,
        }
    }

    /// The article's water parameters with the ultrasonic static threshold
    /// $P_s$ = 0.015 MPa (§3.3; low-frequency limit of the lower Esche curve).
    /// Only $P_s$ differs from [`Self::petrov_2026_water_pulse`] — the τ
    /// interval is carried over without any change, as in the article.
    #[must_use]
    pub fn petrov_2026_water_ultrasonic() -> Self {
        Self {
            tau_min: PETROV_2026_WATER_TAU_MIN_S,
            tau_max: PETROV_2026_WATER_TAU_MAX_S,
            static_threshold: PETROV_2026_ULTRASONIC_STATIC_THRESHOLD_PA,
            alpha: PETROV_2026_WATER_ALPHA,
        }
    }

    /// Parameter sanity: positive finite τ interval, $P_s$ and α. NaN fails
    /// every comparison and is therefore invalid.
    fn is_valid(&self) -> bool {
        self.tau_min.is_finite()
            && self.tau_max.is_finite()
            && self.tau_min > 0.0
            && self.tau_max >= self.tau_min
            && self.static_threshold.is_finite()
            && self.static_threshold > 0.0
            && self.alpha.is_finite()
            && self.alpha > 0.0
    }
}

/// Incubation-time threshold for a triangular pulse of duration
/// `duration_s` [\s] at a single incubation time `tau_s` [\s]:
/// Petrov et al. (2026), Eqs. (5)–(6).
///
/// The pulse $P(t) = A(1 - t/T)$ acts at a free surface; the threshold
/// amplitude $A^{*}$ is the smallest amplitude for which the criterion (3)
/// holds at some depth (the maximising depth is $cT/2$ for $T \ge τ$ and
/// $cτ/2$ for $T < τ$). With $\xi = τ/T$:
///
/// ```text
/// (A*/P_s)^α = φ(ξ) = (α+1)·ξ / [1 − (1−ξ)^(α+1)]   (ξ ≤ 1)
///                   = (α+1)·ξ                          (ξ > 1)
/// ```
///
/// φ is continuous at ξ = 1 (both branches give α+1) and φ → 1 as ξ → 0:
/// the criterion returns its static threshold $P_s$ for quasi-static pulses.
///
/// Returns the threshold **amplitude** [\Pa]. Returns `f64::INFINITY` for
/// non-positive duration or τ, or invalid parameters, following this module's
/// guard convention (no finite threshold).
#[must_use]
pub fn incubation_time_pulse_threshold(
    duration_s: f64,
    tau_s: f64,
    params: &IncubationTimeParams,
) -> f64 {
    if duration_s <= 0.0
        || duration_s.is_nan()
        || tau_s <= 0.0
        || tau_s.is_nan()
        || !params.is_valid()
    {
        return f64::INFINITY;
    }
    let alpha = params.alpha;
    let xi = tau_s / duration_s;
    let phi = if xi > 1.0 {
        (alpha + 1.0) * xi
    } else if xi < 1.0e-3 {
        // Series for 1 − (1−ξ)^(α+1) = (α+1)ξ·[1 − αξ/2 + α(α−1)ξ²/6 − …],
        // avoiding cancellation in the closed form as ξ → 0.
        1.0 / (1.0 - 0.5 * alpha * xi + alpha * (alpha - 1.0) * xi * xi / 6.0)
    } else {
        (alpha + 1.0) * xi / (1.0 - (1.0 - xi).powf(alpha + 1.0))
    };
    params.static_threshold * phi.powf(1.0 / alpha)
}

/// Incubation-time pulse threshold band over the identified τ interval:
/// `(lower, upper)` = the thresholds at `params.tau_min` and `params.tau_max`
/// (the threshold increases with τ on both branches of Eq. (5), so the
/// interval endpoints bound the band — this is the band plotted against the
/// Besov et al. pulse data in the article's Fig. 1). The band is a confidence
/// band for τ, not a prediction band (article, §3.2).
#[must_use]
pub fn incubation_time_pulse_threshold_band(
    duration_s: f64,
    params: &IncubationTimeParams,
) -> (f64, f64) {
    let a = incubation_time_pulse_threshold(duration_s, params.tau_min, params);
    let b = incubation_time_pulse_threshold(duration_s, params.tau_max, params);
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// The window integral of Eq. (7): $H(x) = \int_0^x \psi(z)\,dz$ with
/// $\psi(z) = \operatorname{sign}(\cos z)\,|\cos z|^\alpha$.
///
/// ψ has zero mean over a period, so $H$ is $2\pi$-periodic; the argument is
/// reduced mod $2\pi$ and the integral is evaluated by tanh-sinh
/// (double-exponential) quadrature, split at the sign changes of $\cos z$
/// ($\pi/2$, $3\pi/2$) where $|\cos z|^\alpha$ has its endpoint singularities
/// for $\alpha < 1$.
fn incubation_window_integral(x: f64, alpha: f64) -> f64 {
    use std::f64::consts::{FRAC_PI_2, PI};
    let two_pi = 2.0 * PI;
    let mut y = x % two_pi;
    if y < 0.0 {
        y += two_pi;
    }
    if y == 0.0 {
        return 0.0;
    }
    let mut edges = [0.0; 4];
    let mut n = 0;
    edges[n] = 0.0;
    n += 1;
    if FRAC_PI_2 < y {
        edges[n] = FRAC_PI_2;
        n += 1;
    }
    if 3.0 * FRAC_PI_2 < y {
        edges[n] = 3.0 * FRAC_PI_2;
        n += 1;
    }
    edges[n] = y;
    n += 1;
    let mut total = 0.0;
    for w in edges[..n].windows(2) {
        total += incubation_window_integral_segment(w[0], w[1], alpha);
    }
    total
}

/// Tanh-sinh quadrature of ψ over one sign-constant segment `[a, b]`.
fn incubation_window_integral_segment(a: f64, b: f64, alpha: f64) -> f64 {
    use std::f64::consts::PI;
    const N: i32 = 200;
    const H_STEP: f64 = 0.02;
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for k in -N..=N {
        let t = f64::from(k) * H_STEP;
        let arg = 0.5 * PI * t.sinh();
        let u = arg.tanh();
        let w = 0.5 * PI * t.cosh() / arg.cosh().powi(2);
        let c = (mid + half * u).cos();
        sum += w * c.signum() * c.abs().powf(alpha);
    }
    sum * H_STEP * half
}

/// Minimum over the identified τ interval of the single-τ ultrasonic
/// threshold, in the two evaluations distinguished by issue #1685:
///
/// - `absolute = true` — the criterion as stated (Theorem 4): the window
///   placement is optimised, giving $(\omega\tau/2)/|H(\omega\tau/2)|$
///   (see [`incubation_time_ultrasonic_threshold`]).
/// - `absolute = false` — the article's printed Eq. (7): the
///   tension-centred window only, $(\omega\tau/2)/H(\omega\tau/2)$,
///   infinite wherever $H \le 0$ (see
///   [`incubation_time_ultrasonic_threshold_article_eq7`]).
///
/// The minimum is located by a uniform scan over the τ interval followed
/// by golden-section refinement within the bracketing scan step.
fn incubation_ultrasonic_min_over_tau(
    frequency_hz: f64,
    params: &IncubationTimeParams,
    absolute: bool,
) -> f64 {
    use std::f64::consts::PI;
    let omega = 2.0 * PI * frequency_hz;
    let threshold_at = |tau: f64| -> f64 {
        let h = incubation_window_integral(0.5 * omega * tau, params.alpha);
        let denom = if absolute { h.abs() } else { h };
        if denom > 0.0 {
            params.static_threshold * ((0.5 * omega * tau) / denom).powf(1.0 / params.alpha)
        } else {
            f64::INFINITY
        }
    };

    const SAMPLES: usize = 1024;
    let span = params.tau_max - params.tau_min;
    let mut best = f64::INFINITY;
    let mut best_tau = params.tau_min;
    for i in 0..=SAMPLES {
        let tau = params.tau_min + span * (i as f64 / SAMPLES as f64);
        let v = threshold_at(tau);
        if v < best {
            best = v;
            best_tau = tau;
        }
    }
    if !best.is_finite() {
        return f64::INFINITY;
    }
    // Golden-section refinement within the bracketing scan step.
    let step = span / SAMPLES as f64;
    let mut lo = (best_tau - step).max(params.tau_min);
    let mut hi = (best_tau + step).min(params.tau_max);
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = threshold_at(c);
    let mut fd = threshold_at(d);
    for _ in 0..80 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = threshold_at(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = threshold_at(d);
        }
    }
    best.min(fc).min(fd)
}

/// Incubation-time threshold for harmonic (ultrasonic) loading
/// $P(t) = A\sin\omega t$: the incubation-time criterion (Theorem 4)
/// evaluated as stated — supremum over window placement, minimum over the
/// identified τ interval.
///
/// The criterion declares cavitation when the signed windowed integral
/// reaches 1 for *some* trailing window of length τ. For harmonic loading
/// the window integral $F(t)$ is antiperiodic with the half-period —
/// $F(t + T/2) = -F(t)$, because $\psi(z + \pi) = -\psi(z)$ — so the
/// supremum over placements is attained at a centred window and equals
/// the centred window's magnitude:
///
/// ```text
/// (A*/P_s)^α = min over τ ∈ [τ_min, τ_max] of  (ωτ/2) / |∫₀^{ωτ/2} ψ(z) dz|,
/// ψ(z) = sign(cos z)·|cos z|^α
/// ```
///
/// The minimisation over the τ interval is the article's, not a fit: for
/// a single τ the threshold diverges whenever τ is an exact multiple of
/// the period (the window integral cancels). With the placement supremum
/// taken, the result is **finite for every positive frequency** whenever
/// $\tau_{min} < \tau_{max}$: $H$ vanishes only at isolated points, so
/// the interval always contains windows with $H \ne 0$. As
/// $\omega\tau \to 0$ the threshold tends to $P_s$.
///
/// # Departure from the article's printed curve (issue #1685)
///
/// The article's Eq. (7) as printed omits the placement supremum: it
/// evaluates only the window centred on a tension peak. Its Fig. 2 curve
/// therefore diverges on whole frequency bands (65–119 kHz, and five
/// narrower bands above it up to 1 MHz) and sits ≈ 13 % above the
/// criterion at 1 MHz (28.0 MPa against 24.8 MPa). The bands are an
/// artefact of the single-window evaluation, not a prediction that water
/// never cavitates there — under the criterion as stated the threshold
/// at 100 kHz is ≈ 266 kPa. The printed evaluation is preserved verbatim
/// as [`incubation_time_ultrasonic_threshold_article_eq7`] for figure
/// parity; this function — the one [`select_threshold`] routes to —
/// implements the criterion. Where the printed curve's minimising τ has
/// $H > 0$ the two evaluations coincide.
///
/// Returns the threshold **amplitude** [\Pa]. Returns `f64::INFINITY`
/// for non-positive frequency or invalid parameters, following this
/// module's guard convention, and in the degenerate single-τ case
/// ($\tau_{min} = \tau_{max}$) when that τ is an exact multiple of the
/// period — the article's own divergence statement, a property of a
/// point τ rather than of a band.
#[must_use]
pub fn incubation_time_ultrasonic_threshold(
    frequency_hz: f64,
    params: &IncubationTimeParams,
) -> f64 {
    if frequency_hz <= 0.0 || frequency_hz.is_nan() || !params.is_valid() {
        return f64::INFINITY;
    }
    incubation_ultrasonic_min_over_tau(frequency_hz, params, true)
}

/// The article's printed Eq. (7) evaluation of the incubation-time
/// threshold for harmonic loading, retained for figure parity:
/// Petrov et al. (2026), Eq. (7) and Fig. 2 curve 1.
///
/// ```text
/// (A*/P_s)^α = min over τ ∈ [τ_min, τ_max] of  (ωτ/2) / ∫₀^{ωτ/2} ψ(z) dz,
/// ψ(z) = sign(cos z)·|cos z|^α
/// ```
///
/// As printed, the formula evaluates only the window centred on a tension
/// peak — it does **not** take the supremum over window placement that
/// the criterion (Theorem 4) states. Where no τ in the interval gives a
/// positive window integral it returns `f64::INFINITY`, and the article's
/// plotted curve shows the corresponding spike band (digitized polyline
/// maximum ≈ 1.7×10⁵ kPa around 120–190 kHz, above its Fig. 2 frame).
/// The infinite bands are an artefact of the single-window evaluation:
/// the criterion as stated is met at finite amplitude at every frequency
/// (see [`incubation_time_ultrasonic_threshold`], the value
/// [`select_threshold`] returns). Use this function only to reproduce the
/// article's figure; do not hand it to safety consumers (issue #1685).
///
/// Returns the threshold **amplitude** [\Pa]; `f64::INFINITY` for
/// non-positive frequency or invalid parameters, following this module's
/// guard convention.
#[must_use]
pub fn incubation_time_ultrasonic_threshold_article_eq7(
    frequency_hz: f64,
    params: &IncubationTimeParams,
) -> f64 {
    if frequency_hz <= 0.0 || frequency_hz.is_nan() || !params.is_valid() {
        return f64::INFINITY;
    }
    incubation_ultrasonic_min_over_tau(frequency_hz, params, false)
}

/// Resonant nucleus radius $R_r$ for frequency `frequency_hz` [\Hz], from the
/// article's resonance relation (Petrov et al. 2026, Eq. (2)):
///
/// ```text
/// f = (1/(2πR_r)) · √[ (3κ/ρ) · (P₀ + 2σ/R_r) ]
/// ```
///
/// (As printed, the bracket contains only $P_0 + 2\sigma/R_r$.) $f$ is
/// strictly decreasing in $R_r$; the equation is solved by bisection on
/// $\ln R_r$ over [1 nm, 10 m]. The article's Blake curve (its Fig. 2,
/// curve 2) is [`blake_threshold`] evaluated at this radius with vapour
/// pressure neglected: $P_B(R_r(f))$ rises from ≈ $P_0$ at 1 kHz by < 10 %
/// to 1 MHz, with $R_r$ = 3.2 mm at 1 kHz and 3.8 µm at 1 MHz.
///
/// Returns `f64::INFINITY` for non-physical inputs or a frequency outside
/// the bracketed range, following this module's guard convention.
#[must_use]
pub fn resonant_radius_for_frequency(
    frequency_hz: f64,     // [Hz]
    ambient_pressure: f64, // [Pa]
    surface_tension: f64,  // [N/m]
    density: f64,          // [kg/m³]
    polytropic_index: f64, // [-]
) -> f64 {
    use std::f64::consts::PI;
    if frequency_hz <= 0.0
        || frequency_hz.is_nan()
        || ambient_pressure <= 0.0
        || ambient_pressure.is_nan()
        || surface_tension < 0.0
        || surface_tension.is_nan()
        || density <= 0.0
        || density.is_nan()
        || polytropic_index <= 0.0
        || polytropic_index.is_nan()
    {
        return f64::INFINITY;
    }
    let freq_of = |r: f64| -> f64 {
        (1.0 / (2.0 * PI * r))
            * ((3.0 * polytropic_index / density) * (ambient_pressure + 2.0 * surface_tension / r))
                .sqrt()
    };
    let (mut lo, mut hi) = (1.0e-9_f64.ln(), 10.0_f64.ln());
    if frequency_hz > freq_of(lo.exp()) || frequency_hz < freq_of(hi.exp()) {
        return f64::INFINITY;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if freq_of(mid.exp()) > frequency_hz {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}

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
    /// by the band's lower end. [`incubation_time_pulse_threshold_band`]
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

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::cavitation::{
        FLYNN_COLLAPSE_COEFFICIENT, SURFACE_TENSION_WATER, VAPOR_PRESSURE_WATER,
    };
    use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;

    // Physical constants for a 5 μm air bubble in water at 20°C
    const SIGMA: f64 = SURFACE_TENSION_WATER; // 0.0728 N/m (cavitation::SURFACE_TENSION_WATER)
    const R0: f64 = 5e-6; // m
    const P0: f64 = ATMOSPHERIC_PRESSURE; // Pa (1 atm)
    const PV: f64 = VAPOR_PRESSURE_WATER; // 2339.0 Pa (cavitation::VAPOR_PRESSURE_WATER)

    /// Blake threshold: acoustic amplitude = P_0 − P_B where
    /// P_B = P_v − (4σ/(3R_0)) · √(2σ/(3 P_g0 R_0))
    /// and P_g0 = P_0 − P_v + 2σ/R_0.
    ///
    /// For 5 µm bubble in water at 20 °C (SSOT: P₀=101325 Pa, Pᵥ=2339 Pa, σ=0.0728 N/m):
    /// P_g0 = (101325 − 2339) + 2·0.0728/5e-6 = 98986 + 29120 = 128106 Pa
    /// α = √(2σ/(3·P_g0·R_0)) = √(0.1456/1.9216) ≈ 0.27527
    /// threshold = (P_0 − P_v) + (4σ/(3R_0))·α = 98986 + 19413·0.27527 ≈ 104328 Pa
    #[test]
    fn blake_threshold_matches_analytical_formula() {
        let p_g0 = P0 - PV + 2.0 * SIGMA / R0;
        let p_blake = PV - (4.0 * SIGMA / (3.0 * R0)) * (2.0 * SIGMA / (3.0 * p_g0 * R0)).sqrt();
        let expected = P0 - p_blake;
        let got = blake_threshold(SIGMA, R0, P0, PV);
        // Primary correctness check: output equals the analytical formula evaluated at SSOT constants.
        assert!(
            (got - expected).abs() < 1.0,
            "Blake threshold: got {got:.1} expected {expected:.1}"
        );
        // Numerical sanity: threshold must be positive (stable nuclei need rarefaction to cavitate)
        assert!(got > 0.0, "Blake threshold must be positive (got {got:.1})");
        // Range check: threshold > (P₀ − Pᵥ) because surface tension adds a positive offset.
        assert!(got > P0 - PV - 1.0, "Blake > P_0 − P_v for finite R_0");
    }

    /// Blake critical radius R_c = R_0·√(3 P_g0 R_0/(2σ)) (Theorem 5.3), the
    /// companion saddle-point quantity to the Blake threshold.
    #[test]
    fn blake_critical_radius_matches_theorem() {
        let p_g0 = P0 - PV + 2.0 * SIGMA / R0;
        let expected = R0 * (3.0 * p_g0 * R0 / (2.0 * SIGMA)).sqrt();
        let got = blake_critical_radius(SIGMA, R0, P0, PV);
        assert!(
            (got - expected).abs() < 1e-15,
            "R_c: got {got:e} expected {expected:e}"
        );
        // The critical radius exceeds the equilibrium radius (the bubble must grow
        // past equilibrium to cross the instability saddle).
        assert!(
            got > R0,
            "Blake critical radius {got:e} must exceed R_0 {R0:e}"
        );
        // Non-physical surface tension / radius ⇒ no finite saddle.
        assert!(blake_critical_radius(0.0, R0, P0, PV).is_infinite());
        assert!(blake_critical_radius(SIGMA, 0.0, P0, PV).is_infinite());
    }

    /// Neppiras threshold: P_N = 0.5 · ((P₀ − Pᵥ) + 2σ/R₀).
    ///
    /// With SSOT constants (P₀=101325 Pa, Pᵥ=2339 Pa, σ=0.0728 N/m, R₀=5 µm):
    /// 0.5 · (98986 + 29120) = 0.5 · 128106 = 64053.0 Pa.
    #[test]
    fn neppiras_threshold_matches_analytical_formula() {
        let expected = 0.5 * ((P0 - PV) + 2.0 * SIGMA / R0);
        let got = neppiras_threshold(P0, PV, SIGMA, R0);
        // Primary correctness check: output equals the analytical formula evaluated at SSOT constants.
        assert!(
            (got - expected).abs() < 1.0,
            "Neppiras threshold: got {got:.1} expected {expected:.1}"
        );
        // Range check: threshold must lie in (0, P0) for physically reasonable parameters.
        assert!(
            got > 0.0 && got < P0,
            "Neppiras threshold out of range: {got:.1}"
        );
    }

    /// Flynn threshold: P_F = α·(P₀ + 2σ/R₀) − Pᵥ, where α=0.83.
    ///
    /// Analytical: 0.83·(101325 + 29120) − 2330 = 0.83·130445 − 2330 ≈ 105939 Pa.
    #[test]
    fn flynn_threshold_matches_analytical_formula() {
        let expected = FLYNN_COLLAPSE_COEFFICIENT * (P0 + 2.0 * SIGMA / R0) - PV;
        let got = flynn_threshold(P0, PV, SIGMA, R0);
        assert!(
            (got - expected).abs() < 1.0,
            "Flynn threshold: got {got:.1} expected {expected:.1}"
        );
    }

    /// `flynn_criterion`: violent collapse when R_max/R₀ > 2.
    #[test]
    fn flynn_criterion_true_above_two_and_false_below() {
        assert!(
            flynn_criterion(2.1 * R0, R0),
            "R_max/R0=2.1 must trigger violent collapse"
        );
        assert!(
            !flynn_criterion(1.9 * R0, R0),
            "R_max/R0=1.9 must not trigger violent collapse"
        );
        assert!(
            !flynn_criterion(2.0 * R0, R0),
            "R_max/R0=2.0 exactly is not > 2 → false"
        );
    }

    /// Blake threshold guard: a non-positive nucleus radius has no finite
    /// threshold (the R_0 → 0 limit is ∞, not 0), and a negative surface
    /// tension is non-physical. σ = 0 stays on the formula path, where the
    /// threshold reduces to P_0 − P_v. NaN radius / surface tension also
    /// return ∞: their comparisons are all false, so a `<= 0.0`-form guard
    /// waved them through to the formula, whose NaN result the trailing
    /// `.max(0.0)` masked into a returned 0.0 (physics review 2026-11-27).
    #[test]
    fn blake_threshold_infinite_for_nonphysical_inputs() {
        assert!(blake_threshold(SIGMA, 0.0, P0, PV).is_infinite());
        assert!(blake_threshold(SIGMA, -R0, P0, PV).is_infinite());
        assert!(blake_threshold(-SIGMA, R0, P0, PV).is_infinite());
        assert!(blake_threshold(SIGMA, f64::NAN, P0, PV).is_infinite());
        assert!(blake_threshold(f64::NAN, R0, P0, PV).is_infinite());
        let sigma_zero = blake_threshold(0.0, R0, P0, PV);
        assert!(
            (sigma_zero - (P0 - PV)).abs() < 1.0,
            "σ = 0 must stay on the formula path: got {sigma_zero:.1}"
        );
    }

    /// Neppiras threshold guard: a non-positive nucleus radius ⇒ no finite threshold.
    #[test]
    fn neppiras_threshold_infinite_for_nonpositive_radius() {
        assert!(neppiras_threshold(P0, PV, SIGMA, 0.0).is_infinite());
        assert!(neppiras_threshold(P0, PV, SIGMA, -R0).is_infinite());
    }

    /// Flynn threshold guard: a non-positive nucleus radius ⇒ no finite threshold.
    #[test]
    fn flynn_threshold_infinite_for_nonpositive_radius() {
        assert!(flynn_threshold(P0, PV, SIGMA, 0.0).is_infinite());
        assert!(flynn_threshold(P0, PV, SIGMA, -R0).is_infinite());
    }

    // ------------------------------------------------------------------
    // Incubation-time criterion (Petrov et al. 2026) — article-pinned tests
    //
    // Article inputs (its §3.1): P₀ = 101.3 kPa, σ = 0.0725 N/m,
    // ρ = 998 kg/m³, κ = 4/3, α = 1/2. Digitized figure values carry the
    // reading uncertainties stated in the validation report (≈ ±0.21 MPa
    // for Fig. 1 markers; ≈ ±3 % for Fig. 2 curves away from the spike
    // band); tolerances below are set from those.
    // ------------------------------------------------------------------

    const ART_P0: f64 = 101.3e3;
    const ART_SIGMA: f64 = 0.0725;
    const ART_RHO: f64 = 998.0;
    const ART_KAPPA: f64 = 4.0 / 3.0;

    /// Eq. (5) at T = 2 µs reproduces the article's two plotted Fig. 1
    /// curves at their left edge (digitized polylines: 13,513 kPa at
    /// τ = 15.5 µs and 15,874 kPa at τ = 16.8 µs; formula values
    /// 0.1 MPa·(1.5·15.5/2)² = 13.514 MPa and 0.1 MPa·(1.5·16.8/2)² =
    /// 15.876 MPa — the plotted curves are the two τ-bound curves).
    #[test]
    fn incubation_pulse_matches_fig1_curve_endpoints() {
        let params = IncubationTimeParams::petrov_2026_water_pulse();
        let lo = incubation_time_pulse_threshold(2.0e-6, params.tau_min, &params);
        let hi = incubation_time_pulse_threshold(2.0e-6, params.tau_max, &params);
        assert!(
            (lo - 13.514e6).abs() / 13.514e6 < 0.005,
            "τ_min curve at T=2µs: got {lo:.0}, expected ≈ 13.514 MPa"
        );
        assert!(
            (hi - 15.876e6).abs() / 15.876e6 < 0.005,
            "τ_max curve at T=2µs: got {hi:.0}, expected ≈ 15.876 MPa"
        );
    }

    /// The Besov et al. pulse data (digitized from the article's Fig. 1,
    /// ±0.08 µs / ±0.21 MPa) lie inside the τ-interval band, except the
    /// T = 6 µs point, which the article itself notes lies slightly outside
    /// (above) the band — reproduced here: 1.803 MPa against a band top of
    /// 1.764 MPa (+2.2 %).
    #[test]
    fn incubation_pulse_band_vs_besov_data() {
        let params = IncubationTimeParams::petrov_2026_water_pulse();
        // (T [µs], A* [MPa]) digitized from Fig. 1 markers.
        let data = [
            (2.9, 6.501),
            (3.2, 5.302),
            (4.0, 3.403),
            (4.5, 3.103),
            (4.8, 2.703),
            (6.0, 1.803),
        ];
        for (t_us, a_mpa) in data {
            let (lo, hi) = incubation_time_pulse_threshold_band(t_us * 1e-6, &params);
            let (lo, hi, a) = (lo / 1e6, hi / 1e6, a_mpa);
            if t_us < 6.0 {
                assert!(
                    lo * 0.99 <= a && a <= hi * 1.01,
                    "Besov point T={t_us} µs, A*={a} MPa outside band [{lo:.3}, {hi:.3}] MPa"
                );
            } else {
                assert!(
                    a > hi && a < hi * 1.05,
                    "Besov point T=6 µs should sit slightly above the band: A*={a}, band top {hi:.3}"
                );
            }
        }
    }

    /// φ(ξ) is continuous at ξ = 1: at T = τ the pulse threshold is
    /// P_s·(α+1)^(1/α) = 0.1 MPa · 1.5² = 225.0 kPa from either branch.
    #[test]
    fn incubation_pulse_continuous_at_t_equals_tau() {
        let params = IncubationTimeParams::petrov_2026_water_pulse();
        let tau = params.tau_max;
        let at = incubation_time_pulse_threshold(tau, tau, &params);
        assert!(
            (at - 225.0e3).abs() / 225.0e3 < 0.001,
            "T=τ threshold: got {at:.0}, expected 225.0 kPa"
        );
        let below = incubation_time_pulse_threshold(tau * 0.999, tau, &params);
        let above = incubation_time_pulse_threshold(tau * 1.001, tau, &params);
        assert!((below - above).abs() / at < 0.01, "branch jump at ξ=1");
    }

    /// The article's printed Eq. (7) against its Fig. 2 curve 1
    /// (digitized; the printed evaluation agrees with the digitized curve
    /// to ≤ 6 % at every non-singular sample — see the validation
    /// report). Figure parity lives on the article evaluation since
    /// issue #1685; the production criterion function departs from the
    /// printed curve at 1 MHz and inside the spike bands (see
    /// `incubation_ultrasonic_at_1mhz_criterion_vs_article_curve`).
    #[test]
    fn incubation_ultrasonic_article_eq7_matches_fig2_curve1() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        // (f [kHz], digitized A* [kPa])
        let digitized = [
            (1.0, 15.0),
            (10.0, 16.0),
            (25.0, 20.0),
            (50.0, 187.0),
            (500.0, 8452.0),
            (1000.0, 28036.0),
        ];
        for (f_khz, dig_kpa) in digitized {
            let got = incubation_time_ultrasonic_threshold_article_eq7(f_khz * 1e3, &params) / 1e3;
            let rel = (got - dig_kpa).abs() / dig_kpa;
            assert!(
                rel < 0.06,
                "f={f_khz} kHz: got {got:.0} kPa, digitized {dig_kpa:.0} kPa (rel {rel:.3})"
            );
        }
    }

    /// Singular band of the article's printed Eq. (7): at 100 and 200 kHz
    /// no τ in the identified interval gives a positive window integral
    /// for the tension-centred window, so the *printed formula* diverges
    /// — the article's plotted curve spikes above its frame in this
    /// region. This is a property of the printed single-window
    /// evaluation, not of the criterion: the production function (the
    /// placement supremum) is finite there, as
    /// `incubation_ultrasonic_finite_inside_former_singular_bands` pins.
    #[test]
    fn incubation_ultrasonic_article_eq7_singular_band_is_infinite() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        assert!(incubation_time_ultrasonic_threshold_article_eq7(100.0e3, &params).is_infinite());
        assert!(incubation_time_ultrasonic_threshold_article_eq7(200.0e3, &params).is_infinite());
    }

    /// Issue #1685: the criterion as stated (supremum over window
    /// placement) is finite inside the printed formula's singular bands,
    /// and its values there match the |H| evaluation cross-checked
    /// against an independent brute-force oracle (the filer's NumPy
    /// sliding-window computation, reproduced in the test below).
    #[test]
    fn incubation_ultrasonic_finite_inside_former_singular_bands() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        // Finite at the centres of all six former bands.
        for f_khz in [90.0, 215.0, 340.0, 464.0, 588.0, 712.0] {
            assert!(
                incubation_time_ultrasonic_threshold(f_khz * 1e3, &params).is_finite(),
                "f={f_khz} kHz (former singular band) must be finite"
            );
        }
        // (f [kHz], A* [kPa]) reference values from the |H| evaluation.
        let reference = [
            (70.0, 705.5),
            (100.0, 265.8),
            (119.0, 2198.0),
            (120.0, 2736.0),
            (200.0, 1655.0),
            (340.0, 3119.0),
        ];
        for (f_khz, ref_kpa) in reference {
            let got = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params) / 1e3;
            let rel = (got - ref_kpa).abs() / ref_kpa;
            assert!(
                rel < 0.01,
                "f={f_khz} kHz: got {got:.1} kPa, reference {ref_kpa:.1} kPa (rel {rel:.4})"
            );
        }
    }

    /// Brute-force oracle for the ultrasonic criterion, independent of
    /// the closed-form window integral: sample
    /// $g(t) = \operatorname{sign}(\sin\omega t)|\sin\omega t|^\alpha$ on
    /// a fine grid, build its cumulative trapezoid integral, slide a
    /// τ-window over a full period of end times, and take the supremum of
    /// the windowed mean — Theorem 4 evaluated literally. The threshold
    /// is the minimum over a τ grid spanning the identified interval.
    /// (Rust port of the independent NumPy oracle in issue #1685.)
    fn brute_force_ultrasonic_threshold(frequency_hz: f64, params: &IncubationTimeParams) -> f64 {
        use std::f64::consts::PI;
        let omega = 2.0 * PI * frequency_hz;
        let period = 1.0 / frequency_hz;
        let mut best = f64::INFINITY;
        let n_tau = 27;
        for i in 0..n_tau {
            let tau = params.tau_min
                + (params.tau_max - params.tau_min) * (f64::from(i) / f64::from(n_tau - 1));
            let span = period + tau;
            let n = 80_001_usize;
            let dt = span / (n - 1) as f64;
            let mut cum = vec![0.0_f64; n];
            let mut g_prev = 0.0_f64;
            for k in 1..n {
                let s = (omega * (k as f64 * dt)).sin();
                let g = s.signum() * s.abs().powf(params.alpha);
                cum[k] = cum[k - 1] + 0.5 * (g_prev + g) * dt;
                g_prev = g;
            }
            let interp = |x: f64| -> f64 {
                let pos = (x / dt).clamp(0.0, (n - 1) as f64);
                let idx = pos.floor() as usize;
                if idx + 1 >= n {
                    cum[n - 1]
                } else {
                    let fr = pos - idx as f64;
                    cum[idx] * (1.0 - fr) + cum[idx + 1] * fr
                }
            };
            let m = 20_001_usize;
            let mut max_mean = 0.0_f64;
            for j in 0..m {
                let te = tau + period * (j as f64 / (m - 1) as f64);
                let mean = (interp(te) - interp(te - tau)) / tau;
                if mean > max_mean {
                    max_mean = mean;
                }
            }
            let a_star = params.static_threshold * (1.0 / max_mean).powf(1.0 / params.alpha);
            if a_star < best {
                best = a_star;
            }
        }
        best
    }

    /// Issue #1685's requested regression test: the production function
    /// agrees with the brute-force sliding-window oracle at three
    /// frequencies inside the printed formula's former singular bands.
    #[test]
    fn incubation_ultrasonic_matches_brute_force_oracle_inside_bands() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        for f_khz in [100.0, 200.0, 340.0] {
            let got = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params);
            let oracle = brute_force_ultrasonic_threshold(f_khz * 1e3, &params);
            assert!(got.is_finite(), "f={f_khz} kHz must be finite");
            let rel = (got - oracle).abs() / oracle;
            assert!(
                rel < 0.02,
                "f={f_khz} kHz: closed form {got:.0} Pa vs brute-force oracle {oracle:.0} Pa \
                 (rel {rel:.4})"
            );
        }
    }

    /// At 1 MHz the criterion (placement supremum) sits ≈ 13 % below the
    /// article's printed curve: 24 777 kPa against the digitized
    /// 28 036 kPa the printed evaluation reproduces. The departure is
    /// deliberate (issue #1685): the printed Eq. (7) evaluates a single
    /// window placement, the criterion takes the supremum.
    #[test]
    fn incubation_ultrasonic_at_1mhz_criterion_vs_article_curve() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        let criterion = incubation_time_ultrasonic_threshold(1.0e6, &params) / 1e3;
        let article = incubation_time_ultrasonic_threshold_article_eq7(1.0e6, &params) / 1e3;
        assert!(
            (criterion - 24777.0).abs() / 24777.0 < 0.01,
            "criterion at 1 MHz: got {criterion:.0} kPa, expected ≈ 24 777 kPa"
        );
        assert!(
            (article - 28036.0).abs() / 28036.0 < 0.06,
            "article curve at 1 MHz: got {article:.0} kPa, digitized 28 036 kPa"
        );
        assert!(
            criterion < article,
            "the criterion must sit below the single-window article evaluation at 1 MHz"
        );
    }

    /// Where the printed curve's minimising τ has H > 0, the placement
    /// supremum changes nothing: the criterion and the article evaluation
    /// coincide. Verified at every figure-pinned frequency outside the
    /// bands except 1 MHz (the only pinned point that moves, pinned by
    /// the test above).
    #[test]
    fn incubation_ultrasonic_evaluations_agree_where_h_positive() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        for f_khz in [1.0, 10.0, 25.0, 50.0, 150.0, 250.0, 300.0, 500.0] {
            let criterion = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params);
            let article = incubation_time_ultrasonic_threshold_article_eq7(f_khz * 1e3, &params);
            let rel = (criterion - article).abs() / article;
            assert!(
                rel < 0.005,
                "f={f_khz} kHz: criterion {criterion:.0} Pa vs article {article:.0} Pa \
                 (rel {rel:.5})"
            );
        }
    }

    /// Low-frequency limit of Eq. (7): A* → P_s as ωτ → 0.
    #[test]
    fn incubation_ultrasonic_low_frequency_limit() {
        let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        let got = incubation_time_ultrasonic_threshold(100.0, &params);
        assert!(
            (got - params.static_threshold).abs() / params.static_threshold < 0.01,
            "f=100 Hz: got {got:.0}, expected ≈ P_s = 15.0 kPa"
        );
    }

    /// Eq. (2) resonant radii: the article states 3.2 mm at 1 kHz and
    /// 3.8 µm at 1 MHz (computed: 3.208 mm and 3.77 µm).
    #[test]
    fn resonant_radius_matches_article() {
        let r_1k = resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
        let r_1m = resonant_radius_for_frequency(1.0e6, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
        assert!(
            (r_1k - 3.2e-3).abs() / 3.2e-3 < 0.01,
            "R_r(1 kHz): got {r_1k:e}, expected ≈ 3.2 mm"
        );
        assert!(
            (r_1m - 3.8e-6).abs() / 3.8e-6 < 0.015,
            "R_r(1 MHz): got {r_1m:e}, expected ≈ 3.8 µm"
        );
    }

    /// The article's Blake comparison (Fig. 2, curve 2; digitized 101 kPa
    /// at 1 kHz, 109 kPa at 1 MHz): kwavers' canonical `blake_threshold`
    /// with vapour pressure neglected (the article's Eq. (1) convention)
    /// reproduces it. With the canonical P_v the value sits ≈ 2.4 kPa
    /// lower at 1 MHz — the documented vapour-pressure offset between the
    /// article's formulation and kwavers' (see the #1249 note in this
    /// module's incubation-time section docs).
    #[test]
    fn blake_via_kwavvers_matches_article_curve2() {
        for (f, dig_kpa) in [(1.0e3, 101.0), (1.0e6, 109.0)] {
            let r = resonant_radius_for_frequency(f, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
            let article = blake_threshold(ART_SIGMA, r, ART_P0, 0.0) / 1e3;
            assert!(
                (article - dig_kpa).abs() / dig_kpa < 0.015,
                "f={f}: article-form Blake {article:.1} kPa vs digitized {dig_kpa} kPa"
            );
            if f == 1.0e6 {
                let canonical = blake_threshold(ART_SIGMA, r, ART_P0, PV) / 1e3;
                let offset = article - canonical;
                assert!(
                    (1.5..3.5).contains(&offset),
                    "vapour-pressure offset at 1 MHz: {offset:.2} kPa (expected ≈ 2.4)"
                );
            }
        }
    }

    /// Guards: non-positive / NaN inputs ⇒ INFINITY for the incubation-time
    /// functions and the resonant radius, per this module's convention.
    #[test]
    fn incubation_guards_return_infinity() {
        let params = IncubationTimeParams::petrov_2026_water_pulse();
        assert!(incubation_time_pulse_threshold(0.0, params.tau_min, &params).is_infinite());
        assert!(incubation_time_pulse_threshold(3.0e-6, 0.0, &params).is_infinite());
        assert!(incubation_time_pulse_threshold(f64::NAN, params.tau_min, &params).is_infinite());
        assert!(incubation_time_ultrasonic_threshold(0.0, &params).is_infinite());
        assert!(incubation_time_ultrasonic_threshold(-1.0e6, &params).is_infinite());
        assert!(incubation_time_ultrasonic_threshold(f64::NAN, &params).is_infinite());
        let bad = IncubationTimeParams {
            tau_min: 16.8e-6,
            tau_max: 15.5e-6,
            ..params
        };
        assert!(incubation_time_ultrasonic_threshold(1.0e6, &bad).is_infinite());
        assert!(
            resonant_radius_for_frequency(0.0, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA).is_infinite()
        );
        assert!(
            resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, -ART_RHO, ART_KAPPA)
                .is_infinite()
        );
    }

    // ------------------------------------------------------------------
    // Regime selector — stated test cases (see `select_threshold` docs)
    // ------------------------------------------------------------------

    fn selector_blake_params() -> BlakeParams {
        BlakeParams {
            surface_tension: ART_SIGMA,
            initial_radius: 1.0e-6,
            ambient_pressure: ART_P0,
            vapor_pressure: 0.0,
        }
    }

    /// Inside the article's regime the selector picks the incubation-time
    /// criterion; outside it, Blake.
    #[test]
    fn selector_picks_article_criterion_inside_regime() {
        let blake = selector_blake_params();
        let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
        let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();

        // Pulse identification regime (Besov range, all T < τ_min).
        for t in [2.9e-6, 6.0e-6] {
            let sel = select_threshold(&Excitation::Pulse { duration_s: t }, blake, pulse_params);
            assert!(
                matches!(sel, SelectedThreshold::IncubationTimePulse { .. }),
                "pulse T={t} must select the incubation-time criterion"
            );
        }
        // Harmonic loading across the article's Fig. 2 band, including
        // 25 kHz, where the article's own curve 1 is the ITC value.
        for f in [1.0e3, 25.0e3, 1.0e6] {
            let sel = select_threshold(&Excitation::Harmonic { frequency_hz: f }, blake, us_params);
            assert!(
                matches!(sel, SelectedThreshold::IncubationTimeUltrasonic { .. }),
                "harmonic f={f} must select the incubation-time criterion"
            );
        }
        // Outside the regime: quasi-static, long pulses, sub-band harmonic.
        assert!(matches!(
            select_threshold(&Excitation::QuasiStatic, blake, pulse_params),
            SelectedThreshold::Blake(_)
        ));
        assert!(matches!(
            select_threshold(
                &Excitation::Pulse { duration_s: 1.0e-3 },
                blake,
                pulse_params
            ),
            SelectedThreshold::Blake(_)
        ));
        assert!(matches!(
            select_threshold(
                &Excitation::Harmonic {
                    frequency_hz: 100.0
                },
                blake,
                us_params
            ),
            SelectedThreshold::Blake(_)
        ));
    }

    /// Boundary ownership: T = τ_max is owned by the incubation-time side;
    /// just above it, Blake. The 1 kHz harmonic band edge is likewise owned
    /// by the incubation-time side.
    #[test]
    fn selector_boundary_ownership() {
        let blake = selector_blake_params();
        let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
        let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        assert!(matches!(
            select_threshold(
                &Excitation::Pulse {
                    duration_s: pulse_params.tau_max
                },
                blake,
                pulse_params
            ),
            SelectedThreshold::IncubationTimePulse { .. }
        ));
        assert!(matches!(
            select_threshold(
                &Excitation::Pulse {
                    duration_s: pulse_params.tau_max * 1.001
                },
                blake,
                pulse_params
            ),
            SelectedThreshold::Blake(_)
        ));
        assert!(matches!(
            select_threshold(
                &Excitation::Harmonic {
                    frequency_hz: PETROV_2026_MIN_FREQUENCY_HZ
                },
                blake,
                us_params
            ),
            SelectedThreshold::IncubationTimeUltrasonic { .. }
        ));
    }

    /// Boundary discontinuity (a finding, pinned — not smoothed): at the
    /// harmonic band edge the selected ITC value is P_s = 15.0 kPa while
    /// Blake at the resonant radius is ≈ 101.3 kPa (≈ 6.8× jump, from the
    /// article's two different P_s identifications); at the pulse boundary
    /// T = τ_max the ITC value is exactly 225.0 kPa while Blake for a 1 µm
    /// nucleus is ≈ 144 kPa.
    #[test]
    fn selector_boundary_discontinuity_is_as_documented() {
        let blake = selector_blake_params();
        let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();
        let sel = select_threshold(
            &Excitation::Harmonic {
                frequency_hz: 1.0e3,
            },
            blake,
            us_params,
        );
        let itc = sel.threshold_amplitude();
        let r = resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
        let blake_at_resonance = blake_threshold(ART_SIGMA, r, ART_P0, 0.0);
        assert!(
            (itc - 15.0e3).abs() / 15.0e3 < 0.02,
            "ITC at 1 kHz: {itc:.0}"
        );
        assert!(
            blake_at_resonance / itc > 6.0,
            "documented ≈6.8× jump: Blake {blake_at_resonance:.0} vs ITC {itc:.0}"
        );

        let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
        let sel = select_threshold(
            &Excitation::Pulse {
                duration_s: pulse_params.tau_max,
            },
            blake,
            pulse_params,
        );
        let itc = sel.threshold_amplitude();
        assert!(
            (itc - 225.0e3).abs() / 225.0e3 < 0.001,
            "ITC at T=τ_max: {itc:.0}, expected 225.0 kPa"
        );
        let blake_1um = blake.threshold_amplitude();
        assert!(
            itc / blake_1um > 1.4 && itc / blake_1um < 1.7,
            "documented pulse-boundary jump: ITC {itc:.0} vs Blake(1 µm) {blake_1um:.0}"
        );
    }
}
