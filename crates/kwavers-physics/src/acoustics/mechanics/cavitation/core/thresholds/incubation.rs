//! Incubation-time criterion (Theorem 4; Petrov et al. 2026): pulse and
//! harmonic-loading thresholds over the identified incubation-time interval.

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
/// [`select_threshold`](super::select_threshold)).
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
/// parity; this function — the one [`select_threshold`](super::select_threshold) routes to —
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
/// [`select_threshold`](super::select_threshold) returns). Use this function only to reproduce the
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
