//! Dispersion correction models

use eunomia::Complex;
use kwavers_core::constants::numerical::TWO_PI;
use leto::Array3;

use kwavers_core::traversal::zip_mut;

/// Phase velocity for a power-law attenuation model with a specified speed anchor.
///
/// Evaluation and reference frequencies are in Hz. The attenuation
/// is in Np/m at the positive attenuation reference frequency, and the
/// anchor speed is in m/s. For a positive speed anchor frequency, the
/// Kramers–Kronig correction is the difference between the slownesses at
/// the evaluated frequency and at that anchor. A zero speed anchor
/// frequency selects the low-frequency limit for exponents above one.
///
/// Returns `None` for invalid inputs, a pole at exponent three, or a
/// nonpositive result. Lossless, constant-attenuation, and quadratic
/// attenuation models preserve their anchor speed. For other lossy
/// exponents at or below one, the evaluated and anchor frequencies must
/// be positive.
///
/// This is the first-class y = 1 causal route: with a positive speed anchor
/// frequency, the `delta == 0` branch evaluates the logarithmic
/// Kramers-Kronig limit (`-(2*alpha0/pi)*ln|w/w_ref|`) instead of the
/// singular `tan(pi*y/2)` term the solver/GPU eta kernels reject.
///
/// Reference: Waters, Mobley & Miller (2005), doi:10.1109/TUFFC.2005.1503968, Table II.
#[must_use]
pub fn power_law_phase_velocity(
    frequency_hz: f64,
    speed_reference_hz: f64,
    reference_speed_m_s: f64,
    attenuation_reference_hz: f64,
    reference_attenuation_np_m: f64,
    exponent: f64,
) -> Option<f64> {
    if ![
        frequency_hz,
        speed_reference_hz,
        reference_speed_m_s,
        attenuation_reference_hz,
        reference_attenuation_np_m,
        exponent,
    ]
    .into_iter()
    .all(f64::is_finite)
        || frequency_hz < 0.0
        || speed_reference_hz < 0.0
        || reference_speed_m_s <= 0.0
        || attenuation_reference_hz <= 0.0
        || reference_attenuation_np_m < 0.0
        || !(0.0..=3.0).contains(&exponent)
    {
        return None;
    }
    if reference_attenuation_np_m == 0.0 || exponent == 0.0 || exponent == 2.0 {
        return Some(reference_speed_m_s);
    }
    if exponent == 3.0 || (exponent <= 1.0 && (frequency_hz == 0.0 || speed_reference_hz == 0.0)) {
        return None;
    }
    if frequency_hz == speed_reference_hz {
        return Some(reference_speed_m_s);
    }

    let delta = exponent - 1.0;
    let scale = (reference_attenuation_np_m / attenuation_reference_hz) / TWO_PI;
    let angle = std::f64::consts::FRAC_PI_2 * delta;
    let shift = if speed_reference_hz == 0.0 {
        let frequency_scale = (delta * log_ratio(frequency_hz, attenuation_reference_hz)).exp();
        -scale * frequency_scale / angle.tan()
    } else {
        let span = log_ratio(frequency_hz, speed_reference_hz);
        if delta == 0.0 {
            -scale * std::f64::consts::FRAC_2_PI * span
        } else {
            let anchor_scale =
                (delta * log_ratio(speed_reference_hz, attenuation_reference_hz)).exp();
            // tan(πy/2) = −cot(π(y−1)/2). Keep the small power difference
            // with exp_m1 so its product with cot stays finite near y=1.
            -scale * anchor_scale * (delta * span).exp_m1() / angle.tan()
        }
    };
    let velocity = reference_speed_m_s / reference_speed_m_s.mul_add(shift, 1.0);
    (velocity.is_finite() && velocity > 0.0).then_some(velocity)
}

fn log_ratio(numerator: f64, denominator: f64) -> f64 {
    let offset = (numerator - denominator) / denominator;
    if offset.abs() < 0.5 {
        offset.ln_1p()
    } else {
        numerator.ln() - denominator.ln()
    }
}

/// Dispersion model for frequency-dependent phase velocity
#[derive(Debug, Clone)]
pub struct DispersionModel {
    /// Reference sound speed [m/s]
    c0: f64,
    /// Absorption coefficient at reference frequency
    alpha_0: f64,
    /// Power law exponent
    y: f64,
}

impl DispersionModel {
    /// Create a new dispersion model.
    ///
    /// A unit exponent (`y = 1`) has no constant-eta representation in this
    /// low-reference-limit form (the Kramers-Kronig limit is logarithmic and
    /// needs an explicit speed reference frequency); see
    /// [`power_law_phase_velocity`] for the anchored y = 1 log-limit, or mate
    /// this model with an omitted-dispersion absorption path. `phase_velocity`
    /// returns `NaN` at `y = 1` rather than a silent unphysical speed.
    #[must_use]
    pub fn new(c0: f64, alpha_0: f64, y: f64) -> Self {
        Self { c0, alpha_0, y }
    }

    /// Phase velocity from the Szabo / Treeby-Cox Kramers-Kronig relation
    /// for power-law absorption.
    ///
    /// ## Formula (Szabo 1994 Eq 13; Treeby & Cox 2010 Eq 11)
    ///
    /// For an absorption law `α(ω) = α₀·|ω|^y` (with `α₀` in Np/(m·(rad/s)^y)),
    /// causality + Kramers-Kronig give
    ///
    /// ```text
    /// c_p(ω)⁻¹ − c_0⁻¹ = α₀ · tan(πy/2) · (|ω|^(y-1) − |ω_ref|^(y-1))
    /// ```
    ///
    /// Inverting and taking the low-reference limit `ω_ref → 0`:
    ///
    /// ```text
    /// c_p(ω) = c_0 / (1 + c_0 · α₀ · tan(πy/2) · |ω|^(y-1))
    /// ```
    ///
    /// The sign convention follows Szabo (1994): `tan(πy/2) < 0` for
    /// `y ∈ (1, 2)` (the soft-tissue regime), so `c_p > c_0` — anomalous
    /// dispersion, matching measurements.
    ///
    /// Prior to 2026-05-21 this used `(1 − α₀·tan·ω^(y-1))` (minus sign)
    /// and omitted the `c_0` factor; the inconsistent sign drove dispersion
    /// in the *opposite* direction relative to Szabo, and the missing `c_0`
    /// scaling collapsed the correction to ~0.01 % of its physical magnitude
    /// for typical tissue parameters (vs the expected ~16 % at 1 MHz).
    ///
    /// ## References
    /// - Szabo T. L. (1994). *J. Acoust. Soc. Am.* 96(1), 491–500. Eq 13.
    /// - Treeby B. E. & Cox B. T. (2010). *J. Acoust. Soc. Am.* 127(5), 2741. Eq 11.
    #[must_use]
    pub fn phase_velocity(&self, frequency: f64) -> f64 {
        if frequency == 0.0 {
            return self.c0;
        }

        // y = 1 has no constant-eta form here (log-limit needs a speed anchor
        // this type does not carry); fail loudly instead of returning the
        // silent ~1e-11 m/s the raw tan form produced. Use
        // `power_law_phase_velocity` (delta == 0 branch) or omitted dispersion.
        if (self.y - 1.0).abs() < 1e-12 {
            return f64::NAN;
        }

        let omega = TWO_PI * frequency;
        let tan_factor = (std::f64::consts::PI * self.y / 2.0).tan();

        // Pure-quadratic absorption has tan(πy/2) = 0, so dispersion is zero.
        if (self.y - 2.0).abs() < 1e-10 {
            return self.c0;
        }

        let denom = (self.c0 * self.alpha_0 * tan_factor).mul_add(omega.powf(self.y - 1.0), 1.0);
        self.c0 / denom
    }

    /// Calculate group velocity: v_g = dω/dk = v_p² / (v_p - f · dv_p/df).
    #[must_use]
    pub fn group_velocity(&self, frequency: f64) -> f64 {
        let vp = self.phase_velocity(frequency);
        let df = frequency * 1e-6;
        let vp_plus = self.phase_velocity(frequency + df);
        let dvp_df = (vp_plus - vp) / df;
        let denom = vp - frequency * dvp_df;
        if denom.abs() > 1e-12 * vp.abs().max(1.0) {
            (vp * vp) / denom
        } else {
            vp
        }
    }
}

/// Dispersion correction in k-space
#[derive(Debug)]
pub struct AbsorptionDispersionCorrection {
    model: DispersionModel,
}

impl AbsorptionDispersionCorrection {
    /// Create a new dispersion correction
    #[must_use]
    pub fn new(model: DispersionModel) -> Self {
        Self { model }
    }

    /// Apply dispersion correction in k-space
    pub fn apply_k_space(
        &self,
        spectrum: &mut Array3<Complex<f64>>,
        k_values: &Array3<f64>,
        dt: f64,
    ) {
        zip_mut(spectrum.view_mut(), k_values.view(), |s, &k| {
            if k != 0.0 {
                // Frequency corresponding to this k value
                let freq = k * self.model.c0 / (TWO_PI);

                // Phase velocity at this frequency
                let c_phase = self.model.phase_velocity(freq.abs());

                // Dispersion phase shift
                let phase_shift = k * (c_phase - self.model.c0) * dt;

                // Apply phase correction
                *s *= Complex::from_polar(1.0, phase_shift);
            }
        });
    }

    /// Calculate dispersion relation k(ω)
    #[must_use]
    pub fn dispersion_relation(&self, frequency: f64) -> f64 {
        let c_phase = self.model.phase_velocity(frequency);
        TWO_PI * frequency / c_phase
    }
}
