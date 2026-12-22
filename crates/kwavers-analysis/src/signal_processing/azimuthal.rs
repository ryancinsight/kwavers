//! Signed angular power spectrum of a complex focal-plane pressure ring.
//!
//! Sample counterclockwise in a right-handed transverse plane, without
//! duplicating the endpoint. Positive charge m has phase exp(+i m θ).
//! These are single-ring metrics. Combining rings into an aperture metric
//! requires physical area weights and the unnormalized power on each ring.

use apollo::{fft_1d_complex_inplace, Complex64};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array1;
use std::f64::consts::{PI, TAU};

/// Normalized modal powers and vortex diagnostics for a single radius.
#[derive(Debug, Clone)]
pub struct RingSpectrum {
    fractions: Vec<f64>,
    /// Mean pressure magnitude in the same units as the input.
    pub mean_amplitude: f64,
    /// 20 log10 of the core amplitude divided by the ring mean.
    /// A perfect null is negative infinity.
    pub null_depth_db: f64,
    /// Net unwrapped phase in turns. Undefined at a zero sample or an
    /// ambiguous half-turn between adjacent samples. Sampling must resolve
    /// the winding, since wrapped increments cannot reveal spatial aliasing.
    pub winding: Option<f64>,
}

impl RingSpectrum {
    /// Fractions of total angular power in FFT order, with DC first.
    /// For even lengths the Nyquist bin has no unique handedness.
    pub fn fractions(&self) -> &[f64] {
        &self.fractions
    }

    /// Fraction of total angular power in a signed mode. Returns `None`
    /// beyond the unaliased range, including either sign of Nyquist.
    pub fn purity(&self, charge: i32) -> Option<f64> {
        let n = self.fractions.len();
        let k = charge.unsigned_abs() as usize;
        if k > (n - 1) / 2 {
            return None;
        }
        Some(self.fractions[if charge < 0 { n - k } else { k }])
    }
}

fn winding(samples: &[Complex64]) -> Option<f64> {
    let mut previous = samples.last()?;
    let mut turns = 0.0;
    for sample in samples {
        if sample.re == 0.0 && sample.im == 0.0 {
            return None;
        }
        let difference = sample.im.atan2(sample.re) - previous.im.atan2(previous.re);
        let step = (difference + PI).rem_euclid(TAU) - PI;
        if PI - step.abs() <= 16.0 * f64::EPSILON {
            return None;
        }
        turns += step;
        previous = sample;
    }
    Some(turns / TAU)
}

/// Measure angular purity, signed winding and pressure null depth.
///
/// Pass complex phasors sampled at equal angles and the interpolated core
/// phasor in matching units. The denominator includes every Fourier bin.
/// Input scaling before the FFT protects normalized powers from overflow.
///
/// # Errors
/// Rejects fewer than three samples, nonfinite pressures, unrepresentable
/// magnitudes, or a ring without measurable power.
pub fn ring_spectrum(samples: &[Complex64], core: Complex64) -> KwaversResult<RingSpectrum> {
    let invalid = || {
        KwaversError::InvalidInput("a finite pressure core and at least three finite ring samples with nonzero total power are required".to_owned())
    };
    let n = samples.len();
    let center = core.re.hypot(core.im);
    if n < 3 || !center.is_finite() {
        return Err(invalid());
    }
    let mut scale = 0.0_f64;
    for p in samples {
        let a = p.re.hypot(p.im);
        if !a.is_finite() {
            return Err(invalid());
        }
        scale = scale.max(p.re.abs()).max(p.im.abs());
    }
    if scale == 0.0 {
        return Err(invalid());
    }
    let mut data = Array1::from_shape_fn([n], |[i]| {
        Complex64::new(samples[i].re / scale, samples[i].im / scale)
    });
    let mean = data.iter().map(|z| z.re.hypot(z.im)).sum::<f64>() / n as f64;
    let mean_amplitude = scale * mean;
    if mean_amplitude == 0.0 || !mean_amplitude.is_finite() {
        return Err(KwaversError::InvalidInput(
            "mean ring amplitude is outside the representable range".to_owned(),
        ));
    }
    // Scaling before hypot preserves the component ratio even when the
    // unscaled magnitude has only a single bit of precision.
    let core_scale = core.re.abs().max(core.im.abs());
    let null_depth_db = if core_scale == 0.0 {
        f64::NEG_INFINITY
    } else {
        let scaled_core = (core.re / core_scale).hypot(core.im / core_scale);
        20.0 * (core_scale.log10() - scale.log10() + (scaled_core / mean).log10())
    };
    fft_1d_complex_inplace(&mut data);
    let total = data.iter().map(|x| x.norm_sqr()).sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid());
    }
    Ok(RingSpectrum {
        fractions: data.iter().map(|x| x.norm_sqr() / total).collect(),
        mean_amplitude,
        null_depth_db,
        winding: winding(samples),
    })
}
