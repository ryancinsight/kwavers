//! Drive waveform shared by all elements of a phased array.
//!
//! The campaigns all drove their elements with the same signal:
//! a sinusoid under a raised-cosine onset ramp,
//!
//! ```text
//! s_e(t) = A * ramp(t) * sin(omega * t + phi_e)
//! ```
//!
//! differing only in amplitude, frequency, ramp length and the per-element
//! phase `phi_e`. [`DriveWaveform`] is that signal as a value: the phase is
//! supplied per element at sampling time, everything else is shared.

use std::f64::consts::TAU;

/// The waveform every element of a [`super::PhasedArray`] is driven with.
///
/// The sampled value is a particle velocity [m/s] when the array is lowered
/// to a velocity [`crate::GridSource`], or a pressure \[Pa\] when lowered to
/// a pressure source; the waveform itself is unit-agnostic and the
/// amplitude carries the unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveWaveform {
    /// Carrier frequency \[Hz\].
    frequency: f64,
    /// Peak amplitude (velocity [m/s] or pressure \[Pa\], per lowering).
    amplitude: f64,
    /// Raised-cosine onset ramp length, in carrier periods. Zero (the
    /// default after [`DriveWaveform::new`]) disables the ramp; the
    /// campaigns used 6 periods.
    ramp_periods: f64,
}

impl DriveWaveform {
    /// A pure sinusoid of the given frequency \[Hz\] and peak amplitude,
    /// with no onset ramp.
    #[must_use]
    pub fn new(frequency: f64, amplitude: f64) -> Self {
        Self {
            frequency,
            amplitude,
            ramp_periods: 0.0,
        }
    }

    /// Set the raised-cosine onset ramp length, in carrier periods.
    ///
    /// Over the first `ramp_periods / frequency` seconds the amplitude is
    /// scaled by `0.5 * (1 - cos(pi * t / T_ramp))`, the campaigns' ramp;
    /// afterwards the scale is 1.
    #[must_use]
    pub fn with_ramp_periods(mut self, ramp_periods: f64) -> Self {
        self.ramp_periods = ramp_periods;
        self
    }

    /// Carrier frequency \[Hz\].
    #[must_use]
    pub fn frequency(&self) -> f64 {
        self.frequency
    }

    /// Peak amplitude.
    #[must_use]
    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }

    /// Onset ramp length \[periods\].
    #[must_use]
    pub fn ramp_periods(&self) -> f64 {
        self.ramp_periods
    }

    /// Onset ramp envelope at time `t` \[s\], in `[0, 1]`.
    #[must_use]
    pub fn ramp(&self, t: f64) -> f64 {
        if self.ramp_periods <= 0.0 || self.frequency <= 0.0 {
            return 1.0;
        }
        let t_ramp = self.ramp_periods / self.frequency;
        if t >= t_ramp {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            0.5 * (1.0 - (std::f64::consts::PI * t / t_ramp).cos())
        }
    }

    /// Sample the waveform at time `t` \[s\] for an element whose total
    /// phase is `phase` \[rad\]: `A * ramp(t) * sin(2 * pi * f * t + phase)`.
    #[must_use]
    pub fn sample(&self, t: f64, phase: f64) -> f64 {
        self.amplitude * self.ramp(t) * (TAU * self.frequency * t + phase).sin()
    }
}
