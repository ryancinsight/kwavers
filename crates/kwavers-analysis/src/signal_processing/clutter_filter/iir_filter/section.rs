//! One bilinear first-order high-pass section, shared by the slow-time
//! clutter filter ([`super::IirFilter`]) and the Doppler wall filter (#1821).
//!
//! ```text
//! H(z) = g (1 − z⁻¹) / (1 − p z⁻¹),   g = 1/(1 + t),   p = (1 − t)/(1 + t)
//! ```
//!
//! With `t = tan(π f_c)` (bilinear transform of `s/(s + ω_c)` with
//! prewarping, Oppenheim & Schafer 2009, §7.2) the section has unity gain at
//! Nyquist, a zero at DC and half power at `f_c`. A cascade of `K` identical
//! sections reaches half power at `f_c` when `t` is scaled by `√(2^{1/K} − 1)`.
//!
//! Initial state. Each pass starts in the steady state of a constant input
//! equal to its first sample (`x[−1] = x[0]`, `y[−1] = 0`): the steady-state
//! high-pass response to DC is zero, so stationary clutter yields no start-up
//! transient. This is the `lfilter_zi`·`x[0]` initialisation of SciPy's
//! `filtfilt` (Gustafsson 1996, IEEE Trans. Signal Process. 44(4), 988–992).
//! A zero state instead treats clutter as a step at `n = 0`, whose decaying
//! response dominates short Doppler ensembles (8–16 pulses).

use std::f64::consts::{LN_2, PI};
use std::ops::{Add, Mul, Sub};

/// Bilinear first-order high-pass section.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HighPassSection {
    gain: f64,
    pole: f64,
}

impl HighPassSection {
    /// Section whose `sections`-fold cascade has half power at
    /// `cutoff_cycles_per_sample`, which must lie in (0, 0.5).
    pub(crate) fn half_power(cutoff_cycles_per_sample: f64, sections: usize) -> Self {
        let sections = u32::try_from(sections.max(1)).unwrap_or(u32::MAX);
        let t =
            (PI * cutoff_cycles_per_sample).tan() * (LN_2 / f64::from(sections)).exp_m1().sqrt();
        let gain = 1.0 / (1.0 + t);
        Self {
            gain,
            pole: (1.0 - t) * gain,
        }
    }

    /// Filter `trace` in place, starting from the steady state of a constant
    /// input equal to `trace[0]` (`T::default()` is the additive zero).
    pub(crate) fn apply<T>(self, trace: &mut [T])
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<f64, Output = T>,
    {
        let Some(&first) = trace.first() else {
            return;
        };
        let mut previous_input = first;
        let mut previous_output = T::default();
        for sample in trace.iter_mut() {
            let input = *sample;
            let output = (input - previous_input) * self.gain + previous_output * self.pole;
            *sample = output;
            previous_input = input;
            previous_output = output;
        }
    }
}
