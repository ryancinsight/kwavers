// signal/sine_wave.rs

use crate::{
    amplitude::{Amplitude, ConstantAmplitude},
    frequency::{ConstantFrequency, Frequency},
    phase::{ConstantPhase, Phase},
    Signal,
};
use kwavers_core::constants::numerical::TWO_PI;

#[derive(Debug, Clone)]
pub struct SineWave {
    amplitude: Box<dyn Amplitude>,
    frequency: Box<dyn Frequency>,
    phase: Box<dyn Phase>,
}

impl SineWave {
    pub fn new_with_components<
        A: Amplitude + 'static,
        F: Frequency + 'static,
        P: Phase + 'static,
    >(
        amplitude: A,
        frequency: F,
        phase: P,
    ) -> Self {
        Self {
            amplitude: Box::new(amplitude),
            frequency: Box::new(frequency),
            phase: Box::new(phase),
        }
    }

    #[must_use]
    pub fn new(frequency: f64, amplitude: f64, phase: f64) -> Self {
        Self::new_with_components(
            ConstantAmplitude::new(amplitude),
            ConstantFrequency::new(frequency),
            ConstantPhase::new(phase),
        )
    }

    #[must_use]
    pub fn new_180khz(amplitude: f64) -> Self {
        Self::new(180000.0, amplitude, 0.0)
    }

    fn frequency_hz_checked(&self, t: f64) -> f64 {
        let f0 = self.frequency.frequency(0.0);
        let ft = self.frequency.frequency(t);
        let tol = 1e-12 * f0.abs().max(1.0);
        assert!(
            (ft - f0).abs() <= tol,
            "Time-varying frequency is not supported for waveforms"
        );
        f0
    }
}

impl Signal for SineWave {
    fn amplitude(&self, t: f64) -> f64 {
        let amp = self.amplitude.amplitude(t);
        let freq = self.frequency_hz_checked(t);
        let phase = self.phase.phase(t);
        amp * (TWO_PI * freq).mul_add(t, phase).sin()
    }

    fn frequency(&self, t: f64) -> f64 {
        self.frequency_hz_checked(t)
    }
    fn phase(&self, t: f64) -> f64 {
        self.phase.phase(t)
    }
    crate::signal_clone_box!(Signal);
}

/// Shared phase clock for a constant-frequency signal with per-output phase offsets.
///
/// Evaluate once per system timestep, then reuse the two quadratures for
/// every output. The clock is stateless, so replay and random access do not
/// accumulate recurrence drift across block boundaries.
#[derive(Clone, Copy, Debug)]
pub struct HarmonicCarrier {
    angular_frequency: f64,
}

impl HarmonicCarrier {
    /// Construct a harmonic carrier with a finite, positive angular frequency.
    ///
    /// # Errors
    /// Rejects frequencies that are nonpositive or cannot be converted to a
    /// finite angular frequency.
    pub fn new(
        frequency: aequitas::systems::si::quantities::Frequency<f64>,
    ) -> kwavers_core::error::KwaversResult<Self> {
        let angular_frequency = TWO_PI * frequency.as_base();
        if !angular_frequency.is_finite() || angular_frequency <= 0.0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "harmonic frequency must give a finite positive angular frequency".to_owned(),
            ));
        }
        Ok(Self { angular_frequency })
    }

    /// Whether this physical time has a representable phase.
    #[must_use]
    pub fn phase_is_finite(self, time: aequitas::systems::si::quantities::Time<f64>) -> bool {
        (self.angular_frequency * time.as_base()).is_finite()
    }

    /// Return `(sin(ωt), cos(ωt))` at a time validated by [`Self::phase_is_finite`].
    ///
    /// # Errors
    /// Returns an error for nonfinite phase.
    pub fn quadratures(
        self,
        time: aequitas::systems::si::quantities::Time<f64>,
    ) -> kwavers_core::error::KwaversResult<(f64, f64)> {
        let phase = self.angular_frequency * time.as_base();
        if !phase.is_finite() {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "harmonic phase does not fit in finite f64".to_owned(),
            ));
        }
        Ok(phase.sin_cos())
    }
}
