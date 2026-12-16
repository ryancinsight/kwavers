//! Positive RF offset after negative-exponent mixing advances I+jQ.
//! Positive axial velocity is toward the probe. Angle correction preserves
//! the sign of cos(theta) for an oriented flow axis.
use aequitas::systems::si::quantities::{Angle, Frequency, Velocity};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Resolve all scalar checks and trigonometry once per acquisition.
#[derive(Clone, Copy, Debug)]
pub(super) struct Convention {
    metres_per_cycle: f64,
    hz_per_radian: f64,
}

impl Convention {
    /// Signed display order starts at -floor(n/2), even for odd records.
    pub(super) fn fft_index(index: usize, n: usize) -> usize {
        (index + n - n / 2) % n
    }
    pub(super) fn new(
        carrier: Frequency,
        speed: Velocity,
        angle: Angle,
        rate: Frequency,
    ) -> KwaversResult<Self> {
        let cosine = angle.into_base().cos();
        if !cosine.is_finite() || cosine.abs() <= 1e-6 {
            return Err(KwaversError::InvalidInput(
                "beam_angle must not be perpendicular to flow".into(),
            ));
        }
        if ![carrier.into_base(), speed.into_base(), rate.into_base()]
            .iter()
            .all(|&x| x.is_finite() && x > 0.)
        {
            return Err(KwaversError::InvalidInput(
                "carrier, speed and sample rate must be finite and positive".into(),
            ));
        }
        Ok(Self {
            metres_per_cycle: speed.into_base() / (2. * carrier.into_base() * cosine),
            hz_per_radian: rate.into_base() / std::f64::consts::TAU,
        })
    }
    pub(super) fn velocity(self, shift: Frequency) -> Velocity {
        Velocity::from_base(shift.into_base() * self.metres_per_cycle)
    }
    pub(super) fn phase_velocity(self, phase: f64) -> Velocity {
        // The even FFT Nyquist bin represents -PRF/2.
        let signed = if phase == std::f64::consts::PI {
            -phase
        } else {
            phase
        };
        self.velocity(Frequency::from_base(signed * self.hz_per_radian))
    }
}
