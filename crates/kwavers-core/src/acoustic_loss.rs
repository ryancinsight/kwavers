//! Separate propagation-loss and intrinsic heating contracts.

use aequitas::systems::si::quantities::{
    Dimensionless, Frequency, Intensity, ReciprocalLength, VolumetricPowerDensity,
};

use crate::error::{KwaversError, KwaversResult};

/// Evaluate a reference pressure-amplitude loss with a dimensionless
/// frequency ratio. The caller validates the physical domain.
#[must_use]
#[inline]
pub fn evaluate_reference_loss(
    reference_loss: ReciprocalLength,
    ratio: Dimensionless,
    exponent: Dimensionless,
) -> ReciprocalLength {
    if reference_loss.into_base() == 0.0 {
        return reference_loss;
    }
    reference_loss * ratio.into_base().powf(exponent.into_base())
}

/// Validated power-law pressure-amplitude loss, in reciprocal metres at a
/// physical reference frequency. Its mechanism is determined by its owner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceLossLaw {
    reference: ReciprocalLength,
    frequency: Frequency,
    exponent: Dimensionless,
}

impl ReferenceLossLaw {
    /// Validate a nonnegative loss and exponent and positive reference frequency.
    ///
    /// # Errors
    /// Rejects nonfinite or out-of-domain inputs.
    pub fn new(
        reference: ReciprocalLength,
        frequency: Frequency,
        exponent: Dimensionless,
    ) -> KwaversResult<Self> {
        if !reference.into_base().is_finite()
            || reference.into_base() < 0.0
            || !frequency.into_base().is_finite()
            || frequency.into_base() <= 0.0
            || !exponent.into_base().is_finite()
            || exponent.into_base() < 0.0
        {
            return Err(KwaversError::InvalidInput(
                "Invalid reference loss law".into(),
            ));
        }
        Ok(Self {
            reference,
            frequency,
            exponent,
        })
    }

    /// Reference amplitude loss.
    #[must_use]
    pub const fn reference(self) -> ReciprocalLength {
        self.reference
    }

    /// Frequency of the reference loss.
    #[must_use]
    pub const fn frequency(self) -> Frequency {
        self.frequency
    }

    /// Dimensionless power-law exponent.
    #[must_use]
    pub const fn exponent(self) -> Dimensionless {
        self.exponent
    }

    /// Evaluate at a nonnegative physical frequency.
    ///
    /// # Errors
    /// Rejects invalid frequencies and nonfinite evaluated loss.
    pub fn at_frequency(self, frequency: Frequency) -> KwaversResult<ReciprocalLength> {
        if !frequency.into_base().is_finite() || frequency.into_base() < 0.0 {
            return Err(KwaversError::InvalidInput("Invalid loss frequency".into()));
        }
        let result =
            evaluate_reference_loss(self.reference, frequency / self.frequency, self.exponent);
        if !result.into_base().is_finite() {
            return Err(KwaversError::InvalidInput(
                "Loss is not representable".into(),
            ));
        }
        Ok(result)
    }
}

/// Effective propagation loss, which can include unresolved scattering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectivePropagationLoss(ReferenceLossLaw);

impl EffectivePropagationLoss {
    /// Attach propagation semantics to a validated loss law.
    #[must_use]
    pub const fn new(law: ReferenceLossLaw) -> Self {
        Self(law)
    }

    /// Retrieve the law for a propagation-only solver.
    #[must_use]
    pub const fn law(self) -> ReferenceLossLaw {
        self.0
    }
}

/// Intrinsic pressure-amplitude absorption, used for heat deposition.
///
/// No implicit conversion exists from total propagation loss.
///
/// ```compile_fail
/// use kwavers_core::acoustic_loss::{EffectivePropagationLoss, IntrinsicAbsorption};
/// fn heat(_: IntrinsicAbsorption) {}
/// fn invalid(loss: EffectivePropagationLoss) { heat(loss); }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntrinsicAbsorption(ReferenceLossLaw);

impl IntrinsicAbsorption {
    /// Attach intrinsic absorption semantics to an independently qualified law.
    #[must_use]
    pub const fn new(law: ReferenceLossLaw) -> Self {
        Self(law)
    }

    /// Compute local volumetric heat generation, `Q = 2 alpha I`.
    ///
    /// # Errors
    /// Rejects invalid frequency, intensity or nonrepresentable heating.
    pub fn heating(
        self,
        frequency: Frequency,
        intensity: Intensity,
    ) -> KwaversResult<VolumetricPowerDensity> {
        if !intensity.into_base().is_finite() || intensity.into_base() < 0.0 {
            return Err(KwaversError::InvalidInput(
                "Invalid acoustic intensity".into(),
            ));
        }
        let heat: VolumetricPowerDensity = self.0.at_frequency(frequency)? * intensity * 2.0;
        if !heat.into_base().is_finite() {
            return Err(KwaversError::InvalidInput(
                "Heating is not representable".into(),
            ));
        }
        Ok(heat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_frequency_scaling_and_heating() {
        let law = ReferenceLossLaw::new(
            ReciprocalLength::from_base(4.0),
            Frequency::from_base(1e6),
            Dimensionless::from_base(1.0),
        )
        .expect("valid law");
        let propagation = EffectivePropagationLoss::new(law);
        let f = Frequency::from_base(500e3);
        assert_eq!(
            propagation.law().at_frequency(f).expect("valid frequency"),
            ReciprocalLength::from_base(2.0)
        );
        let absorption = IntrinsicAbsorption::new(law);
        assert_eq!(
            absorption
                .heating(f, Intensity::from_base(10.0))
                .expect("valid intensity"),
            VolumetricPowerDensity::from_base(40.0)
        );
        assert!(absorption.heating(f, Intensity::from_base(-1.0)).is_err());
    }
}
