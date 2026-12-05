//! Canonical, scanner-configurable standard-HU acoustic calibration.
//!
//! The reference profile is a cranial engineering surrogate, not a validated
//! lung model or a universal scanner fit. The gas cutoff (-950 HU), partial
//! volume interpolation to fat (-100 HU), and cortical endpoint (1500 HU) are
//! explicit implementation choices. Air/water endpoints use the nominal
//! constants. The positive-HU segment uses a bounded Aubry-type porosity
//! interpolation (Aubry et al., JASA 113:84–93, 2003,
//! DOI: 10.1121/1.1529663). Webb et al., IEEE TUFFC 65:1111–1124, 2018
//! (https://pmc.ncbi.nlm.nih.gov/articles/PMC6118210/) demonstrates scanner
//! and reconstruction dependence; the reference values are not a fit from
//! Schneider (1996). The reference profile is not clinical qualification.
//!
//! Standard HU and shifted k-Wave CT numbers are deliberately separate.
//! Effective propagation loss is not established intrinsic thermal absorption.

use aequitas::systems::{
    ct::StandardHu,
    si::quantities::{
        AcousticImpedance, Dimensionless, Frequency, MassDensity, ReciprocalLength, Velocity,
    },
};

use super::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_AIR, SOUND_SPEED_WATER_SIM};
use super::tissue_acoustics::{
    ACOUSTIC_ABSORPTION_BRAIN, ACOUSTIC_ABSORPTION_SKULL_MIN, B_OVER_A_BONE, B_OVER_A_SOFT_TISSUE,
    DENSITY_AIR, SOFT_TISSUE_ABSORPTION_POWER_Y,
};
use crate::acoustic_loss::{EffectivePropagationLoss, ReferenceLossLaw};
use crate::error::{KwaversError, KwaversResult};

use crate::units::{
    reference_loss_from_decibels_per_centimetre, reference_loss_to_decibels_per_centimetre,
};

/// Common frequency for the CT reference loss; not an operating frequency.
pub const CT_LOSS_REFERENCE_FREQUENCY: Frequency =
    Frequency::from_base(super::REFERENCE_FREQUENCY_HZ);

/// Calibrated voxel properties in canonical units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtAcousticProperties {
    /// Mass density.
    pub density: MassDensity,
    /// Longitudinal sound speed.
    pub sound_speed: Velocity,
    /// Effective pressure-amplitude propagation loss at 1 MHz.
    /// This is not validated intrinsic absorption for thermal deposition.
    pub reference_loss: ReciprocalLength,
    /// Frequency exponent of the empirical propagation loss.
    pub loss_exponent: Dimensionless,
    /// Acoustic nonlinearity B/A.
    pub nonlinearity: Dimensionless,
}

impl CtAcousticProperties {
    /// Derived acoustic impedance, with no duplicated storage.
    #[must_use]
    pub fn impedance(self) -> AcousticImpedance {
        self.density * self.sound_speed
    }

    /// Validated effective propagation law at the CT reference frequency.
    ///
    /// # Errors
    /// Rejects invalid reference loss or exponent.
    pub fn propagation_loss(self) -> KwaversResult<EffectivePropagationLoss> {
        ReferenceLossLaw::new(
            self.reference_loss,
            CT_LOSS_REFERENCE_FREQUENCY,
            self.loss_exponent,
        )
        .map(EffectivePropagationLoss::new)
    }

    fn is_valid(self) -> bool {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let nonnegative = |x: f64| x.is_finite() && x >= 0.0;
        positive(self.density.into_base())
            && positive(self.sound_speed.into_base())
            && nonnegative(self.reference_loss.into_base())
            && nonnegative(self.loss_exponent.into_base())
            && nonnegative(self.nonlinearity.into_base())
    }

    fn interpolate(self, other: Self, weight: Dimensionless) -> Self {
        let complement = Dimensionless::from_base(1.0) - weight;
        Self {
            density: self.density * complement + other.density * weight,
            sound_speed: self.sound_speed * complement + other.sound_speed * weight,
            reference_loss: self.reference_loss * complement + other.reference_loss * weight,
            loss_exponent: self.loss_exponent * complement + other.loss_exponent * weight,
            nonlinearity: self.nonlinearity * complement + other.nonlinearity * weight,
        }
    }
}

/// One typed calibration anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtCalibrationPoint {
    /// Standard HU coordinate.
    pub hu: StandardHu,
    /// Material properties at the anchor.
    pub properties: CtAcousticProperties,
}

/// Continuous piecewise-linear cranial reference model, bounded by its
/// configured gas and cortical endpoints. Scanner-specific anchors are
/// validated once at construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuAcousticModel {
    points: [CtCalibrationPoint; 4],
}

impl HuAcousticModel {
    /// Construct a scanner-specific gas/fat/water/cortical profile.
    ///
    /// # Errors
    /// Rejects unordered/nonrepresentable HU intervals or nonphysical
    /// coefficients. The endpoint coordinates must straddle the water anchor.
    pub fn new(points: [CtCalibrationPoint; 4]) -> KwaversResult<Self> {
        if points[0].hu.into_hu() >= points[1].hu.into_hu()
            || points[1].hu.into_hu() >= 0.0
            || points[2].hu.into_hu() != 0.0
            || points[3].hu.into_hu() <= 0.0
            || points.iter().any(|p| !p.properties.is_valid())
            || points
                .windows(2)
                .any(|p| p[1].hu.checked_difference(p[0].hu).is_none())
        {
            return Err(KwaversError::InvalidInput(
                "Invalid CT calibration anchors".into(),
            ));
        }
        Ok(Self { points })
    }

    /// Return the validated calibration anchors.
    #[must_use]
    pub const fn points(&self) -> &[CtCalibrationPoint; 4] {
        &self.points
    }

    /// Evaluate a standard-HU voxel, clamping at the profile endpoints.
    ///
    /// # Errors
    /// Rejects nonrepresentable interpolation arithmetic.
    pub fn properties(&self, hu: StandardHu) -> KwaversResult<CtAcousticProperties> {
        if hu <= self.points[0].hu {
            return Ok(self.points[0].properties);
        }
        if hu >= self.points[3].hu {
            return Ok(self.points[3].properties);
        }
        for pair in self.points.windows(2) {
            let [left, right] = pair else { continue };
            if hu == right.hu {
                return Ok(right.properties);
            }
            if hu < right.hu {
                let weight = hu
                    .checked_difference(left.hu)
                    .zip(right.hu.checked_difference(left.hu))
                    .and_then(|(x, width)| x.checked_ratio(width))
                    .ok_or_else(|| {
                        KwaversError::InvalidInput("Invalid CT interpolation interval".into())
                    })?;
                let result = left.properties.interpolate(right.properties, weight);
                if !result.is_valid() {
                    return Err(KwaversError::InvalidInput(
                        "Nonrepresentable CT material interpolation".into(),
                    ));
                }
                return Ok(result);
            }
        }
        Err(KwaversError::InvalidInput(
            "CT coordinate not covered by calibration".into(),
        ))
    }

    /// Decode a raw standard-HU scalar at an array or foreign-language boundary.
    ///
    /// # Errors
    /// Rejects nonfinite HU and invalid interpolation.
    pub fn properties_from_hu(&self, hu: f64) -> KwaversResult<CtAcousticProperties> {
        let hu = StandardHu::try_from_hu(hu)
            .ok_or_else(|| KwaversError::InvalidInput("CT HU must be finite".into()))?;
        self.properties(hu)
    }

    /// Scalar density at a legacy numerical boundary, in kg/m³.
    /// Invalid input yields NaN, not a fabricated material.
    #[must_use]
    pub fn density(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.density.into_base())
    }

    /// Scalar velocity at a legacy numerical boundary, in m/s.
    #[must_use]
    pub fn sound_speed(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.sound_speed.into_base())
    }

    /// Bounded positive-HU interpolation fraction (not a measured porosity).
    #[must_use]
    pub fn bone_fraction(&self, hu: f64) -> f64 {
        if !hu.is_finite() {
            return f64::NAN;
        }
        (hu / self.points[3].hu.into_hu()).clamp(0.0, 1.0)
    }

    /// Legacy reference-loss wire value in dB/cm at 1 MHz.
    #[must_use]
    pub fn absorption(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu).map_or(f64::NAN, |p| {
            reference_loss_to_decibels_per_centimetre(p.reference_loss)
        })
    }

    /// Scalar loss exponent at a numerical boundary.
    #[must_use]
    pub fn power_law_exponent(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.loss_exponent.into_base())
    }

    /// Scalar B/A at a numerical boundary.
    #[must_use]
    pub fn nonlinearity(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.nonlinearity.into_base())
    }
}

impl Default for HuAcousticModel {
    fn default() -> Self {
        let point = |hu, density, speed, loss, exponent, ba| CtCalibrationPoint {
            hu: StandardHu::try_from_hu(hu).expect("finite reference coordinate"),
            properties: CtAcousticProperties {
                density: MassDensity::from_base(density),
                sound_speed: Velocity::from_base(speed),
                reference_loss: reference_loss_from_decibels_per_centimetre(loss),
                loss_exponent: Dimensionless::from_base(exponent),
                nonlinearity: Dimensionless::from_base(ba),
            },
        };
        // Lossless air is a declared interface-test approximation, not an
        // atmospheric absorption law. B/A = gamma - 1 for ideal diatomic gas.
        Self {
            points: [
                point(-950.0, DENSITY_AIR, SOUND_SPEED_AIR, 0.0, 2.0, 0.4),
                point(
                    -100.0,
                    904.0,
                    1450.0,
                    ACOUSTIC_ABSORPTION_BRAIN,
                    SOFT_TISSUE_ABSORPTION_POWER_Y,
                    B_OVER_A_SOFT_TISSUE,
                ),
                point(
                    0.0,
                    DENSITY_WATER_NOMINAL,
                    SOUND_SPEED_WATER_SIM,
                    ACOUSTIC_ABSORPTION_BRAIN,
                    SOFT_TISSUE_ABSORPTION_POWER_Y,
                    B_OVER_A_SOFT_TISSUE,
                ),
                point(
                    1500.0,
                    2100.0,
                    2900.0,
                    ACOUSTIC_ABSORPTION_SKULL_MIN,
                    1.0,
                    B_OVER_A_BONE,
                ),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Frequency, Length};

    fn near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn representative_standard_hu_regressions() {
        let model = HuAcousticModel::default();
        for (hu, rho, c) in [
            (-1024.0, 1.204, 343.0),
            (-1000.0, 1.204, 343.0),
            (-980.0, 1.204, 343.0),
            (-950.0, 1.204, 343.0),
            (-800.0, 160.520_941_176_470_61, 538.352_941_176_470_6),
            (-100.0, 904.0, 1450.0),
            (0.0, 1000.0, 1500.0),
            (50.0, 1036.666_666_666_666_7, 1546.666_666_666_666_7),
            (299.0, 1219.266_666_666_666_7, 1779.066_666_666_666_6),
            (301.0, 1220.733_333_333_333_3, 1780.933_333_333_333_4),
            (1000.0, 1733.333_333_333_333_3, 2433.333_333_333_333),
            (1500.0, 2100.0, 2900.0),
            (2000.0, 2100.0, 2900.0),
            (31_743.0, 2100.0, 2900.0),
        ] {
            let properties = model.properties_from_hu(hu).expect("valid fixture");
            near(properties.density.into_base(), rho, 1e-9);
            near(properties.sound_speed.into_base(), c, 1e-9);
        }
    }

    #[test]
    fn continuity_and_scanner_override() {
        let model = HuAcousticModel::default();
        for anchor in [-950.0, -100.0, 0.0, 300.0, 1500.0] {
            near(
                model.density(anchor - 1e-6),
                model.density(anchor + 1e-6),
                1e-5,
            );
            near(
                model.sound_speed(anchor - 1e-6),
                model.sound_speed(anchor + 1e-6),
                1e-5,
            );
        }
        let mut points = *model.points();
        points[3].properties.sound_speed = Velocity::from_base(3100.0);
        let scanner = HuAcousticModel::new(points).expect("valid scanner");
        near(scanner.sound_speed(3000.0), 3100.0, 1e-9);
        points[3].properties.density = MassDensity::from_base(-1.0);
        assert!(HuAcousticModel::new(points).is_err());
        assert!(model.properties_from_hu(f64::NAN).is_err());
    }

    #[test]
    fn physical_water_air_transmission_and_slab() {
        let model = HuAcousticModel::default();
        let water = model.properties_from_hu(0.0).expect("water");
        let air = model.properties_from_hu(-1000.0).expect("air");
        let ratio: Dimensionless = air.impedance() / water.impedance();
        let r = ratio.into_base();
        let transmitted = 4.0 * r / (1.0 + r).powi(2);
        let reflected = ((r - 1.0) / (r + 1.0)).powi(2);
        near(transmitted, 0.001_100_652_531_669_478_8, 1e-12);
        near(transmitted + reflected, 1.0, 1e-12);
        for (f, expected) in [
            (220e3, 3.164_425_750_646_138_6e-7),
            (500e3, 1.181_396_578_169_546_7e-6),
            (1e6, 3.973_161_723_878_772_4e-7),
        ] {
            let phase: Dimensionless =
                Frequency::from_base(f) * Length::from_base(0.002) / air.sound_speed;
            let q = 2.0 * core::f64::consts::PI * phase.into_base();
            let slab = 1.0 / (1.0 + 0.25 * (r - r.recip()).powi(2) * q.sin().powi(2));
            near(slab, expected, 1e-12);
        }
    }

    #[test]
    fn lossless_cortical_slab_reference_transmission() {
        let model = HuAcousticModel::default();
        let water = model.properties_from_hu(0.0).expect("water");
        let bone = model.properties_from_hu(1500.0).expect("bone");
        let r = (bone.impedance() / water.impedance()).into_base();
        let transit = Length::from_base(0.006) / bone.sound_speed;
        near(transit.into_base(), 2.068_965_517_241_379e-6, 1e-15);
        for (f, expected) in [
            (220e3, 0.780_694_969_574_605_9),
            (500e3, 0.856_141_686_786_373_9),
            (1e6, 0.609_360_951_317_980_1),
        ] {
            let cycles: Dimensionless = Frequency::from_base(f) * transit;
            let q = 2.0 * core::f64::consts::PI * cycles.into_base();
            let slab = 1.0 / (1.0 + 0.25 * (r - r.recip()).powi(2) * q.sin().powi(2));
            near(slab, expected, 1e-12);
        }
    }

    #[test]
    fn effective_loss_and_exponent_are_typed_and_bounded() {
        let model = HuAcousticModel::default();
        let air = model.properties_from_hu(-1000.0).expect("air");
        near(air.reference_loss.into_base(), 0.0, 1e-12);
        let water = model.properties_from_hu(0.0).expect("water");
        let bone = model.properties_from_hu(1500.0).expect("bone");
        let mid = model.properties_from_hu(750.0).expect("midpoint");
        near(
            mid.reference_loss.into_base(),
            (water.reference_loss.into_base() + bone.reference_loss.into_base()) / 2.0,
            1e-12,
        );
        near(mid.loss_exponent.into_base(), 1.05, 1e-12);
    }
}
