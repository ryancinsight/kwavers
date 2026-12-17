//! Validity-regime guard for the Gor'kov field evaluation.
//!
//! # Why a guard is needed here
//!
//! Gor'kov's potential keeps only the monopole and dipole terms of
//! the sphere's scattering series. That truncation is the
//! **Rayleigh limit** `ka ≪ 1` (`k = 2π/λ`, `a` the sphere radius):
//! at `ka ≈ 1` the quadrupole and higher partial waves contribute
//! at the same order as the terms kept, and by `ka ≈ 6` (the
//! Ghanem et al. 2020 vortex trap: 3 mm sphere, 1 MHz) the Gor'kov
//! force is not an approximation to the true force at all — the
//! correct model is the partial-wave series of Sapozhnikov &
//! Bailey (2013), tracked as kwavers #1716. A field evaluation
//! that returned a Gor'kov force at such an operating point
//! without comment would hand safety-relevant consumers a number
//! its derivation does not support, so
//! [`gorkov_field_checked`] refuses `ka ≥ 1` outright, and
//! [`gorkov_regime`] classifies the point so callers can see how
//! much margin they have before that refusal.
//!
//! The band edges are order-of-magnitude statements of the
//! truncation, not measured cliffs: below `ka = 0.1` the first
//! neglected partial wave is down by `~(ka)²` relative to the
//! dipole term and the law is quantitatively trustworthy; between
//! 0.1 and 1 it degrades smoothly; at 1 the truncation has no
//! small parameter left.

use super::{GorkovField, GorkovMedium, GorkovParticle};
use aequitas::systems::si::quantities::Frequency;
use kwavers_core::error::{KwaversError, KwaversResult, PhysicsError};
use leto::Array3;
use std::f64::consts::PI;

/// `ka` below which the Gor'kov truncation is quantitatively
/// trustworthy (first neglected partial wave down by `~(ka)²`).
pub const GORKOV_RAYLEIGH_TRUSTWORTHY_MAX_KA: f64 = 0.1;

/// `ka` at and above which [`gorkov_field_checked`] refuses the
/// evaluation: the monopole+dipole truncation has no small
/// parameter left and the partial-wave model (#1716) is required.
pub const GORKOV_RAYLEIGH_MAX_KA: f64 = 1.0;

/// Where an operating point sits relative to the Rayleigh regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GorkovRegimeClass {
    /// `ka < 0.1`: monopole+dipole truncation quantitatively
    /// trustworthy.
    Rayleigh,
    /// `0.1 ≤ ka < 1`: Gor'kov still the right form, but the
    /// neglected partial waves are a growing correction.
    Marginal,
    /// `ka ≥ 1`: outside the Rayleigh regime; a Gor'kov number here
    /// has no derivation behind it.
    OutsideRayleigh,
}

/// Rayleigh-regime assessment of a particle/medium/frequency
/// operating point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GorkovRegime {
    /// Size parameter `ka = 2πf·a/c`.
    pub ka: f64,
    /// Band the size parameter falls in.
    pub class: GorkovRegimeClass,
}

impl GorkovRegime {
    /// True while `ka < 1` — the Gor'kov form is at least the right
    /// truncation (accuracy still wants `ka ≪ 1`; see
    /// [`Self::quantitatively_trustworthy`]).
    #[must_use]
    pub fn within_rayleigh(&self) -> bool {
        self.class != GorkovRegimeClass::OutsideRayleigh
    }

    /// True when `ka < 0.1`, where the truncation is quantitatively
    /// trustworthy.
    #[must_use]
    pub fn quantitatively_trustworthy(&self) -> bool {
        self.class == GorkovRegimeClass::Rayleigh
    }
}

/// Assess the Rayleigh regime of a particle in a medium at a drive
/// frequency.
#[must_use]
pub fn gorkov_regime(
    particle: &GorkovParticle,
    medium: &GorkovMedium,
    frequency: Frequency,
) -> GorkovRegime {
    let ka = 2.0 * PI * frequency.into_base() * particle.radius().into_base()
        / medium.sound_speed().into_base();
    let class = if ka < GORKOV_RAYLEIGH_TRUSTWORTHY_MAX_KA {
        GorkovRegimeClass::Rayleigh
    } else if ka < GORKOV_RAYLEIGH_MAX_KA {
        GorkovRegimeClass::Marginal
    } else {
        GorkovRegimeClass::OutsideRayleigh
    };
    GorkovRegime { ka, class }
}

/// Checked form of [`GorkovField::from_mean_square_fields`]:
/// refuses operating points outside the Rayleigh regime instead of
/// returning a force the derivation does not support.
///
/// # Errors
/// - [`KwaversError::Physics`] with `PhysicsError::InvalidParameter`
///   when `ka ≥` [`GORKOV_RAYLEIGH_MAX_KA`].
/// - Otherwise whatever the underlying evaluation returns (its own
///   input validation: shapes, spacing).
pub fn gorkov_field_checked(
    particle: GorkovParticle,
    medium: GorkovMedium,
    frequency: Frequency,
    mean_pressure_sq: &Array3<f64>,
    mean_velocity_sq: &Array3<f64>,
    spacing_m: [f64; 3],
) -> KwaversResult<GorkovField> {
    let regime = gorkov_regime(&particle, &medium, frequency);
    if !regime.within_rayleigh() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "ka".to_owned(),
            value: regime.ka,
            reason: format!(
                "Gor'kov monopole+dipole truncation requires ka < {GORKOV_RAYLEIGH_MAX_KA}; got ka = {:.2} (finite-ka partial-wave force required, kwavers #1716)",
                regime.ka
            ),
        }));
    }
    GorkovField::from_mean_square_fields(
        particle,
        medium,
        mean_pressure_sq,
        mean_velocity_sq,
        spacing_m,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Dimensionless, Length, MassDensity, Velocity};

    fn water() -> GorkovMedium {
        GorkovMedium::new(MassDensity::from_base(1000.0), Velocity::from_base(1500.0)).unwrap()
    }

    fn particle(radius_m: f64) -> GorkovParticle {
        GorkovParticle::new(
            Length::from_base(radius_m),
            Dimensionless::from_base(1.05),
            Dimensionless::from_base(0.90),
        )
        .unwrap()
    }

    #[test]
    fn regime_bands() {
        // a = 5 µm at 1 MHz in water: ka = 2π·1e6·5e-6/1500 ≈ 0.021.
        let r = gorkov_regime(&particle(5e-6), &water(), Frequency::from_base(1.0e6));
        assert!((r.ka - 0.0209).abs() < 1e-3);
        assert_eq!(r.class, GorkovRegimeClass::Rayleigh);
        assert!(r.within_rayleigh() && r.quantitatively_trustworthy());

        // a = 100 µm at 1 MHz: ka ≈ 0.42 — marginal.
        let r = gorkov_regime(&particle(100e-6), &water(), Frequency::from_base(1.0e6));
        assert_eq!(r.class, GorkovRegimeClass::Marginal);
        assert!(r.within_rayleigh() && !r.quantitatively_trustworthy());

        // The PNAS trap: a = 1.5 mm at 1 MHz: ka ≈ 6.28 — refused.
        let r = gorkov_regime(&particle(1.5e-3), &water(), Frequency::from_base(1.0e6));
        assert!((r.ka - 2.0 * PI).abs() < 1e-2);
        assert_eq!(r.class, GorkovRegimeClass::OutsideRayleigh);
        assert!(!r.within_rayleigh());
    }

    #[test]
    fn checked_evaluation_refuses_the_pnas_operating_point() {
        let shape = [5, 5, 5];
        let p_sq = Array3::<f64>::zeros(shape);
        let v_sq = Array3::<f64>::zeros(shape);
        let refused = gorkov_field_checked(
            particle(1.5e-3),
            water(),
            Frequency::from_base(1.0e6),
            &p_sq,
            &v_sq,
            [1e-4; 3],
        );
        assert!(matches!(
            refused,
            Err(KwaversError::Physics(PhysicsError::InvalidParameter {
                ref parameter,
                value,
                ..
            })) if parameter == "ka" && (value - 2.0 * PI).abs() < 1e-2
        ));

        // A Rayleigh-regime particle passes the guard and evaluates.
        let ok = gorkov_field_checked(
            particle(5e-6),
            water(),
            Frequency::from_base(1.0e6),
            &p_sq,
            &v_sq,
            [1e-4; 3],
        );
        assert!(ok.is_ok());
    }
}
