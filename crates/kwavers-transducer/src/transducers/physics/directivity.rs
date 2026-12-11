//! Directivity Pattern Module
//!
//! Models the spatial radiation pattern of transducer elements.

use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::{FOUR_PI, TWO_PI};
use leto::Array1;

fn linspace(start: f64, end: f64, num_points: usize) -> Array1<f64> {
    if num_points == 0 {
        return Array1::zeros([0]);
    }
    if num_points == 1 {
        return Array1::from_vec([1], vec![start]).expect("linspace shape must match");
    }
    let step = (end - start) / (num_points - 1) as f64;
    Array1::from_vec(
        [num_points],
        (0..num_points).map(|i| start + step * i as f64).collect(),
    )
    .expect("linspace shape must match")
}

/// Directivity pattern of a transducer element
///
/// Based on Rayleigh-Sommerfeld diffraction theory
/// Reference: Kino (1987) Chapter 4 - Radiation and Reception
#[derive(Debug, Clone)]
pub struct TransducerDirectivityPattern {
    /// Angle vector (degrees)
    pub angles: Array1<f64>,
    /// Normalized pressure amplitude
    pub amplitude: Array1<f64>,
    /// -3 dB beamwidth (degrees)
    pub beamwidth_3db: f64,
    /// -6 dB beamwidth (degrees)
    pub beamwidth_6db: f64,
    /// First sidelobe peak (dB) in the visible half-space, clipped to
    /// grazing incidence for a partial lobe. Negative infinity if absent.
    pub sidelobe_level: f64,
}

/// Principal cut through a rectangular element's surface normal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrincipalPlane {
    /// Width direction (x–z).
    Azimuth,
    /// Height direction (y–z).
    Elevation,
}

impl TransducerDirectivityPattern {
    /// Azimuth cut of a rectangular element. The elevation direction
    /// cosine vanishes in this plane, so the height factor is unity.
    #[must_use]
    pub fn rectangular_element(width: f64, height: f64, frequency: f64, num_points: usize) -> Self {
        Self::rectangular_element_in_plane(
            width,
            height,
            frequency,
            num_points,
            PrincipalPlane::Azimuth,
        )
    }

    /// Principal cut of a uniform rectangular aperture in tissue.
    /// Dimensions are in metres and frequency in hertz.
    #[must_use]
    pub fn rectangular_element_in_plane(
        width: f64,
        height: f64,
        frequency: f64,
        num_points: usize,
        plane: PrincipalPlane,
    ) -> Self {
        let dimension = match plane {
            PrincipalPlane::Azimuth => width,
            PrincipalPlane::Elevation => height,
        };
        // The first zero is π. The first extremum beyond it solves tan x = x.
        Self::pattern(
            dimension,
            frequency,
            num_points,
            kwavers_math::sinc,
            std::f64::consts::PI,
            4.493_409_457_909_064,
        )
    }

    /// Magnitude cut of a uniform circular piston in tissue.
    #[must_use]
    pub fn circular_element(diameter: f64, frequency: f64, num_points: usize) -> Self {
        // J₁ vanishes at the first null. Since jinc′ = −2 J₂(x)/x,
        // the first sidelobe peaks at the first positive zero of J₂.
        Self::pattern(
            diameter,
            frequency,
            num_points,
            kwavers_math::jinc,
            3.831_705_970_207_512_5,
            5.135_622_301_840_683,
        )
    }

    fn pattern(
        size: f64,
        frequency: f64,
        num_points: usize,
        response: impl Fn(f64) -> f64,
        first_null: f64,
        first_peak: f64,
    ) -> Self {
        let limit = std::f64::consts::PI * size * frequency / SOUND_SPEED_TISSUE;
        let angles = linspace(-90.0, 90.0, num_points);
        let mut amplitude = Array1::zeros([num_points]);
        for (i, &angle) in angles.iter().enumerate() {
            amplitude[i] = response(limit * angle.to_radians().sin()).abs();
        }
        // The plot may undersample the entire main lobe. Solve for the
        // half-power and half-amplitude crossings on the monotone lobe.
        let width = |threshold| {
            let (mut lo, mut hi) = (0.0, limit.min(first_null));
            if response(hi) >= threshold {
                return 180.0;
            }
            for _ in 0..52 {
                let mid = (lo + hi) * 0.5;
                if response(mid) > threshold {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            2.0 * (hi / limit).asin().to_degrees()
        };
        let sidelobe_level = if limit <= first_null {
            f64::NEG_INFINITY
        } else {
            20.0 * response(limit.min(first_peak)).abs().log10()
        };
        Self {
            angles,
            amplitude,
            beamwidth_3db: width(std::f64::consts::FRAC_1_SQRT_2),
            beamwidth_6db: width(0.5),
            sidelobe_level,
        }
    }

    /// Calculate beam divergence angle
    #[must_use]
    pub fn divergence_angle(&self) -> f64 {
        self.beamwidth_3db
    }

    /// Estimate directivity index (dB) by a uniform circular cone using
    /// this cut's half-power angle. This approximation cannot recover
    /// the full solid angle of an asymmetric aperture from one cut.
    #[must_use]
    pub fn directivity_index(&self) -> f64 {
        // DI = 10 * log10(4π / Ω)
        // where Ω is the beam solid angle
        let beam_solid_angle = TWO_PI * (1.0 - (self.beamwidth_3db.to_radians() / 2.0).cos());
        10.0 * (FOUR_PI / beam_solid_angle).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_azimuth_uses_width_only() {
        for count in [180, 1801] {
            let pattern =
                TransducerDirectivityPattern::rectangular_element(0.0003, 0.005, 5e6, count);
            assert!(
                (pattern.beamwidth_3db - 54.10).abs() < 0.02,
                "{:?}",
                (pattern.beamwidth_3db, pattern.beamwidth_6db)
            );
            assert!((pattern.beamwidth_6db - 76.55).abs() < 0.02);
        }
    }

    #[test]
    fn first_sidelobe_is_the_peak_after_the_null() {
        for count in [1801, 180, 11] {
            let pattern = TransducerDirectivityPattern::circular_element(0.003, 1e6, count);
            assert!(
                (pattern.sidelobe_level + 17.57015).abs() < 1e-4,
                "n={count}, dB={}",
                pattern.sidelobe_level
            );
        }
    }

    #[test]
    fn elevation_and_azimuth_exchange_when_dimensions_swap() {
        let elevation = TransducerDirectivityPattern::rectangular_element_in_plane(
            0.0003,
            0.005,
            5e6,
            181,
            PrincipalPlane::Elevation,
        );
        let swapped = TransducerDirectivityPattern::rectangular_element(0.005, 0.0003, 5e6, 181);
        assert!((elevation.beamwidth_3db - 3.127_076_38).abs() < 1e-7);
        assert!((elevation.beamwidth_6db - 4.259_964_50).abs() < 1e-7);
        assert!((elevation.sidelobe_level + 13.261_459).abs() < 1e-5);
        assert_eq!(elevation.amplitude, swapped.amplitude);
        let az = TransducerDirectivityPattern::rectangular_element(0.0003, 0.005, 5e6, 181);
        assert_eq!(az.sidelobe_level, f64::NEG_INFINITY);
        assert_eq!(az.amplitude[90], 1.0);
        let x = std::f64::consts::PI * 0.0003 * 5e6 * 0.5 / 1540.0;
        assert!((az.amplitude[120] - x.sin() / x).abs() < 1e-12);
    }

    #[test]
    fn partial_lobe_ends_at_grazing_and_report_labels_azimuth() {
        // ka = 4 lies between the first null and first sidelobe peak.
        let pattern = TransducerDirectivityPattern::circular_element(
            4.0 * 1540.0 / (std::f64::consts::PI * 1e6),
            1e6,
            90,
        );
        assert!((pattern.sidelobe_level - 20.0 * pattern.amplitude[89].log10()).abs() < 1e-10);
        // Width = 0.9 times pitch = 0.3 mm, height = aperture/2 = 5 mm.
        let design =
            super::super::TransducerDesign::design_for_application(5e6, 30, 0.01, None).unwrap();
        assert!(design.design_report().contains("Azimuth beamwidth: 54.1°"));
    }
}
