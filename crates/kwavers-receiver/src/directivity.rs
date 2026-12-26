//! k-Wave-compatible sensor directivity models.
//!
//! Models the per-sensor angular sensitivity defined by k-Wave's
//! `kSensorDirectivity` (`directivity_angle`, `directivity_pattern`, and
//! `directivity_size`).
//!
//! # Mathematical Specification
//!
//! For a 2D sensor element oriented along unit normal
//! $\hat{n} = (\cos\theta_0, \sin\theta_0)$ and a plane wave with wavevector
//! $\mathbf{k} = (k_x, k_y)$ ($k = |\mathbf{k}|$, propagation angle $\phi$):
//!
//! - **`DirectivityPattern::Pressure`** (spatial averaging across a line
//!   element of length $L = \text{size}$):
//!   $$D(\mathbf{k}) = \frac{\sin\left(\frac{L k_\perp}{2}\right)}{\frac{L k_\perp}{2}}, \qquad k_\perp = -k_x \sin\theta_0 + k_y \cos\theta_0 = k \sin(\phi - \theta_0)$$
//!   Broadside ($\phi = \theta_0$) gives $D = 1$; off-axis nulls occur at
//!   $L \sin(\phi - \theta_0) = n \lambda$ for nonzero integers $n$.
//!   When $L = 0$ or $k = 0$, the response falls back to $1$ (omnidirectional).
//!
//! - **`DirectivityPattern::Gradient`** (dipole / pressure-gradient sensor):
//!   $$D(\mathbf{k}) = \frac{k_\parallel}{|\mathbf{k}|} = \cos(\phi - \theta_0), \qquad k_\parallel = k_x \cos\theta_0 + k_y \sin\theta_0$$
//!   Broadside gives $D = 1$, grazing ($\pm \pi/2$) gives $D = 0$, and back-side
//!   ($\pi$) gives $D = -1$. At DC ($|\mathbf{k}| = 0$),
//!   [`SensorDirectivity::response_at_wavevector`] returns $0$ because a
//!   spatially constant field has zero gradient.
//!
//! # References
//!
//! - Treeby & Cox (2010), "k-Wave: MATLAB toolbox for the simulation and
//!   reconstruction of photoacoustic wave fields," *J. Biomed. Opt.*, 15(2),
//!   021314.

use aequitas::systems::si::quantities::{Angle, Length};
use kwavers_core::error::{validation::ValidationError, KwaversError, KwaversResult};
use serde::{Deserialize, Serialize};

/// Threshold below which the sinc argument `x` is evaluated as `1.0`.
///
/// The truncation error of `sin(x)/x ≈ 1` is `x^2 / 6 < 1e-24` for `|x| < 1e-12`.
const SINC_EPS: f64 = 1e-12;

/// k-Wave-compatible directional response model for a sensor element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DirectivityPattern {
    /// Finite-aperture spatial averaging (`sinc` response in k-space),
    /// matching k-Wave's `sensor.directivity_pattern = 'pressure'`.
    #[default]
    Pressure,
    /// Pressure-gradient dipole response (`cos(θ)` in k-space),
    /// matching k-Wave's `sensor.directivity_pattern = 'gradient'`.
    Gradient,
}

impl DirectivityPattern {
    /// Parse a k-Wave pattern string (`"pressure"` or `"gradient"`).
    #[must_use]
    pub fn from_kwave_str(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("pressure") {
            Some(Self::Pressure)
        } else if s.eq_ignore_ascii_case("gradient") {
            Some(Self::Gradient)
        } else {
            None
        }
    }

    /// Return the canonical k-Wave pattern string.
    #[must_use]
    pub const fn as_kwave_str(self) -> &'static str {
        match self {
            Self::Pressure => "pressure",
            Self::Gradient => "gradient",
        }
    }
}

/// Per-sensor directional response specification matching k-Wave's
/// `kSensorDirectivity`.
///
/// Stores SI base values (`angle` in radians, `size` in meters) for
/// compact `Copy` + `serde` ergonomics while exposing typed `aequitas`
/// [`Angle`] and [`Length`] constructors and accessors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SensorDirectivity {
    /// Orientation of maximum sensitivity (radians, measured from the +x axis).
    angle_rad: f64,
    /// Directivity response model (`'pressure'` or `'gradient'`).
    pattern: DirectivityPattern,
    /// Equivalent element width/diameter (meters). `0.0` denotes an
    /// infinitesimal (omnidirectional) element for [`DirectivityPattern::Pressure`].
    size_m: f64,
}

impl<'de> Deserialize<'de> for SensorDirectivity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            angle_rad: f64,
            pattern: DirectivityPattern,
            size_m: f64,
        }

        let raw = Raw::deserialize(deserializer)?;
        Self::new(
            Angle::from_base(raw.angle_rad),
            raw.pattern,
            Length::from_base(raw.size_m),
        )
        .map_err(serde::de::Error::custom)
    }
}

impl Default for SensorDirectivity {
    fn default() -> Self {
        Self::omnidirectional()
    }
}

impl SensorDirectivity {
    /// Construct a validated [`SensorDirectivity`] using typed SI quantities.
    ///
    /// # Errors
    /// Returns [`KwaversError::Validation`] if `angle` is non-finite or if
    /// `size` is non-finite or negative.
    pub fn new(
        angle: Angle<f64>,
        pattern: DirectivityPattern,
        size: Length<f64>,
    ) -> KwaversResult<Self> {
        let angle_rad = angle.into_base();
        let size_m = size.into_base();

        if !angle_rad.is_finite() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: format!(
                        "Sensor directivity angle must be finite, got {angle_rad} rad"
                    ),
                },
            ));
        }
        if !size_m.is_finite() || size_m < 0.0 {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: format!(
                        "Sensor directivity size must be finite and non-negative, got {size_m} m"
                    ),
                },
            ));
        }

        Ok(Self {
            angle_rad,
            pattern,
            size_m,
        })
    }

    /// Construct an omnidirectional sensor directivity (`'pressure'`, `size = 0`).
    #[must_use]
    pub const fn omnidirectional() -> Self {
        Self {
            angle_rad: 0.0,
            pattern: DirectivityPattern::Pressure,
            size_m: 0.0,
        }
    }

    /// Construct a finite-aperture `'pressure'` directivity profile.
    ///
    /// # Errors
    /// Returns [`KwaversError::Validation`] if `angle` is non-finite or `size`
    /// is non-finite or negative.
    pub fn pressure(angle: Angle<f64>, size: Length<f64>) -> KwaversResult<Self> {
        Self::new(angle, DirectivityPattern::Pressure, size)
    }

    /// Construct a dipole `'gradient'` directivity profile (`cos(θ)`).
    ///
    /// # Errors
    /// Returns [`KwaversError::Validation`] if `angle` is non-finite.
    pub fn gradient(angle: Angle<f64>) -> KwaversResult<Self> {
        Self::new(angle, DirectivityPattern::Gradient, Length::from_base(0.0))
    }

    /// Returns `true` if this profile produces unit response at all angles
    /// and wavenumbers (`Pressure` pattern with zero element size).
    #[must_use]
    pub fn is_omnidirectional(&self) -> bool {
        self.pattern == DirectivityPattern::Pressure && self.size_m == 0.0
    }

    /// Orientation of maximum sensitivity as a typed SI [`Angle`].
    #[must_use]
    pub fn angle(&self) -> Angle<f64> {
        Angle::from_base(self.angle_rad)
    }

    /// Orientation of maximum sensitivity in radians.
    #[must_use]
    pub const fn angle_rad(&self) -> f64 {
        self.angle_rad
    }

    /// Directivity response pattern.
    #[must_use]
    pub const fn pattern(&self) -> DirectivityPattern {
        self.pattern
    }

    /// Equivalent element width/diameter as a typed SI [`Length`].
    #[must_use]
    pub fn size(&self) -> Length<f64> {
        Length::from_base(self.size_m)
    }

    /// Equivalent element width/diameter in meters.
    #[must_use]
    pub const fn size_m(&self) -> f64 {
        self.size_m
    }

    /// Evaluate the normalized directivity response for a plane wave arriving
    /// at `incidence_angle` with angular `wavenumber` `k = 2π / λ` (rad/m).
    ///
    /// Returns `1.0` for an omnidirectional sensor (`Pressure` with `size == 0`)
    /// or at `wavenumber == 0.0` for `Pressure`. Returns `0.0` at
    /// `wavenumber == 0.0` for `Gradient` (matching
    /// [`Self::response_at_wavevector`]).
    #[must_use]
    pub fn response_at_angle(&self, incidence_angle: Angle<f64>, wavenumber: f64) -> f64 {
        let delta = incidence_angle.into_base() - self.angle_rad;
        match self.pattern {
            DirectivityPattern::Pressure => {
                if self.size_m == 0.0 || wavenumber == 0.0 {
                    return 1.0;
                }
                let arg = 0.5 * wavenumber * self.size_m * delta.sin();
                normalized_sinc(arg)
            }
            DirectivityPattern::Gradient => {
                if wavenumber == 0.0 {
                    0.0
                } else {
                    wavenumber.signum() * delta.cos()
                }
            }
        }
    }

    /// Evaluate the normalized 2D k-space directivity response for wavevector
    /// `(kx, ky)` (rad/m).
    ///
    /// Avoids trigonometric inverse calls (`atan2`) and square roots for the
    /// `Pressure` pattern so it can be applied efficiently across k-space grids.
    #[must_use]
    pub fn response_at_wavevector(&self, kx: f64, ky: f64) -> f64 {
        let (sin_a, cos_a) = self.angle_rad.sin_cos();
        match self.pattern {
            DirectivityPattern::Pressure => {
                if self.size_m == 0.0 || (kx == 0.0 && ky == 0.0) {
                    return 1.0;
                }
                let k_perp = (-kx).mul_add(sin_a, ky * cos_a);
                let arg = 0.5 * self.size_m * k_perp;
                normalized_sinc(arg)
            }
            DirectivityPattern::Gradient => {
                let k_mag = kx.hypot(ky);
                if k_mag == 0.0 {
                    return 0.0;
                }
                (kx / k_mag).mul_add(cos_a, (ky / k_mag) * sin_a)
            }
        }
    }
}

/// Unnormalized-argument sinc: `sin(x) / x`, equal to `1.0` at `x = 0`.
#[inline]
fn normalized_sinc(x: f64) -> f64 {
    if x.abs() < SINC_EPS {
        1.0
    } else {
        x.sin() / x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::{Degree, Meter, Radian};
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI};

    fn rad(v: f64) -> Angle<f64> {
        Angle::from_unit::<Radian>(v)
    }

    fn deg(v: f64) -> Angle<f64> {
        Angle::from_unit::<Degree>(v)
    }

    fn mm(v: f64) -> Length<f64> {
        Length::from_unit::<Meter>(v * 1e-3)
    }

    #[test]
    fn pressure_broadside_is_unity() {
        let dir = SensorDirectivity::pressure(deg(30.0), mm(2.0)).unwrap();
        let k = 2.0 * PI / 1e-3; // λ = 1 mm
        let r = dir.response_at_angle(deg(30.0), k);
        assert!(
            (r - 1.0).abs() < 1e-12,
            "expected 1.0 at broadside, got {r}"
        );

        let (sin_a, cos_a) = (30.0_f64.to_radians()).sin_cos();
        let rk = dir.response_at_wavevector(k * cos_a, k * sin_a);
        assert!(
            (rk - 1.0).abs() < 1e-12,
            "expected 1.0 at broadside k-vector, got {rk}"
        );
    }

    #[test]
    fn pressure_off_axis_nulls_match_sinc() {
        // Element size L = 2λ => first null at sin(Δθ) = λ/L = 0.5 => Δθ = 30°
        let lambda = 1e-3;
        let k = 2.0 * PI / lambda;
        let size = Length::from_base(2.0 * lambda);
        let dir = SensorDirectivity::pressure(rad(0.0), size).unwrap();

        let null_pos = dir.response_at_angle(rad(FRAC_PI_6), k);
        let null_neg = dir.response_at_angle(rad(-FRAC_PI_6), k);
        assert!(
            null_pos.abs() < 1e-12,
            "expected null at +30°, got {null_pos}"
        );
        assert!(
            null_neg.abs() < 1e-12,
            "expected null at -30°, got {null_neg}"
        );

        // Grazing (Δθ = 90°): sin(90°) = 1 => L sin(θ) = 2λ => second null
        let null_grazing = dir.response_at_angle(rad(FRAC_PI_2), k);
        assert!(
            null_grazing.abs() < 1e-12,
            "expected second null at 90°, got {null_grazing}"
        );

        // At L = λ, grazing gives first null; at 30° gives arg = π/2 => sinc = 2/π
        let dir_1l = SensorDirectivity::pressure(rad(0.0), Length::from_base(lambda)).unwrap();
        let mid = dir_1l.response_at_angle(rad(FRAC_PI_6), k);
        let expected = 2.0 / PI;
        assert!(
            (mid - expected).abs() < 1e-12,
            "expected {expected} at 30° for L=λ, got {mid}"
        );
    }

    #[test]
    fn pressure_wavevector_matches_angle() {
        let dir = SensorDirectivity::pressure(deg(-25.0), mm(1.5)).unwrap();
        let k = 2.0 * PI / 0.8e-3;

        for angle_deg in [-150.0, -90.0, -25.0, 0.0, 15.0, 65.0, 120.0] {
            let theta = angle_deg * PI / 180.0;
            let r_angle = dir.response_at_angle(rad(theta), k);
            let r_kvec = dir.response_at_wavevector(k * theta.cos(), k * theta.sin());
            assert!(
                (r_angle - r_kvec).abs() < 1e-12,
                "mismatch at {angle_deg}°: angle={r_angle}, kvec={r_kvec}"
            );
        }
    }

    #[test]
    fn gradient_cosine_response() {
        let dir = SensorDirectivity::gradient(rad(0.0)).unwrap();
        let k = 2.0 * PI / 1e-3;

        assert!((dir.response_at_angle(rad(0.0), k) - 1.0).abs() < 1e-12);
        assert!(dir.response_at_angle(rad(FRAC_PI_2), k).abs() < 1e-12);
        assert!(dir.response_at_angle(rad(-FRAC_PI_2), k).abs() < 1e-12);
        assert!((dir.response_at_angle(rad(PI), k) + 1.0).abs() < 1e-12);
        assert!((dir.response_at_angle(rad(FRAC_PI_4), k) - FRAC_PI_4.cos()).abs() < 1e-12);

        // Rotated gradient sensor: broadside at +90°
        let dir_y = SensorDirectivity::gradient(deg(90.0)).unwrap();
        assert!((dir_y.response_at_wavevector(0.0, k) - 1.0).abs() < 1e-12);
        assert!(dir_y.response_at_wavevector(k, 0.0).abs() < 1e-12);
        assert!((dir_y.response_at_wavevector(0.0, -k) + 1.0).abs() < 1e-12);
        // Zero gradient at DC for both evaluators
        assert_eq!(dir_y.response_at_wavevector(0.0, 0.0), 0.0);
        assert_eq!(dir_y.response_at_angle(deg(90.0), 0.0), 0.0);
        // Extreme wavevector magnitudes must not overflow or underflow to 0
        assert!((dir.response_at_wavevector(1e200, 0.0) - 1.0).abs() < 1e-12);
        assert!((dir.response_at_wavevector(1e-200, 0.0) - 1.0).abs() < 1e-12);
        // Negative wavenumber reverses direction, matching response_at_wavevector
        assert!((dir.response_at_angle(rad(0.0), -k) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn omnidirectional_fallback() {
        let omni = SensorDirectivity::omnidirectional();
        assert!(omni.is_omnidirectional());
        assert_eq!(omni.pattern(), DirectivityPattern::Pressure);
        assert_eq!(omni.size_m(), 0.0);

        let k = 2.0 * PI / 1e-3;
        for angle_deg in [-180.0, -90.0, -30.0, 0.0, 45.0, 90.0, 135.0] {
            assert_eq!(omni.response_at_angle(deg(angle_deg), k), 1.0);
            let theta = angle_deg * PI / 180.0;
            assert_eq!(
                omni.response_at_wavevector(k * theta.cos(), k * theta.sin()),
                1.0
            );
        }
        assert_eq!(omni.response_at_wavevector(0.0, 0.0), 1.0);

        // Pressure sensor at DC (k = 0) also returns 1.0
        let finite = SensorDirectivity::pressure(rad(0.0), mm(5.0)).unwrap();
        assert!(!finite.is_omnidirectional());
        assert_eq!(finite.response_at_angle(deg(60.0), 0.0), 1.0);
        assert_eq!(finite.response_at_wavevector(0.0, 0.0), 1.0);
    }

    #[test]
    fn validation_rejects_invalid_inputs() {
        assert!(SensorDirectivity::pressure(rad(f64::NAN), mm(1.0)).is_err());
        assert!(SensorDirectivity::pressure(rad(f64::INFINITY), mm(1.0)).is_err());
        assert!(SensorDirectivity::pressure(rad(0.0), mm(-0.5)).is_err());
        assert!(SensorDirectivity::pressure(rad(0.0), mm(f64::NAN)).is_err());
        assert!(SensorDirectivity::gradient(rad(f64::NEG_INFINITY)).is_err());
    }

    #[test]
    fn pattern_kwave_string_roundtrip() {
        assert_eq!(
            DirectivityPattern::from_kwave_str("pressure"),
            Some(DirectivityPattern::Pressure)
        );
        assert_eq!(
            DirectivityPattern::from_kwave_str("GRADIENT"),
            Some(DirectivityPattern::Gradient)
        );
        assert_eq!(DirectivityPattern::from_kwave_str("cardioid"), None);
        assert_eq!(DirectivityPattern::Pressure.as_kwave_str(), "pressure");
        assert_eq!(DirectivityPattern::Gradient.as_kwave_str(), "gradient");
    }

    #[test]
    fn serde_roundtrip() {
        let dir = SensorDirectivity::pressure(deg(45.0), mm(2.5)).unwrap();
        let json = serde_json::to_string(&dir).unwrap();
        let decoded: SensorDirectivity = serde_json::from_str(&json).unwrap();
        assert_eq!(dir, decoded);
    }

    #[test]
    fn serde_rejects_invalid_directivity() {
        let bad = r#"{"angle_rad":0.0,"pattern":"pressure","size_m":-1.0}"#;
        assert!(serde_json::from_str::<SensorDirectivity>(bad).is_err());
    }
}
