//! Apollo's orthonormal basis for modal analysis. Angles are typed radians.
//! Ordinary polynomial and derivative users keep the Leto exports at crate root.
use crate::fft::Complex64;

pub use apollo_sht::{
    associated_legendre, real_spherical_harmonic, Azimuth, PolarAngle, RealShError,
    RealSphericalHarmonicBasis, MAX_REAL_SH_DEGREE,
};

/// Evaluate the complex Condon–Shortley harmonic with phase `exp(i m phi)`.
/// The shared real and complex qualification range ends at degree 85.
/// Convert components by value across the two Eunomia versions.
///
/// # Panics
///
/// Panics when `|order| > degree` or `degree > MAX_REAL_SH_DEGREE`.
#[must_use]
pub fn spherical_harmonic(
    degree: usize,
    order: isize,
    theta: PolarAngle,
    phi: Azimuth,
) -> Complex64 {
    assert!(degree <= MAX_REAL_SH_DEGREE, "unsupported harmonic degree");
    let y = apollo_sht::spherical_harmonic(degree, order, theta, phi);
    Complex64::new(y.re, y.im)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_basis_and_native_complex_type() {
        assert_eq!(associated_legendre(1, 1, 0.0), -1.0);
        let theta = PolarAngle::from_radians(std::f64::consts::FRAC_PI_2);
        let phi = Azimuth::from_radians(0.3);
        let y: Complex64 = spherical_harmonic(1, -1, theta, phi);
        let expected = Complex64::from_polar((3.0 / (8.0 * std::f64::consts::PI)).sqrt(), -0.3);
        assert!((y - expected).norm() < 1e-14);
        assert!(real_spherical_harmonic(85, -85, theta, phi).is_ok());
        for l in 0..=85 {
            assert!((associated_legendre(l, 0, 0.7) - crate::legendre_poly(l, 0.7)).abs() < 1e-13);
        }
    }
}
