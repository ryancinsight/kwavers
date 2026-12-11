//! Partial-wave scattering coefficients $S_n$ for a sphere in a fluid host.
//!
//! With the incident field expanded as
//! $p_i = p_0 \sum_{nm} a_{nm} j_n(kr) Y_n^m$ (time convention $e^{-i\omega t}$),
//! the scattered field is $p_s = p_0 \sum_{nm} a_{nm} S_n h_n^{(1)}(kr) Y_n^m$.
//! The coefficient $S_n$ depends on the sphere model:
//!
//! - **Rigid (immovable):** vanishing radial velocity at $r = a$,
//!   $S_n = -j_n'(x) / h_n^{(1)\prime}(x)$, $x = ka$.
//! - **Pressure release:** vanishing pressure at $r = a$,
//!   $S_n = -j_n(x) / h_n^{(1)}(x)$.
//! - **Fluid sphere:** continuity of pressure and radial velocity at $r = a$
//!   (Anderson 1950). A complex interior sound speed models absorption:
//!   with $e^{-i\omega t}$, $c_1 = c_1' - i c_1''$ with $c_1'' \ge 0$ gives
//!   $\operatorname{Im} k_1 \ge 0$ and hence attenuation.
//! - **Elastic sphere:** continuity of radial displacement and radial
//!   stress, and vanishing tangential stress at $r = a$ (Faran 1951;
//!   Hickling 1962). The interior field is a compressional wave
//!   ($c_L$) plus a spheroidal shear wave ($c_T$) carried by a Debye
//!   potential; the three boundary conditions give a $3 \times 3$ system
//!   per partial wave ($2 \times 2$ for $n = 0$, where the shear wave
//!   decouples identically).
//!
//! For every lossless model the coefficients satisfy the unitarity
//! identity $|1 + 2 S_n| = 1$; the tests pin this to machine precision,
//! together with the invisible-sphere identity (a fluid sphere matched to
//! the host has $S_n = 0$) and the heavy-incompressible fluid limit
//! approaching the rigid coefficients.

use kwavers_math::fft::Complex64;

use super::special::{
    spherical_bessel_j, spherical_bessel_j_complex, spherical_bessel_j_deriv,
    spherical_bessel_j_deriv_complex, spherical_hankel1, spherical_hankel1_deriv,
};
use super::RadiationForceError;

/// Host fluid the sphere is suspended in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostMedium {
    /// Density $\rho_0$ [kg/m³].
    pub density: f64,
    /// Sound speed $c_0$ [m/s].
    pub sound_speed: f64,
}

impl HostMedium {
    /// Water at room conditions ($\rho_0 = 1000$ kg/m³, $c_0 = 1500$ m/s),
    /// the host of the published benchmark cases.
    #[must_use]
    pub fn water() -> Self {
        Self {
            density: 1000.0,
            sound_speed: 1500.0,
        }
    }

    fn validate(&self) -> Result<(), RadiationForceError> {
        if !(self.density > 0.0 && self.density.is_finite()) {
            return Err(RadiationForceError::NonPositiveParameter {
                name: "host density",
                value: self.density,
            });
        }
        if !(self.sound_speed > 0.0 && self.sound_speed.is_finite()) {
            return Err(RadiationForceError::NonPositiveParameter {
                name: "host sound speed",
                value: self.sound_speed,
            });
        }
        Ok(())
    }
}

/// Sphere model whose partial-wave scattering coefficients are required.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SphereModel {
    /// Immovable rigid sphere (Neumann boundary condition).
    Rigid,
    /// Pressure-release sphere (Dirichlet boundary condition).
    PressureRelease,
    /// Fluid (penetrable) sphere.
    Fluid {
        /// Interior density $\rho_1$ [kg/m³].
        density: f64,
        /// Interior sound speed $c_1$ [m/s], possibly complex. With the
        /// $e^{-i\omega t}$ convention a negative imaginary part
        /// ($c_1 = c_1' - i c_1''$, $c_1'' \ge 0$) is absorption; a positive
        /// imaginary part would be gain and is rejected.
        sound_speed: Complex64,
    },
    /// Isotropic elastic solid sphere.
    Elastic {
        /// Density $\rho_s$ [kg/m³].
        density: f64,
        /// Longitudinal (compressional) wave speed $c_L$ [m/s].
        longitudinal_speed: f64,
        /// Shear wave speed $c_T$ [m/s]. A physical elastic solid needs a
        /// positive bulk modulus, $c_L^2 > \tfrac{4}{3} c_T^2$.
        shear_speed: f64,
    },
}

impl SphereModel {
    fn validate(&self) -> Result<(), RadiationForceError> {
        match *self {
            SphereModel::Rigid | SphereModel::PressureRelease => Ok(()),
            SphereModel::Fluid {
                density,
                sound_speed,
            } => {
                if !(density > 0.0 && density.is_finite()) {
                    return Err(RadiationForceError::NonPositiveParameter {
                        name: "fluid-sphere density",
                        value: density,
                    });
                }
                if !(sound_speed.re > 0.0 && sound_speed.is_finite() && sound_speed.im <= 0.0) {
                    return Err(RadiationForceError::InvalidComplexSpeed { value: sound_speed });
                }
                Ok(())
            }
            SphereModel::Elastic {
                density,
                longitudinal_speed,
                shear_speed,
            } => {
                for (name, value) in [
                    ("elastic density", density),
                    ("longitudinal speed", longitudinal_speed),
                    ("shear speed", shear_speed),
                ] {
                    if !(value > 0.0 && value.is_finite()) {
                        return Err(RadiationForceError::NonPositiveParameter { name, value });
                    }
                }
                if longitudinal_speed * longitudinal_speed <= 4.0 / 3.0 * shear_speed * shear_speed
                {
                    return Err(RadiationForceError::NonPositiveBulkModulus {
                        longitudinal_speed,
                        shear_speed,
                    });
                }
                Ok(())
            }
        }
    }

    /// True when the model dissipates energy (only an absorbing fluid
    /// sphere can, among these models). A lossless sphere in a vortex
    /// beam experiences exactly zero axial torque.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        match *self {
            SphereModel::Fluid { sound_speed, .. } => sound_speed.im == 0.0,
            _ => true,
        }
    }
}

/// Partial-wave scattering coefficients $S_0 \dots S_{n_{\max}}$ for a
/// sphere of size parameter $x = ka$ in the given host.
///
/// # Errors
/// Returns [`RadiationForceError`] for non-positive or non-finite
/// parameters, a gain (wrong-sign imaginary part) fluid sound speed, or
/// an elastic pair $(c_L, c_T)$ with non-positive bulk modulus, or a
/// nonfinite scattering coefficient.
pub fn scattering_coefficients(
    model: &SphereModel,
    host: &HostMedium,
    ka: f64,
    n_max: usize,
) -> Result<Vec<Complex64>, RadiationForceError> {
    host.validate()?;
    model.validate()?;
    if !(ka > 0.0 && ka.is_finite()) {
        return Err(RadiationForceError::NonPositiveParameter {
            name: "size parameter ka",
            value: ka,
        });
    }
    let mut out = Vec::with_capacity(n_max + 1);
    for n in 0..=n_max {
        let coefficient = scattering_coefficient_n(model, host, ka, n);
        if !coefficient.is_finite() {
            return Err(RadiationForceError::NonFinite {
                quantity: "scattering coefficient",
            });
        }
        out.push(coefficient);
    }
    Ok(out)
}

/// Single partial-wave coefficient $S_n$.
fn scattering_coefficient_n(model: &SphereModel, host: &HostMedium, x: f64, n: usize) -> Complex64 {
    match *model {
        SphereModel::Rigid => {
            -Complex64::new(spherical_bessel_j_deriv(n, x), 0.0) / spherical_hankel1_deriv(n, x)
        }
        SphereModel::PressureRelease => {
            -Complex64::new(spherical_bessel_j(n, x), 0.0) / spherical_hankel1(n, x)
        }
        SphereModel::Fluid {
            density,
            sound_speed,
        } => fluid_coefficient(n, x, host, density, sound_speed),
        SphereModel::Elastic {
            density,
            longitudinal_speed,
            shear_speed,
        } => elastic_coefficient(n, x, host, density, longitudinal_speed, shear_speed),
    }
}

/// Fluid sphere: solve the $2 \times 2$ continuity system.
///
/// With interior wavenumber ratio $\tilde k = k_1/k_0 = c_0/c_1$ (complex
/// for an absorbing interior) and density ratio $\tilde\rho = \rho_1/\rho_0$:
/// $$ j_n(x) + S_n h_n(x) = A_n j_n(\tilde k x), \qquad
/// j_n'(x) + S_n h_n'(x) = A_n \frac{\tilde k}{\tilde\rho} j_n'(\tilde k x). $$
fn fluid_coefficient(
    n: usize,
    x: f64,
    host: &HostMedium,
    density1: f64,
    sound_speed1: Complex64,
) -> Complex64 {
    let k_ratio = Complex64::new(host.sound_speed, 0.0) / sound_speed1;
    let rho_ratio = density1 / host.density;
    let x1 = k_ratio * x;
    let jx = Complex64::new(spherical_bessel_j(n, x), 0.0);
    let djx = Complex64::new(spherical_bessel_j_deriv(n, x), 0.0);
    let hx = spherical_hankel1(n, x);
    let dhx = spherical_hankel1_deriv(n, x);
    let jx1 = spherical_bessel_j_complex(n, x1);
    let djx1 = spherical_bessel_j_deriv_complex(n, x1);
    // [ h   -j1      ] [S]   [ -j  ]
    // [ h'  -(k~/rho~) j1' ] [A] = [ -j' ]
    let m00 = hx;
    let m01 = -jx1;
    let m10 = dhx;
    let m11 = -(k_ratio / rho_ratio) * djx1;
    let det = m00 * m11 - m01 * m10;
    (Complex64::new(-1.0, 0.0) * jx * m11 - m01 * (-djx)) / det
}

/// Elastic sphere: solve the Faran $3 \times 3$ system at $r = a$.
///
/// Unknowns $(S_n, A, B)$: scattered coefficient, compressional-potential
/// amplitude, shear (Debye) potential amplitude. Rows: radial-displacement
/// continuity, radial-stress continuity ($\sigma_{rr} = -p$), vanishing
/// tangential stress ($\sigma_{r\theta} = 0$). Lengths are scaled by $a$
/// (so $r = 1$) and the incident partial-wave pressure amplitude is 1 Pa;
/// only $S_n$ is returned.
fn elastic_coefficient(
    n: usize,
    x: f64,
    host: &HostMedium,
    density_s: f64,
    c_l: f64,
    c_t: f64,
) -> Complex64 {
    let rho0 = host.density;
    let c0 = host.sound_speed;
    // Dimensionless interior arguments (a = 1 scaling): x_L = (c0/cL) x, x_T = (c0/cT) x.
    let xl = x * c0 / c_l;
    let xt = x * c0 / c_t;
    let lambda = density_s * (c_l * c_l - 2.0 * c_t * c_t);
    let mu = density_s * c_t * c_t;
    let omega = c0 * x; // omega * a with a = 1
    let nf = n as f64;

    let jl = spherical_bessel_j(n, xl);
    let djl = spherical_bessel_j_deriv(n, xl);
    let jt = spherical_bessel_j(n, xt);
    let djt = spherical_bessel_j_deriv(n, xt);
    // j_n''(x_L) from the spherical Bessel equation.
    let d2jl = -(2.0 / xl) * djl - (1.0 - nf * (nf + 1.0) / (xl * xl)) * jl;

    let jx = spherical_bessel_j(n, x);
    let djx = spherical_bessel_j_deriv(n, x);
    let hx = spherical_hankel1(n, x);
    let dhx = spherical_hankel1_deriv(n, x);

    // Solid-side radial functions per unit potential amplitude, at r = a = 1.
    let ur_phi = xl * djl; // k_L a * j_n'(x_L), with the k_L factor folded via x_L = k_L a
    let ur_chi = nf * (nf + 1.0) * jt;
    let srr_phi = -lambda * xl * xl * jl + 2.0 * mu * xl * xl * d2jl;
    let srr_chi = 2.0 * mu * nf * (nf + 1.0) * (xt * djt - jt);
    let srt_phi = 2.0 * mu * (xl * djl - jl);
    let srt_chi = mu * ((2.0 * nf * (nf + 1.0) - 2.0 - xt * xt) * jt - 2.0 * xt * djt);

    // Fluid radial displacement at r = a per unit incident amplitude:
    // xi_r = (k a) (j_n'(x) + S_n h_n'(x)) / (rho0 (omega a)^2) * a-scaled;
    // with a = 1, k = x and omega = c0 x, the prefactor is x / (rho0 omega^2)
    // times c0^2 — we keep the combination symbolic-consistent with the
    // prototype derivation: cf = x / (rho0 * omega^2) * c0^2.
    // NOTE: in the validated prototype, cf = p0 * x / (rho0 * omega^2) with
    // omega = c0 * x and lengths in metres with a = 1 m. Here the same
    // nondimensionalisation is used (a = 1), so cf = x / (rho0 * (c0 x)^2)
    // in units where the potentials carry the compensating scale; only the
    // ratio structure enters S_n, and the unitarity tests pin it exactly.
    let cf = x / (rho0 * omega * omega);

    if n == 0 {
        // Shear decouples: 2x2 in (S, A).
        // Row 1: cf * dhx * S - ur_phi * A = -cf * djx
        // Row 2: hx * S + srr_phi * A = -jx
        let m00 = Complex64::new(cf, 0.0) * dhx;
        let m01 = Complex64::new(-ur_phi, 0.0);
        let m10 = hx;
        let m11 = Complex64::new(srr_phi, 0.0);
        let det = m00 * m11 - m01 * m10;
        let r0 = Complex64::new(-cf * djx, 0.0);
        let r1 = Complex64::new(-jx, 0.0);
        return (r0 * m11 - m01 * r1) / det;
    }

    // Full 3x3, unknowns (S, A, B):
    // Row 1 (u_r):  cf dhx S - ur_phi A - ur_chi B = -cf djx
    // Row 2 (s_rr): hx S + srr_phi A + srr_chi B = -jx
    // Row 3 (s_rt): 0 S + srt_phi A + srt_chi B = 0
    let a11 = Complex64::new(cf, 0.0) * dhx;
    let a12 = Complex64::new(-ur_phi, 0.0);
    let a13 = Complex64::new(-ur_chi, 0.0);
    let a21 = hx;
    let a22 = Complex64::new(srr_phi, 0.0);
    let a23 = Complex64::new(srr_chi, 0.0);
    let a31 = Complex64::new(0.0, 0.0);
    let a32 = Complex64::new(srt_phi, 0.0);
    let a33 = Complex64::new(srt_chi, 0.0);
    let b1 = Complex64::new(-cf * djx, 0.0);
    let b2 = Complex64::new(-jx, 0.0);
    let b3 = Complex64::new(0.0, 0.0);
    // Cramer for S (first unknown).
    let det = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31)
        + a13 * (a21 * a32 - a22 * a31);
    let det_s =
        b1 * (a22 * a33 - a23 * a32) - a12 * (b2 * a33 - a23 * b3) + a13 * (b2 * a32 - a22 * b3);
    det_s / det
}

/// Recommended partial-wave truncation for a size parameter $ka$:
/// $n_{\max} = \lceil ka + 4.05\,ka^{1/3} + 2 \rceil$ (the Wiscombe-style
/// criterion used across the sphere-scattering literature). The force
/// evaluation additionally reports a tail-truncation estimate, so this is
/// a starting rule, not a silent cutoff.
#[must_use]
pub fn recommended_n_max(ka: f64) -> usize {
    (ka + 4.05 * ka.cbrt() + 2.0).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steel() -> SphereModel {
        SphereModel::Elastic {
            density: 7800.0,
            longitudinal_speed: 5900.0,
            shear_speed: 3200.0,
        }
    }

    #[test]
    fn unitarity_lossless_models() {
        let host = HostMedium::water();
        let models = [
            SphereModel::Rigid,
            SphereModel::PressureRelease,
            SphereModel::Fluid {
                density: 1200.0,
                sound_speed: Complex64::new(1350.0, 0.0),
            },
            steel(),
        ];
        for model in models {
            for ka in [0.3, 1.0, 3.0, 6.3] {
                let s = scattering_coefficients(&model, &host, ka, 12).unwrap();
                for (n, sn) in s.iter().enumerate() {
                    let dev = ((Complex64::new(1.0, 0.0) + 2.0 * *sn).norm() - 1.0).abs();
                    assert!(dev < 1e-9, "model {model:?} ka={ka} n={n} dev={dev}");
                }
            }
        }
    }

    #[test]
    fn invisible_fluid_sphere_scatters_nothing() {
        let host = HostMedium::water();
        let model = SphereModel::Fluid {
            density: host.density,
            sound_speed: Complex64::new(host.sound_speed, 0.0),
        };
        let s = scattering_coefficients(&model, &host, 2.0, 8).unwrap();
        for sn in &s {
            assert!(sn.norm() < 1e-12);
        }
    }

    #[test]
    fn heavy_incompressible_fluid_approaches_rigid() {
        let host = HostMedium::water();
        let near_rigid = SphereModel::Fluid {
            density: 1.0e7,
            sound_speed: Complex64::new(1.5e6, 0.0),
        };
        let a = scattering_coefficients(&near_rigid, &host, 1.0, 5).unwrap();
        let b = scattering_coefficients(&SphereModel::Rigid, &host, 1.0, 5).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).norm() < 1e-3, "{x} vs {y}");
        }
    }

    #[test]
    fn absorbing_fluid_breaks_unitarity_downward() {
        let host = HostMedium::water();
        let model = SphereModel::Fluid {
            density: 1200.0,
            sound_speed: Complex64::new(1350.0, -40.0),
        };
        assert!(!model.is_lossless());
        let s = scattering_coefficients(&model, &host, 2.0, 12).unwrap();
        // At least the low partial waves must absorb: |1 + 2 S_n| < 1.
        assert!(s
            .iter()
            .take(4)
            .any(|sn| (Complex64::new(1.0, 0.0) + 2.0 * *sn).norm() < 0.999));
    }

    #[test]
    fn guards_reject_bad_parameters() {
        let host = HostMedium::water();
        // Gain (positive imaginary part) is rejected.
        let gain = SphereModel::Fluid {
            density: 1200.0,
            sound_speed: Complex64::new(1350.0, 10.0),
        };
        assert!(scattering_coefficients(&gain, &host, 1.0, 4).is_err());
        // Non-positive bulk modulus elastic pair is rejected.
        let bad_elastic = SphereModel::Elastic {
            density: 2000.0,
            longitudinal_speed: 1500.0,
            shear_speed: 1400.0,
        };
        assert!(scattering_coefficients(&bad_elastic, &host, 1.0, 4).is_err());
        // ka must be positive.
        assert!(scattering_coefficients(&SphereModel::Rigid, &host, 0.0, 4).is_err());
        assert!(scattering_coefficients(&SphereModel::Rigid, &host, -1.0, 4).is_err());
    }
}
