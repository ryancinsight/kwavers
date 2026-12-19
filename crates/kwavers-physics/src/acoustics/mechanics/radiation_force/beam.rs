//! Beam-shape coefficients (BSCs): the expansion of the incident field
//! about the sphere centre,
//! $$ p_i(\mathbf r) = p_{\mathrm{ref}} \sum_{n=0}^{n_{\max}} \sum_{m=-n}^{n}
//! a_{nm}\, j_n(kr)\, Y_n^m(\theta, \varphi), $$
//! with $p_{\mathrm{ref}}$ a reference pressure amplitude stored with the
//! coefficients. This is the multipole-expansion form of Sapozhnikov &
//! Bailey (2013) / Silva (2011) / Baresch et al. (2013), with fully
//! normalised spherical harmonics.
//!
//! Coefficients are available analytically for a plane wave and a standing
//! wave, and for an arbitrary incident field by spherical-harmonic
//! projection: the field is sampled on a sphere of radius $R$ about the
//! centre (Gauss–Legendre in $\theta$, uniform trapezoid in $\varphi$,
//! which is spectrally exact for the band-limited fields handled here) and
//! $$ a_{nm} = \frac{1}{p_{\mathrm{ref}}\, j_n(kR)}
//! \oint p_i(R, \theta, \varphi)\, Y_n^{m*} \, d\Omega. $$
//! The sampler is a closure over position, so a simulated phasor field is
//! used by closing over its interpolator — no grid type is imposed here.
//! For a centred Bessel vortex, the cone of plane waves gives the
//! coefficients analytically, without any radial projection.

use kwavers_math::fft::Complex64;

use super::special::{spherical_bessel_j, spherical_bessel_j_deriv, spherical_harmonic};
use super::RadiationForceError;

/// Beam-shape coefficients up to degree `n_max`, with their reference
/// pressure. Coefficient layout: index `n*n + n + m` for `m` in `[-n, n]`
/// (the same layout as [`Self::get`]).
#[derive(Debug, Clone, PartialEq)]
pub struct BeamShapeCoefficients {
    n_max: usize,
    reference_pressure: f64,
    coeffs: Vec<Complex64>,
}

fn validate_beam(
    sample_radius: f64,
    wavenumber: f64,
    pressure: f64,
) -> Result<(), RadiationForceError> {
    for (name, value) in [
        ("sample radius", sample_radius),
        ("wavenumber", wavenumber),
        ("reference pressure", pressure),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(RadiationForceError::NonPositiveParameter { name, value });
        }
    }
    Ok(())
}

impl BeamShapeCoefficients {
    /// Highest partial-wave degree retained.
    #[must_use]
    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// Reference pressure $p_{\mathrm{ref}}$ [\Pa] the coefficients are
    /// normalised by.
    #[must_use]
    pub fn reference_pressure(&self) -> f64 {
        self.reference_pressure
    }

    /// Coefficient $a_{nm}$ (zero when $|m| > n$ or $n > n_{\max}$).
    #[must_use]
    pub fn get(&self, n: usize, m: i32) -> Complex64 {
        if n > self.n_max || m < -(n as i32) || m > n as i32 {
            return Complex64::new(0.0, 0.0);
        }
        self.coeffs[n * n + (n as i32 + m) as usize]
    }

    fn blank(n_max: usize, reference_pressure: f64) -> Self {
        Self {
            n_max,
            reference_pressure,
            coeffs: vec![Complex64::new(0.0, 0.0); (n_max + 1) * (n_max + 1)],
        }
    }

    fn set(&mut self, n: usize, m: i32, value: Complex64) {
        self.coeffs[n * n + (n as i32 + m) as usize] = value;
    }

    /// Plane progressive wave of amplitude `pressure` [\Pa] travelling
    /// along $+z$: $a_{n0} = \sqrt{4\pi(2n+1)}\, i^n$, all other
    /// coefficients zero.
    #[must_use]
    pub fn plane_wave(n_max: usize, pressure: f64) -> Self {
        let mut out = Self::blank(n_max, pressure);
        for n in 0..=n_max {
            let v = Complex64::from_polar(
                (4.0 * std::f64::consts::PI * (2 * n + 1) as f64).sqrt(),
                0.0,
            ) * Complex64::new(0.0, 1.0).powi(n as i32);
            out.set(n, 0, v);
        }
        out
    }

    /// Standing wave $p = p_0 \cos(kz + \phi_0)$ of peak amplitude
    /// `pressure` [\Pa] about the sphere centre (the centre sits at phase
    /// $\phi_0$ of the standing wave).
    #[must_use]
    pub fn standing_wave(n_max: usize, pressure: f64, phase: f64) -> Self {
        let mut out = Self::blank(n_max, pressure);
        let i_unit = Complex64::new(0.0, 1.0);
        for n in 0..=n_max {
            let base = (4.0 * std::f64::consts::PI * (2 * n + 1) as f64).sqrt();
            let fwd = Complex64::from_polar(1.0, phase) * i_unit.powi(n as i32);
            let bwd = Complex64::from_polar(1.0, -phase) * (-i_unit).powi(n as i32);
            out.set(n, 0, Complex64::new(base, 0.0) * (fwd + bwd) * 0.5);
        }
        out
    }

    /// Project an arbitrary incident phasor field onto beam-shape
    /// coefficients.
    ///
    /// `sampler` returns the incident pressure phasor [\Pa] at a Cartesian
    /// position $[x, y, z]$ [\m] relative to the sphere centre. Samples are
    /// taken on a sphere of `sample_radius` [\m]; the projection is exact
    /// for fields whose expansion about the centre converges at that
    /// radius (any source-free field, sampled outside any sources).
    /// `reference_pressure` [\Pa] is the $p_{\mathrm{ref}}$ the returned
    /// coefficients are normalised by — choose the beam's characteristic
    /// amplitude.
    ///
    /// Quadrature: `n_theta` Gauss–Legendre nodes in $\theta$ and
    /// `n_phi` uniform nodes in $\varphi$; both must exceed $2 n_{\max}$
    /// for the projection to resolve the retained degrees.
    ///
    /// Conditioning note: the projection divides the degree-$n$ moment
    /// by $j_n(kR)$, which is exponentially small for $n \gg kR$. In
    /// exact arithmetic the moment carries the same factor, but
    /// floating-point noise is amplified by $1/j_n(kR)$ in the high
    /// degrees. Choose $kR$ of order $n_{\max}$ (e.g. $R$ a few sphere
    /// radii for a sphere-centred beam) when the high degrees matter;
    /// for the force sums the polluted degrees are suppressed by the
    /// equally small $S_n$ and $j_n$ factors in the observables.
    ///
    /// # Errors
    /// Rejects non-positive radii/pressures/wavenumber, quadrature orders
    /// too small for `n_max`, and a sampling radius where some retained
    /// $j_n(kR)$ is unresolved. Also rejects nonfinite samples and
    /// coefficients, and returns [`RadiationForceError::QuadratureRule`] if
    /// leto-ops cannot build the `n_theta`-point Gauss–Legendre rule.
    pub fn from_field_sampler(
        sampler: &dyn Fn([f64; 3]) -> Complex64,
        sample_radius: f64,
        wavenumber: f64,
        reference_pressure: f64,
        n_max: usize,
        n_theta: usize,
        n_phi: usize,
    ) -> Result<Self, RadiationForceError> {
        validate_beam(sample_radius, wavenumber, reference_pressure)?;
        if n_theta < 2 * n_max + 2 || n_phi < 2 * n_max + 2 {
            return Err(RadiationForceError::QuadratureTooCoarse {
                n_max,
                n_theta,
                n_phi,
            });
        }
        let kr = wavenumber * sample_radius;
        if !(kr.is_finite() && kr > 0.0) {
            return Err(RadiationForceError::NonPositiveParameter {
                name: "dimensionless sampling radius",
                value: kr,
            });
        }
        // A few ulps in kR must not span a radial root. Use the local
        // slope so a small but well-resolved high-order tail is admissible.
        let mut radial = Vec::with_capacity(n_max + 1);
        for n in 0..=n_max {
            let jn = spherical_bessel_j(n, kr);
            let uncertainty = 8.0 * f64::EPSILON * kr * spherical_bessel_j_deriv(n, kr).abs();
            if !jn.is_finite() || !uncertainty.is_finite() || jn.abs() <= uncertainty {
                return Err(RadiationForceError::ProjectionSingular { n, kr });
            }
            radial.push(jn);
        }
        let (xs, ws) = leto_ops::gauss_legendre_nodes_weights(n_theta)
            .map_err(|reason| RadiationForceError::QuadratureRule { reason })?;
        // Sample the field on the quadrature sphere once.
        let mut samples = vec![Complex64::new(0.0, 0.0); n_theta * n_phi];
        let mut thetas = vec![0.0; n_theta];
        for (i, &x) in xs.iter().enumerate() {
            let theta = x.acos();
            thetas[i] = theta;
            let (st, ct) = (theta.sin(), theta.cos());
            for j in 0..n_phi {
                let phi = 2.0 * std::f64::consts::PI * j as f64 / n_phi as f64;
                let pos = [
                    sample_radius * st * phi.cos(),
                    sample_radius * st * phi.sin(),
                    sample_radius * ct,
                ];
                let sample = sampler(pos);
                if !sample.is_finite() {
                    return Err(RadiationForceError::NonFinite {
                        quantity: "incident pressure sample",
                    });
                }
                samples[i * n_phi + j] = sample;
            }
        }
        let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
        let mut out = Self::blank(n_max, reference_pressure);
        for (n, jn) in radial.into_iter().enumerate() {
            for m in -(n as i32)..=(n as i32) {
                let mut acc = Complex64::new(0.0, 0.0);
                for i in 0..n_theta {
                    let theta = thetas[i];
                    let mut row = Complex64::new(0.0, 0.0);
                    for j in 0..n_phi {
                        let phi = 2.0 * std::f64::consts::PI * j as f64 / n_phi as f64;
                        let y = spherical_harmonic(n, m, theta, phi);
                        row += samples[i * n_phi + j] * y.conj();
                    }
                    acc += Complex64::new(ws[i] * dphi, 0.0) * row;
                }
                let coefficient = acc / jn / reference_pressure;
                if !coefficient.is_finite() {
                    return Err(RadiationForceError::NonFinite {
                        quantity: "beam coefficient",
                    });
                }
                out.set(n, m, coefficient);
            }
        }
        Ok(out)
    }

    /// First-order (or general order `m`) Bessel vortex beam on the $z$
    /// axis, $p = p_0 J_m(k \sin\beta\, \rho) e^{i m \varphi} e^{i k \cos\beta\, z}$,
    /// expanded about the sphere centre. `order` is
    /// the topological charge (signed), `half_cone_angle` is $\beta$ [\rad],
    /// `pressure` is $p_0$ [\Pa].
    ///
    /// # Errors
    /// Rejects non-positive or nonfinite pressure, wavenumber and
    /// sampling radius, or a nonfinite cone angle. The analytic expansion
    /// is independent of the sampling radius, retained for API compatibility.
    pub fn bessel_vortex(
        order: i32,
        half_cone_angle: f64,
        wavenumber: f64,
        pressure: f64,
        sample_radius: f64,
        n_max: usize,
    ) -> Result<Self, RadiationForceError> {
        validate_beam(sample_radius, wavenumber, pressure)?;
        if !half_cone_angle.is_finite() {
            return Err(RadiationForceError::NonFinite {
                quantity: "half-cone angle",
            });
        }
        // Integrate plane-wave BSCs 4π i^n Y_n^m*(β,φ) around the cone
        // with weight i^(-order) exp(i order φ). Only m = order survives.
        // The reference pressure is applied exactly once, on evaluation.
        let mut out = Self::blank(n_max, pressure);
        let i = Complex64::new(0.0, 1.0);
        for n in order.unsigned_abs() as usize..=n_max {
            let phase = i.powi((n as i32 - order).rem_euclid(4));
            let y = spherical_harmonic(n, order, half_cone_angle, 0.0);
            out.set(n, order, 4.0 * std::f64::consts::PI * phase * y.conj());
        }
        Ok(out)
    }

    /// Incident phasor [\Pa] reconstructed from the coefficients at a
    /// Cartesian position relative to the centre. Used by the tests to
    /// verify projections; also useful for diagnostics.
    #[must_use]
    pub fn evaluate(&self, pos: [f64; 3], wavenumber: f64) -> Complex64 {
        let r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
        if r == 0.0 {
            // Only the n = 0 term survives at the centre:
            // p = p_ref a_00 Y_0^0 = p_ref a_00 / sqrt(4 pi).
            return self.reference_pressure * self.get(0, 0) / (4.0 * std::f64::consts::PI).sqrt();
        }
        let theta = (pos[2] / r).clamp(-1.0, 1.0).acos();
        let phi = pos[1].atan2(pos[0]);
        let mut acc = Complex64::new(0.0, 0.0);
        for n in 0..=self.n_max {
            let jn = spherical_bessel_j(n, wavenumber * r);
            for m in -(n as i32)..=(n as i32) {
                let a = self.get(n, m);
                if a.norm_sqr() > 0.0 {
                    acc += a * jn * spherical_harmonic(n, m, theta, phi);
                }
            }
        }
        self.reference_pressure * acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent J1 series for the small arguments in the field test.
    fn j1(x: f64) -> f64 {
        let mut term = x / 2.0;
        let mut sum = term;
        for q in 1..=12 {
            term *= -x * x / (4.0 * f64::from(q * (q + 1)));
            sum += term;
        }
        sum
    }

    const C0: f64 = 1500.0;

    #[test]
    fn plane_wave_coefficients() {
        let bsc = BeamShapeCoefficients::plane_wave(4, 2.0);
        assert_eq!(bsc.reference_pressure(), 2.0);
        // a_00 = sqrt(4 pi); a_10 = sqrt(12 pi) i
        assert!((bsc.get(0, 0) - (4.0 * std::f64::consts::PI).sqrt()).norm() < 1e-13);
        let a10 = bsc.get(1, 0);
        assert!(a10.re.abs() < 1e-13);
        assert!((a10.im - (12.0 * std::f64::consts::PI).sqrt()).abs() < 1e-12);
        assert_eq!(bsc.get(2, 1), Complex64::new(0.0, 0.0));
    }

    #[test]
    fn projection_recovers_plane_wave() {
        // Project the analytic plane wave and compare with the closed
        // form. Sampling radius chosen for kR = 2.5 (conditioning note).
        let k = 2.0 * std::f64::consts::PI * 1000.0 / C0;
        let sampler = |pos: [f64; 3]| Complex64::from_polar(1.0, k * pos[2]);
        let proj = BeamShapeCoefficients::from_field_sampler(&sampler, 2.5 / k, k, 1.0, 8, 40, 40)
            .unwrap();
        let exact = BeamShapeCoefficients::plane_wave(8, 1.0);
        for n in 0..=8 {
            let d = (proj.get(n, 0) - exact.get(n, 0)).norm();
            assert!(d < 1e-8, "n={n} d={d}");
        }
    }

    #[test]
    fn analytic_vortex_reconstructs_field() {
        let a = 1.0e-3;
        let ka = 2.0;
        let k = ka / a;
        let bsc =
            BeamShapeCoefficients::bessel_vortex(1, std::f64::consts::FRAC_PI_4, k, 1.0, a, 12)
                .unwrap();
        // The angular spectrum contains only m = +1.
        for n in 0..=12 {
            for m in -(n as i32)..=(n as i32) {
                if m != 1 {
                    assert_eq!(bsc.get(n, m), Complex64::default());
                }
            }
        }
        // Reconstruct at interior points vs the analytic Bessel field.
        let kr_beam = k * (std::f64::consts::FRAC_PI_4).sin();
        let kz_beam = k * (std::f64::consts::FRAC_PI_4).cos();
        for (x, y, z) in [
            (0.2e-3f64, 0.1e-3f64, 0.3e-3f64),
            (-0.4e-3f64, 0.2e-3f64, -0.1e-3f64),
            (0.0f64, 0.5e-3f64, 0.2e-3f64),
        ] {
            let rho = (x * x + y * y).sqrt();
            let phi = y.atan2(x);
            let expect = Complex64::from_polar(j1(kr_beam * rho), phi)
                * Complex64::from_polar(1.0, kz_beam * z);
            let got = bsc.evaluate([x, y, z], k);
            assert!((got - expect).norm() < 1e-8, "{got} vs {expect}");
        }
    }

    #[test]
    fn projection_rejects_coarse_quadrature() {
        let sampler = |_pos: [f64; 3]| Complex64::new(1.0, 0.0);
        let err = BeamShapeCoefficients::from_field_sampler(&sampler, 1e-3, 1000.0, 1.0, 8, 10, 40);
        assert!(
            matches!(
                err,
                Err(RadiationForceError::QuadratureTooCoarse {
                    n_max: 8,
                    n_theta: 10,
                    n_phi: 40
                })
            ),
            "coarse quadrature must reject with its counts, got {err:?}"
        );
    }
}

#[cfg(test)]
mod angular_tests;
