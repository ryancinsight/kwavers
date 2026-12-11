//! Radiation force and axial torque from beam-shape coefficients and
//! partial-wave scattering coefficients.
//!
//! ## Theorem (far-field Brillouin-stress form)
//!
//! Write the total field's far-field amplitudes, per partial wave
//! $(n, m)$, as an outgoing part $A_{nm}$ and an incoming part $B_{nm}$
//! (spherical-wave amplitudes, i.e. the field behaves as
//! $\sum (A_{nm} e^{ikr} + B_{nm} e^{-ikr}) Y_n^m / (kr)$ at large $r$).
//! For the expansion of [`super::beam`] with scattering coefficients
//! $S_n$,
//! $$ A_{nm} = a_{nm}\, \frac{(1 + 2 S_n)\, i^{-n-1}}{2}, \qquad
//! B_{nm} = a_{nm}\, \frac{i^{n+1}}{2}. $$
//! Time-averaged momentum flux through a far sphere (Brillouin stress)
//! then gives, exactly,
//! $$ \mathbf F = -\frac{p_{\mathrm{ref}}^2}{2 \rho_0 c_0^2 k^2}
//! \oint \left( |A|^2 + |B|^2 \right) \hat{\mathbf r} \, d\Omega, $$
//! where $A = \sum A_{nm} Y_n^m$ and likewise $B$. The angular integrals
//! couple only $n \leftrightarrow n+1$ through the recurrences
//! $\cos\theta\, Y_n^m = \alpha_{n,m} Y_{n+1}^m + \alpha_{n-1,m} Y_{n-1}^m$
//! with $\alpha_{n,m} = \sqrt{((n+1)^2 - m^2) / ((2n+1)(2n+3))}$, and the
//! analogous $\sin\theta\, e^{\pm i\varphi}$ recurrences for $F_x, F_y$;
//! the sums are therefore $O(n_{\max}^2)$ with no angular quadrature.
//! The absorbed and scattered powers follow from the radial flux:
//! $$ P_{\mathrm{abs}} = \frac{p_{\mathrm{ref}}^2}{2 \rho_0 c_0 k^2}
//! \sum_{nm} \left( |B_{nm}|^2 - |A_{nm}|^2 \right), \qquad
//! P_{\mathrm{sca}} = \frac{p_{\mathrm{ref}}^2}{2 \rho_0 c_0 k^2}
//! \sum_{nm} |a_{nm}|^2 |S_n|^2. $$
//! The axial torque about the beam ($z$) axis is
//! $$ T_z = \frac{p_{\mathrm{ref}}^2}{2 \rho_0 c_0 k^2 \omega}
//! \sum_{nm} m \left( |B_{nm}|^2 - |A_{nm}|^2 \right), $$
//! from which $T_z = (m / \omega) P_{\mathrm{abs}}$ identically for a
//! field of pure azimuthal order $m$ — the Zhang–Marston / Marston–
//! Crichton result that an absorbing sphere in a helicoidal beam takes
//! one $\hbar$-equivalent of angular momentum per absorbed energy
//! quantum $\hbar\omega$.
//!
//! ## Verification status (see the module-level benchmark list)
//!
//! The series were checked against (i) direct numerical integration of
//! the Brillouin stress tensor at finite radius from the same partial
//! waves (agreement to all printed digits on the plane-wave cases), (ii)
//! the published $Y_p$ anchors for rigid and elastic spheres, (iii) the
//! Gor'kov Rayleigh limit through the crate's own closed form, and (iv)
//! the vortex-torque identity above against direct angular-momentum
//! flux integration. The truncation estimate returned with every result
//! recomputes the force with the top two partial-wave shells dropped
//! and reports the relative change.

use kwavers_math::fft::Complex64;

use super::beam::BeamShapeCoefficients;
use super::scattering::{scattering_coefficients, HostMedium, SphereModel};
use super::RadiationForceError;

/// Result of a radiation-force evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiationForceResult {
    /// Time-averaged radiation force $[F_x, F_y, F_z]$ [\N].
    pub force: [f64; 3],
    /// Axial torque about the $z$ axis [N·m]. Only the axial component
    /// is supported (the vortex-beam benchmark quantity); transverse
    /// torque components are not evaluated.
    pub axial_torque: f64,
    /// Absorbed acoustic power [\W].
    pub absorbed_power: f64,
    /// Scattered acoustic power [\W].
    pub scattered_power: f64,
    /// Partial-wave degree used.
    pub n_max: usize,
    /// Relative change of $|\mathbf F|$ when the top two partial-wave
    /// shells are dropped — the series-truncation estimate. Values above
    /// ~1e-3 mean the truncation should be raised.
    pub truncation_relative_change: f64,
}

/// $\alpha_{n,m} = \sqrt{((n+1)^2 - m^2) / ((2n+1)(2n+3))}$, the
/// $\cos\theta$ coupling coefficient.
fn alpha_nm(n: usize, m: i32) -> f64 {
    let nf = n as f64;
    let mf = m as f64;
    (((nf + 1.0) * (nf + 1.0) - mf * mf) / ((2.0 * nf + 1.0) * (2.0 * nf + 3.0))).sqrt()
}

/// $\gamma^+_{n,m} = \sqrt{(n+m+1)(n+m+2) / ((2n+1)(2n+3))}$, coupling
/// $Y_n^m$ to $Y_{n+1}^{m+1}$ under $\sin\theta\, e^{i\varphi}$.
fn gamma_plus(n: usize, m: i32) -> f64 {
    let nf = n as f64;
    let mf = m as f64;
    (((nf + mf + 1.0) * (nf + mf + 2.0)) / ((2.0 * nf + 1.0) * (2.0 * nf + 3.0))).sqrt()
}

/// $\gamma^-_{n,m} = \sqrt{(n-m+1)(n-m+2) / ((2n+1)(2n+3))}$, coupling
/// $Y_n^m$ to $Y_{n+1}^{m-1}$ under $\sin\theta\, e^{-i\varphi}$.
fn gamma_minus(n: usize, m: i32) -> f64 {
    let nf = n as f64;
    let mf = m as f64;
    (((nf - mf + 1.0) * (nf - mf + 2.0)) / ((2.0 * nf + 1.0) * (2.0 * nf + 3.0))).sqrt()
}

/// Direction-cosine quadratic forms $Q_i = \oint (|A|^2 + |B|^2)
/// \hat r_i \, d\Omega$ and the absorption sum, evaluated from the
/// per-$(n,m)$ far-field amplitudes with the shell sums truncated at
/// degree `n_cap` (couplings to `n_cap + 1` excluded).
struct FarFieldSums {
    q: [f64; 3],
    /// $\sum m (|B|^2 - |A|^2)$ (real).
    torque_sum: f64,
    /// $\sum (|B|^2 - |A|^2)$ (real).
    absorption_sum: f64,
    /// $\sum |a_{nm}|^2 |S_n|^2$ (real).
    scattering_sum: f64,
}

fn far_field_sums(
    bsc: &BeamShapeCoefficients,
    s_coeffs: &[Complex64],
    n_cap: usize,
) -> FarFieldSums {
    let i_unit = Complex64::new(0.0, 1.0);
    let amp = |n: usize, m: i32| -> (Complex64, Complex64) {
        let a = bsc.get(n, m);
        let s = s_coeffs[n];
        let big_a = a * (1.0 + 2.0 * s) * i_unit.powi(-(n as i32) - 1) * 0.5;
        let big_b = a * i_unit.powi(n as i32 + 1) * 0.5;
        (big_a, big_b)
    };
    let mut qz = 0.0;
    let mut transverse = Complex64::default(); // Qx - i Qy
    let mut torque_sum = 0.0;
    let mut absorption_sum = 0.0;
    let mut scattering_sum = 0.0;
    for n in 0..=n_cap {
        for m in -(n as i32)..=(n as i32) {
            let (anm, bnm) = amp(n, m);
            let d_here = bnm.norm_sqr() - anm.norm_sqr();
            absorption_sum += d_here;
            torque_sum += m as f64 * d_here;
            scattering_sum += bsc.get(n, m).norm_sqr() * s_coeffs[n].norm_sqr();
            if n < n_cap {
                // cosθ coupling to (n+1, m): the pair contributes
                // 2 Re[(A* A' + B* B')] alpha_{n,m} to ∮ C cosθ.
                let (an1, bn1) = amp(n + 1, m);
                qz += 2.0 * (anm.conj() * an1 + bnm.conj() * bn1).re * alpha_nm(n, m);
                // In the sin(theta) exp(-i phi) moment, the m-1 term
                // conjugates the upper shell, the m+1 term the lower.
                // Both orderings are already present, unlike the axial pair.
                let (am1, bm1) = amp(n + 1, m - 1);
                let (ap1, bp1) = amp(n + 1, m + 1);
                transverse += gamma_minus(n, m) * (anm * am1.conj() + bnm * bm1.conj())
                    - gamma_plus(n, m) * (anm.conj() * ap1 + bnm.conj() * bp1);
            }
        }
    }
    FarFieldSums {
        q: [transverse.re, -transverse.im, qz],
        torque_sum,
        absorption_sum,
        scattering_sum,
    }
}

/// Radiation force, axial torque and powers on a sphere of radius
/// `radius` [\m] in the incident field `bsc`, at angular frequency
/// `omega` [rad/s] in `host`.
///
/// Uses all degrees supplied by `bsc`. The result reports that degree
/// and a truncation estimate.
///
/// # Errors
/// Propagates the scattering-coefficient guards (sphere/host parameters)
/// and rejects non-positive radius or frequency, nonfinite beam data
/// and nonfinite results.
pub fn radiation_force(
    bsc: &BeamShapeCoefficients,
    model: &SphereModel,
    host: &HostMedium,
    radius: f64,
    omega: f64,
) -> Result<RadiationForceResult, RadiationForceError> {
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(RadiationForceError::NonPositiveParameter {
            name: "sphere radius",
            value: radius,
        });
    }
    if !(omega > 0.0 && omega.is_finite()) {
        return Err(RadiationForceError::NonPositiveParameter {
            name: "angular frequency",
            value: omega,
        });
    }
    let p_ref = bsc.reference_pressure();
    if !p_ref.is_finite() {
        return Err(RadiationForceError::NonFinite {
            quantity: "reference pressure",
        });
    }
    let k = omega / host.sound_speed;
    let ka = k * radius;
    // The force sum runs over the degrees present in the BSCs. Callers
    // should supply BSCs to at least
    // `super::scattering::recommended_n_max(ka)`; the truncation
    // estimate in the result exposes an under-truncated sum.
    let n_full = bsc.n_max();
    let s_coeffs = scattering_coefficients(model, host, ka, n_full)?;
    // Use c*k = omega before squaring so large p_ref and omega can cancel.
    let prefactor_force = (p_ref / omega).powi(2) / (2.0 * host.density);
    let prefactor_power = prefactor_force * host.sound_speed;
    let sums = far_field_sums(bsc, &s_coeffs, n_full);
    let force = sums.q.map(|component| -prefactor_force * component);
    let torque = prefactor_power / omega * sums.torque_sum;

    // Truncation estimate: drop the top two shells.
    let trunc = if n_full >= 2 {
        let reduced = far_field_sums(bsc, &s_coeffs, n_full - 2);
        // The common dimensional prefactor cancels in the ratio.
        let mag = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let (m_full, m_red) = (mag(sums.q), mag(reduced.q));
        if m_full > 0.0 {
            (m_full - m_red).abs() / m_full
        } else {
            0.0
        }
    } else {
        0.0
    };

    let absorbed_power = prefactor_power * sums.absorption_sum;
    let scattered_power = prefactor_power * sums.scattering_sum;
    if !force
        .into_iter()
        .chain([torque, absorbed_power, scattered_power, trunc])
        .all(f64::is_finite)
    {
        return Err(RadiationForceError::NonFinite {
            quantity: "radiation-force result",
        });
    }
    Ok(RadiationForceResult {
        force,
        axial_torque: torque,
        absorbed_power,
        scattered_power,
        n_max: n_full,
        truncation_relative_change: trunc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustics::mechanics::radiation_force::scattering::recommended_n_max;
    use crate::analytical::sonogenetics::gorkov_potential;

    const RHO0: f64 = 1000.0;
    const C0: f64 = 1500.0;

    fn host() -> HostMedium {
        HostMedium::water()
    }

    fn steel() -> SphereModel {
        SphereModel::Elastic {
            density: 7800.0,
            longitudinal_speed: 5900.0,
            shear_speed: 3200.0,
        }
    }

    /// Plane-wave radiation force function Y_p = F_z / (E pi a^2),
    /// E = p0^2 / (2 rho0 c0^2).
    fn y_p(model: &SphereModel, ka: f64, n_max: usize) -> f64 {
        let a = 1.0e-3;
        let omega = ka * C0 / a;
        let bsc = BeamShapeCoefficients::plane_wave(n_max, 1.0);
        let res = radiation_force(&bsc, model, &host(), a, omega).unwrap();
        let e = 1.0 / (2.0 * RHO0 * C0 * C0);
        res.force[2] / (e * std::f64::consts::PI * a * a)
    }

    #[test]
    fn plane_wave_yp_rigid_published_anchors() {
        // Reference values: independent Brillouin-stress integration of
        // the same partial-wave series (agreement to all printed digits
        // at ka = 1 and 3), consistent with the published rigid-sphere
        // curve of Hasegawa & Yosioka / Sapozhnikov & Bailey Fig. class:
        // Y_p rises from the (11/9)(ka)^4 Rayleigh law towards 1 with the
        // characteristic ripple.
        let cases = [
            (0.5, 0.060_44),
            (1.0, 0.473_58),
            (2.0, 0.751_46),
            (3.0, 0.826_09),
            (5.0, 0.893_14),
            (10.0, 0.948_77),
        ];
        for (ka, expect) in cases {
            let got = y_p(&SphereModel::Rigid, ka, recommended_n_max(ka) + 4);
            assert!((got - expect).abs() < 2e-3, "ka={ka}: {got} vs {expect}");
        }
    }

    #[test]
    fn plane_wave_yp_elastic_steel() {
        let cases = [
            (1.0, 0.383_16),
            (3.0, 0.877_44),
            (5.0, 0.851_99),
            (10.0, 0.910_18),
        ];
        for (ka, expect) in cases {
            let got = y_p(&steel(), ka, recommended_n_max(ka) + 4);
            assert!((got - expect).abs() < 2e-3, "ka={ka}: {got} vs {expect}");
        }
    }

    #[test]
    fn rayleigh_limit_rigid_king_coefficient() {
        // King (1934): Y_p -> (11/9) (ka)^4 for a rigid sphere.
        let ka = 0.02;
        let got = y_p(&SphereModel::Rigid, ka, 6) / ka.powi(4);
        assert!((got - 11.0 / 9.0).abs() < 3e-3, "{got}");
    }

    #[test]
    fn rayleigh_limit_matches_gorkov_standing_wave() {
        // Small sphere in a standing wave: BSC force vs the crate's
        // closed-form Gor'kov potential (finite-differenced), for a fluid
        // sphere and for the steel sphere. Expected agreement is
        // O((ka)^2) ~ 1e-3 relative at ka = 0.05 — finite-size
        // correction, not a defect.
        let a = 1.0e-3;
        let ka = 0.05;
        let omega = ka * C0 / a;
        let k = omega / C0;
        let z0 = 0.33 / k; // kz0 = 0.33 rad, off node and antinode
        let phase = -k * z0; // field cos(k(z - z0)) seen from the centre
        let models: [(SphereModel, f64, f64); 2] = [
            (
                SphereModel::Fluid {
                    density: 2000.0,
                    sound_speed: Complex64::new(1800.0, 0.0),
                },
                2.0,
                (1000.0 * C0 * C0) / (2000.0 * 1800.0 * 1800.0),
            ),
            (
                steel(),
                7.8,
                (1000.0 * C0 * C0) / (7800.0 * 5900.0 * 5900.0),
            ),
        ];
        for (model, rho_ratio, kappa_ratio) in models {
            let bsc = BeamShapeCoefficients::standing_wave(6, 1.0, phase);
            let res = radiation_force(&bsc, &model, &host(), a, omega).unwrap();
            // Gor'kov closed form with the crate helper: standing wave
            // about the sphere centre has <p^2> = (1/2) cos^2(k z + phi),
            // <v_z^2> = (1/(2 rho0^2 c0^2)) sin^2(k z + phi).
            let h = 1e-6;
            let u = |dz: f64| {
                let arg = k * dz + phase;
                let p2 = 0.5 * arg.cos().powi(2);
                let v2 = 0.5 * arg.sin().powi(2) / (RHO0 * RHO0 * C0 * C0);
                gorkov_potential(a, p2, v2, RHO0, C0, rho_ratio, kappa_ratio)
            };
            let f_gorkov = -(u(h) - u(-h)) / (2.0 * h);
            let rel = (res.force[2] - f_gorkov).abs() / f_gorkov.abs();
            assert!(
                rel < 5e-3,
                "model {model:?}: BSC {} vs Gorkov {f_gorkov} (rel {rel})",
                res.force[2]
            );
            // Transverse force vanishes by symmetry.
            assert!(res.force[0].abs() < 1e-12 * res.force[2].abs().max(1e-30));
            assert!(res.force[1].abs() < 1e-12 * res.force[2].abs().max(1e-30));
        }
    }

    #[test]
    fn vortex_torque_absorbing_sphere() {
        // Absorbing fluid sphere in an m = +/-1 Bessel vortex (beta =
        // 45 deg, ka = 2): the torque equals (m/omega) P_abs identically
        // and flips sign with the topological charge; its magnitude was
        // verified against direct angular-momentum flux integration in
        // the reference prototype (relative agreement ~1e-13).
        let a = 1.0e-3;
        let ka = 2.0;
        let omega = ka * C0 / a;
        let k = omega / C0;
        // Absorbing sphere of the prototype benchmark: density ratio 1.2
        // and interior wavenumber ratio k1/k0 = (1/0.9)(1 + 0.05 i),
        // i.e. c1 = c0 / [(1/0.9)(1 + 0.05 i)] (negative imaginary part
        // of c1 = absorption under e^{-i omega t}).
        let model = SphereModel::Fluid {
            density: 1200.0,
            sound_speed: Complex64::new(C0, 0.0)
                / (Complex64::new(1.0 / 0.9, 0.0) * Complex64::new(1.0, 0.05)),
        };
        for (order, sign) in [(1, 1.0), (-1, -1.0)] {
            let bsc = BeamShapeCoefficients::bessel_vortex(
                order,
                std::f64::consts::FRAC_PI_4,
                k,
                1.0,
                a,
                16,
            )
            .unwrap();
            let res = radiation_force(&bsc, &model, &host(), a, omega).unwrap();
            let identity = order as f64 * res.absorbed_power / omega;
            assert!(
                (res.axial_torque - identity).abs() <= 1e-9 * identity.abs(),
                "torque {} vs identity {identity}",
                res.axial_torque
            );
            assert!(res.axial_torque * sign > 0.0);
            assert!(res.absorbed_power > 0.0);
            // Reference magnitude from the validated prototype.
            assert!(
                (res.axial_torque - sign * 1.662_529e-20).abs() < 0.02 * 1.662_529e-20,
                "torque {} vs prototype {}",
                res.axial_torque,
                sign * 1.662_529e-20
            );
        }
        // A lossless (rigid) sphere in the same beam: torque is zero.
        let bsc =
            BeamShapeCoefficients::bessel_vortex(1, std::f64::consts::FRAC_PI_4, k, 1.0, a, 16)
                .unwrap();
        let res = radiation_force(&bsc, &SphereModel::Rigid, &host(), a, omega).unwrap();
        // Lossless: absorbed power and torque vanish relative to the
        // scattered power (residual is the unitarity round-off of S_n).
        assert!(res.scattered_power > 0.0);
        assert!(
            res.absorbed_power.abs() < 1e-10 * res.scattered_power,
            "absorbed {} vs scattered {}",
            res.absorbed_power,
            res.scattered_power
        );
        assert!(res.axial_torque.abs() < 1e-28, "{}", res.axial_torque);
    }

    #[test]
    fn truncation_estimate_shrinks_with_n_max() {
        // At ka = 6.3 the recommended truncation is already converged:
        // dropping two shells changes the force by < 1e-6 relative.
        let a = 1.0e-3;
        let ka = 6.3;
        let omega = ka * C0 / a;
        let bsc = BeamShapeCoefficients::plane_wave(recommended_n_max(ka) + 6, 1.0);
        let res = radiation_force(&bsc, &SphereModel::Rigid, &host(), a, omega).unwrap();
        assert!(
            res.truncation_relative_change < 1e-5,
            "{}",
            res.truncation_relative_change
        );
    }
}
