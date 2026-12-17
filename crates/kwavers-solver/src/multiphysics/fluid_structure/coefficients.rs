use super::interface::FsiInterface;
use kwavers_math::fft::Complex64;

/// Plane-wave reflection and transmission at a planar liquid–solid interface.
///
/// Amplitudes are "stress amplitudes": the reflected pressure over the incident
/// pressure, and ρ_s·c_n·|v_n| (density × wave speed × particle-velocity
/// amplitude) of each transmitted solid wave over the incident pressure. With
/// the obliquity impedances Z_f = ρ_f c_f / cos θ_i, Z_l = ρ_s c_l / cos θ_l and
/// Z_t = ρ_s c_t / cos θ_t, the normal energy-flux fraction carried by a
/// transmitted wave is `Z_f · Re(1/Z_n) · |t_n|²`, so that
/// `r_energy + t_energy_l + t_energy_t = 1` for lossless media.
#[derive(Debug, Clone, Copy)]
pub struct ReflectionTransmissionCoefficients {
    /// Pressure reflection coefficient (amplitude ratio) []
    pub r_pp: Complex64,
    /// Normal particle-velocity reflection coefficient (`−r_pp`) []
    pub r_vv: Complex64,
    /// Longitudinal (P) stress-amplitude transmission coefficient []
    pub t_pl: Complex64,
    /// Transverse (SV) stress-amplitude transmission coefficient [];
    /// sign follows Brekhovskikh & Godin (1990)
    pub t_pt: Complex64,
    /// Energy reflection coefficient |R|² []
    pub r_energy: f64,
    /// Energy transmission coefficient into the longitudinal wave []
    pub t_energy_l: f64,
    /// Energy transmission coefficient into the shear (SV) wave []
    pub t_energy_t: f64,
}

impl ReflectionTransmissionCoefficients {
    /// Calculate coefficients for normal incidence.
    ///
    /// The θ = 0 limit of [`Self::oblique_incidence`]:
    /// `R = (Z_s − Z_f)/(Z_s + Z_f)`, `T_l = 2Z_s/(Z_s + Z_f)`, no shear wave,
    /// with Z_f = ρ_f c_f and Z_s = ρ_s c_l.
    #[must_use]
    pub fn normal_incidence(interface: &FsiInterface) -> Self {
        Self::oblique_incidence(interface, 0.0)
    }

    /// Calculate coefficients for a plane wave incident from the liquid at
    /// angle `theta_i` ∈ [0, π/2) from the interface normal.
    ///
    /// Liquid–solid interface solution (Brekhovskikh, *Waves in Layered Media*,
    /// 2nd ed. 1980, liquid–solid boundary; Brekhovskikh & Godin, *Acoustics of
    /// Layered Media I*, 1990; Rose, *Ultrasonic Waves in Solid Media*, 1999,
    /// fluid–solid interface). With Snell's law sin θ_l = (c_l/c_f) sin θ_i,
    /// sin θ_t = (c_t/c_f) sin θ_i and
    ///
    /// ```text
    /// Z_tot = Z_l cos² 2θ_t + Z_t sin² 2θ_t
    /// R     = (Z_tot − Z_f) / (Z_tot + Z_f)
    /// T_l   =  2 Z_l cos 2θ_t / (Z_tot + Z_f)
    /// T_t   = −2 Z_t sin 2θ_t / (Z_tot + Z_f)
    /// ```
    ///
    /// Past a critical angle the corresponding cosine is `i·sqrt(sin² − 1)`
    /// (time factor e^{−iωt}, wave decaying into the solid), so that wave's
    /// impedance is imaginary, it carries no normal energy flux, and R becomes
    /// complex. Past both critical angles |R| = 1.
    #[must_use]
    pub fn oblique_incidence(interface: &FsiInterface, theta_i: f64) -> Self {
        let c_f = interface.fluid_sound_speed;
        let rho_s = interface.solid_density;
        let (sin_i, cos_i) = theta_i.sin_cos();

        let sin_t = interface.solid_c_t / c_f * sin_i;
        let cos_l = refracted_cosine(interface.solid_c_l / c_f * sin_i);
        let cos_t = refracted_cosine(sin_t);

        let z_f = interface.fluid_density * c_f / cos_i;
        let z_l = Complex64::new(rho_s * interface.solid_c_l, 0.0) / cos_l;
        let z_t = Complex64::new(rho_s * interface.solid_c_t, 0.0) / cos_t;

        // cos 2θ_t = 1 − 2 sin²θ_t (real); sin 2θ_t = 2 sin θ_t cos θ_t.
        let cos_2t = 2.0f64.mul_add(-(sin_t * sin_t), 1.0);
        let sin_2t = cos_t * (2.0 * sin_t);

        let z_tot = z_l * (cos_2t * cos_2t) + z_t * sin_2t * sin_2t;
        let denom = z_tot + z_f;
        let r = (z_tot - z_f) / denom;
        let t_l = z_l * (2.0 * cos_2t) / denom;
        let t_t = -(z_t * sin_2t * 2.0) / denom;

        Self {
            r_pp: r,
            r_vv: -r,
            t_pl: t_l,
            t_pt: t_t,
            r_energy: r.norm_sqr(),
            t_energy_l: z_f * (1.0 / z_l).re * t_l.norm_sqr(),
            t_energy_t: z_f * (1.0 / z_t).re * t_t.norm_sqr(),
        }
    }

    /// Verify energy conservation: |R|² + T_l + T_t = 1.
    ///
    /// # Errors
    /// Returns a message with the energy sum if it deviates from 1 by more
    /// than 1e-10.
    pub fn verify_energy_conservation(&self) -> Result<(), String> {
        let total = self.r_energy + self.t_energy_l + self.t_energy_t;
        let tolerance = 1e-10;

        if (total - 1.0).abs() > tolerance {
            Err(format!(
                "Energy conservation violated: R + T_l + T_t = {}, deviation = {}",
                total,
                (total - 1.0).abs()
            ))
        } else {
            Ok(())
        }
    }
}

/// Cosine of a refracted angle from its sine: `sqrt(1 − s²)` below the
/// critical angle, `i·sqrt(s² − 1)` past it (evanescent into the solid for the
/// e^{−iωt} time factor).
fn refracted_cosine(sin_theta: f64) -> Complex64 {
    let one_minus = sin_theta.mul_add(-sin_theta, 1.0);
    if one_minus >= 0.0 {
        Complex64::new(one_minus.sqrt(), 0.0)
    } else {
        Complex64::new(0.0, (-one_minus).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::super::interface::FsiInterfaceSpec;
    use super::*;
    use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;

    fn interface_spec(
        solid_density: f64,
        solid_c_l: f64,
        solid_c_t: f64,
        normal: [f64; 3],
    ) -> FsiInterfaceSpec {
        FsiInterfaceSpec {
            fluid_density: DENSITY_WATER_NOMINAL,
            fluid_sound_speed: kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM,
            solid_density,
            solid_c_l,
            solid_c_t,
            normal,
            grid_shape: (64, 64, 64),
        }
    }

    /// Test reflection coefficient for normal incidence
    ///
    /// **Validation**: Water-Steel interface should have R ≈ 0.935
    /// reflecting almost all acoustic energy.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_normal_reflection_water_steel() {
        let interface =
            FsiInterface::new(interface_spec(7850.0, 5960.0, 3240.0, [1.0, 0.0, 0.0])).unwrap();

        let coeffs = ReflectionTransmissionCoefficients::normal_incidence(&interface);

        // Expected R ≈ 0.935 for water-steel
        let expected_r = 0.935;
        assert!(
            (coeffs.r_pp.re - expected_r).abs() < 0.01,
            "Reflection coefficient mismatch: got {}, expected ~{}",
            coeffs.r_pp.re,
            expected_r
        );
    }

    /// Test energy conservation
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_energy_conservation() {
        let interface =
            FsiInterface::new(interface_spec(2700.0, 6320.0, 3080.0, [0.0, 1.0, 0.0])).unwrap();

        let coeffs = ReflectionTransmissionCoefficients::normal_incidence(&interface);
        assert!(coeffs.verify_energy_conservation().is_ok());
    }

    /// Test oblique incidence at various angles, including between and past
    /// the two critical angles of water–steel (14.6°, 27.6°).
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_oblique_reflection_angles() {
        let interface =
            FsiInterface::new(interface_spec(7850.0, 5960.0, 3240.0, [1.0, 0.0, 0.0])).unwrap();

        for angle_deg in [0.0, 15.0, 30.0, 45.0] {
            let theta = angle_deg * std::f64::consts::PI / 180.0;
            let coeffs = ReflectionTransmissionCoefficients::oblique_incidence(&interface, theta);

            // Energy should be conserved at all angles
            assert!(
                coeffs.verify_energy_conservation().is_ok(),
                "Energy conservation violated at {} degrees",
                angle_deg
            );
        }
        // Past both critical angles all energy is reflected.
        let past = ReflectionTransmissionCoefficients::oblique_incidence(&interface, 0.6);
        assert!((past.r_pp.norm() - 1.0).abs() < 1e-12);
    }

    /// Independent reference: solve the three liquid–solid boundary conditions
    /// (continuity of normal velocity, σ_zz = −p, σ_xz = 0) for R and the
    /// solid displacement potentials φ = A e^{i(k_x x + k_zl z)},
    /// ψ = B e^{i(k_x x + k_zt z)} with u = ∇φ + ∇×(ψ ŷ) (Achenbach, *Wave
    /// Propagation in Elastic Solids*, 1973, Ch. 5), and
    /// return (R, ρ_s c_l ω k_l A, ρ_s c_t ω k_t B) for unit incident pressure.
    fn boundary_condition_solve(
        interface: &FsiInterface,
        theta_i: f64,
    ) -> (Complex64, Complex64, Complex64) {
        let w = 1.0;
        let (rho1, c1) = (interface.fluid_density, interface.fluid_sound_speed);
        let (rho2, cl, ct) = (
            interface.solid_density,
            interface.solid_c_l,
            interface.solid_c_t,
        );
        let (kl, kt) = (w / cl, w / ct);
        let kx = w / c1 * theta_i.sin();
        let kz1 = Complex64::new(w / c1 * theta_i.cos(), 0.0);
        let decaying = |k: f64| {
            let d = k * k - kx * kx;
            if d >= 0.0 {
                Complex64::new(d.sqrt(), 0.0)
            } else {
                Complex64::new(0.0, (-d).sqrt())
            }
        };
        let (kzl, kzt) = (decaying(kl), decaying(kt));
        let mu = rho2 * ct * ct;
        let lam = rho2 * cl * cl - 2.0 * mu;
        let c = |x: f64| Complex64::new(x, 0.0);
        let mut m = [
            [kz1 / (w * rho1), kzl * w, c(w * kx)],
            [
                c(1.0),
                c(-lam * kl * kl) - kzl * kzl * (2.0 * mu),
                kzt * (-2.0 * mu * kx),
            ],
            [c(0.0), kzl * (-2.0 * kx), kzt * kzt - c(kx * kx)],
        ];
        let mut b = [kz1 / (w * rho1), c(-1.0), c(0.0)];
        // Gaussian elimination with partial pivoting (3×3).
        for col in 0..3 {
            let piv = (col..3)
                .max_by(|&a, &bb| m[a][col].norm().total_cmp(&m[bb][col].norm()))
                .unwrap();
            m.swap(col, piv);
            b.swap(col, piv);
            for row in col + 1..3 {
                let f = m[row][col] / m[col][col];
                for k in col..3 {
                    let v = m[col][k];
                    m[row][k] -= f * v;
                }
                let v = b[col];
                b[row] -= f * v;
            }
        }
        let mut x = [c(0.0); 3];
        for row in (0..3).rev() {
            let mut acc = b[row];
            for k in row + 1..3 {
                acc -= m[row][k] * x[k];
            }
            x[row] = acc / m[row][row];
        }
        (
            x[0],
            x[1] * (rho2 * cl * w * kl),
            x[2] * (rho2 * ct * w * kt),
        )
    }

    /// Kwavers #1399: the closed form must equal the boundary-condition
    /// solution and conserve energy (|R|² + T_l + T_t = 1) at every angle.
    /// Material from the issue: water on a solid with ρ = 2000 kg/m³,
    /// c_l = 3000 m/s, c_t = 1500 m/s, where the old code gave R = 0.7647 and
    /// an energy sum of 0.9845 at 25° (Brekhovskikh: R = 0.5981).
    /// # Panics
    /// - Panics if the closed form departs from the reference solve.
    ///
    #[test]
    fn test_oblique_matches_boundary_condition_solve() {
        for (rho_s, cl, ct) in [(2000.0, 3000.0, 1500.0), (7850.0, 5960.0, 3240.0)] {
            let mut spec = interface_spec(rho_s, cl, ct, [0.0, 0.0, 1.0]);
            spec.fluid_density = 1000.0;
            spec.fluid_sound_speed = 1500.0;
            let interface = FsiInterface::new(spec).unwrap();
            for deg in [0.0, 10.0, 20.0, 25.0, 40.0, 70.0] {
                let theta = deg * std::f64::consts::PI / 180.0;
                let co = ReflectionTransmissionCoefficients::oblique_incidence(&interface, theta);
                let (r, s_l, s_t) = boundary_condition_solve(&interface, theta);
                assert!(
                    (co.r_pp - r).norm() < 1e-9,
                    "R at {deg}°: {:?} vs {:?}",
                    co.r_pp,
                    r
                );
                assert!((co.t_pl - s_l).norm() < 1e-9, "T_l at {deg}°");
                // The shear potential sign of Achenbach is opposite to Brekhovskikh's.
                assert!((co.t_pt + s_t).norm() < 1e-9, "T_t at {deg}°");
                assert!(co.verify_energy_conservation().is_ok(), "energy at {deg}°");
            }
            let at25 = ReflectionTransmissionCoefficients::oblique_incidence(
                &interface,
                25.0f64.to_radians(),
            );
            if cl == 3000.0 {
                assert!(
                    (at25.r_pp.re - 0.5981).abs() < 1e-4,
                    "R(25°) = {:?}",
                    at25.r_pp
                );
                assert!(
                    at25.t_energy_t > 0.1,
                    "shear carries energy below 1st critical angle"
                );
            }
        }
    }

    /// The energy check must count shear transmission: a split with no
    /// longitudinal energy but R² + T_t = 1 conserves energy.
    /// # Panics
    /// - Panics if the shear fraction is ignored.
    ///
    #[test]
    fn test_energy_check_counts_shear() {
        let split = ReflectionTransmissionCoefficients {
            r_pp: Complex64::new(0.6, 0.0),
            r_vv: Complex64::new(-0.6, 0.0),
            t_pl: Complex64::new(0.0, 0.0),
            t_pt: Complex64::new(1.0, 0.0),
            r_energy: 0.36,
            t_energy_l: 0.0,
            t_energy_t: 0.64,
        };
        assert!(split.verify_energy_conservation().is_ok());
    }
}
