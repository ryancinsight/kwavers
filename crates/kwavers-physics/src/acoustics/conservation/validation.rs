//! Aggregated conservation validation.

use super::{
    entropy_production_rate, validate_energy_conservation, AcousticConservationMetrics,
    AcousticStateRefs, ConservationParams, PreviousFields,
};
use kwavers_grid::Grid;

/// Run all conservation checks and return consolidated metrics.
#[must_use]
pub fn validate_conservation(
    state: AcousticStateRefs<'_>,
    prev: PreviousFields<'_>,
    params: ConservationParams,
    grid: &Grid,
) -> AcousticConservationMetrics {
    let energy_error = validate_energy_conservation(
        state.pressure,
        state.velocity_x,
        state.velocity_y,
        state.velocity_z,
        state.density,
        state.sound_speed,
        params.initial_energy,
        grid,
    );
    let mass_error = if let Some(p_prev) = prev.pressure {
        super::mass::validate_linear_mass_conservation(
            state.pressure,
            p_prev,
            state.sound_speed,
            state.density,
            state.velocity_x,
            state.velocity_y,
            state.velocity_z,
            params.dt,
            grid,
        )
    } else if let Some(rho_prev) = prev.density {
        super::mass::validate_normalized_mass_conservation(
            state.density,
            rho_prev,
            state.velocity_x,
            state.velocity_y,
            state.velocity_z,
            params.dt,
            grid,
        )
    } else {
        0.0
    };
    let momentum_error = if let Some(v_prev) = prev.velocity {
        super::momentum::validate_normalized_momentum_conservation(
            state.velocity_x,
            state.velocity_y,
            state.velocity_z,
            v_prev.x,
            v_prev.y,
            v_prev.z,
            state.pressure,
            state.density,
            params.dt,
            grid,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let ds_dt = entropy_production_rate(
        state.pressure,
        state.velocity_x,
        state.velocity_y,
        state.velocity_z,
        state.density,
        state.sound_speed,
        state.absorption,
        params.temperature,
        grid,
    );
    let is_conserved = energy_error < params.tolerance
        && mass_error < params.tolerance
        && momentum_error.0 < params.tolerance
        && momentum_error.1 < params.tolerance
        && momentum_error.2 < params.tolerance
        && ds_dt >= 0.0;

    AcousticConservationMetrics {
        energy_error,
        mass_error,
        momentum_error,
        entropy_production_rate: ds_dt,
        is_conserved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
    use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_K;
    use kwavers_grid::Grid;
    use leto::Array3;

    fn small_grid() -> Grid {
        Grid::new(6, 6, 6, 1e-3, 1e-3, 1e-3).unwrap()
    }

    fn uniform(s: (usize, usize, usize), val: f64) -> Array3<f64> {
        Array3::from_elem(s, val)
    }

    /// All `None` previous-step fields → mass_error = 0.0, momentum_error = (0,0,0).
    ///
    /// The aggregator short-circuits to 0 when optional history is absent,
    /// supporting first-timestep invocation without prior state.
    #[test]
    fn validate_conservation_none_previous_gives_zero_mass_and_momentum() {
        let grid = small_grid();
        let s = (grid.nx, grid.ny, grid.nz);
        let p = uniform(s, 1000.0);
        let v = uniform(s, 0.0);
        let rho = uniform(s, DENSITY_WATER_NOMINAL);
        let c = uniform(s, SOUND_SPEED_WATER_SIM);
        let alpha = uniform(s, 0.0);
        let dv = grid.dx * grid.dy * grid.dz;
        let n = (s.0 * s.1 * s.2) as f64;
        let init = 1000.0_f64.powi(2)
            / (2.0 * DENSITY_WATER_NOMINAL * SOUND_SPEED_WATER_SIM.powi(2))
            * dv
            * n;

        let state = AcousticStateRefs {
            pressure: &p,
            velocity_x: &v,
            velocity_y: &v,
            velocity_z: &v,
            density: &rho,
            sound_speed: &c,
            absorption: &alpha,
        };
        let prev = PreviousFields {
            pressure: None,
            velocity: None,
            density: None,
        };
        let params = ConservationParams {
            initial_energy: init,
            dt: 1e-6,
            temperature: BODY_TEMPERATURE_K,
            tolerance: 1e-4,
        };
        let m = validate_conservation(state, prev, params, &grid);

        assert_eq!(
            m.mass_error, 0.0,
            "None density_previous → mass_error must be 0"
        );
        assert_eq!(
            m.momentum_error,
            (0.0, 0.0, 0.0),
            "None velocity_previous → momentum_error must be (0,0,0)"
        );
    }

    /// Lossless field with matching initial energy → is_conserved = true.
    ///
    /// energy_error→0, mass_error=0, momentum_error=(0,0,0), ds_dt=0 ≥ 0 → is_conserved.
    #[test]
    fn validate_conservation_conserved_for_lossless_matched_energy() {
        let grid = small_grid();
        let s = (grid.nx, grid.ny, grid.nz);
        let p0 = 500.0_f64;
        let rho0 = DENSITY_WATER_NOMINAL;
        let c0 = SOUND_SPEED_WATER_SIM;
        let p = uniform(s, p0);
        let v = uniform(s, 0.0);
        let rho = uniform(s, rho0);
        let c = uniform(s, c0);
        let alpha = uniform(s, 0.0);
        let dv = grid.dx * grid.dy * grid.dz;
        let n = (s.0 * s.1 * s.2) as f64;
        let init = p0.powi(2) / (2.0 * rho0 * c0.powi(2)) * dv * n;

        let state = AcousticStateRefs {
            pressure: &p,
            velocity_x: &v,
            velocity_y: &v,
            velocity_z: &v,
            density: &rho,
            sound_speed: &c,
            absorption: &alpha,
        };
        let prev = PreviousFields {
            pressure: None,
            velocity: None,
            density: None,
        };
        let params = ConservationParams {
            initial_energy: init,
            dt: 1e-6,
            temperature: BODY_TEMPERATURE_K,
            tolerance: 1e-4,
        };
        let m = validate_conservation(state, prev, params, &grid);

        assert!(
            m.energy_error < 1e-10,
            "energy_error={:.3e}",
            m.energy_error
        );
        assert!(
            m.entropy_production_rate >= 0.0,
            "entropy_production_rate must be nonneg"
        );
        assert!(
            m.is_conserved,
            "lossless matched field must satisfy is_conserved"
        );
    }

    /// Exact plane wave (p = P sin(kx - ωt), v = p/(ρc)) from #1395:
    /// mass and momentum residuals must be dimensionless discretization errors
    /// (~O(0.05) at 20 ppw, CFL 0.3), not dimensional 2e8 Pa/m.
    #[test]
    fn validate_conservation_exact_plane_wave_uses_dimensionless_residuals() {
        let p_amp = 1.0e6_f64;
        let f = 1.0e6_f64;
        let rho0 = 1000.0_f64;
        let c0 = 1500.0_f64;
        let wavelength = c0 / f;
        let dx = wavelength / 20.0;
        let dt = 0.3 * dx / c0;
        let omega = 2.0 * std::f64::consts::PI * f;
        let k = omega / c0;

        let nx = 40;
        let ny = 4;
        let nz = 4;
        let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();
        let s = (nx, ny, nz);

        let mut p = Array3::<f64>::zeros(s);
        let mut p_prev = Array3::<f64>::zeros(s);
        let mut vx = Array3::<f64>::zeros(s);
        let mut vx_prev = Array3::<f64>::zeros(s);
        for i in 0..nx {
            let x = i as f64 * dx;
            let p_now = p_amp * (k * x - omega * dt).sin();
            let p_old = p_amp * (k * x).sin();
            for j in 0..ny {
                for kk in 0..nz {
                    p[[i, j, kk]] = p_now;
                    p_prev[[i, j, kk]] = p_old;
                    vx[[i, j, kk]] = p_now / (rho0 * c0);
                    vx_prev[[i, j, kk]] = p_old / (rho0 * c0);
                }
            }
        }
        let zero = uniform(s, 0.0);
        let rho = uniform(s, rho0);
        let c = uniform(s, c0);
        let alpha = uniform(s, 0.0);

        let dv = dx * dx * dx;
        let mut init_e = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                for kk in 0..nz {
                    let pv = p[[i, j, kk]];
                    let vv = vx[[i, j, kk]];
                    init_e += (pv * pv / (2.0 * rho0 * c0 * c0) + 0.5 * rho0 * vv * vv) * dv;
                }
            }
        }

        let state = AcousticStateRefs {
            pressure: &p,
            velocity_x: &vx,
            velocity_y: &zero,
            velocity_z: &zero,
            density: &rho,
            sound_speed: &c,
            absorption: &alpha,
        };
        let prev = PreviousFields {
            pressure: Some(&p_prev),
            velocity: Some(super::super::VelocityFieldRefs {
                x: &vx_prev,
                y: &zero,
                z: &zero,
            }),
            density: None,
        };
        let params = ConservationParams {
            initial_energy: init_e,
            dt,
            temperature: BODY_TEMPERATURE_K,
            tolerance: 0.1,
        };

        let m = validate_conservation(state, prev, params, &grid);
        assert!(
            m.mass_error < 0.1,
            "mass residual must be dimensionless O(0.05), got {:.3e}",
            m.mass_error
        );
        assert!(
            m.momentum_error.0 < 0.1,
            "momentum residual must be dimensionless O(0.05), got {:.3e}",
            m.momentum_error.0
        );
        assert_eq!(m.momentum_error.1, 0.0);
        assert_eq!(m.momentum_error.2, 0.0);
        assert!(
            m.is_conserved,
            "exact plane wave at 20 ppw must satisfy tolerance=0.1: {m:?}"
        );
    }
}
