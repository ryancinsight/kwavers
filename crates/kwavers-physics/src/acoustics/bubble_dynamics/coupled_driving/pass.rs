use super::super::acoustic_pressure::InstantaneousPressure;
use super::super::adaptive_integration::AdaptiveBubbleModel;
use super::super::bubble_state::{BubbleParameters, BubbleState};
use super::{CoupledBubble, CoupledSolution};
use aequitas::systems::si::quantities::PressureRate;
use eunomia::{convert::IntegerTarget, FloatElement};
use kwavers_core::error::KwaversResult;
use std::f64::consts::PI;

/// Linear interpolation of a grid row at fractional index `x`.
fn interp_grid(row: &[f64], x: f64) -> f64 {
    if row.is_empty() {
        return 0.0;
    }
    let i0 = usize::from_truncated(x.floor().max(0.0));
    if i0 >= row.len() - 1 {
        return row[row.len() - 1];
    }
    let frac = x - f64::from_count(i0);
    row[i0] * (1.0 - frac) + row[i0 + 1] * frac
}

/// One bubble's KM acceleration at a trial state under the grid
/// drive, through the existing model (no KM duplication).
fn accel<M: AdaptiveBubbleModel>(
    model: &M,
    params: &BubbleParameters,
    radius: f64,
    velocity: f64,
    p_ac: f64,
    dp_dt: f64,
    t: f64,
) -> KwaversResult<f64> {
    let mut state = BubbleState::new(params);
    state.radius = radius;
    state.wall_velocity = velocity;
    model.calculate_acceleration(
        &mut state,
        InstantaneousPressure::from_pascals(p_ac),
        PressureRate::from_base(dp_dt),
        t,
    )
}

/// Integrate one Picard pass for the whole cloud under the given
/// per-bubble total-drive grids. RK4 in the Python reference's
/// stage arrangement.
pub(super) fn integrate_pass<M: AdaptiveBubbleModel>(
    models: &[M],
    bubbles: &[CoupledBubble],
    drive_p: &[Vec<f64>],
    drive_dp: &[f64],
    dt: f64,
) -> KwaversResult<CoupledSolution> {
    let nb = bubbles.len();
    let nsteps = drive_p[0].len() - 1;
    let mut radius = vec![vec![0.0; nsteps + 1]; nb];
    let mut velocity = vec![vec![0.0; nsteps + 1]; nb];
    let mut vddot = vec![vec![0.0; nsteps + 1]; nb];
    for (i, bubble) in bubbles.iter().enumerate() {
        let pressure_rate = &drive_dp[i * (nsteps + 1)..(i + 1) * (nsteps + 1)];
        let model = &models[i];
        let params = model.params();
        radius[i][0] = bubble.radius0_m;
        for k in 0..nsteps {
            let rk = radius[i][k];
            let vk = velocity[i][k];
            let drive = |x: f64| (interp_grid(&drive_p[i], x), interp_grid(pressure_rate, x));
            let k_f = f64::from_count(k);
            let (p, dp) = drive(k_f);
            let a1 = accel(model, params, rk, vk, p, dp, k_f * dt)?;
            let (p, dp) = drive(k_f + 0.5);
            let a2 = accel(
                model,
                params,
                rk + 0.5 * dt * vk,
                vk + 0.5 * dt * a1,
                p,
                dp,
                (k_f + 0.5) * dt,
            )?;
            let a3 = accel(
                model,
                params,
                rk + 0.5 * dt * (vk + 0.5 * dt * a1),
                vk + 0.5 * dt * a2,
                p,
                dp,
                (k_f + 0.5) * dt,
            )?;
            let next_k_f = f64::from_count(k + 1);
            let (p, dp) = drive(next_k_f);
            let a4 = accel(
                model,
                params,
                rk + dt * (vk + 0.5 * dt * a2),
                vk + dt * a3,
                p,
                dp,
                next_k_f * dt,
            )?;
            velocity[i][k + 1] = vk + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
            radius[i][k + 1] = rk + dt * vk + dt * dt / 6.0 * (a1 + a2 + a3);
        }
    }
    // Volume acceleration on the grid from the grid drive:
    // V̈ = 4π(2RV̇² + R²R̈).
    for (i, (model, pressure_rate)) in models
        .iter()
        .zip(drive_dp.chunks_exact(nsteps + 1))
        .enumerate()
    {
        let params = model.params();
        for (k, &pressure_rate) in pressure_rate.iter().enumerate() {
            let a = accel(
                model,
                params,
                radius[i][k],
                velocity[i][k],
                drive_p[i][k],
                pressure_rate,
                f64::from_count(k) * dt,
            )?;
            let r = radius[i][k];
            let v = velocity[i][k];
            vddot[i][k] = 4.0 * PI * (2.0 * r * v * v + r * r * a);
        }
    }
    Ok(CoupledSolution {
        radius,
        velocity,
        volume_accel: vddot,
        pass_band_power_change_db: Vec::new(),
    })
}
