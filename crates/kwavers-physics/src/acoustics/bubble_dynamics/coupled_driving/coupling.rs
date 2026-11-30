use eunomia::{convert::IntegerTarget, FloatElement};
use std::f64::consts::PI;

/// Pair geometry: coupling weights `W[i][j] = ρ/(4π d_ij)`
/// (diagonal 0) and retardation delays `d_ij / c` (s).
#[must_use]
pub fn pair_geometry(
    positions: &[[f64; 3]],
    density_kg_m3: f64,
    propagation_sound_speed_m_s: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = positions.len();
    let mut weights = vec![vec![0.0; n]; n];
    let mut delays = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 0.0 {
                weights[i][j] = density_kg_m3 / (4.0 * PI * d);
                delays[i][j] = d / propagation_sound_speed_m_s;
            }
        }
    }
    (weights, delays)
}

/// Linear interpolation of one history row at time `tq` (zero
/// outside the history), the Python reference's `interp_rows`.
fn interp_row(row: &[f64], dt: f64, tq: f64) -> f64 {
    if row.len() < 2 || tq < 0.0 {
        return 0.0;
    }
    let x = tq / dt;
    let i0 = x.floor();
    let i0_index = usize::from_truncated(i0);
    if i0 < 0.0 || i0_index >= row.len() - 1 {
        return 0.0;
    }
    let frac = x - f64::from_count(i0_index);
    row[i0_index] * (1.0 - frac) + row[i0_index + 1] * frac
}

/// Coupling field on the grid: `coup[i][k] = Σ_j W[i][j] ·
/// V̈_j(t_k − delay_ij)`.
#[must_use]
pub fn coupling_field(
    vddot_prev: &[Vec<f64>],
    weights: &[Vec<f64>],
    delays: &[Vec<f64>],
    dt: f64,
) -> Vec<Vec<f64>> {
    let n = weights.len();
    let nsteps = if n == 0 { 0 } else { vddot_prev[0].len() };
    let mut coup = vec![vec![0.0; nsteps]; n];
    for i in 0..n {
        for (k, slot) in coup[i].iter_mut().enumerate() {
            let t = f64::from_count(k) * dt;
            let mut sum = 0.0;
            for j in 0..n {
                if weights[i][j] != 0.0 {
                    sum += weights[i][j] * interp_row(&vddot_prev[j], dt, t - delays[i][j]);
                }
            }
            *slot = sum;
        }
    }
    coup
}

/// Centred-difference derivative of each row on the grid
/// (one-sided at the ends) — `np.gradient` semantics, as in the
/// Python reference.
pub(super) fn grid_gradient(rows: &[Vec<f64>], dt: f64) -> Vec<f64> {
    rows.iter()
        .flat_map(|row| {
            let n = row.len();
            let mut out = vec![0.0; n];
            if n < 2 {
                return out;
            }
            out[0] = (row[1] - row[0]) / dt;
            out[n - 1] = (row[n - 1] - row[n - 2]) / dt;
            for k in 1..n - 1 {
                out[k] = (row[k + 1] - row[k - 1]) / (2.0 * dt);
            }
            out
        })
        .collect()
}
