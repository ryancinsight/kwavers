//! Image reconstruction algorithm implementations.
//!
//! Virtual-detector snapshot extraction followed by approximate forward-arrival
//! UBP. This is not wave-equation time reversal. Ring detectors lack full
//! three-dimensional surface quadrature; use the solver surface API for that.

use eunomia::F64;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_solver::reconstruction::ubp::{
    reconstruct_points, Acquisition, ApproximateWeight, TraceLayout,
};
use leto::{Array2, Array3};

/// Compatibility entry point for the virtual ring back-projector.
/// Despite its historical name this is approximate UBP, not wave-equation TR.
///
/// # Errors
/// Invalid snapshot shapes, detector count, nonuniform time sampling, or invalid acquisition.
pub fn time_reversal_reconstruction(
    grid: &Grid,
    pressure_fields: &[Array3<f64>],
    time_points: &[f64],
    speed_of_sound: f64,
    n_detectors: usize,
) -> KwaversResult<Array3<f64>> {
    let (nx, ny, nz) = grid.dimensions();
    let n_time = time_points.len();
    if n_time < 3
        || pressure_fields.len() != n_time
        || n_detectors == 0
        || nx == 0
        || ny == 0
        || nz == 0
        || pressure_fields.iter().any(|f| f.shape() != [nx, ny, nz])
    {
        return Err(KwaversError::InvalidInput(
            "invalid UBP snapshots or detector count".to_owned(),
        ));
    }
    let dt = time_points[1] - time_points[0];
    if !dt.is_finite()
        || dt <= 0.0
        || time_points
            .windows(2)
            .any(|t| !t[1].is_finite() || ((t[1] - t[0]) - dt).abs() > 1e-8 * dt)
    {
        return Err(KwaversError::InvalidInput(
            "UBP requires uniformly increasing times".to_owned(),
        ));
    }
    let detectors = compute_detector_positions(grid, n_detectors);
    let positions = detectors
        .iter()
        .map(|&(x, y, z)| {
            [
                grid.origin[0] + x * grid.dx,
                grid.origin[1] + y * grid.dy,
                grid.origin[2] + z * grid.dz,
            ]
        })
        .collect::<Vec<_>>();
    let mut signals = Array2::zeros([n_detectors, n_time]);
    for (d, &(x, y, z)) in detectors.iter().enumerate() {
        for (t, field) in pressure_fields.iter().enumerate() {
            signals[[d, t]] = interpolate_detector_signal(grid, field, x, y, z);
        }
    }
    reconstruct_points(
        grid,
        signals.view(),
        TraceLayout::SensorTime,
        &positions,
        Acquisition::from_si(speed_of_sound, 1.0 / dt, time_points[0]),
        ApproximateWeight::Uniform,
    )
}

#[must_use]
pub fn interpolate_detector_signal(
    _grid: &Grid,
    field: &Array3<f64>,
    x_det: f64,
    y_det: f64,
    z_det: f64,
) -> f64 {
    let [nx, ny, nz] = field.shape();
    let x_clamp = x_det.clamp(0.0, F64::from_count(nx - 1).0);
    let y_clamp = y_det.clamp(0.0, F64::from_count(ny - 1).0);
    let z_clamp = z_det.clamp(0.0, F64::from_count(nz - 1).0);
    let x_floor = x_clamp.floor() as usize;
    let y_floor = y_clamp.floor() as usize;
    let z_floor = z_clamp.floor() as usize;
    let x_ceil = (x_floor + 1).min(nx - 1);
    let y_ceil = (y_floor + 1).min(ny - 1);
    let z_ceil = (z_floor + 1).min(nz - 1);
    let x_weight = x_clamp - F64::from_count(x_floor).0;
    let y_weight = y_clamp - F64::from_count(y_floor).0;
    let z_weight = z_clamp - F64::from_count(z_floor).0;
    let c000 = field[[x_floor, y_floor, z_floor]];
    let c001 = field[[x_floor, y_floor, z_ceil]];
    let c010 = field[[x_floor, y_ceil, z_floor]];
    let c011 = field[[x_floor, y_ceil, z_ceil]];
    let c100 = field[[x_ceil, y_floor, z_floor]];
    let c101 = field[[x_ceil, y_floor, z_ceil]];
    let c110 = field[[x_ceil, y_ceil, z_floor]];
    let c111 = field[[x_ceil, y_ceil, z_ceil]];
    (c111 * x_weight * y_weight).mul_add(
        z_weight,
        (c110 * x_weight * y_weight).mul_add(
            1.0 - z_weight,
            (c101 * x_weight * (1.0 - y_weight)).mul_add(
                z_weight,
                (c100 * x_weight * (1.0 - y_weight)).mul_add(
                    1.0 - z_weight,
                    (c011 * (1.0 - x_weight) * y_weight).mul_add(
                        z_weight,
                        (c010 * (1.0 - x_weight) * y_weight).mul_add(
                            1.0 - z_weight,
                            (c000 * (1.0 - x_weight) * (1.0 - y_weight)).mul_add(
                                1.0 - z_weight,
                                c001 * (1.0 - x_weight) * (1.0 - y_weight) * z_weight,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
}

pub fn compute_detector_positions(grid: &Grid, n_detectors: usize) -> Vec<(f64, f64, f64)> {
    let (nx, ny, nz) = grid.dimensions();
    let center_x = F64::from_count(nx.saturating_sub(1)).0 / 2.0;
    let center_y = F64::from_count(ny.saturating_sub(1)).0 / 2.0;
    let center_z = F64::from_count(nz.saturating_sub(1)).0 / 2.0;
    let radius = (F64::from_count(nx.min(ny).saturating_sub(1)).0 / 2.0) * 0.4;
    let mut positions = Vec::with_capacity(n_detectors);
    for i in 0..n_detectors {
        let angle = TWO_PI * F64::from_count(i).0 / F64::from_count(n_detectors).0;
        let x = center_x + radius * angle.cos();
        let y = center_y + radius * angle.sin();
        positions.push((x, y, center_z));
    }
    positions
}
