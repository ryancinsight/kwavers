//! Shared frequency-domain input and single-sample output contracts.
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_receiver::recorder::pressure_statistics::SampledStatistics;
use leto::{Array1, Array2};

#[cfg(test)]
mod tests;

fn validate(grid: &Grid, field: &str, shape: [usize; 3]) -> KwaversResult<()> {
    let expected = [grid.nx, grid.ny, grid.nz];
    if shape != expected {
        return Err(KwaversError::InvalidInput(format!(
            "{field} shape {shape:?} must match grid {expected:?}"
        )));
    }
    Ok(())
}

pub(super) fn validate_load(req: &SimulationRunRequest<'_>) -> KwaversResult<()> {
    if let Some(p0) = &req.grid_source.p0 {
        validate(req.grid, "p0", p0.shape())?;
    }
    Ok(())
}

/// Borrow the logical mask order even when the storage is strided.
pub(super) fn sensors<'a>(
    req: &'a SimulationRunRequest<'_>,
) -> KwaversResult<impl Iterator<Item = [usize; 3]> + 'a> {
    if let Some(mask) = &req.sensor_mask {
        validate(req.grid, "sensor_mask", mask.shape())?;
    }
    Ok(req
        .sensor_mask
        .iter()
        .flat_map(|mask| mask.indexed_iter())
        .filter_map(|(index, &active)| active.then_some(index)))
}

/// Structured tetrahedral mesh vertices are x-fastest, independent of mask strides.
pub(super) fn vertex(grid: &Grid, [i, j, k]: [usize; 3]) -> usize {
    i + grid.nx * (j + grid.ny * k)
}

/// A frequency solve has one nonnegative magnitude per sensor, with no
/// initial time sample. Thus min = max = final = sqrt(magnitude²) = magnitude.
pub(super) fn record(values: Vec<f64>) -> SimulationRunResult {
    let n = values.len();
    let stats = (n != 0).then(|| {
        let sample = Array1::from_vec(n, values.clone()).expect("one magnitude per sensor");
        SampledStatistics {
            p_max: sample.clone(),
            p_min: sample.clone(),
            p_rms: sample.clone(),
            p_final: sample,
        }
    });
    let sensor_data =
        Array2::from_shape_vec([n, 1], values).expect("one column of sensor magnitudes");
    SimulationRunResult {
        sensor_data,
        stats,
        ux_data: None,
        uy_data: None,
        uz_data: None,
        ix_data: None,
        iy_data: None,
        iz_data: None,
        i_avg_x: None,
        i_avg_y: None,
        i_avg_z: None,
        velocity_stats: None,
        full_grid_stats: None,
        thermal_temperature: None,
        thermal_dose: None,
    }
}
