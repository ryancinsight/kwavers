use aequitas::systems::si::units::Meter;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid as KwaversGrid;

use super::super::super::Simulation;
use crate::sensor_py::Sensor;
use crate::transducer_array_py::TransducerArray2D;

impl Simulation {
    /// Build a 3D sensor mask from sensor or transducer array settings.
    ///
    /// # Errors
    ///
    /// Returns [`KwaversError::Validation`] when a point sensor position is
    /// non-finite or maps outside the grid bounds `[0, n-1]` after subtracting
    /// `grid.origin`.
    pub(crate) fn create_sensor_mask(
        grid: &KwaversGrid,
        sensor: Option<&Sensor>,
        transducer: Option<&TransducerArray2D>,
    ) -> KwaversResult<leto::Array3<bool>> {
        let nx = grid.nx;
        let ny = grid.ny;
        let nz = grid.nz;

        if let Some(trans) = transducer {
            let mut mask = leto::Array3::<bool>::from_elem((nx, ny, nz), false);
            let width_pts =
                (trans.inner.element_width().in_unit::<Meter>() / grid.dx).round() as isize;
            let length_pts =
                (trans.inner.element_length().in_unit::<Meter>() / grid.dz).round() as isize;

            for pos in trans.inner.element_positions() {
                let [x, y, z] = pos.map(|coordinate| coordinate.in_unit::<Meter>());
                let cx = ((x - grid.origin[0]) / grid.dx).round() as isize;
                let cy = ((y - grid.origin[1]) / grid.dy).round() as isize;
                let cz = ((z - grid.origin[2]) / grid.dz).round() as isize;

                let ix_start = cx - (width_pts / 2);
                let ix_end = ix_start + width_pts - 1;
                let iz_start = cz - (length_pts / 2);
                let iz_end = iz_start + length_pts - 1;

                for i in ix_start..=ix_end {
                    for k in iz_start..=iz_end {
                        if i >= 0
                            && i < nx as isize
                            && cy >= 0
                            && cy < ny as isize
                            && k >= 0
                            && k < nz as isize
                        {
                            mask[[i as usize, cy as usize, k as usize]] = true;
                        }
                    }
                }
            }
            return Ok(mask);
        }

        let sensor =
            sensor.expect("Simulation must have either a Sensor or TransducerArray2D sensor");

        if let Some(ref mask) = sensor.mask {
            return Ok(mask.clone());
        }

        let mut mask = leto::Array3::<bool>::from_elem((nx, ny, nz), false);

        if sensor.sensor_type == "grid" {
            mask.fill(true);
            return Ok(mask);
        }

        let (lx, ly, lz) = grid.physical_size();
        let pos = sensor.position.unwrap_or([
            grid.origin[0] + lx * 0.5,
            grid.origin[1] + ly * 0.5,
            grid.origin[2] + lz * 0.5,
        ]);

        if !pos.iter().all(|c| c.is_finite()) {
            return Err(KwaversError::Validation(ValidationError::FieldValidation {
                field: "sensor.position".to_string(),
                value: format!("{pos:?}"),
                constraint: "sensor position coordinates must be finite".to_string(),
            }));
        }

        let ix = ((pos[0] - grid.origin[0]) / grid.dx).round() as isize;
        let iy = ((pos[1] - grid.origin[1]) / grid.dy).round() as isize;
        let iz = ((pos[2] - grid.origin[2]) / grid.dz).round() as isize;

        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
        {
            return Err(KwaversError::Validation(ValidationError::FieldValidation {
                field: "sensor.position".to_string(),
                value: format!("{pos:?}"),
                constraint: format!(
                    "must map to a grid node inside [0..{nx}, 0..{ny}, 0..{nz}]"
                ),
            }));
        }

        mask[[ix as usize, iy as usize, iz as usize]] = true;
        Ok(mask)
    }

    /// Build an ordered list of sensor grid indices for a transducer, element by element.
    pub(crate) fn create_transducer_ordered_indices(
        grid: &KwaversGrid,
        trans: &kwavers_transducer::array_2d::TransducerArray2D,
    ) -> Vec<(usize, usize, usize)> {
        let nx = grid.nx;
        let ny = grid.ny;
        let nz = grid.nz;
        let width_pts = (trans.element_width().in_unit::<Meter>() / grid.dx).round() as isize;
        let length_pts = (trans.element_length().in_unit::<Meter>() / grid.dz).round() as isize;

        let mut indices = Vec::new();
        for pos in trans.element_positions() {
            let [x, y, z] = pos.map(|coordinate| coordinate.in_unit::<Meter>());
            let cx = ((x - grid.origin[0]) / grid.dx).round() as isize;
            let cy = ((y - grid.origin[1]) / grid.dy).round() as isize;
            let cz = ((z - grid.origin[2]) / grid.dz).round() as isize;

            let ix_start = cx - (width_pts / 2);
            let iz_start = cz - (length_pts / 2);

            for ii in 0..width_pts {
                for kk in 0..length_pts {
                    let i = ix_start + ii;
                    let k = iz_start + kk;
                    if i >= 0
                        && i < nx as isize
                        && cy >= 0
                        && cy < ny as isize
                        && k >= 0
                        && k < nz as isize
                    {
                        indices.push((i as usize, cy as usize, k as usize));
                    }
                }
            }
        }
        indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point_sensor(pos: [f64; 3]) -> Sensor {
        Sensor {
            sensor_type: "point".to_string(),
            position: Some(pos),
            mask: None,
            record_modes: Vec::new(),
            record_start_index: 0,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        }
    }

    #[test]
    fn create_sensor_mask_rejects_out_of_domain_and_non_finite_positions() {
        let grid = KwaversGrid::new(64, 16, 16, 1e-4, 1e-4, 1e-4).expect("grid");
        for bad in [
            [30.0, 8e-4, 8e-4],
            [-1e-3, 8e-4, 8e-4],
            [6.45e-3, 8e-4, 8e-4],
            [f64::NAN, 8e-4, 8e-4],
        ] {
            let err = Simulation::create_sensor_mask(&grid, Some(&point_sensor(bad)), None)
                .expect_err("out-of-domain position must error");
            assert!(
                matches!(err, KwaversError::Validation(_)),
                "expected Validation error for {bad:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn create_sensor_mask_honors_grid_origin() {
        let mut grid = KwaversGrid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).expect("grid");
        grid.origin = [0.01, 0.02, 0.03];
        let sensor = point_sensor([0.012, 0.023, 0.034]);
        let mask =
            Simulation::create_sensor_mask(&grid, Some(&sensor), None).expect("valid position");
        assert!(mask[[2, 3, 4]]);
        assert_eq!(mask.iter().filter(|&&v| v).count(), 1);
    }
}
