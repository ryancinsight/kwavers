//! `impl Source for TransducerArray2D`.

use super::array::TransducerArray2D;
use aequitas::systems::si::units::{Meter, Second};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::{Source, TemporalChannel};
use leto::Array3;

impl TransducerArray2D {
    fn for_each_rasterized_cell(&self, grid: &Grid, visit: &mut dyn FnMut(usize, [usize; 3])) {
        for (i, element) in self.elements.iter().enumerate() {
            if !element.is_active || !self.active_elements[i] {
                continue;
            }

            let [x, y, z] = element
                .position
                .map(|coordinate| coordinate.in_unit::<Meter>());
            let half_width = self.config.element_width.in_unit::<Meter>() / 2.0;
            let half_length = self.config.element_length.in_unit::<Meter>() / 2.0;

            let ix_start = (((x - half_width) - grid.origin[0]) / grid.dx).ceil() as isize;
            let ix_end = (((x + half_width) - grid.origin[0]) / grid.dx).floor() as isize;

            let iy = ((y - grid.origin[1]) / grid.dy).round() as isize;

            let iz_start = (((z - half_length) - grid.origin[2]) / grid.dz).ceil() as isize;
            let iz_end = (((z + half_length) - grid.origin[2]) / grid.dz).floor() as isize;

            for ix in ix_start.max(0)..=ix_end.min(grid.nx as isize - 1) {
                for iz in iz_start.max(0)..=iz_end.min(grid.nz as isize - 1) {
                    if ix >= 0
                        && ix < grid.nx as isize
                        && iy >= 0
                        && iy < grid.ny as isize
                        && iz >= 0
                        && iz < grid.nz as isize
                    {
                        visit(i, [ix as usize, iy as usize, iz as usize]);
                    }
                }
            }
        }
    }
}

impl Source for TransducerArray2D {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        let grid_ptr: *const Grid = grid;
        let grid_id = grid_ptr as u64;
        if let Some(ref cached_mask) = self.cached_mask {
            if self.cached_grid_id == Some(grid_id) {
                mask.assign(cached_mask);
                return;
            }
        }

        mask.fill(0.0);
        self.add_mask_into(grid, mask);
    }

    fn add_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        let grid_ptr: *const Grid = grid;
        let grid_id = grid_ptr as u64;
        if let Some(ref cached_mask) = self.cached_mask {
            if self.cached_grid_id == Some(grid_id) {
                for (dst, &src) in mask.iter_mut().zip(cached_mask.iter()) {
                    *dst += src;
                }
                return;
            }
        }

        self.for_each_rasterized_cell(grid, &mut |element, cell| {
            mask[cell] += self.elements[element].transmit_weight;
        });
    }

    fn temporal_channels(&self, grid: &Grid) -> KwaversResult<Option<Vec<TemporalChannel>>> {
        let mut channels: Vec<_> = self
            .elements
            .iter()
            .map(|element| TemporalChannel {
                delay: element.time_delay,
                weight: element.transmit_weight,
                cells: Vec::new(),
            })
            .collect();
        self.for_each_rasterized_cell(grid, &mut |element, cell| {
            channels[element].cells.push(cell);
        });
        channels.retain(|channel| !channel.cells.is_empty() && channel.weight != 0.0);
        for channel in &channels {
            if !channel.delay.in_unit::<Second>().is_finite() || !channel.weight.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "invalid transmit channel".to_owned(),
                ));
            }
        }
        if channels
            .iter()
            .all(|channel| channel.delay.in_unit::<Second>() == 0.0)
        {
            Ok(None)
        } else {
            Ok(Some(channels))
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        match &self.signal {
            Some(signal) => signal.amplitude(t),
            None => 0.0,
        }
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let mut total = 0.0;

        for (i, element) in self.elements.iter().enumerate() {
            if !element.is_active || !self.active_elements[i] {
                continue;
            }

            let [ex, ey, ez] = element
                .position
                .map(|coordinate| coordinate.in_unit::<Meter>());

            let dx = x - ex;
            let dy = y - ey;
            let dz = z - ez;
            let dist_sq = dz.mul_add(dz, dx.mul_add(dx, dy * dy));

            let width_m = element.width.in_unit::<Meter>();
            let length_m = element.length.in_unit::<Meter>();
            let tol = (width_m.max(length_m) / 2.0).max(grid.dx);

            if dist_sq < tol * tol {
                let delayed_time = t - element.time_delay.in_unit::<Second>();
                let amp = self.amplitude(delayed_time);
                total += amp * element.transmit_weight;
            }
        }

        total
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.elements
            .iter()
            .enumerate()
            .filter(|(i, e)| e.is_active && self.active_elements[*i])
            .map(|(_, e)| {
                let [x, y, z] = e.position.map(|coordinate| coordinate.in_unit::<Meter>());
                (x, y, z)
            })
            .collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        for (idx, element) in self.elements.iter().enumerate() {
            if element.is_active && self.active_elements[idx] {
                let [x, y, z] = element
                    .position
                    .map(|coordinate| coordinate.in_unit::<Meter>());
                visitor((x, y, z));
            }
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal
            .as_ref()
            .expect("TransducerArray2D has no signal set; call set_signal() first")
            .as_ref()
    }
}

#[cfg(test)]
mod temporal_tests {
    use super::super::types::{ArrayCurvature, TransducerArray2DConfig};
    use super::*;
    use aequitas::systems::si::{
        quantities::{Frequency, Length, Velocity},
        units::{Hertz, MeterPerSecond},
    };

    #[test]
    fn rectangular_aperture_is_not_the_spherical_sampler() {
        let d = 2.0_f64.powi(-10);
        let m = Length::from_unit::<Meter>;
        let grid = Grid::new(16, 16, 16, d, d, d).unwrap();
        let array = TransducerArray2D::new(
            TransducerArray2DConfig {
                number_elements: 1,
                element_width: m(2.0 * d),
                element_length: m(6.0 * d),
                element_spacing: m(2.0 * d),
                curvature: ArrayCurvature::Flat,
                center_position: [m(6.0 * d); 3],
            },
            Velocity::from_unit::<MeterPerSecond>(1500.0),
            Frequency::from_unit::<Hertz>(1e6),
        )
        .unwrap();
        let mask = array.create_mask(&grid);
        assert_eq!(mask.iter().filter(|&&x| x != 0.0).count(), 21);
        assert_eq!(mask[[8, 6, 6]], 0.0);
        assert_eq!(mask[[6, 7, 6]], 0.0);
        assert_eq!(mask[[7, 6, 9]], 1.0);
        assert_eq!(mask[[6, 6, 6]], 1.0);
        assert!(array.temporal_channels(&grid).unwrap().is_none());
    }
}
