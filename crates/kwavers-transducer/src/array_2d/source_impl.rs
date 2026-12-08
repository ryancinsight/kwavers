//! `impl Source for TransducerArray2D`.

use super::array::TransducerArray2D;
use aequitas::systems::si::units::{Meter, Second};
use eunomia::convert::IntegerTarget;
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::Source;
use leto::Array3;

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

        for (i, element) in self.elements.iter().enumerate() {
            if !element.is_active || !self.active_elements[i] {
                continue;
            }

            let [x, y, z] = element
                .position
                .map(|coordinate| coordinate.in_unit::<Meter>());
            let half_width = self.config.element_width.in_unit::<Meter>() / 2.0;
            let half_length = self.config.element_length.in_unit::<Meter>() / 2.0;

            // Nearest-voxel indices of the element center. The strict
            // ceil/floor face bounds below can be empty for sub-dx elements
            // (#1646) or miss the center row after y rounding on curved arrays
            // (#1644), so the face intervals are widened to always include the
            // center voxel. Every in-bounds active element center is therefore
            // covered by a nonzero mask voxel.
            //
            // Conversions run through `IntegerTarget` (round half away from
            // zero, then exact truncation with `as`-identical saturation), so
            // this rasterizer adds no bare `as` casts.
            let icx = isize::from_truncated(((x - grid.origin[0]) / grid.dx).round());
            let icy = isize::from_truncated(((y - grid.origin[1]) / grid.dy).round());
            let icz = isize::from_truncated(((z - grid.origin[2]) / grid.dz).round());

            let ix_start = isize::from_truncated(
                (((x - half_width) - grid.origin[0]) / grid.dx).ceil(),
            )
            .min(icx);
            let ix_end = isize::from_truncated(
                (((x + half_width) - grid.origin[0]) / grid.dx).floor(),
            )
            .max(icx);

            let iy = icy;

            let iz_start = isize::from_truncated(
                (((z - half_length) - grid.origin[2]) / grid.dz).ceil(),
            )
            .min(icz);
            let iz_end = isize::from_truncated(
                (((z + half_length) - grid.origin[2]) / grid.dz).floor(),
            )
            .max(icz);

            for ix in ix_start..=ix_end {
                for iz in iz_start..=iz_end {
                    if let (Ok(i), Ok(j), Ok(k)) = (
                        usize::try_from(ix),
                        usize::try_from(iy),
                        usize::try_from(iz),
                    ) {
                        if i < grid.nx && j < grid.ny && k < grid.nz {
                            mask[[i, j, k]] += element.transmit_weight;
                        }
                    }
                }
            }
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
