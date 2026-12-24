use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::{Apodization, Source};
use log::debug;
use std::fmt::Debug;
use std::sync::Arc;

#[derive(Debug)]
pub struct MatrixArray {
    width: f64,
    height: f64,
    num_x: usize,
    num_y: usize,
    x_pos: f64,
    y_pos: f64,
    z_pos: f64,
    signal: Arc<dyn Signal>,
    time_delays: Vec<f64>, // Changed from phase_delays to time_delays
    apodization_weights: Vec<f64>,
}

impl Clone for MatrixArray {
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            num_x: self.num_x,
            num_y: self.num_y,
            x_pos: self.x_pos,
            y_pos: self.y_pos,
            z_pos: self.z_pos,
            signal: self.signal.clone(),
            time_delays: self.time_delays.clone(),
            apodization_weights: self.apodization_weights.clone(),
        }
    }
}

impl MatrixArray {
    /// New.
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn new<A: Apodization>(
        width: f64,
        height: f64,
        num_x: usize,
        num_y: usize,
        position: (f64, f64, f64),
        signal: Arc<dyn Signal>,
        sound_speed: f64,
        frequency: f64,
        apodization: A,
    ) -> Self {
        assert!(width > 0.0 && height > 0.0 && num_x > 0 && num_y > 0);
        let c = sound_speed;
        let wavelength = c / frequency;
        let optimal_dx = wavelength / 2.0;
        let optimal_dy = wavelength / 2.0;
        let num_x = if num_x == 0 {
            (width / optimal_dx).ceil() as usize
        } else {
            num_x
        };
        let num_y = if num_y == 0 {
            (height / optimal_dy).ceil() as usize
        } else {
            num_y
        };
        let apodization_weights = (0..num_x * num_y)
            .map(|idx| {
                let ix = idx % num_x;
                let iy = idx / num_x;
                let x_norm = if num_x > 1 {
                    (ix as f64 - (num_x - 1) as f64 / 2.0) / ((num_x - 1) as f64 / 2.0)
                } else {
                    0.0
                };
                let y_norm = if num_y > 1 {
                    (iy as f64 - (num_y - 1) as f64 / 2.0) / ((num_y - 1) as f64 / 2.0)
                } else {
                    0.0
                };
                let r = x_norm.hypot(y_norm).min(1.0);
                let n = num_x.max(num_y);
                let half = (n.saturating_sub(1)) as f64 / 2.0;
                // Map r = 0 (center) -> window center (half), r = 1 (edge) -> 0.
                let w_idx = ((1.0 - r) * half).round() as usize;
                apodization.weight(w_idx, n)
            })
            .collect();
        debug!(
            "MatrixArray: width = {}, height = {}, num_x = {}, num_y = {}, apodized",
            width, height, num_x, num_y
        );
        Self {
            width,
            height,
            num_x,
            num_y,
            x_pos: position.0,
            y_pos: position.1,
            z_pos: position.2,
            signal,
            time_delays: vec![0.0; num_x * num_y],
            apodization_weights,
        }
    }

    /// Build an array focused at `(focus_x, focus_y, focus_z)`; see
    /// [`Self::adjust_focus`].
    ///
    /// # Errors
    /// - Returns any error of [`Self::adjust_focus`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_focus<A: Apodization>(
        width: f64,
        height: f64,
        num_x: usize,
        num_y: usize,
        position: (f64, f64, f64),
        signal: Arc<dyn Signal>,
        sound_speed: f64,
        frequency: f64,
        focus_x: f64,
        focus_y: f64,
        focus_z: f64,
        apodization: A,
    ) -> KwaversResult<Self> {
        let mut array = Self::new(
            width,
            height,
            num_x,
            num_y,
            position,
            signal,
            sound_speed,
            frequency,
            apodization,
        );
        array.adjust_focus(focus_x, focus_y, focus_z, sound_speed)?;
        Ok(array)
    }

    /// Focus the array at `(focus_x, focus_y, focus_z)` with broadband firing
    /// delays.
    ///
    /// Element `i` fires `τ_i = (max_j d_j − d_i)/c` late
    /// ([`kwavers_math::geometry::delays::focus_firing_delays`]), so the element
    /// farthest from the focus fires first and every wavefront reaches the
    /// focus at `max_j d_j / c` (Szabo 2014, §7.3).
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the focus is non-finite,
    ///   `sound_speed` is not positive and finite, or every element sits on the
    ///   focus.
    pub fn adjust_focus(
        &mut self,
        focus_x: f64,
        focus_y: f64,
        focus_z: f64,
        sound_speed: f64,
    ) -> KwaversResult<()> {
        self.time_delays =
            super::focus_time_delays(&self.positions(), [focus_x, focus_y, focus_z], sound_speed)?;
        Ok(())
    }

    fn element_spacing_x(&self) -> f64 {
        self.width / (self.num_x.max(2) - 1) as f64
    }
    fn element_spacing_y(&self) -> f64 {
        self.height / (self.num_y.max(2) - 1) as f64
    }
}

impl Source for MatrixArray {
    fn create_mask(&self, grid: &Grid) -> leto::Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut leto::Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        mask.fill(0.0);
        let dx = self.element_spacing_x();
        let dy = self.element_spacing_y();
        let start_x = self.x_pos - self.width / 2.0;
        let start_y = self.y_pos - self.height / 2.0;

        for iy in 0..self.num_y {
            for ix in 0..self.num_x {
                let x_elem = (ix as f64).mul_add(dx, start_x);
                let y_elem = (iy as f64).mul_add(dy, start_y);
                let idx = iy * self.num_x + ix;

                if let Some((gx, gy, gz)) = grid.position_to_indices(x_elem, y_elem, self.z_pos) {
                    mask[[gx, gy, gz]] = self.apodization_weights[idx];
                }
            }
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let dx = self.element_spacing_x();
        let dy = self.element_spacing_y();
        let tolerance = grid.dx.max(grid.dy) * 0.5;
        let start_x = self.x_pos - self.width / 2.0;
        let start_y = self.y_pos - self.height / 2.0;

        // Optimized spatial lookup
        if (z - self.z_pos).abs() >= tolerance {
            return 0.0;
        }

        let mut sum_val = 0.0;

        // Calculate theoretical index of element closest to x, y
        // x = start_x + ix*dx -> ix = (x - start_x)/dx
        let ix_f = (x - start_x) / dx;
        let iy_f = (y - start_y) / dy;

        let ix_center = ix_f.round() as isize;
        let iy_center = iy_f.round() as isize;

        // Check 3x3 neighborhood
        for iy in (iy_center - 1)..=(iy_center + 1) {
            for ix in (ix_center - 1)..=(ix_center + 1) {
                if ix >= 0 && ix < self.num_x as isize && iy >= 0 && iy < self.num_y as isize {
                    let idx = (iy as usize) * self.num_x + (ix as usize);
                    let x_elem = (ix as f64).mul_add(dx, start_x);
                    let y_elem = (iy as f64).mul_add(dy, start_y);

                    if (x - x_elem).abs() < tolerance && (y - y_elem).abs() < tolerance {
                        let delay = self.time_delays[idx];
                        let weight = self.apodization_weights[idx];
                        sum_val += weight * self.signal.amplitude(t - delay);
                    }
                }
            }
        }
        sum_val
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        let dx = self.element_spacing_x();
        let dy = self.element_spacing_y();
        let start_x = self.x_pos - self.width / 2.0;
        let start_y = self.y_pos - self.height / 2.0;
        let mut positions = Vec::with_capacity(self.num_x * self.num_y);
        for iy in 0..self.num_y {
            for ix in 0..self.num_x {
                let x = (ix as f64).mul_add(dx, start_x);
                let y = (iy as f64).mul_add(dy, start_y);
                positions.push((x, y, self.z_pos));
            }
        }
        positions
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        let dx = self.element_spacing_x();
        let dy = self.element_spacing_y();
        let start_x = self.x_pos - self.width / 2.0;
        let start_y = self.y_pos - self.height / 2.0;
        for iy in 0..self.num_y {
            for ix in 0..self.num_x {
                let x = (ix as f64).mul_add(dx, start_x);
                let y = (iy as f64).mul_add(dy, start_y);
                visitor((x, y, self.z_pos));
            }
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_signal::NullSignal;
    use kwavers_source::RectangularApodization;

    #[test]
    fn position_visitor_matches_owned_positions() {
        let source = MatrixArray::new(
            8.0e-3,
            8.0e-3,
            4,
            4,
            (0.0, 0.0, 0.0),
            Arc::new(NullSignal),
            SOUND_SPEED_WATER_SIM,
            500.0e3,
            RectangularApodization,
        );
        let mut visited = Vec::new();
        source.for_each_position(&mut |position| visited.push(position));
        assert_eq!(visited, source.positions());
        assert_eq!(visited.len(), 16);
    }

    /// Szabo (2014) §7.3: the firing delay plus the flight time to the focus is
    /// the same for every element. Before #1351 the delay was `d_i/c`, so the
    /// arrival spread doubled instead of cancelling.
    #[test]
    fn focus_delays_bring_every_element_to_the_focus_together() {
        let c = SOUND_SPEED_WATER_SIM;
        let focus = (1.0e-3, -0.5e-3, 30.0e-3);
        let source = MatrixArray::with_focus(
            8.0e-3,
            6.0e-3,
            5,
            4,
            (0.0, 0.0, 0.0),
            Arc::new(NullSignal),
            c,
            500.0e3,
            focus.0,
            focus.1,
            focus.2,
            RectangularApodization,
        )
        .expect("focused matrix array builds");
        let arrivals: Vec<f64> = source
            .positions()
            .iter()
            .zip(&source.time_delays)
            .map(|(&(x, y, z), &delay)| {
                delay
                    + ((x - focus.0).powi(2) + (y - focus.1).powi(2) + (z - focus.2).powi(2)).sqrt()
                        / c
            })
            .collect();
        for arrival in &arrivals {
            assert!(
                (arrival - arrivals[0]).abs() < 1e-15,
                "{arrival} vs {}",
                arrivals[0]
            );
        }
        let min_delay = source
            .time_delays
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(min_delay.abs() < 1e-18);
    }
}
