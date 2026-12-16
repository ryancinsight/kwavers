use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::geometry::delays::focus_firing_delays;
use kwavers_signal::Signal;
use kwavers_source::{Apodization, Source};
use leto::Array3;
use log::debug;
use std::fmt::Debug;
use std::sync::Arc;

#[derive(Debug)]
pub struct LinearArray {
    length: f64,
    num_elements: usize,
    x_pos: f64,
    y_pos: f64,
    z_pos: f64,
    signal: Arc<dyn Signal>,
    time_delays: Vec<f64>, // Changed from phase_delays to time_delays
    apodization_weights: Vec<f64>,
}

impl Clone for LinearArray {
    fn clone(&self) -> Self {
        Self {
            length: self.length,
            num_elements: self.num_elements,
            x_pos: self.x_pos,
            y_pos: self.y_pos,
            z_pos: self.z_pos,
            signal: self.signal.clone(),
            time_delays: self.time_delays.clone(), // Changed from phase_delays
            apodization_weights: self.apodization_weights.clone(),
        }
    }
}

impl LinearArray {
    /// New.
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn new<A: Apodization>(
        length: f64,
        num_elements: usize,
        position: (f64, f64, f64),
        signal: Arc<dyn Signal>,
        sound_speed: f64,
        frequency: f64,
        apodization: A,
    ) -> Self {
        assert!(length > 0.0 && num_elements > 0);
        let c = sound_speed;
        let wavelength = c / frequency;
        let optimal_spacing = wavelength / 2.0;
        let actual_spacing = length / (num_elements.max(2) - 1) as f64;

        if actual_spacing > optimal_spacing {
            debug!(
                "Warning: Element spacing ({:.3} mm) exceeds optimal spacing ({:.3} mm)",
                actual_spacing * 1000.0,
                optimal_spacing * 1000.0
            );
        }

        let apodization_weights: Vec<f64> = (0..num_elements)
            .map(|i| apodization.weight(i, num_elements))
            .collect();

        Self {
            length,
            num_elements,
            x_pos: position.0,
            y_pos: position.1,
            z_pos: position.2,
            signal,
            time_delays: vec![0.0; num_elements], // Changed from phase_delays
            apodization_weights,
        }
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
        let positions: Vec<[f64; 3]> = self
            .positions()
            .into_iter()
            .map(|(x, y, z)| [x, y, z])
            .collect();
        self.time_delays =
            focus_firing_delays(&positions, [focus_x, focus_y, focus_z], sound_speed)?.into_vec();
        debug!("Adjusted focus to ({focus_x}, {focus_y}, {focus_z})");
        Ok(())
    }

    fn element_spacing(&self) -> f64 {
        self.length / (self.num_elements.max(2) - 1) as f64
    }
}

impl Source for LinearArray {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        mask.fill(0.0);
        let spacing = self.element_spacing();
        let start_x = self.x_pos - self.length / 2.0;

        for i in 0..self.num_elements {
            let x_elem = (i as f64).mul_add(spacing, start_x);
            if let Some((ix, iy, iz)) = grid.position_to_indices(x_elem, self.y_pos, self.z_pos) {
                mask[[ix, iy, iz]] = self.apodization_weights[i];
            }
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        // For arrays, return the base signal amplitude
        // Individual element delays are handled in the mask application
        self.signal.amplitude(t)
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let spacing = self.element_spacing();
        let tolerance = grid.dx.max(grid.dy) * 0.5;
        let start_x = self.x_pos - self.length / 2.0;

        // This is inefficient but correct for focusing.
        // It sums contributions from all elements close to the point.
        let mut sum_val = 0.0;

        // Check if we are close to the array line
        if (y - self.y_pos).abs() < tolerance && (z - self.z_pos).abs() < tolerance {
            // Find closest element(s)
            // i = (x - start_x) / spacing
            let idx_f = (x - start_x) / spacing;
            let idx = idx_f.round() as isize;

            // Check neighboring elements too to be safe with grid discretization
            for i in (idx - 1)..=(idx + 1) {
                if i >= 0 && i < self.num_elements as isize {
                    let i_usize = i as usize;
                    let x_elem = (i as f64).mul_add(spacing, start_x);
                    if (x - x_elem).abs() < tolerance {
                        let delay = self.time_delays[i_usize];
                        let weight = self.apodization_weights[i_usize];
                        sum_val += weight * self.signal.amplitude(t - delay);
                    }
                }
            }
        }
        sum_val
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        let spacing = self.element_spacing();
        let start_x = self.x_pos - self.length / 2.0;
        (0..self.num_elements)
            .map(|i| ((i as f64).mul_add(spacing, start_x), self.y_pos, self.z_pos))
            .collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        let spacing = self.element_spacing();
        let start_x = self.x_pos - self.length / 2.0;
        for i in 0..self.num_elements {
            visitor(((i as f64).mul_add(spacing, start_x), self.y_pos, self.z_pos));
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
        let source = LinearArray::new(
            10.0e-3,
            8,
            (0.0, 0.0, 0.0),
            Arc::new(NullSignal),
            SOUND_SPEED_WATER_SIM,
            500.0e3,
            RectangularApodization,
        );
        let mut visited = Vec::new();
        source.for_each_position(&mut |position| visited.push(position));
        assert_eq!(visited, source.positions());
        assert_eq!(visited.len(), 8);
    }

    /// Szabo (2014) §7.3: firing delay plus flight time to the focus is the
    /// same for every element, and the farthest element fires first. Before
    /// #1351 the delay was `d_i/c`, which doubled the arrival spread.
    #[test]
    fn focus_delays_bring_every_element_to_the_focus_together() {
        let c = SOUND_SPEED_WATER_SIM;
        let (fx, fy, fz) = (2.0e-3, 0.0, 30.0e-3);
        let mut source = LinearArray::new(
            30.0e-3,
            64,
            (0.0, 0.0, 0.0),
            Arc::new(NullSignal),
            c,
            2.0e6,
            RectangularApodization,
        );
        source.adjust_focus(fx, fy, fz, c).expect("finite focus");
        let positions = source.positions();
        let arrival = |i: usize| {
            let (x, y, z) = positions[i];
            source.time_delays[i]
                + ((x - fx).powi(2) + (y - fy).powi(2) + (z - fz).powi(2)).sqrt() / c
        };
        for i in 0..positions.len() {
            assert!((arrival(i) - arrival(0)).abs() < 1e-15, "element {i}");
        }
        // Element 0 (x = −15 mm) is farthest from a focus at x = +2 mm.
        assert!(source.time_delays[0].abs() < 1e-18);
        assert!(source.adjust_focus(fx, fy, fz, 0.0).is_err());
    }
}
