//! Hemispherical Sparse Array Transducer Implementation
//!
//! Implements hemispherical phased arrays with sparse element control for
//! increased treatment envelope and improved steering efficiency.
//! Based on transcranial MR-guided focused-ultrasound hemispherical-array
//! literature.
//!
//! References:
//! - Clement & Hynynen (2002): "A non-invasive method for focusing through the skull"
//! - Pernot et al. (2003): "High power transcranial beam steering for ultrasonic brain therapy"
//! - Aubry et al. (2003): "Experimental demonstration of noninvasive transskull adaptive focusing"
//! - Hertzberg et al. (2010): "Ultrasound focusing using magnetic resonance acoustic radiation force imaging"
//! - Jones et al. (2019): "Transcranial MR-guided focused ultrasound: A review of the technology"

use aequitas::systems::si::quantities::{Dimensionless, Frequency, Length, Time};
use aequitas::systems::si::units::{Hertz, Meter, Radian, Second};
use kwavers_core::constants::numerical::TWO_PI;
mod constants;
mod element;
mod geometry;
mod sparse;
mod steering;
mod validation;

// Physical constants needed for array calculations
pub use kwavers_core::constants::C_WATER;

// Explicit re-exports of hemispherical array components
pub use element::{ElementConfiguration, ElementState};
pub use geometry::{ElementPlacement, HemisphereGeometry};
pub use sparse::{ElementSelection, SparseArrayOptimizer};
pub use steering::{FocalPoint, SteeringController};
pub use validation::{ArrayValidator, HemisphericalArrayMetrics};

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_signal::{Signal, SineWave};
use kwavers_source::{Source, TemporalChannel};
use leto::Array3;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Hemispherical array transducer
#[derive(Debug, Clone)]
pub struct HemisphericalArray {
    elements: Vec<ElementConfiguration>,
    steering: SteeringController,
    sparse_optimizer: Option<SparseArrayOptimizer>,
    signal: Arc<dyn Signal>,
}

impl HemisphericalArray {
    /// Create new hemispherical array
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn new(
        radius: Length<f64>,
        num_elements: usize,
        frequency: Frequency<f64>,
    ) -> KwaversResult<Self> {
        let geometry = HemisphereGeometry::new(radius)?;
        let elements = ElementPlacement::generate_elements(&geometry, num_elements)?;
        let steering = SteeringController::new(frequency);
        let signal = Arc::new(SineWave::new(frequency.in_unit::<Hertz>(), 1.0, 0.0));

        Ok(Self {
            elements,
            steering,
            sparse_optimizer: None,
            signal,
        })
    }

    /// Enable sparse array optimization and immediately apply element selection.
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn with_sparse_optimization(
        mut self,
        density_factor: Dimensionless<f64>,
    ) -> KwaversResult<Self> {
        let optimizer = SparseArrayOptimizer::new(density_factor)?;
        let mut selections: Vec<ElementSelection> = (0..self.elements.len())
            .map(ElementSelection::new)
            .collect();
        optimizer.optimize(&mut selections)?;
        for (elem, sel) in self.elements.iter_mut().zip(selections.iter()) {
            elem.state = if sel.is_selected {
                ElementState::Active
            } else {
                ElementState::Disabled
            };
        }
        self.sparse_optimizer = Some(optimizer);
        Ok(self)
    }

    /// Set focal point
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn set_focus(&mut self, focal_point: FocalPoint) -> KwaversResult<()> {
        self.steering.set_focus(focal_point, &mut self.elements)
    }

    /// Return the per-element steering phase offset in radians, if configured.
    #[must_use]
    pub fn element_phases(&self) -> Vec<f64> {
        self.elements
            .iter()
            .filter(|e| e.is_active())
            .map(|e| e.phase_offset.into_base())
            .collect()
    }

    /// Apply stored steering phase delays directly to a pressure field buffer at `time` [s].
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by [`SteeringController::apply_to_field`].
    pub fn apply_steering_to_field(
        &self,
        field: &mut Array3<f64>,
        time: f64,
        grid: &Grid,
    ) -> KwaversResult<()> {
        self.steering
            .apply_to_field(field, time, grid, Arc::clone(&self.signal), &self.elements)
    }

    /// Get active elements for current configuration
    #[must_use]
    pub fn get_active_elements(&self) -> Vec<usize> {
        self.elements
            .iter()
            .enumerate()
            .filter_map(|(i, e)| if e.is_active() { Some(i) } else { None })
            .collect()
    }
}

impl Source for HemisphericalArray {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        mask.fill(0.0);

        for element in &self.elements {
            if !element.is_active() {
                continue;
            }

            // Convert element position to grid indices
            if let Some((i, j, k)) = grid.position_to_indices(
                element.position[0].in_unit::<Meter>(),
                element.position[1].in_unit::<Meter>(),
                element.position[2].in_unit::<Meter>(),
            ) {
                if i < grid.nx && j < grid.ny && k < grid.nz {
                    mask[[i, j, k]] = element.amplitude.into_base();
                }
            }
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn temporal_channels(&self, grid: &Grid) -> KwaversResult<Option<Vec<TemporalChannel>>> {
        let omega = TWO_PI * self.steering.frequency().in_unit::<Hertz>();
        if !(omega > 0.0 && omega.is_finite()) {
            return Ok(None);
        }
        let has_nonzero_phase = self
            .elements
            .iter()
            .filter(|e| e.is_active())
            .any(|e| e.phase_offset.in_unit::<Radian>() != 0.0);
        if !has_nonzero_phase {
            return Ok(None);
        }

        // Match `create_mask_into` last-write semantics per voxel so channel weights
        // always agree with the logical mask even if elements share a coarse cell.
        let mut by_cell: BTreeMap<[usize; 3], (f64, f64)> = BTreeMap::new();
        for element in self.elements.iter().filter(|e| e.is_active()) {
            if let Some((i, j, k)) = grid.position_to_indices(
                element.position[0].in_unit::<Meter>(),
                element.position[1].in_unit::<Meter>(),
                element.position[2].in_unit::<Meter>(),
            ) {
                if i < grid.nx && j < grid.ny && k < grid.nz {
                    let phase = element.phase_offset.in_unit::<Radian>();
                    // PreparedChannels evaluates signal(t - delay), so delay = -phase / omega
                    // produces signal(t + phase / omega) = sin(omega*t + phase).
                    by_cell.insert([i, j, k], (-phase / omega, element.amplitude.into_base()));
                }
            }
        }

        let channels = by_cell
            .into_iter()
            .map(|(cell, (delay_s, weight))| TemporalChannel {
                delay: Time::from_unit::<Second>(delay_s),
                weight,
                cells: vec![cell],
            })
            .collect();
        Ok(Some(channels))
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let Some((qi, qj, qk)) = grid.position_to_indices(x, y, z) else {
            return 0.0;
        };
        if qi >= grid.nx || qj >= grid.ny || qk >= grid.nz {
            return 0.0;
        }
        let omega = TWO_PI * self.steering.frequency().in_unit::<Hertz>();
        let inv_omega = if omega > 0.0 && omega.is_finite() {
            1.0 / omega
        } else {
            0.0
        };
        let mut term = 0.0;
        for element in self.elements.iter().filter(|e| e.is_active()) {
            if let Some((i, j, k)) = grid.position_to_indices(
                element.position[0].in_unit::<Meter>(),
                element.position[1].in_unit::<Meter>(),
                element.position[2].in_unit::<Meter>(),
            ) {
                if (i, j, k) == (qi, qj, qk) {
                    let delay = element.phase_offset.in_unit::<Radian>() * inv_omega;
                    term = element.amplitude.into_base() * self.signal.amplitude(t + delay);
                }
            }
        }
        term
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.elements
            .iter()
            .filter(|e| e.is_active())
            .map(|e| {
                (
                    e.position[0].in_unit::<Meter>(),
                    e.position[1].in_unit::<Meter>(),
                    e.position[2].in_unit::<Meter>(),
                )
            })
            .collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        for element in self.elements.iter().filter(|e| e.is_active()) {
            visitor((
                element.position[0].in_unit::<Meter>(),
                element.position[1].in_unit::<Meter>(),
                element.position[2].in_unit::<Meter>(),
            ));
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_visitor_matches_owned_positions() {
        let source = HemisphericalArray::new(
            Length::from_unit::<Meter>(50.0e-3),
            16,
            Frequency::from_unit::<Hertz>(500.0e3),
        )
        .unwrap();
        let mut visited = Vec::new();
        source.for_each_position(&mut |position| visited.push(position));
        assert_eq!(visited, source.positions());
        assert!(!visited.is_empty());
    }

    #[test]
    fn set_focus_phases_reach_temporal_channels_and_get_source_term() {
        use aequitas::systems::si::quantities::Pressure;
        use aequitas::systems::si::units::Pascal;
        use kwavers_source::PreparedChannels;

        let frequency = Frequency::from_unit::<Hertz>(1.0e6);
        let mut array =
            HemisphericalArray::new(Length::from_unit::<Meter>(50.0e-3), 16, frequency).unwrap();
        let grid = Grid::new(64, 64, 64, 2.0e-3, 2.0e-3, 2.0e-3).unwrap();

        // Before steering, all phases are zero so temporal_channels returns None.
        assert!(array.temporal_channels(&grid).unwrap().is_none());

        // Steer to an off-center focal point so element phases differ.
        array
            .set_focus(FocalPoint {
                position: [
                    Length::from_unit::<Meter>(0.01),
                    Length::from_unit::<Meter>(0.0),
                    Length::from_unit::<Meter>(0.01),
                ],
                amplitude: Pressure::from_unit::<Pascal>(1.0e5),
                mode: steering::SteeringMode::Geometric,
            })
            .unwrap();

        let mask = array.create_mask(&grid);
        let channels = array
            .temporal_channels(&grid)
            .unwrap()
            .expect("steered array must expose temporal_channels");
        assert!(!channels.is_empty());

        // Must agree identically with the logical mask contract.
        let mut prepared = PreparedChannels::new(channels, &mask, false).unwrap();
        assert!(prepared
            .sample(&array, Time::from_unit::<Second>(0.0))
            .unwrap());

        // At t = 0, get_source_term must reflect the per-element phase shift (sin(phi_i)).
        let omega = TWO_PI * frequency.in_unit::<Hertz>();
        let mut checked = 0;
        let mut saw_nonzero = false;
        for elem in &array.elements {
            let [ex, ey, ez] = elem.position.map(|v| v.in_unit::<Meter>());
            let Some((i, j, k)) = grid.position_to_indices(ex, ey, ez) else {
                continue;
            };
            if i >= grid.nx || j >= grid.ny || k >= grid.nz {
                continue;
            }
            let val = array.get_source_term(0.0, ex, ey, ez, &grid);
            let expected = elem.amplitude.into_base()
                * array
                    .signal
                    .amplitude(elem.phase_offset.in_unit::<Radian>() / omega);
            assert!(
                (val - expected).abs() < 1.0e-12,
                "get_source_term mismatch at ({i},{j},{k}): {val} vs {expected}"
            );
            if val.abs() > 1.0e-6 {
                saw_nonzero = true;
            }
            checked += 1;
        }
        assert!(
            checked > 0 && saw_nonzero,
            "expected nonzero phased source terms at t=0"
        );
    }
}
