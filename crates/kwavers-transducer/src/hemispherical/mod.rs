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

use aequitas::systems::si::quantities::{Dimensionless, Frequency, Length};
use aequitas::systems::si::units::{Hertz, Meter};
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
use kwavers_source::Source;
use leto::Array3;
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
}
