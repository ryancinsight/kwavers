use super::{GridTopology, TopologyDimension};
use aequitas::systems::si::quantities::Length;
use gaia_cartesian::{
    sample_coordinate, uniform_displacement, AxisSpacing, UniformAxis, WorldPosition,
};
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use std::f64::consts::PI;

/// Cartesian grid topology (standard rectilinear grid)
///
/// Maps indices directly to (x, y, z) coordinates with uniform spacing.
///
/// Inverse lookup selects the lower sample between two coordinates. The
/// final sample belongs to the grid, and a singleton axis accepts only its
/// origin.
#[derive(Debug, Clone)]
pub struct CartesianTopology {
    /// Dimensions [nx, ny, nz]
    pub dimensions: [usize; 3],
    /// Spacing [dx, dy, dz] in meters
    pub spacing: [f64; 3],
    /// Origin offset [x0, y0, z0]
    pub origin: [f64; 3],
}

impl CartesianTopology {
    /// Create a new Cartesian topology
    /// # Errors
    /// - Returns `KwaversError::Config` if the precondition for a Config-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(dimensions: [usize; 3], spacing: [f64; 3], origin: [f64; 3]) -> KwaversResult<Self> {
        if dimensions[0] == 0 || dimensions[1] == 0 || dimensions[2] == 0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "grid dimensions".to_owned(),
                value: format!("{:?}", dimensions),
                constraint: "All dimensions must be positive".to_owned(),
            }));
        }

        if spacing[0] <= 0.0 || spacing[1] <= 0.0 || spacing[2] <= 0.0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "grid spacing".to_owned(),
                value: format!("{:?}", spacing),
                constraint: "All spacing values must be positive".to_owned(),
            }));
        }

        if !spacing[0].is_finite() || !spacing[1].is_finite() || !spacing[2].is_finite() {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "grid spacing".to_owned(),
                value: format!("{:?}", spacing),
                constraint: "All spacing values must be finite".to_owned(),
            }));
        }

        Ok(Self {
            dimensions,
            spacing,
            origin,
        })
    }

    /// Create Cartesian topology with typed origin and spacing, in x, y, z order.
    ///
    /// # Errors
    ///
    /// Returns the same dimension and spacing errors as [Self::new].
    pub fn new_typed(
        dimensions: [usize; 3],
        spacing: [Length<f64>; 3],
        origin: [Length<f64>; 3],
    ) -> KwaversResult<Self> {
        Self::new(
            dimensions,
            spacing.map(|value| *value.as_base()),
            origin.map(|value| *value.as_base()),
        )
    }

    /// Create a uniform Cartesian grid (same spacing in all directions)
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn uniform(n: usize, spacing: f64, origin: [f64; 3]) -> KwaversResult<Self> {
        Self::new([n, n, n], [spacing, spacing, spacing], origin)
    }
}

impl GridTopology for CartesianTopology {
    fn dimensionality(&self) -> TopologyDimension {
        let active = (self.dimensions[0] > 1) as usize
            + (self.dimensions[1] > 1) as usize
            + (self.dimensions[2] > 1) as usize;

        match active {
            0 | 1 => TopologyDimension::One,
            2 => TopologyDimension::Two,
            _ => TopologyDimension::Three,
        }
    }

    fn size(&self) -> usize {
        self.dimensions[0] * self.dimensions[1] * self.dimensions[2]
    }

    fn dimensions(&self) -> [usize; 3] {
        self.dimensions
    }

    fn spacing(&self) -> [f64; 3] {
        self.spacing
    }

    fn origin(&self) -> [f64; 3] {
        self.origin
    }

    fn extents(&self) -> [f64; 3] {
        core::array::from_fn(|axis| {
            let intervals = self.dimensions[axis].saturating_sub(1);
            *uniform_displacement(intervals as f64, Length::from_base(self.spacing[axis])).as_base()
        })
    }

    fn indices_to_coordinates(&self, indices: [usize; 3]) -> [f64; 3] {
        core::array::from_fn(|axis| {
            sample_coordinate(
                indices[axis] as f64,
                WorldPosition::from_base(self.origin[axis]),
                AxisSpacing::from_base(self.spacing[axis]),
            )
            .base()
        })
    }

    fn coordinates_to_indices(&self, coords: [f64; 3]) -> Option<[usize; 3]> {
        let mut indices = [0; 3];
        for (axis, (output, position)) in indices.iter_mut().zip(coords).enumerate() {
            let intervals = self.dimensions[axis].checked_sub(1)?;
            let origin = self.origin[axis];
            if intervals == 0 {
                if !position.is_finite() || position != origin {
                    return None;
                }
                continue;
            }
            let geometry = UniformAxis::new(
                intervals,
                WorldPosition::from_base(origin),
                AxisSpacing::from_base(self.spacing[axis]),
            )?;
            let pos = WorldPosition::from_base(position);
            *output = if pos == geometry.bounds()[1] {
                intervals
            } else {
                geometry.locate(pos)?
            };
        }
        Some(indices)
    }

    fn metric_coefficient(&self, _indices: [usize; 3]) -> f64 {
        self.spacing[0] * self.spacing[1] * self.spacing[2]
    }

    fn is_uniform(&self) -> bool {
        use crate::structure::GRID_SPACING_EQUALITY_EPSILON as EPSILON;
        (self.spacing[0] - self.spacing[1]).abs() < EPSILON
            && (self.spacing[1] - self.spacing[2]).abs() < EPSILON
    }

    fn k_max(&self) -> f64 {
        let min_spacing = self.spacing[0].min(self.spacing[1]).min(self.spacing[2]);
        PI / min_spacing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Millimeter;

    #[test]
    fn typed_topology_round_trips_endpoints_and_owns_interior_faces() {
        let topology = CartesianTopology::new_typed(
            [44, 2, 1],
            [100.0, 125.0, 300.0].map(Length::from_unit::<Millimeter>),
            [-300.0, 500.0, 2000.0].map(Length::from_unit::<Millimeter>),
        )
        .expect("valid translated topology");

        assert_eq!(topology.extents()[2], 0.0);
        let [end, y, z] = topology.indices_to_coordinates([43, 1, 0]);
        assert_eq!(
            topology.coordinates_to_indices([end, y, z]),
            Some([43, 1, 0])
        );
        assert_eq!(
            topology.coordinates_to_indices([end.next_down(), y, z]),
            Some([42, 1, 0])
        );
        assert_eq!(topology.coordinates_to_indices([end.next_up(), y, z]), None);
        let [interior, _, _] = topology.indices_to_coordinates([20, 0, 0]);
        assert_eq!(
            topology.coordinates_to_indices([interior, y, z]),
            Some([20, 1, 0])
        );
        assert_eq!(
            topology.coordinates_to_indices([interior.next_down(), y, z]),
            Some([19, 1, 0])
        );
        assert_eq!(topology.coordinates_to_indices([end, y, z.next_up()]), None);
        assert_eq!(topology.coordinates_to_indices([f64::NAN, y, z]), None);
    }
}
