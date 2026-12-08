//! Interface geometry for domain coupling

use crate::forward::hybrid::domain_decomposition::DomainRegion;
use kwavers_core::error::{KwaversResult, ValidationError};
use kwavers_grid::Grid;
use serde::{Deserialize, Serialize};

/// Interface geometry description
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterfaceGeometry {
    /// Interface normal direction (0=x, 1=y, 2=z)
    pub normal_direction: usize,
    /// Interface plane position
    pub plane_position: f64,
    /// Interface extent in tangential directions
    pub extent: (f64, f64),
    /// Interface area
    pub area: f64,
    /// Number of interface points
    pub num_points: usize,
}

impl InterfaceGeometry {
    /// Create interface geometry from two grids
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn from_grids(source: &Grid, target: &Grid) -> KwaversResult<Self> {
        // Detect interface direction and position
        let (normal_direction, plane_position) = Self::detect_interface(source, target)?;

        // Calculate interface extent
        let extent = Self::calculate_extent(source, target, normal_direction)?;

        // Calculate interface area
        let area = extent.0 * extent.1;

        // Calculate number of interface points
        let num_points = Self::calculate_num_points(source, target, normal_direction);

        Ok(Self {
            normal_direction,
            plane_position,
            extent,
            area,
            num_points,
        })
    }

    fn detect_interface(source: &Grid, target: &Grid) -> KwaversResult<(usize, f64)> {
        // Detect interface by finding the dimension with maximum overlap
        // Returns (dimension_index, position) where dimension is 0=x, 1=y, 2=z

        // Grid overlap here is measured from the local zero of each solver.
        let source_size = source.physical_size_typed();
        let target_size = target.physical_size_typed();
        let overlaps: [f64; 3] = core::array::from_fn(|axis| {
            source_size[axis]
                .as_base()
                .min(*target_size[axis].as_base())
                .abs()
        });
        let interface_dim = overlaps
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);

        // Interface position is at the boundary between grids
        let interface_pos = source_size[interface_dim]
            .as_base()
            .min(*target_size[interface_dim].as_base());

        Ok((interface_dim, interface_pos))
    }

    fn calculate_extent(
        source: &Grid,
        _target: &Grid,
        normal_direction: usize,
    ) -> KwaversResult<(f64, f64)> {
        // Calculate extent in tangential directions
        let (lx, ly, lz) = source.physical_size();
        match normal_direction {
            0 => Ok((ly, lz)),
            1 => Ok((lx, lz)),
            2 => Ok((lx, ly)),
            _ => Err(ValidationError::FieldValidation {
                field: "normal_direction".to_owned(),
                value: format!("{normal_direction}"),
                constraint: "Must be 0, 1, or 2".to_owned(),
            }
            .into()),
        }
    }

    fn calculate_num_points(source: &Grid, _target: &Grid, normal_direction: usize) -> usize {
        match normal_direction {
            0 => source.ny * source.nz,
            1 => source.nx * source.nz,
            2 => source.nx * source.ny,
            _ => 0,
        }
    }
}

/// Domain information for coupling
#[derive(Debug, Clone)]
pub struct HybridDomainInfo {
    /// Domain region indices
    pub region: DomainRegion,
    /// Local grid properties
    pub local_grid: LocalGridProperties,
}

/// Local grid properties at interface
#[derive(Debug, Clone)]
pub struct LocalGridProperties {
    /// Grid spacing
    pub spacing: (f64, f64, f64),
    /// Number of points
    pub num_points: (usize, usize, usize),
    /// Origin position
    pub origin: (f64, f64, f64),
}
