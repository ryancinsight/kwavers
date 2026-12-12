use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;

/// Simplified coupling interface definition
#[derive(Debug, Clone)]
pub struct SimulationMultiPhysicsInterface {
    /// Interface area
    pub area: f64,
    /// Positive normal of the largest face, or zero for no contact
    pub normal: (f64, f64, f64),
    /// Source grid dimensions (nx, ny, nz)
    pub source_dims: (usize, usize, usize),
    /// Source grid spacings (dx, dy, dz)
    pub source_spacing: (f64, f64, f64),
}

impl SimulationMultiPhysicsInterface {
    /// Create coupling interface between grids
    ///
    /// Computes the interface area from the overlap of the two domain extents
    /// and sets the normal perpendicular to the largest face. Face contact
    /// counts as an interface. A gap or edge-only contact has zero area.
    /// # Errors
    /// Rejects invalid grid geometry and unrepresentable area.
    ///
    pub fn new(source_grid: &Grid, target_grid: &Grid) -> KwaversResult<Self> {
        for grid in [source_grid, target_grid] {
            grid.prepare_local_cell_lookup().map_err(|e| {
                KwaversError::InvalidInput(format!("Invalid interface grid: {e:?}"))
            })?;
        }
        let a = source_grid.bounds();
        let b = target_grid.bounds();
        let overlap: [f64; 3] =
            std::array::from_fn(|i| a.max[i].min(b.max[i]) - a.min[i].max(b.min[i]));
        let [overlap_x, overlap_y, overlap_z] = overlap;

        // Interface normal is perpendicular to the largest face of the overlap volume
        let area_yz = overlap_y * overlap_z;
        let area_xz = overlap_x * overlap_z;
        let area_xy = overlap_x * overlap_y;

        let (area, normal) = if overlap.iter().any(|&d| d < 0.0)
            || overlap.iter().filter(|&&d| d > 0.0).count() < 2
        {
            (0.0, (0.0, 0.0, 0.0))
        } else if area_yz >= area_xz && area_yz >= area_xy {
            (area_yz, (1.0, 0.0, 0.0))
        } else if area_xz >= area_yz && area_xz >= area_xy {
            (area_xz, (0.0, 1.0, 0.0))
        } else {
            (area_xy, (0.0, 0.0, 1.0))
        };

        if !area.is_finite() {
            return Err(KwaversError::InvalidInput(
                "Unrepresentable interface area".into(),
            ));
        }
        Ok(Self {
            area,
            normal,
            source_dims: (source_grid.nx, source_grid.ny, source_grid.nz),
            source_spacing: (source_grid.dx, source_grid.dy, source_grid.dz),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interface_tracks_translation_and_face_contact() {
        let source = Grid::new(4, 4, 2, 1.0, 1.0, 1.0).unwrap();
        let mut target = source.clone();
        for (shift, area) in [(5.0, 0.0), (4.0, 8.0), (3.0, 8.0), (1.0, 12.0)] {
            target.origin[0] = shift;
            assert_eq!(
                SimulationMultiPhysicsInterface::new(&source, &target)
                    .unwrap()
                    .area,
                area
            );
        }
    }
}
