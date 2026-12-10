//! Shared centered geometry for synthetic and measured-aperture PSTD grids.

use aequitas::systems::si::quantities::Length;
use gaia_cartesian::{Centered, Grid};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_transducer::transducers::ElementPosition;

pub(super) type BreastUstGrid = Grid<f64, 3, Centered>;

pub(super) fn centered_grid(shape: [usize; 3], spacing: Length) -> KwaversResult<BreastUstGrid> {
    Grid::try_centered(shape, [spacing; 3])
        .map_err(|error| KwaversError::InvalidInput(format!("invalid centered PSTD grid: {error}")))
}

pub(super) fn nearest_centered_grid_point(
    grid: &BreastUstGrid,
    point: ElementPosition,
) -> KwaversResult<(usize, usize, usize)> {
    let [ix, iy, iz] = grid
        .nearest_within_endpoints([point.x, point.y, point.z])
        .ok_or_else(|| {
            KwaversError::InvalidInput(format!(
                "ring point {point:?} maps outside centered PSTD grid bounds"
            ))
        })?;
    Ok((ix, iy, iz))
}

/// Callers supply a validated index from grid lookup or a bounded iteration.
pub(super) fn centered_grid_point(grid: &BreastUstGrid, index: [usize; 3]) -> ElementPosition {
    let [x, y, z] = grid.position_from_index(index.map(|index| index as f64));
    ElementPosition { x, y, z }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noncubic_grid_round_trips_endpoints_and_rejects_outside_points() {
        let grid = centered_grid([4, 7, 1], Length::from_base(0.125)).expect("grid");
        let point = centered_grid_point(&grid, [3, 0, 0]);
        assert_eq!(
            nearest_centered_grid_point(&grid, point).expect("endpoint is included"),
            (3, 0, 0)
        );
        let outside = ElementPosition {
            x: Length::from_base(0.1875_f64.next_up()),
            ..point
        };
        assert!(nearest_centered_grid_point(&grid, outside).is_err());
        let outside_singleton = ElementPosition {
            z: Length::from_base(0.001),
            ..point
        };
        assert!(nearest_centered_grid_point(&grid, outside_singleton).is_err());
    }
}
