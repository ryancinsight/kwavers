//! Shared centered geometry for synthetic and measured-aperture PSTD grids.

use aequitas::systems::si::quantities::Length;
use gaia_cartesian::{centered_sample_position, nearest_centered_sample_within_endpoints};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_transducer::transducers::ElementPosition;

pub(super) fn nearest_centered_grid_point(
    (nx, ny, nz): (usize, usize, usize),
    spacing_m: f64,
    point: ElementPosition,
) -> KwaversResult<(usize, usize, usize)> {
    let spacing = Length::from_base(spacing_m);
    let [Some(ix), Some(iy), Some(iz)] =
        [(nx, point.x), (ny, point.y), (nz, point.z)].map(|(count, position)| {
            nearest_centered_sample_within_endpoints(count, position, spacing)
        })
    else {
        return Err(KwaversError::InvalidInput(format!(
            "ring point {point:?} maps outside centered PSTD grid bounds"
        )));
    };
    Ok((ix, iy, iz))
}

pub(super) fn centered_grid_point(
    (nx, ny, nz): (usize, usize, usize),
    spacing_m: f64,
    (ix, iy, iz): (usize, usize, usize),
) -> ElementPosition {
    let spacing = Length::from_base(spacing_m);
    ElementPosition {
        x: centered_sample_position(nx, ix as f64, spacing),
        y: centered_sample_position(ny, iy as f64, spacing),
        z: centered_sample_position(nz, iz as f64, spacing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noncubic_grid_round_trips_endpoints_and_rejects_outside_points() {
        let shape = (4, 7, 1);
        let spacing = 0.125;
        let point = centered_grid_point(shape, spacing, (3, 0, 0));
        assert_eq!(
            nearest_centered_grid_point(shape, spacing, point).expect("endpoint is included"),
            (3, 0, 0)
        );
        let outside = ElementPosition {
            z: Length::from_base(0.001),
            ..point
        };
        assert!(nearest_centered_grid_point(shape, spacing, outside).is_err());
    }
}
