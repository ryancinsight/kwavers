//! Coordinate generation and position conversions
//!
//! This module handles physical coordinate generation and position-to-index conversions.

use crate::structure::{Grid, GridDimension};
use aequitas::systems::si::quantities::Length;
use eunomia::FloatElement;
use gaia_cartesian::{
    nearest_sample_index, sample_coordinate, uniform_position, AxisSpacing, WorldPosition,
};
use leto::{Array1, Array3};

/// Continuous (fractional) sample index of `position` on a uniform axis.
///
/// The inverse of gaia-cartesian's `sample_coordinate(index, origin,
/// spacing)`: `(position − origin) / spacing`, without rounding or clipping.
/// This is the one kwavers copy of the origin-aware inverse; per-axis
/// lattices that are not a [`Grid`] use it directly, and
/// [`Grid::continuous_index`] applies it on each axis (kwavers#1729).
/// It delegates to gaia-cartesian's typed `sample_index`, unwrapping the
/// role newtypes at this f64 boundary.
#[must_use]
#[inline]
pub fn sample_index(position: f64, spacing: f64, origin: f64) -> f64 {
    gaia_cartesian::sample_index(
        WorldPosition::from_base(position),
        WorldPosition::from_base(origin),
        AxisSpacing::from_base(spacing),
    )
}

/// Coordinate system operations
#[derive(Debug)]
pub struct CoordinateSystem;

impl CoordinateSystem {
    /// Generate coordinate vector for a given dimension
    #[must_use]
    pub fn generate_coordinate_vector(grid: &Grid, dim: GridDimension) -> Array1<f64> {
        grid.coordinates(dim).collect()
    }

    /// Generate x-coordinate vector
    #[must_use]
    pub fn generate_x_vector(grid: &Grid) -> Array1<f64> {
        Self::generate_coordinate_vector(grid, GridDimension::X)
    }

    /// Generate y-coordinate vector
    #[must_use]
    pub fn generate_y_vector(grid: &Grid) -> Array1<f64> {
        Self::generate_coordinate_vector(grid, GridDimension::Y)
    }

    /// Generate z-coordinate vector
    #[must_use]
    pub fn generate_z_vector(grid: &Grid) -> Array1<f64> {
        Self::generate_coordinate_vector(grid, GridDimension::Z)
    }

    /// Generate 3D coordinate arrays with one allocation per component.
    ///
    /// # Panics
    ///
    /// Panics if the grid shape exceeds addressable array storage.
    #[must_use]
    pub fn generate_coordinate_arrays(grid: &Grid) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
        let mut x_coords = grid.array_zeros();
        let mut y_coords = grid.array_zeros();
        let mut z_coords = grid.array_zeros();

        if grid.nx == 0 || grid.ny == 0 || grid.nz == 0 {
            return (x_coords, y_coords, z_coords);
        }

        let plane_len = grid.ny * grid.nz;
        let xs = x_coords
            .as_slice_mut()
            .expect("new grid has contiguous storage");
        for (plane, x) in xs
            .chunks_exact_mut(plane_len)
            .zip(grid.coordinates(GridDimension::X))
        {
            plane.fill(x);
        }

        // Use the first plane and row as templates inside the output buffers.
        let ys = y_coords
            .as_slice_mut()
            .expect("new grid has contiguous storage");
        let (first_plane, other_planes) = ys.split_at_mut(plane_len);
        for (row, y) in first_plane
            .chunks_exact_mut(grid.nz)
            .zip(grid.coordinates(GridDimension::Y))
        {
            row.fill(y);
        }
        for plane in other_planes.chunks_exact_mut(plane_len) {
            plane.copy_from_slice(first_plane);
        }

        let zs = z_coords
            .as_slice_mut()
            .expect("new grid has contiguous storage");
        let (first_row, other_rows) = zs.split_at_mut(grid.nz);
        for (output, z) in first_row.iter_mut().zip(grid.coordinates(GridDimension::Z)) {
            *output = z;
        }
        for row in other_rows.chunks_exact_mut(grid.nz) {
            row.copy_from_slice(first_row);
        }

        (x_coords, y_coords, z_coords)
    }

    /// Locate the cell containing a physical position on a half-open grid.
    ///
    /// Each lower face belongs to the grid and each upper face is excluded.
    /// A nonfinite position or a grid with an unrepresentable axis has no cell.
    /// The exact rounded interior face belongs to the higher-index cell.
    #[must_use]
    pub fn position_to_indices(
        grid: &Grid,
        x: f64,
        y: f64,
        z: f64,
    ) -> Option<(usize, usize, usize)> {
        grid.locate_cell::<false>([x, y, z])
    }

    /// Locate the nearest sample node, given a position in metres.
    #[must_use]
    pub fn position_to_nearest_indices(
        grid: &Grid,
        x: f64,
        y: f64,
        z: f64,
    ) -> Option<(usize, usize, usize)> {
        Self::position_to_nearest_indices_typed(grid, [x, y, z].map(Length::from_base))
    }

    /// Locate the nearest sample in a grid anchored at its first sample.
    ///
    /// Positions below the origin are outside the grid. Upper half-sample
    /// ties select the higher index, which is outside at the last sample.
    #[must_use]
    pub fn position_to_nearest_indices_typed(
        grid: &Grid,
        position: [Length<f64>; 3],
    ) -> Option<(usize, usize, usize)> {
        let sizes = [grid.nx, grid.ny, grid.nz];
        let origins = grid.origin.map(Length::from_base);
        let spacings = grid.spacing_typed();
        let nearest = |axis: usize| {
            let coordinate = position[axis];
            let origin = origins[axis];
            let spacing = spacings[axis];
            if coordinate < origin || *spacing.as_base() <= 0.0 || !spacing.as_base().is_finite() {
                return None;
            }
            let index = (coordinate - origin) / spacing;
            nearest_sample_index(sizes[axis], *index.as_base())
        };
        Some((nearest(0)?, nearest(1)?, nearest(2)?))
    }

    /// Return the physical position of a sample node, in metres.
    ///
    /// Index zero is the grid origin. Use [Self::position_to_nearest_indices]
    /// to map these sample positions back to indices.
    #[must_use]
    pub fn indices_to_position(
        grid: &Grid,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<(f64, f64, f64)> {
        let [x, y, z] = Self::indices_to_position_typed(grid, [i, j, k])?;
        Some((x.into_base(), y.into_base(), z.into_base()))
    }

    /// Return the Aequitas-typed sample position for indices in x, y, z order.
    #[must_use]
    pub fn indices_to_position_typed(grid: &Grid, indices: [usize; 3]) -> Option<[Length<f64>; 3]> {
        let [i, j, k] = indices;
        if i >= grid.nx || j >= grid.ny || k >= grid.nz {
            return None;
        }
        let (x, y, z) = grid.indices_to_coordinates(i, j, k);
        Some([x, y, z].map(Length::from_base))
    }

    /// Return the physical center of a cell, in metres.
    ///
    /// Use [Self::position_to_indices] to locate the cell containing this point.
    #[must_use]
    pub fn indices_to_cell_center(
        grid: &Grid,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<(f64, f64, f64)> {
        if i >= grid.nx || j >= grid.ny || k >= grid.nz {
            None
        } else {
            Some((
                sample_coordinate(
                    f64::from_count(i) + 0.5,
                    WorldPosition::from_base(grid.origin[0]),
                    AxisSpacing::from_base(grid.dx),
                )
                .base(),
                sample_coordinate(
                    f64::from_count(j) + 0.5,
                    WorldPosition::from_base(grid.origin[1]),
                    AxisSpacing::from_base(grid.dy),
                )
                .base(),
                sample_coordinate(
                    f64::from_count(k) + 0.5,
                    WorldPosition::from_base(grid.origin[2]),
                    AxisSpacing::from_base(grid.dz),
                )
                .base(),
            ))
        }
    }

    /// Check whether the position lies inside the half-open grid.
    #[must_use]
    pub fn is_position_in_bounds(grid: &Grid, x: f64, y: f64, z: f64) -> bool {
        grid.contains_position([x, y, z])
    }

    /// Generate centered coordinate vector for a given dimension
    #[must_use]
    pub fn generate_centered_coordinate_vector(grid: &Grid, dim: GridDimension) -> Array1<f64> {
        let (n, d, o) = match dim {
            GridDimension::X => (grid.nx, grid.dx, grid.origin[0]),
            GridDimension::Y => (grid.ny, grid.dy, grid.origin[1]),
            GridDimension::Z => (grid.nz, grid.dz, grid.origin[2]),
        };
        let length =
            *gaia_cartesian::uniform_displacement(n as f64, Length::from_base(d)).as_base();
        Array1::from_shape_fn([n], |[i]| {
            sample_coordinate(
                i as f64,
                WorldPosition::from_base(o),
                AxisSpacing::from_base(d),
            )
            .base()
                - length / 2.0
                + d / 2.0
        })
    }

    /// Generate 3D centered coordinate arrays
    #[must_use]
    pub fn generate_centered_coordinate_arrays(
        grid: &Grid,
    ) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
        let (nx, ny, nz) = grid.dimensions();
        let (dx, dy, dz) = grid.spacing();
        let origin = grid.origin;

        let (lx, ly, lz) = grid.physical_size();

        let mut x_coords = Array3::zeros([nx, ny, nz]);
        let mut y_coords = Array3::zeros([nx, ny, nz]);
        let mut z_coords = Array3::zeros([nx, ny, nz]);

        // Pre-compute 1-D centered coordinate vectors (O(n)) so the triple
        // loop only does array indexing, not repeated arithmetic.
        let x_off = -lx / 2.0 + dx / 2.0 + origin[0];
        let y_off = -ly / 2.0 + dy / 2.0 + origin[1];
        let z_off = -lz / 2.0 + dz / 2.0 + origin[2];
        let positions = |count, offset, spacing| {
            let origin = Length::from_base(offset);
            let spacing = Length::from_base(spacing);
            (0..count)
                .map(|index| {
                    uniform_position(
                        WorldPosition::from_length(origin),
                        AxisSpacing::from_length(spacing),
                        index as f64,
                    )
                    .base()
                })
                .collect::<Vec<_>>()
        };
        let xs = positions(nx, x_off, dx);
        let ys = positions(ny, y_off, dy);
        let zs = positions(nz, z_off, dz);

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    x_coords[[i, j, k]] = xs[i];
                    y_coords[[i, j, k]] = ys[j];
                    z_coords[[i, j, k]] = zs[k];
                }
            }
        }

        (x_coords, y_coords, z_coords)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_preserves_both_upper_face_policies() {
        let mut grid = Grid::new(3, 2, 1, 0.25, 0.5, 2.0).unwrap();
        grid.origin = [-1.0, 2.0, 3.0];

        for (point, expected) in [
            ([-1.0, 2.0, 3.0], Some((0, 0, 0))),
            ([-0.75, 2.5, 4.0], Some((1, 1, 0))),
            ([(-0.25_f64).next_down(), 2.5, 4.0], Some((2, 1, 0))),
            ([(-0.25_f64).next_up(), 2.5, 4.0], None),
            ([f64::NAN, 2.5, 4.0], None),
            ([-0.75, f64::INFINITY, 4.0], None),
        ] {
            let [x, y, z] = point;
            assert_eq!(grid.position_to_indices(x, y, z), expected, "{point:?}");
            assert_eq!(
                CoordinateSystem::position_to_indices(&grid, x, y, z),
                expected,
                "{point:?}"
            );
            assert_eq!(
                CoordinateSystem::is_position_in_bounds(&grid, x, y, z),
                expected.is_some(),
                "{point:?}"
            );
        }

        for [x, y, z] in [[-0.25, 2.5, 4.0], [-0.5, 3.0, 4.0], [-0.5, 2.5, 5.0]] {
            assert_eq!(grid.position_to_indices(x, y, z), Some((2, 1, 0)));
            assert_eq!(CoordinateSystem::position_to_indices(&grid, x, y, z), None);
            assert!(!CoordinateSystem::is_position_in_bounds(&grid, x, y, z));
        }
    }

    #[test]
    fn gaia_lookup_matches_rounded_faces_after_origin_changes() {
        let mut grid = Grid::new(44, 2, 1, 0.1, 0.5, 1.0).unwrap();
        for origin in [-0.3, 10.25] {
            grid.origin[0] = origin;
            let (face, _, _) = grid.indices_to_coordinates(43, 0, 0);
            assert_eq!(
                grid.position_to_indices(face.next_down(), 0.0, 0.0),
                Some((42, 0, 0))
            );
            assert_eq!(grid.position_to_indices(face, 0.0, 0.0), Some((43, 0, 0)));
            assert_eq!(
                CoordinateSystem::position_to_indices(&grid, face, 0.0, 0.0),
                Some((43, 0, 0))
            );
        }
        grid.origin[0] = f64::MAX;
        assert_eq!(grid.position_to_indices(f64::MAX, 0.0, 0.0), None);
        assert!(!CoordinateSystem::is_position_in_bounds(
            &grid,
            f64::MAX,
            0.0,
            0.0
        ));
    }

    #[test]
    fn typed_nearest_lookup_preserves_its_sample_boundaries() {
        use aequitas::systems::si::units::Millimeter;

        let mut grid = Grid::new(3, 2, 1, 0.25, 0.5, 0.125).unwrap();
        grid.origin = [-1.0, 0.5, 2.0];
        let centre = [-875.0, 500.0, 2000.0].map(Length::from_unit::<Millimeter>);
        assert_eq!(
            CoordinateSystem::position_to_nearest_indices_typed(&grid, centre),
            Some((1, 0, 0))
        );
        for x in [(-1.0_f64).next_down(), -0.375, f64::NAN] {
            assert_eq!(
                CoordinateSystem::position_to_nearest_indices(&grid, x, 0.5, 2.0),
                None
            );
        }
    }

    #[test]
    fn node_and_cell_positions_round_trip_through_their_matching_lookups() {
        let mut grid = Grid::new(3, 2, 1, 0.25, 0.5, 0.125).expect("valid grid");
        grid.origin = [-1.0, 0.5, 2.0];

        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    let indices = (i, j, k);
                    let (x, y, z) = CoordinateSystem::indices_to_position(&grid, i, j, k).unwrap();
                    assert_eq!((x, y, z), grid.indices_to_coordinates(i, j, k));
                    assert_eq!(
                        CoordinateSystem::position_to_nearest_indices(&grid, x, y, z),
                        Some(indices)
                    );
                    let point = CoordinateSystem::indices_to_position_typed(&grid, [i, j, k])
                        .expect("valid node");
                    assert_eq!(
                        CoordinateSystem::position_to_nearest_indices_typed(&grid, point),
                        Some(indices)
                    );

                    let (x, y, z) =
                        CoordinateSystem::indices_to_cell_center(&grid, i, j, k).unwrap();
                    assert_eq!(
                        CoordinateSystem::position_to_indices(&grid, x, y, z),
                        Some(indices)
                    );
                }
            }
        }

        assert_eq!(CoordinateSystem::indices_to_position(&grid, 0, 0, 1), None);
        assert_eq!(
            CoordinateSystem::indices_to_cell_center(&grid, 0, 0, 1),
            None
        );
    }

    #[test]
    fn centered_arrays_preserve_separate_rounding_on_each_axis() {
        let mut grid = Grid::new(4, 3, 2, 0.13, 0.21, 0.37).expect("valid grid");
        grid.origin = [2.4, -1.1, 0.4];
        let (x, y, z) = CoordinateSystem::generate_centered_coordinate_arrays(&grid);
        let shape = [4, 3, 2];
        let spacing = [0.13, 0.21, 0.37];
        for index in [[0, 0, 0], [3, 2, 1], [1, 2, 0]] {
            let expected: [f64; 3] = core::array::from_fn(|axis| {
                let dx = spacing[axis];
                let offset = -(shape[axis] as f64 * dx) / 2.0 + dx / 2.0 + grid.origin[axis];
                offset + index[axis] as f64 * dx
            });
            assert_eq!(
                [x[index], y[index], z[index]].map(f64::to_bits),
                expected.map(f64::to_bits)
            );
        }
    }

    #[test]
    fn generated_coordinates_use_the_grid_axis_iterator() {
        let mut grid = Grid::new(3, 2, 1, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [0.15, -0.3, 1.25];

        let xs = CoordinateSystem::generate_x_vector(&grid);
        let ys = CoordinateSystem::generate_y_vector(&grid);
        let zs = CoordinateSystem::generate_z_vector(&grid);
        let (x, y, z) = CoordinateSystem::generate_coordinate_arrays(&grid);
        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    let (px, py, pz) = grid.indices_to_coordinates(i, j, k);
                    assert_eq!([x[[i, j, k]], y[[i, j, k]], z[[i, j, k]]], [px, py, pz]);
                    assert_eq!([xs[[i]], ys[[j]], zs[[k]]], [px, py, pz]);
                }
            }
        }
    }
}
