//! Coordinate generation and position conversions
//!
//! This module handles physical coordinate generation and position-to-index conversions.

use crate::structure::{Grid, GridDimension};
use leto::{Array1, Array3};

/// Coordinate system operations
#[derive(Debug)]
pub struct CoordinateSystem;

impl CoordinateSystem {
    /// Generate coordinate vector for a given dimension
    #[must_use]
    pub fn generate_coordinate_vector(grid: &Grid, dim: GridDimension) -> Array1<f64> {
        let coordinates: Vec<_> = grid.coordinates(dim).collect();
        Array1::from_vec([coordinates.len()], coordinates)
            .expect("coordinate vector matches its length")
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

    /// Generate 3D coordinate arrays
    #[must_use]
    pub fn generate_coordinate_arrays(grid: &Grid) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
        let mut x_coords = grid.array_zeros();
        let mut y_coords = grid.array_zeros();
        let mut z_coords = grid.array_zeros();

        // Pre-compute 1-D coordinate vectors to avoid recomputing per-cell.
        let xs: Vec<_> = grid.coordinates(GridDimension::X).collect();
        let ys: Vec<_> = grid.coordinates(GridDimension::Y).collect();
        let zs: Vec<_> = grid.coordinates(GridDimension::Z).collect();

        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    x_coords[[i, j, k]] = xs[i];
                    y_coords[[i, j, k]] = ys[j];
                    z_coords[[i, j, k]] = zs[k];
                }
            }
        }

        (x_coords, y_coords, z_coords)
    }

    /// Locate the cell containing a physical position on a half-open grid.
    ///
    /// Each lower face belongs to the grid and each upper face is excluded.
    /// A nonfinite position has no cell.
    #[must_use]
    pub fn position_to_indices(
        grid: &Grid,
        x: f64,
        y: f64,
        z: f64,
    ) -> Option<(usize, usize, usize)> {
        grid.locate_cell::<false>([x, y, z])
    }

    /// Convert physical position to nearest grid indices
    #[must_use]
    pub fn position_to_nearest_indices(
        grid: &Grid,
        x: f64,
        y: f64,
        z: f64,
    ) -> Option<(usize, usize, usize)> {
        if x < grid.origin[0] || y < grid.origin[1] || z < grid.origin[2] {
            return None;
        }

        let i = ((x - grid.origin[0]) / grid.dx).round() as usize;
        let j = ((y - grid.origin[1]) / grid.dy).round() as usize;
        let k = ((z - grid.origin[2]) / grid.dz).round() as usize;

        if i >= grid.nx || j >= grid.ny || k >= grid.nz {
            None
        } else {
            Some((i, j, k))
        }
    }

    /// Convert grid indices to physical position (center of cell)
    #[must_use]
    pub fn indices_to_position(
        grid: &Grid,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<(f64, f64, f64)> {
        if i >= grid.nx || j >= grid.ny || k >= grid.nz {
            None
        } else {
            Some((
                (i as f64 + 0.5).mul_add(grid.dx, grid.origin[0]),
                (j as f64 + 0.5).mul_add(grid.dy, grid.origin[1]),
                (k as f64 + 0.5).mul_add(grid.dz, grid.origin[2]),
            ))
        }
    }

    /// Check whether the position lies inside the half-open grid.
    #[must_use]
    pub fn is_position_in_bounds(grid: &Grid, x: f64, y: f64, z: f64) -> bool {
        grid.contains_position::<false>([x, y, z])
    }

    /// Generate centered coordinate vector for a given dimension
    #[must_use]
    pub fn generate_centered_coordinate_vector(grid: &Grid, dim: GridDimension) -> Array1<f64> {
        let (n, d, o) = match dim {
            GridDimension::X => (grid.nx, grid.dx, grid.origin[0]),
            GridDimension::Y => (grid.ny, grid.dy, grid.origin[1]),
            GridDimension::Z => (grid.nz, grid.dz, grid.origin[2]),
        };
        let length = n as f64 * d;
        Array1::from_shape_fn([n], |[i]| (i as f64).mul_add(d, o) - length / 2.0 + d / 2.0)
    }

    /// Generate 3D centered coordinate arrays
    #[must_use]
    pub fn generate_centered_coordinate_arrays(
        grid: &Grid,
    ) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
        let (nx, ny, nz) = grid.dimensions();
        let (dx, dy, dz) = grid.spacing();
        let origin = grid.origin;

        let lx = nx as f64 * dx;
        let ly = ny as f64 * dy;
        let lz = nz as f64 * dz;

        let mut x_coords = Array3::zeros([nx, ny, nz]);
        let mut y_coords = Array3::zeros([nx, ny, nz]);
        let mut z_coords = Array3::zeros([nx, ny, nz]);

        // Pre-compute 1-D centered coordinate vectors (O(n)) so the triple
        // loop only does array indexing, not repeated arithmetic.
        let x_off = -lx / 2.0 + dx / 2.0 + origin[0];
        let y_off = -ly / 2.0 + dy / 2.0 + origin[1];
        let z_off = -lz / 2.0 + dz / 2.0 + origin[2];
        let xs: Vec<f64> = (0..nx).map(|i| i as f64 * dx + x_off).collect();
        let ys: Vec<f64> = (0..ny).map(|j| j as f64 * dy + y_off).collect();
        let zs: Vec<f64> = (0..nz).map(|k| k as f64 * dz + z_off).collect();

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
