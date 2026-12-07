//! Acoustic radiation force push-location detection.
//!
//! References:
//! - Bercoff et al. (2004). *Supersonic shear imaging*.
//! - Palmeri et al. (2008). *Quantifying hepatic shear modulus in vivo*.

use kwavers_grid::Grid;
use kwavers_physics::acoustics::imaging::modalities::elastography::displacement::DisplacementField;

/// Find push locations as local maxima in a displacement field.
///
/// # Algorithm
///
/// 1. Threshold = 30 % of the global maximum `|uz|`.
/// 2. For each interior voxel above threshold, accept it if no neighbour has
///    a larger `|uz|`. Singleton axes contribute their only plane to the search.
/// 3. Return the accepted voxel centres in physical coordinates.
///
/// Returns a `Vec<[f64; 3]>` of `[x, y, z]` coordinates in metres.
#[must_use]
pub fn find_push_locations(displacement: &DisplacementField, grid: &Grid) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = displacement.uz.shape();
    let mut locations = Vec::new();
    let threshold = displacement
        .uz
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max)
        * 0.3;
    let interior = |extent: usize| {
        if extent == 1 {
            0..1
        } else {
            1..extent.saturating_sub(1)
        }
    };
    let neighbours = |index: usize, extent: usize| index.saturating_sub(1)..(index + 2).min(extent);

    for i in interior(nx) {
        for j in interior(ny) {
            for k in interior(nz) {
                let val = displacement.uz[[i, j, k]].abs();
                if val <= threshold {
                    continue;
                }

                let has_larger_neighbour = neighbours(i, nx).any(|ii| {
                    neighbours(j, ny).any(|jj| {
                        neighbours(k, nz).any(|kk| displacement.uz[[ii, jj, kk]].abs() > val)
                    })
                });

                if !has_larger_neighbour {
                    let (x, y, z) = grid.coords(i, j, k);
                    locations.push([x, y, z]);
                }
            }
        }
    }

    locations
}
