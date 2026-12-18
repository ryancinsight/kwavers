//! Reference sound speed of a medium sampled on a grid (#1865).

use crate::core::{try_max_sound_speed_pointwise, CoreMedium};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::fft::kspace_reference_speed;

/// Reference sound speed `c_ref` of the κ-corrected k-space operator for
/// `medium` sampled cell by cell on `grid`, as
/// [`MaterialFields::sample`](crate::material_fields::MaterialFields::sample)
/// samples it: [`kspace_reference_speed`] of those samples, the maximum.
///
/// A solver that already holds the sampled `c0` passes it to
/// [`kspace_reference_speed`] directly; both give the same value for the same
/// medium, whatever the simulation type.
///
/// # Errors
///
/// Propagates a medium/grid validation error, or the refusal of
/// [`kspace_reference_speed`]: an empty grid or a non-finite or non-positive
/// sound speed in any cell.
pub fn reference_sound_speed<M: CoreMedium + ?Sized>(
    medium: &M,
    grid: &Grid,
) -> KwaversResult<f64> {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    if nx == 0 || ny == 0 || nz == 0 {
        return kspace_reference_speed(std::iter::empty::<f64>());
    }
    medium.validate(grid)?;
    if medium.is_homogeneous() {
        return kspace_reference_speed([medium.sound_speed(0, 0, 0).into_base()]);
    }
    try_max_sound_speed_pointwise(nx, ny, nz, |i, j, k| {
        medium.sound_speed(i, j, k).into_base()
    })
}

#[cfg(test)]
mod tests;
