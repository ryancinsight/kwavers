//! Reference sound speed of a medium sampled on a grid (#1865).

use crate::core::CoreMedium;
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
/// Propagates the refusal of [`kspace_reference_speed`]: an empty grid, or a
/// non-finite or non-positive sound speed in any cell.
pub fn reference_sound_speed<M: CoreMedium + ?Sized>(
    medium: &M,
    grid: &Grid,
) -> KwaversResult<f64> {
    if medium.is_homogeneous() {
        return kspace_reference_speed([medium.sound_speed(0, 0, 0).into_base()]);
    }
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    kspace_reference_speed((0..nz).flat_map(|k| {
        (0..ny).flat_map(move |j| (0..nx).map(move |i| medium.sound_speed(i, j, k).into_base()))
    }))
}

#[cfg(test)]
mod tests;
