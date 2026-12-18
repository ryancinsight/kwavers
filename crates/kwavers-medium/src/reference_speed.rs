//! Reference sound speed of a medium sampled on a grid (#1865).

use crate::core::CoreMedium;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::fft::{finite_positive_maximum, kspace_reference_speed};

/// Reference sound speed `c_ref` of the κ-corrected k-space operator for
/// `medium` sampled cell by cell on `grid`, as
/// [`MaterialFields::sample`](crate::material_fields::MaterialFields::sample)
/// samples it: [`kspace_reference_speed`] of those samples, the maximum.
///
/// Every sampled density is checked too, by the same rule as
/// [`MaterialFields::reference_speed`](crate::material_fields::MaterialFields::reference_speed):
/// the medium accessors pass a non-finite or non-positive density through
/// rather than flooring it, and the solvers that construct through this
/// function (GPU PSTD, Westervelt, the cylindrical adapter, the Python
/// session) would otherwise take `1/ρ` of it.
///
/// A solver that already holds the sampled `c0` and `ρ₀` passes them to
/// [`MaterialFields::reference_speed`](crate::material_fields::MaterialFields::reference_speed);
/// both give the same value and the same refusals for the same medium.
///
/// # Errors
///
/// Propagates a medium/grid validation error, or refuses an empty grid, or a
/// non-finite or non-positive density or sound speed in any cell.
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
        return material_reference_speed(
            [medium.sound_speed(0, 0, 0).into_base()],
            [medium.density(0, 0, 0).into_base()],
        );
    }
    let cells =
        || (0..nz).flat_map(move |k| (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j, k))));
    material_reference_speed(
        cells().map(|(i, j, k)| medium.sound_speed(i, j, k).into_base()),
        cells().map(|(i, j, k)| medium.density(i, j, k).into_base()),
    )
}

/// The one construction check on a sampled medium (#1865): refuse any
/// non-finite or non-positive density, then return `c_ref = max(c0)` after
/// refusing any non-finite or non-positive sound speed.
///
/// [`reference_sound_speed`] (sampling a medium) and
/// [`MaterialFields::reference_speed`](crate::material_fields::MaterialFields::reference_speed)
/// (already-sampled arrays) both run it, so every acoustic solver refuses the
/// same cells by the same rule.
pub(crate) fn material_reference_speed<C, R>(sound_speed: C, density: R) -> KwaversResult<f64>
where
    C: IntoIterator,
    C::Item: Into<f64>,
    R: IntoIterator,
    R::Item: Into<f64>,
{
    finite_positive_maximum("density", density)?;
    kspace_reference_speed(sound_speed)
}

#[cfg(test)]
mod tests;
