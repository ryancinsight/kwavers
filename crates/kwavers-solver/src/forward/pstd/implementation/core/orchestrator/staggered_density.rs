//! Ambient density on the PSTD staggered velocity grids (#1566).

use kwavers_medium::MaterialFields;
use leto::Array3;

/// `ρ₀` at `x + Δx/2`, `y + Δy/2` and `z + Δz/2`, where the split-field PSTD
/// stores `u_x`, `u_y` and `u_z`.
///
/// The momentum update `u_α ← u_α − (Δt/ρ₀)·∂p/∂α` and the initial-value seed
/// `u_α = (Δt/2ρ₀)·∂p₀/∂α` are evaluated at the velocity's own staggered point,
/// so a heterogeneous medium needs the density interpolated there. k-Wave does
/// this with `rho0_sgx`, `rho0_sgy` and `rho0_sgz` (`kspaceFirstOrder3D`; Treeby
/// & Cox 2010, J. Biomed. Opt. 15(2) 021314, Eq. 8), built by
/// [`MaterialFields::staggered_density`]. A uniform medium's faces equal its
/// nodes to the bit, so the three arrays are stored only when the density
/// varies and the node field serves otherwise.
#[derive(Debug, Clone)]
pub(crate) struct StaggeredDensity {
    faces: Option<[Array3<f64>; 3]>,
}

impl StaggeredDensity {
    pub(crate) fn new(materials: &MaterialFields) -> Self {
        let faces = (!materials.has_uniform_density()).then(|| materials.staggered_density());
        Self { faces }
    }

    /// The density on velocity component `axis`'s grid (0 = x, 1 = y, 2 = z),
    /// falling back to the node density `rho0` for a uniform medium.
    pub(crate) fn face<'a>(&'a self, rho0: &'a Array3<f64>, axis: usize) -> &'a Array3<f64> {
        self.faces.as_ref().map_or(rho0, |faces| &faces[axis])
    }
}
