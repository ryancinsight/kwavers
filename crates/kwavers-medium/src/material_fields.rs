//! Per-cell sampling of a [`crate::Medium`]'s acoustic properties into dense fields.
//!
//! A wave solver reads medium properties once, at construction, and then runs
//! thousands of steps against the sampled arrays — the trait's per-point
//! accessors are far too slow for a hot loop. This is the single place that
//! sampling happens, so every solver sees the same property set and the same
//! unit conventions.
//!
//! The set is what a nonlinear absorbing acoustic medium is fully described by:
//! density, sound speed, power-law absorption (coefficient *and* exponent), and
//! the nonlinearity parameter `B/A`. Before this existed each solver sampled
//! the two properties it happened to need and recomputed the rest inline, which
//! is why the FDTD path had no absorption available to it at all.

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::fft::ReferenceSoundSpeed;
use leto::Array3;

use crate::{acoustic::AcousticProperties, CoreMedium};

/// Container for the acoustic properties a wave solver samples from a medium.
#[derive(Debug, Clone)]
pub struct GenericMaterialFields<T> {
    /// Ambient density `ρ₀` \[kg·m⁻³].
    pub rho0: T,
    /// Ambient sound speed `c₀` \[m·s⁻¹].
    pub c0: T,
    /// Power-law absorption prefactor `α₀` in Np·m⁻¹ at the 1 MHz reference —
    /// the SI quantity the medium trait reports. A solver forms the
    /// attenuation at its frequency by `α₀·(f/1 MHz)^y`; no dB conversion
    /// happens downstream.
    pub alpha0: T,
    /// Power-law absorption exponent `y` (dimensionless).
    pub alpha_power: T,
    /// Nonlinearity parameter `B/A` (dimensionless).
    pub nonlinearity: T,
}

pub type MaterialFields = GenericMaterialFields<Array3<f64>>;

impl MaterialFields {
    /// Create new zero-initialized material fields with given shape.
    ///
    /// `alpha_power` is initialized to zero like the rest; a zero exponent is
    /// not a physically meaningful medium, so callers either [`Self::sample`]
    /// a real medium or fill every field themselves.
    #[must_use]
    pub fn new(shape: (usize, usize, usize)) -> Self {
        Self {
            rho0: Array3::zeros(shape),
            c0: Array3::zeros(shape),
            alpha0: Array3::zeros(shape),
            alpha_power: Array3::zeros(shape),
            nonlinearity: Array3::zeros(shape),
        }
    }

    /// Sample every property from `medium` over `grid`, in one traversal.
    ///
    /// Point accessors are called once per cell per property. That is the cost
    /// of the trait boundary and it is paid once at construction; the
    /// alternative — each solver looping separately for the subset it wants —
    /// is what this replaces.
    ///
    /// A medium that reports [`CoreMedium::is_homogeneous`] is sampled once and
    /// broadcast, which turns `5·nx·ny·nz` virtual calls into five. On a 256³
    /// grid that is the difference between ~84 million dynamic dispatches at
    /// construction and none.
    #[must_use]
    pub fn sample<M>(medium: &M, grid: &Grid) -> Self
    where
        M: CoreMedium + AcousticProperties + ?Sized,
    {
        let shape = (grid.nx, grid.ny, grid.nz);
        if medium.is_homogeneous() {
            let (x, y, z) = grid.indices_to_coordinates(0, 0, 0);
            return Self {
                rho0: Array3::from_elem(shape, medium.density(0, 0, 0).into_base()),
                c0: Array3::from_elem(shape, medium.sound_speed(0, 0, 0).into_base()),
                alpha0: Array3::from_elem(
                    shape,
                    medium.alpha_coefficient(x, y, z, grid).into_base(),
                ),
                alpha_power: Array3::from_elem(shape, medium.alpha_power(x, y, z, grid)),
                nonlinearity: Array3::from_elem(shape, medium.nonlinearity(0, 0, 0).into_base()),
            };
        }

        let mut fields = Self::new(shape);
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                    let index = [i, j, k];
                    fields.rho0[index] = medium.density(i, j, k).into_base();
                    fields.c0[index] = medium.sound_speed(i, j, k).into_base();
                    fields.alpha0[index] = medium.alpha_coefficient(x, y, z, grid).into_base();
                    fields.alpha_power[index] = medium.alpha_power(x, y, z, grid);
                    fields.nonlinearity[index] = medium.nonlinearity(i, j, k).into_base();
                }
            }
        }
        fields
    }

    /// Reference sound speed `c_ref = max(c0)` of the sampled medium, after
    /// refusing any cell whose density or sound speed is non-finite or not
    /// positive.
    ///
    /// This is the one construction check every acoustic solver runs on its
    /// samples (#1865): the medium accessors pass such a cell through rather
    /// than flooring it, so a NaN density no longer becomes 1 kg/m³ and a NaN
    /// speed no longer becomes the slowest admissible one. The returned value
    /// is [`kwavers_math::fft::kspace_reference_speed`] of `c0`, the κ
    /// reference and stability `c_max` of FDTD and PSTD alike.
    ///
    /// # Errors
    ///
    /// [`kwavers_core::error::KwaversError::Config`] naming `density` or
    /// `sound_speed` for an empty field or a non-finite or non-positive cell.
    pub fn reference_speed(&self) -> KwaversResult<f64> {
        self.reference_speed_with(ReferenceSoundSpeed::Max)
    }

    /// [`Self::reference_speed`] under the reference-speed policy `policy`:
    /// the same density and sound-speed check, then `c_ref` of `c0` by
    /// [`ReferenceSoundSpeed::resolve`] (minimum, mean, maximum or a fixed
    /// speed).
    ///
    /// # Errors
    ///
    /// As [`Self::reference_speed`], and naming `reference_sound_speed` for a
    /// fixed speed that is not finite and positive.
    pub fn reference_speed_with(&self, policy: ReferenceSoundSpeed) -> KwaversResult<f64> {
        crate::reference_speed::material_reference_speed(
            policy,
            self.c0.iter().copied(),
            self.rho0.iter().copied(),
        )
    }

    /// `ρ₀c₀²` \[Pa] — the lossless bulk modulus, per cell.
    #[must_use]
    pub fn bulk_modulus(&self) -> Array3<f64> {
        self.rho0.zip_map(&self.c0, |rho, c| rho * c * c)
    }

    /// Ambient density on the three staggered velocity grids,
    /// `[ρ₀(x+Δx/2), ρ₀(y+Δy/2), ρ₀(z+Δz/2)]`.
    ///
    /// A first-order staggered scheme stores `u_α` half a cell along `α` from
    /// the pressure node, so its momentum update `∂u_α/∂t = −(1/ρ₀)∂p/∂α`
    /// needs `ρ₀` at that half-cell point, not at the node. Each face value is
    /// the linear interpolant `½(ρ₀[i] + ρ₀[i+1])`; the last face, which lies
    /// outside the sampled grid, keeps the node value. This is k-Wave's
    /// `rho0_sgx = interpn(x, y, z, rho0, x + dx/2, y, z, '*linear')` with the
    /// out-of-range `NaN` entries replaced by `rho0` (Treeby & Cox 2010,
    /// J. Biomed. Opt. 15(2) 021314, Eq. 8; k-Wave `kspaceFirstOrder3D`
    /// "interpolate density onto the staggered grids").
    ///
    /// A homogeneous medium's faces equal its nodes to the bit.
    #[must_use]
    pub fn staggered_density(&self) -> [Array3<f64>; 3] {
        let [nx, ny, nz] = self.rho0.shape();
        std::array::from_fn(|axis| {
            Array3::from_shape_fn((nx, ny, nz), |index| {
                staggered_face_density([nx, ny, nz], index, axis, |point| self.rho0[point])
            })
        })
    }

    /// `true` when every cell has the same ambient density, so the staggered
    /// densities of [`Self::staggered_density`] equal the node density and a
    /// solver need not store them separately.
    #[must_use]
    pub fn has_uniform_density(&self) -> bool {
        let mut values = self.rho0.iter();
        values
            .next()
            .is_none_or(|&first| values.all(|&rho| rho.to_bits() == first.to_bits()))
    }

    /// `true` when every cell has a zero absorption prefactor, i.e. the medium
    /// is lossless and an absorbing solver path would be wasted work.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        self.alpha0.iter().all(|&a| a == 0.0)
    }
}

/// Density halfway toward the next node of the selected velocity axis.
/// The terminal face and a singleton axis retain the node value. Callers
/// must provide an in-bounds index and an axis in 0..3.
///
/// # Panics
/// Panics for an axis outside 0..3.
#[inline]
#[must_use]
pub fn staggered_face_density(
    shape: [usize; 3],
    index: [usize; 3],
    axis: usize,
    mut density: impl FnMut([usize; 3]) -> f64,
) -> f64 {
    let mut neighbour = index;
    if index[axis] + 1 < shape[axis] {
        neighbour[axis] += 1;
    }
    let node = density(index);
    if neighbour == index {
        node
    } else {
        node.midpoint(density(neighbour))
    }
}

/// Optional cached densities on velocity faces. Uniform density aliases the
/// existing node tensor rather than allocating three additional tensors.
#[derive(Debug, Clone)]
pub struct StaggeredDensity<T> {
    faces: Option<[T; 3]>,
}

impl StaggeredDensity<Array3<f64>> {
    /// Prepare the immutable density coefficients for a sampled medium.
    #[must_use]
    pub fn new(materials: &MaterialFields) -> Self {
        let faces = (!materials.has_uniform_density()).then(|| materials.staggered_density());
        Self { faces }
    }
}

impl<T> StaggeredDensity<T> {
    /// The density for a velocity component, using nodes for uniform density.
    #[must_use]
    pub fn face<'a>(&'a self, rho0: &'a T, axis: usize) -> &'a T {
        self.faces.as_ref().map_or(rho0, |faces| &faces[axis])
    }
}

#[cfg(test)]
mod tests;
