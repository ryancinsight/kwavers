use super::{GridTopology, TopologyDimension};
use aequitas::systems::si::quantities::Length;
use gaia_cartesian::{
    nearest_sample_index_clamped, sample_coordinate, uniform_displacement, AxisSpacing,
    WorldPosition,
};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_math::fft::wavenumber_vec_positive_nyquist;
use leto::{Array1, Array2};
use std::f64::consts::PI;

/// Cylindrical grid topology for axisymmetric simulations
///
/// Maps 2D indices (i, j) to cylindrical coordinates (z, r).
///
/// # Coordinate Convention
///
/// - Index i → axial position z
/// - Index j → radial position r
/// - Implicit azimuthal symmetry (no φ dependence)
///
/// # Mathematical Properties
///
/// - Metric coefficient: r * dr * dz (area), 2π * r * dr * dz (volume)
/// - Singularity at r = 0 requires special handling
/// - Hankel transform for radial spectral methods
#[derive(Debug, Clone)]
pub struct CylindricalTopology {
    /// Number of grid points in axial (z) direction
    pub nz: usize,
    /// Number of grid points in radial (r) direction
    pub nr: usize,
    /// Grid spacing in axial direction (m)
    pub dz: f64,
    /// Grid spacing in radial direction (m)
    pub dr: f64,
    /// Axial origin offset (m)
    pub z0: f64,
    /// Radial origin (typically 0 for axis of symmetry)
    pub r0: f64,
    z_coords: Array1<f64>,
    r_coords: Array1<f64>,
    kz: Array1<f64>,
    kr: Array1<f64>,
}

impl CylindricalTopology {
    /// Create a new cylindrical topology
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(nz: usize, nr: usize, dz: f64, dr: f64) -> KwaversResult<Self> {
        Self::with_origin(nz, nr, dz, dr, 0.0, 0.0)
    }

    /// Create an axisymmetric grid with axial and radial Aequitas lengths.
    ///
    /// # Errors
    ///
    /// Returns the same dimension and spacing errors as [Self::with_origin].
    pub fn with_origin_typed(
        dimensions: [usize; 2],
        spacing: [Length<f64>; 2],
        origin: [Length<f64>; 2],
    ) -> KwaversResult<Self> {
        let [nz, nr] = dimensions;
        let [dz, dr] = spacing.map(|length| *length.as_base());
        let [z0, r0] = origin.map(|length| *length.as_base());
        Self::with_origin(nz, nr, dz, dr, z0, r0)
    }

    /// Create a cylindrical topology with custom origin
    /// # Errors
    /// - Returns `KwaversError::Config` if the precondition for a Config-class constraint is violated.
    /// # Panics
    /// - Panics if the internally constructed kz vector's length does not match nz;
    ///   the construction invariant guarantees it does (the vector is built from nz itself).
    ///
    pub fn with_origin(
        nz: usize,
        nr: usize,
        dz: f64,
        dr: f64,
        z0: f64,
        r0: f64,
    ) -> KwaversResult<Self> {
        if nz == 0 || nr == 0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "cylindrical grid dimensions".to_owned(),
                value: format!("nz={}, nr={}", nz, nr),
                constraint: "Must be positive".to_owned(),
            }));
        }

        if dz <= 0.0 || dr <= 0.0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "cylindrical grid spacing".to_owned(),
                value: format!("dz={}, dr={}", dz, dr),
                constraint: "Must be positive".to_owned(),
            }));
        }

        if !dz.is_finite() || !dr.is_finite() {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "cylindrical grid spacing".to_owned(),
                value: format!("dz={}, dr={}", dz, dr),
                constraint: "Must be finite".to_owned(),
            }));
        }

        let z_coords = Array1::from_shape_fn([nz], |[i]| {
            sample_coordinate(
                i as f64,
                WorldPosition::from_base(z0),
                AxisSpacing::from_base(dz),
            )
            .base()
        });
        let r_coords = Array1::from_shape_fn([nr], |[j]| {
            sample_coordinate(
                j as f64,
                WorldPosition::from_base(r0),
                AxisSpacing::from_base(dr),
            )
            .base()
        });
        let kz_vec = wavenumber_vec_positive_nyquist(nz, dz);
        let kz = Array1::from_vec([kz_vec.len()], kz_vec).expect("kz length matches nz");
        let kr = Self::compute_hankel_wavenumbers(nr, dr, r0);

        Ok(Self {
            nz,
            nr,
            dz,
            dr,
            z0,
            r0,
            z_coords,
            r_coords,
            kz,
            kr,
        })
    }

    /// Compute radial wavenumbers for discrete Hankel transform
    ///
    /// Uses zeros of J₀ Bessel function: j₀ₘ ≈ (m - 0.25) * π for large m.
    /// Wavenumbers are k_m = j₀ₘ / r_max.
    fn compute_hankel_wavenumbers(nr: usize, dr: f64, r0: f64) -> Array1<f64> {
        let r_max = sample_coordinate(
            nr as f64,
            WorldPosition::from_base(r0),
            AxisSpacing::from_base(dr),
        )
        .base();
        Array1::from_shape_fn([nr], |[m]| {
            if m == 0 {
                0.0
            } else {
                let j0m = (m as f64 - 0.25) * PI;
                j0m / r_max
            }
        })
    }

    /// Get axial coordinates array
    #[must_use]
    pub fn z_coordinates(&self) -> &Array1<f64> {
        &self.z_coords
    }

    /// Get radial coordinates array
    #[must_use]
    pub fn r_coordinates(&self) -> &Array1<f64> {
        &self.r_coords
    }

    /// Get axial wavenumbers
    #[must_use]
    pub fn kz_wavenumbers(&self) -> &Array1<f64> {
        &self.kz
    }

    /// Get radial wavenumbers (Hankel transform)
    #[must_use]
    pub fn kr_wavenumbers(&self) -> &Array1<f64> {
        &self.kr
    }

    #[inline]
    #[must_use]
    pub fn z_at(&self, i: usize) -> f64 {
        sample_coordinate(
            i as f64,
            WorldPosition::from_base(self.z0),
            AxisSpacing::from_base(self.dz),
        )
        .base()
    }

    #[inline]
    #[must_use]
    pub fn r_at(&self, j: usize) -> f64 {
        sample_coordinate(
            j as f64,
            WorldPosition::from_base(self.r0),
            AxisSpacing::from_base(self.dr),
        )
        .base()
    }

    #[inline]
    #[must_use]
    pub fn iz_for(&self, z: f64) -> usize {
        nearest_sample_index_clamped(self.nz, (z - self.z0) / self.dz).unwrap_or(0)
    }

    #[inline]
    #[must_use]
    pub fn ir_for(&self, r: f64) -> usize {
        nearest_sample_index_clamped(self.nr, (r - self.r0) / self.dr).unwrap_or(0)
    }

    #[inline]
    #[must_use]
    pub fn z_max(&self) -> f64 {
        self.z_at(self.nz - 1)
    }

    #[inline]
    #[must_use]
    pub fn r_max(&self) -> f64 {
        self.r_at(self.nr - 1)
    }

    /// Create 2D meshgrid of z coordinates
    #[must_use]
    pub fn z_mesh(&self) -> Array2<f64> {
        let mut mesh = Array2::zeros([self.nz, self.nr]);
        for i in 0..self.nz {
            let z = self.z_coords[i];
            for j in 0..self.nr {
                mesh[[i, j]] = z;
            }
        }
        mesh
    }

    /// Create 2D meshgrid of r coordinates
    #[must_use]
    pub fn r_mesh(&self) -> Array2<f64> {
        let mut mesh = Array2::zeros([self.nz, self.nr]);
        for i in 0..self.nz {
            for j in 0..self.nr {
                mesh[[i, j]] = self.r_coords[j];
            }
        }
        mesh
    }

    /// Calculate area element for integration: r * dr * dz
    ///
    /// At r = 0, the axis half-cell spans [0, dr/2], giving ∫₀^{dr/2} r dr = 0.125 * dr² * dz.
    #[must_use]
    pub fn area_element(&self, j: usize) -> f64 {
        let r = self.r_coords[j];
        if j == 0 && self.r0.abs() < 1e-15 {
            0.125 * self.dr * self.dr * self.dz
        } else {
            r * self.dr * self.dz
        }
    }

    /// Calculate volume of rotation for full 3D: 2π * r * dr * dz
    #[must_use]
    pub fn volume_element(&self, j: usize) -> f64 {
        TWO_PI * self.area_element(j)
    }
}

impl GridTopology for CylindricalTopology {
    fn dimensionality(&self) -> TopologyDimension {
        TopologyDimension::Two
    }

    fn size(&self) -> usize {
        self.nz * self.nr
    }

    fn dimensions(&self) -> [usize; 3] {
        [self.nz, self.nr, 1]
    }

    fn spacing(&self) -> [f64; 3] {
        [self.dz, self.dr, 0.0]
    }

    fn extents(&self) -> [f64; 3] {
        [
            *uniform_displacement((self.nz - 1) as f64, Length::from_base(self.dz)).as_base(),
            *uniform_displacement((self.nr - 1) as f64, Length::from_base(self.dr)).as_base(),
            0.0,
        ]
    }

    fn indices_to_coordinates(&self, indices: [usize; 3]) -> [f64; 3] {
        [self.z_at(indices[0]), self.r_at(indices[1]), 0.0]
    }

    fn coordinates_to_indices(&self, coords: [f64; 3]) -> Option<[usize; 3]> {
        let [z, r, _] = coords;
        if (self.z0..=self.z_max()).contains(&z) && (self.r0..=self.r_max()).contains(&r) {
            Some([self.iz_for(z), self.ir_for(r), 0])
        } else {
            None
        }
    }

    fn metric_coefficient(&self, indices: [usize; 3]) -> f64 {
        self.area_element(indices[1])
    }

    fn is_uniform(&self) -> bool {
        use crate::structure::GRID_SPACING_EQUALITY_EPSILON as EPSILON;
        (self.dz - self.dr).abs() < EPSILON
    }

    fn k_max(&self) -> f64 {
        let min_spacing = self.dz.min(self.dr);
        PI / min_spacing
    }

    fn create_field(&self) -> leto::Array3<f64> {
        leto::Array3::zeros([self.nz, self.nr, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Millimeter;

    #[test]
    fn translated_axisymmetric_grid_preserves_physical_endpoints_and_clamps() {
        let grid = CylindricalTopology::with_origin_typed(
            [44, 2],
            [100.0, 125.0].map(Length::from_unit::<Millimeter>),
            [-300.0, 500.0].map(Length::from_unit::<Millimeter>),
        )
        .unwrap();
        let [end, rim, _] = grid.indices_to_coordinates([43, 1, 0]);
        assert_eq!(
            grid.coordinates_to_indices([end, rim, 0.0]),
            Some([43, 1, 0])
        );
        assert_eq!(grid.coordinates_to_indices([end.next_up(), rim, 0.0]), None);
        assert_eq!(grid.coordinates_to_indices([f64::NAN, rim, 0.0]), None);
        assert_eq!(grid.iz_for(end.next_up()), 43);
        assert_eq!(grid.ir_for(0.0), 0);
    }
}
