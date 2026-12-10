//! General-purpose factory for heterogeneous media creation from arrays
//!
//! **Factory Pattern**: Enables creation from NumPy arrays for k-Wave compatibility
//! **k-Wave Parity**: Direct equivalent to k-Wave's medium struct with spatially varying properties

mod elastic;
mod layered;
#[cfg(test)]
mod tests;

use crate::absorption::power_law::{
    np_m_to_power_law_db_cm, reference_loss_from_decibels_per_centimetre,
};
use crate::heterogeneous::core::HeterogeneousMedium;
use crate::heterogeneous::rasterizer::{rasterize_height_map, RasterErrorReport, RasterMaterial};
use crate::heterogeneous::AbsorptionField;
use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;
use kwavers_core::constants::thermodynamic::ROOM_TEMPERATURE_K;
use kwavers_core::constants::REFERENCE_FREQUENCY_HZ;
use kwavers_core::traversal::zip_mut_indexed;
use kwavers_grid::Grid;
use leto::{Array2, Array3};

/// Factory for creating heterogeneous media from arrays or functions
///
/// **Design Principle**: Single responsibility for array-based initialization
/// **k-Wave Compatibility**: Matches k-Wave's medium creation patterns
#[derive(Debug)]
pub struct HeterogeneousFactory;

/// Function type for spatially varying properties
pub type PropertyFunction = Box<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

impl HeterogeneousFactory {
    /// Create a heterogeneous medium from pre-existing 3D arrays.
    ///
    /// **k-Wave Equivalent**: `medium.sound_speed = c_array; medium.density = rho_array;`
    ///
    /// # Arguments
    /// * `sound_speed`          - 3D array of sound speeds (m/s)
    /// * `density`              - 3D array of densities [kg/m³]
    /// * `absorption`           - Optional 3D array of α₀ [dB/(MHz^y cm)];
    ///   converted to Np/m on store (storage convention in `crate::core`)
    /// * `alpha_power`          - Optional 3D array of power-law exponent y (default 1.0)
    /// * `nonlinearity`         - Optional 3D array of B/A parameters
    /// * `reference_frequency`  - Reference frequency for absorption (Hz)
    ///
    /// # Errors
    /// Returns an error if any array shape does not match `sound_speed`.
    pub fn from_arrays(
        sound_speed: Array3<f64>,
        density: Array3<f64>,
        absorption: Option<Array3<f64>>,
        alpha_power: Option<Array3<f64>>,
        nonlinearity: Option<Array3<f64>>,
        reference_frequency: f64,
    ) -> Result<HeterogeneousMedium, String> {
        let shape = sound_speed.shape();
        let (nx, ny, nz) = (shape[0], shape[1], shape[2]);

        macro_rules! check_shape {
            ($arr:expr, $name:expr) => {
                if $arr.shape() != shape {
                    return Err(format!(
                        "{} shape {:?} doesn't match sound_speed shape {:?}",
                        $name,
                        $arr.shape(),
                        shape
                    ));
                }
            };
        }
        check_shape!(density, "density");

        // Caller contract stays dB α₀; storage is Np/m (storage convention in
        // `crate::core`).
        let absorption = absorption
            .map(|mut values| {
                values.iter_mut().for_each(|value| {
                    *value = reference_loss_from_decibels_per_centimetre(*value).into_base();
                });
                values
            })
            .unwrap_or_else(|| Array3::zeros([nx, ny, nz]));
        let alpha_power = alpha_power.unwrap_or_else(|| Array3::from_elem([nx, ny, nz], 1.0));
        let nonlinearity = nonlinearity.unwrap_or_else(|| Array3::zeros([nx, ny, nz]));

        check_shape!(absorption, "absorption");
        check_shape!(alpha_power, "alpha_power");
        check_shape!(nonlinearity, "nonlinearity");

        Ok(HeterogeneousMedium {
            use_trilinear_interpolation: true,
            density,
            sound_speed,
            viscosity: Array3::zeros([nx, ny, nz]),
            surface_tension: Array3::zeros([nx, ny, nz]),
            ambient_pressure: ATMOSPHERIC_PRESSURE,
            vapor_pressure: Array3::zeros([nx, ny, nz]),
            polytropic_index: Array3::zeros([nx, ny, nz]),
            specific_heat: Array3::zeros([nx, ny, nz]),
            thermal_conductivity: Array3::zeros([nx, ny, nz]),
            thermal_expansion: Array3::zeros([nx, ny, nz]),
            gas_diffusion_coeff: Array3::zeros([nx, ny, nz]),
            thermal_diffusivity: Array3::zeros([nx, ny, nz]),
            mu_a: Array3::zeros([nx, ny, nz]),
            mu_s_prime: Array3::zeros([nx, ny, nz]),
            temperature: Array3::from_elem([nx, ny, nz], ROOM_TEMPERATURE_K),
            bubble_radius: Array3::zeros([nx, ny, nz]),
            bubble_velocity: Array3::zeros([nx, ny, nz]),

            delta: Array3::zeros([nx, ny, nz]),
            b_a: nonlinearity.clone(),
            absorption: AbsorptionField::from_base(absorption),
            alpha_power: AbsorptionField::from_base(alpha_power),
            absorption_fraction: AbsorptionField::from_base(Array3::from_elem([nx, ny, nz], 1.0)),
            nonlinearity,
            shear_sound_speed: Array3::zeros([nx, ny, nz]),
            shear_viscosity_coeff: Array3::zeros([nx, ny, nz]),
            bulk_viscosity_coeff: Array3::zeros([nx, ny, nz]),
            lame_lambda: Array3::zeros([nx, ny, nz]),
            lame_mu: Array3::zeros([nx, ny, nz]),
            reference_frequency: aequitas::systems::si::quantities::Frequency::from_base(
                reference_frequency,
            ),
        })
    }

    /// Create a heterogeneous medium from spatial functions
    ///
    /// **k-Wave Equivalent**: Defining medium properties as functions of position
    ///
    /// # Arguments
    /// * `grid` - Computational grid defining the domain
    /// * `sound_speed_fn` - Function f(x, y, z) -> sound speed (m/s)
    /// * `density_fn` - Function f(x, y, z) -> density [kg/m³]
    /// * `absorption_fn` - Optional function f(x, y, z) -> absorption [dB/(MHz·cm)];
    ///   converted to Np/m on store (storage convention in `crate::core`)
    /// * `nonlinearity_fn` - Optional function f(x, y, z) -> B/A parameter
    /// * `reference_frequency` - Reference frequency for absorption (Hz)
    /// * `alpha_power_fn` - Optional function y(x,y,z) → power-law exponent (default 1.0)
    ///
    /// # Returns
    /// * `HeterogeneousMedium` with properties evaluated at grid points.
    #[must_use]
    pub fn from_functions<F1, F2>(
        grid: &Grid,
        sound_speed_fn: F1,
        density_fn: F2,
        absorption_fn: Option<PropertyFunction>,
        alpha_power_fn: Option<PropertyFunction>,
        nonlinearity_fn: Option<PropertyFunction>,
        reference_frequency: f64,
    ) -> HeterogeneousMedium
    where
        F1: Fn(f64, f64, f64) -> f64 + Send + Sync,
        F2: Fn(f64, f64, f64) -> f64 + Send + Sync,
    {
        let (nx, ny, nz) = grid.dimensions();

        let mut sound_speed = grid.array_zeros();
        let mut density = grid.array_zeros();
        let mut absorption = grid.array_zeros();
        let mut alpha_power = grid.array_fill(1.0_f64);
        let mut nonlinearity = grid.array_zeros();

        // Coordinate tables computed once and shared across every fill below.
        let x: Vec<f64> = (0..nx)
            .map(|i| (i as f64).mul_add(grid.dx, grid.origin[0]))
            .collect();
        let y: Vec<f64> = (0..ny)
            .map(|j| (j as f64).mul_add(grid.dy, grid.origin[1]))
            .collect();
        let z: Vec<f64> = (0..nz)
            .map(|k| (k as f64).mul_add(grid.dz, grid.origin[2]))
            .collect();

        zip_mut_indexed(sound_speed.view_mut(), (), |[i, j, k], v, ()| {
            *v = sound_speed_fn(x[i], y[j], z[k]);
        });
        zip_mut_indexed(density.view_mut(), (), |[i, j, k], v, ()| {
            *v = density_fn(x[i], y[j], z[k]);
        });
        if let Some(ref abs_fn) = absorption_fn {
            // dB α₀ in, Np/m stored (storage convention in `crate::core`).
            zip_mut_indexed(absorption.view_mut(), (), |[i, j, k], v, ()| {
                *v = reference_loss_from_decibels_per_centimetre(abs_fn(x[i], y[j], z[k]))
                    .into_base();
            });
        }
        if let Some(ref yf) = alpha_power_fn {
            zip_mut_indexed(alpha_power.view_mut(), (), |[i, j, k], v, ()| {
                *v = yf(x[i], y[j], z[k]);
            });
        }
        if let Some(ref nl_fn) = nonlinearity_fn {
            zip_mut_indexed(nonlinearity.view_mut(), (), |[i, j, k], v, ()| {
                *v = nl_fn(x[i], y[j], z[k]);
            });
        }

        HeterogeneousMedium {
            use_trilinear_interpolation: true,
            density,
            sound_speed,
            viscosity: grid.array_zeros(),
            surface_tension: grid.array_zeros(),
            ambient_pressure: ATMOSPHERIC_PRESSURE,
            vapor_pressure: grid.array_zeros(),
            polytropic_index: grid.array_zeros(),
            specific_heat: grid.array_zeros(),
            thermal_conductivity: grid.array_zeros(),
            thermal_expansion: grid.array_zeros(),
            gas_diffusion_coeff: grid.array_zeros(),
            thermal_diffusivity: grid.array_zeros(),
            mu_a: grid.array_zeros(),
            mu_s_prime: grid.array_zeros(),
            temperature: grid.array_fill(ROOM_TEMPERATURE_K),
            bubble_radius: grid.array_zeros(),
            bubble_velocity: grid.array_zeros(),

            delta: grid.array_zeros(),
            b_a: nonlinearity.clone(),
            absorption: AbsorptionField::from_base(absorption),
            alpha_power: AbsorptionField::from_base(alpha_power),
            absorption_fraction: AbsorptionField::from_base(Array3::from_elem([nx, ny, nz], 1.0)),
            nonlinearity,
            shear_sound_speed: grid.array_zeros(),
            shear_viscosity_coeff: grid.array_zeros(),
            bulk_viscosity_coeff: grid.array_zeros(),
            lame_lambda: grid.array_zeros(),
            lame_mu: grid.array_zeros(),
            reference_frequency: aequitas::systems::si::quantities::Frequency::from_base(
                reference_frequency,
            ),
        }
    }

    /// Create a heterogeneous medium from a rasterized height map.
    ///
    /// The height map `h` (plate height above `base`, metres) is staircased
    /// into medium fields by [`rasterize_height_map`] and assembled here, so
    /// a phase plate or acoustic lens specified as a surface goes straight
    /// to a solver-ready medium. Absorption converts units on the way in:
    /// the rasterizer stores Np/m at 1 MHz while [`from_arrays`](Self::from_arrays)
    /// takes dB/(MHz^y·cm), so each cell converts through
    /// [`np_m_to_power_law_db_cm`] at [`REFERENCE_FREQUENCY_HZ`].
    ///
    /// Returns the medium together with the rasterizer's realized-vs-nominal
    /// surface error report.
    ///
    /// # Arguments
    /// * `h`                   - 2D array of plate heights above `base` (m)
    /// * `dx`                  - Isotropic cell size (m)
    /// * `nz`                  - Vertical cell count
    /// * `base`                - Pedestal height below the map (m)
    /// * `material`            - Plate/background materials and phase frequency
    ///
    /// # Errors
    /// Returns an error if the height map is invalid (see
    /// [`rasterize_height_map`]).
    ///
    /// ```rust
    /// use kwavers_medium::heterogeneous::{
    ///     HeterogeneousFactory, RasterLayer, RasterMaterial,
    /// };
    /// use leto::Array2;
    ///
    /// let layer = RasterLayer {
    ///     sound_speed: 1500.0,
    ///     density: 1000.0,
    ///     alpha0: 0.0,
    ///     alpha_power: 1.0,
    ///     nonlinearity: 0.0,
    /// };
    /// let material = RasterMaterial {
    ///     layer,
    ///     background: layer,
    ///     frequency_hz: 1.0e6,
    /// };
    /// let h = Array2::from_elem((1, 1), 0.0);
    /// let (medium, report) =
    ///     HeterogeneousFactory::from_height_map(&h, 0.001, 2, 0.0, &material)
    ///         .expect("uniform zero map is valid");
    /// assert_eq!(medium.sound_speed[[0, 0, 0]], 1500.0);
    /// assert_eq!(report.max_length, 0.0);
    /// ```
    pub fn from_height_map(
        h: &Array2<f64>,
        dx: f64,
        nz: usize,
        base: f64,
        material: &RasterMaterial,
    ) -> Result<(HeterogeneousMedium, RasterErrorReport), String> {
        let plate = rasterize_height_map(h, dx, nz, base, material).map_err(|e| e.to_string())?;
        let shape = plate.fields.c0.shape();
        let mut absorption_db = Array3::zeros([shape[0], shape[1], shape[2]]);
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    absorption_db[[i, j, k]] = np_m_to_power_law_db_cm(
                        plate.fields.alpha0[[i, j, k]],
                        REFERENCE_FREQUENCY_HZ,
                        plate.fields.alpha_power[[i, j, k]],
                    );
                }
            }
        }
        let medium = Self::from_arrays(
            plate.fields.c0,
            plate.fields.rho0,
            Some(absorption_db),
            Some(plate.fields.alpha_power),
            Some(plate.fields.nonlinearity),
            REFERENCE_FREQUENCY_HZ,
        )?;
        Ok((medium, plate.error))
    }
}
