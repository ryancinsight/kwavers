//! General-purpose factory for heterogeneous media creation from arrays
//!
//! **Factory Pattern**: Enables creation from NumPy arrays for k-Wave compatibility
//! **k-Wave Parity**: Direct equivalent to k-Wave's medium struct with spatially varying properties

mod elastic;
mod layered;
#[cfg(test)]
mod tests;

use crate::absorption::power_law::reference_loss_from_decibels_per_centimetre;
use crate::heterogeneous::core::HeterogeneousMedium;
use crate::heterogeneous::AbsorptionField;
use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;
use kwavers_core::constants::thermodynamic::ROOM_TEMPERATURE_K;
use kwavers_core::traversal::zip_mut_indexed;
use kwavers_grid::Grid;
use leto::Array3;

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
    /// A missing `alpha_power` array is filled with 1.0 in every voxel. A
    /// uniform exponent field selects the solver's single-exponent path;
    /// a varying one selects the per-voxel spectrum path.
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
    /// A missing `alpha_power_fn` leaves 1.0 in every voxel. A uniform
    /// exponent field selects the solver's single-exponent path; a varying
    /// one selects the per-voxel spectrum path.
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
}
