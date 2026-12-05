//! Initial pressure computation for photoacoustic imaging.
//!
//! ## Mathematical Foundation
//!
//! ### Photoacoustic Pressure Generation Theorem
//!
//! The initial pressure distribution is given by:
//!
//! ```text
//! p₀(r) = Γ · μₐ(r,λ) · Φ(r,λ)
//! ```
//!
//! Where:
//! - `p₀`: Initial pressure (Pa)
//! - `Γ`: Grüneisen parameter (thermoelastic efficiency) (dimensionless)
//! - `μₐ`: Optical absorption coefficient (m^-1)
//! - `Φ`: Optical fluence (J/m^2)
//! - `λ`: Wavelength (nm)
//!
//! The Grüneisen parameter Γ is a thermodynamic property of the medium and
//! does not depend on the illumination wavelength; wavelength enters only
//! through `μₐ(r,λ)` and `Φ(r,λ)`.
//!
//! ## References
//!
//! - Wang et al. (2009): "Photoacoustic tomography: in vivo imaging from organelles to organs"
//! - Xu & Wang (2006): "Photoacoustic imaging in biomedicine"

use kwavers_core::constants::thermodynamic::GRUNEISEN_WATER_20C;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_imaging::photoacoustic::InitialPressure;
use kwavers_medium::properties::OpticalPropertyData;
use leto::Array3;
use leto::Array3 as NdArray3;

/// Compute initial pressure distribution from optical absorption.
///
/// Implements the photoacoustic generation theorem: p₀(r) = Γ · μₐ(r) · Φ(r)
///
/// The `_wavelengths` argument is retained for interface compatibility with
/// the multi-wavelength path; it does not affect the result, because Γ is a
/// property of the medium and not of the illumination wavelength (#1369).
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn compute_initial_pressure(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence: &Array3<f64>,
    gruneisen_parameters: &[f64],
    _wavelengths: &[f64],
) -> KwaversResult<InitialPressure> {
    let (nx, ny, nz) = grid.dimensions();
    let mut pressure = Array3::zeros([nx, ny, nz]);
    let mut max_pressure: f64 = 0.0;

    let gruneisen_parameter = gruneisen_parameters
        .first()
        .copied()
        .unwrap_or(GRUNEISEN_WATER_20C);

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let props = &optical_properties[[i, j, k]];
                let local_pressure =
                    gruneisen_parameter * props.absorption_coefficient() * fluence[[i, j, k]];
                pressure[[i, j, k]] = local_pressure;
                max_pressure = max_pressure.max(local_pressure);
            }
        }
    }

    Ok(InitialPressure {
        pressure,
        max_pressure,
        fluence: fluence.clone(),
    })
}

/// Compute multi-wavelength initial pressure distributions.
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn compute_multi_wavelength_pressure(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence_fields: &[Array3<f64>],
    gruneisen_parameters: &[f64],
    wavelengths: &[f64],
) -> KwaversResult<Vec<InitialPressure>> {
    fluence_fields
        .iter()
        .enumerate()
        .map(|(idx, fluence)| {
            let gruneisen = gruneisen_parameters
                .get(idx)
                .copied()
                .unwrap_or(GRUNEISEN_WATER_20C);
            let wavelength = wavelengths.get(idx).copied().unwrap_or(750.0);
            compute_initial_pressure(
                grid,
                optical_properties,
                fluence,
                &[gruneisen],
                &[wavelength],
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_medium::properties::OpticalPropertyData;

    /// Regression test for #1369: the Grüneisen parameter is a property of
    /// the medium, not of the illumination wavelength. With μₐ, Φ, and Γ
    /// held fixed, the initial pressure must be identical at wavelengths on
    /// both sides of the removed s(λ) breakpoints (600/800 nm). The pre-fix
    /// code scaled the pressure by s(500) = 1.0, s(750) = 0.825, and
    /// s(900) = 0.78, so this fails on the pre-fix implementation.
    #[test]
    fn initial_pressure_is_independent_of_wavelength() {
        let grid = Grid::new(4, 3, 2, 0.001, 0.001, 0.001).unwrap();
        let optical_properties = NdArray3::from_elem([4, 3, 2], OpticalPropertyData::soft_tissue());
        let fluence = Array3::from_elem([4, 3, 2], 1e6);
        let gruneisen = [0.2];

        let reference =
            compute_initial_pressure(&grid, &optical_properties, &fluence, &gruneisen, &[500.0])
                .unwrap();
        assert!(reference.max_pressure > 0.0);

        for wavelength in [750.0, 900.0] {
            let result = compute_initial_pressure(
                &grid,
                &optical_properties,
                &fluence,
                &gruneisen,
                &[wavelength],
            )
            .unwrap();
            assert_eq!(
                result.pressure, reference.pressure,
                "initial pressure must not depend on wavelength (λ = {wavelength} nm)"
            );
            assert_eq!(result.max_pressure, reference.max_pressure);
        }
    }
}
