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
//! - Wang & Hu (2012): "Photoacoustic tomography: in vivo imaging from organelles to organs"
//! - Xu & Wang (2006): "Photoacoustic imaging in biomedicine"

use aequitas::systems::si::quantities::{Dimensionless, EnergyPerArea, Pressure};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_imaging::photoacoustic::{
    resolve_medium_gruneisen, InitialPressure, TypedInitialPressure,
};
use kwavers_medium::properties::OpticalPropertyData;
use kwavers_physics::photoacoustics::pressure_from_fluence;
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
    let gamma = resolve_medium_gruneisen(gruneisen_parameters)?;
    compute_pressure_with_gamma(
        grid,
        optical_properties,
        EnergyPerArea::from_base(fluence),
        gamma,
    )
}

/// Compute initial pressure using typed fluence and one validated medium coefficient.
pub(in crate::modalities::photoacoustic) fn compute_pressure_with_gamma(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence: EnergyPerArea<&Array3<f64>>,
    gamma: Dimensionless,
) -> KwaversResult<InitialPressure> {
    let fluence = fluence.into_base();
    let (pressure, max_pressure) =
        compute_pressure_fields(grid, optical_properties, fluence, gamma)?;
    Ok(InitialPressure {
        pressure: pressure.into_base(),
        max_pressure: max_pressure.into_base(),
        fluence: fluence.clone(),
    })
}

/// Compute pressure while transferring ownership of the input fluence buffer.
pub(in crate::modalities::photoacoustic) fn compute_owned_pressure(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence: EnergyPerArea<Array3<f64>>,
    gamma: Dimensionless,
) -> KwaversResult<TypedInitialPressure> {
    let (pressure, max_pressure) =
        compute_pressure_fields(grid, optical_properties, fluence.as_base(), gamma)?;
    Ok(TypedInitialPressure {
        pressure,
        max_pressure,
        fluence,
    })
}

fn compute_pressure_fields(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence: &Array3<f64>,
    gamma: Dimensionless,
) -> KwaversResult<(Pressure<Array3<f64>>, Pressure)> {
    let (nx, ny, nz) = grid.dimensions();
    if optical_properties.shape() != [nx, ny, nz] || fluence.shape() != [nx, ny, nz] {
        return Err(KwaversError::InvalidInput(
            "optical and fluence fields must match the grid shape".into(),
        ));
    }
    let mut pressure = Array3::zeros([nx, ny, nz]);
    let mut max_pressure: f64 = 0.0;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let props = &optical_properties[[i, j, k]];
                let phi = fluence[[i, j, k]];
                if !phi.is_finite() || phi < 0.0 {
                    return Err(KwaversError::InvalidInput(
                        "fluence must be finite and nonnegative".into(),
                    ));
                }
                let absorption = (*props.optical_coefficients().absorption()).into_quantity();
                let local_pressure =
                    pressure_from_fluence(gamma, absorption, EnergyPerArea::from_base(phi))
                        .into_base();
                if !local_pressure.is_finite() {
                    return Err(KwaversError::InvalidInput(
                        "initial pressure is nonfinite".into(),
                    ));
                }
                pressure[[i, j, k]] = local_pressure;
                max_pressure = max_pressure.max(local_pressure);
            }
        }
    }
    Ok((
        Pressure::from_base(pressure),
        Pressure::from_base(max_pressure),
    ))
}

/// Compute initial pressures for supplied fluence fields using one fixed optical map.
/// Wavelength labels do not alter the supplied coefficients or medium Γ.
///
/// # Errors
/// Rejects invalid coefficients and incompatible or nonfinite fields.
pub fn compute_multi_wavelength_pressure(
    grid: &Grid,
    optical_properties: &NdArray3<OpticalPropertyData>,
    fluence_fields: &[Array3<f64>],
    gruneisen_parameters: &[f64],
    _wavelengths: &[f64],
) -> KwaversResult<Vec<InitialPressure>> {
    let gamma = resolve_medium_gruneisen(gruneisen_parameters)?;
    fluence_fields
        .iter()
        .map(|fluence| {
            compute_pressure_with_gamma(
                grid,
                optical_properties,
                EnergyPerArea::from_base(fluence),
                gamma,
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
