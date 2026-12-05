//! Optical Fluence Computation for Photoacoustic Imaging
//!
//! This module implements optical fluence distribution computation using the diffusion
//! approximation to the radiative transfer equation. The diffusion approximation is valid
//! in highly scattering media where the reduced scattering coefficient μₛ' >> μₐ.
//!
//! ## Mathematical Foundation
//!
//! The steady-state diffusion equation for optical fluence Φ(r):
//!
//! ```text
//! ∇·(D∇Φ) - μₐΦ = -S
//! ```
//!
//! Where:
//! - `D = 1/(3(μₐ + μₛ'))`: Diffusion coefficient (m)
//! - `μₐ`: Absorption coefficient [m⁻¹]
//! - `μₛ'`: Reduced scattering coefficient [m⁻¹]
//! - `S`: Source term [W/m³]
//!
//! ## Implementation
//!
//! The module provides:
//! - Tissue optical property initialization with heterogeneous structures
//! - Single-wavelength fluence computation
//! - Multi-wavelength parallel computation for spectroscopic imaging
//! - Integration with physics layer diffusion solver
//!
//! ## References
//!
//! - Arridge (1999): "Optical tomography in medical imaging"
//!   *Inverse Problems* 15(2), R41. DOI: 10.1088/0266-5611/15/2/022
//! - Wang & Wu (2007): "Biomedical Optics: Principles and Imaging"
//!   Wiley-Interscience. ISBN: 978-0-471-74304-0

use aequitas::systems::si::quantities::{EnergyPerArea, EnergyPerVolume, Length};
use hyperion::quantity::EnergyFluence;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_imaging::photoacoustic::PhotoacousticOpticalProperties;
use kwavers_medium::properties::OpticalPropertyData;
use kwavers_medium::Medium;
use kwavers_solver::forward::optical::diffusion::{
    DiffusionBoundaryCondition, DiffusionBoundaryConditions, DiffusionSolver, DiffusionSolverConfig,
};
use leto::Array3 as LetoArray3;
use leto::Array3;
use moirai_parallel::{map_collect_with, Adaptive};

pub(super) const DEFAULT_OPTICAL_WAVELENGTH_NM: f64 = 750.0;

/// Initialize the optical phantom at the 750 nm reference wavelength
///
/// Creates a heterogeneous optical property map with anatomically-inspired structures:
/// - Background: Soft tissue properties
/// - Cylindrical blood vessel (2mm diameter at [25mm, 25mm])
/// - Spherical tumor (5mm diameter at [20mm, 20mm, 15mm])
///
/// # Arguments
///
/// - `grid`: Computational grid defining spatial domain
/// - `_medium`: Acoustic medium (reserved for future coupling)
///
/// # Returns
///
/// 3D array of optical properties at each grid point
///
/// # Design Notes
///
/// This function creates a realistic test phantom for photoacoustic imaging validation.
/// In production systems, optical properties would be loaded from medical imaging data
/// or computed from tissue classification algorithms.
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn initialize_optical_properties(
    grid: &Grid,
    _medium: &dyn Medium,
) -> KwaversResult<Array3<OpticalPropertyData>> {
    initialize_optical_properties_at_wavelength(grid, DEFAULT_OPTICAL_WAVELENGTH_NM)
}

pub(super) fn initialize_optical_properties_at_wavelength(
    grid: &Grid,
    wavelength_nm: f64,
) -> KwaversResult<Array3<OpticalPropertyData>> {
    let (nx, ny, nz) = grid.dimensions();
    let background = PhotoacousticOpticalProperties::soft_tissue(wavelength_nm)?;
    let blood = PhotoacousticOpticalProperties::blood(wavelength_nm)?;
    let tumor = PhotoacousticOpticalProperties::tumor(wavelength_nm)?;
    let mut properties = Array3::from_elem((nx, ny, nz), background);

    // Add blood vessels and tumor regions
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let (x, y, z) = grid.coords(i, j, k);

                // Add cylindrical blood vessel aligned with z-axis
                let vessel_dist = (x - 0.025).hypot(y - 0.025);
                if vessel_dist < 0.002 {
                    // 2mm diameter vessel
                    properties[[i, j, k]] = blood;
                }

                // Add spherical tumor
                let tumor_dist = (z - 0.015)
                    .mul_add(z - 0.015, (y - 0.02).mul_add(y - 0.02, (x - 0.02).powi(2)))
                    .sqrt();
                if tumor_dist < 0.005 {
                    // 5mm diameter tumor
                    properties[[i, j, k]] = tumor;
                }
            }
        }
    }

    Ok(properties)
}

/// Compute optical fluence distribution using diffusion approximation
///
/// Solves the steady-state diffusion equation using finite-difference method
/// with appropriate boundary conditions for tissue-air interface.
///
/// # Arguments
///
/// - `grid`: Computational grid
/// - `optical_properties`: Spatial distribution of optical properties evaluated at the requested wavelength
/// - `laser_fluence`: Incident laser fluence at surface [J/m²]
/// - `_wavelength_nm`: Wavelength label in nanometers. The supplied coefficients determine the spectrum.
///
/// # Returns
///
/// Optical pulse fluence field Φ(r) in J/m².
///
/// # Implementation Details
///
/// - Top surface (z=0): Uniform illumination with extrapolated boundary condition
/// - Side surfaces: Zero-flux boundary conditions (symmetry)
/// - Bottom surface: Zero-flux boundary condition
/// - Convergence tolerance: 1e-6 relative error
/// - Maximum iterations: 10,000
///
/// # Physical Validity
///
/// The diffusion approximation is valid when:
/// - μₛ' >> μₐ (highly scattering medium)
/// - Distance from source > 1/μₛ' (far from boundaries)
/// - Valid for biological tissue in near-infrared (600-1000 nm)
/// # Errors
/// - Propagates errors returned by called functions.
///
pub fn compute_fluence_at_wavelength(
    grid: &Grid,
    optical_properties: &Array3<OpticalPropertyData>,
    laser_fluence: f64,
    _wavelength_nm: f64,
) -> KwaversResult<LetoArray3<f64>> {
    let incident = EnergyFluence::new(EnergyPerArea::from_base(laser_fluence))
        .map_err(|error| KwaversError::InvalidInput(error.to_string()))?;
    Ok(compute_fluence_typed(grid, optical_properties, incident)?.into_base())
}

/// Compute pulse fluence for an already spectrally evaluated optical map.
///
/// # Errors
/// Propagates diffusion-solver failures and rejects mismatched map shapes.
pub fn compute_fluence_typed(
    grid: &Grid,
    optical_properties: &Array3<OpticalPropertyData>,
    incident: EnergyFluence<f64>,
) -> KwaversResult<EnergyPerArea<LetoArray3<f64>>> {
    let (nx, ny, nz) = grid.dimensions();
    if optical_properties.shape() != [nx, ny, nz] {
        return Err(KwaversError::InvalidInput(format!(
            "Optical map shape {:?} does not match grid [{nx}, {ny}, {nz}]",
            optical_properties.shape()
        )));
    }

    // Configure diffusion solver with tissue-air boundary conditions
    let config = DiffusionSolverConfig {
        max_iterations: 10000,
        tolerance: 1e-6,
        boundary_parameter: 2.0, // Tissue-air interface (refractive index mismatch)
        boundary_conditions: Some(DiffusionBoundaryConditions {
            x_min: DiffusionBoundaryCondition::ZeroFlux,
            x_max: DiffusionBoundaryCondition::ZeroFlux,
            y_min: DiffusionBoundaryCondition::ZeroFlux,
            y_max: DiffusionBoundaryCondition::ZeroFlux,
            z_min: DiffusionBoundaryCondition::Extrapolated { a: 2.0 },
            z_max: DiffusionBoundaryCondition::ZeroFlux,
        }),
        verbose: false,
    };

    // Create diffusion solver
    let solver = DiffusionSolver::new(grid.clone(), optical_properties.clone(), config)?;

    // Create source term: uniform illumination from top surface (z=0)
    // Pulse-integrated source units: J/m³.
    let mut source = LetoArray3::zeros([nx, ny, nz]);

    // Top surface illumination (first layer in z)
    let source_strength: EnergyPerVolume = incident.into_quantity() / Length::from_base(grid.dz);
    for i in 0..nx {
        for j in 0..ny {
            source[[i, j, 0]] = source_strength.into_base();
        }
    }

    // Solve diffusion equation
    Ok(EnergyPerArea::from_base(solver.solve_leto(&source)?))
}

/// Compute fluence for all wavelengths in parallel
///
/// Uses the supplied optical property field for every wavelength. For a
/// wavelength-dependent phantom, use the simulator's spectral fluence method.
///
/// # Arguments
///
/// - `grid`: Computational grid
/// - `optical_properties`: Spatial distribution of optical properties
/// - `laser_fluence`: Incident laser fluence [J/m²]
/// - `wavelengths`: Vector of wavelengths in nanometers
///
/// # Returns
///
/// Vector of pulse fluence fields in J/m², one per wavelength.
///
/// # Performance
///
/// Parallel execution provides near-linear speedup on multi-core systems.
/// Memory usage scales linearly with number of wavelengths.
///
/// # Example
///
/// ```rust,no_run
/// # use kwavers_simulation::modalities::photoacoustic::optics::*;
/// # use kwavers_grid::Grid;
/// # use leto::Array3;
/// # use kwavers_medium::properties::OpticalPropertyData;
/// # fn main() -> kwavers_core::error::KwaversResult<()> {
/// # let grid = Grid::new(32, 32, 16, 0.001, 0.001, 0.001)?;
/// # let optical_properties = Array3::from_elem((32, 32, 16), OpticalPropertyData::soft_tissue());
/// let wavelengths = vec![700.0, 750.0, 800.0, 850.0]; // nm
/// let fluence_fields = compute_multi_wavelength_fluence(
///     &grid,
///     &optical_properties,
///     200.0, // J/m² (20 mJ/cm²)
///     &wavelengths,
/// )?;
/// assert_eq!(fluence_fields.len(), 4);
/// # Ok(())
/// # }
/// ```
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn compute_multi_wavelength_fluence(
    grid: &Grid,
    optical_properties: &Array3<OpticalPropertyData>,
    laser_fluence: f64,
    wavelengths: &[f64],
) -> KwaversResult<Vec<LetoArray3<f64>>> {
    // Parallel computation over wavelengths through the Atlas execution provider.
    let fluence_fields: Result<Vec<_>, _> =
        map_collect_with::<Adaptive, _, _, _>(wavelengths, |&wavelength| {
            compute_fluence_at_wavelength(grid, optical_properties, laser_fluence, wavelength)
        })
        .into_iter()
        .collect();

    fluence_fields
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
    use kwavers_medium::homogeneous::HomogeneousMedium;

    #[test]
    fn test_optical_property_initialization() {
        let grid = Grid::new(32, 32, 16, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.5,
            1.0,
            &grid,
        );

        let properties = initialize_optical_properties(&grid, &medium).unwrap();

        assert_eq!(properties.shape(), [32, 32, 16]);

        // Check that we have heterogeneous properties (not all the same)
        let first_val = properties[[0, 0, 0]].absorption_coefficient();
        let mut found_different = false;
        for val in properties.iter() {
            if (val.absorption_coefficient() - first_val).abs() > 1e-10 {
                found_different = true;
                break;
            }
        }
        assert!(found_different, "Expected heterogeneous optical properties");
    }

    #[test]
    fn test_fluence_computation_basic() {
        let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.5,
            1.0,
            &grid,
        );
        let properties = initialize_optical_properties(&grid, &medium).unwrap();

        let fluence = compute_fluence_at_wavelength(&grid, &properties, 1e6, 750.0).unwrap();

        assert_eq!(fluence.shape(), [16, 16, 8]);

        // Check that fluence decreases with depth (fundamental property)
        let surface_fluence = fluence[[8, 8, 0]];
        let deep_fluence = fluence[[8, 8, 7]];
        assert!(
            surface_fluence > deep_fluence,
            "Fluence should decrease with depth"
        );

        // Check physical validity (all values non-negative and finite)
        for &val in fluence.iter() {
            assert!(val >= 0.0, "Fluence must be non-negative");
            assert!(val.is_finite(), "Fluence must be finite");
        }
    }

    #[test]
    fn typed_fluence_matches_legacy_solver_and_rejects_invalid_input() {
        let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
        let properties = initialize_optical_properties_at_wavelength(&grid, 750.0).unwrap();
        let incident = EnergyFluence::new(EnergyPerArea::from_base(10.0)).unwrap();
        let typed = compute_fluence_typed(&grid, &properties, incident).unwrap();
        let legacy = compute_fluence_at_wavelength(&grid, &properties, 10.0, 750.0).unwrap();
        assert_eq!(typed.into_base(), legacy);

        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            let err = compute_fluence_at_wavelength(&grid, &properties, invalid, 750.0)
                .unwrap_err();
            assert!(matches!(err, KwaversError::InvalidInput(_)));
        }
        let wrong_shape = Array3::from_elem([4, 4, 4], OpticalPropertyData::soft_tissue());
        let err = compute_fluence_typed(&grid, &wrong_shape, incident).unwrap_err();
        assert!(matches!(
            err,
            KwaversError::InvalidInput(message) if message.contains("does not match grid")
        ));
    }

    #[test]
    fn test_multi_wavelength_fluence() {
        let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.5,
            1.0,
            &grid,
        );
        let properties = initialize_optical_properties(&grid, &medium).unwrap();

        let wavelengths = vec![700.0, 750.0, 800.0];
        let fluence_fields =
            compute_multi_wavelength_fluence(&grid, &properties, 1e6, &wavelengths).unwrap();

        assert_eq!(fluence_fields.len(), 3);
        for fluence in &fluence_fields {
            assert_eq!(fluence.shape(), [8, 8, 4]);
        }
    }
}
