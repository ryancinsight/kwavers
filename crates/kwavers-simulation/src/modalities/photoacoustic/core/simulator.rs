//! Core Photoacoustic Simulator — struct definition, construction, and optical methods.

use std::borrow::Cow;

use aequitas::systems::si::{
    quantities::{EnergyPerArea, Length},
    units::Nanometer,
};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_imaging::photoacoustic::{PhotoacousticParameters, TypedPhotoacousticParameters};
use kwavers_medium::properties::OpticalPropertyData;
use kwavers_medium::Medium;
use kwavers_solver::forward::fdtd::{FdtdConfig, FdtdSolver, KSpaceCorrectionMode};
use kwavers_source::GridSource;
use leto::Array3 as LetoArray3;
use leto::Array3;
use moirai_parallel::{map_collect_with, Adaptive};

use super::super::optics;

/// Photoacoustic Imaging Simulator
///
/// Main orchestrator for photoacoustic imaging simulations. Integrates optical diffusion,
/// acoustic wave propagation, and image reconstruction into a unified pipeline.
#[derive(Debug)]
pub struct PhotoacousticSimulator {
    /// Computational grid
    pub(super) grid: Grid,
    /// Simulation parameters
    pub(super) parameters: TypedPhotoacousticParameters,
    /// Optical properties field at the primary wavelength
    pub(super) optical_properties: Array3<OpticalPropertyData>,
    primary_wavelength: Length,
    /// FDTD acoustic wave solver
    pub(super) fdtd_solver: FdtdSolver,
}

impl PhotoacousticSimulator {
    /// Create new photoacoustic simulator
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn new(
        grid: Grid,
        parameters: PhotoacousticParameters,
        medium: &dyn Medium,
    ) -> KwaversResult<Self> {
        Self::new_typed(grid, parameters.try_into()?, medium)
    }

    /// Construct from canonical acquisition quantities.
    ///
    /// # Errors
    /// Rejects invalid configuration and propagates solver construction errors.
    pub fn new_typed(
        grid: Grid,
        parameters: TypedPhotoacousticParameters,
        medium: &dyn Medium,
    ) -> KwaversResult<Self> {
        parameters.validate()?;
        let primary_wavelength = parameters
            .wavelengths
            .first()
            .copied()
            .unwrap_or_else(|| Length::from_unit::<Nanometer>(optics::DEFAULT_OPTICAL_WAVELENGTH_NM));
        let optical_properties = optics::initialize_optical_properties_at_wavelength(
            &grid,
            primary_wavelength.in_unit::<Nanometer>(),
        )?;

        // Configure FDTD solver for photoacoustic wave propagation
        let dt = 1e-8;
        let nt = 100;

        let fdtd_config = FdtdConfig {
            // Lossless: photoacoustic reconstruction assumes a non-attenuating
            // forward model here.
            absorption: kwavers_solver::forward::fdtd::config::FdtdAbsorption::Lossless,
            spatial_order: 2,
            staggered_grid: true,
            cfl_factor: 0.3,
            subgridding: false,
            subgrid_factor: 2,
            enable_gpu_acceleration: false,
            enable_nonlinear: false,
            kspace_correction: KSpaceCorrectionMode::None,
            nt,
            dt,
            sensor_mask: None,
            geometry: Default::default(),
            ..Default::default()
        };

        let fdtd_solver = FdtdSolver::new(fdtd_config, &grid, medium, GridSource::default())?;

        Ok(Self {
            grid,
            parameters,
            optical_properties,
            primary_wavelength,
            fdtd_solver,
        })
    }

    /// Compute optical fluence distribution using diffusion approximation
    ///
    /// Solves the steady-state diffusion equation: ∇·(D∇Φ) - μₐΦ = -S
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_fluence(&self) -> KwaversResult<LetoArray3<f64>> {
        Ok(self.compute_fluence_typed()?.into_base())
    }

    /// Compute the primary-wavelength fluence with dimensional storage.
    ///
    /// # Errors
    /// Propagates optical-property and solver errors.
    pub fn compute_fluence_typed(&self) -> KwaversResult<EnergyPerArea<Array3<f64>>> {
        self.compute_fluence_at_typed_wavelength(self.primary_wavelength)
    }

    /// Compute optical fluence for a specific wavelength
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_fluence_at_wavelength(
        &self,
        wavelength_nm: f64,
    ) -> KwaversResult<LetoArray3<f64>> {
        Ok(self
            .compute_fluence_at_typed_wavelength(Length::from_unit::<Nanometer>(wavelength_nm))?
            .into_base())
    }

    /// Compute optical fluence at a typed wavelength.
    ///
    /// # Errors
    /// Propagates optical-property and solver errors.
    pub fn compute_fluence_at_typed_wavelength(
        &self,
        wavelength: Length,
    ) -> KwaversResult<EnergyPerArea<Array3<f64>>> {
        let optical_properties = self.optical_properties_at_wavelength(wavelength)?;
        optics::compute_fluence_typed(
            &self.grid,
            &optical_properties,
            self.parameters.laser_fluence,
        )
    }

    /// Compute fluence for all wavelengths in parallel
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_multi_wavelength_fluence(&self) -> KwaversResult<Vec<LetoArray3<f64>>> {
        Ok(self
            .compute_multi_wavelength_fluence_typed()?
            .into_iter()
            .map(EnergyPerArea::into_base)
            .collect())
    }

    /// Compute dimensional fluence fields in configured spectral order.
    ///
    /// # Errors
    /// Propagates the spectral optical-property and diffusion solver errors.
    pub fn compute_multi_wavelength_fluence_typed(
        &self,
    ) -> KwaversResult<Vec<EnergyPerArea<Array3<f64>>>> {
        map_collect_with::<Adaptive, _, _, _>(&self.parameters.wavelengths, |&wavelength| {
            self.compute_fluence_at_typed_wavelength(wavelength)
        })
        .into_iter()
        .collect()
    }

    pub(super) fn optical_properties_at_wavelength(
        &self,
        wavelength: Length,
    ) -> KwaversResult<Cow<'_, Array3<OpticalPropertyData>>> {
        if wavelength == self.primary_wavelength {
            Ok(Cow::Borrowed(&self.optical_properties))
        } else {
            optics::initialize_optical_properties_at_wavelength(
                &self.grid,
                wavelength.in_unit::<Nanometer>(),
            )
            .map(Cow::Owned)
        }
    }

    /// Get grid reference
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Get optical properties at the first configured wavelength, or at 750 nm by default.
    pub fn optical_properties(&self) -> &Array3<OpticalPropertyData> {
        &self.optical_properties
    }

    /// Get parameters reference
    pub fn parameters(&self) -> &TypedPhotoacousticParameters {
        &self.parameters
    }

    /// Validate against analytical solution
    ///
    /// Compares computed pressure with analytical photoacoustic generation formula
    /// at the center of the grid.
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn validate_analytical(&self) -> KwaversResult<f64> {
        let fluence = self.compute_fluence()?;
        let initial_pressure = self.compute_initial_pressure(&fluence)?;

        let center_i = self.grid.nx / 2;
        let center_j = self.grid.ny / 2;
        let center_k = self.grid.nz / 2;

        let computed_pressure = initial_pressure.pressure[[center_i, center_j, center_k]];
        let fluence_at_center = fluence[[center_i, center_j, center_k]];
        let props_at_center = &self.optical_properties[[center_i, center_j, center_k]];

        // Analytical pressure: p = Γ μ_a Φ
        let analytical_pressure = self.parameters.gruneisen.into_base()
            * props_at_center.absorption_coefficient()
            * fluence_at_center;

        let error = if analytical_pressure > 0.0 {
            ((computed_pressure - analytical_pressure) / analytical_pressure).abs()
        } else if computed_pressure == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };

        Ok(error)
    }
}
