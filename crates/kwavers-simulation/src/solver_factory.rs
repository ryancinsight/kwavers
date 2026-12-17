//! Simulation-owned concrete solver assembly.
//!
//! The solver layer owns selection policy over abstract descriptors. This module
//! owns concrete assembly because it is the orchestration boundary that binds
//! domain objects to numerical implementations.

use crate::solver_adapters::DgSimulationSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::{density_at, sound_speed_at, AcousticProperties, CoreMedium, Medium};
use kwavers_solver::config::{FftBackend, SolverConfiguration, SolverType};
use kwavers_solver::factory::SolverFactoryRegistry;
use kwavers_solver::forward::fdtd::FdtdConfig;
use kwavers_solver::forward::hybrid::config::HybridConfig;
use kwavers_solver::forward::pstd::config::{BoundaryConfig, KSpaceMethod};
use kwavers_solver::forward::pstd::{PSTDConfig, PSTDSolver};
use kwavers_solver::interface::factory::{
    FactoryConfiguration, FactoryGridParameters, FactoryMediumParameters,
};
use kwavers_solver::interface::Solver;
use kwavers_solver::{FdtdSolver, HybridSolver};
use kwavers_source::GridSource;

/// Concrete assembly boundary for simulation-driven solver creation.
#[derive(Debug, Default)]
pub struct SimulationSolverFactory;

#[derive(Debug)]
struct GridDescriptor<'a>(&'a Grid);

impl FactoryGridParameters for GridDescriptor<'_> {
    fn nx(&self) -> usize {
        self.0.nx
    }

    fn ny(&self) -> usize {
        self.0.ny
    }

    fn nz(&self) -> usize {
        self.0.nz
    }

    fn dx(&self) -> f64 {
        self.0.dx
    }

    fn dy(&self) -> f64 {
        self.0.dy
    }

    fn dz(&self) -> f64 {
        self.0.dz
    }
}

#[derive(Debug)]
struct MediumDescriptor<'a, M: Medium> {
    medium: &'a M,
    grid: &'a Grid,
}

impl<M: Medium> FactoryMediumParameters for MediumDescriptor<'_, M> {
    fn sound_speed(&self, x: f64, y: f64, z: f64) -> f64 {
        sound_speed_at(self.medium, x, y, z, self.grid).into_base()
    }

    fn density(&self, x: f64, y: f64, z: f64) -> f64 {
        density_at(self.medium, x, y, z, self.grid).into_base()
    }

    fn heterogeneity(&self) -> f64 {
        if CoreMedium::is_homogeneous(self.medium) {
            0.0
        } else {
            1.0
        }
    }

    fn absorption(&self, frequency: f64) -> f64 {
        AcousticProperties::absorption_coefficient(self.medium, 0.0, 0.0, 0.0, self.grid, frequency)
            .into_base()
    }
}

impl SimulationSolverFactory {
    /// Create a concrete solver for a simulation.
    /// # Errors
    /// - Returns [`KwaversError::FeatureNotAvailable`] if the precondition for a FeatureNotAvailable-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    pub fn create_solver<M: Medium>(
        solver_type: SolverType,
        config: SolverConfiguration,
        grid: &Grid,
        medium: &M,
    ) -> KwaversResult<Box<dyn Solver>> {
        let grid_descriptor = GridDescriptor(grid);
        let medium_descriptor = MediumDescriptor { medium, grid };
        SolverFactoryRegistry::validate_memory_budget(
            &grid_descriptor,
            &FactoryConfiguration::default(),
        )?;

        let selected_type = SolverFactoryRegistry::resolve_solver_type(
            solver_type,
            &grid_descriptor,
            &medium_descriptor,
        );

        match selected_type {
            SolverType::FDTD => {
                let mut solver = FdtdSolver::new(
                    fdtd_config_from(&config),
                    grid,
                    medium,
                    GridSource::default(),
                )?;
                // Hoist CPML configuration: apply absorbing boundary before
                // boxing so callers receive a fully configured `Box<dyn Solver>`
                // without needing to downcast to FdtdSolver.
                if let Some(ref abc) = config.absorbing_boundary {
                    solver.enable_cpml(abc.cpml.clone(), config.dt, abc.max_sound_speed)?;
                }
                Ok(Box::new(solver))
            }
            SolverType::PSTD => {
                match config.fft_backend {
                    FftBackend::Leto => {
                        let solver = PSTDSolver::new(
                            pstd_config_from(&config, KSpaceMethod::KSpaceFirstOrder),
                            grid.clone(),
                            medium,
                            GridSource::default(),
                        )?;
                        Ok(Box::new(solver))
                    }
                    #[cfg(feature = "gpu")]
                    FftBackend::Hephaestus => {
                        use crate::solver_adapters::GpuPstdSimulationAdapter;
                        Ok(Box::new(GpuPstdSimulationAdapter::new(
                            &config, grid, medium,
                        )?))
                    }
                    #[cfg(not(feature = "gpu"))]
                    FftBackend::Hephaestus => Err(KwaversError::FeatureNotAvailable(
                        "FftBackend::Hephaestus requires the `gpu` Cargo feature".to_owned(),
                    )),
                }
            }
            SolverType::KSpaceSecondOrder if config.fft_backend == FftBackend::Hephaestus => {
                Err(KwaversError::FeatureNotAvailable(
                    "KSpaceSecondOrder does not support FftBackend::Hephaestus; select SolverType::PSTD for the coupled first-order method"
                        .to_owned(),
                ))
            }
            SolverType::KSpaceSecondOrder => {
                if config.absorbing_boundary.is_some() {
                    return Err(KwaversError::FeatureNotAvailable(
                        "KSpaceSecondOrder requires a periodic domain (no absorbing boundary)"
                            .to_owned(),
                    ));
                }
                let solver = PSTDSolver::new(
                    pstd_config_from(&config, KSpaceMethod::KSpaceSecondOrder),
                    grid.clone(),
                    medium,
                    GridSource::default(),
                )?;
                Ok(Box::new(solver))
            }
            SolverType::Hybrid if config.fft_backend == FftBackend::Hephaestus => {
                Err(KwaversError::FeatureNotAvailable(
                    "Hybrid does not yet support FftBackend::Hephaestus".to_owned(),
                ))
            }
            SolverType::Hybrid => {
                let solver = HybridSolver::new(hybrid_config_from(&config), grid, medium)?;
                Ok(Box::new(solver))
            }
            SolverType::Auto => unreachable!("Auto solver type must be resolved before assembly"),
            SolverType::DiscontinuousGalerkin => {
                Ok(Box::new(DgSimulationSolver::new(&config, grid, medium)?))
            }
            SolverType::FEM => Err(KwaversError::FeatureNotAvailable(
                "Simulation factory cannot assemble FEM from Grid until a real Grid-to-TetrahedralMesh generator and frequency-domain source/boundary contract are available".to_owned(),
            )),
            _ => Err(KwaversError::FeatureNotAvailable(format!(
                "SolverType::{selected_type:?} not supported by SimulationSolverFactory"
            ))),
        }
    }
}

fn fdtd_config_from(config: &SolverConfiguration) -> FdtdConfig {
    FdtdConfig {
        spatial_order: config.spatial_order,
        cfl_factor: config.cfl,
        enable_gpu_acceleration: config.enable_gpu,
        nt: config.max_steps,
        dt: config.dt,
        ..FdtdConfig::default()
    }
}

fn pstd_config_from(config: &SolverConfiguration, kspace_method: KSpaceMethod) -> PSTDConfig {
    PSTDConfig {
        nt: config.max_steps,
        dt: config.dt,
        kspace_method,
        boundary: if kspace_method == KSpaceMethod::KSpaceSecondOrder {
            BoundaryConfig::None
        } else {
            BoundaryConfig::default()
        },
        ..PSTDConfig::default()
    }
}

fn hybrid_config_from(config: &SolverConfiguration) -> HybridConfig {
    HybridConfig {
        pstd_config: pstd_config_from(config, KSpaceMethod::KSpaceFirstOrder),
        fdtd_config: fdtd_config_from(config),
        validation: kwavers_solver::forward::hybrid::config::HybridValidationConfig {
            enable_validation: config.validation_mode,
            ..Default::default()
        },
        ..HybridConfig::default()
    }
}

#[cfg(test)]
mod tests;
