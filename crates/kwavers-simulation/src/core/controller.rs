//! `CoreSimulation` controller — orchestrates solver, sources, sensors, and medium.

use crate::solver_factory::SimulationSolverFactory;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_receiver::GridSensorSet;
use kwavers_solver::config::SolverConfiguration;
use kwavers_solver::feature::{FeatureManager, SolverFeature};
use kwavers_solver::interface::{FieldsSummary, ProgressReporter, ProgressUpdate, Solver};
use kwavers_source::Source;
use std::sync::Arc;

use super::source_adapter::ArcSourceAdapter;
use super::types::{CoreSimulationStatistics, SimulationResult};

/// Core simulation controller
pub struct CoreSimulation<'a, M: Medium> {
    pub(super) grid: Grid,
    pub(super) medium: &'a M,
    pub(super) sources: Vec<Arc<dyn Source>>,
    /// High-level sensor probe sets (grid-indexed), supporting multi-physics (acoustics + optics).
    pub(super) sensors: Vec<GridSensorSet>,
    pub(super) feature_manager: FeatureManager,
    pub(super) progress_reporter: Box<dyn ProgressReporter>,
    /// Solver configuration (determines which solver to use and how)
    pub(super) solver_config: SolverConfiguration,
    /// The instantiated solver (created on first run or explicit initialize)
    pub(super) solver: Option<Box<dyn Solver>>,
    /// Time step the live solver was initialized with, recorded by
    /// [`CoreSimulation::initialize`]. Once a solver exists, this — not a
    /// later `run` argument — is the step the solver actually advances by,
    /// and reported times are computed from it.
    pub(super) solver_dt: Option<f64>,
}

// Debug implementation for CoreSimulation
impl<'a, M: Medium + std::fmt::Debug> std::fmt::Debug for CoreSimulation<'a, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoreSimulation")
            .field("grid", &self.grid)
            .field("medium", &self.medium)
            .field("sources", &self.sources.len())
            .field("sensors", &self.sensors.len())
            .field("feature_manager", &self.feature_manager)
            .field("solver_config", &self.solver_config)
            .field("solver_initialized", &self.solver.is_some())
            .finish()
    }
}

impl<'a, M: Medium> CoreSimulation<'a, M> {
    /// Create a new core simulation
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(
        grid: Grid,
        medium: &'a M,
        sources: Vec<Arc<dyn Source>>,
        sensors: Vec<GridSensorSet>,
        progress_reporter: Box<dyn ProgressReporter>,
    ) -> KwaversResult<Self> {
        let feature_manager = FeatureManager::new();

        Ok(Self {
            grid,
            medium,
            sources,
            sensors,
            feature_manager,
            progress_reporter,
            solver_config: SolverConfiguration::default(),
            solver: None,
            solver_dt: None,
        })
    }

    /// Set the solver configuration (call before run)
    pub fn set_solver_config(&mut self, config: SolverConfiguration) {
        self.solver_config = config;
    }

    /// Initialize the simulation — creates the solver and prepares for execution
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn initialize(&mut self) -> KwaversResult<()> {
        self.progress_reporter.on_start(0, 0.0);

        // Create the solver via factory
        let mut solver = SimulationSolverFactory::create_solver(
            self.solver_config.solver_type,
            self.solver_config.clone(),
            &self.grid,
            self.medium,
        )?;

        // Initialize the solver with grid and medium
        solver.initialize(&self.grid, self.medium)?;

        // Forward the configured sources to the solver. The factory builds
        // every solver with an empty GridSource, so without this step the
        // configured sources are silently dropped and the run propagates an
        // identically zero field. The controller holds sources as
        // `Arc<dyn Source>` while the solver consumes `Box<dyn Source>`;
        // ArcSourceAdapter bridges the two without giving up the shared
        // handle.
        for source in &self.sources {
            solver.add_source(Box::new(ArcSourceAdapter::new(source.clone())))?;
        }

        // Add sensors to the solver
        for sensor in &self.sensors {
            solver.add_sensor(sensor)?;
        }

        self.solver_dt = Some(self.solver_config.dt);

        // Enable configured features
        if self
            .feature_manager
            .is_enabled(SolverFeature::Reconstruction)
        {
            let _ = solver.enable_feature(SolverFeature::Reconstruction, true);
        }
        if self
            .feature_manager
            .is_enabled(SolverFeature::GpuAcceleration)
        {
            let _ = solver.enable_feature(SolverFeature::GpuAcceleration, true);
        }

        self.solver = Some(solver);
        Ok(())
    }

    /// Run the simulation using the configured solver
    ///
    /// If the solver has not been initialized yet, it is created with `dt`
    /// as its time step. If a solver already exists (explicit
    /// [`CoreSimulation::initialize`]), its time step is fixed at
    /// construction: `dt` must equal the initialized step, otherwise the
    /// call fails rather than silently advancing by one step while
    /// reporting times for another. Reported times are always computed from
    /// the step the solver actually uses.
    /// # Errors
    /// - Returns [`Err`] if `dt` differs from the initialized solver's step.
    /// - Propagates errors returned by called functions.
    ///
    pub fn run(&mut self, num_steps: usize, dt: f64) -> KwaversResult<SimulationResult> {
        // Auto-initialize if not already done
        if self.solver.is_none() {
            // Update dt in config before initialization
            self.solver_config.dt = dt;
            self.solver_config.max_steps = num_steps;
            self.initialize()?;
        }

        // The step the live solver actually advances by.
        let effective_dt = self.solver_dt.ok_or_else(|| {
            kwavers_core::error::KwaversError::InternalError(
                "Solver initialized without a recorded time step".to_owned(),
            )
        })?;
        if dt != effective_dt {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "run(dt = {dt}) does not match the initialized solver time step \
                 {effective_dt}; the solver was already initialized with a fixed \
                 step — re-initialize with a new solver configuration to change it"
            )));
        }

        let solver = self.solver.as_mut().ok_or_else(|| {
            kwavers_core::error::KwaversError::InternalError("Solver not initialized".to_owned())
        })?;

        self.progress_reporter.on_start(num_steps, effective_dt);
        let start_time = std::time::Instant::now();

        // Run the solver for the requested number of steps
        solver.run(num_steps)?;

        let elapsed = start_time.elapsed();
        let stats = solver.statistics();

        // Report final progress
        let progress = ProgressUpdate {
            current_step: num_steps,
            total_steps: num_steps,
            current_time: num_steps as f64 * effective_dt,
            total_time: num_steps as f64 * effective_dt,
            step_duration: elapsed / num_steps.max(1) as u32,
            estimated_remaining: std::time::Duration::ZERO,
            fields_summary: FieldsSummary::new(),
        };
        let progress_json = serde_json::to_string(&progress).unwrap_or_default();
        self.progress_reporter.report(&progress_json);
        self.progress_reporter.on_complete();

        Ok(SimulationResult {
            success: true,
            final_step: stats.current_step,
            total_time: num_steps as f64 * effective_dt,
        })
    }

    /// Get a reference to the underlying solver (if initialized)
    pub fn solver(&self) -> Option<&dyn Solver> {
        self.solver.as_deref()
    }

    /// Add a source to the simulation
    ///
    /// If the solver has already been initialized, the source is forwarded
    /// to it immediately (via [`ArcSourceAdapter`]); otherwise it is
    /// forwarded by [`CoreSimulation::initialize`]. The source is never
    /// silently held only in the controller's list.
    /// # Errors
    /// - Propagates errors returned by the live solver, if one exists.
    ///
    pub fn add_source(&mut self, source: Arc<dyn Source>) -> KwaversResult<()> {
        if let Some(solver) = self.solver.as_mut() {
            solver.add_source(Box::new(ArcSourceAdapter::new(source.clone())))?;
        }
        self.sources.push(source);
        Ok(())
    }

    /// Add a sensor to the simulation
    ///
    /// If the solver has already been initialized, the sensor is forwarded
    /// to it immediately; otherwise it is forwarded by
    /// [`CoreSimulation::initialize`].
    /// # Errors
    /// - Propagates errors returned by the live solver, if one exists.
    ///
    pub fn add_sensor(&mut self, sensor: GridSensorSet) -> KwaversResult<()> {
        if let Some(solver) = self.solver.as_mut() {
            solver.add_sensor(&sensor)?;
        }
        self.sensors.push(sensor);
        Ok(())
    }

    /// Enable a feature for this simulation
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn enable_feature(&mut self, feature: SolverFeature) -> KwaversResult<()> {
        self.feature_manager.enable_feature(feature)?;
        Ok(())
    }

    /// Check if a feature is enabled
    pub fn is_feature_enabled(&self, feature: SolverFeature) -> bool {
        self.feature_manager.is_enabled(feature)
    }

    /// Get the feature manager
    pub fn feature_manager(&self) -> &FeatureManager {
        &self.feature_manager
    }

    /// Get simulation statistics
    pub fn statistics(&self) -> CoreSimulationStatistics {
        CoreSimulationStatistics {
            num_sources: self.sources.len(),
            num_sensors: self.sensors.len(),
            grid_size: self.grid.nx * self.grid.ny * self.grid.nz,
            enabled_features: self.feature_manager.feature_set(),
        }
    }
}
