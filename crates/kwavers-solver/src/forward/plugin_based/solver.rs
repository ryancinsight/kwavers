//! Plugin-based solver implementation
//!
//! Orchestrates physics simulations using a plugin architecture.
//! Follows SOLID principles with clear separation of concerns.

use crate::plugin::fields::source_field_component;
use crate::plugin::Plugin;
use crate::plugin::PluginManager;
use kwavers_boundary::Boundary;
use kwavers_core::error::KwaversResult;
use kwavers_core::time::Time;
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_receiver::recorder::traits::RecorderTrait;
use kwavers_source::Source;
use leto::Array3;
use log::{debug, info};
use std::sync::Arc;

use super::field_registry::FieldRegistry;
use super::performance::PluginPerformanceMonitor;

fn clone_mask(mask: &leto::Array3<f64>) -> Array3<f64> {
    let [nx, ny, nz] = mask.shape();
    Array3::from_shape_vec([nx, ny, nz], mask.iter().copied().collect())
        .expect("plugin source mask shape must match contiguous ndarray storage")
}

/// Plugin-based solver for acoustic simulations
pub struct PluginBasedSolver {
    /// Simulation grid
    grid: Grid,
    /// Time configuration
    time: Time,
    // dyn: sanctioned dynamic-dispatch boundaries (ADR 012). `Medium` is dependency
    // inversion (properties pre-sampled at setup, not dispatched per cell);
    // `Boundary` is a per-step strategy; `Source` is an open, cross-crate set in a
    // heterogeneous collection. None are per-cell hot paths.
    /// Medium properties
    medium: Arc<dyn Medium>,
    /// Boundary conditions
    boundary: Box<dyn Boundary>,
    /// Acoustic sources
    sources: Vec<Arc<dyn Source>>,
    source_masks: Vec<Array3<f64>>,
    /// Field registry for data management
    field_registry: FieldRegistry,
    /// Plugin manager for physics modules
    plugin_manager: PluginManager,
    /// Performance monitor
    performance: PluginPerformanceMonitor,
    /// Optional recorder
    recorder: Option<Box<dyn RecorderTrait>>,
    /// Current time step
    current_step: usize,
}

impl std::fmt::Debug for PluginBasedSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginBasedSolver")
            .field("grid", &self.grid)
            .field("time", &self.time)
            .field("medium", &"<medium>")
            .field("boundary", &"<boundary>")
            .field("sources", &(self.sources.len()))
            .field("source_masks", &(self.source_masks.len()))
            .field("field_registry", &self.field_registry)
            .field("plugin_manager", &self.plugin_manager)
            .field("performance", &self.performance)
            .field("has_recorder", &self.recorder.is_some())
            .field("current_step", &self.current_step)
            .finish()
    }
}

impl PluginBasedSolver {
    /// Create a new plugin-based solver
    pub fn new(
        grid: Grid,
        time: Time,
        medium: Arc<dyn Medium>,
        boundary: Box<dyn Boundary>,
        source: Box<dyn Source>,
    ) -> Self {
        let source_mask = clone_mask(&source.create_mask(&grid));
        let sources: Vec<Arc<dyn Source>> = vec![Arc::from(source)];
        let source_masks = vec![source_mask];

        let field_registry = FieldRegistry::new(&grid);
        Self {
            grid,
            time,
            medium,
            boundary,
            sources,
            source_masks,
            field_registry,
            plugin_manager: PluginManager::new(),
            performance: PluginPerformanceMonitor::new(),
            recorder: None,
            current_step: 0,
        }
    }

    /// Add a physics plugin
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn add_plugin(&mut self, plugin: Box<dyn Plugin>) -> KwaversResult<()> {
        // Register required fields
        for field in plugin.required_fields() {
            self.field_registry.register_field(field)?;
        }

        self.plugin_manager.add_plugin(plugin)?;
        Ok(())
    }

    /// Add an acoustic source
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn add_source(&mut self, source: Box<dyn Source>) -> KwaversResult<()> {
        let source: Arc<dyn Source> = Arc::from(source);
        let required_field = source_field_component(source.source_type());
        self.field_registry.register_field(required_field)?;

        let mask = clone_mask(&source.create_mask(&self.grid));
        self.sources.push(source);
        self.source_masks.push(mask);
        Ok(())
    }

    /// Set the recorder
    pub fn set_recorder(&mut self, recorder: Box<dyn RecorderTrait>) {
        self.recorder = Some(recorder);
    }

    /// Initialize the solver
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn initialize(&mut self) -> KwaversResult<()> {
        info!("Initializing plugin-based solver");

        let mut required_fields = Vec::new();
        for source in &self.sources {
            let field = source_field_component(source.source_type());
            required_fields.push(field);
        }
        self.field_registry.register_fields(&required_fields)?;

        // Build field registry
        self.field_registry.build()?;

        // Initialize plugins
        self.plugin_manager.initialize(&self.grid, &*self.medium)?;

        // Boundary conditions don't need initialization in current implementation
        for (source, mask) in self.sources.iter().zip(self.source_masks.iter()) {
            let init_amp = source.initial_amplitude();
            if init_amp == 0.0 {
                continue;
            }

            let field_type = source_field_component(source.source_type());

            if let Ok(mut field) = self.field_registry.get_field_mut(field_type) {
                leto_ops::zip_mut_with(&mut field, &mask.view(), |d, s| {
                    *d += init_amp * *s;
                })
                .expect("invariant: source mask and field shapes asserted equal");
            }
        }

        debug!(
            "Solver initialized with {} plugins",
            self.plugin_manager.component_count()
        );
        Ok(())
    }

    /// Run the simulation for a specified duration
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn run_for_duration(&mut self, duration: f64) -> KwaversResult<()> {
        let steps = (duration / self.time.dt) as usize;
        self.run_for_steps(steps)
    }

    /// Run the simulation for a specified number of steps
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn run_for_steps(&mut self, steps: usize) -> KwaversResult<()> {
        info!("Running simulation for {} steps", steps);

        for step in 0..steps {
            self.step()?;

            // Record with decimation (every 10 steps reduces I/O overhead)
            // Adjustable via recorder configuration for higher temporal resolution needs
            if step % 10 == 0 {
                if let Some(ref mut recorder) = self.recorder {
                    if let Some(data) = self.field_registry.data() {
                        let fields = data.clone();
                        recorder.record(&fields, step)?;
                    }
                }
            }

            // Log progress
            if step % 100 == 0 {
                debug!("Step {}/{}", step, steps);
            }
        }

        info!("Simulation completed");
        Ok(())
    }

    /// Perform a single time step
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn step(&mut self) -> KwaversResult<()> {
        let t = self.current_step as f64 * self.time.dt;

        // Apply sources
        for (source, mask) in self.sources.iter().zip(self.source_masks.iter()) {
            let field_type = source_field_component(source.source_type());

            if let Ok(mut field) = self.field_registry.get_field_mut(field_type) {
                let amplitude = source.amplitude(t);
                leto_ops::zip_mut_with(&mut field, &mask.view(), |d, s| {
                    *d += amplitude * *s;
                })
                .expect("invariant: source mask and field shapes asserted equal");
            }
        }

        // Execute plugins with direct field array access
        if let Some(fields_array) = self.field_registry.data_mut() {
            // The plugin manager needs mutable access to execute plugins
            // We need to temporarily extract it and put it back
            let mut plugin_manager = std::mem::take(&mut self.plugin_manager);

            // Execute all plugins with the field array
            let result = plugin_manager.execute(
                fields_array,
                &self.grid,
                self.medium.as_ref(),
                &self.sources,
                self.boundary.as_mut(),
                self.time.dt,
                t,
            );

            // Restore the plugin manager
            self.plugin_manager = plugin_manager;

            // Handle any errors from plugin execution
            result?;
        }

        // Apply boundary conditions
        if let Ok(pressure) = self
            .field_registry
            .get_field_mut(UnifiedFieldType::Pressure)
        {
            self.boundary
                .apply_acoustic(pressure, &self.grid, self.current_step)?;
        }

        self.current_step += 1;
        self.performance.next_iteration();

        Ok(())
    }

    /// Get performance metrics
    pub fn performance_report(&self) -> String {
        self.performance.report()
    }

    /// Get field registry reference
    pub fn field_registry(&self) -> &FieldRegistry {
        &self.field_registry
    }

    /// Get mutable field registry reference
    pub fn field_registry_mut(&mut self) -> &mut FieldRegistry {
        &mut self.field_registry
    }

    /// Get plugin manager reference
    pub fn plugin_manager(&self) -> &PluginManager {
        &self.plugin_manager
    }

    /// Get medium reference
    pub fn medium(&self) -> &Arc<dyn Medium> {
        &self.medium
    }

    /// Get time reference
    pub fn time(&self) -> &Time {
        &self.time
    }

    /// Clear all sources and their precomputed spatial masks.
    pub fn clear_sources(&mut self) {
        self.sources.clear();
        self.source_masks.clear();
    }

    /// Reset the time-step counter to zero (e.g. before re-running an iteration).
    pub fn reset_step(&mut self) {
        self.current_step = 0;
    }

    /// Current time-step index.
    #[must_use]
    pub fn current_step(&self) -> usize {
        self.current_step
    }

    /// Get field by type
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn get_field(&self, field_type: UnifiedFieldType) -> Option<leto::Array3<f64>> {
        self.field_registry.get_field(field_type).ok().map(|view| {
            leto::Array3::from_shape_vec(view.shape(), view.iter().copied().collect())
                .expect("invariant: field view shape yields valid owned array")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_boundary::DomainPMLBoundary;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;
    use kwavers_medium::homogeneous::HomogeneousMedium;
    use kwavers_signal::SineWave;
    use kwavers_source::PointSource;

    #[test]
    fn test_solver_creation() {
        let grid = Grid::new(10, 10, 10, 1.0, 1.0, 1.0).unwrap();
        let time = Time::new(0.001, 100);
        let medium = Arc::new(HomogeneousMedium::from_minimal(
            SOUND_SPEED_WATER_SIM,
            1000.0,
            &grid,
        ));
        let boundary = Box::new(DomainPMLBoundary::new(Default::default()).unwrap());
        let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
        let source = Box::new(PointSource::new((5.0, 5.0, 5.0), signal));

        let solver = PluginBasedSolver::new(grid, time, medium, boundary, source);

        assert_eq!(solver.current_step, 0);
        assert_eq!(solver.plugin_manager.component_count(), 0);
    }

    #[test]
    fn test_clear_sources_and_reset_step() {
        let grid = Grid::new(10, 10, 10, 1.0, 1.0, 1.0).unwrap();
        let time = Time::new(0.001, 100);
        let medium = Arc::new(HomogeneousMedium::from_minimal(
            SOUND_SPEED_WATER_SIM,
            1000.0,
            &grid,
        ));
        let boundary = Box::new(DomainPMLBoundary::new(Default::default()).unwrap());
        let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
        let source = Box::new(PointSource::new((5.0, 5.0, 5.0), signal));

        let mut solver = PluginBasedSolver::new(grid, time, medium, boundary, source);
        solver.step().unwrap();
        assert_eq!(solver.current_step(), 1);
        assert!(!solver.sources.is_empty());
        assert!(!solver.source_masks.is_empty());

        solver.clear_sources();
        solver.reset_step();
        assert_eq!(solver.current_step(), 0);
        assert!(solver.sources.is_empty());
        assert!(solver.source_masks.is_empty());
    }
}
