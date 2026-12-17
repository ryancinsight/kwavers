//! `solver::interface::Solver` trait bridge for the concrete FDTD solver.
//!
//! Maps the generic dispatcher contract (name/init/add_source/add_sensor/run/
//! field accessors/statistics/feature flags) onto the FDTD-specific
//! constructor + step loop. Initialisation is intentionally a no-op because
//! all heavy work happens in [`super::GenericFdtdSolver::new`].

use leto::Array3 as LetoArray3;
use leto::Array3 as NdArray3;
use std::sync::Arc;

use super::GenericFdtdSolver;
use crate::interface::{Solver, SolverFeature, SolverStatistics};
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_receiver::GridSensorSet;
use kwavers_source::Source;

impl Solver for GenericFdtdSolver<NdArray3<f64>> {
    fn name(&self) -> &'static str {
        "FDTD"
    }

    fn initialize(&mut self, _grid: &Grid, _medium: &dyn Medium) -> KwaversResult<()> {
        // Core initialization happens in new(); this hook is reserved for re-init.
        Ok(())
    }

    fn add_source(&mut self, source: Box<dyn Source>) -> KwaversResult<()> {
        self.add_source_arc(Arc::from(source))
    }

    fn add_sensor(&mut self, sensor: &GridSensorSet) -> KwaversResult<()> {
        if self.time_step_index != 0 {
            return Err(KwaversError::InvalidInput(
                "Cannot add pressure sensors after recording starts".to_owned(),
            ));
        }
        let indices: Vec<_> = sensor
            .points()
            .iter()
            .map(|point| (point.i, point.j, point.k))
            .collect();
        self.sensor_recorder
            .append_pressure_sensors_before_recording(
                &indices,
                (self.grid.nx, self.grid.ny, self.grid.nz),
            )
    }

    fn run(&mut self, num_steps: usize) -> KwaversResult<()> {
        for _ in 0..num_steps {
            self.step_forward()?;
        }
        Ok(())
    }

    fn step_forward(&mut self) -> KwaversResult<()> {
        // Inherent step_forward on GenericFdtdSolver; direct call, no run(1) dispatch.
        Self::step_forward(self)
    }

    fn pressure_field(&self) -> &LetoArray3<f64> {
        &self.fields.p
    }

    fn recorded_sensor_pressure(&self) -> Option<leto::Array2<f64>> {
        self.sensor_recorder
            .recorded_pressure_view()
            .filter(|recorded| recorded.shape()[1] > 0)
            .map(|recorded| recorded.to_contiguous())
    }

    fn velocity_fields(&self) -> (&LetoArray3<f64>, &LetoArray3<f64>, &LetoArray3<f64>) {
        (&self.fields.ux, &self.fields.uy, &self.fields.uz)
    }

    fn statistics(&self) -> SolverStatistics {
        // Compute max pressure and velocity on the fly
        let max_pressure = self.fields.p.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let max_velocity = self
            .fields
            .ux
            .iter()
            .chain(self.fields.uy.iter())
            .chain(self.fields.uz.iter())
            .fold(0.0f64, |m, &v| m.max(v.abs()));

        SolverStatistics {
            total_steps: self.time_step_index,
            current_step: self.time_step_index,
            computation_time: std::time::Duration::default(), // Metrics need to track this
            memory_usage: 0,                                  // Estimator needed
            max_pressure,
            max_velocity,
        }
    }

    fn supports_feature(&self, feature: SolverFeature) -> bool {
        matches!(feature, SolverFeature::MultiThreaded)
            || (matches!(feature, SolverFeature::GpuAcceleration) && self.gpu_accelerator.is_some())
    }

    fn enable_feature(&mut self, feature: SolverFeature, enable: bool) -> KwaversResult<()> {
        match feature {
            SolverFeature::GpuAcceleration => {
                if enable && self.gpu_accelerator.is_none() {
                    return Err(KwaversError::Config(ConfigError::InvalidValue {
                        parameter: "enable_gpu_acceleration".to_owned(),
                        value: "true".to_owned(),
                        constraint: "GPU accelerator must be configured".to_owned(),
                    }));
                }
                let previous = std::mem::replace(&mut self.config.enable_gpu_acceleration, enable);
                let admitted = self.config.validate_gpu_propagation();
                if admitted.is_err() {
                    self.config.enable_gpu_acceleration = previous;
                }
                admitted
            }
            _ => Ok(()), // Ignore unsupported for now or error
        }
    }
}
