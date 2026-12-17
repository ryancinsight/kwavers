use super::HybridSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_source::Source;
use leto::Array3;
use std::sync::Arc;

impl crate::interface::Solver for HybridSolver {
    fn name(&self) -> &'static str {
        "Hybrid"
    }

    fn initialize(&mut self, _grid: &Grid, _medium: &dyn Medium) -> KwaversResult<()> {
        Ok(())
    }

    fn add_source(&mut self, source: Box<dyn Source>) -> KwaversResult<()> {
        // Kept by the hybrid and injected once per step into the assembled
        // fields (`HybridSolver::step_forward`), as `update` does; registering
        // it with both sub-solvers' handlers sourced each with its own scaling.
        self.sources.push(Arc::from(source));
        Ok(())
    }

    fn add_sensor(&mut self, _sensor: &kwavers_receiver::GridSensorSet) -> KwaversResult<()> {
        Err(KwaversError::FeatureNotAvailable(
            "Hybrid solver does not record its combined pressure field".to_owned(),
        ))
    }

    fn run(&mut self, num_steps: usize) -> KwaversResult<()> {
        for _ in 0..num_steps {
            self.step_forward()?;
        }
        Ok(())
    }

    fn step_forward(&mut self) -> KwaversResult<()> {
        // Inherent step_forward on HybridSolver; direct call, no run(1) dispatch.
        HybridSolver::step_forward(self)
    }

    fn pressure_field(&self) -> &Array3<f64> {
        &self.fields.p
    }

    fn velocity_fields(&self) -> (&Array3<f64>, &Array3<f64>, &Array3<f64>) {
        (&self.fields.ux, &self.fields.uy, &self.fields.uz)
    }

    fn statistics(&self) -> crate::interface::SolverStatistics {
        let max_pressure = self.fields.p.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let max_velocity = self
            .fields
            .ux
            .iter()
            .chain(self.fields.uy.iter())
            .chain(self.fields.uz.iter())
            .fold(0.0f64, |m, &v| m.max(v.abs()));

        crate::interface::SolverStatistics {
            total_steps: self.time_step,
            current_step: self.time_step,
            computation_time: std::time::Duration::default(),
            memory_usage: 0,
            max_pressure,
            max_velocity,
        }
    }

    fn supports_feature(&self, _feature: crate::feature::SolverFeature) -> bool {
        true
    }

    fn enable_feature(
        &mut self,
        _feature: crate::feature::SolverFeature,
        _enable: bool,
    ) -> KwaversResult<()> {
        Ok(())
    }
}
