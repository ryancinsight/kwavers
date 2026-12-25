use super::PSTDSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use leto::Array3;
use std::sync::Arc;

impl crate::interface::Solver for PSTDSolver {
    fn name(&self) -> &'static str {
        match self.config.kspace_method {
            crate::forward::pstd::config::KSpaceMethod::KSpaceFirstOrder => "PSTD",
            crate::forward::pstd::config::KSpaceMethod::KSpaceSecondOrder => "KSpaceSecondOrder",
        }
    }

    fn initialize(&mut self, _grid: &Grid, _medium: &dyn Medium) -> KwaversResult<()> {
        Ok(())
    }

    fn add_source(&mut self, source: Box<dyn kwavers_source::Source>) -> KwaversResult<()> {
        self.add_source_arc(Arc::from(source))
    }

    fn add_sensor(&mut self, sensor: &kwavers_receiver::GridSensorSet) -> KwaversResult<()> {
        if self.time_step_index != 0 {
            return Err(KwaversError::InvalidInput(
                "Cannot add pressure sensors after recording starts".to_owned(),
            ));
        }
        if self.directional_filter.is_some() {
            return Err(KwaversError::InvalidInput(
                "Cannot add pressure sensors after configuring sensor directivity; call clear_sensor_directivity() first".to_owned(),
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
        self.run_orchestrated(num_steps).map(|_| ())
    }

    fn step_forward(&mut self) -> KwaversResult<()> {
        // Inherent step_forward on PSTDSolver; direct call, no run(1) dispatch.
        PSTDSolver::step_forward(self)
    }

    fn pressure_field(&self) -> &Array3<f64> {
        &self.fields.p
    }

    fn recorded_sensor_pressure(&self) -> Option<leto::Array2<f64>> {
        self.sensor_recorder
            .recorded_pressure_view()
            .filter(|recorded| recorded.shape()[1] > 0)
            .map(|recorded| recorded.to_contiguous())
    }

    fn velocity_fields(&self) -> (&Array3<f64>, &Array3<f64>, &Array3<f64>) {
        PSTDSolver::velocity_fields(self)
    }

    fn statistics(&self) -> crate::interface::SolverStatistics {
        let max_p = self.fields.p.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let max_v = self
            .fields
            .ux
            .iter()
            .chain(self.fields.uy.iter())
            .chain(self.fields.uz.iter())
            .fold(0.0f64, |m, &v| m.max(v.abs()));
        crate::interface::SolverStatistics {
            total_steps: self.time_step_index,
            current_step: self.time_step_index,
            computation_time: std::time::Duration::default(),
            memory_usage: 0,
            max_pressure: max_p,
            max_velocity: max_v,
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
