use super::HybridSolver;
use crate::forward::hybrid::config::HybridDecompositionStrategy;
use crate::forward::hybrid::metrics::{HybridMetrics, HybridValidationResults};
use kwavers_boundary::Boundary;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::Medium;
use kwavers_source::Source;
use leto::Array4;
use log::debug;
use std::sync::Arc;
use std::time::Instant;

impl HybridSolver {
    /// Update fields for one time step.
    ///
    /// Every source in `sources` is injected additively (`f += mask · s(t)`)
    /// into the component that its [`kwavers_source::SourceField`] names, once,
    /// in the assembled field stack *before* both sub-solvers load it; the
    /// PSTD solver takes the sourced pressure into its split densities, so a
    /// source radiates the same amplitude in every region type (#1423). The
    /// same step drives [`HybridSolver::step_forward`].
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn update(
        &mut self,
        fields: &mut Array4<f64>,
        medium: &dyn Medium,
        sources: &[Arc<dyn Source>],
        _boundary: &mut dyn Boundary,
        _dt: f64,
        t: f64,
    ) -> KwaversResult<()> {
        let update_start = Instant::now();

        if self.config.decomposition_strategy == HybridDecompositionStrategy::Dynamic {
            self.update_decomposition(fields, medium)?;
        }

        self.advance(fields, sources, t)?;

        let coupling_start = Instant::now();
        self.apply_coupling(fields)?;
        self.metrics.coupling_time += coupling_start.elapsed();

        if self.config.validation.enable_validation {
            self.validate_solution(fields, t)?;
        }

        self.time_step += 1;
        debug!(
            "Hybrid solver step {} completed in {:?}",
            self.time_step,
            update_start.elapsed()
        );

        Ok(())
    }

    /// Apply coupling between regions
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_coupling(&mut self, fields: &mut Array4<f64>) -> KwaversResult<()> {
        self.coupling
            .apply_coupling(fields, &self.regions, &self.grid)
    }

    /// Update domain decomposition based on current fields
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn update_decomposition(
        &mut self,
        fields: &Array4<f64>,
        medium: &dyn Medium,
    ) -> KwaversResult<()> {
        let start = Instant::now();

        self.selector.update_metrics(fields);

        let new_regions = self.decomposer.decompose(
            &self.grid,
            medium,
            self.config.decomposition_strategy.clone(),
        )?;

        // Adopt any change in the region map, not only a change in the
        // region count: the partitioner's block count depends on the grid
        // alone, so a count test never fires (#1422).
        if new_regions != self.regions {
            use log::info;
            info!(
                "Domain decomposition updated: {} regions",
                new_regions.len()
            );
            self.regions = new_regions;
        }

        self.metrics.decomposition_time += start.elapsed();
        Ok(())
    }

    /// Validate solution quality
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    ///
    fn validate_solution(&mut self, fields: &Array4<f64>, _time: f64) -> KwaversResult<()> {
        use kwavers_field::mapping::UnifiedFieldType;

        let pressure = fields
            .index_axis::<3>(0, UnifiedFieldType::Pressure.index())
            .expect("invariant: pressure field index within field stack");
        let has_nan = pressure.iter().any(|&x| x.is_nan());
        let has_inf = pressure.iter().any(|&x| x.is_infinite());

        if has_nan || has_inf {
            self.validation_results.quality_score = 0.0;
            self.validation_results.nan_inf_count += 1;

            if self.config.validation.check_nan_inf {
                return Err(KwaversError::Validation(
                    kwavers_core::error::ValidationError::FieldValidation {
                        field: "pressure".to_owned(),
                        value: format!("NaN: {has_nan}, Inf: {has_inf}"),
                        constraint: "Must be finite".to_owned(),
                    },
                ));
            }
        }

        Ok(())
    }

    /// Get performance metrics
    pub fn metrics(&self) -> &HybridMetrics {
        &self.metrics
    }

    /// Get validation results
    pub fn validation_results(&self) -> &HybridValidationResults {
        &self.validation_results
    }

    /// Extract recorded sensor data from the internal FDTD solver.
    /// Returns None if no sensors are configured or no data has been recorded.
    pub fn extract_recorded_sensor_data(&self) -> Option<leto::Array2<f64>> {
        self.fdtd_solver.extract_recorded_sensor_data()
    }
}

#[cfg(test)]
mod tests;
