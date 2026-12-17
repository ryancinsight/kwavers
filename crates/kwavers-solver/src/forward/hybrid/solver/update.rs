use super::HybridSolver;
use crate::forward::hybrid::config::HybridDecompositionStrategy;
use crate::forward::hybrid::domain_decomposition::{DomainRegion, DomainType};
use crate::forward::hybrid::metrics::{HybridMetrics, HybridValidationResults};
use crate::plugin::fields::source_field_component;
use kwavers_boundary::Boundary;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::Medium;
use kwavers_source::Source;
use leto::Array4;
use log::debug;
use std::sync::Arc;
use std::time::Instant;

fn copy_view_into_owned(dst: &mut leto::Array3<f64>, src: leto::ArrayView3<'_, f64>) {
    for (dst_value, src_value) in dst
        .as_slice_mut()
        .expect("leto hybrid field must be contiguous")
        .iter_mut()
        .zip(src.iter())
    {
        *dst_value = *src_value;
    }
}

fn copy_owned_slice_into_view(
    dst: &mut leto::ArrayViewMut3<'_, f64>,
    src: &leto::Array3<f64>,
    region: &DomainRegion,
) {
    let leto_slice = &[
        (region.start.0, region.end.0, 1isize),
        (region.start.1, region.end.1, 1isize),
        (region.start.2, region.end.2, 1isize),
    ];
    let mut dst_slice = dst.reborrow().slice_mut(leto_slice).unwrap();
    let src_slice = src.slice(leto_slice).unwrap();
    leto_ops::zip_mut_with(&mut dst_slice, &src_slice, |dst_value, src_value| {
        *dst_value = *src_value;
    })
    .expect("invariant: source and destination region slices share shape");
}

impl HybridSolver {
    /// Update fields for one time step.
    ///
    /// Every source in `sources` is injected additively (`f += mask · s(t)`)
    /// into the component that its [`kwavers_source::SourceField`] names, once,
    /// in the assembled field stack *before* it is copied into the PSTD and
    /// FDTD sub-solvers. Both sub-solvers therefore advance the same sourced
    /// state, and the per-region assembly (copy or raised-cosine blend
    /// `w·PSTD + (1 − w)·FDTD`, a convex combination) keeps the full source
    /// contribution in every region type (#1423).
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

        use kwavers_field::mapping::UnifiedFieldType;
        let p_idx = UnifiedFieldType::Pressure.index();
        let vx_idx = UnifiedFieldType::VelocityX.index();
        let vy_idx = UnifiedFieldType::VelocityY.index();
        let vz_idx = UnifiedFieldType::VelocityZ.index();

        self.inject_sources(fields, sources, t)?;

        copy_view_into_owned(&mut self.pstd_solver.fields.p, fields.index_axis(0, p_idx)?);
        copy_view_into_owned(
            &mut self.pstd_solver.fields.ux,
            fields.index_axis(0, vx_idx)?,
        );
        copy_view_into_owned(
            &mut self.pstd_solver.fields.uy,
            fields.index_axis(0, vy_idx)?,
        );
        copy_view_into_owned(
            &mut self.pstd_solver.fields.uz,
            fields.index_axis(0, vz_idx)?,
        );

        copy_view_into_owned(&mut self.fdtd_solver.fields.p, fields.index_axis(0, p_idx)?);
        copy_view_into_owned(
            &mut self.fdtd_solver.fields.ux,
            fields.index_axis(0, vx_idx)?,
        );
        copy_view_into_owned(
            &mut self.fdtd_solver.fields.uy,
            fields.index_axis(0, vy_idx)?,
        );
        copy_view_into_owned(
            &mut self.fdtd_solver.fields.uz,
            fields.index_axis(0, vz_idx)?,
        );

        self.pstd_solver.step_forward()?;
        self.fdtd_solver.step_forward()?;

        for region_index in 0..self.regions.len() {
            let region = self.regions[region_index];
            match region.domain_type {
                DomainType::PSTD => {
                    let mut p_view = fields.index_axis_mut(0, p_idx)?;
                    copy_owned_slice_into_view(&mut p_view, &self.pstd_solver.fields.p, &region);

                    let mut vx_view = fields.index_axis_mut(0, vx_idx)?;
                    copy_owned_slice_into_view(&mut vx_view, &self.pstd_solver.fields.ux, &region);

                    let mut vy_view = fields.index_axis_mut(0, vy_idx)?;
                    copy_owned_slice_into_view(&mut vy_view, &self.pstd_solver.fields.uy, &region);

                    let mut vz_view = fields.index_axis_mut(0, vz_idx)?;
                    copy_owned_slice_into_view(&mut vz_view, &self.pstd_solver.fields.uz, &region);
                }
                DomainType::FDTD => {
                    let mut p_view = fields.index_axis_mut(0, p_idx)?;
                    copy_owned_slice_into_view(&mut p_view, &self.fdtd_solver.fields.p, &region);

                    let mut vx_view = fields.index_axis_mut(0, vx_idx)?;
                    copy_owned_slice_into_view(&mut vx_view, &self.fdtd_solver.fields.ux, &region);

                    let mut vy_view = fields.index_axis_mut(0, vy_idx)?;
                    copy_owned_slice_into_view(&mut vy_view, &self.fdtd_solver.fields.uy, &region);

                    let mut vz_view = fields.index_axis_mut(0, vz_idx)?;
                    copy_owned_slice_into_view(&mut vz_view, &self.fdtd_solver.fields.uz, &region);
                }
                DomainType::Hybrid => {
                    self.apply_hybrid_region_blended(fields, &region)?;
                }
            }
        }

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

    /// Add every source's `mask · amplitude(t)` to its unified field component.
    ///
    /// Additive source injection as in k-Wave's `source.p_mode = 'additive'`
    /// (Treeby & Cox 2010, J. Biomed. Opt. 15(2) 021314, Sec. 2.3): the source
    /// term is summed into the field, never substituted, so several sources
    /// at one cell superpose.
    fn inject_sources(
        &mut self,
        fields: &mut Array4<f64>,
        sources: &[Arc<dyn Source>],
        t: f64,
    ) -> KwaversResult<()> {
        for source in sources {
            let amplitude = source.amplitude(t);
            if amplitude == 0.0 {
                continue;
            }
            source.create_mask_into(&self.grid, &mut self.source_mask_scratch);
            let component = source_field_component(source.source_type()).index();
            let mut field = fields.index_axis_mut(0, component)?;
            leto_ops::zip_mut_with(&mut field, &self.source_mask_scratch.view(), |f, m| {
                *f += amplitude * *m;
            })?;
        }
        Ok(())
    }

    /// Apply hybrid processing to transition region
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn apply_hybrid_region_blended(
        &mut self,
        fields: &mut Array4<f64>,
        region: &DomainRegion,
    ) -> KwaversResult<()> {
        use kwavers_field::mapping::UnifiedFieldType;
        let p_idx = UnifiedFieldType::Pressure.index();
        let vx_idx = UnifiedFieldType::VelocityX.index();
        let uy_idx = UnifiedFieldType::VelocityY.index();
        let uz_idx = UnifiedFieldType::VelocityZ.index();

        let nx = region.end.0 - region.start.0;
        let ny = region.end.1 - region.start.1;
        let nz = region.end.2 - region.start.2;

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let dist_from_boundary = ((i.min(nx - i - 1))
                        .min(j.min(ny - j - 1))
                        .min(k.min(nz - k - 1)))
                        as f64;

                    let weight =
                        super::hybrid_pstd_weight(dist_from_boundary, super::HYBRID_BLEND_WIDTH);

                    let gi = region.start.0 + i;
                    let gj = region.start.1 + j;
                    let gk = region.start.2 + k;

                    fields[[p_idx, gi, gj, gk]] = weight * self.pstd_solver.fields.p[[gi, gj, gk]]
                        + (1.0 - weight) * self.fdtd_solver.fields.p[[gi, gj, gk]];

                    fields[[vx_idx, gi, gj, gk]] = weight
                        * self.pstd_solver.fields.ux[[gi, gj, gk]]
                        + (1.0 - weight) * self.fdtd_solver.fields.ux[[gi, gj, gk]];

                    fields[[uy_idx, gi, gj, gk]] = weight
                        * self.pstd_solver.fields.uy[[gi, gj, gk]]
                        + (1.0 - weight) * self.fdtd_solver.fields.uy[[gi, gj, gk]];

                    fields[[uz_idx, gi, gj, gk]] = weight
                        * self.pstd_solver.fields.uz[[gi, gj, gk]]
                        + (1.0 - weight) * self.fdtd_solver.fields.uz[[gi, gj, gk]];
                }
            }
        }

        debug!("Applied hybrid blending to region {:?}", region);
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
