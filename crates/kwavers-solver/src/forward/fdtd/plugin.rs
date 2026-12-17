//! FDTD solver plugin implementation

use leto::Array4;
use std::fmt::Debug;

use super::{FdtdConfig, FdtdSolver};
use crate::plugin::{PluginContext, PluginMetadata, PluginState};
use kwavers_core::error::KwaversResult;
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_source::GridSource;

fn copy_view_into_field(dst: &mut leto::Array3<f64>, src: leto::ArrayView3<'_, f64>) {
    for (dst_value, src_value) in dst
        .as_slice_mut()
        .expect("leto FDTD field must be contiguous")
        .iter_mut()
        .zip(src.iter())
    {
        *dst_value = *src_value;
    }
}

fn copy_field_into_view(mut dst: leto::ArrayViewMut3<'_, f64>, src: &leto::Array3<f64>) {
    leto_ops::zip_mut_with(&mut dst, &src.view(), |dst_value, src_value| {
        *dst_value = *src_value;
    })
    .expect("invariant: FDTD field/view copy shapes match");
}

/// FDTD solver plugin
#[derive(Debug)]
pub struct FdtdPlugin {
    metadata: PluginMetadata,
    state: PluginState,
    config: FdtdConfig,
    solver: Option<FdtdSolver>,
    /// Whether the caller's sources have been handed to the solver.
    sources_registered: bool,
}

impl FdtdPlugin {
    /// Create a new FDTD plugin.
    ///
    /// `config.dt` must be the step the plugin manager drives the plugin
    /// with: the solver builds its timestep-dependent state for it, and
    /// `update` refuses any other `dt` before touching fields or sources.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: FdtdConfig, _grid: &Grid) -> KwaversResult<Self> {
        Ok(Self {
            metadata: PluginMetadata {
                id: "fdtd_solver".to_owned(),
                name: "FDTD Solver".to_owned(),
                version: "1.0.0".to_owned(),
                description: "Finite-Difference Time Domain solver for acoustic wave propagation"
                    .to_owned(),
                author: "Kwavers Team".to_owned(),
                license: "MIT".to_owned(),
            },
            state: PluginState::Initialized,
            config,
            solver: None,
            sources_registered: false,
        })
    }
}

impl crate::plugin::Plugin for FdtdPlugin {
    crate::plugin_accessors!();

    fn required_fields(&self) -> Vec<UnifiedFieldType> {
        vec![
            UnifiedFieldType::Pressure,
            UnifiedFieldType::VelocityX,
            UnifiedFieldType::VelocityY,
            UnifiedFieldType::VelocityZ,
        ]
    }

    fn provided_fields(&self) -> Vec<UnifiedFieldType> {
        vec![
            UnifiedFieldType::Pressure,
            UnifiedFieldType::VelocityX,
            UnifiedFieldType::VelocityY,
            UnifiedFieldType::VelocityZ,
        ]
    }

    fn initialize(&mut self, grid: &Grid, medium: &dyn Medium) -> KwaversResult<()> {
        // The solver is constructed without a source because `initialize` is
        // not given one: sources arrive through `PluginContext`, which only
        // `update` receives, and are registered there on the first step.
        let source = GridSource::default();

        let solver = FdtdSolver::new(self.config.clone(), grid, medium, source)?;

        self.solver = Some(solver);
        self.state = PluginState::Running;
        Ok(())
    }

    fn update(
        &mut self,
        fields: &mut Array4<f64>,
        grid: &Grid,
        _medium: &dyn Medium,
        dt: f64,
        _t: f64,
        context: &mut PluginContext<'_>,
    ) -> KwaversResult<()> {
        // Ensure fields have correct dimensions
        if fields.shape()[0] <= UnifiedFieldType::VelocityZ.index() {
            return Err(kwavers_core::error::KwaversError::Physics(
                kwavers_core::error::PhysicsError::InvalidFieldDimensions {
                    expected: "pressure + 3 velocity components".to_owned(),
                    actual: format!("{} components", fields.shape()[0]),
                },
            ));
        }

        let solver = self.solver.as_mut().ok_or_else(|| {
            kwavers_core::error::KwaversError::Physics(
                kwavers_core::error::PhysicsError::ModelNotInitialized {
                    model: "FDTD Solver".to_owned(),
                    reason: "Solver not initialized by plugin lifecycle".to_owned(),
                },
            )
        })?;

        solver.validate_plugin_timestep(dt)?;

        // Hand the caller's sources to the solver, once. Without this the
        // solver keeps the empty `GridSource` it was constructed with and a
        // caller who supplied sources gets a simulation that runs, reports
        // success, and was never driven.
        if !self.sources_registered {
            self.sources_registered = true;
            for source in context.sources {
                solver.add_source_arc(std::sync::Arc::clone(source))?;
            }
        }

        // Extract field slices
        let pressure_idx = UnifiedFieldType::Pressure.index();
        let vx_idx = UnifiedFieldType::VelocityX.index();
        let vy_idx = UnifiedFieldType::VelocityY.index();
        let vz_idx = UnifiedFieldType::VelocityZ.index();

        // Sync input fields to solver state
        // Note: Solver owns its state (p, ux, uy, uz). We overwrite it with input fields.
        // This allows the plugin chain to modify fields before FDTD step.
        copy_view_into_field(
            &mut solver.fields.p,
            fields
                .index_axis(0, pressure_idx)
                .expect("invariant: pressure field axis index in range"),
        );
        copy_view_into_field(
            &mut solver.fields.ux,
            fields
                .index_axis(0, vx_idx)
                .expect("invariant: velocity-x field axis index in range"),
        );
        copy_view_into_field(
            &mut solver.fields.uy,
            fields
                .index_axis(0, vy_idx)
                .expect("invariant: velocity-y field axis index in range"),
        );
        copy_view_into_field(
            &mut solver.fields.uz,
            fields
                .index_axis(0, vz_idx)
                .expect("invariant: velocity-z field axis index in range"),
        );

        // Perform time step
        solver.step_forward()?;

        let [nx, ny, nz] = solver.fields.p.shape();
        let mut pressure =
            leto::Array3::from_shape_vec((nx, ny, nz), solver.fields.p.iter().copied().collect())
                .expect("leto pressure field shape must map to ndarray");
        context
            .boundary
            .apply_acoustic(pressure.view_mut(), grid, solver.time_step_index)?;
        for (dst_value, src_value) in solver
            .fields
            .p
            .as_slice_mut()
            .expect("leto FDTD pressure field must be contiguous")
            .iter_mut()
            .zip(pressure.iter())
        {
            *dst_value = *src_value;
        }

        // Sync output fields from solver state
        copy_field_into_view(
            fields
                .index_axis_mut(0, pressure_idx)
                .expect("invariant: pressure field axis index in range"),
            &solver.fields.p,
        );
        copy_field_into_view(
            fields
                .index_axis_mut(0, vx_idx)
                .expect("invariant: velocity-x field axis index in range"),
            &solver.fields.ux,
        );
        copy_field_into_view(
            fields
                .index_axis_mut(0, vy_idx)
                .expect("invariant: velocity-y field axis index in range"),
            &solver.fields.uy,
        );
        copy_field_into_view(
            fields
                .index_axis_mut(0, vz_idx)
                .expect("invariant: velocity-z field axis index in range"),
            &solver.fields.uz,
        );

        Ok(())
    }

    fn finalize(&mut self) -> KwaversResult<()> {
        self.state = PluginState::Finalized;
        Ok(())
    }

    fn diagnostics(&self) -> String {
        format!("FDTD Plugin - State: {:?}", self.state)
    }

    fn reset(&mut self) -> KwaversResult<()> {
        self.state = PluginState::Initialized;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::fdtd::config::TemporalScheme;
    use crate::plugin::test_support::{make_context, null_plugin_fields, NullBoundary};
    use crate::plugin::Plugin;
    use kwavers_medium::HomogeneousMedium;

    #[test]
    fn plugin_rejects_bad_timesteps_before_copying_or_registering_sources() {
        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
        let extra = null_plugin_fields(&grid);
        let mut boundary = NullBoundary;
        let mut context = make_context(&extra, &mut boundary);
        let configured = 1e-8;

        // Any step other than the configured one is refused for both schemes:
        // the solver's source scaling, phase factors and clock were built for
        // it (#1762). 1e-6 is also past the CFL limit.
        for (scheme, invalid, valid) in [
            (TemporalScheme::Leapfrog, 1e-6, configured),
            (TemporalScheme::Leapfrog, 2e-8, configured),
            (TemporalScheme::Yoshida4, 2e-8, configured),
        ] {
            let config = FdtdConfig {
                dt: configured,
                temporal_scheme: scheme,
                ..Default::default()
            };
            let mut plugin = FdtdPlugin::new(config, &grid).unwrap();
            plugin.initialize(&grid, &medium).unwrap();
            let mut fields = Array4::zeros([UnifiedFieldType::VelocityZ.index() + 1, 8, 8, 8]);
            fields[[UnifiedFieldType::Pressure.index(), 3, 3, 3]] = 1.0;
            let initial = fields.clone();

            assert!(plugin
                .update(&mut fields, &grid, &medium, invalid, 0.0, &mut context)
                .is_err());
            assert!(!plugin.sources_registered);
            assert!(fields.iter().eq(initial.iter()));
            assert_eq!(plugin.solver.as_ref().unwrap().time_step_index, 0);
            assert!(plugin
                .solver
                .as_ref()
                .unwrap()
                .fields
                .p
                .iter()
                .all(|&p| p == 0.0));

            plugin
                .update(&mut fields, &grid, &medium, valid, 0.0, &mut context)
                .unwrap();
            assert!(!fields.iter().eq(initial.iter()));
            assert_eq!(plugin.solver.as_ref().unwrap().time_step_index, 1);
        }
    }
}
