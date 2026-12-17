//! Spectral solver plugin implementation

use leto::Array4;
use std::fmt::Debug;

use super::config::KSpaceMethod;
use super::{PSTDConfig, PSTDSolver};
use crate::plugin::{PluginContext, PluginMetadata, PluginState};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_source::GridSource;

fn copy_view_into_owned(dst: &mut leto::Array3<f64>, src: leto::ArrayView3<'_, f64>) {
    for (dst_value, src_value) in dst
        .as_slice_mut()
        .expect("leto PSTD field must be contiguous")
        .iter_mut()
        .zip(src.iter())
    {
        *dst_value = *src_value;
    }
}

fn copy_owned_into_view(dst: &mut leto::ArrayViewMut3<'_, f64>, src: &leto::Array3<f64>) {
    leto_ops::zip_mut_with(dst, &src.view(), |d, s| *d = *s)
        .expect("invariant: dst and src share shape");
}

/// PSTD solver plugin
#[derive(Debug)]
pub struct PSTDPlugin {
    metadata: PluginMetadata,
    state: PluginState,
    solver: Option<PSTDSolver>,
    config: PSTDConfig,
    /// Whether the zero-velocity IVP has been seeded from the externally-injected
    /// initial pressure (done once, on the first `update`).
    ivp_seeded: bool,
    /// Whether the caller's sources have been handed to the solver.
    ///
    /// Registration happens on the first `update` rather than in `initialize`,
    /// because `initialize` is not given the sources: they arrive through
    /// `PluginContext`, which only `update` receives. Registering once and
    /// recording it here keeps the solver's source list from growing by one
    /// copy per time step.
    sources_registered: bool,
}

impl PSTDPlugin {
    /// Create a new PSTD plugin
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: PSTDConfig, _grid: &Grid) -> KwaversResult<Self> {
        Ok(Self {
            metadata: PluginMetadata {
                id: "pstd_solver".to_owned(),
                name: "PSTD Solver".to_owned(),
                version: "1.0.0".to_owned(),
                description: "Generalized spectral solver for acoustic wave propagation".to_owned(),
                author: "Kwavers Team".to_owned(),
                license: "MIT".to_owned(),
            },
            state: PluginState::Created,
            solver: None,
            config,
            ivp_seeded: false,
            sources_registered: false,
        })
    }
}

impl crate::plugin::Plugin for PSTDPlugin {
    crate::plugin_accessors!();

    fn required_fields(&self) -> Vec<UnifiedFieldType> {
        vec![
            UnifiedFieldType::Pressure,
            UnifiedFieldType::VelocityX,
            UnifiedFieldType::VelocityY,
            UnifiedFieldType::VelocityZ,
            UnifiedFieldType::Density,
            UnifiedFieldType::SoundSpeed,
        ]
    }

    fn provided_fields(&self) -> Vec<UnifiedFieldType> {
        if self.config.kspace_method == KSpaceMethod::KSpaceSecondOrder {
            return vec![UnifiedFieldType::Pressure];
        }
        vec![
            UnifiedFieldType::Pressure,
            UnifiedFieldType::VelocityX,
            UnifiedFieldType::VelocityY,
            UnifiedFieldType::VelocityZ,
        ]
    }

    fn initialize(&mut self, grid: &Grid, medium: &dyn Medium) -> KwaversResult<()> {
        let source = GridSource::default();
        let solver = PSTDSolver::new(self.config.clone(), grid.clone(), medium, source)?;
        self.solver = Some(solver);
        self.ivp_seeded = false;
        self.state = PluginState::Initialized;
        Ok(())
    }

    fn update(
        &mut self,
        fields: &mut Array4<f64>,
        _grid: &Grid,
        _medium: &dyn Medium,
        dt: f64,
        _t: f64,
        context: &mut PluginContext<'_>,
    ) -> KwaversResult<()> {
        let solver = self.solver.as_mut().ok_or_else(|| {
            kwavers_core::error::KwaversError::InternalError(
                "PSTD solver not initialized".to_owned(),
            )
        })?;

        if self.config.kspace_method == KSpaceMethod::KSpaceSecondOrder {
            if dt != solver.get_timestep() {
                return Err(KwaversError::InvalidInput(
                    "KSpaceSecondOrder requires a fixed time step".to_owned(),
                ));
            }
            if !context.sources.is_empty() {
                return Err(KwaversError::FeatureNotAvailable(
                    "KSpaceSecondOrder does not support time-varying sources".to_owned(),
                ));
            }
            let pressure_idx = UnifiedFieldType::Pressure.index();
            if !self.ivp_seeded {
                for component in [
                    UnifiedFieldType::VelocityX,
                    UnifiedFieldType::VelocityY,
                    UnifiedFieldType::VelocityZ,
                ] {
                    let velocity = fields.index_axis::<3>(0, component.index()).unwrap();
                    if velocity.iter().any(|&value| value != 0.0) {
                        return Err(KwaversError::FeatureNotAvailable(
                            "KSpaceSecondOrder does not support nonzero initial velocity"
                                .to_owned(),
                        ));
                    }
                }
                copy_view_into_owned(
                    &mut solver.fields.p,
                    fields.index_axis::<3>(0, pressure_idx).unwrap(),
                );
                self.ivp_seeded = true;
            }
            solver.step_forward()?;
            copy_owned_into_view(
                &mut fields.index_axis_mut::<3>(0, pressure_idx).unwrap(),
                &solver.fields.p,
            );
            return Ok(());
        }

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

        // Sync from global fields to internal solver state
        let pressure_idx = UnifiedFieldType::Pressure.index();
        let vx_idx = UnifiedFieldType::VelocityX.index();
        let vy_idx = UnifiedFieldType::VelocityY.index();
        let vz_idx = UnifiedFieldType::VelocityZ.index();

        copy_view_into_owned(
            &mut solver.fields.p,
            fields
                .index_axis::<3>(0, pressure_idx)
                .expect("invariant: pressure field index within unified field array"),
        );

        if self.ivp_seeded {
            // Steady state: velocity is genuine evolving state, sync it in. The
            // partial densities (ρx, ρy, ρz) are the solver's own leapfrog state
            // and MUST persist across steps — they are NOT re-derived from the
            // pressure here. Re-splitting ρ = p/c² equally every step destroys the
            // directional density information and collapses the wave amplitude
            // (the historical bug this replaces).
            copy_view_into_owned(
                &mut solver.fields.ux,
                fields
                    .index_axis::<3>(0, vx_idx)
                    .expect("invariant: velocity-x field index within unified field array"),
            );
            copy_view_into_owned(
                &mut solver.fields.uy,
                fields
                    .index_axis::<3>(0, vy_idx)
                    .expect("invariant: velocity-y field index within unified field array"),
            );
            copy_view_into_owned(
                &mut solver.fields.uz,
                fields
                    .index_axis::<3>(0, vz_idx)
                    .expect("invariant: velocity-z field index within unified field array"),
            );
        } else {
            // First step: the field array carries the zero-velocity IVP initial
            // pressure (`fields.p` just synced). PSTD's state is the partial
            // densities with pressure derived via the EOS, so seed both the
            // densities (ρ = p₀/c², split over active dims) and the half-step
            // velocity. The incoming velocity is zero by construction, so it is not
            // synced over the seeded half-step velocity.
            solver.seed_ivp_from_pressure()?;
            self.ivp_seeded = true;
        }

        // Perform time step
        solver.step_forward()?;

        // Sync back to global fields
        copy_owned_into_view(
            &mut fields
                .index_axis_mut::<3>(0, pressure_idx)
                .expect("invariant: pressure field index within unified field array"),
            &solver.fields.p,
        );
        copy_owned_into_view(
            &mut fields
                .index_axis_mut::<3>(0, vx_idx)
                .expect("invariant: velocity-x field index within unified field array"),
            &solver.fields.ux,
        );
        copy_owned_into_view(
            &mut fields
                .index_axis_mut::<3>(0, vy_idx)
                .expect("invariant: velocity-y field index within unified field array"),
            &solver.fields.uy,
        );
        copy_owned_into_view(
            &mut fields
                .index_axis_mut::<3>(0, vz_idx)
                .expect("invariant: velocity-z field index within unified field array"),
            &solver.fields.uz,
        );

        Ok(())
    }
}
