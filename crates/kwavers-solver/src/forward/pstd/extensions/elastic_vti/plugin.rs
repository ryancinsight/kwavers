//! VTI elastic PSTD plugin wiring.

use leto::Array4;

use crate::plugin::{Plugin, PluginContext, PluginMetadata, PluginState};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::Medium;

use super::{VtiConfig, VtiElasticSolver};

#[derive(Debug)]
pub struct VtiElasticPlugin {
    metadata: PluginMetadata,
    state: PluginState,
    dt: f64,
    c11: f64,
    c13: f64,
    c33: f64,
    c44: f64,
    c66: f64,
    solver: Option<VtiElasticSolver>,
}

impl VtiElasticPlugin {
    #[must_use]
    pub fn new(dt: f64, c11: f64, c13: f64, c33: f64, c44: f64, c66: f64) -> Self {
        Self {
            metadata: PluginMetadata {
                id: "mechanical_stress_vti".to_owned(),
                name: "Mechanical Stress (VTI PSTD)".to_owned(),
                version: "1.0.0".to_owned(),
                author: "Kwavers Team".to_owned(),
                description: "Vertical transverse isotropic elastic PSTD propagator".to_owned(),
                license: "MIT".to_owned(),
            },
            state: PluginState::Created,
            dt,
            c11,
            c13,
            c33,
            c44,
            c66,
            solver: None,
        }
    }
}

impl Plugin for VtiElasticPlugin {
    crate::plugin_accessors!();

    fn provided_fields(&self) -> Vec<UnifiedFieldType> {
        vec![
            UnifiedFieldType::Pressure,
            UnifiedFieldType::VelocityX,
            UnifiedFieldType::VelocityY,
            UnifiedFieldType::VelocityZ,
            UnifiedFieldType::StressXX,
            UnifiedFieldType::StressYY,
            UnifiedFieldType::StressZZ,
            UnifiedFieldType::StressXZ,
            UnifiedFieldType::StressXY,
            UnifiedFieldType::StressYZ,
        ]
    }

    fn initialize(&mut self, grid: &Grid, medium: &dyn Medium) -> KwaversResult<()> {
        let solver = VtiElasticSolver::new(
            grid,
            VtiConfig {
                c11: self.c11,
                c13: self.c13,
                c33: self.c33,
                c44: self.c44,
                c66: self.c66,
                density: medium.density_array().to_contiguous(),
            },
        );
        self.solver = Some(solver);
        self.state = PluginState::Initialized;
        Ok(())
    }

    fn update(
        &mut self,
        fields: &mut Array4<f64>,
        grid: &Grid,
        _medium: &dyn Medium,
        _dt: f64,
        _t: f64,
        _context: &mut PluginContext<'_>,
    ) -> KwaversResult<()> {
        let solver = self.solver.as_mut().ok_or_else(|| {
            KwaversError::InternalError("VtiElasticPlugin updated before initialize()".to_owned())
        })?;
        solver.step(self.dt, grid);
        let pressure = solver.pressure_field();

        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::Pressure.index())
            .expect("invariant: pressure field exists")
            .assign(&pressure);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::VelocityX.index())
            .expect("invariant: velocity-x field exists")
            .assign(&solver.vx);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::VelocityY.index())
            .expect("invariant: velocity-y field exists")
            .assign(&solver.vy);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::VelocityZ.index())
            .expect("invariant: velocity-z field exists")
            .assign(&solver.vz);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressXX.index())
            .expect("invariant: stress-xx field exists")
            .assign(&solver.sxx);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressYY.index())
            .expect("invariant: stress-yy field exists")
            .assign(&solver.syy);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressZZ.index())
            .expect("invariant: stress-zz field exists")
            .assign(&solver.szz);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressXZ.index())
            .expect("invariant: stress-xz field exists")
            .assign(&solver.sxz);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressXY.index())
            .expect("invariant: stress-xy field exists")
            .assign(&solver.sxy);
        fields
            .index_axis_mut::<3>(0, UnifiedFieldType::StressYZ.index())
            .expect("invariant: stress-yz field exists")
            .assign(&solver.syz);

        Ok(())
    }

    fn finalize(&mut self) -> KwaversResult<()> {
        self.state = PluginState::Finalized;
        Ok(())
    }
}
