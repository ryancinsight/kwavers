//! One hybrid time step shared by [`HybridSolver::update`] (unified field
//! stack) and [`HybridSolver::step_forward`] (`Solver`-trait wave fields).
//!
//! Both paths inject sources by the same rule, load the same state into the
//! PSTD and FDTD sub-solvers, and assemble the result per region the same
//! way; only the container of the four acoustic components differs, so the
//! step is generic over [`AcousticStack`] and monomorphised for each.

use super::HybridSolver;
use crate::forward::hybrid::domain_decomposition::{DomainRegion, DomainType};
use crate::plugin::fields::source_field_component;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_field::wave::WaveFields;
use kwavers_source::Source;
use leto::{Array3, Array4, ArrayView3, ArrayViewMut3};
use std::sync::Arc;

/// The acoustic components the hybrid exchanges with its sub-solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Acoustic {
    Pressure,
    VelocityX,
    VelocityY,
    VelocityZ,
}

impl Acoustic {
    const ALL: [Self; 4] = [
        Self::Pressure,
        Self::VelocityX,
        Self::VelocityY,
        Self::VelocityZ,
    ];

    const fn unified(self) -> UnifiedFieldType {
        match self {
            Self::Pressure => UnifiedFieldType::Pressure,
            Self::VelocityX => UnifiedFieldType::VelocityX,
            Self::VelocityY => UnifiedFieldType::VelocityY,
            Self::VelocityZ => UnifiedFieldType::VelocityZ,
        }
    }

    fn from_unified(field: UnifiedFieldType) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.unified() == field)
    }

    fn of(self, fields: &WaveFields) -> &Array3<f64> {
        match self {
            Self::Pressure => &fields.p,
            Self::VelocityX => &fields.ux,
            Self::VelocityY => &fields.uy,
            Self::VelocityZ => &fields.uz,
        }
    }

    fn of_mut(self, fields: &mut WaveFields) -> &mut Array3<f64> {
        match self {
            Self::Pressure => &mut fields.p,
            Self::VelocityX => &mut fields.ux,
            Self::VelocityY => &mut fields.uy,
            Self::VelocityZ => &mut fields.uz,
        }
    }
}

/// A container holding the four acoustic components on the solver grid.
pub(super) trait AcousticStack {
    fn component(&self, field: Acoustic) -> KwaversResult<ArrayView3<'_, f64>>;
    fn component_mut(&mut self, field: Acoustic) -> KwaversResult<ArrayViewMut3<'_, f64>>;
}

impl AcousticStack for Array4<f64> {
    fn component(&self, field: Acoustic) -> KwaversResult<ArrayView3<'_, f64>> {
        Ok(self.index_axis(0, field.unified().index())?)
    }

    fn component_mut(&mut self, field: Acoustic) -> KwaversResult<ArrayViewMut3<'_, f64>> {
        Ok(self.index_axis_mut(0, field.unified().index())?)
    }
}

impl AcousticStack for WaveFields {
    fn component(&self, field: Acoustic) -> KwaversResult<ArrayView3<'_, f64>> {
        Ok(field.of(self).view())
    }

    fn component_mut(&mut self, field: Acoustic) -> KwaversResult<ArrayViewMut3<'_, f64>> {
        Ok(field.of_mut(self).view_mut())
    }
}

fn region_slice(region: &DomainRegion) -> [(usize, usize, isize); 3] {
    [
        (region.start.0, region.end.0, 1),
        (region.start.1, region.end.1, 1),
        (region.start.2, region.end.2, 1),
    ]
}

impl HybridSolver {
    /// Advance `stack` by one step at time `t`.
    ///
    /// 1. Every source adds `mask · s(t)` to the component its
    ///    [`kwavers_source::SourceField`] names, once, in the assembled stack
    ///    (k-Wave's additive source, Treeby & Cox 2010, J. Biomed. Opt. 15(2)
    ///    021314, Sec. 2.3), so sources at one cell superpose.
    /// 2. Both sub-solvers load the sourced state. FDTD's state is `(p, u)`;
    ///    PSTD's is the split density, which takes the pressure through
    ///    `PSTDSolver::assign_acoustic_state` so the source reaches its EOS and
    ///    radiates as it does in FDTD (#1423).
    /// 3. Both step the full grid and each region takes its own solver's
    ///    field, or the raised-cosine blend `w·PSTD + (1 − w)·FDTD` (a convex
    ///    combination) in a Hybrid region.
    pub(super) fn advance<S: AcousticStack>(
        &mut self,
        stack: &mut S,
        sources: &[Arc<dyn Source>],
        t: f64,
    ) -> KwaversResult<()> {
        for source in sources {
            let amplitude = source.amplitude(t);
            if amplitude == 0.0 {
                continue;
            }
            let unified = source_field_component(source.source_type());
            let field = Acoustic::from_unified(unified).ok_or_else(|| {
                KwaversError::InvalidInput(format!("hybrid source drives {unified:?}"))
            })?;
            source.create_mask_into(&self.grid, &mut self.source_mask_scratch);
            let mut target = stack.component_mut(field)?;
            leto_ops::zip_mut_with(&mut target, &self.source_mask_scratch.view(), |f, m| {
                *f += amplitude * *m;
            })?;
        }

        for field in Acoustic::ALL {
            field
                .of_mut(&mut self.fdtd_solver.fields)
                .try_assign(&stack.component(field)?)?;
        }
        self.pstd_solver.assign_acoustic_state(
            stack.component(Acoustic::Pressure)?,
            [
                stack.component(Acoustic::VelocityX)?,
                stack.component(Acoustic::VelocityY)?,
                stack.component(Acoustic::VelocityZ)?,
            ],
        )?;

        self.pstd_solver.step_forward()?;
        self.fdtd_solver.step_forward()?;

        for field in Acoustic::ALL {
            let pstd = field.of(&self.pstd_solver.fields);
            let fdtd = field.of(&self.fdtd_solver.fields);
            let mut dst = stack.component_mut(field)?;
            for region in &self.regions {
                let owner = match region.domain_type {
                    DomainType::PSTD => pstd,
                    DomainType::FDTD => fdtd,
                    DomainType::Hybrid => {
                        blend_region(&mut dst, pstd, fdtd, region);
                        continue;
                    }
                };
                let spec = region_slice(region);
                dst.reborrow()
                    .slice_mut(&spec)?
                    .try_assign(&owner.slice(&spec)?)?;
            }
        }
        Ok(())
    }
}

/// `dst = w·pstd + (1 − w)·fdtd` over `region`, with `w` the raised-cosine
/// weight of the distance to the region's nearest face.
fn blend_region(
    dst: &mut ArrayViewMut3<'_, f64>,
    pstd: &Array3<f64>,
    fdtd: &Array3<f64>,
    region: &DomainRegion,
) {
    let (nx, ny, nz) = (
        region.end.0 - region.start.0,
        region.end.1 - region.start.1,
        region.end.2 - region.start.2,
    );
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let distance = i
                    .min(nx - i - 1)
                    .min(j.min(ny - j - 1))
                    .min(k.min(nz - k - 1));
                let w = super::hybrid_pstd_weight(distance as f64, super::HYBRID_BLEND_WIDTH);
                let idx = [region.start.0 + i, region.start.1 + j, region.start.2 + k];
                dst[idx] = w * pstd[idx] + (1.0 - w) * fdtd[idx];
            }
        }
    }
}
