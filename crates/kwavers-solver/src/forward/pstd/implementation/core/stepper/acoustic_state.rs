//! Acoustic state that a caller assembles outside `PSTDSolver`.
//!
//! The first-order k-space PSTD state is the split density `(ρx, ρy, ρz)`;
//! pressure is derived from it by the equation of state `p = c²·Σρα`. A
//! pressure written into `fields.p` alone is overwritten by the next EOS
//! evaluation and acts only through `∇p`, so an external pressure (an
//! assembled hybrid field, or a source added to it) must enter the densities.

use super::super::orchestrator::PSTDSolver;
use kwavers_core::error::KwaversResult;
use leto::{Array3, ArrayView3};
use moirai_parallel::{for_each_chunk_triple_mut_enumerated_with, Adaptive};

const DENSE_SPLIT_CHUNK: usize = 4096;

/// Split-density arrays and the pressure that is split over them.
pub(crate) struct SplitDensity<'a> {
    pub(crate) rhox: &'a mut Array3<f64>,
    pub(crate) rhoy: &'a mut Array3<f64>,
    pub(crate) rhoz: &'a mut Array3<f64>,
    pub(crate) pressure: &'a Array3<f64>,
    pub(crate) c0: &'a Array3<f64>,
}

/// Split `pressure` equally over the active density components,
/// `ρα ← combine(ρα, p/(n·c²))` with `n` the number of active axes, and
/// `combine(ρα, 0)` on an inactive axis.
///
/// This is k-Wave's split of an initial pressure, `rhox = p0 ./ (3 .* c.^2)`
/// in 3-D (`kspaceFirstOrder3D.m`, initial conditions; Treeby & Cox 2010,
/// J. Biomed. Opt. 15(2) 021314, Eq. 14). With `combine = assign` it seeds the
/// IVP densities; with `combine = add` it adds a pressure increment so the
/// EOS returns it on the next step.
pub(crate) fn split_pressure_into_density<F>(
    fields: SplitDensity<'_>,
    active: (bool, bool),
    combine: F,
) where
    F: Fn(&mut f64, f64) + Sync + Send,
{
    let SplitDensity {
        rhox,
        rhoy,
        rhoz,
        pressure,
        c0,
    } = fields;
    let (has_y, has_z) = active;
    let divisor = (1 + usize::from(has_y) + usize::from(has_z)) as f64;
    for (shape, what) in [
        (rhoy.shape(), "rhoy"),
        (rhoz.shape(), "rhoz"),
        (pressure.shape(), "pressure"),
        (c0.shape(), "sound speed"),
    ] {
        assert_eq!(
            rhox.shape(),
            shape,
            "invariant: PSTD split-density shape matches {what} shape"
        );
    }
    let share = |p: f64, c: f64| if c > 1e-6 { p / (c * c) / divisor } else { 0.0 };
    let gate = |active: bool, s: f64| if active { s } else { 0.0 };

    if let (Some(rx), Some(ry), Some(rz), Some(p), Some(c)) = (
        rhox.as_slice_mut(),
        rhoy.as_slice_mut(),
        rhoz.as_slice_mut(),
        pressure.as_slice(),
        c0.as_slice(),
    ) {
        for_each_chunk_triple_mut_enumerated_with::<Adaptive, _, _, _, _>(
            rx,
            ry,
            rz,
            DENSE_SPLIT_CHUNK,
            |chunk_index, rx_chunk, ry_chunk, rz_chunk| {
                let start = chunk_index * DENSE_SPLIT_CHUNK;
                for (offset, rho) in rx_chunk.iter_mut().enumerate() {
                    let s = share(p[start + offset], c[start + offset]);
                    combine(rho, s);
                    combine(&mut ry_chunk[offset], gate(has_y, s));
                    combine(&mut rz_chunk[offset], gate(has_z, s));
                }
            },
        );
        return;
    }
    let [nx, ny, nz] = rhox.shape();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let s = share(pressure[[i, j, k]], c0[[i, j, k]]);
                combine(&mut rhox[[i, j, k]], s);
                combine(&mut rhoy[[i, j, k]], gate(has_y, s));
                combine(&mut rhoz[[i, j, k]], gate(has_z, s));
            }
        }
    }
}

impl PSTDSolver {
    /// Active split-density axes `(y, z)`; `x` is always active.
    pub(crate) fn active_density_axes(&self) -> (bool, bool) {
        (self.grid.ny > 1, self.grid.nz > 1)
    }

    /// Replace the acoustic state with an externally assembled `(p, u)`,
    /// keeping the split densities consistent with the new pressure.
    ///
    /// The difference `δp = p − p_own` between the given pressure and the
    /// solver's own last EOS pressure is split into the densities,
    /// `ρα += δp/(n·c²)` (`split_pressure_into_density`). Where the caller
    /// returns the solver's own pressure, `δp = 0` and the directional split
    /// (which the PML acts on per axis) is untouched; foreign pressure, such as
    /// a neighbouring FDTD region or an additive pressure source, enters the
    /// density as k-Wave's additive `p` source does, so the next EOS returns it
    /// instead of dropping it. The pressure-only second-order propagator reads
    /// `fields.p` directly and ignores the densities.
    ///
    /// # Errors
    /// Returns [`kwavers_core::error::KwaversError`] if a view's shape differs
    /// from the solver grid.
    pub(crate) fn assign_acoustic_state(
        &mut self,
        p: ArrayView3<'_, f64>,
        velocity: [ArrayView3<'_, f64>; 3],
    ) -> KwaversResult<()> {
        self.dpx.try_assign(&p)?;
        leto_ops::zip_mut_with(self.dpx.view_mut(), &self.fields.p.view(), |d, own| {
            *d -= *own;
        })?;
        let active = self.active_density_axes();
        split_pressure_into_density(
            SplitDensity {
                rhox: &mut self.rhox,
                rhoy: &mut self.rhoy,
                rhoz: &mut self.rhoz,
                pressure: &self.dpx,
                c0: &self.materials.c0,
            },
            active,
            |rho, share| *rho += share,
        );
        self.fields.p.try_assign(&p)?;
        let [ux, uy, uz] = velocity;
        self.fields.ux.try_assign(&ux)?;
        self.fields.uy.try_assign(&uy)?;
        self.fields.uz.try_assign(&uz)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
