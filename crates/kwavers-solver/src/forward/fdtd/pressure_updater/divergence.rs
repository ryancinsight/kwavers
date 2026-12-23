//! Staggered-grid velocity divergence computation.

use crate::geometry::SolverGeometry;
use kwavers_core::error::KwaversResult;
use leto_ops::Axis;

use super::super::solver::FdtdSolver;

impl FdtdSolver {
    /// Compute velocity divergence on a staggered grid.
    ///
    /// `div(v) = ∂ux/∂x + ∂uy/∂y + ∂uz/∂z`
    ///
    /// Uses the staggered operator's divergence, the exact negative adjoint of
    /// the gradient the velocity update applies, at the configured order. That
    /// adjointness is what makes the leapfrog symplectic: with a one-sided
    /// boundary closure instead, a lossless standing wave grew its energy by
    /// nearly five orders of magnitude over two thousand steps (KW-SOL-081).
    ///
    /// For `CylindricalAS` geometry the cylindrical `ur/r` correction is added.
    /// CPML gradient corrections are applied per-direction when enabled.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(crate) fn compute_divergence_components_staggered(&mut self) -> KwaversResult<()> {
        if let Some(drp) = &self.drp_operator {
            drp.divergence_into(Axis::X, self.fields.ux.view(), self.dvx_scratch.view_mut());
            drp.divergence_into(Axis::Y, self.fields.uy.view(), self.dvy_scratch.view_mut());
            drp.divergence_into(
                Axis::Z,
                self.fields.uz.view(),
                self.divergence_scratch.view_mut(),
            );
            if let Some(ref mut cpml) = self.cpml_boundary {
                cpml.update_and_apply_v_gradient_correction(&mut self.dvx_scratch, 0);
                cpml.update_and_apply_v_gradient_correction(&mut self.dvy_scratch, 1);
                cpml.update_and_apply_v_gradient_correction(&mut self.divergence_scratch, 2);
            }
            return Ok(());
        }
        self.leapfrog_operator.divergence_into(
            Axis::X,
            self.fields.ux.view(),
            &mut self.dvx_scratch.view_mut(),
        )?;
        self.leapfrog_operator.divergence_into(
            Axis::Y,
            self.fields.uy.view(),
            &mut self.dvy_scratch.view_mut(),
        )?;
        self.leapfrog_operator.divergence_into(
            Axis::Z,
            self.fields.uz.view(),
            &mut self.divergence_scratch.view_mut(),
        )?;

        if self.config.geometry == SolverGeometry::CylindricalAS {
            let dz = self.grid.dz;
            let [nx, _ny, nz] = self.divergence_scratch.shape();
            let uz_view = self.fields.uz.view();
            // At r = 0, odd radial-velocity symmetry (u_r[-1] = -u_r[0]) yields
            // (1/r) ∂(r u_r)/∂r = 2 ∂u_r/∂r = 2 (u_r[0] - (-u_r[0])) / dz = 4 u_r[0] / dz.
            for i in 0..nx {
                self.divergence_scratch[[i, 0, 0]] = 4.0 * uz_view[[i, 0, 0]] / dz;
            }
            for k in 1..nz {
                let r_center = k as f64 * dz;
                // Borrow disjoint slices from `fields.uz` and `divergence_scratch` without
                // intermediate Vec allocation; split_at avoids overlapping borrows.
                let uz_k = uz_view
                    .slice(&[(0, nx, 1), (0, 1, 1), (k, k + 1, 1)])
                    .unwrap();
                let uz_km1 = uz_view
                    .slice(&[(0, nx, 1), (0, 1, 1), (k - 1, k, 1)])
                    .unwrap();
                let mut dvz_k = self
                    .divergence_scratch
                    .slice_mut(&[(0, nx, 1), (0, 1, 1), (k, k + 1, 1)])
                    .unwrap();
                leto_ops::zip_mut_with(&mut dvz_k, (&uz_k, &uz_km1), |d, (uk, ukm1)| {
                    *d += (*uk + *ukm1) / (2.0 * r_center);
                })
                .expect("invariant: cylindrical divergence slice shapes match");
            }
        }

        if let Some(ref mut cpml) = self.cpml_boundary {
            cpml.update_and_apply_v_gradient_correction(&mut self.dvx_scratch, 0);
            cpml.update_and_apply_v_gradient_correction(&mut self.dvy_scratch, 1);
            cpml.update_and_apply_v_gradient_correction(&mut self.divergence_scratch, 2);
        }

        Ok(())
    }
}
