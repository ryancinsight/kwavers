use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_solver::utilities::interpolation::{ConservationMode, UtilConservativeInterpolator};
use leto::{Array3, ArrayView3};

/// One-shot conservative projection. Repeated domain transfers reuse the
/// same solver operator through [`super::MultiPhysicsFieldCoupler`].
#[derive(Debug, Default)]
pub struct MultiPhysicsConservationEnforcer;

impl MultiPhysicsConservationEnforcer {
    /// Create a conservation enforcer.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Entries (source i, j, k, overlap / target volume) for a single cell.
    /// Empty for invalid grids, out-of-range indices or no overlap.
    #[must_use]
    pub fn conservative_quadrature_weights(
        target_i: usize,
        target_j: usize,
        target_k: usize,
        target_grid: &Grid,
        source_grid: &Grid,
    ) -> Vec<(usize, usize, usize, f64)> {
        let Ok(plan) =
            UtilConservativeInterpolator::new(source_grid, target_grid, ConservationMode::All)
        else {
            return Vec::new();
        };
        plan.weights(target_i, target_j, target_k).collect()
    }

    /// Preserve the full integral of source cell averages. The domain starts
    /// at the origin and spans one spacing per cell. Exterior values are zero.
    ///
    /// # Errors
    /// Rejects invalid fields and grids or a target that clips the source.
    /// For intentional clipping use [`UtilConservativeInterpolator`] and
    /// inspect [`UtilConservativeInterpolator::source_coverage`].
    pub fn conservative_interpolate(
        &self,
        source_field: &ArrayView3<f64>,
        source_grid: &Grid,
        target_grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        let plan =
            UtilConservativeInterpolator::new(source_grid, target_grid, ConservationMode::All)?;
        // Allow rounding of the three ratios at coincident outer faces.
        if plan.source_coverage() < 1.0 - 8.0 * f64::EPSILON {
            return Err(KwaversError::InvalidInput(format!(
                "Target covers only {:.15} of the source volume",
                plan.source_coverage()
            )));
        }
        plan.remap(source_field)
    }

    /// Relative change of the volume integral of an energy density.
    ///
    /// # Errors
    /// Rejects invalid grids or shapes, nonfinite integrals and zero reference.
    pub fn audit_energy_conservation(
        source_field: &ArrayView3<f64>,
        source_grid: &Grid,
        target_field: &ArrayView3<f64>,
        target_grid: &Grid,
    ) -> KwaversResult<f64> {
        UtilConservativeInterpolator::relative_integral_error(
            source_field,
            source_grid,
            target_field,
            target_grid,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Phase E tests ─────────────────────────────────────────────────────────

    /// Conservative same-grid interpolation is the identity: energy error < 1e-12.
    ///
    /// ## Theorem (Farhat et al. 1998, §3)
    ///
    /// When source and target grids are identical, conservative_interpolate returns
    /// the source field unchanged. Hence E_src = E_tgt exactly.
    ///
    /// We verify: |E_src − E_tgt| / |E_src| < 1e-12.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_conservative_same_grid() {
        let grid = Grid::new(8, 8, 8, 0.001, 0.001, 0.001).unwrap();
        let enforcer = MultiPhysicsConservationEnforcer::new();

        // Fill with non-trivial values (linear profile)
        let mut field = Array3::<f64>::zeros((8, 8, 8));
        for i in 0..8usize {
            for j in 0..8usize {
                for k in 0..8usize {
                    field[[i, j, k]] = (i + 2 * j + 3 * k) as f64 * 0.1;
                }
            }
        }

        let result = enforcer
            .conservative_interpolate(&field.view(), &grid, &grid)
            .unwrap();

        let err = MultiPhysicsConservationEnforcer::audit_energy_conservation(
            &field.view(),
            &grid,
            &result.view(),
            &grid,
        )
        .unwrap();

        assert!(
            err < 1e-12,
            "same-grid energy error {err:.3e} exceeds 1e-12"
        );
    }

    #[test]
    fn nonconstant_coarsening_preserves_cell_averages_and_integral() {
        let src = Grid::new(16, 16, 16, 0.001, 0.001, 0.001).unwrap();
        let tgt = Grid::new(8, 8, 8, 0.002, 0.002, 0.002).unwrap();
        for gaussian in [false, true] {
            let mut field = Array3::zeros((16, 16, 16));
            for i in 0..16 {
                for j in 0..16 {
                    for k in 0..16 {
                        field[[i, j, k]] = if gaussian {
                            (-((i as f64 - 3.0).powi(2)
                                + (j as f64 - 4.0).powi(2)
                                + (k as f64 - 2.0).powi(2))
                                / 8.0)
                                .exp()
                        } else {
                            (i + 2 * j + 3 * k) as f64
                        };
                    }
                }
            }
            let result = MultiPhysicsConservationEnforcer::new()
                .conservative_interpolate(&field.view(), &src, &tgt)
                .unwrap();
            let error = MultiPhysicsConservationEnforcer::audit_energy_conservation(
                &field.view(),
                &src,
                &result.view(),
                &tgt,
            )
            .unwrap();
            assert!(error < 1e-12, "relative error {error}");
            if !gaussian {
                for i in 0..8 {
                    for j in 0..8 {
                        for k in 0..8 {
                            let expected = (2 * i + 4 * j + 6 * k + 3) as f64;
                            assert!((result[[i, j, k]] - expected).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn audit_rejects_invalid_fields() {
        let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
        let src = Array3::ones((2, 2, 2));
        for bad in [
            Array3::from_elem([2, 2, 2], f64::NAN),
            Array3::ones((2, 3, 2)),
        ] {
            assert!(MultiPhysicsConservationEnforcer::audit_energy_conservation(
                &src.view(),
                &grid,
                &bad.view(),
                &grid
            )
            .is_err());
        }
    }

    #[test]
    fn one_shot_projection_rejects_clipping_and_zero_extends_padding() {
        let source = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
        let mut target = source.clone();
        target.origin[0] = 0.5;
        let field = Array3::ones((2, 2, 2));
        let enforcer = MultiPhysicsConservationEnforcer::new();
        assert!(enforcer
            .conservative_interpolate(&field.view(), &source, &target)
            .is_err());
        target.origin[0] = -0.5;
        target.nx = 4;
        let padded = enforcer
            .conservative_interpolate(&field.view(), &source, &target)
            .unwrap();
        for (i, expected) in [0.5, 1.0, 0.5, 0.0].into_iter().enumerate() {
            assert_eq!(padded[[i, 0, 0]], expected);
            let row = MultiPhysicsConservationEnforcer::conservative_quadrature_weights(
                i, 0, 0, &target, &source,
            );
            assert_eq!(row.iter().map(|w| w.3).sum::<f64>(), expected);
        }
    }
}
