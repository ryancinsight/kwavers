use super::assembly::{assemble_cbie, csr_to_dense, Assembled};
use super::BemSolver;
use crate::forward::bem::{
    field::BemSolution,
    geometry::FlatTriangle,
    integrals::{element_moments, Admissibility},
    kernels::layer_kernels,
};
use kwavers_boundary::BemBoundaryManager;
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use leto::Array1;
use moirai_parallel::{map_collect_with, Adaptive};

impl BemSolver {
    /// Drop the cached system matrices.
    ///
    /// The caches are keyed by the assembler configuration (wavenumber,
    /// coupling, side, discretisation) and the mesh they were built for, so
    /// a change of either, including an in-place edit of [`Self::vertices`]
    /// or [`Self::triangles`], reassembles by itself; this only frees their
    /// memory.
    pub fn invalidate_matrix(&mut self) {
        self.cbie = None;
        self.rigid_system = None;
    }

    /// Get mutable reference to boundary condition manager
    #[must_use]
    pub fn boundary_manager(&mut self) -> &mut BemBoundaryManager {
        &mut self.boundary_manager
    }

    /// Get reference to boundary condition manager
    #[must_use]
    pub fn boundary_manager_ref(&self) -> &BemBoundaryManager {
        &self.boundary_manager
    }

    /// Get local BEM node index for a global mesh node index
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    #[must_use]
    pub fn local_index(&self, global_idx: usize) -> Option<usize> {
        self.global_to_local_node.get(&global_idx).copied()
    }

    /// Solve the BEM system applying boundary conditions at `wavenumber`.
    ///
    /// `wavenumber` becomes [`super::BemConfig::wavenumber`]; H and G are
    /// reassembled unless the cached ones were built at it (kwavers #1910).
    ///
    /// The dense system is solved by GMRES (or by Gaussian elimination with
    /// [`super::BemConfig::use_direct_solver`]).
    ///
    /// # Errors
    /// Returns [`kwavers_core::error::KwaversError::InvalidInput`] for an
    /// empty mesh, a numerical error if GMRES does not reach
    /// [`super::BemConfig::tolerance`] within
    /// [`super::BemConfig::max_iterations`], and propagates assembly errors.
    pub fn solve(
        &mut self,
        wavenumber: f64,
        source_terms: Option<&Array1<Complex64>>,
    ) -> KwaversResult<BemSolution> {
        if self.vertices.is_empty() {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "BEM solve: the boundary mesh has no vertices".to_owned(),
            ));
        }
        self.config.wavenumber = wavenumber;
        let config = self.cbie_config();
        let cbie = Assembled::take_or_build(
            &mut self.cbie,
            config,
            &self.vertices,
            &self.triangles,
            assemble_cbie,
        )?;
        let system =
            self.boundary_manager
                .assemble_bem_system(&cbie.value.h, &cbie.value.g, wavenumber);
        self.cbie = Some(cbie);
        let (a_matrix, mut b_vector) = system?;

        if let Some(sources) = source_terms {
            for (dst, src) in b_vector.iter_mut().zip(sources.iter()) {
                *dst += *src;
            }
        }

        let x = self.solve_dense(&csr_to_dense(&a_matrix), &b_vector)?;
        let (boundary_pressure, boundary_velocity) =
            self.boundary_manager.reconstruct_solution(&x, wavenumber);

        Ok(BemSolution {
            boundary_pressure,
            boundary_velocity,
            wavenumber,
        })
    }

    /// Compute scattered field at evaluation points using the BEM representation formula,
    /// with the single- and double-layer kernels of `kernels.rs`.
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::InvalidInput`] if the
    ///   evaluation points are not contiguous.
    pub fn compute_scattered_field(
        &self,
        evaluation_points: &Array1<[f64; 3]>,
        solution: &BemSolution,
    ) -> KwaversResult<Array1<Complex64>> {
        let k = solution.wavenumber;

        let points_slice = evaluation_points.as_slice().ok_or_else(|| {
            kwavers_core::error::KwaversError::InvalidInput(
                "Evaluation points array must be contiguous for parallel processing".to_owned(),
            )
        })?;

        let shapes = FlatTriangle::mesh(&self.vertices, &self.triangles);
        let results: Vec<Complex64> =
            map_collect_with::<Adaptive, _, _, _>(points_slice, |&r_eval| {
                self.triangles
                    .iter()
                    .zip(&shapes)
                    .map(|(&element, shape)| {
                        let (nodes, n_y) = (shape.corners, shape.normal);
                        // Single and double layer; the field point has no
                        // normal, so K' (whose n_x is a placeholder) is dropped.
                        let [g_res, h_res] = element_moments(
                            |y| {
                                let [s, d, _] = layer_kernels(k, r_eval, n_y, y, n_y);
                                [s, d]
                            },
                            nodes,
                            r_eval,
                            Admissibility::STANDARD.at_wavenumber(k).for_element(shape),
                        );
                        (0..3)
                            .map(|m| {
                                g_res[m] * solution.boundary_velocity[element[m]]
                                    - h_res[m] * solution.boundary_pressure[element[m]]
                            })
                            .sum::<Complex64>()
                    })
                    .sum()
            });

        // Indexed collection preserves point order. A rank-one layout of
        // exactly this length can take ownership without moving any samples.
        Array1::from_vec(results.len(), results).map_err(Into::into)
    }
}
