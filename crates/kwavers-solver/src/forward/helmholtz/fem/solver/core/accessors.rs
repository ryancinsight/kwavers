use super::FemHelmholtzSolver;
use kwavers_boundary::{FemBoundaryFace, FemBoundaryManager};
use kwavers_math::fft::Complex64;
use kwavers_mesh::TetrahedralMesh;
use leto::Array1;

impl FemHelmholtzSolver {
    /// Borrow the assembled right-hand side vector.
    #[must_use]
    pub fn rhs(&self) -> &Array1<Complex64> {
        &self.rhs
    }

    /// Borrow the tetrahedral mesh owned by the solver.
    #[must_use]
    pub fn mesh(&self) -> &TetrahedralMesh {
        &self.mesh
    }

    /// Mutable reference to the boundary condition manager.
    #[must_use]
    pub fn boundary_manager(&mut self) -> &mut FemBoundaryManager {
        &mut self.boundary_manager
    }

    /// Immutable reference to the boundary condition manager.
    #[must_use]
    pub fn boundary_manager_ref(&self) -> &FemBoundaryManager {
        &self.boundary_manager
    }

    /// Nodal solution vector u_h.
    #[must_use]
    pub fn solution(&self) -> &Array1<Complex64> {
        &self.solution
    }

    /// The mesh's boundary triangles whose centroid satisfies `keep`, with
    /// their areas, for the surface-integral Robin and radiation conditions
    /// of [`FemBoundaryManager`]. Faces are in the mesh's deterministic
    /// boundary order.
    #[must_use]
    pub fn boundary_faces_where(&self, keep: impl Fn([f64; 3]) -> bool) -> Vec<FemBoundaryFace> {
        self.mesh
            .oriented_boundary_faces()
            .into_iter()
            .filter_map(|nodes| {
                let vertices = nodes.map(|n| self.mesh.nodes[n].coordinates);
                let centroid = std::array::from_fn(|d| {
                    (vertices[0][d] + vertices[1][d] + vertices[2][d]) / 3.0
                });
                keep(centroid).then(|| FemBoundaryFace::from_vertices(nodes, vertices))
            })
            .collect()
    }
}
