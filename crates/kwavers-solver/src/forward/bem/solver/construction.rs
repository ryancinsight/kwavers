use super::{BemConfig, BemSolver};
use kwavers_boundary::BemBoundaryManager;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use std::collections::HashMap;

impl BemSolver {
    /// Create BEM solver directly from pre-extracted boundary vertices and triangles.
    ///
    /// Use this constructor when the boundary surface has already been extracted.
    /// Triangles must follow CCW outward-normal winding convention.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn new(
        config: BemConfig,
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[usize; 3]>,
    ) -> KwaversResult<Self> {
        let n = vertices.len();
        for tri in &triangles {
            for &idx in tri {
                if idx >= n {
                    return Err(KwaversError::InvalidInput(format!(
                        "BEM triangle index {} out of bounds (vertices: {})",
                        idx, n
                    )));
                }
            }
        }
        Ok(Self {
            config,
            vertices,
            triangles,
            global_to_local_node: HashMap::new(),
            boundary_manager: BemBoundaryManager::new(),
            cbie: None,
            rigid_system: None,
            complex_workspace: Default::default(),
        })
    }

    /// Create BEM solver by extracting the boundary surface from a tetrahedral mesh.
    ///
    /// Only faces shared by exactly one element (boundary faces) are included,
    /// wound outward by [`TetrahedralMesh::oriented_boundary_faces`] (the
    /// element's fourth node is inside). Local nodes are the boundary nodes
    /// in ascending global index and the triangles follow the sorted face
    /// keys, so two solvers built from the same mesh agree node for node; the
    /// order used to follow the iteration of the mesh's face hash map
    /// (kwavers #1916).
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if a boundary face's
    ///   element is missing or has no node off the face (a degenerate
    ///   element), so the face cannot be oriented.
    ///
    pub fn from_mesh(config: BemConfig, mesh: &TetrahedralMesh) -> KwaversResult<Self> {
        for (face, &(element, _)) in &mesh.boundary_faces {
            let interior = mesh
                .elements
                .get(element)
                .and_then(|e| e.nodes.iter().find(|n| !face.contains(n)));
            if interior.is_none() {
                return Err(KwaversError::InvalidInput(format!(
                    "BEM mesh boundary face {face:?} of element {element} has no interior \
                     node: degenerate or missing element"
                )));
            }
        }
        let faces = mesh.oriented_boundary_faces();
        let mut global: Vec<usize> = faces.iter().flatten().copied().collect();
        global.sort_unstable();
        global.dedup();
        // `global` is sorted and holds every face node, so the partition
        // point is the node's position.
        let local = |g: usize| global.partition_point(|&id| id < g);
        let triangles = faces.iter().map(|face| face.map(local)).collect();
        let vertices = global.iter().map(|&g| mesh.nodes[g].coordinates).collect();
        let global_to_local_node = global
            .iter()
            .enumerate()
            .map(|(l, &g)| (g, l))
            .collect::<HashMap<_, _>>();

        Ok(Self {
            config,
            vertices,
            triangles,
            global_to_local_node,
            boundary_manager: BemBoundaryManager::new(),
            cbie: None,
            rigid_system: None,
            complex_workspace: Default::default(),
        })
    }
}
