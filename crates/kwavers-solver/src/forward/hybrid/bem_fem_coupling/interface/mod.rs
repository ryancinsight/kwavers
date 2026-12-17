use kwavers_core::error::KwaversResult;
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use std::collections::HashMap;

#[cfg(test)]
mod tests;

/// Interface definition between FEM and BEM domains
#[derive(Debug, Clone)]
pub struct BemFemInterface {
    /// FEM mesh nodes at interface
    pub fem_interface_nodes: Vec<usize>,
    /// BEM boundary elements at interface
    pub bem_interface_elements: Vec<usize>,
    /// Interface mapping (FEM node index → BEM element index)
    pub node_element_mapping: HashMap<usize, usize>,
    /// Interface quadrature points and weights
    pub quadrature_points: Vec<(f64, f64, f64)>,
    pub quadrature_weights: Vec<f64>,
    /// Interface normals (pointing from FEM to BEM domain)
    pub interface_normals: Vec<(f64, f64, f64)>,
}

impl BemFemInterface {
    /// Create BEM-FEM interface from FEM mesh and BEM boundary
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(fem_mesh: &TetrahedralMesh, bem_boundary: &[usize]) -> KwaversResult<Self> {
        // Find FEM nodes that lie on the BEM boundary
        let mut fem_interface_nodes = Vec::new();
        let mut node_element_mapping = HashMap::new();

        // For each FEM node, check if it's on the BEM boundary
        for (node_idx, node) in fem_mesh.nodes.iter().enumerate() {
            // Check if this node is on the BEM interface
            // This would typically involve geometric checks or pre-computed mappings
            let is_interface = Self::is_node_on_interface(node, bem_boundary, fem_mesh);

            if is_interface {
                fem_interface_nodes.push(node_idx);

                // Find corresponding BEM element (simplified)
                // In practice, this would involve more sophisticated geometric queries
                let bem_element =
                    Self::find_corresponding_bem_element(node, bem_boundary, fem_mesh)?;
                node_element_mapping.insert(node_idx, bem_element);
            }
        }

        // Generate interface geometry
        let (quadrature_points, quadrature_weights) =
            Self::generate_interface_quadrature(&fem_interface_nodes, fem_mesh);
        let interface_normals = Self::compute_interface_normals(&fem_interface_nodes, fem_mesh);

        Ok(Self {
            fem_interface_nodes,
            bem_interface_elements: bem_boundary.to_vec(),
            node_element_mapping,
            quadrature_points,
            quadrature_weights,
            interface_normals,
        })
    }

    /// Check if a FEM node lies on the BEM interface
    fn is_node_on_interface(
        node: &kwavers_mesh::tetrahedral::MeshNode,
        bem_boundary: &[usize],
        fem_mesh: &TetrahedralMesh,
    ) -> bool {
        // Fast path: if the node index is explicitly in the boundary list
        if bem_boundary.contains(&node.index) {
            return true;
        }

        // Geometric check: check if node coordinates lie on the boundary surface defined by BEM elements
        // Since bem_boundary contains node indices, we check proximity to any of these nodes.
        let tolerance_sq = 1e-12; // Corresponding to 1e-6 distance

        for &bem_node_idx in bem_boundary {
            if let Some(bem_node) = fem_mesh.nodes.get(bem_node_idx) {
                let dx = node.coordinates[0] - bem_node.coordinates[0];
                let dy = node.coordinates[1] - bem_node.coordinates[1];
                let dz = node.coordinates[2] - bem_node.coordinates[2];

                if dz.mul_add(dz, dx.mul_add(dx, dy * dy)) < tolerance_sq {
                    return true;
                }
            }
        }

        false
    }

    /// Find corresponding BEM element for a FEM node
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn find_corresponding_bem_element(
        node: &kwavers_mesh::tetrahedral::MeshNode,
        bem_boundary: &[usize],
        fem_mesh: &TetrahedralMesh,
    ) -> KwaversResult<usize> {
        bem_boundary
            .iter()
            .copied()
            .filter_map(|idx| {
                fem_mesh.nodes.get(idx).map(|bem_node| {
                    let dx = node.coordinates[0] - bem_node.coordinates[0];
                    let dy = node.coordinates[1] - bem_node.coordinates[1];
                    let dz = node.coordinates[2] - bem_node.coordinates[2];
                    let dist_sq = dz.mul_add(dz, dx.mul_add(dx, dy * dy));
                    (dist_sq, idx)
                })
            })
            .min_by(|(d1, _), (d2, _)| d1.total_cmp(d2))
            .map(|(_, idx)| idx)
            .ok_or_else(|| {
                kwavers_core::error::KwaversError::InvalidInput(
                    "Could not find corresponding BEM element: boundary list empty or invalid indices".to_owned(),
                )
            })
    }

    /// Generate quadrature points and weights for interface integration
    fn generate_interface_quadrature(
        fem_nodes: &[usize],
        fem_mesh: &TetrahedralMesh,
    ) -> (Vec<(f64, f64, f64)>, Vec<f64>) {
        let mut points = Vec::new();
        let mut weights = Vec::new();

        for &node_idx in fem_nodes {
            if let Some(node) = fem_mesh.nodes.get(node_idx) {
                points.push((
                    node.coordinates[0],
                    node.coordinates[1],
                    node.coordinates[2],
                ));
                weights.push(1.0 / (fem_nodes.len()) as f64); // Equal weights
            }
        }

        (points, weights)
    }

    /// Compute interface normals
    pub(super) fn compute_interface_normals(
        fem_nodes: &[usize],
        fem_mesh: &TetrahedralMesh,
    ) -> Vec<(f64, f64, f64)> {
        let mut normals = Vec::new();
        let mut accumulated_normals: HashMap<usize, [f64; 3]> = HashMap::new();

        // Accumulate area-weighted normals of the outward-wound boundary
        // faces (unnormalised cross products are twice the face area).
        for face in fem_mesh.oriented_boundary_faces() {
            let [v1, v2, v3] = face.map(|n| fem_mesh.nodes[n].coordinates);
            let face_normal = vec3_cross(vec3_sub(v2, v1), vec3_sub(v3, v1));
            for idx in face {
                accumulated_normals
                    .entry(idx)
                    .and_modify(|n| *n = vec3_add(*n, face_normal))
                    .or_insert(face_normal);
            }
        }

        for &node_idx in fem_nodes {
            if let Some(normal) = accumulated_normals.get(&node_idx) {
                let norm = vec3_norm(*normal);
                if norm > 1e-12 {
                    let n = vec3_scale(*normal, 1.0 / norm);
                    normals.push((n[0], n[1], n[2]));
                } else {
                    normals.push((0.0, 0.0, 1.0)); // Fallback for degenerate geometry
                }
            } else {
                // Node might not be on the boundary mesh stored in boundary_faces
                // or mesh connectivity issue. Return default.
                normals.push((0.0, 0.0, 1.0));
            }
        }

        normals
    }
}

#[inline]
fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    vec3_dot(v, v).sqrt()
}
