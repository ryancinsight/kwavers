//! Tetrahedral Mesh for 3D Finite Element Methods
//!
//! Provides data structures and algorithms for tetrahedral meshes used in:
//! - Helmholtz equation FEM solvers
//! - Elastic wave propagation
//! - Thermal diffusion problems
//!
//! ## References
//!
//! - Shewchuk (1996): "Triangle: Engineering a 2D quality mesh generator"
//! - Si (2015): "TetGen: A quality tetrahedral mesh generator"

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::application::fixed::{FixedMatrix, FixedVector};
use std::collections::HashMap;

use super::types::{BoundingBox, MeshBoundaryType, MeshNode, MeshStatistics, Tetrahedron};

/// Tetrahedral mesh for 3D FEM
#[derive(Debug, Clone)]
pub struct TetrahedralMesh {
    /// Mesh nodes
    pub nodes: Vec<MeshNode>,
    /// Tetrahedron elements
    pub elements: Vec<Tetrahedron>,
    /// Element adjacency list (element -> neighboring elements)
    pub adjacency: Vec<Vec<usize>>,
    /// Boundary faces (sorted face nodes -> (element index, local face index))
    pub boundary_faces: HashMap<[usize; 3], (usize, usize)>,
    /// Face-to-element connectivity
    pub face_elements: HashMap<[usize; 3], Vec<usize>>,
    /// Mesh bounding box
    pub bounding_box: BoundingBox,
}

impl TetrahedralMesh {
    /// Create empty tetrahedral mesh
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            elements: Vec::new(),
            adjacency: Vec::new(),
            boundary_faces: HashMap::new(),
            face_elements: HashMap::new(),
            bounding_box: BoundingBox {
                min: [f64::INFINITY; 3],
                max: [f64::NEG_INFINITY; 3],
            },
        }
    }

    /// Add node to mesh
    pub fn add_node(&mut self, coordinates: [f64; 3], boundary_type: MeshBoundaryType) -> usize {
        let index = self.nodes.len();
        self.nodes.push(MeshNode {
            coordinates,
            boundary_type,
            index,
        });
        self.update_bounding_box(coordinates);
        index
    }

    /// Add tetrahedron element
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn add_element(&mut self, nodes: [usize; 4], material_id: usize) -> KwaversResult<usize> {
        // Validate node indices
        for &node_idx in &nodes {
            if node_idx >= self.nodes.len() {
                return Err(KwaversError::InvalidInput(format!(
                    "Node index {} out of bounds",
                    node_idx
                )));
            }
        }

        for (face_idx, face) in Self::get_element_faces(nodes).iter().enumerate() {
            let mut sorted_face = *face;
            sorted_face.sort_unstable();

            if let Some(existing) = self.face_elements.get(&sorted_face) {
                if existing.len() >= 2 {
                    return Err(KwaversError::InvalidInput(format!(
                        "Non-manifold face encountered at face_idx {} with nodes {:?}",
                        face_idx, sorted_face
                    )));
                }
            }
        }

        // Calculate element properties
        let volume = self.calculate_tetrahedron_volume(nodes)?;
        let quality = self.calculate_element_quality(nodes, volume);

        let element = Tetrahedron {
            nodes,
            material_id,
            volume,
            quality,
        };

        let element_idx = self.elements.len();
        self.elements.push(element);

        // Update connectivity
        self.update_connectivity(element_idx)?;

        Ok(element_idx)
    }

    /// Calculate tetrahedron volume using scalar triple product
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    fn calculate_tetrahedron_volume(&self, nodes: [usize; 4]) -> KwaversResult<f64> {
        let p0 = self.nodes[nodes[0]].coordinates;
        let p1 = self.nodes[nodes[1]].coordinates;
        let p2 = self.nodes[nodes[2]].coordinates;
        let p3 = self.nodes[nodes[3]].coordinates;

        // Vectors from p0 to other points
        let v1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let v2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let v3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];

        // Scalar triple product: (v1 × v2) · v3
        let cross_x = v1[1].mul_add(v2[2], -(v1[2] * v2[1]));
        let cross_y = v1[2].mul_add(v2[0], -(v1[0] * v2[2]));
        let cross_z = v1[0].mul_add(v2[1], -(v1[1] * v2[0]));

        let determinant = cross_z
            .mul_add(v3[2], cross_x.mul_add(v3[0], cross_y * v3[1]))
            .abs();
        let edge_norm = |[x, y, z]: [f64; 3]| x.hypot(y).hypot(z);
        // Compare with the product of the edge lengths (Hadamard's bound).
        // Both quantities scale with the cube of the element length.
        let bound = edge_norm(v1) * edge_norm(v2) * edge_norm(v3);
        let volume = determinant / 6.0;
        if !volume.is_finite() || volume == 0.0 || determinant <= 1e-12 * bound {
            return Err(KwaversError::InvalidInput(
                "Degenerate tetrahedron with zero, near-zero, or non-finite relative volume"
                    .to_owned(),
            ));
        }

        Ok(volume)
    }

    /// Calculate element quality metric (0-1, higher is better)
    ///
    /// Q = 6√2 * V / (∑_{edges} L_e^2 / 6)^{3/2}
    /// where V is volume and L_e are edge lengths.
    fn calculate_element_quality(&self, nodes: [usize; 4], volume: f64) -> f64 {
        // Calculate edge lengths
        let edges = [
            (nodes[0], nodes[1]),
            (nodes[0], nodes[2]),
            (nodes[0], nodes[3]),
            (nodes[1], nodes[2]),
            (nodes[1], nodes[3]),
            (nodes[2], nodes[3]),
        ];

        let mut edge_sum_sq = 0.0;
        for (i, j) in edges {
            let p1 = self.nodes[i].coordinates;
            let p2 = self.nodes[j].coordinates;
            let dx = p1[0] - p2[0];
            let dy = p1[1] - p2[1];
            let dz = p1[2] - p2[2];
            edge_sum_sq += dz.mul_add(dz, dx.mul_add(dx, dy * dy));
        }

        let rms_edge = (edge_sum_sq / 6.0).sqrt();
        let quality = 6.0 * 2.0_f64.sqrt() * (volume / rms_edge) / rms_edge / rms_edge;
        quality.clamp(0.0, 1.0)
    }

    /// Update mesh connectivity information
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    fn update_connectivity(&mut self, element_idx: usize) -> KwaversResult<()> {
        let nodes = self.elements[element_idx].nodes;
        let faces = Self::get_element_faces(nodes);

        while self.adjacency.len() <= element_idx {
            self.adjacency.push(Vec::new());
        }

        for (face_idx, face) in faces.into_iter().enumerate() {
            // Sort face nodes for consistent hashing
            let mut sorted_face = face;
            sorted_face.sort_unstable();

            // Update face-to-element mapping
            let entry = self.face_elements.entry(sorted_face).or_default();
            entry.push(element_idx);
            if entry.len() > 2 {
                return Err(KwaversError::InvalidInput(format!(
                    "Non-manifold face encountered with nodes {:?}",
                    sorted_face
                )));
            }

            match entry.len() {
                1 => {
                    self.boundary_faces
                        .insert(sorted_face, (element_idx, face_idx));
                }
                2 => {
                    self.boundary_faces.remove(&sorted_face);

                    let other_idx = entry[0];
                    if other_idx != element_idx && !self.adjacency[element_idx].contains(&other_idx)
                    {
                        self.adjacency[element_idx].push(other_idx);
                    }
                    if other_idx != element_idx {
                        while self.adjacency.len() <= other_idx {
                            self.adjacency.push(Vec::new());
                        }
                        if !self.adjacency[other_idx].contains(&element_idx) {
                            self.adjacency[other_idx].push(element_idx);
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Get the 4 triangular faces of a tetrahedron
    fn get_element_faces(nodes: [usize; 4]) -> [[usize; 3]; 4] {
        [
            [nodes[0], nodes[1], nodes[2]], // Face 0: opposite node 3
            [nodes[0], nodes[1], nodes[3]], // Face 1: opposite node 2
            [nodes[0], nodes[2], nodes[3]], // Face 2: opposite node 1
            [nodes[1], nodes[2], nodes[3]], // Face 3: opposite node 0
        ]
    }

    /// Update bounding box with new point
    fn update_bounding_box(&mut self, point: [f64; 3]) {
        for (i, coord) in point.iter().enumerate() {
            self.bounding_box.min[i] = self.bounding_box.min[i].min(*coord);
            self.bounding_box.max[i] = self.bounding_box.max[i].max(*coord);
        }
    }

    /// Boundary triangles wound so that their right-hand normal points out
    /// of the mesh.
    ///
    /// `boundary_faces` keys are sorted node triples (for hashing) and carry
    /// no winding. Each face here is ordered from its owning element: the
    /// normal `(b − a) × (c − a)` is flipped whenever it points towards the
    /// element's fourth (opposite) node, which lies inside the mesh. The list
    /// is sorted by node triple, so it is deterministic. Boundary-integral
    /// kernels and vertex normals take the normal from this winding
    /// (Sauter & Schwab 2011, *Boundary Element Methods*: the
    /// double-layer kernel uses the outward unit normal).
    #[must_use]
    pub fn oriented_boundary_faces(&self) -> Vec<[usize; 3]> {
        let mut keys: Vec<&[usize; 3]> = self.boundary_faces.keys().collect();
        keys.sort_unstable();
        keys.into_iter()
            .map(|&face| {
                let Some(opposite) = self.boundary_faces.get(&face).and_then(|&(element, _)| {
                    self.elements
                        .get(element)
                        .and_then(|e| e.nodes.iter().copied().find(|n| !face.contains(n)))
                }) else {
                    return face;
                };
                let [a, b, c] = face.map(|n| self.nodes[n].coordinates);
                let o = self.nodes[opposite].coordinates;
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let normal = [
                    e1[1].mul_add(e2[2], -(e1[2] * e2[1])),
                    e1[2].mul_add(e2[0], -(e1[0] * e2[2])),
                    e1[0].mul_add(e2[1], -(e1[1] * e2[0])),
                ];
                let inward = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
                let dot = normal[0].mul_add(
                    inward[0],
                    normal[1].mul_add(inward[1], normal[2] * inward[2]),
                );
                if dot > 0.0 {
                    [face[0], face[2], face[1]]
                } else {
                    face
                }
            })
            .collect()
    }

    /// Get mesh statistics
    #[must_use]
    pub fn statistics(&self) -> MeshStatistics {
        let total_volume: f64 = self.elements.iter().map(|e| e.volume).sum();
        let (average_quality, minimum_quality) = if self.elements.is_empty() {
            (0.0, 0.0)
        } else {
            let average_quality =
                self.elements.iter().map(|e| e.quality).sum::<f64>() / self.elements.len() as f64;
            let minimum_quality = self
                .elements
                .iter()
                .map(|e| e.quality)
                .fold(f64::INFINITY, f64::min);
            (average_quality, minimum_quality)
        };

        MeshStatistics {
            num_nodes: self.nodes.len(),
            num_elements: self.elements.len(),
            num_boundary_faces: self.boundary_faces.len(),
            total_volume,
            average_quality,
            minimum_quality,
        }
    }

    /// Find elements containing a point
    #[must_use]
    pub fn locate_point(&self, point: [f64; 3]) -> Vec<usize> {
        let mut containing_elements = Vec::new();

        if !self.point_in_bounding_box(point) {
            return containing_elements;
        }

        for (idx, element) in self.elements.iter().enumerate() {
            if self.point_in_element(point, element) {
                containing_elements.push(idx);
            }
        }

        containing_elements
    }

    /// Check if point is inside tetrahedron (barycentric coordinates)
    fn point_in_element(&self, point: [f64; 3], element: &Tetrahedron) -> bool {
        let a = self.nodes[element.nodes[0]].coordinates;
        let b = self.nodes[element.nodes[1]].coordinates;
        let c = self.nodes[element.nodes[2]].coordinates;
        let d = self.nodes[element.nodes[3]].coordinates;

        let a = FixedVector::new([a[0], a[1], a[2]]);
        let b = FixedVector::new([b[0], b[1], b[2]]);
        let c = FixedVector::new([c[0], c[1], c[2]]);
        let d = FixedVector::new([d[0], d[1], d[2]]);
        let p = FixedVector::new([point[0], point[1], point[2]]);

        let m = FixedMatrix::from_columns([b - a, c - a, d - a]);
        let Some(inv) = m.try_inverse() else {
            return false;
        };

        let uvw = inv * (p - a);
        let u = uvw[0];
        let v = uvw[1];
        let w = uvw[2];
        let t = 1.0 - u - v - w;

        let eps = 1e-12;
        u >= -eps && v >= -eps && w >= -eps && t >= -eps
    }

    fn point_in_bounding_box(&self, point: [f64; 3]) -> bool {
        let eps = 1e-12;
        point[0] >= self.bounding_box.min[0] - eps
            && point[0] <= self.bounding_box.max[0] + eps
            && point[1] >= self.bounding_box.min[1] - eps
            && point[1] <= self.bounding_box.max[1] + eps
            && point[2] >= self.bounding_box.min[2] - eps
            && point[2] <= self.bounding_box.max[2] + eps
    }
}

impl Default for TetrahedralMesh {
    fn default() -> Self {
        Self::new()
    }
}
