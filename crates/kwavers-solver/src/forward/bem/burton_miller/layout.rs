//! Degrees of freedom of a boundary discretisation: where each unknown sits,
//! which element basis functions it carries, and how vertex data maps to and
//! from it.

use kwavers_math::fft::Complex64;

use super::config::Discretisation;
use crate::forward::bem::field::compute_vertex_normals;
use crate::forward::bem::geometry::triangle_area_normal;
use crate::forward::bem::singular::ApexLocation;

/// Barycentric offset β of the discontinuous collocation points: point m of
/// a triangle has λ_m = 1 − 2β and the other two coordinates β. β = ⅙ puts
/// the points at the degree-2 Gauss points of the triangle (Hammer et al.
/// 1956), the usual choice for discontinuous linear elements.
pub const DISCONTINUOUS_OFFSET: f64 = 1.0 / 6.0;

/// The unknowns of a discretised boundary.
#[derive(Debug, Clone)]
pub struct CollocationLayout {
    /// The discretisation this layout realises.
    pub discretisation: Discretisation,
    /// Collocation point of every unknown (the mesh node of a Galerkin
    /// unknown).
    pub points: Vec<[f64; 3]>,
    /// Outward mesh normal at every collocation point (the element normal
    /// for discontinuous elements, the area-weighted vertex normal for nodal
    /// and Galerkin ones).
    pub normals: Vec<[f64; 3]>,
    /// The unknown carried by local node m of each element.
    pub element_dofs: Vec<[usize; 3]>,
}

impl CollocationLayout {
    /// Build the layout of `discretisation` on a triangle mesh.
    #[must_use]
    pub fn new(
        discretisation: Discretisation,
        vertices: &[[f64; 3]],
        elements: &[[usize; 3]],
    ) -> Self {
        match discretisation {
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => Self {
                discretisation,
                points: vertices.to_vec(),
                normals: compute_vertex_normals(vertices, elements),
                element_dofs: elements.to_vec(),
            },
            Discretisation::DiscontinuousLinear => {
                let mut points = Vec::with_capacity(3 * elements.len());
                let mut normals = Vec::with_capacity(3 * elements.len());
                for elem in elements {
                    let p = elem.map(|v| vertices[v]);
                    let (_, normal) = triangle_area_normal(p[0], p[1], p[2]);
                    for m in 0..3 {
                        points.push(interpolate_point(p, collocation_lambda(m)));
                        normals.push(normal);
                    }
                }
                let element_dofs = (0..elements.len())
                    .map(|e| [3 * e, 3 * e + 1, 3 * e + 2])
                    .collect();
                Self {
                    discretisation,
                    points,
                    normals,
                    element_dofs,
                }
            }
        }
    }

    /// Number of unknowns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the layout has no unknowns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Where collocation point `dof` lies on element `elem` (with vertex
    /// indices `nodes`), or `None` when it is off the element.
    pub(crate) fn apex_on(
        &self,
        dof: usize,
        elem: usize,
        nodes: [usize; 3],
    ) -> Option<ApexLocation> {
        match self.discretisation {
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => nodes
                .iter()
                .position(|&v| v == dof)
                .map(ApexLocation::Vertex),
            Discretisation::DiscontinuousLinear => {
                (dof / 3 == elem).then_some(ApexLocation::Interior(self.points[dof]))
            }
        }
    }

    /// Convert barycentric moments `∫ λ_m f` of one element into moments of
    /// the element basis `∫ N_m f`. Nodal: N = λ. Discontinuous:
    /// `N_m = (λ_m − β)/(1 − 3β)`, the linear Lagrange basis on the three
    /// collocation points (Σ N_m = 1, N_m = δ at the points).
    pub(crate) fn basis_moments(&self, lambda: [Complex64; 3]) -> [Complex64; 3] {
        match self.discretisation {
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => lambda,
            Discretisation::DiscontinuousLinear => {
                let beta = DISCONTINUOUS_OFFSET;
                let total: Complex64 = lambda.iter().sum();
                lambda.map(|l| (l - total * beta) / (1.0 - 3.0 * beta))
            }
        }
    }

    /// Values at the unknowns of a field given at the mesh vertices, by
    /// linear interpolation over each element (exact for nodal layouts).
    #[must_use]
    pub fn from_vertex_values(
        &self,
        elements: &[[usize; 3]],
        vertex_values: &[Complex64],
    ) -> Vec<Complex64> {
        match self.discretisation {
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => vertex_values.to_vec(),
            Discretisation::DiscontinuousLinear => elements
                .iter()
                .flat_map(|elem| {
                    let v = elem.map(|i| vertex_values[i]);
                    (0..3).map(move |m| {
                        let l = collocation_lambda(m);
                        v[0] * l[0] + v[1] * l[1] + v[2] * l[2]
                    })
                })
                .collect(),
        }
    }

    /// Values at the mesh vertices of a field given at the unknowns: each
    /// element's linear field evaluated at its vertices (N_j(vertex m) =
    /// (δ_jm − β)/(1 − 3β)), averaged over the elements sharing a vertex.
    #[must_use]
    pub fn to_vertex_values(
        &self,
        num_vertices: usize,
        elements: &[[usize; 3]],
        dof_values: &[Complex64],
    ) -> Vec<Complex64> {
        match self.discretisation {
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => dof_values.to_vec(),
            Discretisation::DiscontinuousLinear => {
                let beta = DISCONTINUOUS_OFFSET;
                let mut sums = vec![Complex64::ZERO; num_vertices];
                let mut counts = vec![0usize; num_vertices];
                for (elem, dofs) in elements.iter().zip(&self.element_dofs) {
                    let u = dofs.map(|d| dof_values[d]);
                    let mean = (u[0] + u[1] + u[2]) * beta;
                    for (m, &vertex) in elem.iter().enumerate() {
                        sums[vertex] += (u[m] - mean) / (1.0 - 3.0 * beta);
                        counts[vertex] += 1;
                    }
                }
                sums.iter()
                    .zip(counts)
                    .map(|(&s, c)| if c == 0 { s } else { s / c as f64 })
                    .collect()
            }
        }
    }
}

/// Barycentric coordinates of discontinuous collocation point m.
#[must_use]
pub(crate) fn collocation_lambda(m: usize) -> [f64; 3] {
    let mut l = [DISCONTINUOUS_OFFSET; 3];
    l[m] = 2.0f64.mul_add(-DISCONTINUOUS_OFFSET, 1.0);
    l
}

fn interpolate_point(p: [[f64; 3]; 3], l: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|d| l[0] * p[0][d] + l[1] * p[1][d] + l[2] * p[2][d])
}
