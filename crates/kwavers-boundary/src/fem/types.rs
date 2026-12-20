//! Types for FEM boundary conditions.

use kwavers_math::fft::Complex64;

/// How a boundary mass `c ∫_Γ φ_i φ_j dS` is assembled on P1 triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundaryMassScheme {
    /// Consistent (Galerkin) boundary mass, exact for P1:
    /// `∫_T φ_i φ_j dS = |T| (1 + δ_ij) / 12` (Zienkiewicz, Taylor & Zhu 2013,
    /// *The Finite Element Method*, 7th ed., eq. 6.42 restricted to a face).
    #[default]
    Consistent,
    /// Row-sum lumped boundary mass `|T| / 3` on each face vertex. Same total
    /// as the consistent mass and diagonal, at the cost of a larger
    /// dispersion error.
    Lumped,
}

/// A P1 boundary triangle: three global node indices and its area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FemBoundaryFace {
    /// Global node indices of the triangle's vertices.
    pub nodes: [usize; 3],
    /// Triangle area `|T|` (m² for a mesh in metres).
    pub area: f64,
}

impl FemBoundaryFace {
    /// A face from its vertex coordinates; the area is
    /// `|(p1 − p0) × (p2 − p0)| / 2`.
    #[must_use]
    pub fn from_vertices(nodes: [usize; 3], vertices: [[f64; 3]; 3]) -> Self {
        let [p0, p1, p2] = vertices;
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1].mul_add(e2[2], -(e1[2] * e2[1])),
            e1[2].mul_add(e2[0], -(e1[0] * e2[2])),
            e1[0].mul_add(e2[1], -(e1[1] * e2[0])),
        ];
        let area = 0.5 * cross[0].hypot(cross[1]).hypot(cross[2]);
        Self { nodes, area }
    }
}

/// Boundary condition types for FEM/variational methods.
///
/// Sign convention: the assembled operator is `A = K − k²M` from the weak
/// form of `−∇²u − k²u = f`, whose boundary term is `−∫_Γ (∂u/∂n) v dS`
/// with `n` the outward normal (Ihlenburg 1998, *Finite Element Analysis of
/// Acoustic Scattering*, §2.1).
#[derive(Debug, Clone)]
pub enum FemBoundaryCondition {
    /// Dirichlet: u = g on boundary nodes
    Dirichlet(Vec<(usize, Complex64)>),
    /// Neumann: nodal load `f_i += g_i` with `g_i = ∫_Γ (∂u/∂n) φ_i dS`
    Neumann(Vec<(usize, Complex64)>),
    /// Robin `∂u/∂n + αu = g`, lumped and pre-integrated per node
    /// `(node, α_i, g_i)`: `A_ii += α_i`, `f_i += g_i`, where the caller
    /// supplies `α_i = ∫_Γ α φ_i dS` and `g_i = ∫_Γ g φ_i dS`.
    Robin(Vec<(usize, f64, Complex64)>),
    /// First-order Sommerfeld/impedance `∂u/∂n − iku = 0`, lumped per node
    /// `(node, w_i)` with boundary weight `w_i = ∫_Γ φ_i dS` (tributary
    /// area): `A_ii += −ik w_i`.
    Radiation(Vec<(usize, f64)>),
    /// Robin `∂u/∂n + αu = g` integrated over boundary triangles:
    /// `A += α ∫_Γ φ_i φ_j dS`, `f_i += g ∫_Γ φ_i dS`.
    RobinSurface {
        /// Boundary triangles carrying the condition.
        faces: Vec<FemBoundaryFace>,
        /// Robin coefficient α (complex for an impedance boundary).
        alpha: Complex64,
        /// Robin data g.
        g: Complex64,
        /// Boundary-mass assembly.
        scheme: BoundaryMassScheme,
    },
    /// First-order Sommerfeld `∂u/∂n − iku = 0` integrated over boundary
    /// triangles: Robin with `α = −ik`, `g = 0`.
    RadiationSurface {
        /// Boundary triangles carrying the condition.
        faces: Vec<FemBoundaryFace>,
        /// Boundary-mass assembly.
        scheme: BoundaryMassScheme,
    },
}
