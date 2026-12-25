//! Galerkin assembly of the Burton–Miller operators on continuous
//! piecewise-linear elements.
//!
//! Every operator is tested with the hat functions φ_i of the mesh nodes:
//! `A_ij = ⟨A φ_j, φ_i⟩ = ∫_Γ φ_i(x) (A φ_j)(x) dA_x`. The weakly and strongly
//! singular operators S, K, K' come from the pair moments of
//! `element_pairs.rs`; the free terms become the mass matrix
//! `M_ij = ∫ φ_i φ_j` (the jump relations hold in L², so edges and corners of
//! the polyhedron, a null set, need no solid-angle correction).
//!
//! # Maue's form of the hypersingular operator
//!
//! With T = ∂²/∂n_x∂n_y as in `kernels.rs` (T = −W for the hypersingular
//! operator W of Steinbach 2008, *Numerical Approximation Methods for
//! Elliptic Boundary Value Problems*, §6.5), integration by
//! parts on the closed surface gives, for G = e^{ikR}/(4πR),
//! ```text
//!   ⟨T u, v⟩ = −∫_Γ∫_Γ G(x, y) [curl_Γ u(y)·curl_Γ v(x)
//!                              − k² (n_x·n_y) u(y) v(x)] dA_y dA_x
//! ```
//! (Maue 1949, Z. Phys. 126:601; Nédélec 2001, *Acoustic and
//! Electromagnetic Equations*, §3.4), with the surface curl
//! `curl_Γ u = n × ∇_Γ u`. Only the weakly singular kernel G remains, so no
//! finite part is needed. On a flat triangle `curl_Γ λ_a` is the constant
//! `n × ∇λ_a`, so the pair block of T follows from the single-layer pair
//! moments:
//! ```text
//!   T[a][b] = −( c_ab · Σ_{a'b'} S[a'][b'] − k² (n_x·n_y) S[a][b] ),
//!   c_ab = (n_x × ∇λ_a)·(n_y × ∇λ_b).
//! ```
//! The sign is checked against the collocated Guiggiani finite part and the
//! sphere eigenvalues in `tests_galerkin.rs`.

use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use leto::Array2;
use moirai_parallel::{map_collect_with, Parallel};

use crate::forward::bem::element_pairs::{pair_moments, PairRelation};
use crate::forward::bem::geometry::{cross, dot, scale, sub, FlatTriangle};
use crate::forward::bem::kernels::{ADJOINT, DOUBLE, SINGLE};
use crate::forward::bem::sauter_schwab::SauterSchwabLadder;
/// Test elements assembled per parallel batch (bounds the row buffers).
/// Batches always run with the `Parallel` policy: a batch is below the 1024
/// items at which moirai's `Adaptive` policy starts spawning work, yet each
/// test element costs O(E) pair integrals.
const BATCH: usize = 256;

/// Coefficients of the Galerkin operators in one assembled matrix
/// `w_s S + w_k K + w_a K' + w_t T + w_m M`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OperatorWeights {
    pub(crate) single: Complex64,
    pub(crate) double: Complex64,
    pub(crate) adjoint: Complex64,
    pub(crate) hypersingular: Complex64,
    pub(crate) mass: Complex64,
}

/// One flat element: vertex indices, geometry and the surface curls of its
/// barycentric coordinates, all computed once per element.
struct Element {
    nodes: [usize; 3],
    shape: FlatTriangle,
    curls: [[f64; 3]; 3],
}

impl Element {
    fn new(nodes: [usize; 3], vertices: &[[f64; 3]]) -> Self {
        let shape = FlatTriangle::new(nodes.map(|v| vertices[v]));
        let (p, normal) = (shape.corners, shape.normal);
        // ∇λ_a = n × (P_{a+2} − P_{a+1}) / 2A, so curl λ_a = n × ∇λ_a.
        let curls = [0, 1, 2].map(|a| {
            let edge = sub(p[(a + 2) % 3], p[(a + 1) % 3]);
            let grad = scale(cross(normal, edge), 0.5 / shape.area);
            cross(normal, grad)
        });
        Self {
            nodes,
            shape,
            curls,
        }
    }
}

/// Assemble `H` and `G` on the node unknowns from their operator weights.
///
/// Touching pairs take the Sauter–Schwab order their phase k·(D_x + D_y)
/// needs (`sauter_schwab.rs`), the others the rules of `element_pairs.rs`.
///
/// # Errors
/// Returns a numerical error if the Sauter–Schwab rules cannot be built.
pub(crate) fn assemble_galerkin(
    k: f64,
    vertices: &[[f64; 3]],
    elements: &[[usize; 3]],
    h_weights: OperatorWeights,
    g_weights: OperatorWeights,
) -> KwaversResult<(Array2<Complex64>, Array2<Complex64>)> {
    let elems: Vec<Element> = elements
        .iter()
        .map(|&nodes| Element::new(nodes, vertices))
        .collect();
    let largest = elems.iter().map(|e| e.shape.diameter).fold(0.0, f64::max);
    let rules = SauterSchwabLadder::new(k * 2.0 * largest)?;
    let n = vertices.len();
    let mut h = Array2::zeros((n, n));
    let mut g = Array2::zeros((n, n));
    let tests: Vec<usize> = (0..elems.len()).collect();
    for batch in tests.chunks(BATCH) {
        let rows = map_collect_with::<Parallel, _, _, _>(batch, |&e| {
            test_element_rows(k, e, &elems, n, &rules, h_weights, g_weights)
        });
        for (&e, (h_rows, g_rows)) in batch.iter().zip(rows) {
            for (a, &row) in elems[e].nodes.iter().enumerate() {
                for (col, (hv, gv)) in h_rows[a].iter().zip(&g_rows[a]).enumerate() {
                    h[[row, col]] += *hv;
                    g[[row, col]] += *gv;
                }
            }
        }
    }
    Ok((h, g))
}

type Rows = [Vec<Complex64>; 3];

/// The contributions of test element `e` to the rows of its three nodes.
fn test_element_rows(
    k: f64,
    e: usize,
    elems: &[Element],
    n: usize,
    rules: &SauterSchwabLadder,
    h_weights: OperatorWeights,
    g_weights: OperatorWeights,
) -> (Rows, Rows) {
    let test = &elems[e];
    let mut h_rows: Rows = std::array::from_fn(|_| vec![Complex64::ZERO; n]);
    let mut g_rows: Rows = std::array::from_fn(|_| vec![Complex64::ZERO; n]);
    for (f, trial) in elems.iter().enumerate() {
        let relation = PairRelation::of(test.nodes, trial.nodes);
        // Disjoint pairs use no Sauter–Schwab rule; skip the order choice.
        let pair_rules = if relation == PairRelation::Disjoint {
            rules.base()
        } else {
            rules.for_phase(k * (test.shape.diameter + trial.shape.diameter))
        };
        let moments = pair_moments(k, &test.shape, &trial.shape, relation, pair_rules);
        let single = moments[SINGLE];
        let total: Complex64 = single.iter().flatten().sum();
        let nxny = dot(test.shape.normal, trial.shape.normal);
        for a in 0..3 {
            for b in 0..3 {
                let curl = dot(test.curls[a], trial.curls[b]);
                let hyper = -(total * curl - single[a][b] * (k * k * nxny));
                let mass = if e == f {
                    test.shape.area * if a == b { 1.0 / 6.0 } else { 1.0 / 12.0 }
                } else {
                    0.0
                };
                let entry = |w: OperatorWeights| {
                    w.single * single[a][b]
                        + w.double * moments[DOUBLE][a][b]
                        + w.adjoint * moments[ADJOINT][a][b]
                        + w.hypersingular * hyper
                        + w.mass * mass
                };
                let col = trial.nodes[b];
                h_rows[a][col] += entry(h_weights);
                g_rows[a][col] += entry(g_weights);
            }
        }
    }
    (h_rows, g_rows)
}

#[cfg(test)]
#[path = "tests_galerkin_systems.rs"]
mod system_tests;
#[cfg(test)]
#[path = "tests_galerkin.rs"]
mod tests;
