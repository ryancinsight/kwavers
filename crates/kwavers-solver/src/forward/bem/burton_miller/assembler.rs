use kwavers_math::fft::Complex64;
use leto::Array2;

use super::config::BurtonMillerConfig;
use crate::forward::bem::field::compute_vertex_normals;
use crate::forward::bem::geometry::triangle_area_normal;
use crate::forward::bem::green::green_helmholtz;
use crate::forward::bem::integrals::cbie_element_integrals;
use crate::forward::bem::kernels::hypersingular_kernel;
use crate::forward::bem::quadrature::{integrate_shape_weighted, TRIANGLE_7PT};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Burton–Miller system matrix builder for linear triangles collocated at the
/// mesh nodes.
///
/// With the normal pointing out of the acoustic domain, G = e^{ikR}/(4πR),
/// p the boundary pressure and q = ∂p/∂n, the two boundary integral equations
/// are (Burton & Miller 1971; jump relations: Colton & Kress 2013, §3.1)
///
/// ```text
/// CBIE: ½ p + K p = S q                K p  = ∫ ∂G/∂n_y p dS_y,  S q = ∫ G q dS_y
/// HBIE: ½ q + T p = K' q               T p  = ∫ ∂²G/∂n_x∂n_y p dS_y,
///                                      K' q = ∫ ∂G/∂n_x q dS_y
/// ```
///
/// and CBIE + α·HBIE is assembled as H p = G q with
/// `H = ½I + K + α T` and `G = S + α (K' − ½I)`.
///
/// Each element integral is weighted by the linear shape function N_m of the
/// column node, so a node receives ∫_e N_m k dS rather than the whole element
/// integral. The CBIE parts reuse the element integrals of
/// [`crate::forward::bem::BemSolver`] (Duffy rule on elements touching the
/// collocation node, symmetric 3-point rule elsewhere). The HBIE kernels use
/// the symmetric degree-5 Dunavant 7-point rule. The strongly singular K' and
/// hypersingular T integrals over elements that touch the collocation node are
/// not regularised: with C⁰ linear elements the HBIE is not defined at a node
/// (Martin & Rizzo 1996), so the α-part of those entries is only a quadrature
/// estimate.
///
/// # Status: only α = 0 is verified (kwavers #1408)
///
/// With α ≠ 0 the assembled system does **not** converge under mesh
/// refinement. For the interior plane wave on an icosphere at k = 2, the
/// HBIE-only residual ‖T p − (K' − ½I) q‖ / ‖(K' − ½I) q‖ of the exact
/// solution was 7.2, 17.6 and 38.5 at refinement levels 1, 2 and 3 for
/// α = ±i/k: it roughly doubles each level instead of shrinking. The default
/// [`BurtonMillerConfig`] (α = −i/k) is therefore not usable for solving
/// yet. The sphere and Gauss-identity tests check the CBIE part and the jump
/// terms with α = 0 only. Until T is regularised (e.g. the Liu–Rizzo weakly
/// singular form), build with
/// `with_coupling_alpha(Complex64::ZERO)` or use [`crate::forward::bem::BemSolver`].
#[derive(Debug)]
pub struct BurtonMillerAssembler {
    pub(super) config: BurtonMillerConfig,
}

impl BurtonMillerAssembler {
    #[must_use]
    pub fn new(config: BurtonMillerConfig) -> Self {
        Self { config }
    }

    /// Assemble the Burton–Miller H matrix (`½I + K + α T`).
    ///
    /// # Errors
    /// Returns [`KwaversError::InvalidInput`] if `num_collocation_points`
    /// exceeds the node count or an element references a node outside
    /// `0..num_collocation_points`.
    pub fn assemble_h_matrix(
        &self,
        boundary_nodes: &[[f64; 3]],
        elements: &[[usize; 3]],
        num_collocation_points: usize,
    ) -> KwaversResult<Array2<Complex64>> {
        self.assemble_matrices(boundary_nodes, elements, num_collocation_points)
            .map(|(h, _)| h)
    }

    /// Assemble the Burton–Miller G matrix (`S + α (K' − ½I)`).
    ///
    /// # Errors
    /// Same conditions as [`Self::assemble_h_matrix`].
    pub fn assemble_g_matrix(
        &self,
        boundary_nodes: &[[f64; 3]],
        elements: &[[usize; 3]],
        num_collocation_points: usize,
    ) -> KwaversResult<Array2<Complex64>> {
        self.assemble_matrices(boundary_nodes, elements, num_collocation_points)
            .map(|(_, g)| g)
    }

    /// Assemble H and G in one pass over collocation nodes and elements.
    ///
    /// # Errors
    /// Same conditions as [`Self::assemble_h_matrix`].
    pub fn assemble_matrices(
        &self,
        boundary_nodes: &[[f64; 3]],
        elements: &[[usize; 3]],
        num_collocation_points: usize,
    ) -> KwaversResult<(Array2<Complex64>, Array2<Complex64>)> {
        let n = num_collocation_points;
        if n > boundary_nodes.len() {
            return Err(KwaversError::InvalidInput(format!(
                "Burton-Miller: {n} collocation points but only {} boundary nodes",
                boundary_nodes.len()
            )));
        }
        if let Some(bad) = elements.iter().find(|e| e.iter().any(|&v| v >= n)) {
            return Err(KwaversError::InvalidInput(format!(
                "Burton-Miller: element {bad:?} references a node outside 0..{n}"
            )));
        }

        let k = self.config.wavenumber;
        let alpha = self.config.coupling_alpha;
        let half = Complex64::new(0.5, 0.0);
        let vertex_normals = compute_vertex_normals(boundary_nodes, elements);
        let mut h_matrix = Array2::zeros((n, n));
        let mut g_matrix = Array2::zeros((n, n));

        for i in 0..n {
            let x = boundary_nodes[i];
            let n_x = vertex_normals[i];
            for &elem in elements {
                let p = elem.map(|v| boundary_nodes[v]);
                let (k_cbie, s_cbie) = cbie_element_integrals(k, x, i, elem, p);
                let (_, n_y) = triangle_area_normal(p[0], p[1], p[2]);
                let [t_hbie, kp_hbie] = integrate_shape_weighted(
                    |y| {
                        let (_, grad_x) = green_helmholtz(k, y, x);
                        let dg_dnx = grad_x[0] * n_x[0] + grad_x[1] * n_x[1] + grad_x[2] * n_x[2];
                        [
                            hypersingular_kernel(k, x, y, n_y, n_x),
                            dg_dnx,
                        ]
                    },
                    p,
                    &TRIANGLE_7PT,
                );
                for (m, &col) in elem.iter().enumerate() {
                    h_matrix[[i, col]] += k_cbie[m] + alpha * t_hbie[m];
                    g_matrix[[i, col]] += s_cbie[m] + alpha * kp_hbie[m];
                }
            }
            h_matrix[[i, i]] += half;
            g_matrix[[i, i]] -= alpha * half;
        }

        Ok((h_matrix, g_matrix))
    }
}
