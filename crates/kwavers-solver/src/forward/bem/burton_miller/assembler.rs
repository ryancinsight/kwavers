use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Complex64;
use leto::Array2;
use moirai_parallel::{map_collect_with, Adaptive};

use super::config::{BurtonMillerConfig, Discretisation};
use super::galerkin::{assemble_galerkin, OperatorWeights};
use super::layout::CollocationLayout;
use crate::forward::bem::geometry::FlatTriangle;
use crate::forward::bem::hypersingular::self_element_moments;
use crate::forward::bem::integrals::{element_moments, Admissibility};
use crate::forward::bem::kernels::{
    boundary_kernels, static_double_layer, ADJOINT, DOUBLE, HYPERSINGULAR, SINGLE,
};
use crate::forward::bem::singular::{duffy_moments, singular_orders, UnitGaussLegendre};

/// The one boundary-element assembler of the BEM module: `BemSolver`'s CBIE
/// and its Burton–Miller rigid-scattering solve both build their operators
/// here.
///
/// For the medium on the side `σ` of the mesh (ν = σ·n out of the medium,
/// see [`super::Coupling`] for the convention) the assembled system is
/// `H p = G q` for the pressure p and q = ∂p/∂n along the mesh normal, with
/// ```text
/// H = c I + σ K + α T,      G = σ S + α (K' − σ ½ I)
/// ```
/// (Burton & Miller 1971; jump relations Colton & Kress 2013, §3.1). The
/// CBIE free term c is ½ at the smooth discontinuous collocation points and
/// the polyhedral solid-angle fraction `c_i = −σ Σ_j K⁰_ij` (rigid-body
/// identity: a constant solves the k = 0 problem) at mesh nodes.
///
/// # Integration
///
/// | collocation point vs element | method |
/// |---|---|
/// | off the element | adaptive subdivision, Dunavant rule of degree 5–14 by k·D (`integrals.rs`) |
/// | at an element vertex (nodal) | Duffy rule (`singular.rs`); K = 0 on a flat element |
/// | inside the element (discontinuous) | Duffy for S, K = K' = 0, Guiggiani finite part for T (`hypersingular.rs`) |
///
/// The singular rules take the order the largest element's k·D needs
/// (`singular::singular_orders`).
///
/// [`Discretisation::GalerkinLinear`] tests the same equation with the hat
/// functions instead: `H = ½M + σK + αT`, `G = σS + α(K' − σ½M)` with the
/// Galerkin matrices of `galerkin.rs` (T in Maue's form, Sauter–Schwab rules
/// for touching element pairs, the adaptive rules of `integrals.rs` around
/// the others).
///
/// # Extending
///
/// A discretisation is a [`Discretisation`] variant plus its
/// [`CollocationLayout`] (unknowns, basis moments, vertex maps). Collocation
/// variants supply element moments for one observation point; Galerkin
/// variants supply element-pair moments (`element_pairs.rs`). Both evaluate
/// the kernels of `kernels.rs`.
#[derive(Debug)]
pub struct BurtonMillerAssembler {
    config: BurtonMillerConfig,
}

/// An assembled boundary system `H p = G q` and the unknowns it is written in.
#[derive(Debug, Clone)]
pub struct BoundarySystem {
    /// Matrix multiplying the boundary pressure.
    pub h: Array2<Complex64>,
    /// Matrix multiplying the normal derivative along the mesh normal.
    pub g: Array2<Complex64>,
    /// The unknowns.
    pub layout: CollocationLayout,
}

impl BurtonMillerAssembler {
    /// Assembler for `config`.
    #[must_use]
    pub fn new(config: BurtonMillerConfig) -> Self {
        Self { config }
    }

    /// The assembler's configuration.
    #[must_use]
    pub fn config(&self) -> &BurtonMillerConfig {
        &self.config
    }

    /// Assemble `H` and `G` on a closed triangle mesh with outward
    /// (counter-clockwise) winding.
    ///
    /// # Errors
    /// Returns [`KwaversError::InvalidInput`] if an element references a
    /// missing vertex, the wavenumber is negative or not finite, or α ≠ 0 is
    /// requested with [`Discretisation::NodalLinear`]. Returns a numerical
    /// error if a quadrature rule cannot be built.
    pub fn assemble(
        &self,
        vertices: &[[f64; 3]],
        elements: &[[usize; 3]],
    ) -> KwaversResult<BoundarySystem> {
        let k = self.config.wavenumber;
        let alpha = self.config.alpha();
        if !(k.is_finite() && k >= 0.0) {
            return Err(KwaversError::InvalidInput(format!(
                "Burton-Miller: wavenumber must be finite and non-negative, got {k}"
            )));
        }
        if let Some(bad) = elements
            .iter()
            .find(|e| e.iter().any(|&v| v >= vertices.len()))
        {
            return Err(KwaversError::InvalidInput(format!(
                "Burton-Miller: element {bad:?} references a vertex outside 0..{}",
                vertices.len()
            )));
        }
        if self.config.discretisation == Discretisation::NodalLinear && alpha != Complex64::ZERO {
            return Err(KwaversError::InvalidInput(
                "Burton-Miller: the hypersingular equation is undefined at the nodes of \
                 continuous linear elements; use Discretisation::DiscontinuousLinear for α ≠ 0"
                    .to_owned(),
            ));
        }

        let layout = CollocationLayout::new(self.config.discretisation, vertices, elements);
        if self.config.discretisation == Discretisation::GalerkinLinear {
            let sigma = Complex64::new(self.config.side.sign(), 0.0);
            let half = Complex64::new(0.5, 0.0);
            let h_weights = OperatorWeights {
                double: sigma,
                hypersingular: alpha,
                mass: half,
                ..OperatorWeights::default()
            };
            let g_weights = OperatorWeights {
                single: sigma,
                adjoint: alpha,
                mass: -alpha * sigma * half,
                ..OperatorWeights::default()
            };
            let (h, g) = assemble_galerkin(k, vertices, elements, h_weights, g_weights)?;
            return Ok(BoundarySystem { h, g, layout });
        }
        let n = layout.len();
        let shapes = FlatTriangle::mesh(vertices, elements);
        let largest = shapes.iter().map(|s| s.diameter).fold(0.0, f64::max);
        let [duffy_order, finite_part_order] = singular_orders(k * largest);
        let duffy = UnitGaussLegendre::new(duffy_order)?;
        let finite_part = UnitGaussLegendre::new(finite_part_order)?;
        let rows: Vec<usize> = (0..n).collect();
        let row_data = map_collect_with::<Adaptive, _, _, _>(&rows, |&i| {
            self.assemble_row(i, elements, &shapes, &layout, &duffy, &finite_part)
        });

        let mut h = Array2::zeros((n, n));
        let mut g = Array2::zeros((n, n));
        for (i, (h_row, g_row)) in row_data.into_iter().enumerate() {
            for (j, (hv, gv)) in h_row.into_iter().zip(g_row).enumerate() {
                h[[i, j]] = hv;
                g[[i, j]] = gv;
            }
        }
        Ok(BoundarySystem { h, g, layout })
    }

    /// One row of H and G: every element's moments seen from collocation
    /// point `i`, plus the free terms.
    fn assemble_row(
        &self,
        i: usize,
        elements: &[[usize; 3]],
        shapes: &[FlatTriangle],
        layout: &CollocationLayout,
        duffy: &UnitGaussLegendre,
        finite_part: &UnitGaussLegendre,
    ) -> (Vec<Complex64>, Vec<Complex64>) {
        let k = self.config.wavenumber;
        let alpha = self.config.alpha();
        let sigma = self.config.side.sign();
        let n = layout.len();
        let x = layout.points[i];
        let n_x = layout.normals[i];
        let admissibility = Admissibility::STANDARD.at_wavenumber(k);
        let mut h_row = vec![Complex64::ZERO; n];
        let mut g_row = vec![Complex64::ZERO; n];
        // Σ_j K⁰_ij for the rigid-body free term of nodal collocation.
        let mut static_double = Complex64::ZERO;
        // Collocation rows only: discontinuous or nodal. Galerkin systems are
        // assembled by `galerkin.rs` and never reach this row; the match is
        // exhaustive so a new discretisation has to choose its row here.
        let discontinuous = match layout.discretisation {
            Discretisation::DiscontinuousLinear => true,
            Discretisation::NodalLinear | Discretisation::GalerkinLinear => false,
        };

        for (e, (&elem, shape)) in elements.iter().zip(shapes).enumerate() {
            let (p, n_y) = (shape.corners, shape.normal);
            let kernels = |y| boundary_kernels(k, x, n_x, y, n_y);
            let moments = match (discontinuous, layout.apex_on(i, e, elem)) {
                (true, Some(_)) => self_element_moments(k, p, x, finite_part),
                // Nodal self element: the flat element through x has
                // (y − x)·n_y = 0, so K (and K⁰) vanish; only S is singular.
                (false, Some(apex)) => {
                    let [s] = duffy_moments(|y| [kernels(y)[SINGLE]], p, apex, duffy);
                    let mut m = [[Complex64::ZERO; 3]; 4];
                    m[SINGLE] = s;
                    m
                }
                (false, None) => {
                    let [s, d, d0] = element_moments(
                        |y| {
                            let kk = kernels(y);
                            [kk[SINGLE], kk[DOUBLE], static_double_layer(x, y, n_y)]
                        },
                        p,
                        x,
                        admissibility.for_element(shape),
                    );
                    static_double += d0.iter().sum::<Complex64>();
                    let mut m = [[Complex64::ZERO; 3]; 4];
                    m[SINGLE] = s;
                    m[DOUBLE] = d;
                    m
                }
                (true, None) => element_moments(kernels, p, x, admissibility.for_element(shape)),
            };
            let basis = moments.map(|m| layout.basis_moments(m));
            let (s, d, a, t) = (
                basis[SINGLE],
                basis[DOUBLE],
                basis[ADJOINT],
                basis[HYPERSINGULAR],
            );
            for (m, &col) in layout.element_dofs[e].iter().enumerate() {
                h_row[col] += d[m] * sigma + alpha * t[m];
                g_row[col] += s[m] * sigma + alpha * a[m];
            }
        }

        let free_term = if discontinuous {
            Complex64::new(0.5, 0.0)
        } else if sigma < 0.0 {
            // Exterior side: 1 - Ω_int/(4π) = 1 + static_double (since static_double = -Ω_int/(4π)).
            Complex64::new(1.0, 0.0) + static_double
        } else {
            // Interior side: +Ω_int/(4π) = -static_double.
            -static_double
        };
        h_row[i] += free_term;
        g_row[i] -= alpha * (0.5 * sigma);
        (h_row, g_row)
    }
}
