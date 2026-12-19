use super::test_mesh::icosphere;
use super::*;
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::KwaversError;
use kwavers_math::fft::Complex64;

fn config(
    k: f64,
    coupling: Coupling,
    side: AcousticSide,
    disc: Discretisation,
) -> BurtonMillerConfig {
    let mut cfg = BurtonMillerConfig::new(1.0, 1.0)
        .with_coupling(coupling)
        .with_side(side)
        .with_discretisation(disc);
    cfg.wavenumber = k;
    cfg
}

fn assemble(
    vertices: &[[f64; 3]],
    elements: &[[usize; 3]],
    cfg: BurtonMillerConfig,
) -> BoundarySystem {
    BurtonMillerAssembler::new(cfg)
        .assemble(vertices, elements)
        .unwrap()
}

/// `A u` for a dense complex matrix.
pub(super) fn apply(a: &leto::Array2<Complex64>, u: &[Complex64]) -> Vec<Complex64> {
    (0..u.len())
        .map(|i| (0..u.len()).map(|j| a[[i, j]] * u[j]).sum())
        .collect()
}

/// ‖a − b‖ / ‖b‖.
pub(super) fn relative_difference(a: &[Complex64], b: &[Complex64]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum();
    let norm: f64 = b.iter().map(|y| y.norm_sqr()).sum();
    (diff / norm).sqrt()
}

/// Observed order log2(e_coarse / e_fine) of successive errors.
pub(super) fn orders(errors: &[f64]) -> Vec<f64> {
    errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect()
}

#[test]
fn coupling_rules() {
    assert_eq!(Coupling::Optimal.alpha(2.0), Complex64::new(0.0, -0.5));
    assert_eq!(Coupling::Optimal.alpha(0.0), Complex64::ZERO);
    assert_eq!(Coupling::Cbie.alpha(2.0), Complex64::ZERO);
    let a = Complex64::new(0.3, 0.1);
    assert_eq!(Coupling::Fixed(a).alpha(7.0), a);
    let cfg = BurtonMillerConfig::new(1.0e5, 1500.0).with_coupling_alpha(a);
    assert_eq!(cfg.alpha(), a);
    let default = BurtonMillerConfig::new(1.0e5, 1500.0);
    assert_eq!(default.coupling, Coupling::Optimal);
    assert_eq!(default.side, AcousticSide::Exterior);
    assert_eq!(default.discretisation, Discretisation::DiscontinuousLinear);
}

/// Nodal collocation: the CBIE free term is the interior solid-angle
/// fraction Ω/(4π) of the polyhedral corner (rigid-body identity), not ½.
/// Unit tetrahedron, Ω from Van Oosterom & Strackee (1983); the right-angle
/// corner has Ω/(4π) = ⅛. The old assembly put ½ on every node, which is
/// what limited the CBIE to O(h) (kwavers #1881).
#[test]
fn nodal_free_term_is_the_solid_angle_fraction() {
    use crate::forward::bem::geometry::{cross, dot, sub};
    let v = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let tris = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let sys = assemble(
        &v,
        &tris,
        config(
            0.0,
            Coupling::Cbie,
            AcousticSide::Interior,
            Discretisation::NodalLinear,
        ),
    );
    for i in 0..4 {
        let others: Vec<[f64; 3]> = (0..4)
            .filter(|&j| j != i)
            .map(|j| sub(v[j], v[i]))
            .collect();
        let (a, b, c) = (others[0], others[1], others[2]);
        let (la, lb, lc) = (dot(a, a).sqrt(), dot(b, b).sqrt(), dot(c, c).sqrt());
        let num = dot(a, cross(b, c)).abs();
        let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
        let fraction = 2.0 * num.atan2(den) / FOUR_PI;
        assert!(
            (sys.h[[i, i]].re - fraction).abs() < 1e-6,
            "node {i}: H_ii = {} vs Ω/4π = {fraction}",
            sys.h[[i, i]].re
        );
    }
    assert!((sys.h[[0, 0]].re - 0.125).abs() < 1e-6);
}

/// Discontinuous collocation: H gets the CBIE jump ½ and G the HBIE jump
/// −σα/2 (the HBIE ½q term moved to the right), exactly, because every
/// collocation point is inside a flat element where K = K' = 0.
#[test]
fn discontinuous_free_terms() {
    let v = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.3, 0.4, 0.8],
    ];
    let tris = [[0, 1, 2], [1, 3, 2]];
    for side in [AcousticSide::Interior, AcousticSide::Exterior] {
        let disc = Discretisation::DiscontinuousLinear;
        let cbie = assemble(&v, &tris, config(1.5, Coupling::Cbie, side, disc));
        let one = Complex64::new(1.0, 0.0);
        let hbie = assemble(&v, &tris, config(1.5, Coupling::Fixed(one), side, disc));
        for i in 0..6 {
            let own: Complex64 = (0..3).map(|m| cbie.h[[i, 3 * (i / 3) + m]]).sum();
            assert!(
                (own - Complex64::new(0.5, 0.0)).norm() < 1e-14,
                "H own block {own}"
            );
            let jump = hbie.g[[i, i]] - cbie.g[[i, i]];
            assert!(
                (jump + 0.5 * side.sign()).norm() < 1e-14,
                "{side:?}: {jump}"
            );
        }
    }
}

#[test]
fn nodal_rejects_hypersingular_coupling() {
    let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let cfg = config(
        1.0,
        Coupling::Optimal,
        AcousticSide::Exterior,
        Discretisation::NodalLinear,
    );
    let result = BurtonMillerAssembler::new(cfg).assemble(&v, &[[0, 1, 2]]);
    assert!(matches!(result, Err(KwaversError::InvalidInput(ref m)) if m.contains("undefined")));
}

#[test]
fn rejects_out_of_range_element() {
    let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let result =
        BurtonMillerAssembler::new(BurtonMillerConfig::new(1.0, 1.0)).assemble(&v, &[[0, 1, 3]]);
    assert!(matches!(result, Err(KwaversError::InvalidInput(ref m)) if m.contains("outside 0..3")));
}

/// Node j of an element receives ∫ N_j G dS, not the whole element
/// integral (kwavers #1408). Reference: 4⁵ congruent sub-triangles with the
/// centroid rule (relative error ≈ 5e-5).
#[test]
fn element_integrals_use_shape_functions() {
    let k = 1.5;
    let x0 = [0.2, 0.3, 2.0];
    let v = [x0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let cfg = config(
        k,
        Coupling::Cbie,
        AcousticSide::Interior,
        Discretisation::NodalLinear,
    );
    let g = assemble(&v, &[[1, 2, 3]], cfg).g;
    let n_side = 32usize;
    let h = 1.0 / n_side as f64;
    let mut reference = [Complex64::ZERO; 3];
    for a in 0..n_side {
        for b in 0..n_side - a {
            let mut cells = vec![[(a as f64 + 1.0 / 3.0) * h, (b as f64 + 1.0 / 3.0) * h]];
            if a + b + 1 < n_side {
                cells.push([(a as f64 + 2.0 / 3.0) * h, (b as f64 + 2.0 / 3.0) * h]);
            }
            for [u, w] in cells {
                let r = ((u - x0[0]).powi(2) + (w - x0[1]).powi(2) + x0[2].powi(2)).sqrt();
                let gv = Complex64::new(0.0, k * r).exp() / (FOUR_PI * r) * (0.5 * h * h);
                for (acc, n) in reference.iter_mut().zip([1.0 - u - w, u, w]) {
                    *acc += gv * n;
                }
            }
        }
    }
    for j in 0..3 {
        let rel = (g[[0, j + 1]] - reference[j]).norm() / reference[j].norm();
        assert!(rel < 2e-4, "G[0,{}] rel error {rel:.2e}", j + 1);
    }
}

/// Interior plane wave p = e^{ikz} (an exact Helmholtz solution inside the
/// unit sphere), with q = ∂p/∂n along each collocation normal.
pub(super) fn interior_plane_wave(
    k: f64,
    layout: &CollocationLayout,
) -> (Vec<Complex64>, Vec<Complex64>) {
    layout
        .points
        .iter()
        .zip(&layout.normals)
        .map(|(x, n)| {
            let p = Complex64::new(0.0, k * x[2]).exp();
            (p, Complex64::new(0.0, k * n[2]) * p)
        })
        .unzip()
}

/// CBIE residual ‖H p − G q‖/‖G q‖ of the interior plane wave with nodal
/// collocation.
fn nodal_cbie_residual(level: usize, k: f64) -> f64 {
    let (v, t) = icosphere(level);
    let cfg = config(
        k,
        Coupling::Cbie,
        AcousticSide::Interior,
        Discretisation::NodalLinear,
    );
    let sys = assemble(&v, &t, cfg);
    let (p, q) = interior_plane_wave(k, &sys.layout);
    relative_difference(&apply(&sys.h, &p), &apply(&sys.g, &q))
}

/// With the solid-angle free term the nodal CBIE converges at O(h²):
/// residual 1.24e-1, 3.57e-2, 9.47e-3 over icosphere levels 1–3 at k = 2
/// (orders 1.80, 1.91). With the free term ½ it was O(h): 0.455, 0.212,
/// 0.100 (kwavers #1881).
#[test]
fn nodal_cbie_converges_at_second_order() {
    let errors: Vec<f64> = (1..=3)
        .map(|level| nodal_cbie_residual(level, 2.0))
        .collect();
    let observed = orders(&errors);
    assert!(errors[2] < 0.02, "level-3 residual {:.3e}", errors[2]);
    assert!(
        observed.iter().all(|&o| o > 1.6),
        "errors {errors:?}, orders {observed:?}"
    );
}
