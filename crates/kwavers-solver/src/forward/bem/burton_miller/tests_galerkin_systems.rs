//! System tests of the Galerkin CBIE: an interior Dirichlet problem on the
//! sphere and the cube, and the free term at the cube's edges and corners.

use super::super::test_mesh::{cube, icosphere};
use super::super::tests::{apply, orders, relative_difference};
use super::super::{AcousticSide, BoundarySystem, BurtonMillerAssembler, BurtonMillerConfig};
use super::super::{Coupling, Discretisation};
use crate::forward::bem::field::BemSolution;
use crate::forward::bem::gmres::{solve_complex, ComplexSolve};
use crate::forward::bem::{BemConfig, BemSolver};
use kwavers_math::fft::Complex64;
use leto::Array1;

/// The interior Galerkin CBIE `(½M + K) p = S q` (α = 0) at `k`.
fn interior_cbie(vertices: &[[f64; 3]], triangles: &[[usize; 3]], k: f64) -> BoundarySystem {
    let mut config = BurtonMillerConfig::new(1.0, 1.0)
        .with_coupling(Coupling::Cbie)
        .with_side(AcousticSide::Interior)
        .with_discretisation(Discretisation::GalerkinLinear);
    config.wavenumber = k;
    BurtonMillerAssembler::new(config)
        .assemble(vertices, triangles)
        .unwrap()
}

const DIRECTION: [f64; 3] = [0.36, -0.48, 0.8];

fn plane_wave(k: f64, x: [f64; 3]) -> Complex64 {
    let phase = k * (DIRECTION[0] * x[0] + DIRECTION[1] * x[1] + DIRECTION[2] * x[2]);
    Complex64::new(0.0, phase).exp()
}

/// Dirichlet-to-Neumann: the plane wave's trace p interpolated at the nodes,
/// `S q = (½M + K) p` solved for the normal derivative q.
fn neumann_data(system: &BoundarySystem, vertices: &[[f64; 3]], k: f64) -> Vec<Complex64> {
    let p: Vec<Complex64> = vertices.iter().map(|&x| plane_wave(k, x)).collect();
    let rhs = Array1::from_vec(p.len(), apply(&system.h, &p)).unwrap();
    solve_complex(&system.g, &rhs, ComplexSolve::Direct)
        .unwrap()
        .iter()
        .copied()
        .collect()
}

/// Interior Dirichlet problem on the unit sphere at k = 1.5 (no interior
/// Dirichlet eigenvalue nearby: the first is π): the Galerkin CBIE alone,
/// without the Burton–Miller term, recovers ∂p/∂n = ik(d·n)p at the nodes.
/// Nodal error 8.3e-2 → 2.5e-2 over levels 1–2 (order 1.73).
#[test]
fn galerkin_interior_cbie_recovers_the_neumann_data_on_the_sphere() {
    let k = 1.5;
    let errors: Vec<f64> = (1..=2)
        .map(|level| {
            let (v, t) = icosphere(level);
            let q = neumann_data(&interior_cbie(&v, &t, k), &v, k);
            let exact: Vec<Complex64> = v
                .iter()
                .map(|&x| {
                    let dn = DIRECTION[0] * x[0] + DIRECTION[1] * x[1] + DIRECTION[2] * x[2];
                    plane_wave(k, x) * Complex64::new(0.0, k * dn)
                })
                .collect();
            relative_difference(&q, &exact)
        })
        .collect();
    let observed = orders(&errors);
    assert!(errors[1] < 0.03, "errors {errors:?}, orders {observed:?}");
    assert!(observed[0] > 1.5, "errors {errors:?}, orders {observed:?}");
}

/// The same interior Dirichlet problem on the cube [−½, ½]³, whose Neumann
/// data jump at the edges: the field at an interior point from the
/// representation formula `u = S q − K p` (`compute_scattered_field`)
/// converges to the plane wave at second order, 4.6e-2 → 1.2e-2 with 2 and
/// 4 squares per face edge (order 1.97), although q_h is continuous.
#[test]
fn galerkin_interior_cbie_converges_on_the_cube() {
    let k = 2.0;
    let x0 = [0.1, 0.05, -0.15];
    let errors: Vec<f64> = [2, 4]
        .into_iter()
        .map(|n| {
            let (v, t) = cube(n);
            let q = neumann_data(&interior_cbie(&v, &t, k), &v, k);
            let p: Vec<Complex64> = v.iter().map(|&x| plane_wave(k, x)).collect();
            let solver = BemSolver::new(BemConfig::default(), v, t).unwrap();
            let solution = BemSolution {
                boundary_pressure: Array1::from_vec(p.len(), p).unwrap(),
                boundary_velocity: Array1::from_vec(q.len(), q).unwrap(),
                wavenumber: k,
            };
            let points = Array1::from_vec(1, vec![x0]).unwrap();
            let u = solver.compute_scattered_field(&points, &solution).unwrap()[0];
            (u - plane_wave(k, x0)).norm()
        })
        .collect();
    let observed = orders(&errors);
    assert!(errors[1] < 0.015, "errors {errors:?}, orders {observed:?}");
    assert!(observed[0] > 1.7, "errors {errors:?}, orders {observed:?}");
}

/// The Galerkin free term ½M needs no solid-angle correction at edges and
/// corners: the jump relations hold in L², and the edges are a null set.
/// At k = 0 a constant solves the interior problem with q = 0, so
/// `(½M + K)·1 = 0`, and on the exterior side `(½M − K)·1 = M·1`
/// (Steinbach 2008, Lemma 6.8: K1 = −½ almost everywhere on a Lipschitz
/// boundary). On the cube both hold to the pair-quadrature level, 5.1e-5 of
/// M·1 at the worst node, corners (Ω/4π = ⅛) included, where a pointwise ½
/// would be off by ⅜.
#[test]
fn galerkin_free_term_needs_no_corner_correction_on_the_cube() {
    let (v, t) = cube(2);
    for side in [AcousticSide::Interior, AcousticSide::Exterior] {
        let mut config = BurtonMillerConfig::new(1.0, 1.0)
            .with_coupling(Coupling::Cbie)
            .with_side(side)
            .with_discretisation(Discretisation::GalerkinLinear);
        config.wavenumber = 0.0;
        let system = BurtonMillerAssembler::new(config).assemble(&v, &t).unwrap();
        let ones = vec![Complex64::new(1.0, 0.0); v.len()];
        let h1 = apply(&system.h, &ones);
        // M·1 is the integral of each hat function, ⅓ of its patch area.
        let mut m1 = vec![Complex64::ZERO; v.len()];
        for tri in &t {
            let p = tri.map(|i| v[i]);
            let (area, _) = crate::forward::bem::geometry::triangle_area_normal(p[0], p[1], p[2]);
            for &i in tri {
                m1[i] += area / 3.0;
            }
        }
        let expected = match side {
            AcousticSide::Interior => vec![Complex64::ZERO; v.len()],
            AcousticSide::Exterior => m1.clone(),
        };
        let worst = h1
            .iter()
            .zip(&expected)
            .zip(&m1)
            .map(|((a, b), m)| (a - b).norm() / m.norm())
            .fold(0.0, f64::max);
        assert!(worst < 1e-4, "{side:?}: worst nodal defect {worst:.2e}");
    }
}
