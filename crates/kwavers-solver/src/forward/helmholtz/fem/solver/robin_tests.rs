//! End-to-end FEM Helmholtz Robin and radiation boundaries against closed
//! forms in a duct (kwavers #1923).
//!
//! The duct `[0, L] × [0, h] × [0, h]` (one cell across) has `u = 1` on
//! `x = 0`, natural `∂u/∂n = 0` on the side walls and a Robin or radiation
//! condition on `x = L`, so `−u'' − k²u = 0` has a one-dimensional solution:
//! - Robin `u' + αu = g`: `u = cos kx + B sin kx`,
//!   `B = (g + k sin kL − α cos kL) / (k cos kL + α sin kL)`;
//! - radiation `u' − iku = 0`: the outgoing plane wave `u = e^{ikx}`.
//!
//! P1 nodal errors fall as `O(h²)` (Ihlenburg 1998, *Finite Element
//! Analysis of Acoustic Scattering*, Thm. 4.27 for the 1-D model problem).

use super::config::{FemHelmholtzConfig, FemPreconditionerType};
use super::core::FemHelmholtzSolver;
use kwavers_boundary::{BoundaryMassScheme, FemBoundaryFace};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;
use kwavers_math::complex_solve;
use kwavers_math::fft::Complex64;
use kwavers_medium::HomogeneousMedium;

const LENGTH: f64 = 1.0;
const K: f64 = 4.0;
const ALPHA: f64 = 1.5;
const G: f64 = 0.75;

#[derive(Clone, Copy, Debug)]
enum Outlet {
    /// Old nodal API: pre-integrated `α w_i`, `g w_i`.
    NodalRobin,
    SurfaceRobin(BoundaryMassScheme),
    SurfaceRadiation(BoundaryMassScheme),
}

fn robin_exact(x: f64) -> Complex64 {
    let (s, c) = (K * LENGTH).sin_cos();
    let b = (G + K * s - ALPHA * c) / (K * c + ALPHA * s);
    Complex64::new((K * x).cos() + b * (K * x).sin(), 0.0)
}

fn plane_wave(x: f64) -> Complex64 {
    Complex64::new(0.0, K * x).exp()
}

/// Max nodal error relative to max |u| on a duct of `cells` cells.
fn duct_error(cells: usize, outlet: Outlet) -> f64 {
    let h = LENGTH / cells as f64;
    let grid = Grid::new(cells + 1, 2, 2, h, h, h).unwrap();
    let medium = HomogeneousMedium::new(1000.0, SOUND_SPEED_WATER_SIM, 0.0, 0.0, &grid);
    let config = FemHelmholtzConfig {
        wavenumber: K,
        tolerance: 1e-12,
        max_iterations: 5000,
        preconditioner: FemPreconditionerType::ILU,
        radiation_boundary: false,
        ..Default::default()
    };
    let mut solver = FemHelmholtzSolver::from_grid(config, &grid).unwrap();
    let eps = 1e-9 * h;
    let inlet: Vec<_> = solver
        .mesh()
        .nodes
        .iter()
        .filter(|n| n.coordinates[0] <= eps)
        .map(|n| (n.index, Complex64::new(1.0, 0.0)))
        .collect();
    let faces: Vec<FemBoundaryFace> = solver.boundary_faces_where(|c| (c[0] - LENGTH).abs() <= eps);
    assert!((faces.iter().map(|f| f.area).sum::<f64>() - h * h).abs() < 1e-12);

    let node_count = solver.mesh().nodes.len();
    let manager = solver.boundary_manager();
    match outlet {
        Outlet::NodalRobin => {
            let mut weights = vec![0.0; node_count];
            for face in &faces {
                for &n in &face.nodes {
                    weights[n] += face.area / 3.0;
                }
            }
            let nodal = weights
                .iter()
                .enumerate()
                .filter(|&(_, &w)| w > 0.0)
                .map(|(n, &w)| (n, ALPHA * w, Complex64::new(G * w, 0.0)))
                .collect();
            manager.add_robin(nodal);
        }
        Outlet::SurfaceRobin(scheme) => manager.add_robin_surface(
            faces,
            Complex64::new(ALPHA, 0.0),
            Complex64::new(G, 0.0),
            scheme,
        ),
        Outlet::SurfaceRadiation(scheme) => manager.add_radiation_surface(faces, scheme),
    }
    manager.add_dirichlet(inlet);
    solver.assemble_system(&medium).unwrap();
    let solution = match outlet {
        // BiCGSTAB breaks down here (⟨r̂, r⟩ = 0 at step 2: the data sit
        // only on Dirichlet rows, which the first step solves exactly), so
        // this case solves densely; the assembled operator is the subject.
        Outlet::SurfaceRadiation(_) => {
            let dense = solver.system_matrix.to_dense_array().unwrap();
            complex_solve(&dense, solver.rhs()).unwrap()
        }
        _ => {
            solver.solve_system().unwrap();
            solver.solution().clone()
        }
    };

    let exact: fn(f64) -> Complex64 = match outlet {
        Outlet::SurfaceRadiation(_) => plane_wave,
        _ => robin_exact,
    };
    let (mut err, mut norm) = (0.0_f64, 0.0_f64);
    for node in &solver.mesh().nodes {
        let u = exact(node.coordinates[0]);
        err = err.max((solution[node.index] - u).norm());
        norm = norm.max(u.norm());
    }
    err / norm
}

fn assert_second_order(outlet: Outlet) {
    let errors: Vec<f64> = [8, 16, 32].iter().map(|&n| duct_error(n, outlet)).collect();
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    eprintln!("{outlet:?}: errors {errors:.3?}, orders {orders:.2?}");
    assert!(errors[2] < 1e-2, "{outlet:?}: errors {errors:?}");
    assert!(
        orders.iter().all(|&p| p > 1.8),
        "{outlet:?}: errors {errors:?}, orders {orders:?}"
    );
}

/// The pre-integrated nodal Robin path used to overwrite `(K − k²M)_ii`
/// with `α w_i`; accumulating it converges at second order.
#[test]
fn nodal_robin_duct_converges_at_second_order() {
    assert_second_order(Outlet::NodalRobin);
}

#[test]
fn surface_robin_duct_converges_at_second_order() {
    assert_second_order(Outlet::SurfaceRobin(BoundaryMassScheme::Consistent));
    assert_second_order(Outlet::SurfaceRobin(BoundaryMassScheme::Lumped));
}

/// A first-order absorbing end is exact for a normally incident plane
/// wave, so the duct carries `e^{ikx}` with no reflection.
#[test]
fn surface_radiation_duct_carries_the_outgoing_plane_wave() {
    assert_second_order(Outlet::SurfaceRadiation(BoundaryMassScheme::Consistent));
    assert_second_order(Outlet::SurfaceRadiation(BoundaryMassScheme::Lumped));
}
