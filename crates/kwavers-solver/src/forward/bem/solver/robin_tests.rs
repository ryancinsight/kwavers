//! BEM Robin condition against the analytic interior field of the unit
//! sphere, through both boundary-condition entry points (kwavers #1923).
//!
//! The solver's CBIE is the interior problem on the icosphere. Inside the
//! sphere `p = j₀(kr) = sin(kr)/(kr)` solves Helmholtz, with outward
//! derivative `∂p/∂n = ∂p/∂r = (k cos k − sin k)/k` on `r = 1`. A Robin
//! condition `∂p/∂n + αp = g` with `g = ∂p/∂n + αp` there has `p = j₀(k)` as
//! its solution (Colton & Kress 1998, *Inverse Acoustic and Electromagnetic
//! Scattering Theory*, §2.1 for the interior Robin problem; α > 0 keeps it
//! uniquely solvable).

use super::assembly::{assemble_cbie, csr_to_dense};
use super::{BemConfig, BemSolver};
use crate::forward::bem::burton_miller::test_mesh::icosphere;
use kwavers_math::complex_solve;
use kwavers_math::fft::Complex64;
use leto::Array1;

const K: f64 = 1.0;
const ALPHA: f64 = 1.0;

fn exact() -> (Complex64, Complex64) {
    let (s, c) = K.sin_cos();
    let p = Complex64::new(s / K, 0.0);
    let q = Complex64::new((K * c - s) / K, 0.0);
    (p, q)
}

/// Max relative nodal error of the Robin solve through `assemble_bem_system`
/// (`solve`) and through `apply_all` on H and G, and the max difference
/// between the two.
fn robin_errors(level: usize) -> [f64; 3] {
    let (vertices, triangles) = icosphere(level);
    let n = vertices.len();
    let config = BemConfig {
        wavenumber: K,
        use_direct_solver: true,
        ..BemConfig::default()
    };
    let mut solver = BemSolver::new(config, vertices.clone(), triangles.clone()).unwrap();
    let (p, q) = exact();
    let g = q + p * ALPHA;
    solver
        .boundary_manager()
        .add_robin((0..n).map(|i| (i, ALPHA, g)).collect());

    let via_assembly = solver.solve(K, None).unwrap().boundary_pressure;

    let cbie = assemble_cbie(solver.cbie_config(), &vertices, &triangles).unwrap();
    let (mut h, mut g_matrix) = (cbie.h, cbie.g);
    let mut values = Array1::zeros([n]);
    solver
        .boundary_manager_ref()
        .apply_all(&mut h, &mut g_matrix, &mut values, K)
        .unwrap();
    let g_dense = csr_to_dense(&g_matrix);
    let rhs = Array1::from_vec(
        n,
        (0..n)
            .map(|i| (0..n).map(|j| g_dense[[i, j]] * values[j]).sum())
            .collect(),
    )
    .unwrap();
    let via_apply_all = complex_solve(&csr_to_dense(&h), &rhs).unwrap();

    let max = |f: &dyn Fn(usize) -> f64| (0..n).map(f).fold(0.0_f64, f64::max);
    [
        max(&|i| (via_assembly[i] - p).norm()) / p.norm(),
        max(&|i| (via_apply_all[i] - p).norm()) / p.norm(),
        max(&|i| (via_assembly[i] - via_apply_all[i]).norm()),
    ]
}

/// Levels 1–2 (42 and 162 vertices): relative nodal error 4.11e-2 and
/// 1.14e-2 (order 1.85) through both entry points, which agree to rounding.
/// Before kwavers #1923 `apply_all` overwrote `H_jj` with α instead of
/// adding `α_j` times column `j` of G.
#[test]
fn robin_sphere_matches_analytic_field_through_both_entry_points() {
    let errors: Vec<[f64; 3]> = (1..=2).map(robin_errors).collect();
    eprintln!("Robin sphere errors [assembly, apply_all, difference]: {errors:?}");
    for e in &errors {
        assert!(e[2] < 1e-9, "entry points disagree: {errors:?}");
    }
    assert!(errors[1][1] < 0.33 * errors[0][1], "{errors:?}");
    assert!(errors[1][1] < 0.02, "{errors:?}");
}
