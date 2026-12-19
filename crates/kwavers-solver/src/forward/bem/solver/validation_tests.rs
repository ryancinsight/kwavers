//! Analytic validation of the Burton–Miller rigid-scattering solve on
//! icospheres of the unit sphere.

use super::{BemConfig, BemSolver};
use crate::forward::bem::burton_miller::test_mesh::icosphere;
use crate::forward::bem::burton_miller::Coupling;
use kwavers_math::fft::Complex64;
use kwavers_physics::acoustics::mechanics::radiation_force::special::spherical_hankel1_deriv;
use std::f64::consts::PI;

/// Legendre polynomials P_0..P_n(x) by the three-term recurrence.
fn legendre(n_max: usize, x: f64) -> Vec<f64> {
    let mut p = vec![1.0, x];
    for n in 1..n_max {
        let nf = n as f64;
        p.push(((2.0 * nf + 1.0) * x * p[n] - nf * p[n - 1]) / (nf + 1.0));
    }
    p.truncate(n_max + 1);
    p
}

/// Total pressure on a rigid sphere of radius a in the plane wave e^{ikz}:
/// `p(a, θ) = Σ (2n+1) iⁿ · i / ((ka)² h_n'(ka)) · P_n(cos θ)`
/// (Rayleigh series with the Wronskian j_n h_n' − j_n' h_n = i/x²;
/// Bowman, Senior & Uslenghi 1969, *Electromagnetic and Acoustic Scattering
/// by Simple Shapes*, §10.3).
fn rigid_sphere_surface_pressure(ka: f64, cos_theta: f64) -> Complex64 {
    let n_max = (ka as usize) + 20;
    let p = legendre(n_max, cos_theta);
    let mut i_pow = Complex64::new(1.0, 0.0);
    let mut sum = Complex64::ZERO;
    for (n, pn) in p.iter().enumerate() {
        let term = Complex64::new(0.0, 1.0) / (spherical_hankel1_deriv(n, ka) * (ka * ka));
        sum += i_pow * term * ((2 * n + 1) as f64 * pn);
        i_pow *= Complex64::new(0.0, 1.0);
    }
    sum
}

/// GMRES for Burton–Miller; Gaussian elimination for the CBIE, whose
/// system is near-singular at the resonances these tests seek out.
fn solver(level: usize, k: f64, coupling: Coupling) -> BemSolver {
    let (vertices, triangles) = icosphere(level);
    let config = BemConfig {
        wavenumber: k,
        coupling,
        tolerance: 1e-10,
        max_iterations: 2000,
        use_direct_solver: coupling == Coupling::Cbie,
        ..BemConfig::default()
    };
    BemSolver::new(config, vertices, triangles).expect("valid icosphere")
}

fn relative_l2(got: &[Complex64], exact: &[Complex64]) -> f64 {
    let diff: f64 = got.iter().zip(exact).map(|(a, b)| (a - b).norm_sqr()).sum();
    let norm: f64 = exact.iter().map(|b| b.norm_sqr()).sum();
    (diff / norm).sqrt()
}

/// Relative L2 error of the rigid-sphere surface pressure at ka = `k`.
fn rigid_sphere_error(level: usize, k: f64, coupling: Coupling) -> f64 {
    let mut s = solver(level, k, coupling);
    let field = s
        .solve_rigid_incident(|x, n| {
            let p = Complex64::new(0.0, k * x[2]).exp();
            (p, Complex64::new(0.0, k * n[2]) * p)
        })
        .expect("rigid solve");
    let exact: Vec<Complex64> = field
        .points
        .iter()
        .map(|x| {
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            rigid_sphere_surface_pressure(k, x[2] / r)
        })
        .collect();
    relative_l2(&field.pressure, &exact)
}

/// Relative L2 error of the surface pressure radiated by a pulsating sphere,
/// p = e^{ikr}/r, solved from its normal derivative alone (an exterior
/// Neumann problem: incident field zero, q_s = −q_inc).
fn monopole_error(level: usize, k: f64, coupling: Coupling) -> f64 {
    let mut s = solver(level, k, coupling);
    let monopole = |x: [f64; 3]| {
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        (Complex64::new(0.0, k * r).exp() / r, r)
    };
    let field = s
        .solve_rigid_incident(|x, n| {
            let (p, r) = monopole(x);
            let radial = (x[0] * n[0] + x[1] * n[1] + x[2] * n[2]) / r;
            let dp_dn = (Complex64::new(0.0, k) - 1.0 / r) * p * radial;
            (Complex64::ZERO, -dp_dn)
        })
        .expect("radiation solve");
    let exact: Vec<Complex64> = field.points.iter().map(|&x| monopole(x).0).collect();
    relative_l2(&field.pressure, &exact)
}

fn orders(errors: &[f64]) -> Vec<f64> {
    errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect()
}

/// Rigid sphere in a plane wave at ka = π (the first interior Dirichlet
/// eigenvalue of the sphere, j₀(π) = 0), solved by GMRES on the
/// Burton–Miller system: relative surface-pressure error 9.0e-2, 2.55e-2,
/// 9.95e-3 over icosphere levels 1–3 (orders 1.82, 1.36; 240 to 3840
/// unknowns).
#[test]
fn rigid_sphere_burton_miller_converges() {
    let errors: Vec<f64> = (1..=2)
        .map(|l| rigid_sphere_error(l, PI, Coupling::Optimal))
        .collect();
    assert!(errors[1] < 0.03, "errors {errors:?}");
    assert!(orders(&errors)[0] > 1.6, "errors {errors:?}");
}

/// The CBIE alone fails at the interior Dirichlet eigenvalue of the
/// *discretised* sphere, which the inscribed polyhedron moves above π (to
/// ka ≈ 1.045π at level 1 and 1.0125π at level 2). Scanning ka over
/// [π, 1.05π] for the pulsating sphere (its monopole is the resonant
/// mode), the CBIE error peaks at 1.07 while Burton–Miller stays between
/// 2.76e-2 and 2.90e-2.
#[test]
fn burton_miller_removes_the_interior_resonance() {
    let scan = |coupling| -> Vec<f64> {
        (0..=20)
            .map(|step| monopole_error(1, PI * (1.0 + 0.0025 * f64::from(step)), coupling))
            .collect()
    };
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let cbie = scan(Coupling::Cbie);
    let bm = scan(Coupling::Optimal);
    assert!(max(&cbie) > 0.5, "CBIE scan {cbie:?}");
    assert!(max(&bm) < 0.03, "Burton-Miller scan {bm:?}");
    assert!(max(&bm) < 1.1 * min(&bm), "Burton-Miller scan {bm:?}");
}

/// Pulsating sphere at ka = π: 2.76e-2, 1.50e-2, 7.62e-3 over levels 1–3
/// (orders 0.88, 0.97). The monopole is the mode the CBIE part cannot see at
/// this frequency, so the error follows the O(h) consistency of the
/// collocated hypersingular equation (`burton_miller::convergence_tests`).
#[test]
fn pulsating_sphere_burton_miller_converges() {
    let errors: Vec<f64> = (1..=2)
        .map(|l| monopole_error(l, PI, Coupling::Optimal))
        .collect();
    assert!(errors[1] < 0.02, "errors {errors:?}");
    assert!(orders(&errors)[0] > 0.8, "errors {errors:?}");
}

/// Refinement study over levels 1–3 (3840 unknowns at level 3), checking
/// the level-3 errors quoted in the docs above.
#[test]
#[ignore = "refinement study (3840 unknowns): run with --ignored"]
fn burton_miller_refinement_study() {
    let rigid: Vec<f64> = (1..=3)
        .map(|l| rigid_sphere_error(l, PI, Coupling::Optimal))
        .collect();
    let mono: Vec<f64> = (1..=3)
        .map(|l| monopole_error(l, PI, Coupling::Optimal))
        .collect();
    assert!(
        rigid[2] < 0.011,
        "rigid {rigid:?}, orders {:?}",
        orders(&rigid)
    );
    assert!(
        mono[2] < 0.008,
        "monopole {mono:?}, orders {:?}",
        orders(&mono)
    );
    assert!(orders(&rigid).iter().all(|&o| o > 1.2), "rigid {rigid:?}");
    assert!(orders(&mono).iter().all(|&o| o > 0.85), "monopole {mono:?}");
}
