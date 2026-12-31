//! Same-runner qualification of the BEM solver, including issue #1912's
//! matrix-allocation case. CI copies this unchanged fixture to the predecessor.

use kwavers_math::fft::Complex64;
use kwavers_solver::forward::bem::{
    gmres::{solve_complex, ComplexSolve},
    AcousticSide, BurtonMillerAssembler, BurtonMillerConfig, Discretisation,
};
use leto::{Array1, Array2};
use std::time::Instant;

#[allow(dead_code)]
#[path = "../src/forward/bem/burton_miller/test_mesh.rs"]
mod test_mesh;

const TOL: f64 = 1e-10;
const MAX_ITER: usize = 240;

fn apply(a: &Array2<Complex64>, x: &Array1<Complex64>) -> Array1<Complex64> {
    let n = x.len();
    Array1::from_shape_fn([n], |[i]| (0..n).map(|j| a[[i, j]] * x[j]).sum())
}

fn relative_difference(a: &Array1<Complex64>, b: &Array1<Complex64>) -> f64 {
    let error: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum();
    let reference: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    (error / reference).sqrt()
}

// Only the iterative solve is timed. Input construction, verification, and
// any small-system direct reference are excluded from the elapsed duration.
#[allow(clippy::print_stdout)]
fn measure(
    case: &str,
    a: &Array2<Complex64>,
    b: &Array1<Complex64>,
    reference: &Array1<Complex64>,
) {
    let start = Instant::now();
    let x = solve_complex(
        a,
        b,
        ComplexSolve::Gmres {
            tolerance: TOL,
            max_iterations: MAX_ITER,
        },
    )
    .expect("iterative solve must converge");
    let seconds = start.elapsed().as_secs_f64();
    let residual = relative_difference(&apply(a, &x), b);
    let solution_error = relative_difference(&x, reference);
    assert!(residual.is_finite() && residual <= TOL, "{residual:e}");
    assert!(
        solution_error.is_finite() && solution_error < 1e-7,
        "{solution_error:e}"
    );
    println!(
        "BEM_BENCH case={case} n={} seconds={seconds:.9} residual={residual:.12e} solution_error={solution_error:.12e}",
        b.len()
    );
}

fn dense_case(n: usize) {
    // Strictly row-diagonally dominant, genuinely complex nonsymmetric dense
    // matrix with a nontrivial phase-varying manufactured solution. At
    // n = 3840 it has the same storage size as level-3 discontinuous BEM;
    // this fixture isolates solve cost from expensive quadrature.
    let a = Array2::from_shape_fn([n, n], |[i, j]| {
        if i == j {
            Complex64::new(0.5 + (i % 17) as f64 * 0.01, 0.2 + (i % 13) as f64 * 0.01)
        } else {
            Complex64::new(
                ((i * 19 + j * 13) % 31) as f64 - 15.0,
                ((i * 7 + j * 23) % 37) as f64 - 18.0,
            ) * (0.006 / n as f64)
        }
    });
    let x = Array1::from_shape_fn([n], |[i]| {
        Complex64::new(0.5 + (i % 23) as f64 * 0.02, -0.3 + (i % 17) as f64 * 0.03)
    });
    let b = apply(&a, &x);
    measure("dense", &a, &b, &x);
}

#[test]
#[ignore = "release-only same-runner BEM comparison"]
fn dense_3840() {
    dense_case(3840);
}

#[test]
#[ignore = "release-only same-runner BEM comparison"]
fn dense_240() {
    dense_case(240);
}

#[test]
#[ignore = "release-only same-runner BEM comparison"]
fn burton_miller_240() {
    let (vertices, elements) = test_mesh::icosphere(1);
    let system = BurtonMillerAssembler::new(
        BurtonMillerConfig::new(1.0 / std::f64::consts::PI, 1.0)
            .with_side(AcousticSide::Interior)
            .with_discretisation(Discretisation::DiscontinuousLinear),
    )
    .assemble(&vertices, &elements)
    .expect("assemble discontinuous Burton-Miller system");
    let n = system.layout.len();
    assert_eq!(n, 240);

    // Sample the analytic interior plane wave p = exp(ikz), q = ik*n_z*p.
    // Solving H p = G q with direct pivoting supplies the algebraic
    // reference for exactly the same discretisation and quadrature.
    let q = Array1::from_shape_fn([n], |[i]| {
        let z = system.layout.points[i][2];
        let normal_z = system.layout.normals[i][2];
        Complex64::new(0.0, 2.0 * normal_z) * Complex64::new(0.0, 2.0 * z).exp()
    });
    let rhs = apply(&system.g, &q);
    let direct =
        solve_complex(&system.h, &rhs, ComplexSolve::Direct).expect("direct BEM reference");
    assert!(relative_difference(&apply(&system.h, &direct), &rhs) <= TOL);
    measure("burton_miller", &system.h, &rhs, &direct);
    // This is a solver-contract check on the original 3D coefficients.
    // A 2D Hankel multipole must never be applied to these 3D triangle kernels.
    use athena_core_complex::{
        AbsoluteTolerance, Complex64 as C, ComplexGmresWorkspace, ComplexIdentity,
        ComplexLinearOperator, ComplexWorkspaceError, ConvergencePolicy, RelativeTolerance,
    };
    struct Rows<'a>(&'a Array2<Complex64>);
    impl ComplexLinearOperator for Rows<'_> {
        fn dimension(&self) -> usize {
            self.0.shape()[0]
        }
        fn apply(&self, x: &[C], y: &mut [C]) -> Result<(), ComplexWorkspaceError> {
            if x.len() != self.dimension() || y.len() != self.dimension() {
                return Err(ComplexWorkspaceError::InvalidShape);
            }
            for (i, v) in y.iter_mut().enumerate() {
                *v = C::ZERO;
                for (j, &q) in x.iter().enumerate() {
                    let z = self.0[[i, j]];
                    *v += q * C::new(z.re, z.im);
                }
            }
            Ok(())
        }
    }
    let b: Vec<_> = rhs.iter().map(|z| C::new(z.re, z.im)).collect();
    let mut output = vec![C::ZERO; n];
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.),
        RelativeTolerance::from_ratio(TOL),
        MAX_ITER,
    )
    .unwrap();
    let report = kwavers_solver::forward::bem::gmres::solve_operator(
        &mut ComplexGmresWorkspace::new(60, n).unwrap(),
        &Rows(&system.h),
        &ComplexIdentity,
        &b,
        &mut output,
        policy,
    )
    .unwrap();
    let vector = Array1::from_shape_fn([n], |[i]| Complex64::new(output[i].re, output[i].im));
    let legacy = solve_complex(
        &system.h,
        &rhs,
        ComplexSolve::Gmres {
            tolerance: TOL,
            max_iterations: MAX_ITER,
        },
    )
    .unwrap();
    let delta = relative_difference(&vector, &legacy);
    let residual = relative_difference(&apply(&system.h, &vector), &rhs);
    eprintln!(
        "3D contract iterations={} residual={residual:e} vs_jacobi={delta:e}",
        report.iterations
    );
    assert!(delta < 1e-7 && residual <= TOL);
}
