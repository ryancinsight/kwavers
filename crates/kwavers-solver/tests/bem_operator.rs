//! Check the generic Athena interface on the original 3D collocation fixture.

use kwavers_math::fft::Complex64;
use kwavers_solver::forward::bem::{
    gmres::{solve_complex, ComplexSolve},
    AcousticSide, BurtonMillerAssembler, BurtonMillerConfig, Discretisation,
};
use leto::{Array1, Array2};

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

#[test]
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
