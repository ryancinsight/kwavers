use super::*;
use crate::forward::bem::integrals::{element_moments, Admissibility};
use crate::forward::bem::kernels::{boundary_kernels, DOUBLE};

const NODES: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 0.9, 0.0]];
const N: [f64; 3] = [0.0, 0.0, 1.0];

fn interior_point(lambda: [f64; 3]) -> [f64; 3] {
    let mut x = [0.0; 3];
    for (m, l) in lambda.iter().enumerate() {
        for d in 0..3 {
            x[d] += l * NODES[m][d];
        }
    }
    x
}

/// Double-layer moments `∫ λ_m ∂G/∂n_y dA` seen from x + z·n.
fn double_layer_above(k: f64, x: [f64; 3], z: f64) -> [Complex64; 3] {
    let xz = [x[0], x[1], x[2] + z];
    let fine = Admissibility {
        max_depth: 18,
        ..Admissibility::STANDARD
    }
    .at_wavenumber(k);
    let [d] = element_moments(
        |y| [boundary_kernels(k, xz, N, y, N)[DOUBLE]],
        NODES,
        xz,
        fine,
    );
    d
}

/// The finite part equals the normal derivative of the double-layer
/// potential at x (Guiggiani et al. 1992, eq. 22): with D(z) the potential of
/// density λ_m at height z, D(0⁺) = ½λ_m(x) (the jump, K = 0 on a flat
/// element), and T_m = dD/dz at 0⁺, estimated by Richardson extrapolation of
/// the one-sided difference quotient (error O(z²)).
fn check_against_double_layer_limit(k: f64) {
    let lambda_x = [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0];
    let x = interior_point(lambda_x);
    let rule = UnitGaussLegendre::new(16).unwrap();
    let moments = self_element_moments(k, NODES, x, &rule);
    let z = 2e-3;
    let d1 = double_layer_above(k, x, z);
    let d2 = double_layer_above(k, x, z / 2.0);
    for m in 0..3 {
        let jump = Complex64::new(0.5 * lambda_x[m], 0.0);
        let q1 = (d1[m] - jump) / z;
        let q2 = (d2[m] - jump) / (z / 2.0);
        let limit = q2 * 2.0 - q1;
        let t = moments[HYPERSINGULAR][m];
        assert!(
            (t - limit).norm() < 2e-4 * limit.norm().max(1.0),
            "k={k} m={m}: finite part {t} vs limit {limit}"
        );
    }
}

#[test]
fn static_finite_part_matches_double_layer_derivative() {
    check_against_double_layer_limit(0.0);
}

#[test]
fn dynamic_finite_part_matches_double_layer_derivative() {
    check_against_double_layer_limit(4.0);
}

/// The weakly singular remainder's series and closed form agree where they
/// meet (kR = 0.1).
#[test]
fn remainder_series_matches_closed_form() {
    let k = 2.0;
    let r = 0.05 - 1e-12;
    let series = hypersingular_remainder(k, r);
    let z = k * r;
    let closed =
        (Complex64::new(0.0, z).exp() * Complex64::new(1.0, -z) - 1.0) / (FOUR_PI * r * r * r);
    assert!((series - closed).norm() < 1e-9 * closed.norm());
}
