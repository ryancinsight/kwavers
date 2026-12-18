//! Tests for the AMR prolongation operators (kwavers#1868).

use super::{AmrConservativeInterpolator, AmrInterpolationScheme};
use leto::Array3;

fn interpolator(scheme: AmrInterpolationScheme) -> AmrConservativeInterpolator {
    AmrConservativeInterpolator { scheme }
}

/// Affine field f(x, y, z) = 1 + 2x − 3y + 0.5z sampled in coarse index units.
fn affine(x: f64, y: f64, z: f64) -> f64 {
    0.5_f64.mul_add(z, 2.0_f64.mul_add(x, (-3.0_f64).mul_add(y, 1.0)))
}

/// Trilinear interpolation reproduces affine fields exactly (any tensor
/// product of 1-D linear interpolants does; Briggs, Henson & McCormick,
/// *A Multigrid Tutorial*, 2nd ed., ch. 3). Fine node
/// `2i + a` sits at coarse coordinate `i + a/2`, so every one of the eight
/// children of a coarse node — the injected corner, the three edge midpoints,
/// the three face centres and the cell centre — must equal the affine field
/// there. Before kwavers#1868 the face centres `(1,1,0)`, `(1,0,1)` and
/// `(0,1,1)` were never written and stayed 0.
#[test]
fn linear_prolongation_writes_all_eight_children_with_trilinear_values() {
    for scheme in [
        AmrInterpolationScheme::Linear,
        AmrInterpolationScheme::Cubic,
    ] {
        let coarse =
            Array3::from_shape_fn([4, 3, 5], |[i, j, k]| affine(i as f64, j as f64, k as f64));
        let fine = interpolator(scheme).prolongate(&coarse);
        assert_eq!(fine.shape(), [8, 6, 10]);
        for fi in 0..8 {
            for fj in 0..6 {
                for fk in 0..10 {
                    let expected = affine(fi as f64 / 2.0, fj as f64 / 2.0, fk as f64 / 2.0);
                    let actual = fine[[fi, fj, fk]];
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "{scheme:?} fine[{fi},{fj},{fk}] = {actual}, expected {expected}"
                    );
                }
            }
        }
    }
}

/// The three face-centre children are the bilinear average of the four coarse
/// nodes of that face; the cell centre is the average of all eight.
#[test]
fn linear_prolongation_face_and_cell_centres_average_their_coarse_corners() {
    let coarse = Array3::from_shape_vec([2, 2, 2], vec![1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0])
        .expect("invariant: 8 values for a 2×2×2 block");
    let fine = interpolator(AmrInterpolationScheme::Linear).prolongate(&coarse);
    let c = |i: usize, j: usize, k: usize| coarse[[i, j, k]];
    let face_ij = 0.25 * (c(0, 0, 0) + c(1, 0, 0) + c(0, 1, 0) + c(1, 1, 0));
    let face_ik = 0.25 * (c(0, 0, 0) + c(1, 0, 0) + c(0, 0, 1) + c(1, 0, 1));
    let face_jk = 0.25 * (c(0, 0, 0) + c(0, 1, 0) + c(0, 0, 1) + c(0, 1, 1));
    let centre = coarse.iter().sum::<f64>() / 8.0;
    assert!((fine[[1, 1, 0]] - face_ij).abs() < 1e-12);
    assert!((fine[[1, 0, 1]] - face_ik).abs() < 1e-12);
    assert!((fine[[0, 1, 1]] - face_jk).abs() < 1e-12);
    assert!((fine[[1, 1, 1]] - centre).abs() < 1e-12);
}

/// A single coarse node along an axis carries no slope, so its two children
/// along that axis both take its value (constant fields stay constant).
#[test]
fn linear_prolongation_of_a_constant_is_constant_including_single_node_axes() {
    let coarse = Array3::from_elem([3, 1, 2], 4.25);
    let fine = interpolator(AmrInterpolationScheme::Linear).prolongate(&coarse);
    assert_eq!(fine.shape(), [6, 2, 4]);
    assert!(fine.iter().all(|&v| (v - 4.25).abs() < 1e-12));
}
