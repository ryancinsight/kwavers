//! Tests for the AMR prolongation operators (kwavers#1868).
//!
//! The AMR lattice is cell-centred: in coarse index units coarse cell `i` is
//! centred at `i`, and fine cell `f` (children `2i`, `2i + 1`) at `(f − ½)/2`,
//! i.e. `i ∓ ¼` (Trottenberg, Oosterlee & Schüller, *Multigrid*, 2001,
//! §2.8.4).

use super::{AmrConservativeInterpolator, AmrInterpolationScheme};
use leto::Array3;

fn interpolator(scheme: AmrInterpolationScheme) -> AmrConservativeInterpolator {
    AmrConservativeInterpolator { scheme }
}

/// Affine field f(x, y, z) = 1 + 2x − 3y + 0.5z in coarse index units.
fn affine(x: f64, y: f64, z: f64) -> f64 {
    0.5_f64.mul_add(z, 2.0_f64.mul_add(x, (-3.0_f64).mul_add(y, 1.0)))
}

/// Centre of fine cell `f` in coarse index units.
fn fine_centre(f: usize) -> f64 {
    (f as f64 - 0.5) / 2.0
}

fn affine_coarse(shape: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn(shape, |[i, j, k]| affine(i as f64, j as f64, k as f64))
}

/// Linear interpolation reproduces affine fields exactly, so every fine cell,
/// boundary children included (linear extrapolation), must hold the affine
/// field at its own centre. Before kwavers#1868 three of the eight children
/// were never written (0); a vertex-convention operator would instead shift
/// every value by a quarter coarse cell.
#[test]
fn linear_prolongation_reproduces_affine_fields_at_fine_cell_centres() {
    for scheme in [
        AmrInterpolationScheme::Linear,
        AmrInterpolationScheme::Cubic,
    ] {
        let fine = interpolator(scheme).prolongate(&affine_coarse([4, 3, 5]));
        assert_eq!(fine.shape(), [8, 6, 10]);
        for fi in 0..8 {
            for fj in 0..6 {
                for fk in 0..10 {
                    let expected = affine(fine_centre(fi), fine_centre(fj), fine_centre(fk));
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

/// On a cell-centred lattice the 2×2×2 average of a cell's children is the
/// cell value for affine fields, so `restrict(prolongate(c)) == c`.
/// `interpolate_to_refined` computes exactly this composition, so a
/// mismatch would shift every covered field.
#[test]
fn restriction_inverts_prolongation_on_affine_fields() {
    for scheme in [
        AmrInterpolationScheme::Linear,
        AmrInterpolationScheme::Cubic,
        AmrInterpolationScheme::Conservative,
    ] {
        let coarse = affine_coarse([4, 3, 5]);
        let interp = interpolator(scheme);
        let round_trip = interp.restrict(&interp.prolongate(&coarse));
        assert_eq!(round_trip.shape(), coarse.shape());
        for (index, (&got, &want)) in round_trip.iter().zip(coarse.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-12,
                "{scheme:?} R(P(c)) − c = {} at flat index {index}",
                got - want
            );
        }
    }
}

/// An interior unit impulse spreads with the tensor-product weights
/// (¾, ¼)³: 27/64 to its own children, and 9/64, 3/64 and 1/64 to the
/// nearest children of the cells that differ from it along 1, 2 and 3 axes.
#[test]
fn linear_prolongation_uses_cell_centred_tensor_weights() {
    let coarse = Array3::from_shape_fn(
        [3, 3, 3],
        |index| {
            if index == [1, 1, 1] {
                1.0
            } else {
                0.0
            }
        },
    );
    let fine = interpolator(AmrInterpolationScheme::Linear).prolongate(&coarse);
    let cases = [
        ([2, 2, 2], 27.0 / 64.0),
        ([1, 2, 2], 9.0 / 64.0),
        ([1, 1, 2], 3.0 / 64.0),
        ([1, 1, 1], 1.0 / 64.0),
    ];
    for (index, expected) in cases {
        let actual = fine[index];
        assert!(
            (actual - expected).abs() < 1e-12,
            "fine{index:?} = {actual}, expected {expected}"
        );
    }
}

/// A single coarse cell along an axis carries no slope, so its two children
/// along that axis both take its value (constant fields stay constant).
#[test]
fn linear_prolongation_of_a_constant_is_constant_including_single_cell_axes() {
    let coarse = Array3::from_elem([3, 1, 2], 4.25);
    let fine = interpolator(AmrInterpolationScheme::Linear).prolongate(&coarse);
    assert_eq!(fine.shape(), [6, 2, 4]);
    assert!(fine.iter().all(|&v| (v - 4.25).abs() < 1e-12));
}
