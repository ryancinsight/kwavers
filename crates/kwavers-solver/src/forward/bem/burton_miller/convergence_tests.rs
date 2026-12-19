//! Refinement studies of the discontinuous Burton–Miller operators.

use super::test_mesh::icosphere;
use super::tests::{apply, interior_plane_wave, orders, relative_difference};
use super::*;
use kwavers_math::fft::Complex64;

/// HBIE residual ‖T p − (K' − ½I) q‖ / ‖(K' − ½I) q‖ of the interior plane
/// wave on an icosphere, from the difference of the α = 1 and α = 0 systems
/// (`H(1) − H(0) = T`, `G(1) − G(0) = K' − σ½I`).
fn hbie_residual(level: usize, k: f64) -> f64 {
    let (v, t) = icosphere(level);
    let build = |coupling| {
        let mut cfg = BurtonMillerConfig::new(1.0, 1.0)
            .with_coupling(coupling)
            .with_side(AcousticSide::Interior)
            .with_discretisation(Discretisation::DiscontinuousLinear);
        cfg.wavenumber = k;
        BurtonMillerAssembler::new(cfg).assemble(&v, &t).unwrap()
    };
    let cbie = build(Coupling::Cbie);
    let both = build(Coupling::Fixed(Complex64::new(1.0, 0.0)));
    let (p, q) = interior_plane_wave(k, &cbie.layout);
    let tp: Vec<Complex64> = apply(&both.h, &p)
        .into_iter()
        .zip(apply(&cbie.h, &p))
        .map(|(a, b)| a - b)
        .collect();
    let kq: Vec<Complex64> = apply(&both.g, &q)
        .into_iter()
        .zip(apply(&cbie.g, &q))
        .map(|(a, b)| a - b)
        .collect();
    relative_difference(&tp, &kq)
}

/// The hypersingular equation now converges under refinement: 4.49e-2,
/// 2.42e-2, 1.23e-2 over levels 1–3 at k = 2 (orders 0.89, 0.98). On
/// continuous elements collocated at the nodes the same residual diverged,
/// 7.2, 17.6, 38.5 (kwavers #1408).
///
/// The order is one, not two: the residual of a field that the elements
/// represent exactly is at quadrature level (see
/// `hbie_is_exact_for_representable_fields`), so what remains is T applied
/// to the O(h²) interpolation error, which a first-order (hypersingular)
/// operator turns into O(h) at the collocation points.
#[test]
fn hbie_residual_converges_on_discontinuous_elements() {
    let errors: Vec<f64> = (1..=2).map(|level| hbie_residual(level, 2.0)).collect();
    let observed = orders(&errors);
    assert!(errors[1] < 0.03, "errors {errors:?}");
    assert!(observed[0] > 0.8, "errors {errors:?}, orders {observed:?}");
}

/// For the harmonic p = z (k = 0, q = n_z), which discontinuous linear
/// elements on flat triangles represent exactly, the HBIE residual is at
/// quadrature level (1.3e-6 at level 1, 6.5e-6 at level 2) and the CBIE
/// residual below 1e-6: the operators themselves are consistent.
#[test]
fn hbie_is_exact_for_representable_fields() {
    for level in 1..=2 {
        let (v, t) = icosphere(level);
        let build = |coupling| {
            let mut cfg = BurtonMillerConfig::new(1.0, 1.0)
                .with_coupling(coupling)
                .with_side(AcousticSide::Interior)
                .with_discretisation(Discretisation::DiscontinuousLinear);
            cfg.wavenumber = 0.0;
            BurtonMillerAssembler::new(cfg).assemble(&v, &t).unwrap()
        };
        let cbie = build(Coupling::Cbie);
        let both = build(Coupling::Fixed(Complex64::new(1.0, 0.0)));
        let (p, q): (Vec<Complex64>, Vec<Complex64>) = cbie
            .layout
            .points
            .iter()
            .zip(&cbie.layout.normals)
            .map(|(x, n)| (Complex64::new(x[2], 0.0), Complex64::new(n[2], 0.0)))
            .unzip();
        let difference =
            |a: &leto::Array2<Complex64>, b: &leto::Array2<Complex64>, u: &[Complex64]| {
                apply(a, u)
                    .into_iter()
                    .zip(apply(b, u))
                    .map(|(x, y)| x - y)
                    .collect::<Vec<_>>()
            };
        let hbie = relative_difference(
            &difference(&both.h, &cbie.h, &p),
            &difference(&both.g, &cbie.g, &q),
        );
        let cbie_residual = relative_difference(&apply(&cbie.h, &p), &apply(&cbie.g, &q));
        assert!(hbie < 2e-5, "level {level}: HBIE residual {hbie:.2e}");
        assert!(
            cbie_residual < 1e-6,
            "level {level}: CBIE residual {cbie_residual:.2e}"
        );
    }
}

/// Level 3 (3840 unknowns) of the same study; slow in a debug build.
#[test]
#[ignore = "refinement study: run with --release --ignored"]
fn hbie_residual_refinement_study() {
    let errors: Vec<f64> = (1..=3).map(|level| hbie_residual(level, 2.0)).collect();
    let observed = orders(&errors);
    assert!(errors[2] < 0.013, "errors {errors:?}");
    assert!(
        observed.iter().all(|&o| o > 0.85),
        "errors {errors:?}, orders {observed:?}"
    );
}
