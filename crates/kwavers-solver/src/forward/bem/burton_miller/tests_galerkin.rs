use super::super::layout::collocation_lambda;
use super::super::test_mesh::icosphere;
use super::super::tests::{apply, orders, relative_difference};
use super::super::{
    AcousticSide, BurtonMillerAssembler, BurtonMillerConfig, Coupling, Discretisation,
};
use super::*;
use crate::forward::bem::geometry::triangle_area_normal;
use kwavers_physics::acoustics::mechanics::radiation_force::special::{
    spherical_bessel_j, spherical_hankel1, spherical_hankel1_deriv,
};

/// One Galerkin operator matrix with unit weight.
fn operator(level: usize, k: f64, weights: OperatorWeights) -> Array2<Complex64> {
    let (v, t) = icosphere(level);
    assemble_galerkin(k, &v, &t, weights, OperatorWeights::default())
        .unwrap()
        .0
}

const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn frobenius(a: &Array2<Complex64>) -> f64 {
    a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// ‖A − Bᵀ‖_F / ‖A‖_F.
fn transpose_defect(a: &Array2<Complex64>, b: &Array2<Complex64>) -> f64 {
    let [n, _] = a.shape();
    let mut diff = 0.0;
    for i in 0..n {
        for j in 0..n {
            diff += (a[[i, j]] - b[[j, i]]).norm_sqr();
        }
    }
    diff.sqrt() / frobenius(a)
}

/// Galerkin matrices inherit the symmetries of the operators
/// (Steinbach 2008, §6.1–6.5): ⟨Sφ_j, φ_i⟩ and ⟨Tφ_j, φ_i⟩ are complex
/// symmetric, the K' matrix is the transpose of the K matrix, and at k = 0
/// T annihilates constants (curl_Γ 1 = 0). Touching pairs of distinct
/// elements are integrated once and their reverses transposed, so the
/// symmetric parts agree to the quadrature error of the (non-symmetric)
/// disjoint-pair rules: ‖S − Sᵀ‖/‖S‖ = 8.8e-8, 1.6e-8 for T and 7.5e-7 for
/// K' against Kᵀ at level 1, k = 2 (9.0e-8, 1.8e-8 and 8.4e-7 with both
/// orders of each touching pair integrated).
#[test]
fn galerkin_matrices_have_the_operator_symmetries() {
    let k = 2.0;
    let single = operator(
        1,
        k,
        OperatorWeights {
            single: ONE,
            ..OperatorWeights::default()
        },
    );
    let hyper = operator(
        1,
        k,
        OperatorWeights {
            hypersingular: ONE,
            ..OperatorWeights::default()
        },
    );
    let double = operator(
        1,
        k,
        OperatorWeights {
            double: ONE,
            ..OperatorWeights::default()
        },
    );
    let adjoint = operator(
        1,
        k,
        OperatorWeights {
            adjoint: ONE,
            ..OperatorWeights::default()
        },
    );
    let s_defect = transpose_defect(&single, &single);
    let t_defect = transpose_defect(&hyper, &hyper);
    let k_defect = transpose_defect(&adjoint, &double);
    assert!(s_defect < 1e-7, "S asymmetry {s_defect:.2e}");
    assert!(t_defect < 1e-7, "T asymmetry {t_defect:.2e}");
    assert!(k_defect < 1e-6, "K' vs Kᵀ {k_defect:.2e}");

    let static_hyper = operator(
        1,
        0.0,
        OperatorWeights {
            hypersingular: ONE,
            ..OperatorWeights::default()
        },
    );
    let ones = vec![ONE; static_hyper.shape()[0]];
    let t1: f64 = apply(&static_hyper, &ones).iter().map(|v| v.norm()).sum();
    assert!(t1 < 1e-12 * frobenius(&static_hyper), "T·1 = {t1:.2e}");
}

/// Each touching pair of distinct elements is integrated once (`Pairs`):
/// the pair (f, e) is (e, f) transposed with K and K' exchanged. On the
/// icosahedron at k = 2 every reversed edge and vertex pair integrated on
/// its own by order 20 (converged here) agrees with the stored pair to
/// 1e-12 of each kernel's largest entry.
#[test]
fn reversed_touching_pairs_are_the_stored_pairs_transposed() {
    let (v, t) = icosphere(0);
    let elems: Vec<Element> = t.iter().map(|&nodes| Element::new(nodes, &v)).collect();
    let rules = SauterSchwabLadder::fixed(20).unwrap();
    let pairs = Pairs::new(2.0, &elems, v.len(), &rules);
    for &(e, f) in &pairs.touching {
        let relation = PairRelation::of(elems[f].nodes, elems[e].nodes);
        let (stored, direct) = (pairs.get(f, e, relation), pairs.integrate(f, e, relation));
        for (s, d) in stored.iter().zip(&direct) {
            let scale = d.iter().flatten().map(|z| z.norm()).fold(0.0, f64::max);
            for (a, b) in s.iter().flatten().zip(d.iter().flatten()) {
                assert!((a - b).norm() <= 1e-12 * scale, "pair ({f}, {e})");
            }
        }
    }
    // 30 edge and 60 vertex pairs.
    assert_eq!(pairs.touching.len(), 90);
}

/// The surface spherical harmonic z = cos θ is an eigenfunction of every
/// boundary operator of the unit sphere (Nédélec 2001, §2.6):
/// ```text
/// S z = i k j₁(k) h₁(k) z,      T z = i k³ j₁'(k) h₁'(k) z
/// ```
/// (T = −W; at k = 0 the eigenvalues are ⅓ and −⅔). The Galerkin residual
/// ‖A z_h − λ M z_h‖ / ‖λ M z_h‖ falls at second order, which also fixes the
/// sign of Maue's form, including its k² term (at k = 1.5, λ_T = −0.407 +
/// 0.063i; near k = 2 λ_T passes close to zero and a relative residual says
/// little). Measured over levels 1–2: k = 0, S 3.16e-2 → 7.86e-3 (order
/// 2.01), T 2.88e-2 → 7.77e-3 (1.89); k = 1.5, S 5.92e-2 → 1.54e-2 (1.94),
/// T 8.54e-2 → 2.33e-2 (1.87).
fn eigen_residuals(level: usize, k: f64) -> [f64; 2] {
    let (v, t) = icosphere(level);
    let both = |weights| assemble_galerkin(k, &v, &t, weights, OperatorWeights::default());
    let (single, _) = both(OperatorWeights {
        single: ONE,
        ..OperatorWeights::default()
    })
    .unwrap();
    let (hyper, mass) = assemble_galerkin(
        k,
        &v,
        &t,
        OperatorWeights {
            hypersingular: ONE,
            ..OperatorWeights::default()
        },
        OperatorWeights {
            mass: ONE,
            ..OperatorWeights::default()
        },
    )
    .unwrap();
    let (lambda_s, lambda_t) = if k == 0.0 {
        (
            Complex64::new(1.0 / 3.0, 0.0),
            Complex64::new(-2.0 / 3.0, 0.0),
        )
    } else {
        let i = Complex64::new(0.0, 1.0);
        let dj = spherical_hankel1_deriv(1, k).re;
        (
            i * k * spherical_bessel_j(1, k) * spherical_hankel1(1, k),
            i * k.powi(3) * dj * spherical_hankel1_deriv(1, k),
        )
    };
    let z: Vec<Complex64> = v.iter().map(|p| Complex64::new(p[2], 0.0)).collect();
    let mz = apply(&mass, &z);
    let residual = |a: &Array2<Complex64>, lambda: Complex64| {
        let expected: Vec<Complex64> = mz.iter().map(|m| m * lambda).collect();
        relative_difference(&apply(a, &z), &expected)
    };
    [residual(&single, lambda_s), residual(&hyper, lambda_t)]
}

#[test]
fn galerkin_operators_match_sphere_eigenvalues() {
    for k in [0.0, 1.5] {
        let coarse = eigen_residuals(1, k);
        let fine = eigen_residuals(2, k);
        for (name, c, f) in [("S", coarse[0], fine[0]), ("T", coarse[1], fine[1])] {
            let order = orders(&[c, f])[0];
            assert!(f < 0.03, "k = {k}, {name}: {c:.2e} → {f:.2e}");
            assert!(order > 1.7, "k = {k}, {name}: {c:.2e} → {f:.2e}");
        }
    }
}

/// Maue's form agrees with the directly collocated Guiggiani finite part:
/// for the interpolant u_h of the plane wave e^{ik d·x}, the Galerkin
/// vector ⟨T u_h, φ_i⟩ against the degree-2 Gauss rule (at the
/// discontinuous collocation points) of the collocated T u_h tested with
/// φ_i. The difference is the O(h) consistency error of the collocated
/// operator, 5.5e-2 → 2.9e-2 over levels 1–2 at k = 2; a sign error in the
/// Maue form would make it ≈ 2.
fn maue_vs_finite_part(level: usize, k: f64) -> f64 {
    let (v, t) = icosphere(level);
    let d = [0.36, -0.48, 0.8];
    let field = |p: &[f64; 3]| Complex64::new(0.0, k * dot(d, *p)).exp();
    let u: Vec<Complex64> = v.iter().map(field).collect();
    let galerkin = apply(
        &operator(
            level,
            k,
            OperatorWeights {
                hypersingular: ONE,
                ..OperatorWeights::default()
            },
        ),
        &u,
    );
    let collocated = |coupling| {
        let mut cfg = BurtonMillerConfig::new(1.0, 1.0)
            .with_coupling(coupling)
            .with_side(AcousticSide::Interior)
            .with_discretisation(Discretisation::DiscontinuousLinear);
        cfg.wavenumber = k;
        BurtonMillerAssembler::new(cfg).assemble(&v, &t).unwrap()
    };
    let (cbie, both) = (collocated(Coupling::Cbie), collocated(Coupling::Fixed(ONE)));
    let u_dc = cbie.layout.from_vertex_values(&t, &u);
    let tu: Vec<Complex64> = apply(&both.h, &u_dc)
        .into_iter()
        .zip(apply(&cbie.h, &u_dc))
        .map(|(a, b)| a - b)
        .collect();
    let mut tested = vec![Complex64::ZERO; v.len()];
    for (e, elem) in t.iter().enumerate() {
        let (area, _) = triangle_area_normal(v[elem[0]], v[elem[1]], v[elem[2]]);
        for m in 0..3 {
            let lambda = collocation_lambda(m);
            for (a, &node) in elem.iter().enumerate() {
                tested[node] += tu[3 * e + m] * (area / 3.0 * lambda[a]);
            }
        }
    }
    relative_difference(&galerkin, &tested)
}

#[test]
fn maue_form_matches_collocated_finite_part() {
    let coarse = maue_vs_finite_part(1, 2.0);
    let fine = maue_vs_finite_part(2, 2.0);
    assert!(fine < coarse, "{coarse:.2e} → {fine:.2e}");
    assert!(fine < 0.1, "{coarse:.2e} → {fine:.2e}");
}
