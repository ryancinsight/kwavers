use super::*;

/// `∫_τ̂ x̂₁^a x̂₂^b dx̂ = 1/((b + 1)(a + b + 2))` on `τ̂ = {0 ≤ x̂₂ ≤ x̂₁ ≤ 1}`.
fn monomial(a: i32, b: i32) -> f64 {
    1.0 / (f64::from(b + 1) * f64::from(a + b + 2))
}

/// Every reference rule integrates a smooth integrand over `τ̂ × τ̂`
/// exactly: its sub-maps tile the product domain with the right Jacobian
/// (Sauter & Schwab 2011, §5.2). A product of monomials of total degree n is
/// ξⁿ times its value at ξ = 1, so with the radial Jacobian ξ³ its radial
/// integral is 1/(n + 4); up to n = 6 the 5-point angular rule integrates
/// them to round-off.
#[test]
fn reference_rules_tile_the_product_domain() {
    let rules = SauterSchwab::new(5).unwrap();
    let cases = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 1, 0, 1],
        [2, 0, 1, 1],
        [0, 2, 2, 0],
        [3, 1, 0, 2],
    ];
    for [a, b, c, d] in cases {
        let exact = monomial(a, b) * monomial(c, d);
        for (name, rule) in [
            ("coincident", &rules.coincident),
            ("edge", &rules.edge),
            ("vertex", &rules.vertex),
        ] {
            let radial = 1.0 / f64::from(a + b + c + d + 4);
            let sum: f64 = rule
                .iter()
                .map(|&(x, y, w)| w * x[0].powi(a) * x[1].powi(b) * y[0].powi(c) * y[1].powi(d))
                .sum::<f64>()
                * radial;
            assert!(
                (sum - exact).abs() < 1e-14,
                "{name} [{a},{b},{c},{d}]: {sum} vs {exact}"
            );
        }
    }
}

/// Every direction lies in `τ̂` (so does ξ times it for ξ ≤ 1) and its
/// barycentric coordinates sum to one.
#[test]
fn reference_points_lie_in_the_reference_triangle() {
    let rules = SauterSchwab::new(3).unwrap();
    for rule in [&rules.coincident, &rules.edge, &rules.vertex] {
        for &(x, y, w) in rule.iter() {
            assert!(w > 0.0);
            for p in [x, y] {
                assert!(0.0 <= p[1] && p[1] <= p[0] && p[0] <= 1.0, "{p:?}");
                let l = [1.0 - p[0], p[0] - p[1], p[1]];
                assert!((l.iter().sum::<f64>() - 1.0).abs() < 1e-15);
            }
        }
    }
}

/// The singular rules converge exponentially on the 1/R kernel (radial
/// integral ∫ ξ³/(ξρ) dξ = 1/(3ρ)): on the
/// reference triangle (`Q = (0,0), (1,0), (1,1)` in the plane) the identical
/// panel integral `∫∫ 1/|x − y|` changes by 3.9e-6 between orders 6 and 8
/// (its regularised integrand has complex poles at distance ½ from the cube
/// in η₃, which sets the rate), the common-edge one by 2.3e-7 and the
/// common-vertex one by 2.6e-10 (the second triangle folded out of the
/// plane).
#[test]
fn singular_rules_converge_on_the_coulomb_kernel() {
    let embed = |p: [f64; 2]| [p[0], p[1], 0.0];
    // Edge-adjacent partner: shares Q₀Q₁, third vertex (1, −1, 0.5) under
    // the map x = Q₀ + x̂₁(Q₁ − Q₀) + x̂₂(Q₂ − Q₁).
    let edge_partner = |p: [f64; 2]| [p[0], -p[1], 0.5 * p[1]];
    // Vertex-adjacent partner: shares Q₀ only.
    let vertex_partner = |p: [f64; 2]| [-p[0], -0.3 * p[0] - 0.7 * p[1], 0.4 * p[1]];
    let integral = |order: usize| {
        let rules = SauterSchwab::new(order).unwrap();
        let sum = |rule: &[PairPoint], fy: &dyn Fn([f64; 2]) -> [f64; 3]| -> f64 {
            rule.iter()
                .map(|&(x, y, w)| {
                    let (a, b) = (embed(x), fy(y));
                    let r = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                        .sqrt();
                    w / (3.0 * r)
                })
                .sum()
        };
        [
            sum(&rules.coincident, &embed),
            sum(&rules.edge, &edge_partner),
            sum(&rules.vertex, &vertex_partner),
        ]
    };
    let (coarse, fine) = (integral(6), integral(8));
    let tolerance = [1e-5, 1e-6, 1e-9];
    for ((c, f), tol) in coarse.iter().zip(&fine).zip(tolerance) {
        assert!((c - f).abs() < tol * f.abs(), "{coarse:?} vs {fine:?}");
    }
}

/// The closed-form radial moments match a 40-point Gauss–Legendre rule
/// (exact to degree 79, so resolved to round-off up to κ ≈ 40) to 1e-12
/// on both sides of the switch from the series to the recurrence
/// (κ = 0.5, where the upward recurrence amplifies rounding most) and at
/// large κ.
#[test]
fn radial_moments_match_quadrature() {
    use kwavers_math::fft::Complex64;
    let rule = UnitGaussLegendre::new(40).unwrap();
    for kappa in [
        0.0, 1e-6, 0.1, 0.249_999, 0.25, 0.250_001, 1.0, 2.5, 7.0, 31.0,
    ] {
        let got = radial_moments(kappa, 1.0 / kappa);
        for (m, &value) in (1i32..).zip(&got) {
            let exact: Complex64 = rule
                .points
                .iter()
                .map(|&(t, w)| Complex64::new(0.0, kappa * t).exp() * (w * t.powi(m)))
                .sum();
            assert!(
                (value - exact).norm() < 1e-12,
                "κ = {kappa}, m = {m}: {value} vs {exact}"
            );
        }
    }
}
