//! Symmetric triangle rules of increasing degree, and the choice of rule for
//! an integrand that oscillates like e^{ikR}.
//!
//! The boundary kernels carry the phase e^{ikR}, which varies by up to k·D
//! over a panel of diameter D. Instead of splitting a panel until k·D is
//! small (which multiplies the cost of a Galerkin pair by (k·D)⁴ when both
//! the outer and the inner rule split), the rule's polynomial degree is
//! raised with k·D (variable-order quadrature, Sauter & Schwab 2011,
//! *Boundary Element Methods*, §5.3.2, with the oscillation in place of the
//! distance ratio). Panels are still split by the distance criterion of
//! `integrals.rs`, and by the wavelength only past the highest rule here.
//!
//! ## Error model
//!
//! An n-point Gauss–Legendre rule on [−1, 1] has the remainder
//! 2^{2n+1}(n!)⁴ / ((2n+1)((2n)!)³) · f^{(2n)} (Abramowitz & Stegun 1964,
//! 25.4.30). For f = e^{iωt} this is (e·ω/(4n))^{2n} up to an O(1) factor
//! (Stirling). With degree p = 2n − 1 and ω = k·D/2 (half the panel), a
//! degree-p rule on a panel of phase spread k·D errs by about
//! ```text
//!   ε(p, kD) = (e·kD / (4(p + 1)))^{p+1}.
//! ```
//! For the degree-5 rule at k·D = 2.4 this gives 4.1e-4; the measured error
//! of a far Galerkin pair there was 3.3e-4 (kwavers #1911). The rule used on
//! a panel is the cheapest one of the ladder with ε ≤ [`PHASE_TOLERANCE`];
//! `triangle_rules_tests.rs` checks every rung at its largest phase against
//! a resolved plane-wave integral.
//!
//! ## Rules
//!
//! Dunavant (1985) rules with positive weights and interior points: degree
//! 5 (7 points, `quadrature::TRIANGLE_7PT`), 6 (12), 8 (16), 10 (25),
//! 12 (33) and 14 (42). The orbit generators were checked against the
//! moment equations to 1e-19 in extended precision (every monomial
//! λ₁^a λ₂^b with a + b ≤ p is exact; `triangle_rules_tests.rs` repeats this
//! in f64).
//!
//! ## References
//!
//! - Dunavant, D.A. (1985). High degree efficient symmetrical Gaussian
//!   quadrature rules for the triangle. *Int. J. Numer. Methods Eng.*
//!   21(6):1129–1148, Table I.
//! - Abramowitz, M. & Stegun, I.A. (1964). *Handbook of Mathematical
//!   Functions*, 25.4.30.
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.3.
//! - Marburg, S. (2002). Six boundary elements per wavelength: is that
//!   enough? *J. Comput. Acoust.* 10(1):25–51.

use std::ops::RangeInclusive;

use super::geometry::{cross, dot, norm_sq, sub};
use super::quadrature::{QuadPoint, TRIANGLE_7PT};

/// Largest relative error of a panel rule on the phase e^{ikR} (the model
/// ε(p, kD) above), and the target of the Sauter–Schwab rules for touching
/// pairs (`sauter_schwab.rs`).
pub(crate) const PHASE_TOLERANCE: f64 = 1e-5;

/// The rules by degree, with the largest k·D at which ε(p, kD) ≤
/// [`PHASE_TOLERANCE`]: 4(p + 1)/e · tol^{1/(p+1)}. The 7-point rule meets
/// the model on shape-regular triangles but errs up to 1.8× more on
/// needles (1.5e-5 at the model's limit 1.296 on a right-angled triangle of
/// aspect 20; an aspect-500 needle adds under 1 %), so its rung here is
/// limited at half the tolerance, 4·6/e · (tol/2)^{1/6}, the limit for a
/// panel of unknown shape; [`seven_point_phase`] gives a known shape its own
/// limit. Every other rung keeps a margin of 3× or more on every shape
/// (kwavers #1916; `triangle_rules_tests.rs`).
const LADDER: [(f64, &[QuadPoint]); 6] = [
    (1.154_547_4, &TRIANGLE_7PT),
    (1.988_739_2, &DEGREE_6),
    (3.685_127, &DEGREE_8),
    (5.683_459_1, &DEGREE_10),
    (7.890_299_3, &DEGREE_12),
    (10.245_270_6, &DEGREE_14),
];

/// Points of the largest rule.
pub(crate) const MAX_RULE_POINTS: usize = DEGREE_14.len();

/// Largest k·D the highest rule integrates within [`PHASE_TOLERANCE`]; a
/// wider panel is split.
pub(crate) const MAX_RULE_PHASE: f64 = LADDER[LADDER.len() - 1].0;

/// Largest k·D of the 7-point rule on a panel of unknown shape (the needle
/// limit, half the tolerance).
pub(crate) const SEVEN_POINT_NEEDLE_PHASE: f64 = LADDER[0].0;

/// Largest k·D of the 7-point rule under the model ε(5, kD) at the full
/// tolerance, 4·6/e · tol^{1/6}: no shape takes the rule further.
pub(crate) const SEVEN_POINT_MODEL_PHASE: f64 = 1.295_935_618_379_182_4;

/// The cheapest rule that integrates a phase spread of `phase` = k·D over a
/// panel within [`PHASE_TOLERANCE`], the 7-point rule up to
/// `seven_point_phase` (from [`seven_point_phase`], or
/// [`SEVEN_POINT_NEEDLE_PHASE`] for any shape); the highest rule past
/// [`MAX_RULE_PHASE`].
#[inline]
#[must_use]
pub(crate) fn rule_for_phase(phase: f64, seven_point_phase: f64) -> &'static [QuadPoint] {
    if phase <= seven_point_phase {
        return &TRIANGLE_7PT;
    }
    LADDER[1..]
        .iter()
        .find(|(max_phase, _)| phase <= *max_phase)
        .map_or(LADDER[LADDER.len() - 1].1, |&(_, rule)| rule)
}

/// Largest k·D at which the 7-point rule meets [`PHASE_TOLERANCE`] on the
/// triangle with corners `corners` (any similar triangle has the same).
///
/// The rule integrates degree 5, so its error on the shape moments
/// ∫ λ_m e^{i φ·λ} dA of a plane wave with vertex phases φ is led by the
/// residual R_m(φ) of λ_m (φ·λ)⁵/5!, a quintic in φ that a common shift of
/// φ leaves unchanged. Along a direction s in the plane, φ = k s·Q
/// reduces to the pattern (0, w, μw) for the width w of the triangle along
/// s. The residual peaks at μ = 0 (two vertices level, the needle pattern
/// c(0)) and is 0.552·c(0) at μ = ½. The largest residual over directions
/// is taken over the six that make an edge level (μ = 0, w the altitude
/// h_e) or run along an edge (w = L_e, μ the opposite vertex's projection);
/// over 400 random triangles that underestimates the largest over all
/// directions by under 6 %. With ρ = max_e max(c(0) h_e⁵, c(μ_e) L_e⁵) /
/// (c(0) D⁵) ≤ 1 the limit is the needle limit [`SEVEN_POINT_NEEDLE_PHASE`]
/// times ρ^{−1/5}, at most [`SEVEN_POINT_MODEL_PHASE`]. Every triangle then
/// errs by at most 9.0e-6 at its limit (equilateral 8.4e-6 at 1.296;
/// needles 8.5e-6 at 1.155; kwavers #1921).
#[must_use]
pub(crate) fn seven_point_phase(corners: [[f64; 3]; 3]) -> f64 {
    let mut longest = 0.0f64;
    let mut worst = 0.0f64;
    for i in 0..3 {
        let (a, b, c) = (corners[i], corners[(i + 1) % 3], corners[(i + 2) % 3]);
        let edge = sub(b, a);
        let to_c = sub(c, a);
        let length_sq = dot(edge, edge);
        if length_sq <= 0.0 {
            return SEVEN_POINT_NEEDLE_PHASE;
        }
        let length = length_sq.sqrt();
        let altitude = norm_sq(cross(edge, to_c)).sqrt() / length;
        let mu = dot(edge, to_c) / length_sq;
        longest = longest.max(length);
        worst = worst
            .max(altitude.powi(5))
            .max(length.powi(5) * seven_point_residual(mu) / seven_point_residual(0.0));
    }
    let rho = worst / longest.powi(5);
    if rho.is_nan() || rho <= 0.0 {
        return SEVEN_POINT_NEEDLE_PHASE;
    }
    (SEVEN_POINT_NEEDLE_PHASE * rho.powf(-0.2)).min(SEVEN_POINT_MODEL_PHASE)
}

/// c(μ) = max_m |R_m| for the vertex phases (0, 1, μ), from
/// [`SEVEN_POINT_RESIDUAL`].
fn seven_point_residual(mu: f64) -> f64 {
    SEVEN_POINT_RESIDUAL
        .iter()
        .map(|row| row.iter().rev().fold(0.0, |acc, &a| acc * mu + a).abs())
        .fold(0.0, f64::max)
}

/// `[m][j]`: the coefficient of μ^j in the residual of the 7-point rule on
/// λ_m (λ₁ + μλ₂)⁵, C(5, j)·(Σ_q w_q λ_{q,m} λ_{q,1}^{5−j} λ_{q,2}^j −
/// ⟨λ_m λ₁^{5−j} λ₂^j⟩) with ⟨λ₀^a λ₁^b λ₂^c⟩ = 2·a!·b!·c!/(a + b + c + 2)!
/// (the area-coordinate integral over the area).
const SEVEN_POINT_RESIDUAL: [[f64; 6]; 3] = seven_point_residual_table();

const fn seven_point_residual_table() -> [[f64; 6]; 3] {
    const fn pow(x: f64, n: u32) -> f64 {
        let mut out = 1.0;
        let mut i = 0;
        while i < n {
            out *= x;
            i += 1;
        }
        out
    }
    const fn factorial(n: u32) -> f64 {
        let mut out = 1.0;
        let mut i = 2;
        while i <= n {
            out *= i as f64;
            i += 1;
        }
        out
    }
    let binomial = [1.0, 5.0, 10.0, 10.0, 5.0, 1.0];
    let mut out = [[0.0; 6]; 3];
    let mut m = 0;
    while m < 3 {
        let mut j = 0;
        while j < 6 {
            let (b, c) = (5 - j as u32, j as u32);
            let mut rule = 0.0;
            let mut q = 0;
            while q < TRIANGLE_7PT.len() {
                let l = TRIANGLE_7PT[q].bary;
                rule += TRIANGLE_7PT[q].weight * l[m] * pow(l[1], b) * pow(l[2], c);
                q += 1;
            }
            let mut powers = [0u32, b, c];
            powers[m] += 1;
            let exact = 2.0 * factorial(powers[0]) * factorial(powers[1]) * factorial(powers[2])
                / factorial(powers[0] + powers[1] + powers[2] + 2);
            out[m][j] = binomial[j] * (rule - exact);
            j += 1;
        }
        m += 1;
    }
    out
}

/// The model error ε(p, kD) = (e·kD/(4(p + 1)))^{p+1} of a degree-`degree`
/// rule on a phase spread `phase` = k·D.
#[must_use]
pub(crate) fn phase_error(degree: usize, phase: f64) -> f64 {
    let order = degree as f64 + 1.0;
    (std::f64::consts::E * phase / (4.0 * order)).powf(order)
}

/// The lowest Gauss–Legendre order n in `orders` whose degree 2n − 1 meets
/// [`PHASE_TOLERANCE`] on the phase spread `phase` under ε(2n − 1, phase),
/// or `None` when even the highest order does not (or `phase` is NaN).
/// The one order model of the tensor Gauss–Legendre rules: Duffy and
/// finite-part rules (`singular.rs`) and Sauter–Schwab rules
/// (`sauter_schwab.rs`).
#[must_use]
pub(crate) fn gauss_legendre_order(phase: f64, orders: RangeInclusive<usize>) -> Option<usize> {
    orders
        .into_iter()
        .find(|&n| phase_error(2 * n - 1, phase) <= PHASE_TOLERANCE)
}

/// The largest k·D at which a degree-`degree` rule meets `tolerance` under
/// the error model of this module.
#[cfg(test)]
pub(crate) fn max_phase(degree: usize, tolerance: f64) -> f64 {
    let order = degree as f64 + 1.0;
    4.0 * order / std::f64::consts::E * tolerance.powf(1.0 / order)
}

/// The full rule from its orbit generators: the centroid weight, the
/// (a, a, 1 − 2a) orbits as `[a, w]` and the (a, b, 1 − a − b) orbits as
/// `[a, b, w]`, with weights summing to 1.
const fn expand<const N: usize>(
    centroid: Option<f64>,
    s21: &[[f64; 2]],
    s111: &[[f64; 3]],
) -> [QuadPoint; N] {
    let mut out = [QuadPoint {
        bary: [0.0; 3],
        weight: 0.0,
    }; N];
    let mut n = 0;
    if let Some(weight) = centroid {
        out[0] = QuadPoint {
            bary: [1.0 / 3.0; 3],
            weight,
        };
        n = 1;
    }
    let mut i = 0;
    while i < s21.len() {
        let [a, weight] = s21[i];
        let c = 1.0 - 2.0 * a;
        let points = [[a, a, c], [a, c, a], [c, a, a]];
        let mut j = 0;
        while j < 3 {
            out[n] = QuadPoint {
                bary: points[j],
                weight,
            };
            n += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < s111.len() {
        let [a, b, weight] = s111[i];
        let c = 1.0 - a - b;
        let points = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let mut j = 0;
        while j < 6 {
            out[n] = QuadPoint {
                bary: points[j],
                weight,
            };
            n += 1;
            j += 1;
        }
        i += 1;
    }
    assert!(n == N, "orbit count does not match the rule size");
    out
}

/// Degree 6, 12 points.
pub(crate) const DEGREE_6: [QuadPoint; 12] = expand(
    None,
    &[
        [0.2492867451709104, 0.11678627572637938],
        [0.06308901449150223, 0.05084490637020682],
    ],
    &[[0.05314504984481694, 0.3103524510337844, 0.08285107561837356]],
);

/// Degree 8, 16 points.
pub(crate) const DEGREE_8: [QuadPoint; 16] = expand(
    Some(0.14431560767778717),
    &[
        [0.4592925882927231, 0.09509163426728463],
        [0.17056930775176019, 0.10321737053471824],
        [0.05054722831703098, 0.03245849762319808],
    ],
    &[[
        0.008394777409957596,
        0.2631128296346381,
        0.027230314174434993,
    ]],
);

/// Degree 10, 25 points.
pub(crate) const DEGREE_10: [QuadPoint; 25] = expand(
    Some(0.09081799038275477),
    &[
        [0.4855776333836578, 0.036725957756466115],
        [0.10948157548503683, 0.0453210594355278],
    ],
    &[
        [
            0.14170721941487882,
            0.30793983876412123,
            0.07275791684542061,
        ],
        [
            0.025003534762686103,
            0.24667256063990187,
            0.028327242531057208,
        ],
        [
            0.009540815400299505,
            0.06680325101219996,
            0.009421666963732762,
        ],
    ],
);

/// Degree 12, 33 points.
pub(crate) const DEGREE_12: [QuadPoint; 33] = expand(
    None,
    &[
        [0.48821738977383644, 0.02573106644042592],
        [0.4397243922945072, 0.043692544537925246],
        [0.271210385012093, 0.06285822421793413],
        [0.12757614554187255, 0.03479611293089032],
        [0.02131735045314826, 0.006166261051530707],
    ],
    &[
        [
            0.11534349453466788,
            0.27571326968596843,
            0.040371557766297535,
        ],
        [0.02283833222229162, 0.2813255809897662, 0.02235677320233531],
        [
            0.025734050548369792,
            0.11625191590745088,
            0.017316231108680667,
        ],
    ],
);

/// Degree 14, 42 points.
pub(crate) const DEGREE_14: [QuadPoint; 42] = expand(
    None,
    &[
        [0.4889639103643345, 0.02188358136392221],
        [0.4176447192902207, 0.03278835352449366],
        [0.2734775283086245, 0.051774104484100705],
        [0.1772055324197441, 0.04216258873828644],
        [0.06179988312260631, 0.014433699678150724],
        [0.01939096125593109, 0.004923403606078],
    ],
    &[
        [
            0.05712475741336637,
            0.17226668786724114,
            0.02466575321169835,
        ],
        [
            0.09291624937251468,
            0.33686145984780014,
            0.03857151080006983,
        ],
        [
            0.014646950057636953,
            0.29837288214787594,
            0.014436308114408103,
        ],
        [
            0.001268330946050782,
            0.11897449770556283,
            0.005010228842974511,
        ],
    ],
);

#[cfg(test)]
#[path = "triangle_rules_tests.rs"]
mod tests;
