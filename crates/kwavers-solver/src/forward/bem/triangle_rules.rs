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

use super::quadrature::{QuadPoint, TRIANGLE_7PT};

/// Largest relative error of a panel rule on the phase e^{ikR} (the model
/// ε(p, kD) above). Below the 2.4e-5 of the Sauter–Schwab rules for
/// touching pairs, so far pairs never limit the accuracy of an assembly.
pub(crate) const PHASE_TOLERANCE: f64 = 1e-5;

/// The rules by degree, with the largest k·D at which ε(p, kD) ≤
/// [`PHASE_TOLERANCE`]: 4(p + 1)/e · tol^{1/(p+1)}. The 7-point rule meets
/// the model on shape-regular triangles but errs up to 1.8× more on
/// needles (1.5e-5 at the model's limit 1.296 on a right-angled triangle of
/// aspect 20; an aspect-500 needle adds under 1 %), so its rung is
/// limited at half the tolerance, 4·6/e · (tol/2)^{1/6}. Every other rung
/// keeps a margin of 3× or more on every shape (kwavers #1916;
/// `triangle_rules_tests.rs`).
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

/// The cheapest rule that integrates a phase spread of `phase` = k·D over a
/// panel within [`PHASE_TOLERANCE`]; the highest rule past
/// [`MAX_RULE_PHASE`].
#[inline]
#[must_use]
pub(crate) fn rule_for_phase(phase: f64) -> &'static [QuadPoint] {
    LADDER
        .iter()
        .find(|(max_phase, _)| phase <= *max_phase)
        .map_or(LADDER[LADDER.len() - 1].1, |&(_, rule)| rule)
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
