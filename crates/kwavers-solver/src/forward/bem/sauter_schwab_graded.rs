//! Graded angular rules for touching pairs of needle-shaped or sharply
//! folded elements.
//!
//! In every Sauter–Schwab sub-map `y − x = ξ·d(η)` (`sauter_schwab.rs`), so
//! after the radial integration the kernels' totals (the moments summed
//! over the shape functions, which sum to one) leave the angular integrands
//! ```text
//!   S(η) = J I₂(kρ)/ρ,   K(η) = J (d·n_y) (ikρ I₂ − I₁)(kρ)/ρ³,
//!   K'(η) = −J (d·n_x) (ikρ I₂ − I₁)(kρ)/ρ³
//! ```
//! (J the angular Jacobian, ρ = |d(η)|, `I_m` the radial moments, constants
//! dropped). On a needle of aspect A (longest edge over its altitude) ρ
//! falls to ~1/A of its size where `d` turns along the needle's short
//! direction, which puts a near-singularity of width ~1/A into the angular
//! cube; a pair folded to a sharp wedge does the same through the double
//! layers. A tensor rule then converges like ρ^{−n} with ρ − 1 ~ 1/A: on a
//! right-angled needle of aspect 12.5 the order-6 rules err by up to 3.6e-2
//! and order 14 still by 6.5e-5 (kwavers #1921).
//!
//! Shape-regular elements can meet the same way: a vertex partner that
//! folds back over the test element, or an edge pair folded close to a
//! right angle, erred by up to 5.6e-5 at order 7 over 2,400 random pairs of
//! aspect ≤ 1.75. Such pairs are found without kernel evaluations: the
//! static totals of S, K and K' by the angular orders 6 and 7 differ by
//! more than [`SPREAD_TOLERANCE`] (1.3 % of those random pairs, no
//! level-3 icosphere pair). Elements of moderate aspect, up to
//! [`NEEDLE_ASPECT`] (right-angled isosceles triangles from split squares
//! among them), are checked the same way at [`MODERATE_SPREAD_TOLERANCE`];
//! only needles past it are graded whatever their spread.
//!
//! The angular cube of each sub-map is therefore partitioned adaptively
//! from these totals, which cost one radial-moment evaluation per point and
//! no shape functions: a box's integrals by the lowest angular rule of the
//! ladder are compared with the sums over its halves along each direction,
//! the box with the largest difference (relative to the pair's totals) is
//! halved along the direction where the difference is largest, and this
//! repeats until the differences sum to [`PARTITION_TOLERANCE`]. Halving
//! along one direction at a time grades the boxes geometrically towards the
//! near-singular faces only, so the box count grows like log A. Because
//! the totals carry the phase, boxes are also halved where the lowest rule
//! does not resolve the oscillation, and the partition does not depend on
//! the order then used on it, so a higher order only adds accuracy. From
//! the static factors alone (k = 0) and the pair's own order, a needle pair
//! sharing its short edge erred by 1.3e-5 at phase 13 (order 7) and a
//! long-edge pair by 1.4e-5 at order 10 (1.6e-6 at orders 9 and 11). On
//! the oscillatory totals, fourteen needle (aspect 12.5), folded (30° to
//! 85°) and aspect-2 and -4 pairs stay within 2.3e-6 against order 40 at
//! every phase from 0 to the ladder's last limit, 46.4, in steps of 0.05.
//! A halving's difference is the larger of the oscillatory and the static
//! totals' (each relative to the pair's totals of its kind), so the
//! partition is never coarser than the static totals (those of the spread
//! check) require: on the oscillatory totals alone a jittered-cube
//! vertex pair (aspects 2.06 and 2.66) stopped at 3 boxes at phases 3.4 to
//! 9.2 (4 at phase 0) and erred by up to 1.21e-5, about as much as plain
//! order 7; it now keeps its 4 boxes and stays within 1.6e-7.
//! The moments are then integrated by the pair's angular rule on every box
//! (global adaptive cubature, Genz & Malik 1980; geometric grading as in
//! Sauter & Schwab 2011, §5.3.2).
//!
//! # References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.2–5.3.
//! - Genz, A.C. & Malik, A.A. (1980). An adaptive algorithm for numerical
//!   integration over an n-dimensional rectangular region. *J. Comput. Appl.
//!   Math.* 6(4):295–302.

use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;

use super::geometry::{dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{
    radial_moments, AngularRule, PairPoint, PairRules, Touch, ANGULAR_LADDER,
};
use super::triangle_rules::PHASE_TOLERANCE;

/// Aspect (longest edge over its altitude) up to which the angular ladder
/// is calibrated (`sauter_schwab.rs`) and coincident and flat edge pairs
/// are integrated on the whole cube without a check. Up to aspect 1.82 the
/// plain order-6 rules stay within 4.8e-6 on flat and folded pairs; at
/// aspect 2 (right-angled isosceles triangles) folded edge pairs err by
/// 1.1e-5 to 4.8e-5 at order 6.
pub(crate) const REGULAR_ASPECT: f64 = 1.75;
/// Aspect above which a touching pair is a needle and integrated on graded
/// angular boxes whatever its spread. Up to it, edge and vertex pairs are
/// checked: the pair's own order meets [`PHASE_TOLERANCE`] unless the
/// static spread flags it. Over 795 touching pairs (box meshes of right
/// triangles of aspect 2 to 6.2, a jittered cube mesh, random pairs of
/// aspect 1.75 to 6, folded right triangles and needles) at the ladder's
/// switch phases, the pairs of aspect 1.75 to 2.2 that the spread passes
/// err by at most 3.9e-6 (7.1e-6 for one edge pair of aspect 1.78 at phase
/// 30.9, from the oscillation); over eleven jittered cube meshes, six
/// random families of aspect 1.75 to 2.2, split-quad cylinders and cube
/// meshes at phases 0 to 46.4, those passed at [`MODERATE_SPREAD_TOLERANCE`]
/// err by at most 5.2e-6. Past 2.2 the passed pairs reach 1.0e-5 (an
/// edge pair of aspect 2.35 at phase 13) and coincident pairs 1.5e-5 (aspect
/// 2.73), errors of the oscillation that the static spread does not see
/// (kwavers #1921). Right-angled isosceles triangles (aspect 2, from split
/// squares) are thus checked: on a cube mesh 5 of 46 touching pairs are
/// flagged, and grading all of them made Galerkin assembly 13–28 % slower
/// than the former 4-D rules for no gain on the others.
pub(crate) const NEEDLE_ASPECT: f64 = 2.2;
/// Cosine band around a right-angled fold of an edge pair: a fold whose
/// cosine lies in it (a cube's edges, where rounding leaves |cos| ~ 1e-16)
/// is checked, never graded, so equal geometries take one path.
const RIGHT_ANGLE_BAND: f64 = 1e-9;
/// Largest difference between the static totals of S, K and K' by the
/// angular order 6 and the pair's own order (7 or more; relative to the
/// latter's totals) of a touching pair integrated on the whole cube. Over 2,400 random coincident, edge and
/// vertex pairs of aspect ≤ 1.75 (edges folded by up to 90°) the pairs
/// within it err by at most 6.2e-6 at order 7 at phases 0, 6.5 and 13
/// against order 28; the 33 past it (1.3 %, vertex pairs whose partner
/// folds over the test element and edge pairs folded close to a right
/// angle) by up to 5.6e-5. Level-3 icosphere pairs stay below 6.7e-7.
pub(crate) const SPREAD_TOLERANCE: f64 = PHASE_TOLERANCE;
/// [`SPREAD_TOLERANCE`] for checked pairs with an element past
/// [`REGULAR_ASPECT`]. Their error reaches about twice their spread (2.1×
/// to 2.7× on the worst pairs of aspect 1.75 to 2.2): at
/// [`SPREAD_TOLERANCE`] a vertex pair of aspects 2.13 and 2.09 passed with
/// an error of 1.4e-5 at order 7, and at half of it a jittered-cube vertex
/// pair of aspects 2.18 and 1.91 (spread 3.9e-6) with 8.2e-6, a margin of
/// only 1.2×. At 0.35 of it the passed pairs of 970 jittered-cube pairs
/// err by at most 5.3e-6 (phases 0 to 19.6 against composite order-16
/// references), the regular cube meshes' flagged pairs stay the same 5 of
/// 46 (their aspect-2 vertex pairs spread by 2.75e-6), and 410 instead of
/// 338 of the 970 are graded.
pub(crate) const MODERATE_SPREAD_TOLERANCE: f64 = 0.35 * PHASE_TOLERANCE;
/// Summed indicator differences, relative to the pair's totals (the
/// larger of the oscillatory and the static ones per box), at which the
/// partition stops (graded needle and folded pairs then meet
/// [`PHASE_TOLERANCE`] with a margin of 4× or more against order 40).
pub(crate) const PARTITION_TOLERANCE: f64 = 0.05 * PHASE_TOLERANCE;
/// Most angular boxes of one pair; a pair that needs more (aspect far past
/// 10⁴) is integrated on these and a warning is logged.
const MAX_BOXES: usize = 512;

/// The rules that grade touching pairs, the same for every angular order of
/// the ladder.
#[derive(Debug, Clone)]
pub(crate) struct GradingRules {
    /// The lowest rule of [`ANGULAR_LADDER`], which grades the boxes.
    floor: AngularRule,
    /// Edge and vertex points of the order below [`ANGULAR_LADDER`], whose
    /// static spread from a pair's own rule flags it for graded boxes.
    spread: [Vec<PairPoint>; 2],
}

impl GradingRules {
    /// # Errors
    /// Returns a numerical error if a Gauss–Legendre rule cannot be built.
    pub(crate) fn new() -> KwaversResult<Self> {
        let below = AngularRule::new(ANGULAR_LADDER[0].0 - 1)?;
        Ok(Self {
            floor: AngularRule::new(ANGULAR_LADDER[0].0)?,
            spread: [below.whole(Touch::Edge), below.whole(Touch::Vertex)],
        })
    }
}

/// The longest edge of `triangle` over the altitude onto it, D²/(2A).
#[must_use]
pub(crate) fn aspect(triangle: &FlatTriangle) -> f64 {
    triangle.diameter * triangle.diameter / (2.0 * triangle.area)
}

/// How a touching pair is integrated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Grading {
    /// On graded angular boxes.
    Graded,
    /// On the whole cube, then on graded boxes if [`spread_exceeds`] the
    /// tolerance.
    Checked(f64),
    /// On the whole cube.
    Plain,
}

/// How a touching pair of `test` and `trial` (vertices ordered for `touch`,
/// `orders` as in `element_pairs::PairRelation`) is integrated: graded for
/// a needle-shaped element (aspect above [`NEEDLE_ASPECT`]), or an edge
/// pair folded to a wedge sharper than a right angle by more than
/// [`RIGHT_ANGLE_BAND`], where the plain order-6 rules err by up to 5.4e-5
/// on equilateral triangles (1.6e-5 at 70°, 7.2e-6 at 80°, 2.4e-6 at 90°);
/// checked for vertex pairs, edge pairs folded by less than 120°, and flat
/// edge pairs of an element past [`REGULAR_ASPECT`]; plain for coincident
/// pairs (within 2.3e-6 up to [`NEEDLE_ASPECT`], 9.8e-7 at aspect 2) and
/// flatter edge pairs of shape-regular
/// elements (below 5.8e-6).
#[must_use]
pub(crate) fn grading(
    test: &FlatTriangle,
    trial: &FlatTriangle,
    touch: Touch,
    (x, y): ([usize; 3], [usize; 3]),
) -> Grading {
    let shape = aspect(test).max(aspect(trial));
    if shape > NEEDLE_ASPECT {
        return Grading::Graded;
    }
    let checked = Grading::Checked(if shape > REGULAR_ASPECT {
        MODERATE_SPREAD_TOLERANCE
    } else {
        SPREAD_TOLERANCE
    });
    match touch {
        Touch::Coincident => Grading::Plain,
        Touch::Vertex => checked,
        Touch::Edge => {
            // The cosine of the fold between the two panels, from the parts
            // of the third vertices normal to the shared edge.
            let [a, b] = [test.corners[x[0]], test.corners[x[1]]];
            let edge = sub(b, a);
            let normal_part = |p: [f64; 3]| {
                let v = sub(p, a);
                sub(v, scale(edge, dot(v, edge) / norm_sq(edge)))
            };
            let (p, q) = (
                normal_part(test.corners[x[2]]),
                normal_part(trial.corners[y[2]]),
            );
            let cos = dot(p, q) / (norm_sq(p) * norm_sq(q)).sqrt();
            if cos > RIGHT_ANGLE_BAND {
                Grading::Graded
            } else if cos > -0.5 || shape > REGULAR_ASPECT {
                checked
            } else {
                Grading::Plain
            }
        }
    }
}

/// Static totals `(Σ v, Σ |v|)` of the integrands `v = [J/ρ, J (d·n_y)/ρ³,
/// J (d·n_x)/ρ³]` (radial factors at k = 0 dropped) over a rule's points.
pub(crate) type Statics = ([f64; 3], [f64; 3]);

/// Add one point's static integrands, `w` its weight, `inverse` = 1/ρ and
/// `[d·n_y, d·n_x]` the chord's normal parts.
#[inline]
pub(crate) fn add_statics(statics: &mut Statics, w: f64, inverse: f64, [dy, dx]: [f64; 2]) {
    let single = w * inverse;
    let layer = single * inverse * inverse;
    for (c, v) in [single, layer * dy, layer * dx].into_iter().enumerate() {
        statics.0[c] += v;
        statics.1[c] += v.abs();
    }
}

/// Whether the static totals `high` of a pair's rule (from
/// `element_pairs::singular_moments`) and those of the order below the
/// ladder differ by more than `tolerance` relative to `high`;
/// `touch` is an edge or a vertex relation and `chord` as in
/// [`graded_points`].
pub(crate) fn spread_exceeds<C>(
    touch: Touch,
    rules: &GradingRules,
    chord: &C,
    normals: [[f64; 3]; 2],
    high: Statics,
    tolerance: f64,
) -> bool
where
    C: Fn([f64; 2], [f64; 2]) -> [f64; 3],
{
    let mut low: Statics = ([0.0; 3], [0.0; 3]);
    for &(x, y, w) in &rules.spread[usize::from(touch == Touch::Vertex)] {
        let d = chord(x, y);
        let rho = norm_sq(d).sqrt();
        // A point where the elements meet away from the shared entity (a
        // degenerate element) carries no integrand.
        if rho == 0.0 {
            continue;
        }
        let inverse = 1.0 / rho;
        add_statics(
            &mut low,
            w,
            inverse,
            [dot(d, normals[1]), dot(d, normals[0])],
        );
    }
    let gap = [0, 1, 2].map(|c| (low.0[c] - high.0[c]).abs());
    Scale::new(high.0.map(f64::abs), high.1).relative(gap) > tolerance
}

/// Kernel totals as the scale of their differences: each kernel against
/// its total, but at least 1 % of the integral of its magnitude where it
/// cancels; the double layers count only off the plane (they vanish on
/// coplanar panels).
struct Scale {
    scale: [f64; 3],
    components: usize,
}

impl Scale {
    fn new(total: [f64; 3], size: [f64; 3]) -> Self {
        let scale = [0, 1, 2].map(|c| total[c].max(0.01 * size[c]));
        let components = if size[1] + size[2] > 1e-9 * scale[0] {
            3
        } else {
            1
        };
        Self { scale, components }
    }

    fn relative(&self, gap: [f64; 3]) -> f64 {
        (0..self.components)
            .map(|c| gap[c] / self.scale[c])
            .fold(0.0, f64::max)
    }
}

/// Indicator integrals over a box: the totals `[S, K, K']` and the
/// integrals of their magnitudes, and the static totals (k = 0).
type Values = ([Complex64; 3], [f64; 3], Statics);

/// A box with its indicator integrals.
type Integrated = ([[f64; 2]; 3], Values);

/// One angular box of one sub-map.
struct AngularBox {
    map: usize,
    bounds: [[f64; 2]; 3],
    /// Both halves along the direction where halving changes the
    /// indicator integrals most.
    halves: [Integrated; 2],
    /// That change relative to the pair's totals.
    error: f64,
}

/// Graded points for the touching pair of the relation `touch` at the
/// wavenumber `k`, with the pair's angular order `rules.order` on every box.
///
/// `chord(α, β)` is `d = (y − x)/ξ` for reference directions of the test
/// and the trial element (vertices ordered as `touch` needs) and `normals`
/// their unit normals `[n_x, n_y]`.
pub(crate) fn graded_points<C>(
    touch: Touch,
    k: f64,
    rules: PairRules<'_>,
    chord: C,
    normals: [[f64; 3]; 2],
) -> Vec<PairPoint>
where
    C: Fn([f64; 2], [f64; 2]) -> [f64; 3],
{
    let inverse_k = 1.0 / k;
    let indicator = |map: usize, bounds: [[f64; 2]; 3]| -> Values {
        let (mut sum, mut size) = ([Complex64::ZERO; 3], [0.0; 3]);
        let mut statics: Statics = ([0.0; 3], [0.0; 3]);
        rules
            .grading
            .floor
            .for_each(touch, map, bounds, |(x, y, w)| {
                let d = chord(x, y);
                let rho = norm_sq(d).sqrt();
                // As in `spread_exceeds`.
                if rho == 0.0 {
                    return;
                }
                let inverse = 1.0 / rho;
                let i = radial_moments(k * rho, inverse * inverse_k);
                let layer = Complex64::new(0.0, k * rho) * i[1] - i[0];
                let single = w * inverse;
                let s = i[1] * single;
                let layer = layer * (single * inverse * inverse);
                let (dy, dx) = (dot(d, normals[1]), dot(d, normals[0]));
                for (c, v) in [s, layer * dy, layer * -dx].into_iter().enumerate() {
                    sum[c] += v;
                    size[c] += v.norm();
                }
                add_statics(&mut statics, w, inverse, [dy, dx]);
            });
        (sum, size, statics)
    };
    let whole: Vec<Values> = (0..touch.maps())
        .map(|map| indicator(map, [[0.0, 1.0]; 3]))
        .collect();
    let total = [0, 1, 2].map(|c| whole.iter().map(|v| v.0[c]).sum::<Complex64>().norm());
    let size = [0, 1, 2].map(|c| whole.iter().map(|v| v.1[c]).sum::<f64>());
    let scale = Scale::new(total, size);
    let statics = whole.iter().fold(([0.0; 3], [0.0; 3]), |(t, m), v| {
        (
            [0, 1, 2].map(|c| t[c] + v.2 .0[c]),
            [0, 1, 2].map(|c| m[c] + v.2 .1[c]),
        )
    });
    let static_scale = Scale::new(statics.0.map(f64::abs), statics.1);
    // A halving's change of the oscillatory totals and of the static ones,
    // each relative to the pair's totals of its kind: the partition is
    // never coarser than the static indicator alone requires.
    let relative = |halves: &[Integrated; 2], value: &Values| {
        let gap = [0, 1, 2].map(|c| (halves[0].1 .0[c] + halves[1].1 .0[c] - value.0[c]).norm());
        let (lower, upper) = (&halves[0].1 .2, &halves[1].1 .2);
        let static_gap = [0, 1, 2].map(|c| (lower.0[c] + upper.0[c] - value.2 .0[c]).abs());
        scale.relative(gap).max(static_scale.relative(static_gap))
    };
    // The halves of a box along the direction where halving changes the
    // integrals most, with that change relative to the totals.
    let split = |map: usize, (bounds, value): Integrated| {
        let mut best: Option<([Integrated; 2], f64)> = None;
        for d in 0..3 {
            let mid = 0.5 * (bounds[d][0] + bounds[d][1]);
            let (mut lower, mut upper) = (bounds, bounds);
            lower[d][1] = mid;
            upper[d][0] = mid;
            let halves = [
                (lower, indicator(map, lower)),
                (upper, indicator(map, upper)),
            ];
            let error = relative(&halves, &value);
            if best.as_ref().is_none_or(|(_, e)| error > *e) {
                best = Some((halves, error));
            }
        }
        best.unwrap_or((
            [
                (bounds, value),
                (
                    bounds,
                    ([Complex64::ZERO; 3], [0.0; 3], ([0.0; 3], [0.0; 3])),
                ),
            ],
            0.0,
        ))
    };
    let mut boxes: Vec<AngularBox> = whole
        .iter()
        .enumerate()
        .map(|(map, &value)| {
            let bounds = [[0.0, 1.0]; 3];
            let (halves, error) = split(map, (bounds, value));
            AngularBox {
                map,
                bounds,
                halves,
                error,
            }
        })
        .collect();
    while boxes.len() < MAX_BOXES {
        let total: f64 = boxes.iter().map(|b| b.error).sum();
        if total <= PARTITION_TOLERANCE {
            break;
        }
        let Some((worst, _)) = boxes
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.error.total_cmp(&b.1.error))
        else {
            break;
        };
        let parent = boxes.swap_remove(worst);
        for half in parent.halves {
            let (halves, error) = split(parent.map, half);
            boxes.push(AngularBox {
                map: parent.map,
                bounds: half.0,
                halves,
                error,
            });
        }
    }
    if boxes.len() >= MAX_BOXES {
        tracing::warn!(
            boxes = boxes.len(),
            "BEM: a needle-shaped touching pair needs more than {MAX_BOXES} angular boxes; \
             improve the mesh quality"
        );
    }
    let mut points = Vec::with_capacity(boxes.len() * rules.order.cube.len());
    for b in &boxes {
        rules
            .order
            .cube
            .for_each(touch, b.map, b.bounds, |p| points.push(p));
    }
    points
}

#[cfg(test)]
#[path = "tests_grading.rs"]
mod tests;
