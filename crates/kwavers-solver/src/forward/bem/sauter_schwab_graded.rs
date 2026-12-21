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
//! aspect ≤ 1.75. Such pairs are found by the static (k = 0) moments,
//! which are real and cost 0.36 of the oscillatory ones per point: the
//! static gap of the orders 6 and 7 (all 27 static moments) bounds the
//! error by order 7 ([`STATIC_TOLERANCE`]). A flagged pair escalates to
//! the first of the next orders whose gap meets [`ESCALATED_TOLERANCE`]
//! while at least halving the gap before it (gaps that shrink more slowly
//! mean that convergence in the order has stalled and the gap no longer
//! bounds the error), and is graded only when none does. Elements of moderate aspect, up
//! to [`NEEDLE_ASPECT`] (right-angled isosceles triangles from split
//! squares among them), are checked the same way; only needles past it
//! are graded whatever their gap.
//!
//! The angular cube of each sub-map is therefore partitioned adaptively
//! on every assembled output, the 27 barycentric moments of S, K and K'
//! (`touching_moments.rs`), in the norm of the BEM tests' pair error (the
//! largest entry error of a kernel's block against its largest entry): a
//! box's moments by the pair's own order are compared with the sums over
//! its halves along each direction, the box with the largest difference
//! (against the pair's moments) is halved along the direction where it is
//! largest, and this repeats until the differences sum to
//! [`PARTITION_TOLERANCE`]; the sums over the halves of the final boxes are
//! returned (global adaptive cubature, Genz & Malik 1980; geometric grading
//! as in Sauter & Schwab 2011, §5.3.2). Halving along one direction at a
//! time grades the boxes towards the near-singular faces only, so the box
//! count grows like log A; the moments carry the phase, so boxes are also
//! halved where the order does not resolve the oscillation. A stop test on
//! the totals of S, K and K' alone left moments weighted by the shape
//! functions unresolved: jittered-cube pairs stopped at the whole cube and
//! erred by up to 2.6e-5 (kwavers #1921).
//!
//! # References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.2–5.3.
//! - Genz, A.C. & Malik, A.A. (1980). An adaptive algorithm for numerical
//!   integration over an n-dimensional rectangular region. *J. Comput. Appl.
//!   Math.* 6(4):295–302.

use kwavers_math::fft::Complex64;

use super::geometry::{dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{AngularRule, PairRules, SauterSchwab, Touch};
use super::touching_moments::{gap, Both, Moments, PairFrame, Static, Sums, Wave};
use super::triangle_rules::PHASE_TOLERANCE;

/// `[S, K, K']` pair moments, `[kernel][test node][trial node]`.
pub(crate) type PairMoments = Moments<Complex64>;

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
/// static gap flags it. Over 795 touching pairs (box meshes of right
/// triangles of aspect 2 to 6.2, a jittered cube mesh, random pairs of
/// aspect 1.75 to 6, folded right triangles and needles) at the ladder's
/// switch phases, the pairs of aspect 1.75 to 2.2 that the spread passes
/// err by at most 3.9e-6 (7.1e-6 for one edge pair of aspect 1.78 at phase
/// 30.9, from the oscillation); over eleven jittered cube meshes, six
/// random families of aspect 1.75 to 2.2, split-quad cylinders and cube
/// meshes at phases 0 to 46.4, those passed by a former check on the
/// static totals of S, K and K' erred by at most 5.2e-6. Past 2.2 the passed pairs reach 1.0e-5 (an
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
/// Largest static gap ([`static_gap`]) at which a checked pair's own
/// order is accepted: over 48,000 checked and graded pairs and phases
/// below 13 (jittered cubes at 0.15 to 0.3 of the side, cubes, cylinders,
/// random pairs of aspect up to 6, folded pairs) the error of the moments
/// by order m stays below 0.54 of the static gap of the orders m − 1 and
/// m wherever the static error dominates, so within 8.1e-6.
pub(crate) const STATIC_TOLERANCE: f64 = 1.5 * PHASE_TOLERANCE;
/// Largest static gap at which an order above a checked pair's own is
/// accepted, while the gap at least halves from the order before: errors
/// reach 0.76 of it over the families of [`STATIC_TOLERANCE`] (1.36 where
/// the gaps stagnate, as on a coincident pair of aspect 3.92 at order 8).
pub(crate) const ESCALATED_TOLERANCE: f64 = PHASE_TOLERANCE;
/// Summed halving differences, against the pair's moments, at which the
/// partition stops. A box's difference estimates the error of its own rule;
/// the sums over its halves are returned, which err by far less.
pub(crate) const PARTITION_TOLERANCE: f64 = 0.1 * PHASE_TOLERANCE;
/// Most angular boxes of one pair; a pair that needs more (aspect far past
/// 10⁴) is integrated on these and a warning is logged.
const MAX_BOXES: usize = 512;

/// The longest edge of `triangle` over the altitude onto it, D²/(2A).
#[must_use]
pub(crate) fn aspect(triangle: &FlatTriangle) -> f64 {
    triangle.diameter * triangle.diameter / (2.0 * triangle.area)
}

/// How a touching pair is integrated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Grading {
    /// On graded angular boxes.
    Graded,
    /// On the whole cube, then on graded boxes if its static gap exceeds
    /// [`STATIC_TOLERANCE`].
    Checked,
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
    let checked = Grading::Checked;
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

/// The static gap of the angular points `coarse` and `fine` (two orders) of
/// the pair `frame`:
/// the largest difference of their static (k = 0) moments in the norm of
/// [`gap`], against the blocks of `fine`'s.
#[cfg(test)]
#[must_use]
pub(crate) fn static_gap(
    frame: &PairFrame,
    coarse: &[super::sauter_schwab::PairPoint],
    fine: &[super::sauter_schwab::PairPoint],
) -> f64 {
    let fine = frame.moments(Static, fine).moments();
    let coarse = frame.moments(Static, coarse).moments();
    gap(&fine, &coarse, frame.block_scales(&fine))
}

/// The moments of the touching pair `frame` (relation `touch`) at the
/// wavenumber `k`, integrated as `grading` says with the pair's orders
/// `rules`, in the elements' own vertex orders.
#[must_use]
pub(crate) fn touching_moments(
    frame: &PairFrame,
    touch: Touch,
    k: f64,
    rules: PairRules<'_>,
    grading: Grading,
) -> PairMoments {
    let wave = Wave::new(k);
    if !rules.adaptive() {
        return frame.permute(&frame.moments(wave, rules.order().points(touch)));
    }
    let orders = rules.from();
    let settled = match grading {
        Grading::Plain => Settled::Order(1, None),
        Grading::Checked => settle_statics(frame, touch, wave, orders),
        Grading::Graded => Settled::Partition(1, None),
    };
    let (at, maps) = match settled {
        Settled::Order(at, maps) => {
            let total = match maps {
                Some(maps) => maps.iter().fold(Sums::zero(), |t, m| t.plus(m)),
                None => on_maps(frame, touch, wave, &orders[at]).0,
            };
            return frame.permute(&total);
        }
        Settled::Partition(at, Some(maps)) => (at, maps),
        Settled::Partition(at, None) => (at, on_maps(frame, touch, wave, &orders[at]).1),
    };
    let total = maps.iter().fold(Sums::zero(), |t, m| t.plus(m));
    let scales = frame.block_scales(&total.moments());
    let (local, _) = partition(frame, touch, wave, &orders[at].cube, &maps, scales);
    frame.permute(&local)
}

/// What the static gaps settle for a pair: the position of its order in
/// `orders`, or graded boxes on the moments by an order; each with the
/// sub-maps' oscillatory moments by that order when they are at hand.
enum Settled {
    Order(usize, Option<Vec<Sums<Complex64>>>),
    Partition(usize, Option<Vec<Sums<Complex64>>>),
}

/// The oscillatory moments by `order` on every sub-map of `touch`, and
/// their total.
fn on_maps(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    order: &SauterSchwab,
) -> (Sums<Complex64>, Vec<Sums<Complex64>>) {
    let maps: Vec<_> = order
        .points(touch)
        .chunks(order.cube.len())
        .map(|map| frame.moments(wave, map))
        .collect();
    (maps.iter().fold(Sums::zero(), |t, m| t.plus(m)), maps)
}

/// The order of a checked pair at the wavenumber of `wave`: its own
/// (`orders[1]`, `orders[0]` the order below) if its static gap meets
/// [`STATIC_TOLERANCE`], else the first of the higher orders whose gap
/// meets [`ESCALATED_TOLERANCE`] and is at most half the gap before it;
/// graded boxes otherwise.
fn settle_statics(frame: &PairFrame, touch: Touch, wave: Wave, orders: &[SauterSchwab]) -> Settled {
    let order = &orders[1];
    // The oscillatory and the static moments in one pass per sub-map.
    let both: Vec<_> = order
        .points(touch)
        .chunks(order.cube.len())
        .map(|map| frame.moments(Both(wave), map).split())
        .collect();
    let static_moments = |sums: Sums<f64>| sums.moments();
    let mut previous = static_moments(both.iter().fold(Sums::zero(), |t, (_, s)| t.plus(s)));
    let coarse = frame.moments(Static, orders[0].points(touch)).moments();
    let mut last_gap = gap(&previous, &coarse, frame.block_scales(&previous));
    let waves = || both.iter().map(|(w, _)| *w).collect();
    if last_gap <= STATIC_TOLERANCE {
        return Settled::Order(1, Some(waves()));
    }
    for (at, higher) in orders.iter().enumerate().skip(2) {
        let fine = frame.moments(Static, higher.points(touch)).moments();
        let next_gap = gap(&fine, &previous, frame.block_scales(&fine));
        if next_gap <= ESCALATED_TOLERANCE && next_gap <= 0.5 * last_gap {
            return Settled::Order(at, None);
        }
        (previous, last_gap) = (fine, next_gap);
    }
    Settled::Partition(1, Some(waves()))
}

/// A box with its moment sums.
type Integrated = ([[f64; 2]; 3], Sums<Complex64>);

/// One angular box of one sub-map.
struct AngularBox {
    map: usize,
    /// Both halves along the direction where halving changes the moments
    /// most.
    halves: [Integrated; 2],
    /// That change against the pair's block scales.
    error: f64,
}

/// Graded angular boxes for the sub-maps of `touch`, whose moments on the
/// whole cube by `rule` are `maps`: the local sums over the halves of
/// every final box, and the number of boxes.
pub(crate) fn partition(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    rule: &AngularRule,
    maps: &[Sums<Complex64>],
    scales: [f64; 3],
) -> (Sums<Complex64>, usize) {
    let on_box = |map: usize, bounds: [[f64; 2]; 3]| {
        let mut local = Sums::zero();
        rule.for_each(touch, map, bounds, |p| frame.add(wave, &mut local, p));
        local
    };
    // The halves of a box along the direction where halving changes the
    // moments most, with that change against the scales.
    let split = |map: usize, (bounds, value): Integrated| {
        let value = value.moments();
        let mut best: Option<AngularBox> = None;
        for d in 0..3 {
            let mid = 0.5 * (bounds[d][0] + bounds[d][1]);
            let (mut lower, mut upper) = (bounds, bounds);
            lower[d][1] = mid;
            upper[d][0] = mid;
            let halves = [(lower, on_box(map, lower)), (upper, on_box(map, upper))];
            let error = gap(&halves[0].1.plus(&halves[1].1).moments(), &value, scales);
            if best.as_ref().is_none_or(|b| error > b.error) {
                best = Some(AngularBox { map, halves, error });
            }
        }
        best
    };
    let mut boxes: Vec<AngularBox> = maps
        .iter()
        .enumerate()
        .filter_map(|(map, &value)| split(map, ([[0.0, 1.0]; 3], value)))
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
        boxes.extend(
            parent
                .halves
                .into_iter()
                .filter_map(|half| split(parent.map, half)),
        );
    }
    if boxes.len() >= MAX_BOXES {
        tracing::warn!(
            boxes = boxes.len(),
            "BEM: a touching pair needs more than {MAX_BOXES} angular boxes; \
             improve the mesh quality"
        );
    }
    let local = boxes.iter().fold(Sums::zero(), |t, b| {
        t.plus(&b.halves[0].1).plus(&b.halves[1].1)
    });
    (local, boxes.len())
}

#[cfg(test)]
#[path = "tests_grading.rs"]
mod tests;
