//! A-posteriori error control for touching pairs: static probes, higher
//! angular orders and graded angular boxes.
//!
//! The angular ladder (`sauter_schwab.rs`) is calibrated on shape-regular
//! pairs. Elements of larger aspect A (longest edge over its altitude), a
//! vertex partner that folds back over the test element, or an edge pair
//! folded to a sharp wedge put a near-singularity of width ~1/A into the
//! angular integrand: in every sub-map `y − x = ξ·d(η)`, and ρ = |d| falls
//! to ~1/A of its size where `d` turns along an element's short direction.
//! A tensor rule then converges slowly: on jittered cube meshes (vertices
//! moved by up to 0.3 of the side) the order-7 rules err by up to 1e-3,
//! and in 13 % of the touching pairs of a 1,728-triangle mesh jittered by
//! 0.15 of the side by more than 1e-5 (kwavers #1921).
//!
//! # The estimate
//!
//! Every assembled output of a pair, the 27 barycentric moments of S, K
//! and K' (`touching_moments.rs`), is controlled in the norm of the BEM
//! tests' pair error: the largest entry error of a kernel's block against
//! its largest entry. The near-singularity is static (k = 0) in origin, and
//! its error shows in the static moments, which are real and cost 0.36 of
//! the oscillatory ones per point. The static gap of the orders m − 1 and m
//! (all 27 static moments, [`static_gap`]) bounds the error of the
//! oscillatory moments by order m: over 48,000 probed pairs and phases
//! below 13 (jittered cubes at 0.15 to 0.3 of the side, cubes, cylinders,
//! random pairs of aspect up to 6, folded pairs, needles of aspect 4.25)
//! the error stays below 0.54 of the gap for m = 7 to 11 wherever the
//! static error dominates; the oscillatory error at the top of a band is
//! the ladder's (below 6e-6 on shape-regular pairs).
//!
//! # The integration
//!
//! A probed pair ([`grading`]) is integrated by its own order m with its
//! static moments in the same pass. When its static gap exceeds
//! [`STATIC_TOLERANCE`], the static moments of up to
//! `sauter_schwab::ESCALATION` higher orders are formed, and the first
//! order whose gap meets [`ESCALATED_TOLERANCE`] while at least halving
//! the gap before it gives the oscillatory moments; gaps that shrink more
//! slowly mean that convergence in the order has stalled and the gap no
//! longer bounds the error. Past [`OSCILLATION_PHASE`] the moments by the
//! settled order are checked against the next order's, which are returned
//! when they agree within [`ESCALATED_TOLERANCE`]: the oscillatory error
//! is then controlled too.
//!
//! A pair that no order settles, a coincident pair past
//! [`COINCIDENT_ASPECT`] or a pair with an element past
//! [`PARTITION_ASPECT`] is integrated on graded boxes: a box's moments by
//! the pair's order are compared with the sums over its halves along each
//! direction, the box with the largest difference (the same norm, against
//! the pair's moments) is halved along the direction where it is largest,
//! and this repeats until the differences sum to [`PARTITION_TOLERANCE`];
//! the sums over the halves of the final boxes are returned (global
//! adaptive cubature, Genz & Malik 1980; geometric grading as in Sauter &
//! Schwab 2011, §5.3.2). Halving along one direction at a time grades the
//! boxes towards the near-singular faces only, so the box count grows like
//! log A.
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
use super::touching_moments::{gap, Both, Moments, PairFrame, Radial, Static, Sums, Wave};
use super::triangle_rules::PHASE_TOLERANCE;

/// `[S, K, K']` pair moments, `[kernel][test node][trial node]`.
pub(crate) type PairMoments = Moments<Complex64>;

/// Aspect (longest edge over its altitude) up to which the angular ladder
/// is calibrated (`sauter_schwab.rs`) and flat edge pairs are integrated
/// by it without a probe. Probed pairs with an element past it take the
/// order of their phase times `sauter_schwab::SHAPED_PHASE`.
pub(crate) const REGULAR_ASPECT: f64 = 1.75;
/// Aspect up to which coincident pairs are integrated by the ladder
/// without a probe: within 5.4e-6 over twelve jittered cube meshes at
/// phases 0 to 13 (9.8e-7 at aspect 2).
pub(crate) const NEEDLE_ASPECT: f64 = 2.2;
/// Aspect past which a touching pair is integrated on graded boxes without
/// a probe. Up to it, escalated pairs err by at most 8.2e-6 over the
/// families of the module docs; a sliver of aspect 25 passed the static
/// gap at order 7 and erred by 6e-5, and a needle of aspect 12.6 by 8.8e-6
/// at order 11, 0.68 of its gap (kwavers #1921).
pub(crate) const PARTITION_ASPECT: f64 = 6.0;
/// Largest static gap ([`static_gap`]) at which a probed pair's order is
/// accepted: with the error below 0.54 of the gap, within 8.1e-6. Over the
/// families of the module docs the accepted pairs err by at most 4.5e-6
/// where the static error dominates (8.2e-6 from the oscillation at the
/// top of the order-7 band, before `sauter_schwab::SHAPED_PHASE`).
pub(crate) const STATIC_TOLERANCE: f64 = 1.5 * PHASE_TOLERANCE;
/// Largest gap at which an order above a pair's own is accepted: the
/// static gap of an escalated order (errors up to 0.76 of it over the
/// families of the module docs, 1.36 where the gaps stagnate, which the
/// halving condition and [`COINCIDENT_ASPECT`] exclude), or the gap of the
/// oscillatory moments by the next order past [`OSCILLATION_PHASE`].
pub(crate) const ESCALATED_TOLERANCE: f64 = PHASE_TOLERANCE;
/// Aspect past which a coincident pair is integrated on graded boxes
/// without a probe: at aspect 3.92 the static gaps stagnated (order 8
/// erred by 1.9e-5 with a gap of 1.4e-5; kwavers #1921).
pub(crate) const COINCIDENT_ASPECT: f64 = 3.0;
/// Phase k·(D_x + D_y) past which a pair's moments by its order are checked
/// against the next order's, which are returned: the ladder's limits come
/// from shape-regular pairs, and at the top of each band from order 11 on a
/// jittered-cube edge pair of aspects 1.54 and 1.71 erred by 1.1e-5 to
/// 1.3e-5 (9.5e-6 at 13.0), and a vertex pair (aspects 2.07 and 1.31) by
/// up to 2.0e-5 at 34.6 (kwavers #1921).
pub(crate) const OSCILLATION_PHASE: f64 = 12.0;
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
    /// By the ladder's order for its phase.
    Plain,
    /// By its order (shaped: for its phase times `SHAPED_PHASE`) or a
    /// higher one, or on graded boxes, as the static gaps say.
    Probed { shaped: bool },
    /// On graded boxes.
    Partitioned,
}

/// How a touching pair of `test` and `trial` (vertices ordered for `touch`,
/// `orders` as in `element_pairs::PairRelation`) is integrated:
/// partitioned past [`PARTITION_ASPECT`] (coincident pairs past
/// [`COINCIDENT_ASPECT`]); plain for coincident pairs up to
/// [`NEEDLE_ASPECT`] and for edge pairs of shape-regular elements folded by
/// less than 60° from flat (within 5.8e-6); probed otherwise.
#[must_use]
pub(crate) fn grading(
    test: &FlatTriangle,
    trial: &FlatTriangle,
    touch: Touch,
    (x, y): ([usize; 3], [usize; 3]),
) -> Grading {
    let shape = aspect(test).max(aspect(trial));
    if shape > PARTITION_ASPECT || (touch == Touch::Coincident && shape > COINCIDENT_ASPECT) {
        return Grading::Partitioned;
    }
    let probed = Grading::Probed {
        shaped: shape > REGULAR_ASPECT,
    };
    match touch {
        Touch::Coincident if shape <= NEEDLE_ASPECT => Grading::Plain,
        Touch::Edge if shape <= REGULAR_ASPECT => {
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
            if dot(p, q) <= -0.5 * (norm_sq(p) * norm_sq(q)).sqrt() {
                Grading::Plain
            } else {
                probed
            }
        }
        _ => probed,
    }
}

/// The static gap of the static moments `fine` and `coarse` of the pair
/// `frame`: their largest difference in the norm of [`gap`], against the
/// blocks of `fine`.
#[must_use]
pub(crate) fn static_gap(frame: &PairFrame, fine: &Moments<f64>, coarse: &Moments<f64>) -> f64 {
    gap(fine, coarse, frame.block_scales(fine))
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
    let shaped = matches!(
        grading,
        Grading::Probed { shaped: true } | Grading::Partitioned
    );
    if !rules.adaptive() {
        return frame.permute(&frame.moments(wave, rules.order(false).points(touch)));
    }
    let orders = rules.orders_from(shaped);
    let settled = match grading {
        Grading::Plain => Settled::Order(1, None),
        Grading::Probed { .. } => settle_statics(frame, touch, wave, orders),
        Grading::Partitioned => Settled::Partition(1, None),
    };
    let (at, maps) = match settled {
        Settled::Order(at, maps) => {
            let total = match maps {
                Some(maps) => maps.into_iter().sum(),
                None => on_maps(frame, touch, wave, &orders[at]).0,
            };
            // Past the phase where the ladder's limits are tight, the next
            // order's moments are checked against these, and returned.
            let next = orders.get(at + 1);
            let Some(next) = next.filter(|_| k * frame.span() > OSCILLATION_PHASE) else {
                return frame.permute(&total);
            };
            let (higher, maps) = on_maps(frame, touch, wave, next);
            let higher_moments = higher.moments();
            let scales = frame.block_scales(&higher_moments);
            if gap(&higher_moments, &total.moments(), scales) <= ESCALATED_TOLERANCE {
                return frame.permute(&higher);
            }
            (at + 1, maps)
        }
        Settled::Partition(at, Some(maps)) => (at, maps),
        Settled::Partition(at, None) => (at, on_maps(frame, touch, wave, &orders[at]).1),
    };
    let total: Sums<Complex64> = maps.iter().copied().sum();
    let scales = frame.block_scales(&total.moments());
    let local: Sums<Complex64> = partition(frame, touch, wave, &orders[at].cube, &maps, scales)
        .iter()
        .flat_map(|b| [b.halves[0].1, b.halves[1].1])
        .sum();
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
    (maps.iter().copied().sum(), maps)
}

/// The order of a probed pair at the wavenumber of `wave`: its own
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
    let mut previous = static_moments(both.iter().map(|(_, s)| *s).sum());
    let coarse = frame.moments(Static, orders[0].points(touch)).moments();
    let mut last_gap = static_gap(frame, &previous, &coarse);
    let waves = || both.iter().map(|(w, _)| *w).collect();
    if last_gap <= STATIC_TOLERANCE {
        return Settled::Order(1, Some(waves()));
    }
    for (at, higher) in orders.iter().enumerate().skip(2) {
        let fine = frame.moments(Static, higher.points(touch)).moments();
        let next_gap = static_gap(frame, &fine, &previous);
        if next_gap <= ESCALATED_TOLERANCE && next_gap <= 0.5 * last_gap {
            return Settled::Order(at, None);
        }
        (previous, last_gap) = (fine, next_gap);
    }
    Settled::Partition(1, Some(waves()))
}

/// A box of one sub-map with its moment sums.
type Integrated<T> = ([[f64; 2]; 3], Sums<T>);

/// One angular box of one sub-map.
pub(crate) struct AngularBox<T> {
    pub(crate) map: usize,
    /// Both halves along the direction where halving changes the moments
    /// most.
    pub(crate) halves: [Integrated<T>; 2],
    /// That change against the pair's block scales.
    error: f64,
}

/// Graded angular boxes for the sub-maps of `touch`, whose moments by
/// `radial` on the whole cube by `rule` are `maps`: a box's moments are
/// compared with the sums over its halves along each direction, and the
/// box with the largest difference against `scales` is halved along the
/// direction where it is largest until the differences sum to
/// [`PARTITION_TOLERANCE`]. Returns the final boxes with their halves.
pub(crate) fn partition<R: Radial>(
    frame: &PairFrame,
    touch: Touch,
    radial: R,
    rule: &AngularRule,
    maps: &[Sums<R::Value>],
    scales: [f64; 3],
) -> Vec<AngularBox<R::Value>> {
    let on_box = |map: usize, bounds: [[f64; 2]; 3]| {
        let mut local = Sums::zero();
        rule.for_each(touch, map, bounds, |p| frame.add(radial, &mut local, p));
        local
    };
    // The halves of a box along the direction where halving changes the
    // moments most, with that change against the scales.
    let split = |map: usize, (bounds, value): Integrated<R::Value>| {
        let value = value.moments();
        let mut best: Option<AngularBox<R::Value>> = None;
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
    let mut boxes: Vec<_> = maps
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
    boxes
}

#[cfg(test)]
#[path = "tests_grading.rs"]
mod tests;
