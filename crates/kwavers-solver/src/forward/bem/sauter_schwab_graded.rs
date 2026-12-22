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
//! the oscillatory ones per point. The static gap G(m) of the orders m − 1
//! and m (all 27 static moments, [`static_gap`]) alone does not bound the
//! error of order m: where the convergence in the order stalls, two
//! consecutive orders agree while both err, and an order accepted on one
//! gap erred by up to 3.1 times it (2.3e-5 on an edge pair folded to a
//! wedge of 10.8°; kwavers #1921). Order m is therefore taken only on two
//! consecutive gaps ([`settles`]): G(m − 1) meets [`GAP_TOLERANCE`] and
//! G(m) is at most [`CONTRACTION`] of it. If the gaps go on contracting by
//! half, the error of order m is below G(m) ≤ ½·[`GAP_TOLERANCE`]; over
//! 5,300 probed pairs (jittered cubes, cylinders, tori and cubed spheres,
//! random, folded and needle pairs) and their orders 7 to 18 the error of
//! an order whose two gaps contract by half stays below 0.89 of the first
//! gap, and the orders settled for the ladder's orders 7 to 12 err by at
//! most 2.1e-6. The oscillatory error at the top of a band is the
//! ladder's (below 6e-6 on shape-regular pairs).
//!
//! # The integration
//!
//! A probed pair ([`grading`]) forms the static moments of the orders two
//! and one below its own, m − 2 and m − 1, then of its own and up to
//! `sauter_schwab::ESCALATION` higher orders in turn, and takes the first
//! order m that the two gaps ending at it settle. An order can be settled
//! only when the gap before it meets the tolerance, so only then are its
//! oscillatory moments formed, in the same pass as its static ones. Past
//! [`OSCILLATION_PHASE`] the moments by the settled order (or by the
//! ladder's, for a plain pair) are checked against the next order's,
//! which are returned when they agree within [`GAP_TOLERANCE`]: the
//! oscillatory error is then controlled too. The ladder holds one order
//! past the highest that a pair can settle, so every order is checked.
//!
//! A pair that no order settles, whose check fails, a coincident pair past
//! [`COINCIDENT_ASPECT`], an edge pair past [`EDGE_ASPECT`] or folded to
//! a wedge sharper than 60° ([`WEDGE_COSINE`]), or a pair with an element
//! past [`PARTITION_ASPECT`], is integrated on graded boxes: a box's
//! moments by the pair's order are compared with the sums over its halves
//! along each direction, the box with the largest difference (the same
//! norm, against the pair's moments) is halved along the direction where
//! it is largest, and this repeats until the differences sum to
//! [`PARTITION_TOLERANCE`]; the sums over the halves of the final boxes
//! are returned (global adaptive cubature, Genz & Malik 1980; geometric
//! grading as in Sauter & Schwab 2011, §5.3.2). Halving along one
//! direction at a time grades the boxes towards the near-singular faces
//! only, so the box count grows like log A. Up to [`OSCILLATION_PHASE`]
//! the boxes are graded on the static moments, and the oscillatory ones
//! are those sums plus the remainder (oscillatory less static kernels,
//! bounded where the static ones are near-singular) by the pair's order
//! on the final boxes, once per box instead of on both halves.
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
use super::sauter_schwab::{AngularRule, PairRules, SauterSchwab, Touch, BELOW, ESCALATION};
use super::touching_moments::{
    gap, Both, Moments, PairFrame, Radial, Remainder, Static, Sums, Wave,
};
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
/// a probe: a sliver of aspect 25 passed a single static gap at order 7
/// and erred by 6e-5 (kwavers #1921).
pub(crate) const PARTITION_ASPECT: f64 = 6.0;
/// Aspect past which a coincident pair is integrated on graded boxes
/// without a probe: at aspect 3.92 the static gaps stagnate (order 8 errs
/// by 1.9e-5 with a gap of 1.4e-5, 2.7e-5 at order 9; kwavers #1921).
pub(crate) const COINCIDENT_ASPECT: f64 = 3.0;
/// Aspect past which an edge pair is integrated on graded boxes without a
/// probe: past it 88 % to 100 % of the probed edge pairs of jittered
/// cubes, cylinders, tori and cubed spheres reach graded boxes after the
/// probe (89 % to 100 % of random edge pairs; kwavers #1921).
pub(crate) const EDGE_ASPECT: f64 = 3.0;
/// Cosine of the fold of an edge pair past which (a wedge sharper than
/// 60°) it is integrated on graded boxes without a probe: 77 % to 100 % of
/// such probed mesh pairs (89 % to 100 % of random ones) reach graded
/// boxes after the probe (kwavers #1921).
pub(crate) const WEDGE_COSINE: f64 = 0.5;
/// Largest static gap ([`static_gap`]) of the orders m − 2 and m − 1 at
/// which a probed pair may take order m ([`settles`]).
pub(crate) const GAP_TOLERANCE: f64 = PHASE_TOLERANCE;
/// Largest ratio of the static gap of the orders m − 1 and m to the gap
/// before it at which a probed pair takes order m ([`settles`]).
pub(crate) const CONTRACTION: f64 = 0.5;
/// Static gap below which two orders agree to rounding whatever the gap
/// before it ([`settles`]).
pub(crate) const GAP_FLOOR: f64 = 1e-2 * PHASE_TOLERANCE;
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
/// Position of a pair's own order in `PairRules::orders_from`.
const OWN: usize = BELOW;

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
/// [`COINCIDENT_ASPECT`], edge pairs past [`EDGE_ASPECT`] or folded past
/// [`WEDGE_COSINE`]); plain for coincident pairs up to [`NEEDLE_ASPECT`]
/// and for edge pairs of shape-regular elements folded by less than 60°
/// from flat (within 5.8e-6); probed otherwise.
#[must_use]
pub(crate) fn grading(
    test: &FlatTriangle,
    trial: &FlatTriangle,
    touch: Touch,
    (x, y): ([usize; 3], [usize; 3]),
) -> Grading {
    let shape = aspect(test).max(aspect(trial));
    let probed = Grading::Probed {
        shaped: shape > REGULAR_ASPECT,
    };
    match touch {
        _ if shape > PARTITION_ASPECT => Grading::Partitioned,
        Touch::Coincident if shape > COINCIDENT_ASPECT => Grading::Partitioned,
        Touch::Coincident if shape <= NEEDLE_ASPECT => Grading::Plain,
        Touch::Edge => {
            // The cosine of the fold between the two panels, from the parts
            // of the third vertices normal to the shared edge: −1 when flat.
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
            let fold = dot(p, q) / (norm_sq(p) * norm_sq(q)).sqrt();
            if shape > EDGE_ASPECT || fold > WEDGE_COSINE {
                Grading::Partitioned
            } else if shape <= REGULAR_ASPECT && fold <= -0.5 {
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

/// Whether the static gaps `coarse`, of the orders m − 2 and m − 1, and
/// `fine`, of m − 1 and m, settle order m: `coarse` meets
/// [`GAP_TOLERANCE`] and `fine` is at most [`CONTRACTION`] of it (or below
/// [`GAP_FLOOR`]). One gap alone does not bound the error: where the
/// convergence in the order stalls, consecutive orders agree while both
/// err (an escalation accepted on one gap erred by 3.1 times it, 2.3e-5;
/// kwavers #1921). Where the gaps contract by at least half from order to
/// order, the error of order m is below `fine` ≤ ½·[`GAP_TOLERANCE`].
#[must_use]
pub(crate) fn settles(coarse: f64, fine: f64) -> bool {
    coarse <= GAP_TOLERANCE && fine <= (CONTRACTION * coarse).max(GAP_FLOOR)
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
        return frame.permute(&frame.moments(wave, rules.order(false).points(touch)));
    }
    let shaped = matches!(
        grading,
        Grading::Probed { shaped: true } | Grading::Partitioned
    );
    let orders = rules.orders_from(shaped);
    let (at, total) = match grading {
        Grading::Plain => (OWN, frame.moments(wave, orders[OWN].points(touch))),
        Grading::Probed { .. } => match settle_statics(frame, touch, wave, orders) {
            Settled::Order(at, maps) => (at, maps.into_iter().sum()),
            Settled::Partition(maps) => return graded(frame, touch, wave, &orders[OWN], maps),
        },
        Grading::Partitioned => return graded(frame, touch, wave, &orders[OWN], None),
    };
    if k * frame.span() <= OSCILLATION_PHASE {
        return frame.permute(&total);
    }
    // Past the phase where the ladder's limits are tight, the next order's
    // moments are checked against these and returned; graded boxes when
    // they differ, or when no higher order is at hand.
    let Some(next) = orders.get(at + 1) else {
        return graded(frame, touch, wave, &orders[at], None);
    };
    let (higher, maps) = on_maps(frame, touch, wave, next);
    let higher_moments = higher.moments();
    let scales = frame.block_scales(&higher_moments);
    if gap(&higher_moments, &total.moments(), scales) <= GAP_TOLERANCE {
        return frame.permute(&higher);
    }
    graded(frame, touch, wave, next, Some(maps))
}

/// What the static gaps settle for a probed pair.
#[derive(Debug)]
pub(crate) enum Settled {
    /// The position of its order in `PairRules::orders_from`, with the
    /// sub-maps' oscillatory moments by that order.
    Order(usize, Vec<Sums<Complex64>>),
    /// Graded boxes, with the sub-maps' oscillatory moments by the pair's
    /// own order when they are at hand.
    Partition(Option<Vec<Sums<Complex64>>>),
}

/// The moments of the pair on graded boxes of `order`. Up to
/// [`OSCILLATION_PHASE`], where the ladder's order resolves the
/// oscillation on the whole sub-maps and so on any box of them, the boxes
/// are graded on the static moments (0.36 of the cost per point), which
/// the sums over the halves of the final boxes give, and the rest of the
/// oscillatory moments ([`Remainder`], bounded where the static kernels
/// are near-singular) is summed over the final boxes; past it they are
/// graded on the oscillatory moments `maps` (formed when `None`)
/// themselves.
fn graded(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    order: &SauterSchwab,
    maps: Option<Vec<Sums<Complex64>>>,
) -> PairMoments {
    let rule = &order.cube;
    let local: Sums<Complex64> = if wave.k() * frame.span() <= OSCILLATION_PHASE {
        let statics: Vec<_> = order
            .points(touch)
            .chunks(rule.len())
            .map(|map| frame.moments(Static, map))
            .collect();
        let total: Sums<f64> = statics.iter().copied().sum();
        let scales = frame.block_scales(&total.moments());
        partition(frame, touch, Static, rule, &statics, scales)
            .iter()
            .map(|b| {
                let mut sums = b.halves[0].1.plus(&b.halves[1].1).complex();
                let rest = Remainder(wave);
                rule.for_each(touch, b.map, b.bounds, |p| frame.add(rest, &mut sums, p));
                sums
            })
            .sum()
    } else {
        let maps = maps.unwrap_or_else(|| on_maps(frame, touch, wave, order).1);
        let total: Sums<Complex64> = maps.iter().copied().sum();
        let scales = frame.block_scales(&total.moments());
        partition(frame, touch, wave, rule, &maps, scales)
            .iter()
            .flat_map(|b| [b.halves[0].1, b.halves[1].1])
            .sum()
    };
    frame.permute(&local)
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

/// The order of a probed pair (`orders` from `PairRules::orders_from`) at
/// the wavenumber of `wave`: the first from its own (position [`BELOW`])
/// up to `ESCALATION` above it that the static gaps of the two orders
/// below it [`settles`]; graded boxes otherwise. Only an order whose
/// coarser gap meets [`GAP_TOLERANCE`] can be settled, so its oscillatory
/// moments are formed in the same pass as its static ones only then.
pub(crate) fn settle_statics(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    orders: &[SauterSchwab],
) -> Settled {
    let statics = |rule: &SauterSchwab| frame.moments(Static, rule.points(touch)).moments();
    let mut coarse = statics(&orders[0]);
    let mut coarse_gap = f64::INFINITY;
    let mut own = None;
    for (at, rule) in orders.iter().enumerate().take(OWN + ESCALATION + 1).skip(1) {
        if at < OWN || coarse_gap > GAP_TOLERANCE {
            let fine = statics(rule);
            coarse_gap = static_gap(frame, &fine, &coarse);
            coarse = fine;
            continue;
        }
        let both: Vec<_> = rule
            .points(touch)
            .chunks(rule.cube.len())
            .map(|map| frame.moments(Both(wave), map).split())
            .collect();
        let fine = both.iter().map(|(_, s)| *s).sum::<Sums<f64>>().moments();
        let waves = both.into_iter().map(|(w, _)| w).collect();
        let fine_gap = static_gap(frame, &fine, &coarse);
        if settles(coarse_gap, fine_gap) {
            return Settled::Order(at, waves);
        }
        if at == OWN {
            own = Some(waves);
        }
        (coarse, coarse_gap) = (fine, fine_gap);
    }
    Settled::Partition(own)
}

/// A box of one sub-map with its moment sums.
type Integrated<T> = ([[f64; 2]; 3], Sums<T>);

/// One angular box of one sub-map.
pub(crate) struct AngularBox<T> {
    pub(crate) map: usize,
    pub(crate) bounds: [[f64; 2]; 3],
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
                best = Some(AngularBox {
                    map,
                    bounds,
                    halves,
                    error,
                });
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
