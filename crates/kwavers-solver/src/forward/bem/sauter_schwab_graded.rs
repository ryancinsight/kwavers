//! A-posteriori error control for touching pairs: probes over consecutive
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
//! its largest entry. An order is accepted only on gaps of the moments it
//! returns, at the pair's wavenumber. The gap G(m) of the orders m − 1 and
//! m alone does not bound the error of order m: where the convergence in
//! the order stalls, two consecutive orders agree while both err, and an
//! order accepted on one gap erred by up to 3.1 times it (2.3e-5 on an
//! edge pair folded to a wedge of 10.8°; kwavers #1921). Order m is
//! therefore taken only on two consecutive gaps ([`settles`]): G(m − 1)
//! meets [`GAP_TOLERANCE`] and G(m) is at most [`CONTRACTION`] of it. If
//! the gaps go on contracting by half, the error of order m is below
//! G(m) ≤ ½·[`GAP_TOLERANCE`]. Past [`OSCILLATION_PHASE`] they need not:
//! where a rule only just resolves the oscillation, the error can rise
//! with the order while two gaps contract (pseudo-convergence). On a
//! vertex pair of aspects 5.22 and 1.66 and size ratio 3.85 at phase
//! 34.59 orders 12 to 17 err by 9.7e-6, 1.7e-5, 1.4e-5, 7.1e-6, 2.6e-6
//! and 6.6e-7 while the gaps run 6.5e-5, 9.4e-6, 3.6e-6, 6.4e-6, 4.5e-6
//! and 2.1e-6, so the two gaps ending at order 14 settled it 1.36e-5 off,
//! 3.8 times its last gap; such pairs erred by up to 1.58e-5 from phase
//! 23.3 on (kwavers #1921). Past that phase an order that two gaps settle
//! is therefore confirmed by the next: it stands only if the gap to the
//! next order does not grow, and the next order's moments are returned.
//! Hill-climbs from those two pairs, and from them scaled to size ratios
//! 2.5 and 3, at phases 12.38 to 46.39 then reach at most 5.7e-6, and
//! random-start vertex climbs at 29.4 to 46.4 1.3e-6 (kwavers #1921).
//! Gaps of the static moments alone, which settled the order
//! before, do not do: on a vertex pair of aspects 2.99 and 1.68 and size
//! ratio 9.6 the static errors rise from 9.4e-6 to 1.9e-5 over orders 13
//! to 15 while the static gaps contract (4.2e-5, 9.0e-6, 3.0e-6), so order
//! 15 was settled 1.88e-5 off, and the next order, accepted on one
//! oscillatory gap past phase 12, erred by 1.53e-5 at phase 27.19
//! (kwavers #1921).
//!
//! # The integration
//!
//! A probed pair ([`grading`]) forms the moments of the orders two and one
//! below its own, m − 2 and m − 1, then of its own and up to
//! `sauter_schwab::ESCALATION` higher orders in turn, and takes the first
//! order m that the two gaps ending at it settle (past
//! [`OSCILLATION_PHASE`], once the next order confirms it, and then the
//! next order). Plain pairs keep the ladder's order up to
//! [`OSCILLATION_PHASE`] and are probed past it.
//!
//! A pair that no order settles, a coincident pair past
//! [`COINCIDENT_ASPECT`], an edge pair past [`EDGE_ASPECT`] or folded to
//! a wedge sharper than 60° ([`WEDGE_COSINE`]), a vertex pair of
//! disparate size ([`VERTEX_RATIO`]), or a pair with an element past
//! [`PARTITION_ASPECT`], is integrated on graded boxes: a box's
//! moments by the pair's order are compared with the sums over its halves
//! along each direction, the box with the largest difference (the same
//! norm, against the pair's moments) is halved along the direction where
//! it is largest, and this repeats until the differences sum to
//! [`PARTITION_TOLERANCE`]; the sums over the halves of the final boxes
//! are returned (global adaptive cubature, Genz & Malik 1980; geometric
//! grading as in Sauter & Schwab 2011, §5.3.2). Halving along one
//! direction at a time grades the boxes towards the near-singular faces
//! only, so the box count grows like log A. The boxes are graded on the
//! oscillatory moments at every phase, which hold the static
//! near-singularity and the oscillation both: graded on the static
//! moments alone, the boxes of a flat edge pair of aspect 15 stayed coarse
//! along the needle, where order 7 left the oscillation 1.016e-5 off
//! just below phase 12 (kwavers #1921).
//!
//! Elements that cross each other away from their shared vertex or edge
//! (a self-intersecting surface, which a closed boundary is not) are
//! outside these rules: the kernel is then singular along the crossing,
//! inside the angular cube, where no sub-map regularises it. A vertex pair
//! of two obtuse slivers (aspects 13.2 and 11.0) whose trial edge pierces
//! the test element 0.055 from the shared vertex errs by 3.3e-5 on graded
//! boxes below phase 12, while such pairs that do not cross err by at most
//! 3.7e-7 (kwavers #1921).
//!
//! # References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.2–5.3.
//! - Genz, A.C. & Malik, A.A. (1980). An adaptive algorithm for numerical
//!   integration over an n-dimensional rectangular region. *J. Comput. Appl.
//!   Math.* 6(4):295–302.

use super::geometry::{dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{AngularRule, PairRules, SauterSchwab, Touch, BELOW, ESCALATION};
use super::touching_moments::{gap, Moments, PairFrame, Sums, Wave};
use super::triangle_rules::PHASE_TOLERANCE;

/// `[S, K, K']` pair moments, `[kernel][test node][trial node]`.
pub(crate) type PairMoments = Moments;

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
/// Ratio of the larger diameter of a vertex pair to the smaller past which
/// it is integrated on graded boxes without a probe, which then costs
/// less: over 280 random vertex pairs (ratios 1e-2 to 1e2, aspects up to
/// 6) at ten phases from 0.5 to 46.39, 90 % to 100 % of the probes of the
/// pairs past ratio 4 end on graded boxes below phase 12, where the boxes
/// alone cost 0.80 to 0.95 of the probe; past phase 12 33 % to 97 % do, at
/// 0.89 to 1.46 of the probe's cost (kwavers #1921). Accuracy does not
/// rest on the limit: the probe's gaps grade pairs that pseudo-converge
/// below it too ([`settle`]).
pub(crate) const VERTEX_RATIO: f64 = 4.0;
/// Largest gap of the orders m − 2 and m − 1 at which a probed pair may
/// take order m ([`settles`]).
pub(crate) const GAP_TOLERANCE: f64 = PHASE_TOLERANCE;
/// Largest ratio of the gap of the orders m − 1 and m to the gap before
/// it at which a probed pair takes order m ([`settles`]).
pub(crate) const CONTRACTION: f64 = 0.5;
/// Gap below which two orders agree to rounding whatever the gap
/// before it ([`settles`]).
pub(crate) const GAP_FLOOR: f64 = 1e-2 * PHASE_TOLERANCE;
/// Phase k·(D_x + D_y) past which a plain pair is probed and a settled
/// order is confirmed by the next ([`settle`]): the ladder's
/// limits come from shape-regular pairs, and at the top of each band from
/// order 11 on a jittered-cube edge pair of aspects 1.54 and 1.71 erred by
/// 1.1e-5 to 1.3e-5 (9.5e-6 at 13.0), and a vertex pair (aspects 2.07 and
/// 1.31) by up to 2.0e-5 at 34.6 (kwavers #1921).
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
    /// higher one, or on graded boxes, as the gaps of its moments say.
    Probed { shaped: bool },
    /// On graded boxes.
    Partitioned,
}

/// How a touching pair of `test` and `trial` (vertices ordered for `touch`,
/// `orders` as in `element_pairs::PairRelation`) is integrated:
/// partitioned past [`PARTITION_ASPECT`] (coincident pairs past
/// [`COINCIDENT_ASPECT`], edge pairs past [`EDGE_ASPECT`] or folded past
/// [`WEDGE_COSINE`], vertex pairs past [`VERTEX_RATIO`]); plain for coincident pairs up to [`NEEDLE_ASPECT`]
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
        Touch::Vertex
            if test.diameter.max(trial.diameter)
                > VERTEX_RATIO * test.diameter.min(trial.diameter) =>
        {
            Grading::Partitioned
        }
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

/// Whether the gaps `coarse`, of the orders m − 2 and m − 1, and `fine`,
/// of m − 1 and m, settle order m: `coarse` meets [`GAP_TOLERANCE`] and
/// `fine` is at most [`CONTRACTION`] of it (or below [`GAP_FLOOR`]). One
/// gap alone does not bound the error: where the convergence in the order
/// stalls, consecutive orders agree while both err (an escalation accepted
/// on one gap erred by 3.1 times it, 2.3e-5; kwavers #1921). Where the
/// gaps contract by at least half from order to order, the error of order
/// m is below `fine` ≤ ½·[`GAP_TOLERANCE`].
#[must_use]
pub(crate) fn settles(coarse: f64, fine: f64) -> bool {
    coarse <= GAP_TOLERANCE && fine <= (CONTRACTION * coarse).max(GAP_FLOOR)
}

/// The moments of the touching pair `frame` (relation `touch`) at the
/// wavenumber `k`, integrated as `grading` says with the pair's orders
/// `rules`, in the elements' own vertex orders. Past
/// [`OSCILLATION_PHASE`] a plain pair is probed.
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
    match grading {
        Grading::Plain if k * frame.span() <= OSCILLATION_PHASE => {
            frame.permute(&frame.moments(wave, orders[OWN].points(touch)))
        }
        Grading::Plain | Grading::Probed { .. } => match settle(frame, touch, wave, orders) {
            Settled::Order(at, total) => {
                debug_assert!(at >= OWN, "an order below the pair's own settled");
                frame.permute(&total)
            }
            Settled::Partition(maps) => graded(frame, touch, wave, &orders[OWN], maps),
        },
        Grading::Partitioned => graded(frame, touch, wave, &orders[OWN], None),
    }
}

/// What the gaps settle for a probed pair.
#[derive(Debug)]
pub(crate) enum Settled {
    /// The position of its order in `PairRules::orders_from`, with the
    /// pair's moments by that order.
    Order(usize, Box<Sums>),
    /// Graded boxes, with the sub-maps' moments by the pair's own order
    /// when they are at hand.
    Partition(Option<Vec<Sums>>),
}

/// The moments of the pair on graded boxes of `order`, graded on its
/// oscillatory moments `maps` by that order on the whole sub-maps (formed
/// when `None`) at every phase. Boxes graded on the static moments alone
/// leave the oscillation along a needle unchecked: below phase 12 order 7
/// on them erred by 1.016e-5 on a flat edge pair of aspect 15 (kwavers
/// #1921), where the oscillatory grading errs by 6.4e-8.
fn graded(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    order: &SauterSchwab,
    maps: Option<Vec<Sums>>,
) -> PairMoments {
    let maps = maps.unwrap_or_else(|| per_map(frame, touch, wave, order));
    let total: Sums = maps.iter().copied().sum();
    let scales = frame.block_scales(&total.moments());
    let local: Sums = partition(frame, touch, wave, &order.cube, &maps, scales)
        .iter()
        .flat_map(|b| [b.halves[0].1, b.halves[1].1])
        .sum();
    frame.permute(&local)
}

/// The moments by `wave` and `order` on every sub-map of `touch`.
fn per_map(frame: &PairFrame, touch: Touch, wave: Wave, order: &SauterSchwab) -> Vec<Sums> {
    order
        .points(touch)
        .chunks(order.cube.len())
        .map(|map| frame.moments(wave, map))
        .collect()
}

/// The order of a probed pair (`orders` from `PairRules::orders_from`) at
/// the wavenumber of `wave`: the first from its own (position [`BELOW`])
/// up to `ESCALATION` above it that the gaps of its moments to the two
/// orders below it [`settles`]; graded boxes otherwise. Past
/// [`OSCILLATION_PHASE`] a settled order stands only if the gap to the
/// next order does not grow, and that next order is returned: a vertex
/// pair of size ratio 3.85 settled 1.36e-5 off on two contracting gaps
/// at phase 34.59, where the next gap grew (kwavers #1921). The gaps are
/// those of the moments returned, at the pair's wavenumber: an order settled on
/// the static gaps erred by 1.88e-5 in the static moments on a vertex
/// pair of size ratio 9.6, and the next order, accepted on one
/// oscillatory gap, by 1.53e-5 at phase 27.19 (kwavers #1921).
pub(crate) fn settle(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    orders: &[SauterSchwab],
) -> Settled {
    let look_ahead = wave.k() * frame.span() > OSCILLATION_PHASE;
    let mut coarse: Option<Moments> = None;
    let mut coarse_gap = f64::INFINITY;
    // The gap that settled the order before, awaiting the next order's.
    let mut pending: Option<f64> = None;
    let mut own = None;
    for (at, rule) in orders.iter().enumerate().take(OWN + ESCALATION + 1) {
        // Only the own order's sub-maps are kept, for graded boxes.
        let (total, maps) = if at == OWN {
            let maps = per_map(frame, touch, wave, rule);
            (maps.iter().copied().sum(), Some(maps))
        } else {
            (frame.moments(wave, rule.points(touch)), None)
        };
        let fine = total.moments();
        if let Some(coarse) = &coarse {
            let fine_gap = gap(&fine, coarse, frame.block_scales(&fine));
            if pending.is_some_and(|settled| fine_gap <= settled) {
                return Settled::Order(at, Box::new(total));
            }
            pending = None;
            if at >= OWN && settles(coarse_gap, fine_gap) {
                if !look_ahead {
                    return Settled::Order(at, Box::new(total));
                }
                pending = Some(fine_gap);
            }
            coarse_gap = fine_gap;
        }
        own = own.or(maps);
        coarse = Some(fine);
    }
    Settled::Partition(own)
}

/// A box of one sub-map with its moment sums.
type Integrated = ([[f64; 2]; 3], Sums);

/// One angular box of one sub-map.
pub(crate) struct AngularBox {
    pub(crate) map: usize,
    /// Both halves along the direction where halving changes the moments
    /// most.
    pub(crate) halves: [Integrated; 2],
    /// That change against the pair's block scales.
    error: f64,
}

/// Graded angular boxes for the sub-maps of `touch`, whose moments by
/// `wave` on the whole cube by `rule` are `maps`: a box's moments are
/// compared with the sums over its halves along each direction, and the
/// box with the largest difference against `scales` is halved along the
/// direction where it is largest until the differences sum to
/// [`PARTITION_TOLERANCE`]. Returns the final boxes with their halves.
pub(crate) fn partition(
    frame: &PairFrame,
    touch: Touch,
    wave: Wave,
    rule: &AngularRule,
    maps: &[Sums],
    scales: [f64; 3],
) -> Vec<AngularBox> {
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
