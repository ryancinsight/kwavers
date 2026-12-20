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

use kwavers_math::fft::Complex64;

use super::geometry::{dot, norm_sq, scale, sub, FlatTriangle};
use super::sauter_schwab::{radial_moments, PairPoint, SauterSchwab, Touch};
use super::triangle_rules::PHASE_TOLERANCE;

/// Aspect (longest edge over its altitude) above which a touching pair is
/// integrated on graded angular boxes. Up to aspect 1.82 the plain order-6
/// rules stay within 4.8e-6 on flat and folded pairs; at aspect 2
/// (right-angled isosceles triangles) folded edge pairs err by 1.1e-5 to
/// 4.8e-5. The angular ladder is calibrated on pairs up to this aspect
/// (`sauter_schwab.rs`).
pub(crate) const GRADED_ASPECT: f64 = 1.75;
/// Summed indicator differences, relative to the pair's totals, at which
/// the partition stops (graded needle and folded pairs then meet
/// [`PHASE_TOLERANCE`] with a margin of 4× or more against order 40).
pub(crate) const PARTITION_TOLERANCE: f64 = 0.05 * PHASE_TOLERANCE;
/// Most angular boxes of one pair; a pair that needs more (aspect far past
/// 10⁴) is integrated on these and a warning is logged.
const MAX_BOXES: usize = 512;

/// The longest edge of `triangle` over the altitude onto it, D²/(2A).
#[must_use]
pub(crate) fn aspect(triangle: &FlatTriangle) -> f64 {
    triangle.diameter * triangle.diameter / (2.0 * triangle.area)
}

/// Whether a touching pair of `test` and `trial` (vertices ordered for
/// `touch`, `orders` as in `element_pairs::PairRelation`) needs graded
/// boxes: a needle-shaped element, or an edge pair folded to a wedge
/// sharper than a right angle, where the plain order-6 rules err by up to
/// 5.4e-5 on equilateral triangles (1.6e-5 at 70°, 7.2e-6 at 80°, 2.4e-6
/// at 90°).
#[must_use]
pub(crate) fn needs_grading(
    test: &FlatTriangle,
    trial: &FlatTriangle,
    touch: Touch,
    (x, y): ([usize; 3], [usize; 3]),
) -> bool {
    if aspect(test).max(aspect(trial)) > GRADED_ASPECT {
        return true;
    }
    if touch != Touch::Edge {
        return false;
    }
    // The wedge is sharper than a right angle where the parts of the two
    // third vertices normal to the shared edge point the same way.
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
    dot(p, q) > 1e-9 * (norm_sq(p) * norm_sq(q)).sqrt()
}

/// Indicator integrals over a box: the totals `[S, K, K']` and the
/// integrals of their magnitudes.
type Values = ([Complex64; 3], [f64; 3]);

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
/// wavenumber `k`, with the angular order of `rules` on every box.
///
/// `chord(α, β)` is `d = (y − x)/ξ` for reference directions of the test
/// and the trial element (vertices ordered as `touch` needs) and `normals`
/// their unit normals `[n_x, n_y]`.
pub(crate) fn graded_points<C>(
    touch: Touch,
    k: f64,
    rules: &SauterSchwab,
    chord: C,
    normals: [[f64; 3]; 2],
) -> Vec<PairPoint>
where
    C: Fn([f64; 2], [f64; 2]) -> [f64; 3],
{
    let inverse_k = 1.0 / k;
    let indicator = |map: usize, bounds: [[f64; 2]; 3]| -> Values {
        let (mut sum, mut size) = ([Complex64::ZERO; 3], [0.0; 3]);
        rules.floor.for_each(touch, map, bounds, |(x, y, w)| {
            let d = chord(x, y);
            let rho = norm_sq(d).sqrt();
            let inverse = 1.0 / rho;
            let i = radial_moments(k * rho, inverse * inverse_k);
            let layer = Complex64::new(0.0, k * rho) * i[1] - i[0];
            let single = w * inverse;
            let s = i[1] * single;
            let layer = layer * (single * inverse * inverse);
            let k_y = layer * dot(d, normals[1]);
            let k_x = layer * -dot(d, normals[0]);
            for (c, v) in [s, k_y, k_x].into_iter().enumerate() {
                sum[c] += v;
                size[c] += v.norm();
            }
        });
        (sum, size)
    };
    let whole: Vec<Values> = (0..touch.maps())
        .map(|map| indicator(map, [[0.0, 1.0]; 3]))
        .collect();
    let total = |c: usize| whole.iter().map(|v| v.0[c]).sum::<Complex64>().norm();
    let size = |c: usize| whole.iter().map(|v| v.1[c]).sum::<f64>();
    // Each kernel counts against its total, but at least 1 % of the
    // integral of its magnitude where it cancels; the double layers count
    // only off the plane (they vanish on coplanar panels).
    let scale = [0, 1, 2].map(|c| total(c).max(0.01 * size(c)));
    let components = if size(1) + size(2) > 1e-9 * scale[0] {
        3
    } else {
        1
    };
    let relative = |gap: [f64; 3]| {
        (0..components)
            .map(|c| gap[c] / scale[c])
            .fold(0.0, f64::max)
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
            let gap =
                [0, 1, 2].map(|c| (halves[0].1 .0[c] + halves[1].1 .0[c] - value.0[c]).norm());
            let error = relative(gap);
            if best.as_ref().is_none_or(|(_, e)| error > *e) {
                best = Some((halves, error));
            }
        }
        best.unwrap_or((
            [(bounds, value), (bounds, ([Complex64::ZERO; 3], [0.0; 3]))],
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
    let mut points = Vec::with_capacity(boxes.len() * rules.cube.len());
    for b in &boxes {
        rules
            .cube
            .for_each(touch, b.map, b.bounds, |p| points.push(p));
    }
    points
}
