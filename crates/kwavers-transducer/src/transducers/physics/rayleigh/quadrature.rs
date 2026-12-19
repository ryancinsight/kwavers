//! Gauss-Legendre rules on the unit interval and the surface rules built from them.

use super::aperture::PlanarApertureShape;
use super::input::invalid;
use eunomia::FloatElement;
use kwavers_core::error::KwaversResult;

/// `order`-point Gauss–Legendre rule on the unit interval as `(node, weight)`
/// pairs, weights summing to 1: leto-ops' rule on [−1, 1] (the workspace's
/// one Gauss–Legendre) mapped by `t = (x + 1)/2`.
pub(super) fn gauss_legendre_unit(order: usize) -> KwaversResult<Vec<(f64, f64)>> {
    let (nodes, weights) = leto_ops::gauss_legendre_nodes_weights(order)
        .map_err(|reason| invalid("quadrature_order", order.to_string(), &reason))?;
    Ok(nodes
        .into_iter()
        .zip(weights)
        .map(|(x, w)| (0.5 * (x + 1.0), 0.5 * w))
        .collect())
}

/// Reject a secondary order that cannot resolve `shape`.
///
/// Fewer than three midpoint nodes cannot resolve the first angular harmonic
/// of a ring's phase; a rectangle has no angular rule, so any order is valid.
pub(super) fn validate_secondary_order(
    shape: PlanarApertureShape,
    secondary_order: usize,
) -> KwaversResult<()> {
    if shape.polar_bounds().is_some() && secondary_order < 3 {
        return Err(invalid(
            "secondary_order",
            secondary_order.to_string(),
            ">= 3 for a polar aperture",
        ));
    }
    Ok(())
}

/// Local surface nodes `([u, v], weight)` of a planar shape.
///
/// `u` runs along the first axis and `v` along `normal × first_axis`; the
/// weights sum to the shape's area. A polar shape takes `primary_order`
/// Gauss-Legendre nodes in normalized squared radius, which integrate the
/// area element exactly, and `secondary_order` periodic midpoint nodes in
/// angle. A rectangle takes a tensor-product Gauss-Legendre rule:
/// `primary_order` nodes across the width and `secondary_order` across the
/// height, each mapped from the unit interval by `x = (t − ½)·L` with
/// Jacobian `L`.
pub(super) fn surface_rule(
    shape: PlanarApertureShape,
    primary_order: usize,
    secondary_order: usize,
) -> KwaversResult<Vec<([f64; 2], f64)>> {
    let primary = gauss_legendre_unit(primary_order)?;
    let mut nodes = Vec::with_capacity(primary_order * secondary_order);
    if let PlanarApertureShape::Rectangle { width_m, height_m } = shape {
        let secondary = gauss_legendre_unit(secondary_order)?;
        for &(width_fraction, width_weight) in &primary {
            for &(height_fraction, height_weight) in &secondary {
                nodes.push((
                    [
                        (width_fraction - 0.5) * width_m,
                        (height_fraction - 0.5) * height_m,
                    ],
                    width_m * width_weight * height_m * height_weight,
                ));
            }
        }
        return Ok(nodes);
    }
    validate_secondary_order(shape, secondary_order)?;
    let (inner, outer, start, span) = shape
        .polar_bounds()
        .expect("invariant: every non-rectangular shape is polar");
    let squared_span = outer * outer - inner * inner;
    let angular_weight = 0.5 * squared_span * span / f64::from_count(secondary_order);
    for &(radial_fraction, radial_weight) in &primary {
        let radius = (inner * inner + radial_fraction * squared_span).sqrt();
        for angular_index in 0..secondary_order {
            let angle = start
                + span * (f64::from_count(angular_index) + 0.5) / f64::from_count(secondary_order);
            nodes.push((
                [radius * angle.cos(), radius * angle.sin()],
                angular_weight * radial_weight,
            ));
        }
    }
    Ok(nodes)
}
