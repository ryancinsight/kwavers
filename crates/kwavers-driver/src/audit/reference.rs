//! Shared PCB reference-plane selection and centerline coverage for board audits.

use crate::board::{Board, NetClassKind, Track, Zone};
use crate::geom::segment_in_polygon;

/// Collect reference zones once for a detector, in board order.
pub(super) fn reference_zones(board: &Board) -> Vec<&Zone> {
    board
        .zones
        .iter()
        .filter(|zone| {
            matches!(
                board.class_of(zone.net),
                NetClassKind::Ground | NetClassKind::Power
            )
        })
        .collect()
}

/// One neighboring zone must strictly contain the entire track centerline.
pub(super) fn adjacent_reference_covers(zone: &Zone, track: &Track) -> bool {
    zone.layer.0.abs_diff(track.layer.0) == 1
        && segment_in_polygon(track.start, track.end, &zone.polygon)
}

/// Return the first covering power reference when no covering ground reference exists.
pub(super) fn power_reference_zone_for_track<'a>(
    board: &Board,
    zones: &[&'a Zone],
    track: &Track,
) -> Option<&'a Zone> {
    let covers = |zone: &Zone, class| {
        board.class_of(zone.net) == class && adjacent_reference_covers(zone, track)
    };
    if zones.iter().any(|zone| covers(zone, NetClassKind::Ground)) {
        return None;
    }
    zones
        .iter()
        .copied()
        .find(|zone| covers(zone, NetClassKind::Power))
}

/// Find the covering ground zones by index in the shared reference-zone list.
pub(super) fn adjacent_ground_reference_zone_indices(
    board: &Board,
    zones: &[&Zone],
    track: &Track,
) -> Vec<usize> {
    zones
        .iter()
        .enumerate()
        .filter(|(_, zone)| {
            board.class_of(zone.net) == NetClassKind::Ground
                && adjacent_reference_covers(zone, track)
        })
        .map(|(index, _)| index)
        .collect()
}
