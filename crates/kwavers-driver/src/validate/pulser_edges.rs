//! The pulser-edge rows of the kwavers-side [`PhysicsReport`] (#1920): whether every tile's
//! edges settle within their step time (a failing check) and how many tiles are current-limited
//! (a flag that never fails). Shared by [`crate::validate::validate_against_budget`] and
//! [`crate::run_experiment`], so both reports carry the same rows.

use crate::manifest::EnergyBudgetReport;
use crate::ssot::{CHANNELS_PER_TILE_V2, CHECK_CURRENT_LIMITED_NAME, CHECK_EDGE_SETTLE_NAME};

use super::check::Check;

/// The two pulser-edge rows for `budget`.
///
/// 1. [`CHECK_EDGE_SETTLE_NAME`]: the largest `per_tile_edge_time_s[i] /
///    per_tile_step_time_s[i]` must not exceed 1. An edge that has not settled when the next
///    level is commanded never charges the load through its step, so the `½·C·ΔV²` loss and the
///    drive amplitude in the budget do not hold. A current-limited edge slews at `I_sat`,
///    `t = C·ΔV/I`, before its RC tail ([`crate::OutputPath::edge_time_s`]), so the ratio is
///    where current limiting becomes a failure. [`DriverManifest::validate_v2_energy_budget`]
///    already refuses such a board; this row keeps the contract at the seam for a report built
///    by hand or by an older validator (a NaN ratio fails).
/// 2. [`CHECK_CURRENT_LIMITED_NAME`]: the number of tiles whose edges ask more than the
///    pulser's peak current, `per_tile_current_limited`, against the tile count. It passes
///    whenever the per-tile lists are well formed; the report carries the flag without failing
///    on it.
///
/// The tile count is the report's own, `lanes / CHANNELS_PER_TILE_V2`. When it is zero or any of
/// `per_tile_edge_time_s`, `per_tile_step_time_s` and `per_tile_current_limited` has another
/// length, both rows carry NaN and fail: a short or empty list would otherwise check only the
/// tiles it holds (an empty one passing with a ratio of 0).
///
/// [`DriverManifest::validate_v2_energy_budget`]: crate::manifest::DriverManifest::validate_v2_energy_budget
#[must_use]
pub fn pulser_edge_checks(budget: &EnergyBudgetReport) -> [Check; 2] {
    let tiles = budget.lanes / CHANNELS_PER_TILE_V2;
    let well_formed = tiles > 0
        && budget.lanes % CHANNELS_PER_TILE_V2 == 0
        && budget.per_tile_edge_time_s.len() == tiles
        && budget.per_tile_step_time_s.len() == tiles
        && budget.per_tile_current_limited.len() == tiles;
    let worst_ratio = budget
        .per_tile_edge_time_s
        .iter()
        .zip(&budget.per_tile_step_time_s)
        .map(|(edge, step)| edge / step)
        .fold(0.0_f64, |worst, r| {
            if worst.is_nan() || r.is_nan() {
                f64::NAN
            } else {
                worst.max(r)
            }
        });
    let limited = budget
        .per_tile_current_limited
        .iter()
        .filter(|&&l| l)
        .count();
    let (worst_ratio, limited) = if well_formed {
        (worst_ratio, limited as f64)
    } else {
        (f64::NAN, f64::NAN)
    };
    [
        Check::upper(CHECK_EDGE_SETTLE_NAME, worst_ratio, 1.0, ""),
        Check::upper(CHECK_CURRENT_LIMITED_NAME, limited, tiles as f64, "tiles"),
    ]
}
